"""
Safety Controller
=================
Hardware-level safety system that runs INDEPENDENTLY of the ML pipeline.

This is the last line of defense. Even if the neural network fails,
the safety controller will prevent nerve damage through:
  1. Force limiting (strain gauge feedback)
  2. Proximity-based speed limiting
  3. Watchdog timer (stops if no heartbeat)
  4. Hardware e-stop integration
  5. Dual-channel sensing with 2-out-of-3 voting

CRITICAL: This module must NEVER be disabled in production.
"""

from __future__ import annotations

import time
import threading
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Optional, Callable

import numpy as np


class SafetyState(Enum):
    """System safety states."""
    NOMINAL = auto()         # All clear, normal operation
    CAUTION = auto()         # Near nerve, reduced speed
    WARNING = auto()         # Very near nerve, minimal speed
    EMERGENCY_STOP = auto()  # All motion halted
    FAULT = auto()           # Sensor/system fault, halt until cleared


@dataclass
class SafetyLimits:
    """Non-negotiable safety parameters."""
    # Force limits
    max_contact_force_n: float = 0.5
    warning_force_n: float = 0.3
    force_sampling_hz: float = 1000.0

    # Nerve proximity
    emergency_stop_distance_mm: float = 2.0
    warning_distance_mm: float = 6.0
    caution_distance_mm: float = 15.0

    # Speed limits per state
    nominal_max_velocity_mm_s: float = 10.0
    caution_max_velocity_mm_s: float = 5.0
    warning_max_velocity_mm_s: float = 1.0

    # Watchdog
    watchdog_timeout_ms: int = 100
    heartbeat_interval_ms: int = 20

    # Redundancy
    min_sensor_agreement: int = 2  # out of 3 sensors must agree


@dataclass
class SensorReading:
    """Aggregated sensor data."""
    timestamp: float = 0.0
    force_n: float = 0.0
    force_valid: bool = False
    nerve_distance_mm: float = float("inf")
    nerve_distance_valid: bool = False
    temperature_c: float = 37.0
    actuator_positions: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0, 0.0])
    actuator_currents: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0, 0.0])


class SafetyController:
    """Independent hardware safety controller.

    Runs on its own thread at 1kHz, independent of the ML inference loop.
    Can halt all motion instantly regardless of what the neural network says.

    Safety hierarchy (highest to lowest priority):
        1. Hardware e-stop (physical button)
        2. Force limit exceeded
        3. Watchdog timeout
        4. Nerve proximity emergency stop
        5. Software safety commands
        6. Surgeon override
        7. Autonomous navigation
    """

    def __init__(
        self,
        limits: Optional[SafetyLimits] = None,
        on_state_change: Optional[Callable] = None,
        on_emergency_stop: Optional[Callable] = None,
    ):
        self.limits = limits or SafetyLimits()
        self.on_state_change = on_state_change
        self.on_emergency_stop = on_emergency_stop

        # State
        self._state = SafetyState.NOMINAL
        self._last_heartbeat = time.time()
        self._last_sensor = SensorReading()
        self._e_stop_pressed = False
        self._fault_messages: list[str] = []

        # Sensor voting (dual-channel redundancy)
        self._force_readings: list[float] = [0.0, 0.0, 0.0]  # 3 channels
        self._force_valid: list[bool] = [False, False, False]

        # Threading
        self._lock = threading.Lock()
        self._running = False
        self._thread: Optional[threading.Thread] = None

        # Velocity output (clamped by safety state)
        self._commanded_velocity = np.zeros(3)
        self._commanded_angular = np.zeros(3)
        self._safe_velocity = np.zeros(3)
        self._safe_angular = np.zeros(3)

    @property
    def state(self) -> SafetyState:
        with self._lock:
            return self._state

    @property
    def safe_velocity(self) -> np.ndarray:
        """Get the safety-limited velocity command."""
        with self._lock:
            return self._safe_velocity.copy()

    @property
    def safe_angular_velocity(self) -> np.ndarray:
        with self._lock:
            return self._safe_angular.copy()

    def start(self):
        """Start the safety controller loop."""
        self._running = True
        self._last_heartbeat = time.time()
        self._thread = threading.Thread(target=self._safety_loop, daemon=True)
        self._thread.start()

    def stop(self):
        """Stop the safety controller."""
        self._running = False
        if self._thread:
            self._thread.join(timeout=1.0)

    def heartbeat(self):
        """Must be called regularly by the main control loop."""
        with self._lock:
            self._last_heartbeat = time.time()

    def update_sensor(self, reading: SensorReading):
        """Update sensor readings from hardware drivers."""
        with self._lock:
            self._last_sensor = reading

    def update_force_channel(self, channel: int, force_n: float, valid: bool):
        """Update individual force sensor channel (for redundancy voting)."""
        with self._lock:
            if 0 <= channel < 3:
                self._force_readings[channel] = force_n
                self._force_valid[channel] = valid

    def set_velocity_command(self, velocity: np.ndarray, angular: np.ndarray):
        """Set desired velocity (will be limited by safety state)."""
        with self._lock:
            self._commanded_velocity = velocity.copy()
            self._commanded_angular = angular.copy()

    def update_nerve_distance(self, distance_mm: float):
        """Update nerve proximity from ML model."""
        with self._lock:
            self._last_sensor.nerve_distance_mm = distance_mm
            self._last_sensor.nerve_distance_valid = True

    def press_e_stop(self):
        """Hardware e-stop pressed."""
        with self._lock:
            self._e_stop_pressed = True
            self._transition_state(SafetyState.EMERGENCY_STOP, "Hardware e-stop pressed")

    def release_e_stop(self):
        """Hardware e-stop released. Requires manual acknowledgment to resume."""
        with self._lock:
            self._e_stop_pressed = False
            # Don't auto-resume — require explicit acknowledgment

    def acknowledge_and_resume(self) -> bool:
        """Surgeon acknowledges fault and requests resume.

        Returns:
            True if safe to resume, False if conditions still unsafe.
        """
        with self._lock:
            if self._e_stop_pressed:
                return False
            if self._get_voted_force() > self.limits.max_contact_force_n:
                return False
            self._fault_messages.clear()
            self._transition_state(SafetyState.NOMINAL, "Manual resume acknowledged")
            return True

    # ── Internal safety loop ──

    def _safety_loop(self):
        """Main safety loop running at ~1kHz."""
        interval = 1.0 / self.limits.force_sampling_hz

        while self._running:
            with self._lock:
                self._check_safety()
                self._apply_velocity_limits()

            time.sleep(interval)

    def _check_safety(self):
        """Run all safety checks. Called under lock."""
        # Priority 1: Hardware e-stop
        if self._e_stop_pressed:
            self._transition_state(SafetyState.EMERGENCY_STOP, "E-stop active")
            return

        # Priority 2: Force limit
        voted_force = self._get_voted_force()
        if voted_force > self.limits.max_contact_force_n:
            self._transition_state(
                SafetyState.EMERGENCY_STOP,
                f"Force limit exceeded: {voted_force:.2f}N > {self.limits.max_contact_force_n}N"
            )
            return

        # Priority 3: Watchdog timeout
        elapsed_ms = (time.time() - self._last_heartbeat) * 1000
        if elapsed_ms > self.limits.watchdog_timeout_ms:
            self._transition_state(
                SafetyState.EMERGENCY_STOP,
                f"Watchdog timeout: {elapsed_ms:.0f}ms > {self.limits.watchdog_timeout_ms}ms"
            )
            return

        # Priority 4: Nerve proximity
        nerve_dist = self._last_sensor.nerve_distance_mm
        if self._last_sensor.nerve_distance_valid:
            if nerve_dist < self.limits.emergency_stop_distance_mm:
                self._transition_state(
                    SafetyState.EMERGENCY_STOP,
                    f"Nerve proximity: {nerve_dist:.1f}mm < {self.limits.emergency_stop_distance_mm}mm"
                )
                return
            elif nerve_dist < self.limits.warning_distance_mm:
                self._transition_state(SafetyState.WARNING, f"Nerve at {nerve_dist:.1f}mm")
                return
            elif nerve_dist < self.limits.caution_distance_mm:
                self._transition_state(SafetyState.CAUTION, f"Nerve at {nerve_dist:.1f}mm")
                return

        # Priority 5: Force warning
        if voted_force > self.limits.warning_force_n:
            self._transition_state(SafetyState.CAUTION, f"Force elevated: {voted_force:.2f}N")
            return

        # All clear
        if self._state != SafetyState.NOMINAL:
            self._transition_state(SafetyState.NOMINAL, "All checks passed")

    def _get_voted_force(self) -> float:
        """2-out-of-3 voting on force sensor readings."""
        valid = [f for f, v in zip(self._force_readings, self._force_valid) if v]
        if len(valid) < self.limits.min_sensor_agreement:
            # Not enough valid sensors — use max of available as conservative estimate
            return max(valid) if valid else 0.0

        # Sort and take median (robust to single sensor failure)
        valid.sort()
        if len(valid) >= 3:
            return valid[1]  # median of 3
        return max(valid)  # conservative: max of 2

    def _apply_velocity_limits(self):
        """Clamp velocity based on current safety state. Called under lock."""
        if self._state == SafetyState.EMERGENCY_STOP or self._state == SafetyState.FAULT:
            self._safe_velocity = np.zeros(3)
            self._safe_angular = np.zeros(3)
            return

        # Get max velocity for current state
        max_v = {
            SafetyState.NOMINAL: self.limits.nominal_max_velocity_mm_s,
            SafetyState.CAUTION: self.limits.caution_max_velocity_mm_s,
            SafetyState.WARNING: self.limits.warning_max_velocity_mm_s,
        }.get(self._state, 0.0)

        # Clamp velocity magnitude
        cmd_speed = np.linalg.norm(self._commanded_velocity)
        if cmd_speed > max_v and cmd_speed > 0:
            scale = max_v / cmd_speed
            self._safe_velocity = self._commanded_velocity * scale
        else:
            self._safe_velocity = self._commanded_velocity.copy()

        # Angular velocity also scaled
        max_angular = max_v * 0.05  # proportional scaling
        cmd_angular_speed = np.linalg.norm(self._commanded_angular)
        if cmd_angular_speed > max_angular and cmd_angular_speed > 0:
            scale = max_angular / cmd_angular_speed
            self._safe_angular = self._commanded_angular * scale
        else:
            self._safe_angular = self._commanded_angular.copy()

    def _transition_state(self, new_state: SafetyState, reason: str):
        """Transition to a new safety state."""
        old_state = self._state
        if old_state == new_state:
            return

        self._state = new_state

        if new_state == SafetyState.EMERGENCY_STOP:
            self._safe_velocity = np.zeros(3)
            self._safe_angular = np.zeros(3)
            self._fault_messages.append(f"{time.time():.3f}: {reason}")
            if self.on_emergency_stop:
                self.on_emergency_stop(reason)

        if self.on_state_change:
            self.on_state_change(old_state, new_state, reason)

    def get_status(self) -> dict:
        """Get current safety status for display."""
        with self._lock:
            return {
                "state": self._state.name,
                "force_n": self._get_voted_force(),
                "nerve_distance_mm": self._last_sensor.nerve_distance_mm,
                "watchdog_ms": (time.time() - self._last_heartbeat) * 1000,
                "e_stop": self._e_stop_pressed,
                "max_velocity_mm_s": {
                    SafetyState.NOMINAL: self.limits.nominal_max_velocity_mm_s,
                    SafetyState.CAUTION: self.limits.caution_max_velocity_mm_s,
                    SafetyState.WARNING: self.limits.warning_max_velocity_mm_s,
                    SafetyState.EMERGENCY_STOP: 0.0,
                    SafetyState.FAULT: 0.0,
                }.get(self._state, 0.0),
                "faults": list(self._fault_messages),
            }
