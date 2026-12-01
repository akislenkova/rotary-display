"""
Actuator Driver
===============
Controls the cable-driven robotic endoscope tip.

4 DOF:
  - Bend axis 1 (up/down): ±180°
  - Bend axis 2 (left/right): ±180°
  - Rotation: 360°
  - Insertion/retraction: variable speed

Communication: Serial (RS-485) or CAN bus to motor controllers.
"""

from __future__ import annotations

import time
import struct
from dataclasses import dataclass
from typing import Optional
from enum import Enum, auto

import numpy as np

try:
    import serial
except ImportError:
    serial = None


class ActuatorState(Enum):
    IDLE = auto()
    MOVING = auto()
    HOMING = auto()
    ERROR = auto()
    E_STOP = auto()


@dataclass
class ActuatorStatus:
    """Current state of all actuator axes."""
    positions_deg: list[float]      # [bend1, bend2, rotation, insertion_mm]
    velocities_deg_s: list[float]   # current velocities
    currents_ma: list[float]        # motor currents (proportional to torque)
    temperatures_c: list[float]     # motor temperatures
    state: ActuatorState = ActuatorState.IDLE
    error_code: int = 0


class ActuatorDriver:
    """Low-level driver for the endoscope actuator system.

    Communicates with motor controllers over serial/CAN bus.
    Implements velocity control with position limits and current monitoring.
    """

    def __init__(
        self,
        port: str = "/dev/ttyUSB0",
        baudrate: int = 115200,
        num_dof: int = 4,
        max_bend_deg: float = 180.0,
        max_rotation_deg: float = 360.0,
        max_insertion_mm: float = 500.0,
        max_velocity_deg_s: float = 90.0,
        max_insertion_velocity_mm_s: float = 20.0,
        control_frequency_hz: float = 100.0,
    ):
        self.port = port
        self.baudrate = baudrate
        self.num_dof = num_dof
        self.max_bend = max_bend_deg
        self.max_rotation = max_rotation_deg
        self.max_insertion = max_insertion_mm
        self.max_vel = max_velocity_deg_s
        self.max_insertion_vel = max_insertion_velocity_mm_s
        self.control_freq = control_frequency_hz

        self._serial: Optional[serial.Serial] = None
        self._status = ActuatorStatus(
            positions_deg=[0.0] * num_dof,
            velocities_deg_s=[0.0] * num_dof,
            currents_ma=[0.0] * num_dof,
            temperatures_c=[25.0] * num_dof,
        )
        self._connected = False

    def connect(self) -> bool:
        """Open serial connection to motor controllers."""
        if serial is None:
            print("[ActuatorDriver] pyserial not available, running in simulation mode")
            self._connected = False
            return False

        try:
            self._serial = serial.Serial(
                port=self.port,
                baudrate=self.baudrate,
                timeout=0.01,
                write_timeout=0.01,
            )
            self._connected = True
            # Send init command
            self._send_command(0x01, bytes([0x00]))  # INIT
            time.sleep(0.1)
            return True
        except serial.SerialException as e:
            print(f"[ActuatorDriver] Connection failed: {e}")
            self._connected = False
            return False

    def disconnect(self):
        """Stop all motors and close connection."""
        self.emergency_stop()
        if self._serial and self._serial.is_open:
            self._serial.close()
        self._connected = False

    def set_velocity(self, velocities: np.ndarray):
        """Set velocity for all axes.

        Args:
            velocities: [4] array
                [0]: bend_axis1 (deg/s)
                [1]: bend_axis2 (deg/s)
                [2]: rotation (deg/s)
                [3]: insertion (mm/s)
        """
        assert len(velocities) == self.num_dof

        # Clamp velocities to limits
        clamped = np.zeros_like(velocities)
        clamped[0] = np.clip(velocities[0], -self.max_vel, self.max_vel)
        clamped[1] = np.clip(velocities[1], -self.max_vel, self.max_vel)
        clamped[2] = np.clip(velocities[2], -self.max_vel, self.max_vel)
        clamped[3] = np.clip(velocities[3], -self.max_insertion_vel, self.max_insertion_vel)

        # Check position limits before commanding
        for i in range(3):  # bend and rotation axes
            pos = self._status.positions_deg[i]
            limit = self.max_bend if i < 2 else self.max_rotation
            if pos >= limit and clamped[i] > 0:
                clamped[i] = 0.0
            elif pos <= -limit and clamped[i] < 0:
                clamped[i] = 0.0

        # Insertion limit
        if self._status.positions_deg[3] >= self.max_insertion and clamped[3] > 0:
            clamped[3] = 0.0
        elif self._status.positions_deg[3] <= 0 and clamped[3] < 0:
            clamped[3] = 0.0

        # Send to hardware
        if self._connected:
            payload = struct.pack("<4f", *clamped)
            self._send_command(0x10, payload)  # SET_VELOCITY
        else:
            # Simulation: update positions
            dt = 1.0 / self.control_freq
            for i in range(self.num_dof):
                self._status.positions_deg[i] += clamped[i] * dt
                self._status.velocities_deg_s[i] = clamped[i]

    def emergency_stop(self):
        """Immediately halt all motors."""
        if self._connected:
            self._send_command(0xFF, bytes([0x00]))  # E_STOP command
        self._status.state = ActuatorState.E_STOP
        self._status.velocities_deg_s = [0.0] * self.num_dof

    def home(self):
        """Return all axes to home position."""
        if self._connected:
            self._send_command(0x02, bytes([0x00]))  # HOME
        self._status.state = ActuatorState.HOMING

    def read_status(self) -> ActuatorStatus:
        """Read current status from motor controllers."""
        if self._connected and self._serial:
            self._send_command(0x20, bytes([0x00]))  # REQUEST_STATUS
            response = self._read_response()
            if response:
                self._parse_status(response)
        return self._status

    def get_joint_positions(self) -> np.ndarray:
        """Get current joint positions."""
        return np.array(self._status.positions_deg)

    def get_motor_currents(self) -> np.ndarray:
        """Get motor currents (proxy for contact force)."""
        return np.array(self._status.currents_ma)

    # ── Protocol helpers ──

    def _send_command(self, cmd_id: int, payload: bytes):
        """Send a command packet over serial.

        Packet format: [0xAA] [CMD_ID] [LEN] [PAYLOAD...] [CHECKSUM]
        """
        if not self._serial or not self._serial.is_open:
            return

        packet = bytes([0xAA, cmd_id, len(payload)]) + payload
        checksum = sum(packet) & 0xFF
        packet += bytes([checksum])

        try:
            self._serial.write(packet)
        except serial.SerialException:
            self._status.state = ActuatorState.ERROR

    def _read_response(self, timeout: float = 0.01) -> Optional[bytes]:
        """Read a response packet."""
        if not self._serial or not self._serial.is_open:
            return None

        try:
            header = self._serial.read(3)
            if len(header) < 3 or header[0] != 0xAA:
                return None

            length = header[2]
            payload = self._serial.read(length + 1)  # +1 for checksum
            return payload[:-1]  # strip checksum
        except serial.SerialException:
            return None

    def _parse_status(self, data: bytes):
        """Parse status response from motor controllers."""
        if len(data) >= 32:
            values = struct.unpack("<8f", data[:32])
            self._status.positions_deg = list(values[:4])
            self._status.currents_ma = list(values[4:8])

    def cartesian_to_joint(
        self,
        velocity_mm_s: np.ndarray,
        angular_rad_s: np.ndarray,
        tip_length_mm: float = 30.0,
    ) -> np.ndarray:
        """Convert Cartesian velocity command to joint velocities.

        Simple kinematic mapping for cable-driven endoscope:
          - vx → bend_axis2 (via cable tension)
          - vy → bend_axis1 (via cable tension)
          - vz → insertion
          - wz → rotation

        Args:
            velocity_mm_s: [3] Cartesian velocity (x, y, z)
            angular_rad_s: [3] angular velocity (wx, wy, wz)
            tip_length_mm: length of the bendable tip section

        Returns:
            [4] joint velocities (deg/s, deg/s, deg/s, mm/s)
        """
        vx, vy, vz = velocity_mm_s
        _, _, wz = angular_rad_s

        # Approximate: Cartesian velocity → bending angle rate
        # For small angles: v ≈ L * dθ/dt
        bend1_rate = np.degrees(vy / tip_length_mm)  # up/down
        bend2_rate = np.degrees(vx / tip_length_mm)  # left/right
        rotation_rate = np.degrees(wz)                 # rotation
        insertion_rate = vz                             # insertion (already mm/s)

        return np.array([bend1_rate, bend2_rate, rotation_rate, insertion_rate])
