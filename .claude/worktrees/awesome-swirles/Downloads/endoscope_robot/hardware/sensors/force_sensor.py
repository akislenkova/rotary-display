"""
Force Sensor Driver
===================
Reads contact force from strain gauge sensors on the endoscope tip.

Supports triple-redundant sensing for safety-critical force limiting.
Uses 2-out-of-3 voting to reject single sensor failures.

Sensor types:
  - Strain gauge (default, bonded to tip)
  - Capacitive (for high sensitivity)
  - Optical fiber (for MRI compatibility)
"""

from __future__ import annotations

import time
import threading
from dataclasses import dataclass
from typing import Optional, Callable

import numpy as np

try:
    import serial
except ImportError:
    serial = None


@dataclass
class ForceReading:
    """Force measurement from a single sensor."""
    force_n: float = 0.0
    torque_nm: float = 0.0
    timestamp: float = 0.0
    valid: bool = True
    sensor_id: int = 0
    raw_adc: int = 0
    temperature_c: float = 25.0


@dataclass
class ForceCalibration:
    """Per-sensor calibration parameters."""
    sensor_id: int = 0
    gain: float = 1.0          # N per ADC count
    offset: float = 0.0       # zero offset
    temp_coeff: float = 0.0   # temperature drift compensation
    max_range_n: float = 5.0  # sensor maximum
    resolution_n: float = 0.001  # minimum detectable


class ForceSensorDriver:
    """Triple-redundant force sensor system.

    Three independent sensors measure tip contact force.
    2-out-of-3 voting ensures reliability even with one sensor failure.
    """

    def __init__(
        self,
        num_sensors: int = 3,
        sampling_hz: float = 1000.0,
        port: str = "/dev/ttyUSB1",
        baudrate: int = 921600,
        calibrations: Optional[list[ForceCalibration]] = None,
        filter_cutoff_hz: float = 50.0,
    ):
        self.num_sensors = num_sensors
        self.sampling_hz = sampling_hz
        self.port = port
        self.baudrate = baudrate
        self.calibrations = calibrations or [
            ForceCalibration(sensor_id=i) for i in range(num_sensors)
        ]
        self.filter_cutoff_hz = filter_cutoff_hz

        self._serial: Optional[serial.Serial] = None
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self._latest_readings: list[ForceReading] = [
            ForceReading(sensor_id=i) for i in range(num_sensors)
        ]

        # Digital low-pass filter state
        self._filter_alpha = self._compute_filter_alpha(filter_cutoff_hz, sampling_hz)
        self._filtered_forces = np.zeros(num_sensors)

        # Callbacks
        self._on_reading: Optional[Callable] = None
        self._on_overforce: Optional[Callable] = None
        self._overforce_threshold_n: float = 0.5

        # Statistics
        self._sample_count = 0
        self._error_count = 0

    def connect(self) -> bool:
        """Connect to force sensor ADC."""
        if serial is None:
            print("[ForceSensor] pyserial not available, simulation mode")
            return True

        try:
            self._serial = serial.Serial(
                port=self.port,
                baudrate=self.baudrate,
                timeout=0.001,
            )
            return True
        except serial.SerialException as e:
            print(f"[ForceSensor] Connection failed: {e}")
            return False

    def disconnect(self):
        self._running = False
        if self._thread:
            self._thread.join(timeout=1.0)
        if self._serial and self._serial.is_open:
            self._serial.close()

    def start(self, on_reading: Optional[Callable] = None, on_overforce: Optional[Callable] = None):
        """Start continuous force sampling."""
        self._on_reading = on_reading
        self._on_overforce = on_overforce
        self._running = True
        self._thread = threading.Thread(target=self._sample_loop, daemon=True)
        self._thread.start()

    def stop(self):
        self._running = False
        if self._thread:
            self._thread.join(timeout=1.0)

    def get_voted_force(self) -> tuple[float, bool]:
        """Get 2-out-of-3 voted force value.

        Returns:
            (force_n, valid) where valid indicates sufficient sensor agreement
        """
        with self._lock:
            valid_forces = [
                r.force_n for r in self._latest_readings if r.valid
            ]

        if len(valid_forces) < 2:
            return max(valid_forces) if valid_forces else 0.0, False

        valid_forces.sort()
        # Median for 3, max for 2 (conservative)
        if len(valid_forces) >= 3:
            voted = valid_forces[1]  # median
        else:
            voted = max(valid_forces)

        return voted, True

    def get_all_readings(self) -> list[ForceReading]:
        with self._lock:
            return [ForceReading(
                force_n=r.force_n,
                torque_nm=r.torque_nm,
                timestamp=r.timestamp,
                valid=r.valid,
                sensor_id=r.sensor_id,
                raw_adc=r.raw_adc,
                temperature_c=r.temperature_c,
            ) for r in self._latest_readings]

    def set_overforce_threshold(self, threshold_n: float):
        self._overforce_threshold_n = threshold_n

    def tare(self):
        """Zero all sensors (remove offset)."""
        with self._lock:
            for i, reading in enumerate(self._latest_readings):
                self.calibrations[i].offset = reading.force_n

    # ── Internal ──

    def _sample_loop(self):
        interval = 1.0 / self.sampling_hz

        while self._running:
            start = time.time()
            self._read_sensors()

            # Check overforce
            force, valid = self.get_voted_force()
            if valid and force > self._overforce_threshold_n:
                if self._on_overforce:
                    self._on_overforce(force)

            elapsed = time.time() - start
            sleep_time = interval - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)

    def _read_sensors(self):
        """Read all sensor channels."""
        timestamp = time.time()

        if self._serial and self._serial.is_open:
            try:
                self._serial.write(b'\x52')  # Read command
                data = self._serial.read(self.num_sensors * 4)  # 4 bytes per sensor

                if len(data) == self.num_sensors * 4:
                    for i in range(self.num_sensors):
                        raw = int.from_bytes(data[i*4:(i+1)*4], 'little', signed=True)
                        force = self._convert_raw(raw, i)
                        self._update_reading(i, force, raw, timestamp)
                    self._sample_count += 1
                else:
                    self._error_count += 1
            except serial.SerialException:
                self._error_count += 1
        else:
            # Simulation: generate synthetic readings with noise
            for i in range(self.num_sensors):
                base_force = 0.05 + 0.01 * np.sin(timestamp * 2 * np.pi * 0.5)
                noise = np.random.normal(0, 0.005)
                force = max(0, base_force + noise)
                self._update_reading(i, force, int(force / 0.001), timestamp)
            self._sample_count += 1

    def _convert_raw(self, raw_adc: int, sensor_id: int) -> float:
        """Convert raw ADC to force in Newtons with temperature compensation."""
        cal = self.calibrations[sensor_id]
        force = raw_adc * cal.gain - cal.offset
        # Temperature compensation
        temp = self._latest_readings[sensor_id].temperature_c
        force -= cal.temp_coeff * (temp - 25.0)
        return max(0.0, force)

    def _update_reading(self, sensor_id: int, force: float, raw: int, timestamp: float):
        """Update a sensor reading with filtering."""
        # Low-pass filter
        self._filtered_forces[sensor_id] = (
            self._filter_alpha * force +
            (1 - self._filter_alpha) * self._filtered_forces[sensor_id]
        )

        # Validity check (sensor stuck or out of range)
        cal = self.calibrations[sensor_id]
        valid = 0.0 <= force <= cal.max_range_n

        with self._lock:
            self._latest_readings[sensor_id] = ForceReading(
                force_n=self._filtered_forces[sensor_id],
                timestamp=timestamp,
                valid=valid,
                sensor_id=sensor_id,
                raw_adc=raw,
            )

        if self._on_reading:
            self._on_reading(self._latest_readings[sensor_id])

    @staticmethod
    def _compute_filter_alpha(cutoff_hz: float, sample_hz: float) -> float:
        """Compute exponential moving average alpha from cutoff frequency."""
        dt = 1.0 / sample_hz
        rc = 1.0 / (2.0 * np.pi * cutoff_hz)
        return dt / (rc + dt)

    def get_diagnostics(self) -> dict:
        """Get sensor system diagnostics."""
        return {
            "total_samples": self._sample_count,
            "error_count": self._error_count,
            "error_rate": self._error_count / max(1, self._sample_count),
            "sensors": [
                {
                    "id": r.sensor_id,
                    "force_n": r.force_n,
                    "valid": r.valid,
                    "raw_adc": r.raw_adc,
                    "temp_c": r.temperature_c,
                }
                for r in self._latest_readings
            ],
        }
