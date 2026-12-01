"""
Hardware Communication Protocols
=================================
Framing, checksumming, and retry logic for serial and CAN bus
communication with motor controllers and sensor ADCs.
"""

from __future__ import annotations

import struct
import time
from dataclasses import dataclass
from typing import Optional

try:
    import serial
except ImportError:
    serial = None


@dataclass
class Packet:
    """A framed communication packet."""
    command_id: int
    payload: bytes
    timestamp: float = 0.0
    sequence: int = 0

    HEADER = 0xAA
    FOOTER = 0x55

    def encode(self) -> bytes:
        """Encode packet to wire format: [HEADER][SEQ][CMD][LEN][PAYLOAD][CRC][FOOTER]"""
        body = struct.pack("<BBB", self.sequence & 0xFF, self.command_id, len(self.payload))
        body += self.payload
        crc = self._crc8(body)
        return bytes([self.HEADER]) + body + bytes([crc, self.FOOTER])

    @classmethod
    def decode(cls, data: bytes) -> Optional["Packet"]:
        """Decode packet from wire format. Returns None on invalid frame."""
        if len(data) < 6 or data[0] != cls.HEADER or data[-1] != cls.FOOTER:
            return None
        seq, cmd, length = struct.unpack("<BBB", data[1:4])
        if len(data) != 4 + length + 2:  # header(1) + seq/cmd/len(3) + payload + crc(1) + footer(1)
            return None
        payload = data[4 : 4 + length]
        crc_received = data[4 + length]
        crc_computed = cls._crc8(data[1 : 4 + length])
        if crc_received != crc_computed:
            return None
        return cls(command_id=cmd, payload=payload, sequence=seq, timestamp=time.time())

    @staticmethod
    def _crc8(data: bytes) -> int:
        """CRC-8/MAXIM for error detection."""
        crc = 0x00
        for byte in data:
            crc ^= byte
            for _ in range(8):
                if crc & 0x80:
                    crc = (crc << 1) ^ 0x31
                else:
                    crc <<= 1
                crc &= 0xFF
        return crc


class SerialBus:
    """Reliable serial communication with retry and timeout handling."""

    def __init__(
        self,
        port: str = "/dev/ttyUSB0",
        baudrate: int = 115200,
        timeout_s: float = 0.05,
        max_retries: int = 3,
    ):
        self.port = port
        self.baudrate = baudrate
        self.timeout = timeout_s
        self.max_retries = max_retries
        self._serial: Optional[serial.Serial] = None
        self._sequence = 0
        self._tx_count = 0
        self._rx_count = 0
        self._error_count = 0

    def open(self) -> bool:
        if serial is None:
            return False
        try:
            self._serial = serial.Serial(
                port=self.port,
                baudrate=self.baudrate,
                timeout=self.timeout,
                write_timeout=self.timeout,
            )
            self._serial.reset_input_buffer()
            return True
        except serial.SerialException:
            return False

    def close(self):
        if self._serial and self._serial.is_open:
            self._serial.close()

    def send(self, command_id: int, payload: bytes = b"") -> bool:
        """Send a packet with framing."""
        if not self._serial or not self._serial.is_open:
            return False
        packet = Packet(command_id=command_id, payload=payload, sequence=self._sequence)
        self._sequence = (self._sequence + 1) & 0xFF
        try:
            self._serial.write(packet.encode())
            self._tx_count += 1
            return True
        except serial.SerialException:
            self._error_count += 1
            return False

    def receive(self) -> Optional[Packet]:
        """Receive and decode a packet."""
        if not self._serial or not self._serial.is_open:
            return None
        try:
            # Read until we find a header byte
            header = self._serial.read(1)
            if not header or header[0] != Packet.HEADER:
                return None
            # Read seq, cmd, length
            header_data = self._serial.read(3)
            if len(header_data) < 3:
                return None
            length = header_data[2]
            # Read payload + crc + footer
            remaining = self._serial.read(length + 2)
            if len(remaining) < length + 2:
                return None
            full = bytes([Packet.HEADER]) + header_data + remaining
            packet = Packet.decode(full)
            if packet:
                self._rx_count += 1
            else:
                self._error_count += 1
            return packet
        except serial.SerialException:
            self._error_count += 1
            return None

    def send_and_receive(
        self, command_id: int, payload: bytes = b""
    ) -> Optional[Packet]:
        """Send a command and wait for response, with retries."""
        for attempt in range(self.max_retries):
            if self.send(command_id, payload):
                response = self.receive()
                if response is not None:
                    return response
            time.sleep(0.001 * (attempt + 1))
        self._error_count += 1
        return None

    @property
    def diagnostics(self) -> dict:
        return {
            "tx_count": self._tx_count,
            "rx_count": self._rx_count,
            "error_count": self._error_count,
            "error_rate": self._error_count / max(1, self._tx_count),
            "connected": self._serial is not None and self._serial.is_open,
        }
