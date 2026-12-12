// Minimal Feetech SCS-series bus driver (e.g. SCS0018, SCS0009, SCS15), write-only.
// One UART drives every servo on the bus; each command is addressed to a servo ID.
// Packet: FF FF <id> <len> <instr> <params...> <checksum>, checksum = ~(id + len + instr + params).
// SCS servos send 16-bit values big-endian (high byte first) and use a 0..1023 position range.
// The servo's single data wire is half-duplex; wire it through a Feetech URT-1 / bus-servo
// driver board (or a 74HC126-style buffer). Since we never read back, TX alone is enough.
#pragma once

#include <Arduino.h>

class FeetechBus {
 public:
  static const uint8_t kBroadcastId = 0xFE;  // every servo obeys, none reply

  explicit FeetechBus(HardwareSerial &port) : _port(port) {}

  // Feetech SCS servos ship at 1 Mbps.
  void begin(int8_t rxPin, int8_t txPin, uint32_t baud = 1000000) {
    _port.begin(baud, SERIAL_8N1, rxPin, txPin);
  }

  void setTorque(uint8_t id, bool on) {
    uint8_t p[] = {kRegTorqueEnable, on ? (uint8_t)1 : (uint8_t)0};
    send(id, kInstrWrite, p, sizeof(p));
  }

  // position: 0..1023 (511 = centre). speed: 0 = max, otherwise higher = faster.
  void moveTo(uint8_t id, uint16_t position, uint16_t speed = 1000) {
    if (position > 1023) position = 1023;
    // Write 6 bytes starting at GOAL_POSITION (42): goal pos, goal time (0 = unused), goal speed.
    uint8_t p[] = {kRegGoalPosition,
                   (uint8_t)(position >> 8), (uint8_t)(position & 0xFF),
                   0, 0,
                   (uint8_t)(speed >> 8), (uint8_t)(speed & 0xFF)};
    send(id, kInstrWrite, p, sizeof(p));
  }

  // Permanently renumber a servo (stored in its EEPROM). Connect ONLY that servo when doing
  // this: with several servos sharing oldId, they would all be renumbered.
  void setId(uint8_t oldId, uint8_t newId) {
    uint8_t unlock[] = {kRegLock, 0};
    send(oldId, kInstrWrite, unlock, sizeof(unlock));
    delay(10);
    uint8_t id[] = {kRegId, newId};
    send(oldId, kInstrWrite, id, sizeof(id));
    delay(10);
    uint8_t lock[] = {kRegLock, 1};
    send(newId, kInstrWrite, lock, sizeof(lock));
    delay(10);
  }

 private:
  static const uint8_t kInstrWrite = 0x03;
  static const uint8_t kRegId = 5;
  static const uint8_t kRegTorqueEnable = 40;
  static const uint8_t kRegGoalPosition = 42;  // followed by goal time (44), goal speed (46)
  static const uint8_t kRegLock = 48;          // 0 = EEPROM writable, 1 = locked

  void send(uint8_t id, uint8_t instr, const uint8_t *params, uint8_t n) {
    uint8_t len = n + 2;
    uint8_t sum = id + len + instr;
    for (uint8_t i = 0; i < n; i++) sum += params[i];

    uint8_t header[] = {0xFF, 0xFF, id, len, instr};
    _port.write(header, sizeof(header));
    _port.write(params, n);
    _port.write((uint8_t)~sum);
    _port.flush();
  }

  HardwareSerial &_port;
};
