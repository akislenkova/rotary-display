// Minimal CST816D capacitive touch driver (I2C on Wire1).
// Based on Elecrow's CST816D.cpp; coordinates map 1:1 to screen pixels.
#pragma once

#include <Arduino.h>
#include <Wire.h>
#include "board.h"

#define CST816D_ADDR 0x15

class Touch {
 public:
  void begin() {
    Wire1.begin(TP_I2C_SDA_PIN, TP_I2C_SCL_PIN);

    // Startup sequence from Elecrow: pulse INT, then hardware reset.
    pinMode(TP_INT, OUTPUT);
    digitalWrite(TP_INT, HIGH);
    delay(1);
    digitalWrite(TP_INT, LOW);
    delay(1);
    pinMode(TP_RST, OUTPUT);
    digitalWrite(TP_RST, LOW);
    delay(10);
    digitalWrite(TP_RST, HIGH);
    delay(300);

    writeReg(0xFE, 0xFF);  // disable auto-sleep so the chip keeps answering
  }

  // Returns true while a finger is down; x/y are screen pixels.
  bool read(int16_t &x, int16_t &y) {
    uint8_t d[5];  // 0x02 = finger count, 0x03..0x06 = X/Y high+low
    if (!readRegs(0x02, d, sizeof(d)) || d[0] == 0) return false;
    x = ((d[1] & 0x0F) << 8) | d[2];
    y = ((d[3] & 0x0F) << 8) | d[4];
    return true;
  }

 private:
  void writeReg(uint8_t reg, uint8_t val) {
    Wire1.beginTransmission(CST816D_ADDR);
    Wire1.write(reg);
    Wire1.write(val);
    Wire1.endTransmission();
  }

  bool readRegs(uint8_t reg, uint8_t *buf, size_t len) {
    Wire1.beginTransmission(CST816D_ADDR);
    Wire1.write(reg);
    if (Wire1.endTransmission(false) != 0) return false;
    if (Wire1.requestFrom((uint8_t)CST816D_ADDR, len) != len) return false;
    for (size_t i = 0; i < len; i++) buf[i] = Wire1.read();
    return true;
  }
};
