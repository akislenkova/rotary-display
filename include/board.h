// Pin map and display driver for the Elecrow CrowPanel 1.28" Rotary Display.
// Taken from Elecrow's official example:
// https://github.com/Elecrow-RD/CrowPanel-1.28inch-HMI-ESP32-Rotary-Display-240-240-IPS-Round-Touch-Knob-Screen
#pragma once

#define LGFX_USE_V1
#include <LovyanGFX.hpp>

// Power rails: must be driven HIGH or the display stays dark (not in the wiki).
#define PWR_EN_1_PIN 1
#define PWR_EN_2_PIN 2

#define SCREEN_BACKLIGHT_PIN 46
#define POWER_LIGHT_PIN 40  // active LOW

#define ENCODER_A_PIN 45
#define ENCODER_B_PIN 42
#define SWITCH_PIN 41  // knob push button, active LOW

#define LED_PIN 48  // 5x WS2812 ring
#define LED_NUM 5

#define TP_I2C_SDA_PIN 6  // CST816D touch, I2C addr 0x15
#define TP_I2C_SCL_PIN 7
#define TP_INT 5
#define TP_RST 13

// Feetech bus servo (UART). 43/44 are the ESP32-S3's UART0 pins; they're free because
// Serial runs over native USB (ARDUINO_USB_CDC_ON_BOOT=1).
// TODO: confirm against the CrowPanel's UART header; change here if not.
#define SERVO_UART_TX_PIN 43
#define SERVO_UART_RX_PIN 44

// 240x240 round GC9A01 panel over SPI
class LGFX : public lgfx::LGFX_Device {
  lgfx::Panel_GC9A01 _panel;
  lgfx::Bus_SPI _bus;

 public:
  LGFX() {
    {
      auto cfg = _bus.config();
      cfg.spi_host = SPI2_HOST;
      cfg.spi_mode = 0;
      cfg.freq_write = 80000000;
      cfg.freq_read = 20000000;
      cfg.spi_3wire = true;
      cfg.use_lock = true;
      cfg.dma_channel = SPI_DMA_CH_AUTO;
      cfg.pin_sclk = 10;
      cfg.pin_mosi = 11;
      cfg.pin_miso = -1;
      cfg.pin_dc = 3;
      _bus.config(cfg);
      _panel.setBus(&_bus);
    }
    {
      auto cfg = _panel.config();
      cfg.pin_cs = 9;
      cfg.pin_rst = 14;
      cfg.pin_busy = -1;
      cfg.memory_width = 240;
      cfg.memory_height = 240;
      cfg.panel_width = 240;
      cfg.panel_height = 240;
      cfg.readable = false;
      cfg.invert = true;
      cfg.rgb_order = false;
      cfg.bus_shared = false;
      _panel.config(cfg);
    }
    setPanel(&_panel);
  }
};
