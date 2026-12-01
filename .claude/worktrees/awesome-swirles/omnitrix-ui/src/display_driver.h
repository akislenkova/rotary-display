#ifndef DISPLAY_DRIVER_H
#define DISPLAY_DRIVER_H

#include <LovyanGFX.hpp>

// CrowPanel 1.28" GC9A01 round display configuration
class CrowPanel128 : public lgfx::LGFX_Device {
    lgfx::Panel_GC9A01 _panel;
    lgfx::Bus_SPI _bus;
    lgfx::Light_PWM _light;
    lgfx::Touch_CST816S _touch;

public:
    CrowPanel128() {
        // SPI bus
        auto bus_cfg = _bus.config();
        bus_cfg.spi_host = SPI2_HOST;
        bus_cfg.spi_mode = 0;
        bus_cfg.freq_write = 80000000;
        bus_cfg.freq_read = 16000000;
        bus_cfg.pin_sclk = 10;
        bus_cfg.pin_mosi = 11;
        bus_cfg.pin_miso = -1;
        bus_cfg.pin_dc = 3;
        _bus.config(bus_cfg);
        _panel.setBus(&_bus);

        // Panel
        auto panel_cfg = _panel.config();
        panel_cfg.pin_cs = 9;
        panel_cfg.pin_rst = 14;
        panel_cfg.pin_busy = -1;
        panel_cfg.memory_width = 240;
        panel_cfg.memory_height = 240;
        panel_cfg.panel_width = 240;
        panel_cfg.panel_height = 240;
        panel_cfg.offset_x = 0;
        panel_cfg.offset_y = 0;
        panel_cfg.offset_rotation = 0;
        panel_cfg.readable = false;
        panel_cfg.invert = true;
        panel_cfg.rgb_order = false;
        panel_cfg.dlen_16bit = false;
        panel_cfg.bus_shared = false;
        _panel.config(panel_cfg);

        // Backlight
        auto light_cfg = _light.config();
        light_cfg.pin_bl = 46;
        light_cfg.invert = false;
        light_cfg.freq = 44100;
        light_cfg.pwm_channel = 7;
        _light.config(light_cfg);
        _panel.setLight(&_light);

        // Touch (CST816D over I2C)
        auto touch_cfg = _touch.config();
        touch_cfg.x_min = 0;
        touch_cfg.x_max = 240;
        touch_cfg.y_min = 0;
        touch_cfg.y_max = 240;
        touch_cfg.pin_int = 5;
        touch_cfg.pin_rst = 13;
        touch_cfg.bus_shared = false;
        touch_cfg.offset_rotation = 0;
        touch_cfg.i2c_port = 0;
        touch_cfg.i2c_addr = 0x15;
        touch_cfg.pin_sda = 6;
        touch_cfg.pin_scl = 7;
        touch_cfg.freq = 400000;
        _touch.config(touch_cfg);
        _panel.setTouch(&_touch);

        setPanel(&_panel);
    }
};

#endif // DISPLAY_DRIVER_H
