// LED ring effects (5x WS2812, one LED per finger: thumb..pinky).
// Non-blocking: call update() every loop; it never delays, so the knob/touch stay responsive.
//
//   Boot     rainbow dot sweeps around the ring twice
//   Apply    ring flashes white 3x, then settles on the active gesture
//   Active   steady green, brightness = finger flex
//   Preview  (knob turned to a gesture that isn't applied yet) cyan pattern that pulses
#pragma once

#include <Arduino.h>
#include <Adafruit_NeoPixel.h>
#include "board.h"
#include "gestures.h"

class LedFx {
 public:
  // Tweak these to taste.
  static const uint8_t kBrightness = 30;       // global ring brightness, 0..255
  static const uint16_t kBootStepMs = 70;      // boot sweep speed per LED
  static const uint8_t kBootLaps = 2;
  static const uint16_t kFlashMs = 90;         // on/off time of each apply flash
  static const uint8_t kFlashCount = 3;
  static const uint16_t kPulsePeriodMs = 1200; // preview breathing period
  static const uint8_t kMinLevel = 20;         // straight fingers glow faintly instead of going dark

  explicit LedFx(Adafruit_NeoPixel &strip) : strip_(strip) {}

  void begin() {
    strip_.begin();
    strip_.setBrightness(kBrightness);
    strip_.show();
    start(BOOT);
  }

  // Gesture just applied: flash, then show it steady.
  void setActive(const Gesture &g) {
    active_ = &g;
    if (anim_ != BOOT) start(FLASH);  // don't cut the boot sweep short
  }

  // Gesture currently shown on screen (may differ from the active one).
  void setPreview(const Gesture &g) { preview_ = &g; }

  void update() {
    uint32_t now = millis();
    if (now - lastFrame_ < 15) return;  // ~60 fps is plenty
    lastFrame_ = now;
    uint32_t t = now - animStart_;

    switch (anim_) {
      case BOOT: {
        uint32_t step = t / kBootStepMs;
        if (step >= (uint32_t)LED_NUM * kBootLaps) { anim_ = NONE; break; }
        strip_.clear();
        uint16_t hue = step * 65536UL / (LED_NUM * kBootLaps);
        strip_.setPixelColor(step % LED_NUM, strip_.gamma32(strip_.ColorHSV(hue)));
        strip_.show();
        return;
      }
      case FLASH: {
        uint32_t phase = t / kFlashMs;
        if (phase >= kFlashCount * 2u) { anim_ = NONE; break; }
        strip_.fill(phase % 2 == 0 ? strip_.Color(255, 255, 255) : 0);
        strip_.show();
        return;
      }
      case NONE:
        break;
    }

    if (!active_) return;
    bool previewing = preview_ && preview_ != active_;
    if (previewing) {
      // Breathe between 15% and 100% (sine wave).
      float s = 0.5f + 0.5f * sinf(2 * PI * (now % kPulsePeriodMs) / kPulsePeriodMs);
      showGesture(*preview_, 0, 200, 255, 0.15f + 0.85f * s);
    } else {
      showGesture(*active_, 0, 255, 0, 1.0f);
    }
  }

 private:
  enum Anim { NONE, BOOT, FLASH };

  void start(Anim a) {
    anim_ = a;
    animStart_ = millis();
    lastFrame_ = 0;  // draw the first frame right away
  }

  // Each finger's LED: color scaled by its flex (with a small floor) and by `scale`.
  void showGesture(const Gesture &g, uint8_t r, uint8_t gr, uint8_t b, float scale) {
    for (int f = 0; f < NUM_FINGERS && f < LED_NUM; f++) {
      float level = (kMinLevel + (255 - kMinLevel) * g.flex[f] / 100) / 255.0f * scale;
      strip_.setPixelColor(f, r * level, gr * level, b * level);
    }
    strip_.show();
  }

  Adafruit_NeoPixel &strip_;
  const Gesture *active_ = nullptr;
  const Gesture *preview_ = nullptr;
  Anim anim_ = NONE;
  uint32_t animStart_ = 0;
  uint32_t lastFrame_ = 0;
};
