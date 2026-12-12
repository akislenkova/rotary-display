// Gesture selector for the prosthetic hand.
// Turn the knob to preview a gesture, press the knob (or tap the screen) to apply it.
// The screen shows which fingers flex; the 5 LEDs mirror the active gesture (one per finger),
// pulse cyan while previewing an unapplied gesture, and flash on apply (see ledfx.h).
#include <Arduino.h>
#include <Adafruit_NeoPixel.h>
#include "board.h"
#include "gestures.h"
#include "touch.h"
#include "ledfx.h"
#include "feetech.h"

LGFX gfx;
LGFX_Sprite canvas(&gfx);  // off-screen buffer (in PSRAM) for flicker-free redraws
Touch touch;
Adafruit_NeoPixel leds(LED_NUM, LED_PIN, NEO_GRB + NEO_KHZ800);
LedFx ledFx(leds);
FeetechBus servoBus(Serial1);

// IDs of the servos on the bus; they all move in tandem. New servos ship as ID 1:
// renumber them with the "setid" serial command (see handleSerialCommand) before chaining.
const uint8_t kServoIds[] = {1, 2};

// SCS0018 servo positions (0..1023, 511 = centre). Tune these on the real hand.
const uint16_t kServoOpenPos = 300;
const uint16_t kServoFistPos = 700;

// --- Encoder (quadrature, decoded in an interrupt) ---
static const int8_t kTransition[16] = {0, -1, 1, 0, 1, 0, 0, -1, -1, 0, 0, 1, 0, 1, -1, 0};
static volatile uint8_t encState = 0;
static volatile int32_t encQuarterSteps = 0;  // 4 quarter-steps = 1 detent
static portMUX_TYPE encMux = portMUX_INITIALIZER_UNLOCKED;

void IRAM_ATTR encoderISR() {
  uint8_t s = (digitalRead(ENCODER_A_PIN) << 1) | digitalRead(ENCODER_B_PIN);
  portENTER_CRITICAL_ISR(&encMux);
  encQuarterSteps += kTransition[(encState << 2) | s];
  encState = s;
  portEXIT_CRITICAL_ISR(&encMux);
}

// Returns whole detents turned since the last call.
int32_t readDetents() {
  portENTER_CRITICAL(&encMux);
  int32_t d = encQuarterSteps / 4;
  encQuarterSteps -= d * 4;
  portEXIT_CRITICAL(&encMux);
  return d;
}

// --- App state ---
int previewIdx = 0;  // gesture shown on screen
int activeIdx = 0;   // gesture the hand is actually doing; starts open (safe default)

const uint16_t kAccent = TFT_CYAN;
const uint16_t kActiveColor = TFT_GREEN;
const uint16_t kIdleFinger = 0x52AA;  // grey
const uint16_t kPalm = 0x3186;        // dark grey

void moveAllServos(uint16_t position) {
  for (uint8_t id : kServoIds) servoBus.moveTo(id, position);
}

// Tell the hand which gesture to perform: moves the Feetech servos for open/fist
// (other gestures leave them where they are) and logs one line over USB serial,
// e.g. "GESTURE pencil 60 60 60 100 100" (flex per finger: thumb index middle ring pinky).
void sendToHand(const Gesture &g) {
  if (strcmp(g.id, "open") == 0) moveAllServos(kServoOpenPos);
  else if (strcmp(g.id, "fist") == 0) moveAllServos(kServoFistPos);
  Serial.printf("GESTURE %s", g.id);
  for (int f = 0; f < NUM_FINGERS; f++) Serial.printf(" %d", g.flex[f]);
  Serial.println();
}

// Simple front-view hand: palm + 4 vertical fingers + sideways thumb.
// Fingers shrink as they flex and turn the accent color.
void drawHand(const Gesture &g, uint16_t color) {
  const int palmX = 85, palmY = 112, palmW = 70, palmH = 52;
  const int fingerW = 14, fingerGap = 4, fingerLen = 48;

  canvas.fillRoundRect(palmX, palmY, palmW, palmH, 10, kPalm);

  for (int f = INDEX; f <= PINKY; f++) {
    int len = fingerLen - fingerLen * 8 / 10 * g.flex[f] / 100;  // curled finger keeps 20% length
    int x = palmX + 2 + (f - INDEX) * (fingerW + fingerGap);
    canvas.fillRoundRect(x, palmY - len + 4, fingerW, len, 6, g.flex[f] ? color : kIdleFinger);
  }

  const int thumbLen = 34;
  int len = thumbLen - thumbLen * 7 / 10 * g.flex[THUMB] / 100;
  canvas.fillRoundRect(palmX - len + 4, palmY + 22, len, 14, 6, g.flex[THUMB] ? color : kIdleFinger);
}

void draw() {
  const Gesture &g = kGestures[previewIdx];
  bool isActive = previewIdx == activeIdx;
  uint16_t color = isActive ? kActiveColor : kAccent;

  canvas.fillScreen(TFT_BLACK);
  if (isActive) canvas.drawArc(120, 120, 119, 115, 0, 360, kActiveColor);

  // Position dots along the top edge, one per gesture
  for (int i = 0; i < kNumGestures; i++) {
    int x = 120 + (i * 2 - (kNumGestures - 1)) * 8;
    canvas.fillCircle(x, 26, i == previewIdx ? 4 : 2, i == previewIdx ? color : kIdleFinger);
  }

  drawHand(g, color);

  canvas.setTextDatum(middle_center);
  canvas.setFont(&fonts::FreeSansBold12pt7b);
  canvas.setTextColor(TFT_WHITE);
  canvas.drawString(g.name, 120, 190);
  canvas.setFont(&fonts::FreeSans9pt7b);
  canvas.setTextColor(isActive ? kActiveColor : TFT_DARKGREY);
  canvas.drawString(isActive ? "ACTIVE" : "press to apply", 120, 214);
  canvas.pushSprite(0, 0);
}

// USB serial commands (type in the serial monitor, end with Enter):
//   setid <old> <new>   renumber a servo, e.g. "setid 1 2". Connect ONLY that servo first.
void handleSerialCommand(const String &line) {
  int oldId, newId;
  if (sscanf(line.c_str(), "setid %d %d", &oldId, &newId) == 2) {
    if (oldId < 0 || oldId > 253 || newId < 0 || newId > 253) {
      Serial.println("setid: IDs must be 0..253");
      return;
    }
    servoBus.setId(oldId, newId);
    Serial.printf("setid: servo %d -> %d (unverified, test by moving it)\n", oldId, newId);
  } else {
    Serial.println("commands: setid <old> <new>");
  }
}

void pollSerial() {
  static String line;
  while (Serial.available()) {
    char c = Serial.read();
    if (c == '\n' || c == '\r') {
      line.trim();
      if (line.length()) handleSerialCommand(line);
      line = "";
    } else if (line.length() < 64) {
      line += c;
    }
  }
}

void applyPreview() {
  activeIdx = previewIdx;
  sendToHand(kGestures[activeIdx]);
  ledFx.setActive(kGestures[activeIdx]);
}

void setup() {
  Serial.begin(115200);

  pinMode(PWR_EN_1_PIN, OUTPUT);
  digitalWrite(PWR_EN_1_PIN, HIGH);
  pinMode(PWR_EN_2_PIN, OUTPUT);
  digitalWrite(PWR_EN_2_PIN, HIGH);
  pinMode(POWER_LIGHT_PIN, OUTPUT);
  digitalWrite(POWER_LIGHT_PIN, LOW);

  gfx.init();
  gfx.fillScreen(TFT_BLACK);
  canvas.setPsram(true);
  canvas.setColorDepth(16);
  canvas.createSprite(240, 240);

  ledcAttach(SCREEN_BACKLIGHT_PIN, 5000, 8);
  ledcWrite(SCREEN_BACKLIGHT_PIN, 200);  // 0..255

  pinMode(ENCODER_A_PIN, INPUT);
  pinMode(ENCODER_B_PIN, INPUT);
  pinMode(SWITCH_PIN, INPUT_PULLUP);
  encState = (digitalRead(ENCODER_A_PIN) << 1) | digitalRead(ENCODER_B_PIN);
  attachInterrupt(digitalPinToInterrupt(ENCODER_A_PIN), encoderISR, CHANGE);
  attachInterrupt(digitalPinToInterrupt(ENCODER_B_PIN), encoderISR, CHANGE);

  touch.begin();

  ledFx.begin();  // starts the boot rainbow sweep
  ledFx.setPreview(kGestures[previewIdx]);

  servoBus.begin(SERVO_UART_RX_PIN, SERVO_UART_TX_PIN);
  applyPreview();  // put the hand in a known state (open) on boot
  draw();
}

void loop() {
  bool changed = false;

  // Knob: step through gestures (wraps around)
  int32_t d = readDetents();
  if (d != 0) {
    previewIdx = ((previewIdx + d) % kNumGestures + kNumGestures) % kNumGestures;
    ledFx.setPreview(kGestures[previewIdx]);
    changed = true;
  }

  // Button: debounced press applies the previewed gesture
  static bool lastPressed = false;
  static uint32_t lastChange = 0;
  bool pressed = digitalRead(SWITCH_PIN) == LOW;
  if (pressed != lastPressed && millis() - lastChange > 30) {
    lastChange = millis();
    lastPressed = pressed;
    if (pressed) {
      applyPreview();
      changed = true;
    }
  }

  // Touch: a short tap anywhere also applies
  static uint32_t lastTouchPoll = 0;
  static bool wasTouched = false;
  static uint32_t touchStart = 0;
  if (millis() - lastTouchPoll >= 20) {
    lastTouchPoll = millis();
    int16_t tx, ty;
    bool touched = touch.read(tx, ty);
    if (touched && !wasTouched) touchStart = millis();
    if (!touched && wasTouched && millis() - touchStart < 400) {
      applyPreview();
      changed = true;
    }
    wasTouched = touched;
  }

  pollSerial();

  if (changed) draw();
  ledFx.update();
  delay(5);
}
