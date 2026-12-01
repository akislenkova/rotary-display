/*
 *  OMNITRIX UI — Neuroprosthetic Arm Controller
 *  CrowPanel 1.28" HMI ESP32-S3 Rotary Display
 *
 *  Controls:
 *    Rotary encoder: scroll modes / adjust arm sensitivity / toggle WiFi
 *    Press encoder:  activate mode / go back
 *    Touch:          tap to interact
 *
 *  Modes:
 *    - Home:        Arm status dashboard
 *    - Arm Ctrl:    Adjust prosthetic arm sensitivity (0-100%)
 *    - BLE Link:    Connect to prosthetic arm over BLE
 *    - WiFi/OTA:    Toggle WiFi for firmware updates (off by default)
 *    - Diagnostics: CPU, RAM, temp, servo positions, force sensor
 */

#include <Arduino.h>
#include <lvgl.h>
#include <WiFi.h>
#include <BLEDevice.h>
#include <BLEScan.h>
#include <BLEUtils.h>
#include <WebServer.h>
#include <Update.h>
#include "display_driver.h"
#include "omnitrix_ui.h"

// ── Pin Definitions ─────────────────────────────────────────────────
#define ENC_A    45
#define ENC_B    42
#define ENC_SW   41
#define RGB_LED  48

// ── Display & LVGL ──────────────────────────────────────────────────
static CrowPanel128 display;
static const int SCREEN_W = 240;
static const int SCREEN_H = 240;

static lv_display_t *lv_disp;
static lv_indev_t   *lv_touch_dev;

static uint16_t draw_buf1[SCREEN_W * 40];
static uint16_t draw_buf2[SCREEN_W * 40];

// ── Rotary Encoder ──────────────────────────────────────────────────
static volatile int enc_position = 0;
static volatile int enc_last_a = HIGH;
static unsigned long enc_last_event = 0;
static bool enc_sw_pressed = false;
static unsigned long enc_sw_time = 0;
#define DEBOUNCE_MS    5
#define SW_DEBOUNCE_MS 200

// ── Timers ──────────────────────────────────────────────────────────
static unsigned long sysinfo_timer = 0;
static unsigned long led_timer = 0;
static unsigned long ble_poll_timer = 0;

#define SYSINFO_INTERVAL_MS  1000
#define LED_PULSE_MS         50
#define BLE_POLL_MS          5000

// ── BLE ─────────────────────────────────────────────────────────────
// UUIDs for the prosthetic arm BLE service (placeholder — match your arm's firmware)
#define ARM_SERVICE_UUID        "4fafc201-1fb5-459e-8fcc-c5c9c331914b"
#define ARM_SENSITIVITY_UUID    "beb5483e-36e1-4688-b7f5-ea07361b26a8"
#define ARM_TELEMETRY_UUID      "8c8e4c80-1f4b-4f6e-9e6a-1c7a5c8d9e0f"
#define ARM_BATTERY_UUID        "00002a19-0000-1000-8000-00805f9b34fb"  // Standard Battery Level

static BLEScan *pBLEScan = nullptr;
static BLEClient *pBLEClient = nullptr;
static BLERemoteCharacteristic *pSensitivityChar = nullptr;
static BLERemoteCharacteristic *pTelemetryChar = nullptr;
static bool ble_initialized = false;
static BLEAdvertisedDevice *arm_device = nullptr;

// ── WiFi / OTA ──────────────────────────────────────────────────────
static WebServer *ota_server = nullptr;

// ═══════════════════════════════════════════════════════════════════
//  LVGL CALLBACKS
// ═══════════════════════════════════════════════════════════════════

static void lvgl_flush_cb(lv_display_t *disp, const lv_area_t *area, uint8_t *px_map) {
    uint32_t w = area->x2 - area->x1 + 1;
    uint32_t h = area->y2 - area->y1 + 1;
    display.startWrite();
    display.setAddrWindow(area->x1, area->y1, w, h);
    display.writePixels((uint16_t *)px_map, w * h);
    display.endWrite();
    lv_display_flush_ready(disp);
}

static void lvgl_touch_read_cb(lv_indev_t *indev, lv_indev_data_t *data) {
    uint16_t x, y;
    if (display.getTouch(&x, &y)) {
        data->point.x = x;
        data->point.y = y;
        data->state = LV_INDEV_STATE_PRESSED;
    } else {
        data->state = LV_INDEV_STATE_RELEASED;
    }
}

// ═══════════════════════════════════════════════════════════════════
//  ROTARY ENCODER ISR
// ═══════════════════════════════════════════════════════════════════

static void IRAM_ATTR encoder_isr() {
    unsigned long now = millis();
    if (now - enc_last_event < DEBOUNCE_MS) return;
    enc_last_event = now;

    int a = digitalRead(ENC_A);
    int b = digitalRead(ENC_B);

    if (a != enc_last_a) {
        if (b != a) enc_position++;
        else         enc_position--;
        enc_last_a = a;
    }
}

// ═══════════════════════════════════════════════════════════════════
//  RGB LED (Omnitrix glow)
// ═══════════════════════════════════════════════════════════════════

static void set_led_color(uint8_t r, uint8_t g, uint8_t b) {
    neopixelWrite(RGB_LED, r, g, b);
}

static void update_led_pulse() {
    static uint8_t brightness = 0;
    static int8_t direction = 2;

    brightness += direction;
    if (brightness >= 80 || brightness <= 5) direction = -direction;

    omnitrix_state_t *st = omnitrix_ui_get_state();

    if (st->arm_connection == ARM_CONNECTED) {
        // Steady green pulse when connected
        set_led_color(0, brightness, 0);
    } else if (st->arm_connection == ARM_SCANNING || st->arm_connection == ARM_CONNECTING) {
        // Blue pulse when searching
        set_led_color(0, brightness / 3, brightness);
    } else if (st->mode_active && st->current_mode == MODE_ARM_CONTROL) {
        // Yellow/orange when adjusting sensitivity
        set_led_color(brightness, brightness / 2, 0);
    } else {
        // Default green glow
        set_led_color(0, brightness / 2, 0);
    }
}

// ═══════════════════════════════════════════════════════════════════
//  BLE: PROSTHETIC ARM CONNECTION
// ═══════════════════════════════════════════════════════════════════

// Callback: scan finds a device
class ArmAdvertisedDeviceCallbacks : public BLEAdvertisedDeviceCallbacks {
    void onResult(BLEAdvertisedDevice advertisedDevice) override {
        // Look for our arm's service UUID
        if (advertisedDevice.haveServiceUUID() &&
            advertisedDevice.isAdvertisingService(BLEUUID(ARM_SERVICE_UUID))) {
            Serial.printf("[BLE] Found arm: %s\n", advertisedDevice.toString().c_str());
            arm_device = new BLEAdvertisedDevice(advertisedDevice);
            pBLEScan->stop();
        }
    }
};

static void init_ble() {
    if (ble_initialized) return;
    BLEDevice::init("Omnitrix");
    pBLEScan = BLEDevice::getScan();
    pBLEScan->setAdvertisedDeviceCallbacks(new ArmAdvertisedDeviceCallbacks());
    pBLEScan->setActiveScan(true);
    pBLEScan->setInterval(100);
    pBLEScan->setWindow(99);
    ble_initialized = true;
    Serial.println("[BLE] Initialized");
}

static void start_arm_scan() {
    if (!ble_initialized) init_ble();
    omnitrix_ui_set_arm_connection(ARM_SCANNING, NULL);
    arm_device = nullptr;
    pBLEScan->start(5, false);  // Scan for 5 seconds
    Serial.println("[BLE] Scanning for arm...");
}

static bool connect_to_arm() {
    if (!arm_device) return false;

    omnitrix_ui_set_arm_connection(ARM_CONNECTING, arm_device->getName().c_str());
    Serial.printf("[BLE] Connecting to %s...\n", arm_device->getName().c_str());

    pBLEClient = BLEDevice::createClient();
    if (!pBLEClient->connect(arm_device)) {
        Serial.println("[BLE] Connection failed");
        omnitrix_ui_set_arm_connection(ARM_DISCONNECTED, NULL);
        return false;
    }

    // Get the arm service
    BLERemoteService *pService = pBLEClient->getService(ARM_SERVICE_UUID);
    if (!pService) {
        Serial.println("[BLE] Arm service not found");
        pBLEClient->disconnect();
        omnitrix_ui_set_arm_connection(ARM_DISCONNECTED, NULL);
        return false;
    }

    // Get characteristics
    pSensitivityChar = pService->getCharacteristic(ARM_SENSITIVITY_UUID);
    pTelemetryChar = pService->getCharacteristic(ARM_TELEMETRY_UUID);

    // Try to read battery level (standard BLE battery service)
    BLERemoteService *pBattService = pBLEClient->getService(BLEUUID((uint16_t)0x180F));
    if (pBattService) {
        BLERemoteCharacteristic *pBattChar = pBattService->getCharacteristic(ARM_BATTERY_UUID);
        if (pBattChar && pBattChar->canRead()) {
            uint8_t batt = pBattChar->readUInt8();
            omnitrix_ui_set_arm_battery(batt);
        }
    }

    omnitrix_ui_set_arm_connection(ARM_CONNECTED, arm_device->getName().c_str());
    Serial.println("[BLE] Connected to arm!");
    return true;
}

// Send sensitivity value to the arm over BLE
static void send_sensitivity_to_arm() {
    if (pSensitivityChar && pBLEClient && pBLEClient->isConnected()) {
        uint8_t val = (uint8_t)omnitrix_ui_get_arm_sensitivity();
        pSensitivityChar->writeValue(&val, 1);
    }
}

// Read telemetry from arm (servo positions + force)
static void read_arm_telemetry() {
    if (!pTelemetryChar || !pBLEClient || !pBLEClient->isConnected()) return;
    if (!pTelemetryChar->canRead()) return;

    std::string data = pTelemetryChar->readValue();
    // Expected format: 3 floats (servos) + 1 float (force) = 16 bytes
    if (data.length() >= 16) {
        float *vals = (float *)data.data();
        omnitrix_ui_set_arm_telemetry(vals[0], vals[1], vals[2], vals[3]);
    }
}

// Manage BLE connection state machine
static void ble_connection_loop() {
    omnitrix_state_t *st = omnitrix_ui_get_state();

    // Check if we lost connection
    if (st->arm_connection == ARM_CONNECTED && pBLEClient && !pBLEClient->isConnected()) {
        Serial.println("[BLE] Lost connection to arm");
        omnitrix_ui_set_arm_connection(ARM_DISCONNECTED, NULL);
        pSensitivityChar = nullptr;
        pTelemetryChar = nullptr;
    }

    // Auto-scan on boot if not connected
    if (st->arm_connection == ARM_DISCONNECTED && st->ble_on) {
        start_arm_scan();
    }

    // After scan completes, try to connect if we found the arm
    if (st->arm_connection == ARM_SCANNING && arm_device) {
        connect_to_arm();
    }

    // Poll telemetry when connected
    if (st->arm_connection == ARM_CONNECTED) {
        read_arm_telemetry();
    }
}

// ═══════════════════════════════════════════════════════════════════
//  WIFI / OTA
// ═══════════════════════════════════════════════════════════════════

static const char *ota_page = R"(
<html><body style='background:#0a0a0a;color:#00ff41;font-family:monospace;text-align:center;padding:40px'>
<h2>OMNITRIX OTA Update</h2>
<form method='POST' action='/update' enctype='multipart/form-data'>
<input type='file' name='firmware' accept='.bin' style='color:#00ff41'><br><br>
<input type='submit' value='Upload Firmware' style='background:#003b00;color:#00ff41;padding:10px 20px;border:1px solid #00ff41;cursor:pointer'>
</form></body></html>
)";

static void start_wifi_ap() {
    WiFi.mode(WIFI_AP);
    WiFi.softAP("Omnitrix-Config", "neuropro123");
    Serial.printf("[WiFi] AP started: 192.168.4.1\n");

    // Start simple OTA web server
    if (!ota_server) {
        ota_server = new WebServer(80);

        ota_server->on("/", HTTP_GET, []() {
            ota_server->send(200, "text/html", ota_page);
        });

        ota_server->on("/update", HTTP_POST,
            // On completion
            []() {
                ota_server->send(200, "text/plain",
                    Update.hasError() ? "FAIL" : "OK — rebooting...");
                delay(1000);
                ESP.restart();
            },
            // On upload
            []() {
                HTTPUpload &upload = ota_server->upload();
                if (upload.status == UPLOAD_FILE_START) {
                    Serial.printf("[OTA] Receiving: %s\n", upload.filename.c_str());
                    if (!Update.begin(UPDATE_SIZE_UNKNOWN)) {
                        Update.printError(Serial);
                    }
                } else if (upload.status == UPLOAD_FILE_WRITE) {
                    if (Update.write(upload.buf, upload.currentSize) != upload.currentSize) {
                        Update.printError(Serial);
                    }
                    // Update progress on display
                    int progress = (Update.progress() * 100) / Update.size();
                    omnitrix_ui_set_ota_progress(progress);
                } else if (upload.status == UPLOAD_FILE_END) {
                    if (Update.end(true)) {
                        Serial.printf("[OTA] Success: %u bytes\n", upload.totalSize);
                        omnitrix_ui_set_ota_progress(100);
                    } else {
                        Update.printError(Serial);
                    }
                }
            }
        );

        ota_server->begin();
    }
}

static void stop_wifi() {
    if (ota_server) {
        ota_server->stop();
        delete ota_server;
        ota_server = nullptr;
    }
    WiFi.softAPdisconnect(true);
    WiFi.mode(WIFI_OFF);
    Serial.println("[WiFi] OFF");
}

// ═══════════════════════════════════════════════════════════════════
//  SYSTEM INFO
// ═══════════════════════════════════════════════════════════════════

static void update_sysinfo() {
    omnitrix_ui_update_system_info(
        getCpuFrequencyMhz(),
        ESP.getFreeHeap(),
        millis() / 1000,
        temperatureRead()
    );
    omnitrix_ui_refresh_active_mode();
}

// ═══════════════════════════════════════════════════════════════════
//  ENCODER PROCESSING
// ═══════════════════════════════════════════════════════════════════

static void process_encoder() {
    // Rotation
    static int last_pos = 0;
    int pos = enc_position;
    int delta = pos - last_pos;

    if (delta != 0) {
        last_pos = pos;
        if (delta > 0) omnitrix_ui_next_mode();
        else           omnitrix_ui_prev_mode();

        // If adjusting sensitivity while connected, send to arm
        omnitrix_state_t *st = omnitrix_ui_get_state();
        if (st->mode_active && st->current_mode == MODE_ARM_CONTROL &&
            st->arm_connection == ARM_CONNECTED) {
            send_sensitivity_to_arm();
        }
    }

    // Button press
    bool sw = !digitalRead(ENC_SW);
    unsigned long now = millis();

    if (sw && !enc_sw_pressed && (now - enc_sw_time > SW_DEBOUNCE_MS)) {
        enc_sw_pressed = true;
        enc_sw_time = now;

        omnitrix_state_t *st = omnitrix_ui_get_state();
        if (st->mode_active) {
            omnitrix_ui_back_to_selector();
        } else {
            omnitrix_ui_activate_mode();
        }
    }
    if (!sw) {
        enc_sw_pressed = false;
    }
}

// ═══════════════════════════════════════════════════════════════════
//  WIFI STATE MANAGEMENT
// ═══════════════════════════════════════════════════════════════════

static bool last_wifi_state = false;

static void manage_wifi() {
    omnitrix_state_t *st = omnitrix_ui_get_state();

    if (st->wifi_on && !last_wifi_state) {
        start_wifi_ap();
        last_wifi_state = true;
    } else if (!st->wifi_on && last_wifi_state) {
        stop_wifi();
        last_wifi_state = false;
    }

    // Handle OTA server requests when WiFi is on
    if (st->wifi_on && ota_server) {
        ota_server->handleClient();
    }
}

// ═══════════════════════════════════════════════════════════════════
//  SETUP
// ═══════════════════════════════════════════════════════════════════

void setup() {
    Serial.begin(115200);
    Serial.println("\n[OMNITRIX] Booting...");

    // GPIO
    pinMode(ENC_A, INPUT_PULLUP);
    pinMode(ENC_B, INPUT_PULLUP);
    pinMode(ENC_SW, INPUT_PULLUP);
    attachInterrupt(digitalPinToInterrupt(ENC_A), encoder_isr, CHANGE);

    // Display
    display.init();
    display.setRotation(0);
    display.setBrightness(200);
    display.fillScreen(TFT_BLACK);

    // LVGL
    lv_init();
    lv_disp = lv_display_create(SCREEN_W, SCREEN_H);
    lv_display_set_flush_cb(lv_disp, lvgl_flush_cb);
    lv_display_set_buffers(lv_disp, draw_buf1, draw_buf2,
                           sizeof(draw_buf1), LV_DISPLAY_RENDER_MODE_PARTIAL);

    lv_touch_dev = lv_indev_create();
    lv_indev_set_type(lv_touch_dev, LV_INDEV_TYPE_POINTER);
    lv_indev_set_read_cb(lv_touch_dev, lvgl_touch_read_cb);

    // WiFi OFF by default (user toggles it on from the WiFi/OTA screen)
    WiFi.mode(WIFI_OFF);
    Serial.println("[WiFi] Off (enable from WiFi/OTA screen)");

    // BLE always on (primary link to prosthetic arm)
    init_ble();

    // Build UI
    omnitrix_ui_init();
    Serial.println("[OMNITRIX] UI initialized");

    // Boot LED flash
    for (int i = 0; i < 3; i++) {
        set_led_color(0, 60, 0);
        delay(100);
        set_led_color(0, 0, 0);
        delay(100);
    }

    Serial.println("[OMNITRIX] Ready.");
}

// ═══════════════════════════════════════════════════════════════════
//  MAIN LOOP
// ═══════════════════════════════════════════════════════════════════

void loop() {
    unsigned long now = millis();

    // Process rotary encoder input
    process_encoder();

    // LVGL tick & render
    lv_tick_inc(5);
    lv_timer_handler();

    // BLE connection management
    if (now - ble_poll_timer > BLE_POLL_MS) {
        ble_poll_timer = now;
        ble_connection_loop();
    }

    // WiFi / OTA management
    manage_wifi();

    // System info updates
    if (now - sysinfo_timer > SYSINFO_INTERVAL_MS) {
        sysinfo_timer = now;
        update_sysinfo();
    }

    // LED pulse
    if (now - led_timer > LED_PULSE_MS) {
        led_timer = now;
        update_led_pulse();
    }

    delay(5);
}
