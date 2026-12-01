#ifndef OMNITRIX_UI_H
#define OMNITRIX_UI_H

#include <lvgl.h>

// ── Omnitrix Color Palette ──────────────────────────────────────────
#define OMNI_GREEN       lv_color_hex(0x00FF41)   // Primary neon green
#define OMNI_GREEN_DIM   lv_color_hex(0x008F11)   // Dimmed green
#define OMNI_GREEN_DARK  lv_color_hex(0x003B00)   // Dark green
#define OMNI_BLACK       lv_color_hex(0x0A0A0A)   // Near-black background
#define OMNI_DARK_GRAY   lv_color_hex(0x1A1A1A)   // Panel background
#define OMNI_GRAY        lv_color_hex(0x333333)   // Borders
#define OMNI_WHITE       lv_color_hex(0xCCFFCC)   // Green-tinted white
#define OMNI_RED         lv_color_hex(0xFF2222)   // Alert/disconnect
#define OMNI_YELLOW      lv_color_hex(0xFFCC00)   // Warning
#define OMNI_BLUE        lv_color_hex(0x41CCFF)   // BLE accent

// ── Modes ───────────────────────────────────────────────────────────
typedef enum {
    MODE_HOME = 0,
    MODE_ARM_CONTROL,
    MODE_BLE_CONNECT,
    MODE_WIFI_OTA,
    MODE_DIAGNOSTICS,
    MODE_COUNT
} omnitrix_mode_t;

// Mode metadata
typedef struct {
    const char *name;
    const char *icon;
    lv_color_t accent;
} mode_info_t;

static const mode_info_t MODE_INFO[MODE_COUNT] = {
    {"HOME",        LV_SYMBOL_HOME,       {.red=0x00, .green=0xFF, .blue=0x41}},
    {"ARM CTRL",    LV_SYMBOL_SETTINGS,   {.red=0xFF, .green=0xCC, .blue=0x00}},
    {"BLE LINK",    LV_SYMBOL_BLUETOOTH,  {.red=0x41, .green=0xCC, .blue=0xFF}},
    {"WiFi/OTA",    LV_SYMBOL_WIFI,       {.red=0x00, .green=0xFF, .blue=0x41}},
    {"DIAG",        LV_SYMBOL_CHARGE,     {.red=0xCC, .green=0xFF, .blue=0xCC}},
};

// ── BLE Arm Connection State ────────────────────────────────────────
typedef enum {
    ARM_DISCONNECTED = 0,
    ARM_SCANNING,
    ARM_CONNECTING,
    ARM_CONNECTED,
} arm_conn_state_t;

// ── UI State ────────────────────────────────────────────────────────
typedef struct {
    omnitrix_mode_t current_mode;
    omnitrix_mode_t selected_mode;
    bool mode_active;               // true = inside a mode screen

    // Arm
    int arm_sensitivity;            // 0-100%
    arm_conn_state_t arm_connection;
    char arm_device_name[32];       // Name of connected arm device
    int arm_battery;                // 0-100%, -1 = unknown

    // Servo/sensor readouts (received over BLE from arm)
    float servo_positions[3];       // 3 servo channels (degrees)
    float force_sensor;             // Force sensor reading (Newtons)

    // Connectivity
    bool ble_on;
    bool wifi_on;
    bool ota_in_progress;
    int  ota_progress;              // 0-100%

    // System
    int cpu_mhz;
    int free_heap_kb;
    int uptime_sec;
    float temp_c;
} omnitrix_state_t;

// ── Public API ──────────────────────────────────────────────────────
void omnitrix_ui_init(void);
void omnitrix_ui_next_mode(void);
void omnitrix_ui_prev_mode(void);
void omnitrix_ui_activate_mode(void);
void omnitrix_ui_back_to_selector(void);

// State updates (call from main loop with fresh data)
void omnitrix_ui_set_arm_sensitivity(int value);
int  omnitrix_ui_get_arm_sensitivity(void);
void omnitrix_ui_set_arm_connection(arm_conn_state_t conn, const char *device_name);
void omnitrix_ui_set_arm_telemetry(float servo0, float servo1, float servo2, float force);
void omnitrix_ui_set_arm_battery(int percent);
void omnitrix_ui_set_wifi_enabled(bool enabled);
void omnitrix_ui_set_ota_progress(int percent);
void omnitrix_ui_update_system_info(int cpu_mhz, int free_heap, int uptime_sec, float temp);
void omnitrix_ui_refresh_active_mode(void);

omnitrix_state_t *omnitrix_ui_get_state(void);

#endif // OMNITRIX_UI_H
