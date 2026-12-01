#include "omnitrix_ui.h"
#include <stdio.h>
#include <string.h>

// ── Internal State ──────────────────────────────────────────────────
static omnitrix_state_t state = {
    .current_mode = MODE_HOME,
    .selected_mode = MODE_HOME,
    .mode_active = false,
    .arm_sensitivity = 50,
    .arm_connection = ARM_DISCONNECTED,
    .arm_device_name = "",
    .arm_battery = -1,
    .servo_positions = {0, 0, 0},
    .force_sensor = 0.0f,
    .ble_on = true,
    .wifi_on = false,
    .ota_in_progress = false,
    .ota_progress = 0,
    .cpu_mhz = 0,
    .free_heap_kb = 0,
    .uptime_sec = 0,
    .temp_c = 0.0f,
};

// ── LVGL Objects ────────────────────────────────────────────────────
static lv_obj_t *scr_main;

// Selector
static lv_obj_t *selector_container;
static lv_obj_t *selector_ring;
static lv_obj_t *selector_icon;
static lv_obj_t *selector_name;
static lv_obj_t *selector_dots[MODE_COUNT];

// Mode screen
static lv_obj_t *mode_container;
static lv_obj_t *mode_title_bar;
static lv_obj_t *mode_title_label;
static lv_obj_t *mode_content;

// Home screen widgets
static lv_obj_t *home_arm_status;
static lv_obj_t *home_sensitivity_label;
static lv_obj_t *home_ble_icon;
static lv_obj_t *home_battery_label;

// Arm control screen
static lv_obj_t *arm_arc;
static lv_obj_t *arm_value_label;
static lv_obj_t *arm_zone_label;

// BLE connect screen
static lv_obj_t *ble_conn_status;
static lv_obj_t *ble_device_label;
static lv_obj_t *ble_action_label;
static lv_obj_t *ble_battery_label;

// WiFi/OTA screen
static lv_obj_t *wifi_toggle_label;
static lv_obj_t *wifi_ip_label;
static lv_obj_t *wifi_ota_label;
static lv_obj_t *wifi_ota_bar;

// Diagnostics screen
static lv_obj_t *diag_labels[8];

// ── Styles ──────────────────────────────────────────────────────────
static lv_style_t style_bg;
static lv_style_t style_panel;
static lv_style_t style_text_green;
static lv_style_t style_text_dim;
static lv_style_t style_text_large;
static lv_style_t style_icon_large;
static lv_style_t style_arc_bg;
static lv_style_t style_arc_fg;

// ── Forward Declarations ────────────────────────────────────────────
static void create_styles(void);
static void create_selector_screen(void);
static void create_mode_screen(void);
static void update_selector_display(void);
static void show_selector(void);
static void show_mode(omnitrix_mode_t mode);

static void create_home_content(lv_obj_t *parent);
static void create_arm_content(lv_obj_t *parent);
static void create_ble_content(lv_obj_t *parent);
static void create_wifi_content(lv_obj_t *parent);
static void create_diag_content(lv_obj_t *parent);
static void clear_mode_content(void);

// ── Animation Helpers ───────────────────────────────────────────────
static void anim_arc_value_cb(void *obj, int32_t val) {
    lv_arc_set_value((lv_obj_t *)obj, val);
}

static void pulse_animation(lv_obj_t *obj) {
    lv_anim_t a;
    lv_anim_init(&a);
    lv_anim_set_var(&a, obj);
    lv_anim_set_values(&a, 180, 255);
    lv_anim_set_time(&a, 900);
    lv_anim_set_repeat_count(&a, LV_ANIM_REPEAT_INFINITE);
    lv_anim_set_playback_time(&a, 900);
    lv_anim_set_exec_cb(&a, [](void *obj, int32_t val) {
        lv_obj_set_style_text_opa((lv_obj_t *)obj, val, 0);
    });
    lv_anim_start(&a);
}

// Helper: connection state to human-readable string
static const char *conn_state_str(arm_conn_state_t s) {
    switch (s) {
        case ARM_DISCONNECTED: return "DISCONNECTED";
        case ARM_SCANNING:     return "SCANNING...";
        case ARM_CONNECTING:   return "CONNECTING...";
        case ARM_CONNECTED:    return "CONNECTED";
        default:               return "UNKNOWN";
    }
}

static lv_color_t conn_state_color(arm_conn_state_t s) {
    switch (s) {
        case ARM_CONNECTED:    return OMNI_GREEN;
        case ARM_SCANNING:
        case ARM_CONNECTING:   return OMNI_YELLOW;
        default:               return OMNI_RED;
    }
}

// Helper: sensitivity zone description
static const char *sensitivity_zone(int val) {
    if (val < 20)      return "PRECISION";
    else if (val < 40) return "FINE";
    else if (val < 60) return "NORMAL";
    else if (val < 80) return "RESPONSIVE";
    else               return "MAX RESPONSE";
}

static lv_color_t sensitivity_color(int val) {
    if (val < 33)      return OMNI_GREEN;
    else if (val < 66)  return OMNI_YELLOW;
    else                return OMNI_RED;
}

// ═══════════════════════════════════════════════════════════════════
//  INITIALIZATION
// ═══════════════════════════════════════════════════════════════════

void omnitrix_ui_init(void) {
    scr_main = lv_scr_act();
    lv_obj_set_style_bg_color(scr_main, OMNI_BLACK, 0);
    lv_obj_set_style_bg_opa(scr_main, LV_OPA_COVER, 0);

    create_styles();
    create_selector_screen();
    create_mode_screen();
    show_selector();
}

// ═══════════════════════════════════════════════════════════════════
//  STYLES
// ═══════════════════════════════════════════════════════════════════

static void create_styles(void) {
    lv_style_init(&style_bg);
    lv_style_set_bg_color(&style_bg, OMNI_BLACK);
    lv_style_set_bg_opa(&style_bg, LV_OPA_COVER);
    lv_style_set_border_width(&style_bg, 0);
    lv_style_set_pad_all(&style_bg, 0);
    lv_style_set_radius(&style_bg, LV_RADIUS_CIRCLE);

    lv_style_init(&style_panel);
    lv_style_set_bg_color(&style_panel, OMNI_DARK_GRAY);
    lv_style_set_bg_opa(&style_panel, LV_OPA_COVER);
    lv_style_set_border_color(&style_panel, OMNI_GREEN_DIM);
    lv_style_set_border_width(&style_panel, 1);
    lv_style_set_radius(&style_panel, 8);
    lv_style_set_pad_all(&style_panel, 4);

    lv_style_init(&style_text_green);
    lv_style_set_text_color(&style_text_green, OMNI_GREEN);
    lv_style_set_text_font(&style_text_green, &lv_font_montserrat_12);

    lv_style_init(&style_text_dim);
    lv_style_set_text_color(&style_text_dim, OMNI_GREEN_DIM);
    lv_style_set_text_font(&style_text_dim, &lv_font_montserrat_10);

    lv_style_init(&style_text_large);
    lv_style_set_text_color(&style_text_large, OMNI_GREEN);
    lv_style_set_text_font(&style_text_large, &lv_font_montserrat_24);

    lv_style_init(&style_icon_large);
    lv_style_set_text_color(&style_icon_large, OMNI_GREEN);
    lv_style_set_text_font(&style_icon_large, &lv_font_montserrat_32);

    lv_style_init(&style_arc_bg);
    lv_style_set_arc_color(&style_arc_bg, OMNI_GRAY);
    lv_style_set_arc_width(&style_arc_bg, 8);

    lv_style_init(&style_arc_fg);
    lv_style_set_arc_color(&style_arc_fg, OMNI_GREEN);
    lv_style_set_arc_width(&style_arc_fg, 8);
    lv_style_set_arc_rounded(&style_arc_fg, true);
}

// ═══════════════════════════════════════════════════════════════════
//  SELECTOR WHEEL (Omnitrix dial)
// ═══════════════════════════════════════════════════════════════════

static void create_selector_screen(void) {
    selector_container = lv_obj_create(scr_main);
    lv_obj_set_size(selector_container, 240, 240);
    lv_obj_center(selector_container);
    lv_obj_add_style(selector_container, &style_bg, 0);
    lv_obj_clear_flag(selector_container, LV_OBJ_FLAG_SCROLLABLE);

    // Outer ring arc
    selector_ring = lv_arc_create(selector_container);
    lv_obj_set_size(selector_ring, 230, 230);
    lv_obj_center(selector_ring);
    lv_arc_set_rotation(selector_ring, 270);
    lv_arc_set_range(selector_ring, 0, MODE_COUNT);
    lv_arc_set_value(selector_ring, 0);
    lv_arc_set_bg_angles(selector_ring, 0, 360);
    lv_obj_add_style(selector_ring, &style_arc_bg, LV_PART_MAIN);
    lv_obj_add_style(selector_ring, &style_arc_fg, LV_PART_INDICATOR);
    lv_obj_set_style_arc_width(selector_ring, 4, LV_PART_MAIN);
    lv_obj_set_style_arc_width(selector_ring, 4, LV_PART_INDICATOR);
    lv_obj_remove_style(selector_ring, NULL, LV_PART_KNOB);
    lv_obj_clear_flag(selector_ring, LV_OBJ_FLAG_CLICKABLE);

    // Inner decorative ring
    lv_obj_t *inner_ring = lv_arc_create(selector_container);
    lv_obj_set_size(inner_ring, 180, 180);
    lv_obj_center(inner_ring);
    lv_arc_set_bg_angles(inner_ring, 0, 360);
    lv_arc_set_value(inner_ring, 0);
    lv_obj_set_style_arc_color(inner_ring, OMNI_GREEN_DARK, LV_PART_MAIN);
    lv_obj_set_style_arc_width(inner_ring, 2, LV_PART_MAIN);
    lv_obj_remove_style(inner_ring, NULL, LV_PART_INDICATOR);
    lv_obj_remove_style(inner_ring, NULL, LV_PART_KNOB);
    lv_obj_clear_flag(inner_ring, LV_OBJ_FLAG_CLICKABLE);

    // Diamond center piece (Omnitrix hourglass)
    lv_obj_t *diamond = lv_obj_create(selector_container);
    lv_obj_set_size(diamond, 90, 90);
    lv_obj_center(diamond);
    lv_obj_set_style_bg_color(diamond, OMNI_GREEN_DARK, 0);
    lv_obj_set_style_bg_opa(diamond, LV_OPA_60, 0);
    lv_obj_set_style_border_color(diamond, OMNI_GREEN_DIM, 0);
    lv_obj_set_style_border_width(diamond, 2, 0);
    lv_obj_set_style_radius(diamond, 12, 0);
    lv_obj_set_style_transform_rotation(diamond, 450, 0);  // 45 degrees
    lv_obj_clear_flag(diamond, LV_OBJ_FLAG_SCROLLABLE);

    // Center icon
    selector_icon = lv_label_create(selector_container);
    lv_obj_center(selector_icon);
    lv_obj_set_style_text_font(selector_icon, &lv_font_montserrat_32, 0);
    lv_obj_set_style_text_color(selector_icon, OMNI_GREEN, 0);
    lv_label_set_text(selector_icon, LV_SYMBOL_HOME);
    pulse_animation(selector_icon);

    // Mode name
    selector_name = lv_label_create(selector_container);
    lv_obj_align(selector_name, LV_ALIGN_CENTER, 0, 48);
    lv_obj_add_style(selector_name, &style_text_green, 0);
    lv_obj_set_style_text_font(selector_name, &lv_font_montserrat_14, 0);
    lv_label_set_text(selector_name, "HOME");

    // Navigation dots
    for (int i = 0; i < MODE_COUNT; i++) {
        selector_dots[i] = lv_obj_create(selector_container);
        lv_obj_set_size(selector_dots[i], 6, 6);
        lv_obj_set_style_radius(selector_dots[i], LV_RADIUS_CIRCLE, 0);
        lv_obj_set_style_border_width(selector_dots[i], 0, 0);

        int angle_offset = (i - MODE_COUNT / 2) * 18;
        lv_obj_align(selector_dots[i], LV_ALIGN_CENTER, angle_offset, 80);

        lv_obj_set_style_bg_color(selector_dots[i], i == 0 ? OMNI_GREEN : OMNI_GRAY, 0);
        lv_obj_set_style_bg_opa(selector_dots[i], LV_OPA_COVER, 0);
    }

    // Hint
    lv_obj_t *hint = lv_label_create(selector_container);
    lv_obj_align(hint, LV_ALIGN_CENTER, 0, 100);
    lv_obj_add_style(hint, &style_text_dim, 0);
    lv_label_set_text(hint, "rotate to select");
}

// ═══════════════════════════════════════════════════════════════════
//  MODE SCREEN CONTAINER
// ═══════════════════════════════════════════════════════════════════

static void create_mode_screen(void) {
    mode_container = lv_obj_create(scr_main);
    lv_obj_set_size(mode_container, 240, 240);
    lv_obj_center(mode_container);
    lv_obj_add_style(mode_container, &style_bg, 0);
    lv_obj_clear_flag(mode_container, LV_OBJ_FLAG_SCROLLABLE);
    lv_obj_add_flag(mode_container, LV_OBJ_FLAG_HIDDEN);

    // Outer decorative ring
    lv_obj_t *ring = lv_arc_create(mode_container);
    lv_obj_set_size(ring, 236, 236);
    lv_obj_center(ring);
    lv_arc_set_bg_angles(ring, 0, 360);
    lv_arc_set_value(ring, 0);
    lv_obj_set_style_arc_color(ring, OMNI_GREEN_DIM, LV_PART_MAIN);
    lv_obj_set_style_arc_width(ring, 2, LV_PART_MAIN);
    lv_obj_remove_style(ring, NULL, LV_PART_INDICATOR);
    lv_obj_remove_style(ring, NULL, LV_PART_KNOB);
    lv_obj_clear_flag(ring, LV_OBJ_FLAG_CLICKABLE);

    // Title bar
    mode_title_bar = lv_obj_create(mode_container);
    lv_obj_set_size(mode_title_bar, 180, 24);
    lv_obj_align(mode_title_bar, LV_ALIGN_TOP_MID, 0, 16);
    lv_obj_set_style_bg_color(mode_title_bar, OMNI_GREEN_DARK, 0);
    lv_obj_set_style_bg_opa(mode_title_bar, LV_OPA_80, 0);
    lv_obj_set_style_border_color(mode_title_bar, OMNI_GREEN_DIM, 0);
    lv_obj_set_style_border_width(mode_title_bar, 1, 0);
    lv_obj_set_style_radius(mode_title_bar, 12, 0);
    lv_obj_set_style_pad_all(mode_title_bar, 0, 0);
    lv_obj_clear_flag(mode_title_bar, LV_OBJ_FLAG_SCROLLABLE);

    mode_title_label = lv_label_create(mode_title_bar);
    lv_obj_center(mode_title_label);
    lv_obj_add_style(mode_title_label, &style_text_green, 0);
    lv_label_set_text(mode_title_label, "");

    // Content area
    mode_content = lv_obj_create(mode_container);
    lv_obj_set_size(mode_content, 200, 160);
    lv_obj_align(mode_content, LV_ALIGN_CENTER, 0, 10);
    lv_obj_set_style_bg_opa(mode_content, LV_OPA_TRANSP, 0);
    lv_obj_set_style_border_width(mode_content, 0, 0);
    lv_obj_set_style_pad_all(mode_content, 4, 0);
    lv_obj_set_flex_flow(mode_content, LV_FLEX_FLOW_COLUMN);
    lv_obj_set_flex_align(mode_content, LV_FLEX_ALIGN_START,
                          LV_FLEX_ALIGN_CENTER, LV_FLEX_ALIGN_CENTER);

    // Back hint
    lv_obj_t *back_hint = lv_label_create(mode_container);
    lv_obj_align(back_hint, LV_ALIGN_BOTTOM_MID, 0, -16);
    lv_obj_add_style(back_hint, &style_text_dim, 0);
    lv_label_set_text(back_hint, "press to go back");
}

// ═══════════════════════════════════════════════════════════════════
//  MODE CONTENT BUILDERS
// ═══════════════════════════════════════════════════════════════════

// ── HOME: Dashboard ─────────────────────────────────────────────────

static void create_home_content(lv_obj_t *parent) {
    // Title
    lv_obj_t *logo = lv_label_create(parent);
    lv_obj_set_style_text_font(logo, &lv_font_montserrat_16, 0);
    lv_obj_set_style_text_color(logo, OMNI_GREEN, 0);
    lv_label_set_text(logo, LV_SYMBOL_HOME " NEUROPROSTHETIC");

    // Arm connection status (big, prominent)
    home_arm_status = lv_label_create(parent);
    lv_obj_set_style_text_font(home_arm_status, &lv_font_montserrat_14, 0);
    lv_obj_set_style_text_color(home_arm_status, conn_state_color(state.arm_connection), 0);
    char buf[48];
    snprintf(buf, sizeof(buf), "%s %s",
             LV_SYMBOL_BLUETOOTH, conn_state_str(state.arm_connection));
    lv_label_set_text(home_arm_status, buf);

    // Status row: BLE icon + battery
    lv_obj_t *status_row = lv_obj_create(parent);
    lv_obj_set_size(status_row, 180, 28);
    lv_obj_set_style_bg_opa(status_row, LV_OPA_TRANSP, 0);
    lv_obj_set_style_border_width(status_row, 0, 0);
    lv_obj_set_style_pad_all(status_row, 0, 0);
    lv_obj_set_flex_flow(status_row, LV_FLEX_FLOW_ROW);
    lv_obj_set_flex_align(status_row, LV_FLEX_ALIGN_SPACE_EVENLY,
                          LV_FLEX_ALIGN_CENTER, LV_FLEX_ALIGN_CENTER);

    home_ble_icon = lv_label_create(status_row);
    lv_obj_set_style_text_font(home_ble_icon, &lv_font_montserrat_16, 0);
    lv_obj_set_style_text_color(home_ble_icon, state.ble_on ? OMNI_BLUE : OMNI_RED, 0);
    lv_label_set_text(home_ble_icon, LV_SYMBOL_BLUETOOTH);

    home_battery_label = lv_label_create(status_row);
    lv_obj_add_style(home_battery_label, &style_text_green, 0);
    if (state.arm_battery >= 0) {
        snprintf(buf, sizeof(buf), LV_SYMBOL_CHARGE " %d%%", state.arm_battery);
    } else {
        snprintf(buf, sizeof(buf), LV_SYMBOL_CHARGE " --%%");
    }
    lv_label_set_text(home_battery_label, buf);

    // Sensitivity quick view
    home_sensitivity_label = lv_label_create(parent);
    lv_obj_set_style_text_font(home_sensitivity_label, &lv_font_montserrat_14, 0);
    lv_obj_set_style_text_color(home_sensitivity_label, OMNI_YELLOW, 0);
    snprintf(buf, sizeof(buf), LV_SYMBOL_SETTINGS " Sensitivity: %d%%", state.arm_sensitivity);
    lv_label_set_text(home_sensitivity_label, buf);

    // Ready indicator
    lv_obj_t *ready = lv_label_create(parent);
    lv_obj_add_style(ready, &style_text_dim, 0);
    lv_label_set_text(ready, ">> SYSTEM READY <<");
    pulse_animation(ready);
}

// ── ARM CONTROL: Sensitivity Adjustment ─────────────────────────────

static void create_arm_content(lv_obj_t *parent) {
    // Large arc for sensitivity
    arm_arc = lv_arc_create(parent);
    lv_obj_set_size(arm_arc, 130, 130);
    lv_arc_set_rotation(arm_arc, 135);
    lv_arc_set_bg_angles(arm_arc, 0, 270);
    lv_arc_set_range(arm_arc, 0, 100);
    lv_arc_set_value(arm_arc, state.arm_sensitivity);
    lv_obj_add_style(arm_arc, &style_arc_bg, LV_PART_MAIN);
    lv_obj_add_style(arm_arc, &style_arc_fg, LV_PART_INDICATOR);
    lv_obj_set_style_arc_width(arm_arc, 10, LV_PART_MAIN);
    lv_obj_set_style_arc_width(arm_arc, 10, LV_PART_INDICATOR);
    lv_obj_set_style_arc_color(arm_arc, sensitivity_color(state.arm_sensitivity), LV_PART_INDICATOR);
    lv_obj_remove_style(arm_arc, NULL, LV_PART_KNOB);
    lv_obj_clear_flag(arm_arc, LV_OBJ_FLAG_CLICKABLE);

    // Percentage value in center
    arm_value_label = lv_label_create(arm_arc);
    lv_obj_center(arm_value_label);
    lv_obj_set_style_text_font(arm_value_label, &lv_font_montserrat_28, 0);
    lv_obj_set_style_text_color(arm_value_label, sensitivity_color(state.arm_sensitivity), 0);
    char buf[8];
    snprintf(buf, sizeof(buf), "%d%%", state.arm_sensitivity);
    lv_label_set_text(arm_value_label, buf);

    // Zone description (PRECISION / FINE / NORMAL / RESPONSIVE / MAX)
    arm_zone_label = lv_label_create(parent);
    lv_obj_set_style_text_font(arm_zone_label, &lv_font_montserrat_12, 0);
    lv_obj_set_style_text_color(arm_zone_label, sensitivity_color(state.arm_sensitivity), 0);
    lv_obj_set_style_text_align(arm_zone_label, LV_TEXT_ALIGN_CENTER, 0);
    lv_label_set_text(arm_zone_label, sensitivity_zone(state.arm_sensitivity));
}

// ── BLE CONNECT: Arm Pairing ────────────────────────────────────────

static void create_ble_content(lv_obj_t *parent) {
    // Connection status icon + text
    ble_conn_status = lv_label_create(parent);
    lv_obj_set_style_text_font(ble_conn_status, &lv_font_montserrat_14, 0);
    lv_obj_set_style_text_color(ble_conn_status, conn_state_color(state.arm_connection), 0);
    char buf[48];
    snprintf(buf, sizeof(buf), "%s %s",
             LV_SYMBOL_BLUETOOTH, conn_state_str(state.arm_connection));
    lv_label_set_text(ble_conn_status, buf);

    // Device name
    ble_device_label = lv_label_create(parent);
    lv_obj_add_style(ble_device_label, &style_text_green, 0);
    if (strlen(state.arm_device_name) > 0) {
        snprintf(buf, sizeof(buf), "Device: %s", state.arm_device_name);
    } else {
        snprintf(buf, sizeof(buf), "Device: none");
    }
    lv_label_set_text(ble_device_label, buf);

    // Battery (if connected)
    ble_battery_label = lv_label_create(parent);
    lv_obj_add_style(ble_battery_label, &style_text_green, 0);
    if (state.arm_connection == ARM_CONNECTED && state.arm_battery >= 0) {
        snprintf(buf, sizeof(buf), "Battery: %d%%", state.arm_battery);
    } else {
        snprintf(buf, sizeof(buf), "Battery: --");
    }
    lv_label_set_text(ble_battery_label, buf);

    // Spinner when scanning/connecting
    if (state.arm_connection == ARM_SCANNING || state.arm_connection == ARM_CONNECTING) {
        lv_obj_t *spinner = lv_spinner_create(parent);
        lv_obj_set_size(spinner, 30, 30);
        lv_obj_set_style_arc_color(spinner, OMNI_BLUE, LV_PART_INDICATOR);
        lv_obj_set_style_arc_color(spinner, OMNI_GRAY, LV_PART_MAIN);
        lv_obj_set_style_arc_width(spinner, 3, LV_PART_INDICATOR);
        lv_obj_set_style_arc_width(spinner, 3, LV_PART_MAIN);
    }

    // Action hint
    ble_action_label = lv_label_create(parent);
    lv_obj_add_style(ble_action_label, &style_text_dim, 0);
    lv_obj_set_style_text_align(ble_action_label, LV_TEXT_ALIGN_CENTER, 0);
    if (state.arm_connection == ARM_DISCONNECTED) {
        lv_label_set_text(ble_action_label, "tap to scan for arm");
    } else if (state.arm_connection == ARM_CONNECTED) {
        lv_label_set_text(ble_action_label, "tap to disconnect");
    } else {
        lv_label_set_text(ble_action_label, "searching...");
    }
}

// ── WIFI/OTA: Firmware Updates ──────────────────────────────────────

static void create_wifi_content(lv_obj_t *parent) {
    // WiFi toggle status
    wifi_toggle_label = lv_label_create(parent);
    lv_obj_set_style_text_font(wifi_toggle_label, &lv_font_montserrat_14, 0);
    lv_obj_set_style_text_color(wifi_toggle_label,
                                 state.wifi_on ? OMNI_GREEN : OMNI_RED, 0);
    lv_label_set_text(wifi_toggle_label,
                      state.wifi_on ? LV_SYMBOL_WIFI " WiFi ON" : LV_SYMBOL_WIFI " WiFi OFF");

    // IP / config portal info
    wifi_ip_label = lv_label_create(parent);
    lv_obj_add_style(wifi_ip_label, &style_text_green, 0);
    lv_obj_set_style_text_align(wifi_ip_label, LV_TEXT_ALIGN_CENTER, 0);
    if (state.wifi_on) {
        lv_label_set_text(wifi_ip_label, "Config portal active\n192.168.4.1");
    } else {
        lv_label_set_text(wifi_ip_label, "rotate to toggle WiFi\nfor OTA updates");
    }

    // OTA progress bar
    wifi_ota_label = lv_label_create(parent);
    lv_obj_add_style(wifi_ota_label, &style_text_dim, 0);

    wifi_ota_bar = lv_bar_create(parent);
    lv_obj_set_size(wifi_ota_bar, 160, 12);
    lv_bar_set_range(wifi_ota_bar, 0, 100);
    lv_obj_set_style_bg_color(wifi_ota_bar, OMNI_GRAY, LV_PART_MAIN);
    lv_obj_set_style_bg_color(wifi_ota_bar, OMNI_GREEN, LV_PART_INDICATOR);
    lv_obj_set_style_radius(wifi_ota_bar, 4, LV_PART_MAIN);
    lv_obj_set_style_radius(wifi_ota_bar, 4, LV_PART_INDICATOR);

    if (state.ota_in_progress) {
        char buf[32];
        snprintf(buf, sizeof(buf), "OTA Update: %d%%", state.ota_progress);
        lv_label_set_text(wifi_ota_label, buf);
        lv_bar_set_value(wifi_ota_bar, state.ota_progress, LV_ANIM_ON);
    } else {
        lv_label_set_text(wifi_ota_label, "OTA: idle");
        lv_bar_set_value(wifi_ota_bar, 0, LV_ANIM_OFF);
        lv_obj_add_flag(wifi_ota_bar, LV_OBJ_FLAG_HIDDEN);
    }
}

// ── DIAGNOSTICS: System + Arm Health ────────────────────────────────

static void create_diag_content(lv_obj_t *parent) {
    const char *defaults[] = {
        "CPU:    --- MHz",
        "RAM:    --- KB",
        "TEMP:   ---C",
        "UP:     --:--:--",
        "SERVO0: ---",
        "SERVO1: ---",
        "SERVO2: ---",
        "FORCE:  --- N",
    };
    for (int i = 0; i < 8; i++) {
        diag_labels[i] = lv_label_create(parent);
        lv_obj_set_style_text_font(diag_labels[i], &lv_font_montserrat_10, 0);
        lv_obj_set_style_text_color(diag_labels[i], i < 4 ? OMNI_GREEN : OMNI_YELLOW, 0);
        lv_label_set_text(diag_labels[i], defaults[i]);
    }
}

// ── Clear mode content ──────────────────────────────────────────────

static void clear_mode_content(void) {
    lv_obj_clean(mode_content);
    home_arm_status = NULL;
    home_sensitivity_label = NULL;
    home_ble_icon = NULL;
    home_battery_label = NULL;
    arm_arc = NULL;
    arm_value_label = NULL;
    arm_zone_label = NULL;
    ble_conn_status = NULL;
    ble_device_label = NULL;
    ble_action_label = NULL;
    ble_battery_label = NULL;
    wifi_toggle_label = NULL;
    wifi_ip_label = NULL;
    wifi_ota_label = NULL;
    wifi_ota_bar = NULL;
    for (int i = 0; i < 8; i++) diag_labels[i] = NULL;
}

// ═══════════════════════════════════════════════════════════════════
//  NAVIGATION
// ═══════════════════════════════════════════════════════════════════

static void update_selector_display(void) {
    int idx = state.selected_mode;
    lv_label_set_text(selector_icon, MODE_INFO[idx].icon);
    lv_label_set_text(selector_name, MODE_INFO[idx].name);

    // Animate arc
    lv_anim_t a;
    lv_anim_init(&a);
    lv_anim_set_var(&a, selector_ring);
    lv_anim_set_values(&a, lv_arc_get_value(selector_ring), idx);
    lv_anim_set_time(&a, 200);
    lv_anim_set_exec_cb(&a, anim_arc_value_cb);
    lv_anim_start(&a);

    // Update dots
    for (int i = 0; i < MODE_COUNT; i++) {
        lv_obj_set_style_bg_color(selector_dots[i],
            i == idx ? OMNI_GREEN : OMNI_GRAY, 0);
        lv_obj_set_size(selector_dots[i], i == idx ? 8 : 6, i == idx ? 8 : 6);
    }
}

static void show_selector(void) {
    state.mode_active = false;
    lv_obj_clear_flag(selector_container, LV_OBJ_FLAG_HIDDEN);
    lv_obj_add_flag(mode_container, LV_OBJ_FLAG_HIDDEN);
    update_selector_display();
}

static void show_mode(omnitrix_mode_t mode) {
    state.mode_active = true;
    state.current_mode = mode;

    lv_obj_add_flag(selector_container, LV_OBJ_FLAG_HIDDEN);
    lv_obj_clear_flag(mode_container, LV_OBJ_FLAG_HIDDEN);

    // Title
    char title[32];
    snprintf(title, sizeof(title), "%s %s", MODE_INFO[mode].icon, MODE_INFO[mode].name);
    lv_label_set_text(mode_title_label, title);
    lv_obj_set_style_border_color(mode_title_bar,
        lv_color_make(MODE_INFO[mode].accent.red,
                      MODE_INFO[mode].accent.green,
                      MODE_INFO[mode].accent.blue), 0);

    // Build content
    clear_mode_content();
    switch (mode) {
        case MODE_HOME:          create_home_content(mode_content); break;
        case MODE_ARM_CONTROL:   create_arm_content(mode_content); break;
        case MODE_BLE_CONNECT:   create_ble_content(mode_content); break;
        case MODE_WIFI_OTA:      create_wifi_content(mode_content); break;
        case MODE_DIAGNOSTICS:   create_diag_content(mode_content); break;
        default: break;
    }
}

// ═══════════════════════════════════════════════════════════════════
//  PUBLIC API
// ═══════════════════════════════════════════════════════════════════

void omnitrix_ui_next_mode(void) {
    if (!state.mode_active) {
        state.selected_mode = (omnitrix_mode_t)((state.selected_mode + 1) % MODE_COUNT);
        update_selector_display();
    } else if (state.current_mode == MODE_ARM_CONTROL) {
        // Rotary adjusts sensitivity when in arm control mode
        int new_val = state.arm_sensitivity + 2;
        if (new_val > 100) new_val = 100;
        omnitrix_ui_set_arm_sensitivity(new_val);
    } else if (state.current_mode == MODE_WIFI_OTA) {
        // Rotary toggles WiFi on
        if (!state.wifi_on) omnitrix_ui_set_wifi_enabled(true);
    }
}

void omnitrix_ui_prev_mode(void) {
    if (!state.mode_active) {
        state.selected_mode = (omnitrix_mode_t)((state.selected_mode - 1 + MODE_COUNT) % MODE_COUNT);
        update_selector_display();
    } else if (state.current_mode == MODE_ARM_CONTROL) {
        int new_val = state.arm_sensitivity - 2;
        if (new_val < 0) new_val = 0;
        omnitrix_ui_set_arm_sensitivity(new_val);
    } else if (state.current_mode == MODE_WIFI_OTA) {
        // Rotary toggles WiFi off
        if (state.wifi_on) omnitrix_ui_set_wifi_enabled(false);
    }
}

void omnitrix_ui_activate_mode(void) {
    if (!state.mode_active) {
        show_mode(state.selected_mode);
    }
}

void omnitrix_ui_back_to_selector(void) {
    if (state.mode_active) {
        show_selector();
    }
}

void omnitrix_ui_set_arm_sensitivity(int value) {
    if (value < 0) value = 0;
    if (value > 100) value = 100;
    state.arm_sensitivity = value;

    if (arm_arc && arm_value_label) {
        lv_anim_t a;
        lv_anim_init(&a);
        lv_anim_set_var(&a, arm_arc);
        lv_anim_set_values(&a, lv_arc_get_value(arm_arc), value);
        lv_anim_set_time(&a, 150);
        lv_anim_set_exec_cb(&a, anim_arc_value_cb);
        lv_anim_start(&a);

        char buf[8];
        snprintf(buf, sizeof(buf), "%d%%", value);
        lv_label_set_text(arm_value_label, buf);

        lv_color_t color = sensitivity_color(value);
        lv_obj_set_style_arc_color(arm_arc, color, LV_PART_INDICATOR);
        lv_obj_set_style_text_color(arm_value_label, color, 0);
    }
    if (arm_zone_label) {
        lv_label_set_text(arm_zone_label, sensitivity_zone(value));
        lv_obj_set_style_text_color(arm_zone_label, sensitivity_color(value), 0);
    }
}

int omnitrix_ui_get_arm_sensitivity(void) {
    return state.arm_sensitivity;
}

void omnitrix_ui_set_arm_connection(arm_conn_state_t conn, const char *device_name) {
    state.arm_connection = conn;
    if (device_name) {
        strncpy(state.arm_device_name, device_name, 31);
        state.arm_device_name[31] = '\0';
    }
}

void omnitrix_ui_set_arm_telemetry(float servo0, float servo1, float servo2, float force) {
    state.servo_positions[0] = servo0;
    state.servo_positions[1] = servo1;
    state.servo_positions[2] = servo2;
    state.force_sensor = force;
}

void omnitrix_ui_set_arm_battery(int percent) {
    state.arm_battery = percent;
}

void omnitrix_ui_set_wifi_enabled(bool enabled) {
    state.wifi_on = enabled;
    // Refresh WiFi screen if currently viewing it
    if (state.mode_active && state.current_mode == MODE_WIFI_OTA) {
        if (wifi_toggle_label) {
            lv_obj_set_style_text_color(wifi_toggle_label,
                                         enabled ? OMNI_GREEN : OMNI_RED, 0);
            lv_label_set_text(wifi_toggle_label,
                              enabled ? LV_SYMBOL_WIFI " WiFi ON"
                                      : LV_SYMBOL_WIFI " WiFi OFF");
        }
        if (wifi_ip_label) {
            if (enabled) {
                lv_label_set_text(wifi_ip_label, "Config portal active\n192.168.4.1");
            } else {
                lv_label_set_text(wifi_ip_label, "rotate to toggle WiFi\nfor OTA updates");
            }
        }
    }
}

void omnitrix_ui_set_ota_progress(int percent) {
    state.ota_progress = percent;
    state.ota_in_progress = (percent > 0 && percent < 100);

    if (wifi_ota_label && wifi_ota_bar) {
        if (state.ota_in_progress) {
            char buf[32];
            snprintf(buf, sizeof(buf), "OTA Update: %d%%", percent);
            lv_label_set_text(wifi_ota_label, buf);
            lv_bar_set_value(wifi_ota_bar, percent, LV_ANIM_ON);
            lv_obj_clear_flag(wifi_ota_bar, LV_OBJ_FLAG_HIDDEN);
        } else if (percent >= 100) {
            lv_label_set_text(wifi_ota_label, "OTA: Complete!");
            lv_bar_set_value(wifi_ota_bar, 100, LV_ANIM_OFF);
        } else {
            lv_label_set_text(wifi_ota_label, "OTA: idle");
            lv_obj_add_flag(wifi_ota_bar, LV_OBJ_FLAG_HIDDEN);
        }
    }
}

void omnitrix_ui_update_system_info(int cpu_mhz, int free_heap, int uptime_sec, float temp) {
    state.cpu_mhz = cpu_mhz;
    state.free_heap_kb = free_heap / 1024;
    state.uptime_sec = uptime_sec;
    state.temp_c = temp;
}

void omnitrix_ui_refresh_active_mode(void) {
    if (!state.mode_active) return;

    // Only refresh the diagnostics screen (other screens update via specific setters)
    if (state.current_mode == MODE_DIAGNOSTICS && diag_labels[0]) {
        char buf[32];

        snprintf(buf, sizeof(buf), "CPU:    %d MHz", state.cpu_mhz);
        lv_label_set_text(diag_labels[0], buf);

        snprintf(buf, sizeof(buf), "RAM:    %d KB", state.free_heap_kb);
        lv_label_set_text(diag_labels[1], buf);

        snprintf(buf, sizeof(buf), "TEMP:   %.1fC", state.temp_c);
        lv_label_set_text(diag_labels[2], buf);

        int h = state.uptime_sec / 3600;
        int m = (state.uptime_sec % 3600) / 60;
        int s = state.uptime_sec % 60;
        snprintf(buf, sizeof(buf), "UP:     %02d:%02d:%02d", h, m, s);
        lv_label_set_text(diag_labels[3], buf);

        snprintf(buf, sizeof(buf), "SERVO0: %.1f deg", state.servo_positions[0]);
        lv_label_set_text(diag_labels[4], buf);

        snprintf(buf, sizeof(buf), "SERVO1: %.1f deg", state.servo_positions[1]);
        lv_label_set_text(diag_labels[5], buf);

        snprintf(buf, sizeof(buf), "SERVO2: %.1f deg", state.servo_positions[2]);
        lv_label_set_text(diag_labels[6], buf);

        snprintf(buf, sizeof(buf), "FORCE:  %.2f N", state.force_sensor);
        lv_label_set_text(diag_labels[7], buf);
    }
}

omnitrix_state_t *omnitrix_ui_get_state(void) {
    return &state;
}
