// Hand gesture table. Each finger has a flex level: 0 = fully extended, 100 = fully curled.
// To add a gesture, add one line here; the UI, LEDs and serial output pick it up automatically.
// The flex values are first guesses; tune them on the real hand.
#pragma once

#include <Arduino.h>

enum Finger { THUMB, INDEX, MIDDLE, RING, PINKY, NUM_FINGERS };

struct Gesture {
  const char *id;    // short machine name, sent to the hand
  const char *name;  // shown on screen
  uint8_t flex[NUM_FINGERS];  // thumb, index, middle, ring, pinky
};

const Gesture kGestures[] = {
    {"open",   "Open Hand",     {0, 0, 0, 0, 0}},
    {"fist",   "Clenched Fist", {100, 100, 100, 100, 100}},
    {"pencil", "Pencil Grip",   {60, 60, 60, 100, 100}},  // tripod: thumb/index/middle pinch, ring/pinky tucked
    {"phone",  "Phone Grip",    {40, 70, 70, 70, 70}},    // fingers wrap the back, thumb along the side
};
const int kNumGestures = sizeof(kGestures) / sizeof(kGestures[0]);
