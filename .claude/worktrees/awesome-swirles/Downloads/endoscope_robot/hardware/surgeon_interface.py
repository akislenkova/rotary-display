"""
Surgeon Interface
=================
Display system and haptic feedback for the surgeon.

Provides:
  1. Live video feed with ML overlays (nerve map, polyp markers, safe corridor)
  2. Haptic feedback (vibration when approaching nerves)
  3. Audio alerts (proximity beeps)
  4. Control mode switching (manual ↔ shared autonomy ↔ supervised auto)
  5. Safety status dashboard
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from enum import Enum, auto
from typing import Optional

import numpy as np

try:
    import cv2
except ImportError:
    cv2 = None


class ControlMode(Enum):
    """Robot control modes."""
    MANUAL = auto()              # Surgeon has full control, no autonomy
    SHARED_AUTONOMY = auto()     # ML suggests, surgeon can override
    SUPERVISED_AUTONOMY = auto()  # ML drives, surgeon monitors and can intervene


@dataclass
class OverlaySettings:
    """What ML overlays to show on the surgeon's display."""
    nerve_map: bool = True
    nerve_map_opacity: float = 0.4
    nerve_map_color: tuple = (255, 50, 100)  # hot pink

    polyp_markers: bool = True
    polyp_box_color_benign: tuple = (50, 200, 50)    # green
    polyp_box_color_malignant: tuple = (50, 50, 255)  # red

    safe_corridor: bool = True
    safe_corridor_color: tuple = (50, 255, 200)  # cyan
    safe_corridor_opacity: float = 0.2

    depth_map: bool = False  # toggleable
    depth_colormap: int = 2  # cv2.COLORMAP_JET

    risk_scores: bool = True
    confidence_bar: bool = True

    # Safety status
    safety_indicator: bool = True
    force_gauge: bool = True


@dataclass
class HapticState:
    """Haptic feedback parameters."""
    intensity: float = 0.0          # 0-1 vibration intensity
    frequency_hz: float = 0.0       # vibration frequency
    pattern: str = "none"           # "none" | "pulse" | "continuous" | "warning"
    nerve_proximity_active: bool = False


class SurgeonInterface:
    """Manages the surgeon's view and feedback systems.

    Composes ML outputs into a clear, real-time display that helps
    the surgeon understand what the robot sees and plans to do.
    """

    def __init__(
        self,
        overlay_settings: Optional[OverlaySettings] = None,
        control_mode: ControlMode = ControlMode.SHARED_AUTONOMY,
        display_resolution: tuple[int, int] = (1920, 1080),
    ):
        self.overlay = overlay_settings or OverlaySettings()
        self.control_mode = control_mode
        self.display_resolution = display_resolution

        self._haptic = HapticState()
        self._last_frame_time = time.time()
        self._fps_history: list[float] = []

    def render_frame(
        self,
        rgb_frame: np.ndarray,
        nerve_mask: Optional[np.ndarray] = None,
        polyp_boxes: Optional[list[dict]] = None,
        safe_corridor: Optional[np.ndarray] = None,
        depth_map: Optional[np.ndarray] = None,
        safety_status: Optional[dict] = None,
    ) -> np.ndarray:
        """Render a complete display frame with all overlays.

        Args:
            rgb_frame: [H, W, 3] raw endoscope image
            nerve_mask: [H, W] binary nerve mask
            polyp_boxes: list of dicts with 'box', 'label', 'risk_score', 'size_mm'
            safe_corridor: [H, W] binary safe region mask
            depth_map: [H, W] depth in mm
            safety_status: dict from SafetyController.get_status()

        Returns:
            [H, W, 3] composited display frame
        """
        if cv2 is None:
            return rgb_frame

        display = rgb_frame.copy()

        # Layer 1: Safe corridor (lowest layer)
        if self.overlay.safe_corridor and safe_corridor is not None:
            display = self._overlay_safe_corridor(display, safe_corridor)

        # Layer 2: Nerve map
        if self.overlay.nerve_map and nerve_mask is not None:
            display = self._overlay_nerve_map(display, nerve_mask)

        # Layer 3: Depth map (optional, side panel or overlay)
        if self.overlay.depth_map and depth_map is not None:
            display = self._overlay_depth(display, depth_map)

        # Layer 4: Polyp markers (on top)
        if self.overlay.polyp_markers and polyp_boxes:
            display = self._overlay_polyps(display, polyp_boxes)

        # Layer 5: Safety status HUD
        if self.overlay.safety_indicator and safety_status:
            display = self._overlay_safety_hud(display, safety_status)

        # Layer 6: Control mode indicator
        display = self._overlay_control_mode(display)

        # Layer 7: FPS counter
        display = self._overlay_fps(display)

        return display

    def update_haptic(self, nerve_distance_mm: float, force_n: float):
        """Update haptic feedback based on nerve proximity and contact force.

        Haptic pattern:
          - >15mm: no haptic
          - 6-15mm: gentle pulse (surgeon awareness)
          - 2-6mm: strong continuous vibration (caution)
          - <2mm: aggressive warning pattern (imminent danger)
        """
        if nerve_distance_mm > 15.0:
            self._haptic = HapticState()
        elif nerve_distance_mm > 6.0:
            # Gentle awareness pulse
            proximity_ratio = 1.0 - (nerve_distance_mm - 6.0) / 9.0
            self._haptic = HapticState(
                intensity=0.2 + 0.3 * proximity_ratio,
                frequency_hz=2.0 + 3.0 * proximity_ratio,
                pattern="pulse",
                nerve_proximity_active=True,
            )
        elif nerve_distance_mm > 2.0:
            # Strong continuous warning
            proximity_ratio = 1.0 - (nerve_distance_mm - 2.0) / 4.0
            self._haptic = HapticState(
                intensity=0.5 + 0.4 * proximity_ratio,
                frequency_hz=10.0 + 20.0 * proximity_ratio,
                pattern="continuous",
                nerve_proximity_active=True,
            )
        else:
            # Emergency warning
            self._haptic = HapticState(
                intensity=1.0,
                frequency_hz=50.0,
                pattern="warning",
                nerve_proximity_active=True,
            )

        # Force feedback overlay
        if force_n > 0.3:
            self._haptic.intensity = min(1.0, self._haptic.intensity + 0.3)
            self._haptic.pattern = "warning"

    def get_haptic_command(self) -> HapticState:
        """Get current haptic output for the haptic driver."""
        return self._haptic

    def get_audio_alert(self, nerve_distance_mm: float) -> Optional[dict]:
        """Get audio alert parameters for proximity beep.

        Returns:
            dict with 'frequency_hz' and 'duration_ms' for beep, or None
        """
        if nerve_distance_mm > 15.0:
            return None
        elif nerve_distance_mm > 6.0:
            return {"frequency_hz": 440, "duration_ms": 50, "interval_ms": 1000}
        elif nerve_distance_mm > 2.0:
            # Faster beeping as distance decreases
            interval = int(200 + (nerve_distance_mm - 2.0) * 200)
            return {"frequency_hz": 880, "duration_ms": 100, "interval_ms": interval}
        else:
            return {"frequency_hz": 1760, "duration_ms": 200, "interval_ms": 100}

    def set_control_mode(self, mode: ControlMode):
        """Switch control mode (surgeon decision)."""
        self.control_mode = mode

    def toggle_overlay(self, overlay_name: str):
        """Toggle an overlay on/off."""
        if hasattr(self.overlay, overlay_name):
            current = getattr(self.overlay, overlay_name)
            setattr(self.overlay, overlay_name, not current)

    # ── Overlay rendering methods ──

    def _overlay_nerve_map(self, frame: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """Overlay nerve segmentation as colored transparent mask."""
        if cv2 is None:
            return frame
        color_mask = np.zeros_like(frame)
        color_mask[mask > 0.5] = self.overlay.nerve_map_color
        alpha = self.overlay.nerve_map_opacity
        return cv2.addWeighted(frame, 1.0, color_mask, alpha, 0)

    def _overlay_safe_corridor(self, frame: np.ndarray, corridor: np.ndarray) -> np.ndarray:
        if cv2 is None:
            return frame
        color_mask = np.zeros_like(frame)
        color_mask[corridor > 0.5] = self.overlay.safe_corridor_color
        alpha = self.overlay.safe_corridor_opacity
        return cv2.addWeighted(frame, 1.0, color_mask, alpha, 0)

    def _overlay_depth(self, frame: np.ndarray, depth: np.ndarray) -> np.ndarray:
        if cv2 is None:
            return frame
        # Normalize depth for visualization
        depth_norm = ((depth - depth.min()) / (depth.max() - depth.min() + 1e-6) * 255).astype(np.uint8)
        depth_color = cv2.applyColorMap(depth_norm, self.overlay.depth_colormap)

        # Blend as semi-transparent overlay
        return cv2.addWeighted(frame, 0.7, depth_color, 0.3, 0)

    def _overlay_polyps(self, frame: np.ndarray, polyp_boxes: list[dict]) -> np.ndarray:
        if cv2 is None:
            return frame
        for polyp in polyp_boxes:
            box = polyp["box"]  # (x1, y1, x2, y2)
            risk = polyp.get("risk_score", 0.0)
            label = polyp.get("label", "unknown")

            # Color by risk
            if risk > 0.7 or label == "malignant":
                color = self.overlay.polyp_box_color_malignant
                thickness = 3
            else:
                color = self.overlay.polyp_box_color_benign
                thickness = 2

            x1, y1, x2, y2 = [int(v) for v in box]
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)

            # Label with risk score
            text = f"{label} ({risk:.0%})"
            if polyp.get("size_mm"):
                text += f" {polyp['size_mm']:.1f}mm"

            cv2.putText(frame, text, (x1, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

        return frame

    def _overlay_safety_hud(self, frame: np.ndarray, status: dict) -> np.ndarray:
        if cv2 is None:
            return frame
        h, w = frame.shape[:2]

        # Safety state indicator (top-right corner)
        state_colors = {
            "NOMINAL": (50, 200, 50),
            "CAUTION": (50, 200, 255),
            "WARNING": (50, 100, 255),
            "EMERGENCY_STOP": (50, 50, 255),
            "FAULT": (100, 100, 100),
        }
        state = status.get("state", "NOMINAL")
        color = state_colors.get(state, (200, 200, 200))

        # Status box
        cv2.rectangle(frame, (w - 220, 10), (w - 10, 90), (20, 20, 20), -1)
        cv2.rectangle(frame, (w - 220, 10), (w - 10, 90), color, 2)
        cv2.putText(frame, state, (w - 210, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        cv2.putText(
            frame,
            f"Force: {status.get('force_n', 0):.2f}N",
            (w - 210, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1,
        )
        cv2.putText(
            frame,
            f"Nerve: {status.get('nerve_distance_mm', 999):.1f}mm",
            (w - 210, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1,
        )

        return frame

    def _overlay_control_mode(self, frame: np.ndarray) -> np.ndarray:
        if cv2 is None:
            return frame
        mode_labels = {
            ControlMode.MANUAL: "MANUAL",
            ControlMode.SHARED_AUTONOMY: "SHARED AUTO",
            ControlMode.SUPERVISED_AUTONOMY: "SUPERVISED",
        }
        label = mode_labels.get(self.control_mode, "???")
        cv2.putText(frame, f"[{label}]", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
        return frame

    def _overlay_fps(self, frame: np.ndarray) -> np.ndarray:
        if cv2 is None:
            return frame
        now = time.time()
        dt = now - self._last_frame_time
        self._last_frame_time = now
        fps = 1.0 / max(dt, 1e-6)
        self._fps_history.append(fps)
        if len(self._fps_history) > 30:
            self._fps_history.pop(0)
        avg_fps = np.mean(self._fps_history)

        h = frame.shape[0]
        color = (50, 200, 50) if avg_fps >= 25 else (50, 200, 255) if avg_fps >= 15 else (50, 50, 255)
        cv2.putText(frame, f"{avg_fps:.0f} FPS", (10, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        return frame
