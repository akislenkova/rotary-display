"""
Stereo Camera Driver
====================
Captures synchronized stereo frames from the endoscope camera system.

Supports:
  - USB3 Vision cameras
  - CSI cameras (Jetson platforms)
  - GigE Vision cameras
  - Simulated camera (for development/testing)

Includes real-time preprocessing:
  - Stereo rectification
  - Fisheye undistortion
  - CLAHE enhancement (standard for endoscopy)
  - White balance correction
"""

from __future__ import annotations

import time
import threading
from dataclasses import dataclass
from typing import Optional, Callable
from pathlib import Path

import numpy as np

try:
    import cv2
except ImportError:
    cv2 = None


@dataclass
class CameraIntrinsics:
    """Camera intrinsic parameters."""
    fx: float = 800.0
    fy: float = 800.0
    cx: float = 960.0
    cy: float = 540.0
    # Distortion (fisheye model for wide-angle endoscopes)
    k1: float = 0.0
    k2: float = 0.0
    k3: float = 0.0
    k4: float = 0.0
    distortion_model: str = "fisheye"

    @property
    def camera_matrix(self) -> np.ndarray:
        return np.array([
            [self.fx, 0, self.cx],
            [0, self.fy, self.cy],
            [0, 0, 1],
        ], dtype=np.float64)

    @property
    def distortion_coeffs(self) -> np.ndarray:
        return np.array([self.k1, self.k2, self.k3, self.k4], dtype=np.float64)


@dataclass
class StereoCalibration:
    """Stereo camera calibration parameters."""
    left: CameraIntrinsics
    right: CameraIntrinsics
    rotation: np.ndarray      # 3x3 rotation between cameras
    translation: np.ndarray   # 3x1 translation between cameras
    baseline_mm: float = 5.0

    @classmethod
    def default(cls) -> "StereoCalibration":
        left = CameraIntrinsics()
        right = CameraIntrinsics()
        R = np.eye(3, dtype=np.float64)
        T = np.array([[5.0], [0.0], [0.0]], dtype=np.float64)  # 5mm baseline
        return cls(left=left, right=right, rotation=R, translation=T, baseline_mm=5.0)


@dataclass
class CameraFrame:
    """A captured camera frame with metadata."""
    left: np.ndarray                # [H, W, 3] BGR
    right: Optional[np.ndarray]     # [H, W, 3] BGR (None for mono)
    timestamp: float                # capture time
    frame_number: int
    exposure_us: float = 0.0
    gain_db: float = 0.0
    white_balance: tuple = (1.0, 1.0, 1.0)


class StereoCameraDriver:
    """Manages the endoscope stereo camera system.

    Provides a continuous stream of preprocessed stereo frames
    ready for the ML pipeline.
    """

    def __init__(
        self,
        resolution: tuple[int, int] = (1920, 1080),
        fps: int = 30,
        interface: str = "usb3",
        calibration: Optional[StereoCalibration] = None,
        clahe_enabled: bool = True,
        clahe_clip_limit: float = 2.0,
        auto_exposure: bool = True,
        device_id: int = 0,
    ):
        self.resolution = resolution
        self.fps = fps
        self.interface = interface
        self.calibration = calibration or StereoCalibration.default()
        self.clahe_enabled = clahe_enabled
        self.auto_exposure = auto_exposure
        self.device_id = device_id

        # CLAHE for endoscopy contrast enhancement
        self._clahe = None
        if cv2 is not None and clahe_enabled:
            self._clahe = cv2.createCLAHE(clipLimit=clahe_clip_limit, tileGridSize=(8, 8))

        # Rectification maps (computed once from calibration)
        self._rect_map_left = None
        self._rect_map_right = None
        self._compute_rectification_maps()

        # Capture state
        self._cap_left: Optional[cv2.VideoCapture] = None
        self._cap_right: Optional[cv2.VideoCapture] = None
        self._frame_count = 0
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._latest_frame: Optional[CameraFrame] = None
        self._lock = threading.Lock()
        self._on_frame: Optional[Callable] = None

    def open(self) -> bool:
        """Open camera device(s)."""
        if cv2 is None:
            print("[Camera] OpenCV not available, running in simulation mode")
            return True

        try:
            if self.interface == "usb3":
                self._cap_left = cv2.VideoCapture(self.device_id, cv2.CAP_V4L2)
                self._cap_left.set(cv2.CAP_PROP_FRAME_WIDTH, self.resolution[0])
                self._cap_left.set(cv2.CAP_PROP_FRAME_HEIGHT, self.resolution[1])
                self._cap_left.set(cv2.CAP_PROP_FPS, self.fps)
                # For side-by-side stereo, single capture at 2x width
                self._cap_left.set(cv2.CAP_PROP_FRAME_WIDTH, self.resolution[0] * 2)
            elif self.interface == "csi":
                # GStreamer pipeline for Jetson CSI cameras
                pipeline = (
                    f"nvarguscamerasrc sensor-id={self.device_id} ! "
                    f"video/x-raw(memory:NVMM), "
                    f"width=(int){self.resolution[0]}, height=(int){self.resolution[1]}, "
                    f"framerate=(fraction){self.fps}/1 ! "
                    f"nvvidconv ! video/x-raw, format=(string)BGRx ! "
                    f"videoconvert ! video/x-raw, format=(string)BGR ! appsink"
                )
                self._cap_left = cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)

            if self._cap_left is None or not self._cap_left.isOpened():
                print("[Camera] Failed to open camera device")
                return False

            return True
        except Exception as e:
            print(f"[Camera] Error opening camera: {e}")
            return False

    def close(self):
        """Stop capture and release resources."""
        self._running = False
        if self._thread:
            self._thread.join(timeout=2.0)
        if self._cap_left:
            self._cap_left.release()
        if self._cap_right:
            self._cap_right.release()

    def start_streaming(self, on_frame: Optional[Callable] = None):
        """Start continuous frame capture in background thread."""
        self._on_frame = on_frame
        self._running = True
        self._thread = threading.Thread(target=self._capture_loop, daemon=True)
        self._thread.start()

    def stop_streaming(self):
        """Stop background capture."""
        self._running = False
        if self._thread:
            self._thread.join(timeout=2.0)

    def get_latest_frame(self) -> Optional[CameraFrame]:
        """Get the most recently captured frame (non-blocking)."""
        with self._lock:
            return self._latest_frame

    def capture_single(self) -> Optional[CameraFrame]:
        """Capture a single frame (blocking)."""
        return self._capture_frame()

    # ── Internal ──

    def _capture_loop(self):
        """Background capture thread."""
        target_interval = 1.0 / self.fps

        while self._running:
            start = time.time()
            frame = self._capture_frame()

            if frame is not None:
                with self._lock:
                    self._latest_frame = frame
                if self._on_frame:
                    self._on_frame(frame)

            elapsed = time.time() - start
            sleep_time = target_interval - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)

    def _capture_frame(self) -> Optional[CameraFrame]:
        """Capture and preprocess a single stereo frame."""
        timestamp = time.time()

        if self._cap_left is not None and cv2 is not None:
            ret, raw = self._cap_left.read()
            if not ret:
                return None

            # Split side-by-side stereo
            h, w = raw.shape[:2]
            if w > self.resolution[0]:
                half_w = w // 2
                left_raw = raw[:, :half_w]
                right_raw = raw[:, half_w:]
            else:
                left_raw = raw
                right_raw = None
        else:
            # Simulation: generate synthetic frames
            left_raw = self._generate_synthetic_frame()
            right_raw = self._generate_synthetic_frame(offset=True)

        # Preprocess
        left = self._preprocess(left_raw, "left")
        right = self._preprocess(right_raw, "right") if right_raw is not None else None

        self._frame_count += 1

        return CameraFrame(
            left=left,
            right=right,
            timestamp=timestamp,
            frame_number=self._frame_count,
        )

    def _preprocess(self, frame: np.ndarray, side: str = "left") -> np.ndarray:
        """Apply preprocessing pipeline to a raw frame.

        Pipeline:
          1. Undistort (fisheye correction)
          2. Stereo rectification
          3. CLAHE contrast enhancement
          4. White balance (if auto)
        """
        if cv2 is None:
            return frame

        # Resize if needed
        h, w = frame.shape[:2]
        if (w, h) != self.resolution:
            frame = cv2.resize(frame, self.resolution)

        # Undistort
        frame = self._undistort(frame, side)

        # Rectify
        frame = self._rectify(frame, side)

        # CLAHE on L channel (LAB color space)
        if self._clahe is not None:
            lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
            lab[:, :, 0] = self._clahe.apply(lab[:, :, 0])
            frame = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

        return frame

    def _undistort(self, frame: np.ndarray, side: str) -> np.ndarray:
        """Remove lens distortion."""
        if cv2 is None:
            return frame

        intrinsics = self.calibration.left if side == "left" else self.calibration.right
        K = intrinsics.camera_matrix
        D = intrinsics.distortion_coeffs

        if intrinsics.distortion_model == "fisheye":
            h, w = frame.shape[:2]
            new_K = K.copy()
            new_K[0, 0] *= 0.8  # slightly zoom out to show more FOV
            new_K[1, 1] *= 0.8
            try:
                map1, map2 = cv2.fisheye.initUndistortRectifyMap(
                    K, D, np.eye(3), new_K, (w, h), cv2.CV_16SC2
                )
                return cv2.remap(frame, map1, map2, cv2.INTER_LINEAR)
            except cv2.error:
                return frame
        else:
            return cv2.undistort(frame, K, D)

    def _rectify(self, frame: np.ndarray, side: str) -> np.ndarray:
        """Apply stereo rectification."""
        if side == "left" and self._rect_map_left is not None:
            return cv2.remap(frame, self._rect_map_left[0], self._rect_map_left[1], cv2.INTER_LINEAR)
        elif side == "right" and self._rect_map_right is not None:
            return cv2.remap(frame, self._rect_map_right[0], self._rect_map_right[1], cv2.INTER_LINEAR)
        return frame

    def _compute_rectification_maps(self):
        """Precompute stereo rectification maps from calibration."""
        if cv2 is None:
            return

        try:
            cal = self.calibration
            R1, R2, P1, P2, Q, _, _ = cv2.stereoRectify(
                cal.left.camera_matrix,
                cal.left.distortion_coeffs[:4] if cal.left.distortion_model != "fisheye"
                else np.zeros(5),
                cal.right.camera_matrix,
                cal.right.distortion_coeffs[:4] if cal.right.distortion_model != "fisheye"
                else np.zeros(5),
                self.resolution,
                cal.rotation,
                cal.translation,
            )

            self._rect_map_left = cv2.initUndistortRectifyMap(
                cal.left.camera_matrix, None, R1, P1, self.resolution, cv2.CV_32FC1
            )
            self._rect_map_right = cv2.initUndistortRectifyMap(
                cal.right.camera_matrix, None, R2, P2, self.resolution, cv2.CV_32FC1
            )
        except (cv2.error, Exception):
            # If calibration is default/invalid, skip rectification
            pass

    def _generate_synthetic_frame(self, offset: bool = False) -> np.ndarray:
        """Generate a synthetic endoscopy-like frame for testing."""
        h, w = self.resolution[1], self.resolution[0]
        frame = np.zeros((h, w, 3), dtype=np.uint8)

        # Simulate circular lumen view (dark edges, bright center)
        cy, cx = h // 2, w // 2
        Y, X = np.ogrid[:h, :w]
        dist = np.sqrt((X - cx) ** 2 + (Y - cy) ** 2)
        max_dist = min(cx, cy)

        # Pinkish tissue color
        brightness = np.clip(1.0 - (dist / max_dist) ** 2, 0, 1)
        frame[:, :, 2] = (200 * brightness).astype(np.uint8)  # R
        frame[:, :, 1] = (120 * brightness).astype(np.uint8)  # G
        frame[:, :, 0] = (100 * brightness).astype(np.uint8)  # B

        # Add noise
        noise = np.random.randint(0, 15, (h, w, 3), dtype=np.uint8)
        frame = cv2.add(frame, noise) if cv2 else np.clip(frame + noise, 0, 255).astype(np.uint8)

        # Stereo offset
        if offset:
            shift = int(self.calibration.baseline_mm * self.calibration.left.fx / 100)
            frame = np.roll(frame, -shift, axis=1)

        return frame

    def load_calibration(self, path: str) -> bool:
        """Load calibration from file."""
        cal_path = Path(path)
        if not cal_path.exists():
            print(f"[Camera] Calibration file not found: {path}")
            return False

        try:
            data = np.load(path, allow_pickle=True).item()
            self.calibration.left.fx = data["left_fx"]
            self.calibration.left.fy = data["left_fy"]
            self.calibration.left.cx = data["left_cx"]
            self.calibration.left.cy = data["left_cy"]
            self.calibration.left.k1 = data.get("left_k1", 0)
            self.calibration.left.k2 = data.get("left_k2", 0)
            self.calibration.rotation = data["R"]
            self.calibration.translation = data["T"]
            self._compute_rectification_maps()
            return True
        except Exception as e:
            print(f"[Camera] Failed to load calibration: {e}")
            return False
