"""
Real-Time Inference Pipeline
=============================
The main control loop that connects ML inference to hardware actuation.

Runs at 30Hz (matching camera FPS):
  1. Capture stereo frame
  2. Run multi-task model inference
  3. Fuse outputs → robot command
  4. Apply safety limits
  5. Send to actuators
  6. Update surgeon display

Thread architecture:
  - Main thread: inference + fusion + display
  - Camera thread: frame capture (30Hz)
  - Safety thread: force monitoring + watchdog (1kHz)
  - Actuator thread: motor control (100Hz)
"""

from __future__ import annotations

import time
import logging
from dataclasses import dataclass
from typing import Optional
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from models.endorobot import EndoRobotModel
from config import EndoRobotConfig
from hardware.safety_controller import SafetyController, SafetyLimits, SafetyState
from hardware.surgeon_interface import SurgeonInterface, ControlMode
from hardware.sensors.camera_driver import StereoCameraDriver, CameraFrame
from hardware.sensors.force_sensor import ForceSensorDriver
from hardware.actuators.actuator_driver import ActuatorDriver

logger = logging.getLogger(__name__)


@dataclass
class PipelineStats:
    """Real-time performance statistics."""
    inference_time_ms: float = 0.0
    total_loop_time_ms: float = 0.0
    fps: float = 0.0
    frames_processed: int = 0
    emergency_stops: int = 0
    polyps_detected: int = 0
    nerve_detections: int = 0


class InferencePipeline:
    """Main real-time pipeline connecting ML model to robot hardware.

    This is the central coordinator that:
    1. Gets frames from the camera
    2. Runs the multi-task neural network
    3. Applies safety constraints
    4. Commands the actuators
    5. Updates the surgeon display
    """

    def __init__(
        self,
        config: EndoRobotConfig,
        model_checkpoint: Optional[str] = None,
    ):
        self.config = config
        self._running = False
        self._stats = PipelineStats()

        # ── Device setup ──
        if torch.cuda.is_available():
            self.device = torch.device("cuda")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            self.device = torch.device("mps")
        else:
            self.device = torch.device("cpu")
        logger.info(f"Using device: {self.device}")

        # ── ML Model ──
        self.model = EndoRobotModel(config.model).to(self.device)
        self.model.eval()

        if model_checkpoint:
            self._load_checkpoint(model_checkpoint)

        # TensorRT optimization (if available)
        if config.hardware.compute.tensorrt_enabled:
            self._optimize_model()

        # ── Hardware drivers ──
        hw = config.hardware

        self.camera = StereoCameraDriver(
            resolution=tuple(hw.camera.resolution),
            fps=hw.camera.fps,
            interface=hw.camera.interface,
        )

        self.force_sensor = ForceSensorDriver(
            num_sensors=3,
            sampling_hz=hw.safety.force_sampling_hz,
        )

        self.actuator = ActuatorDriver(
            port=hw.actuator.port,
            baudrate=hw.actuator.baudrate,
            max_bend_deg=hw.actuator.max_bend_angle_deg,
            max_rotation_deg=hw.actuator.max_rotation_deg,
            control_frequency_hz=hw.actuator.control_frequency_hz,
        )

        # ── Safety controller (independent, runs at 1kHz) ──
        self.safety = SafetyController(
            limits=SafetyLimits(
                max_contact_force_n=hw.safety.max_contact_force_n,
                emergency_stop_distance_mm=hw.safety.nerve_proximity_stop_mm,
            ),
            on_emergency_stop=self._on_emergency_stop,
            on_state_change=self._on_safety_state_change,
        )

        # ── Surgeon interface ──
        self.surgeon_ui = SurgeonInterface(
            control_mode=ControlMode[hw.surgeon_interface.control_mode.upper()],
        )

        # ── Frame buffer for pose estimation ──
        self._prev_frame_tensor: Optional[torch.Tensor] = None

        # Preprocessing constants
        self._mean = torch.tensor(config.data.normalize_mean).view(1, 3, 1, 1).to(self.device)
        self._std = torch.tensor(config.data.normalize_std).view(1, 3, 1, 1).to(self.device)
        self._input_size = tuple(config.data.image_size)

    def start(self):
        """Initialize all subsystems and start the control loop."""
        logger.info("Starting EndoRobot inference pipeline...")

        # Connect hardware
        self.camera.open()
        self.force_sensor.connect()
        self.actuator.connect()

        # Start background threads
        self.camera.start_streaming()
        self.force_sensor.start(
            on_overforce=lambda f: self.safety.update_force_channel(0, f, True)
        )
        self.safety.start()

        # Main inference loop
        self._running = True
        logger.info("Pipeline running. Press Ctrl+C to stop.")

        try:
            self._main_loop()
        except KeyboardInterrupt:
            logger.info("Shutdown requested")
        finally:
            self.stop()

    def stop(self):
        """Gracefully shut down all subsystems."""
        logger.info("Stopping pipeline...")
        self._running = False

        self.actuator.emergency_stop()
        self.safety.stop()
        self.force_sensor.stop()
        self.camera.stop_streaming()

        self.actuator.disconnect()
        self.force_sensor.disconnect()
        self.camera.close()

        logger.info(f"Pipeline stopped. Stats: {self._stats}")

    def _main_loop(self):
        """Main control loop running at camera FPS."""
        target_interval = 1.0 / self.config.hardware.camera.fps

        while self._running:
            loop_start = time.time()

            # Send heartbeat to safety controller
            self.safety.heartbeat()

            # 1. Get latest camera frame
            frame = self.camera.get_latest_frame()
            if frame is None:
                time.sleep(0.001)
                continue

            # 2. Preprocess
            input_tensor, frame_pair = self._preprocess_frame(frame)

            # 3. Run model inference
            inference_start = time.time()
            with torch.no_grad():
                outputs = self.model(
                    input_tensor,
                    frame_pairs=frame_pair,
                )
            inference_time = (time.time() - inference_start) * 1000
            self._stats.inference_time_ms = inference_time

            # 4. Post-process model outputs
            processed = self._postprocess(outputs, frame)

            # 5. Update safety controller with ML results
            if processed.get("nerve_distance_mm") is not None:
                self.safety.update_nerve_distance(processed["nerve_distance_mm"])

            # 6. Get velocity command from fusion layer
            velocity = processed.get("velocity", np.zeros(3))
            angular = processed.get("angular_velocity", np.zeros(3))

            # 7. Apply safety limits
            self.safety.set_velocity_command(velocity, angular)
            safe_vel = self.safety.safe_velocity
            safe_ang = self.safety.safe_angular_velocity

            # 8. Convert to joint space and send to actuator
            joint_vel = self.actuator.cartesian_to_joint(safe_vel, safe_ang)
            self.actuator.set_velocity(joint_vel)

            # 9. Update surgeon display
            display_frame = self.surgeon_ui.render_frame(
                rgb_frame=frame.left,
                nerve_mask=processed.get("nerve_mask"),
                polyp_boxes=processed.get("polyp_boxes"),
                safe_corridor=processed.get("safe_corridor"),
                depth_map=processed.get("depth_map"),
                safety_status=self.safety.get_status(),
            )

            # 10. Update haptic feedback
            nerve_dist = processed.get("nerve_distance_mm", float("inf"))
            force, _ = self.force_sensor.get_voted_force()
            self.surgeon_ui.update_haptic(nerve_dist, force)

            # Stats
            self._stats.frames_processed += 1
            loop_time = (time.time() - loop_start) * 1000
            self._stats.total_loop_time_ms = loop_time
            self._stats.fps = 1000.0 / max(loop_time, 1)

            # Log periodically
            if self._stats.frames_processed % 100 == 0:
                logger.info(
                    f"Frame {self._stats.frames_processed}: "
                    f"inference={inference_time:.1f}ms, "
                    f"loop={loop_time:.1f}ms, "
                    f"fps={self._stats.fps:.1f}, "
                    f"safety={self.safety.state.name}"
                )

            # Maintain frame rate
            elapsed = time.time() - loop_start
            sleep_time = target_interval - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)

    def _preprocess_frame(
        self, frame: CameraFrame
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Convert camera frame to model input tensors."""
        # BGR → RGB, HWC → CHW, normalize
        img = frame.left[:, :, ::-1].copy()  # BGR to RGB
        img = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
        img = img.unsqueeze(0).to(self.device)

        # Resize to model input size
        if img.shape[2:] != self._input_size:
            img = F.interpolate(img, size=self._input_size, mode="bilinear", align_corners=False)

        # Normalize
        img = (img - self._mean) / self._std

        # Build frame pair for pose estimation
        frame_pair = None
        if self._prev_frame_tensor is not None:
            frame_pair = torch.cat([self._prev_frame_tensor, img], dim=1)
        self._prev_frame_tensor = img

        return img, frame_pair

    def _postprocess(self, outputs: dict, frame: CameraFrame) -> dict:
        """Convert raw model outputs to numpy arrays for hardware."""
        result = {}
        h, w = frame.left.shape[:2]

        # Detection
        det = outputs.get("detection", {})
        if det.get("class_logits") is not None and det["class_logits"].shape[0] > 0:
            probs = F.softmax(det["class_logits"], dim=1).cpu().numpy()
            boxes = det.get("proposals", torch.empty(0, 5)).cpu().numpy()
            risks = det.get("risk_score", torch.empty(0, 1)).cpu().numpy()
            sizes = det.get("size_pred", torch.empty(0, 1)).cpu().numpy()

            polyp_boxes = []
            for i in range(min(len(probs), len(boxes))):
                label_idx = probs[i].argmax()
                if label_idx > 0 and probs[i, label_idx] > 0.5:
                    polyp_boxes.append({
                        "box": boxes[i, 1:] if boxes.shape[1] > 4 else boxes[i],
                        "label": "malignant" if label_idx == 2 else "benign",
                        "risk_score": float(risks[i]) if i < len(risks) else 0.0,
                        "size_mm": float(sizes[i]) if i < len(sizes) else 0.0,
                        "confidence": float(probs[i, label_idx]),
                    })
            result["polyp_boxes"] = polyp_boxes
            self._stats.polyps_detected += len(polyp_boxes)

        # Nerve segmentation
        nerve = outputs.get("nerve", {})
        if nerve.get("seg_logits") is not None:
            seg = nerve["seg_logits"]
            nerve_probs = F.softmax(seg, dim=1)[0, 1]  # class 1 = nerve
            nerve_mask = (nerve_probs > 0.5).cpu().numpy()

            # Resize to display resolution
            import cv2
            if cv2 is not None:
                nerve_mask = cv2.resize(
                    nerve_mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST
                )

            result["nerve_mask"] = nerve_mask

            # Compute nerve distance (for safety controller)
            if nerve_mask.any():
                # Distance from image center to nearest nerve pixel
                center = np.array([h // 2, w // 2])
                nerve_pixels = np.argwhere(nerve_mask > 0)
                distances = np.linalg.norm(nerve_pixels - center, axis=1)
                min_pixel_dist = distances.min()
                # Convert pixel distance to mm (rough approximation using depth)
                depth_mm = 50.0  # default if no depth available
                nav = outputs.get("navigation", {})
                if nav.get("depth") is not None:
                    depth_mm = nav["depth"][0, 0, h // 2, w // 2].item()
                result["nerve_distance_mm"] = min_pixel_dist * depth_mm / self.config.hardware.camera.fx
                self._stats.nerve_detections += 1
            else:
                result["nerve_distance_mm"] = 100.0  # far away

        # Navigation
        nav = outputs.get("navigation", {})
        if nav.get("depth") is not None:
            depth = nav["depth"][0, 0].cpu().numpy()
            import cv2
            if cv2 is not None:
                depth = cv2.resize(depth, (w, h), interpolation=cv2.INTER_LINEAR)
            result["depth_map"] = depth

        if nav.get("safe_corridor") is not None:
            corridor = nav["safe_corridor"][0, 0].cpu().numpy()
            import cv2
            if cv2 is not None:
                corridor = cv2.resize(corridor, (w, h), interpolation=cv2.INTER_NEAREST)
            result["safe_corridor"] = corridor

        # Fusion velocity commands
        fusion = outputs.get("fusion", {})
        if fusion.get("velocity") is not None:
            result["velocity"] = fusion["velocity"][0].cpu().numpy()
            result["angular_velocity"] = fusion["angular_velocity"][0].cpu().numpy()

        return result

    def _load_checkpoint(self, path: str):
        """Load model weights from checkpoint."""
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        if "model_state_dict" in checkpoint:
            self.model.load_state_dict(checkpoint["model_state_dict"])
        else:
            self.model.load_state_dict(checkpoint)
        logger.info(f"Loaded checkpoint from {path}")

    def _optimize_model(self):
        """Apply TensorRT or torch.compile optimization."""
        try:
            if self.config.hardware.compute.torch_compile:
                self.model = torch.compile(
                    self.model,
                    backend=self.config.hardware.compute.compile_backend,
                    mode="reduce-overhead",
                )
                logger.info("Model compiled with torch.compile")
        except Exception as e:
            logger.warning(f"Model optimization failed: {e}")

    def _on_emergency_stop(self, reason: str):
        """Callback when safety controller triggers e-stop."""
        logger.critical(f"EMERGENCY STOP: {reason}")
        self.actuator.emergency_stop()
        self._stats.emergency_stops += 1

    def _on_safety_state_change(self, old_state: SafetyState, new_state: SafetyState, reason: str):
        """Callback when safety state changes."""
        logger.info(f"Safety: {old_state.name} → {new_state.name} ({reason})")
