"""
EndoRobot System Configuration
==============================
Hierarchical config using Hydra + OmegaConf.
Override any value from CLI: python train.py model.backbone.name=res2net101_v1b_26w_4s
"""

from dataclasses import dataclass, field
from typing import Optional
from omegaconf import MISSING


# ──────────────────────────────────────────────
# MODEL CONFIGURATION
# ──────────────────────────────────────────────

@dataclass
class BackboneConfig:
    name: str = "res2net50_v1b_26w_4s"
    pretrained: bool = True
    pretrained_url: str = (
        "https://shanghuagao.oss-cn-beijing.aliyuncs.com/res2net/"
        "res2net50_v1b_26w_4s-3cf99910.pth"
    )
    freeze_stages: int = 0  # 0 = train all, 1 = freeze stem, etc.
    out_channels: list[int] = field(default_factory=lambda: [256, 512, 1024, 2048])


@dataclass
class FPNConfig:
    in_channels: list[int] = field(default_factory=lambda: [256, 512, 1024, 2048])
    out_channels: int = 256
    num_levels: int = 4  # P2, P3, P4, P5
    use_depthwise: bool = False


@dataclass
class DetectionHeadConfig:
    """Polyp detection + malignancy classification head."""
    enabled: bool = True
    num_classes: int = 3  # background, benign, malignant
    rpn_anchor_sizes: list[int] = field(default_factory=lambda: [32, 64, 128, 256])
    rpn_aspect_ratios: list[float] = field(default_factory=lambda: [0.5, 1.0, 2.0])
    roi_pool_size: int = 7
    score_threshold: float = 0.5
    nms_threshold: float = 0.4
    # Size regression for malignancy risk
    size_regression: bool = True
    # Classification details
    classification_type: str = "adenoma_vs_non"  # or "nice_protocol" or "kudo_pit"


@dataclass
class NerveHeadConfig:
    """Nerve and critical anatomy segmentation head."""
    enabled: bool = True
    num_classes: int = 8  # nerve, artery, vein, connective, safe_plane, muscle, fat, background
    decoder_channels: list[int] = field(default_factory=lambda: [256, 128, 64, 32])
    use_attention: bool = True
    # Two-stage inference: classify presence first, then segment
    two_stage: bool = True
    classifier_threshold: float = 0.3  # low threshold = safer (fewer misses)
    # Loss weighting (safety-critical)
    dice_weight: float = 1.0
    focal_weight: float = 2.0
    boundary_weight: float = 0.5


@dataclass
class NavigationHeadConfig:
    """Depth estimation, pose, and path planning head."""
    enabled: bool = True
    # Depth estimation
    depth_decoder_channels: list[int] = field(default_factory=lambda: [256, 128, 64, 32, 16])
    max_depth: float = 300.0  # mm (typical endoscopic range)
    min_depth: float = 1.0    # mm
    # Pose estimation
    pose_network: str = "resnet18"  # lightweight pose net
    num_pose_frames: int = 2  # pairs for relative pose
    # Path planning
    planner_type: str = "rrt_star"  # "a_star" | "rrt_star" | "potential_field"
    safety_margin_mm: float = 5.0  # minimum clearance from nerves
    replan_frequency_hz: float = 10.0


@dataclass
class FusionConfig:
    """Multi-task fusion and decision layer."""
    method: str = "attention"  # "concat" | "attention" | "gated"
    nerve_veto: bool = True  # nerve detection can halt motion (hard safety)
    polyp_priority_by_risk: bool = True  # approach highest-risk polyps first
    max_velocity_mm_s: float = 10.0  # maximum tip velocity
    emergency_stop_nerve_dist_mm: float = 2.0  # hard stop if within 2mm of nerve


@dataclass
class ModelConfig:
    backbone: BackboneConfig = field(default_factory=BackboneConfig)
    fpn: FPNConfig = field(default_factory=FPNConfig)
    detection_head: DetectionHeadConfig = field(default_factory=DetectionHeadConfig)
    nerve_head: NerveHeadConfig = field(default_factory=NerveHeadConfig)
    navigation_head: NavigationHeadConfig = field(default_factory=NavigationHeadConfig)
    fusion: FusionConfig = field(default_factory=FusionConfig)


# ──────────────────────────────────────────────
# TRAINING CONFIGURATION
# ──────────────────────────────────────────────

@dataclass
class TrainingConfig:
    # General
    seed: int = 42
    epochs: int = 100
    batch_size: int = 4
    num_workers: int = 8
    precision: str = "bf16-mixed"  # "32" | "16-mixed" | "bf16-mixed"

    # Optimizer
    optimizer: str = "adamw"
    lr: float = 1e-4
    weight_decay: float = 1e-4
    warmup_epochs: int = 5
    scheduler: str = "cosine"  # "cosine" | "step" | "plateau"

    # Multi-task loss weights
    lambda_detect: float = 1.0
    lambda_classify: float = 1.0
    lambda_nerve: float = 2.0      # 2x weight (safety-critical)
    lambda_depth: float = 1.0
    lambda_pose: float = 1.0

    # Curriculum (which phase to run)
    phase: int = 1  # 1-5 (see training plan)
    freeze_encoder: bool = False
    freeze_other_heads: bool = False  # freeze heads not being trained

    # Checkpointing
    save_dir: str = "checkpoints"
    save_every_n_epochs: int = 5
    resume_from: Optional[str] = None


# ──────────────────────────────────────────────
# DATA CONFIGURATION
# ──────────────────────────────────────────────

@dataclass
class DatasetPathsConfig:
    # Polyp detection datasets
    polypgen_root: str = "data/raw/polypgen"
    cvc_hdclassif_root: str = "data/raw/cvc_hdclassif"
    polyp_size_root: str = "data/raw/polyp_size"
    colon_root: str = "data/raw/colon"
    hyperkvasir_root: str = "data/raw/hyperkvasir"

    # Nerve segmentation datasets
    spinal_nerve_root: str = "data/raw/spinal_nerve_peng"
    bess_neural_root: str = "data/raw/bess_neural"
    cars_endoscopy_root: str = "data/raw/cars_endoscopy"
    cholecseg8k_root: str = "data/raw/cholecseg8k"

    # Navigation datasets
    scared_root: str = "data/raw/scared"
    endoslam_root: str = "data/raw/endoslam"
    hamlyn_root: str = "data/raw/hamlyn"
    endoscapes_root: str = "data/raw/endoscapes2023"

    # Processed / unified format
    processed_root: str = "data/processed"


@dataclass
class AugmentationConfig:
    # Spatial
    random_crop_size: list[int] = field(default_factory=lambda: [512, 512])
    horizontal_flip_p: float = 0.5
    vertical_flip_p: float = 0.2
    rotation_limit: int = 30
    elastic_transform_p: float = 0.3
    # Color / intensity (important for endoscopy lighting variance)
    brightness_limit: float = 0.3
    contrast_limit: float = 0.3
    hue_shift_limit: int = 20
    clahe_p: float = 0.5  # common in endoscopy preprocessing
    # Synthetic nerve augmentation
    synthetic_nerve_overlay_p: float = 0.2  # paste synthetic nerve textures


@dataclass
class DataConfig:
    paths: DatasetPathsConfig = field(default_factory=DatasetPathsConfig)
    augmentation: AugmentationConfig = field(default_factory=AugmentationConfig)
    image_size: list[int] = field(default_factory=lambda: [512, 512])
    normalize_mean: list[float] = field(default_factory=lambda: [0.485, 0.456, 0.406])
    normalize_std: list[float] = field(default_factory=lambda: [0.229, 0.224, 0.225])


# ──────────────────────────────────────────────
# HARDWARE CONFIGURATION
# ──────────────────────────────────────────────

@dataclass
class CameraConfig:
    type: str = "stereo"  # "stereo" | "mono" | "mono_structured_light"
    resolution: list[int] = field(default_factory=lambda: [1920, 1080])
    fps: int = 30
    fov_degrees: float = 120.0  # wide-angle for 360-like coverage
    baseline_mm: float = 5.0  # stereo baseline
    interface: str = "usb3"  # "usb3" | "csi" | "gige"
    # Camera intrinsics (calibrated per device)
    fx: float = 800.0
    fy: float = 800.0
    cx: float = 960.0
    cy: float = 540.0
    # Distortion coefficients (fisheye model for wide-angle)
    distortion_model: str = "fisheye"  # "fisheye" | "radtan"
    k1: float = 0.0
    k2: float = 0.0
    k3: float = 0.0
    k4: float = 0.0


@dataclass
class ActuatorConfig:
    """Robotic endoscope actuator configuration."""
    type: str = "cable_driven"  # "cable_driven" | "pneumatic" | "piezo"
    num_dof: int = 4  # tip: 2 bend axes + 1 rotation + 1 insertion
    max_bend_angle_deg: float = 180.0
    max_rotation_deg: float = 360.0
    max_insertion_speed_mm_s: float = 20.0
    # Control
    control_frequency_hz: float = 100.0
    position_feedback: bool = True
    force_feedback: bool = True  # critical for nerve avoidance
    max_contact_force_n: float = 0.5  # hard limit
    # Communication
    interface: str = "serial"  # "serial" | "canbus" | "ethercat"
    port: str = "/dev/ttyUSB0"
    baudrate: int = 115200


@dataclass
class IlluminationConfig:
    type: str = "led_ring"  # "led_ring" | "fiber_optic" | "laser"
    white_light: bool = True
    nbi_capable: bool = True  # Narrow-Band Imaging (enhances vasculature)
    fluorescence_capable: bool = False
    brightness_levels: int = 10
    auto_exposure: bool = True


@dataclass
class ComputeConfig:
    """Onboard compute unit configuration."""
    platform: str = "nvidia_orin"  # "nvidia_orin" | "nvidia_xavier" | "x86_rtx4090"
    tensorrt_enabled: bool = True
    tensorrt_precision: str = "fp16"  # "fp32" | "fp16" | "int8"
    max_power_watts: float = 60.0  # for embedded platforms
    # Model optimization
    torch_compile: bool = True
    compile_backend: str = "inductor"


@dataclass
class SafetyConfig:
    """Hardware safety limits — these are NON-NEGOTIABLE."""
    # Force limits
    max_contact_force_n: float = 0.5
    force_sensor_type: str = "strain_gauge"  # "strain_gauge" | "capacitive" | "optical"
    force_sampling_hz: float = 1000.0

    # Emergency stop
    e_stop_hardware: bool = True  # physical e-stop button
    e_stop_software: bool = True  # ML-triggered stop
    nerve_proximity_stop_mm: float = 2.0
    excessive_force_stop_n: float = 0.3

    # Watchdog
    watchdog_timeout_ms: int = 100  # if no command in 100ms, stop all motors
    heartbeat_frequency_hz: float = 50.0

    # Redundancy
    dual_channel_sensing: bool = True  # two independent sensor paths
    voting_logic: str = "2oo3"  # 2-out-of-3 voting for critical decisions


@dataclass
class SurgeonInterfaceConfig:
    """Surgeon's control and display interface."""
    display_type: str = "4k_monitor"  # "4k_monitor" | "head_mounted" | "3d_stereo"
    overlay_nerve_map: bool = True
    overlay_polyp_markers: bool = True
    overlay_safe_corridor: bool = True
    overlay_depth_map: bool = False  # optional, can be toggled
    # Haptic feedback
    haptic_enabled: bool = True
    haptic_type: str = "vibrotactile"  # "vibrotactile" | "force_feedback_joystick"
    haptic_nerve_warning: bool = True  # buzz when approaching nerve
    # Audio
    audio_alerts: bool = True
    nerve_proximity_beep: bool = True  # increasing frequency as approach
    # Control mode
    control_mode: str = "shared_autonomy"  # "manual" | "shared_autonomy" | "supervised_auto"
    autonomy_level: float = 0.5  # 0 = full manual, 1 = full auto
    surgeon_override_priority: bool = True  # surgeon ALWAYS has final say


@dataclass
class HardwareConfig:
    camera: CameraConfig = field(default_factory=CameraConfig)
    actuator: ActuatorConfig = field(default_factory=ActuatorConfig)
    illumination: IlluminationConfig = field(default_factory=IlluminationConfig)
    compute: ComputeConfig = field(default_factory=ComputeConfig)
    safety: SafetyConfig = field(default_factory=SafetyConfig)
    surgeon_interface: SurgeonInterfaceConfig = field(default_factory=SurgeonInterfaceConfig)


# ──────────────────────────────────────────────
# ROOT CONFIG
# ──────────────────────────────────────────────

@dataclass
class EndoRobotConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    data: DataConfig = field(default_factory=DataConfig)
    hardware: HardwareConfig = field(default_factory=HardwareConfig)

    # System-level
    project_name: str = "endoscope_robot"
    experiment_name: str = "v0.1_baseline"
    log_dir: str = "logs"
    debug: bool = False
