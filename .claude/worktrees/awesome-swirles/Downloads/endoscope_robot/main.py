"""
EndoRobot — Multi-Task Endoscopic Robotic System
=================================================

Usage:
    # Run real-time inference (production)
    python main.py mode=inference checkpoint=checkpoints/best.pth

    # Train from scratch
    python main.py mode=train training.phase=1

    # Resume training
    python main.py mode=train training.resume_from=checkpoints/phase2_epoch50.pth

    # Run in simulation (no hardware)
    python main.py mode=inference hardware.compute.platform=simulation
"""

import logging
import sys

from config import EndoRobotConfig

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("endorobot.log"),
    ],
)
logger = logging.getLogger("endorobot")


def run_inference(config: EndoRobotConfig, checkpoint: str):
    """Start the real-time inference pipeline."""
    from inference.pipeline.realtime_pipeline import InferencePipeline

    pipeline = InferencePipeline(config, model_checkpoint=checkpoint)
    pipeline.start()


def run_training(config: EndoRobotConfig):
    """Run model training."""
    import torch
    from models.endorobot import EndoRobotModel
    from models.losses import MultiTaskLoss

    logger.info(f"Training phase {config.training.phase}")
    logger.info(f"Device: {'cuda' if torch.cuda.is_available() else 'cpu'}")

    # Build model
    model = EndoRobotModel(config.model)
    param_counts = model.count_parameters()
    logger.info(f"Model parameters: {param_counts}")

    # Build loss
    criterion = MultiTaskLoss(
        lambda_detect=config.training.lambda_detect,
        lambda_classify=config.training.lambda_classify,
        lambda_nerve=config.training.lambda_nerve,
        lambda_depth=config.training.lambda_depth,
        lambda_pose=config.training.lambda_pose,
    )

    # Build optimizer with differential LR
    param_groups = model.get_parameter_groups(config.training.lr)
    if config.training.optimizer == "adamw":
        optimizer = torch.optim.AdamW(
            param_groups,
            weight_decay=config.training.weight_decay,
        )
    else:
        optimizer = torch.optim.SGD(
            param_groups,
            momentum=0.9,
            weight_decay=config.training.weight_decay,
        )

    # Resume if specified
    start_epoch = 0
    if config.training.resume_from:
        ckpt = torch.load(config.training.resume_from, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_epoch = ckpt.get("epoch", 0)
        logger.info(f"Resumed from epoch {start_epoch}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    logger.info("Training loop ready. Dataloader setup required per phase.")
    logger.info(f"Phase {config.training.phase} training plan:")

    phase_descriptions = {
        1: "Pre-train shared encoder on combined endoscopic imagery",
        2: "Train detection head on PolypGen + CVC-HDClassif + Polyp-Size",
        3: "Train nerve head on CholecSeg8k → Peng spinal → BESS neural",
        4: "Train navigation head on SCARED → EndoSLAM → Hamlyn",
        5: "End-to-end joint fine-tuning with weighted multi-task loss",
    }
    logger.info(f"  → {phase_descriptions.get(config.training.phase, 'Unknown phase')}")


def run_diagnostics(config: EndoRobotConfig):
    """Run hardware diagnostics."""
    logger.info("Running hardware diagnostics...")

    from hardware.sensors.camera_driver import StereoCameraDriver
    from hardware.sensors.force_sensor import ForceSensorDriver
    from hardware.actuators.actuator_driver import ActuatorDriver

    # Camera
    logger.info("Testing camera...")
    cam = StereoCameraDriver(
        resolution=tuple(config.hardware.camera.resolution),
        fps=config.hardware.camera.fps,
    )
    if cam.open():
        frame = cam.capture_single()
        if frame is not None:
            logger.info(f"  Camera OK: {frame.left.shape}, frame #{frame.frame_number}")
        else:
            logger.warning("  Camera opened but no frame captured")
        cam.close()
    else:
        logger.warning("  Camera failed to open")

    # Force sensors
    logger.info("Testing force sensors...")
    force = ForceSensorDriver()
    if force.connect():
        force.start()
        import time
        time.sleep(0.5)
        diag = force.get_diagnostics()
        logger.info(f"  Force sensors: {diag}")
        force.stop()
        force.disconnect()

    # Actuators
    logger.info("Testing actuators...")
    act = ActuatorDriver(port=config.hardware.actuator.port)
    if act.connect():
        status = act.read_status()
        logger.info(f"  Actuator status: {status}")
        act.disconnect()

    logger.info("Diagnostics complete.")


def main():
    """Entry point."""
    import argparse

    parser = argparse.ArgumentParser(description="EndoRobot System")
    parser.add_argument("--mode", choices=["inference", "train", "diagnostics"], default="inference")
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--phase", type=int, default=None)
    args = parser.parse_args()

    config = EndoRobotConfig()

    if args.phase:
        config.training.phase = args.phase

    if args.mode == "inference":
        if not args.checkpoint:
            logger.error("Checkpoint required for inference mode: --checkpoint path/to/model.pth")
            sys.exit(1)
        run_inference(config, args.checkpoint)
    elif args.mode == "train":
        run_training(config)
    elif args.mode == "diagnostics":
        run_diagnostics(config)


if __name__ == "__main__":
    main()
