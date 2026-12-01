"""
Training Script
===============
Phase-based curriculum training for the EndoRobot multi-task model.

Usage:
    python scripts/train.py --phase 1 --epochs 50 --batch-size 4
    python scripts/train.py --phase 2 --resume checkpoints/phase1_best.pth
    python scripts/train.py --phase 5 --epochs 30 --lr 1e-5  # joint fine-tune

Phases:
    1: Pre-train shared encoder on combined endoscopic imagery
    2: Train detection head (PolypGen + CVC-HDClassif + Polyp-Size)
    3: Train nerve head (CholecSeg8k → Spinal Nerve → BESS Neural)
    4: Train navigation head (SCARED → EndoSLAM → Hamlyn)
    5: End-to-end joint fine-tuning with weighted multi-task loss
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import EndoRobotConfig
from models.endorobot import EndoRobotModel
from models.losses import MultiTaskLoss
from data.datasets import build_phase_dataset
from data.loaders import build_dataloader
from data.transforms import build_train_transforms, build_val_transforms
from utils import MetricTracker, Timer, save_checkpoint, load_checkpoint, count_parameters

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(), logging.FileHandler("training.log")],
)
logger = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(description="EndoRobot Training")
    parser.add_argument("--phase", type=int, required=True, choices=[1, 2, 3, 4, 5])
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--save-dir", type=str, default="checkpoints")
    parser.add_argument("--val-every", type=int, default=5)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--wandb", action="store_true", help="Log to Weights & Biases")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def freeze_heads_except(model: EndoRobotModel, active_head: str):
    """Freeze all task heads except the one being trained.

    Phase 2 → only detection head trainable
    Phase 3 → only nerve head trainable
    Phase 4 → only navigation head trainable
    """
    head_map = {
        "detection": model.detection_head,
        "nerve": model.nerve_head,
        "navigation": model.navigation_head,
    }

    for name, head in head_map.items():
        if head is None:
            continue
        requires_grad = (name == active_head)
        for param in head.parameters():
            param.requires_grad = requires_grad

    logger.info(f"Active head: {active_head} (others frozen)")


def train_one_epoch(
    model: nn.Module,
    loader,
    criterion: MultiTaskLoss,
    optimizer: torch.optim.Optimizer,
    scaler: GradScaler,
    device: torch.device,
    epoch: int,
    use_amp: bool = True,
) -> dict[str, float]:
    """Train for one epoch."""
    model.train()
    metrics = MetricTracker()

    for batch_idx, (images, targets) in enumerate(loader):
        images = images.to(device, non_blocking=True)

        # Move tensor targets to device
        for key, val in targets.items():
            if isinstance(val, torch.Tensor):
                targets[key] = val.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with autocast(enabled=use_amp):
            outputs = model(images, targets=targets)
            losses = criterion(outputs, targets)
            total_loss = losses["total"]

        if torch.isfinite(total_loss):
            scaler.scale(total_loss).backward()
            # Gradient clipping (important for multi-task stability)
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            logger.warning(f"Non-finite loss at batch {batch_idx}, skipping")

        # Track metrics
        for name, val in losses.items():
            if isinstance(val, torch.Tensor) and val.dim() == 0:
                metrics.update(name, val.item())

        if batch_idx % 50 == 0:
            avg = metrics.all_averages()
            logger.info(
                f"  Epoch {epoch} [{batch_idx}/{len(loader)}] "
                f"loss={avg.get('total', 0):.4f} "
                f"nerve={avg.get('nerve_dice', 0):.4f} "
                f"detect={avg.get('detect_classify', 0):.4f} "
                f"depth={avg.get('depth', 0):.4f}"
            )

    return metrics.all_averages()


@torch.no_grad()
def validate(
    model: nn.Module,
    loader,
    criterion: MultiTaskLoss,
    device: torch.device,
) -> dict[str, float]:
    """Validate the model."""
    model.eval()
    metrics = MetricTracker()

    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        for key, val in targets.items():
            if isinstance(val, torch.Tensor):
                targets[key] = val.to(device, non_blocking=True)

        outputs = model(images)
        losses = criterion(outputs, targets)

        for name, val in losses.items():
            if isinstance(val, torch.Tensor) and val.dim() == 0:
                metrics.update(name, val.item())

    return metrics.all_averages()


def main():
    args = parse_args()

    # Seed
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    # Config
    config = EndoRobotConfig()
    config.training.phase = args.phase
    config.training.epochs = args.epochs
    config.training.batch_size = args.batch_size
    config.training.lr = args.lr

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Phase {args.phase} training on {device}")

    # Build model
    model = EndoRobotModel(config.model).to(device)
    params = count_parameters(model)
    logger.info(f"Parameters: {params['total_millions']}M total, {params['trainable_millions']}M trainable")

    # Phase-specific freezing
    phase_active_head = {1: None, 2: "detection", 3: "nerve", 4: "navigation", 5: None}
    active = phase_active_head[args.phase]

    if active is not None:
        freeze_heads_except(model, active)
    elif args.phase == 1:
        # Phase 1: freeze heads, train only backbone + FPN
        for head in [model.detection_head, model.nerve_head, model.navigation_head]:
            if head is not None:
                for p in head.parameters():
                    p.requires_grad = False
        for p in model.fusion.parameters():
            p.requires_grad = False
        logger.info("Phase 1: training backbone + FPN only")

    # Build loss
    criterion = MultiTaskLoss(
        lambda_detect=config.training.lambda_detect,
        lambda_classify=config.training.lambda_classify,
        lambda_nerve=config.training.lambda_nerve,
        lambda_depth=config.training.lambda_depth,
        lambda_pose=config.training.lambda_pose,
    )

    # Build optimizer with differential LR
    param_groups = model.get_parameter_groups(args.lr)
    # Filter out groups with no trainable params
    param_groups = [g for g in param_groups if any(p.requires_grad for p in g["params"])]
    optimizer = torch.optim.AdamW(param_groups, weight_decay=config.training.weight_decay)

    # Scheduler
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)

    # AMP scaler
    scaler = GradScaler(enabled=(device.type == "cuda"))

    # Resume
    start_epoch = 0
    best_loss = float("inf")
    if args.resume:
        ckpt = load_checkpoint(args.resume, model, optimizer, scheduler, str(device))
        start_epoch = ckpt.get("epoch", 0) + 1
        best_loss = ckpt.get("metrics", {}).get("val_total", float("inf"))

    # Build datasets
    try:
        train_transforms = build_train_transforms(tuple(config.data.image_size))
        val_transforms = build_val_transforms(tuple(config.data.image_size))

        train_dataset = build_phase_dataset(args.phase, config.data, "train", train_transforms)
        val_dataset = build_phase_dataset(args.phase, config.data, "val", val_transforms)

        train_loader = build_dataloader(
            train_dataset, args.batch_size, args.workers,
            shuffle=True, weighted_sampling=(args.phase == 5),
        )
        val_loader = build_dataloader(
            val_dataset, args.batch_size, args.workers, shuffle=False,
        )

        logger.info(f"Train: {len(train_dataset)} samples, Val: {len(val_dataset)} samples")
    except RuntimeError as e:
        logger.error(f"Dataset error: {e}")
        logger.error("Download datasets first: python scripts/download_data.py")
        sys.exit(1)

    # W&B
    if args.wandb:
        try:
            import wandb
            wandb.init(project="endorobot", name=f"phase{args.phase}", config=vars(args))
        except ImportError:
            logger.warning("wandb not installed, skipping")

    # Training loop
    save_dir = Path(args.save_dir) / f"phase{args.phase}"
    save_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(start_epoch, args.epochs):
        logger.info(f"=== Epoch {epoch}/{args.epochs - 1} ===")
        lr_current = optimizer.param_groups[0]["lr"]
        logger.info(f"Learning rate: {lr_current:.2e}")

        # Train
        with Timer("train_epoch") as t:
            train_metrics = train_one_epoch(
                model, train_loader, criterion, optimizer, scaler, device, epoch
            )
        logger.info(f"Train: loss={train_metrics.get('total', 0):.4f} ({t.elapsed_ms:.0f}ms)")

        # Validate
        if epoch % args.val_every == 0 or epoch == args.epochs - 1:
            val_metrics = validate(model, val_loader, criterion, device)
            val_loss = val_metrics.get("total", float("inf"))
            logger.info(f"Val:   loss={val_loss:.4f}")

            # Save best
            if val_loss < best_loss:
                best_loss = val_loss
                save_checkpoint(
                    model, optimizer, epoch,
                    {"val_total": val_loss, **val_metrics},
                    str(save_dir / "best.pth"),
                    scheduler,
                )

            # W&B logging
            if args.wandb:
                try:
                    import wandb
                    wandb.log({
                        "epoch": epoch,
                        **{f"train/{k}": v for k, v in train_metrics.items()},
                        **{f"val/{k}": v for k, v in val_metrics.items()},
                        "lr": lr_current,
                    })
                except Exception:
                    pass

        scheduler.step()

        # Periodic save
        if (epoch + 1) % 10 == 0:
            save_checkpoint(
                model, optimizer, epoch,
                train_metrics,
                str(save_dir / f"epoch_{epoch}.pth"),
                scheduler,
            )

    logger.info(f"Training complete. Best val loss: {best_loss:.4f}")
    logger.info(f"Checkpoints saved to: {save_dir}")


if __name__ == "__main__":
    main()
