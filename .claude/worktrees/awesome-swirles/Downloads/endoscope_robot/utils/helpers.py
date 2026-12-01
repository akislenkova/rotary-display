"""
Utilities
=========
Shared helpers for metrics, logging, checkpointing, and visualization.
"""

from __future__ import annotations

import time
import logging
from pathlib import Path
from typing import Optional

import numpy as np
import torch


# ──────────────────────────────────────────
# METRICS
# ──────────────────────────────────────────

def compute_iou(pred_boxes: torch.Tensor, gt_boxes: torch.Tensor) -> torch.Tensor:
    """Compute IoU between two sets of boxes [N, 4] and [M, 4]."""
    x1 = torch.max(pred_boxes[:, None, 0], gt_boxes[None, :, 0])
    y1 = torch.max(pred_boxes[:, None, 1], gt_boxes[None, :, 1])
    x2 = torch.min(pred_boxes[:, None, 2], gt_boxes[None, :, 2])
    y2 = torch.min(pred_boxes[:, None, 3], gt_boxes[None, :, 3])

    inter = (x2 - x1).clamp(min=0) * (y2 - y1).clamp(min=0)
    area_pred = (pred_boxes[:, 2] - pred_boxes[:, 0]) * (pred_boxes[:, 3] - pred_boxes[:, 1])
    area_gt = (gt_boxes[:, 2] - gt_boxes[:, 0]) * (gt_boxes[:, 3] - gt_boxes[:, 1])
    union = area_pred[:, None] + area_gt[None, :] - inter

    return inter / union.clamp(min=1e-6)


def compute_dice(pred: torch.Tensor, target: torch.Tensor, num_classes: int) -> dict:
    """Compute per-class Dice score for segmentation."""
    scores = {}
    for c in range(num_classes):
        pred_c = (pred == c).float()
        target_c = (target == c).float()
        intersection = (pred_c * target_c).sum()
        cardinality = pred_c.sum() + target_c.sum()
        dice = (2.0 * intersection + 1e-6) / (cardinality + 1e-6)
        scores[f"dice_class_{c}"] = dice.item()
    scores["dice_mean"] = np.mean(list(scores.values()))
    return scores


def compute_depth_metrics(
    pred: torch.Tensor, target: torch.Tensor, valid_mask: Optional[torch.Tensor] = None
) -> dict:
    """Standard depth estimation metrics."""
    if valid_mask is None:
        valid_mask = (target > 0).float()

    pred_valid = pred[valid_mask > 0]
    target_valid = target[valid_mask > 0]

    if len(pred_valid) == 0:
        return {"abs_rel": 0, "sq_rel": 0, "rmse": 0, "a1": 0, "a2": 0, "a3": 0}

    thresh = torch.max(pred_valid / target_valid, target_valid / pred_valid)

    return {
        "abs_rel": ((pred_valid - target_valid).abs() / target_valid).mean().item(),
        "sq_rel": (((pred_valid - target_valid) ** 2) / target_valid).mean().item(),
        "rmse": ((pred_valid - target_valid) ** 2).mean().sqrt().item(),
        "a1": (thresh < 1.25).float().mean().item(),
        "a2": (thresh < 1.25 ** 2).float().mean().item(),
        "a3": (thresh < 1.25 ** 3).float().mean().item(),
    }


# ──────────────────────────────────────────
# CHECKPOINTING
# ──────────────────────────────────────────

def save_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    loss: float,
    path: str,
    extra: Optional[dict] = None,
):
    """Save a training checkpoint."""
    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "loss": loss,
    }
    if extra:
        checkpoint.update(extra)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, path)


def load_checkpoint(
    path: str,
    model: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    device: str = "cpu",
) -> dict:
    """Load a checkpoint, returning metadata."""
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    if optimizer and "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    return checkpoint


# ──────────────────────────────────────────
# TIMING
# ──────────────────────────────────────────

class Timer:
    """Context manager for timing code blocks."""

    def __init__(self, name: str = "", logger: Optional[logging.Logger] = None):
        self.name = name
        self.logger = logger
        self.elapsed_ms = 0.0

    def __enter__(self):
        self._start = time.perf_counter()
        return self

    def __exit__(self, *args):
        self.elapsed_ms = (time.perf_counter() - self._start) * 1000
        if self.logger:
            self.logger.debug(f"[{self.name}] {self.elapsed_ms:.1f}ms")


# ──────────────────────────────────────────
# DEVICE HELPERS
# ──────────────────────────────────────────

def get_device() -> torch.device:
    """Get the best available compute device."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def count_parameters(model: torch.nn.Module) -> int:
    """Count total trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def model_summary(model: torch.nn.Module) -> str:
    """Generate a human-readable model summary."""
    lines = []
    total = 0
    for name, param in model.named_parameters():
        n = param.numel()
        total += n
        trainable = "✓" if param.requires_grad else "✗"
        lines.append(f"  {trainable} {name:60s} {list(param.shape):>20s} {n:>12,d}")
    lines.append(f"\n  Total: {total:,d} parameters")
    return "\n".join(lines)
