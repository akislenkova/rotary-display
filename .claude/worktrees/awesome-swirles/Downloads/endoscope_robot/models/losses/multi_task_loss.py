"""
Multi-Task Loss Functions
=========================
Weighted combination of losses for all three task heads.
Nerve segmentation loss is weighted 2× (safety-critical).

L = λ₁·L_detect + λ₂·L_classify + λ₃·L_nerve (2×) + λ₄·L_depth + λ₅·L_pose
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    """Focal loss for handling class imbalance in detection and segmentation."""

    def __init__(self, alpha: float = 0.25, gamma: float = 2.0, reduction: str = "mean"):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce_loss = F.cross_entropy(logits, targets, reduction="none")
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss

        if self.reduction == "mean":
            return focal_loss.mean()
        elif self.reduction == "sum":
            return focal_loss.sum()
        return focal_loss


class DiceLoss(nn.Module):
    """Dice loss for segmentation (nerve boundaries)."""

    def __init__(self, smooth: float = 1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            logits: [B, C, H, W] raw predictions
            targets: [B, H, W] class indices
        """
        num_classes = logits.shape[1]
        probs = F.softmax(logits, dim=1)

        # One-hot encode targets
        targets_one_hot = F.one_hot(targets.long(), num_classes).permute(0, 3, 1, 2).float()

        # Per-class dice
        intersection = (probs * targets_one_hot).sum(dim=(2, 3))
        cardinality = probs.sum(dim=(2, 3)) + targets_one_hot.sum(dim=(2, 3))
        dice = (2.0 * intersection + self.smooth) / (cardinality + self.smooth)

        return 1.0 - dice.mean()


class BoundaryLoss(nn.Module):
    """Boundary-aware loss for thin nerve fibres.

    Penalizes errors more heavily at the boundaries of nerve structures,
    which are critical for accurate safety margins.
    """

    def __init__(self):
        super().__init__()
        # Laplacian kernel for edge detection
        kernel = torch.tensor([
            [0, 1, 0],
            [1, -4, 1],
            [0, 1, 0],
        ], dtype=torch.float32).unsqueeze(0).unsqueeze(0)
        self.register_buffer("laplacian", kernel)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Compute boundary-weighted loss."""
        # Get nerve class predictions and targets
        nerve_pred = F.softmax(logits, dim=1)[:, 1:2]  # class 1 = nerve
        nerve_target = (targets == 1).float().unsqueeze(1)

        # Extract boundaries
        target_boundary = F.conv2d(nerve_target, self.laplacian, padding=1).abs()
        target_boundary = (target_boundary > 0).float()

        # Weighted BCE at boundaries
        bce = F.binary_cross_entropy(nerve_pred, nerve_target, reduction="none")
        boundary_weight = 1.0 + 4.0 * target_boundary  # 5× weight at boundaries
        weighted_bce = (bce * boundary_weight).mean()

        return weighted_bce


class DepthLoss(nn.Module):
    """Scale-invariant depth loss for endoscopic depth estimation.

    Combines L1, structural similarity, and smoothness terms.
    """

    def __init__(self, alpha: float = 0.5, ssim_weight: float = 0.85):
        super().__init__()
        self.alpha = alpha
        self.ssim_weight = ssim_weight

    def forward(
        self,
        pred_depth: torch.Tensor,
        target_depth: torch.Tensor,
        valid_mask: torch.Tensor = None,
    ) -> torch.Tensor:
        if valid_mask is None:
            valid_mask = (target_depth > 0).float()

        # L1 loss
        l1 = (pred_depth - target_depth).abs() * valid_mask
        l1_loss = l1.sum() / valid_mask.sum().clamp(min=1)

        # SSIM loss
        ssim_loss = self._ssim(pred_depth, target_depth, valid_mask)

        # Smoothness loss (encourages smooth depth in textureless regions)
        smooth_loss = self._smoothness(pred_depth)

        return self.ssim_weight * ssim_loss + (1 - self.ssim_weight) * l1_loss + 0.001 * smooth_loss

    @staticmethod
    def _ssim(
        pred: torch.Tensor,
        target: torch.Tensor,
        mask: torch.Tensor,
        kernel_size: int = 3,
    ) -> torch.Tensor:
        """Structural similarity loss."""
        c1 = 0.01 ** 2
        c2 = 0.03 ** 2

        pad = kernel_size // 2
        mu_x = F.avg_pool2d(pred, kernel_size, 1, pad)
        mu_y = F.avg_pool2d(target, kernel_size, 1, pad)

        sigma_x = F.avg_pool2d(pred ** 2, kernel_size, 1, pad) - mu_x ** 2
        sigma_y = F.avg_pool2d(target ** 2, kernel_size, 1, pad) - mu_y ** 2
        sigma_xy = F.avg_pool2d(pred * target, kernel_size, 1, pad) - mu_x * mu_y

        ssim = ((2 * mu_x * mu_y + c1) * (2 * sigma_xy + c2)) / \
               ((mu_x ** 2 + mu_y ** 2 + c1) * (sigma_x + sigma_y + c2))

        return (1 - ssim).clamp(0, 2).mean()

    @staticmethod
    def _smoothness(depth: torch.Tensor) -> torch.Tensor:
        """Edge-aware smoothness loss."""
        grad_x = (depth[:, :, :, :-1] - depth[:, :, :, 1:]).abs()
        grad_y = (depth[:, :, :-1, :] - depth[:, :, 1:, :]).abs()
        return grad_x.mean() + grad_y.mean()


class PoseLoss(nn.Module):
    """Pose estimation loss (translation + rotation)."""

    def __init__(self, translation_weight: float = 1.0, rotation_weight: float = 0.1):
        super().__init__()
        self.t_weight = translation_weight
        self.r_weight = rotation_weight

    def forward(
        self,
        pred_translation: torch.Tensor,
        pred_rotation: torch.Tensor,
        target_translation: torch.Tensor,
        target_rotation: torch.Tensor,
    ) -> torch.Tensor:
        t_loss = F.mse_loss(pred_translation, target_translation)
        r_loss = F.mse_loss(pred_rotation, target_rotation)
        return self.t_weight * t_loss + self.r_weight * r_loss


class MultiTaskLoss(nn.Module):
    """Combined multi-task loss for EndoRobot.

    L = λ₁·L_detect_cls + λ₂·L_detect_box + λ₃·(L_nerve_dice + L_nerve_focal + L_nerve_boundary)
        + λ₄·L_depth + λ₅·L_pose

    Nerve losses are weighted 2× by default because nerve damage is
    the most safety-critical failure mode.
    """

    def __init__(
        self,
        lambda_detect: float = 1.0,
        lambda_classify: float = 1.0,
        lambda_nerve: float = 2.0,
        lambda_depth: float = 1.0,
        lambda_pose: float = 1.0,
    ):
        super().__init__()
        self.lambda_detect = lambda_detect
        self.lambda_classify = lambda_classify
        self.lambda_nerve = lambda_nerve
        self.lambda_depth = lambda_depth
        self.lambda_pose = lambda_pose

        # Detection losses
        self.detect_cls_loss = FocalLoss(alpha=0.25, gamma=2.0)
        self.detect_box_loss = nn.SmoothL1Loss()
        self.classify_loss = FocalLoss(alpha=0.25, gamma=2.0)
        self.size_loss = nn.SmoothL1Loss()

        # Nerve losses
        self.nerve_dice = DiceLoss()
        self.nerve_focal = FocalLoss(alpha=0.25, gamma=2.0)
        self.nerve_boundary = BoundaryLoss()
        self.nerve_presence_loss = nn.BCEWithLogitsLoss()

        # Navigation losses
        self.depth_loss = DepthLoss()
        self.pose_loss = PoseLoss()

    def forward(
        self,
        outputs: dict,
        targets: dict,
    ) -> dict[str, torch.Tensor]:
        """
        Args:
            outputs: model outputs from EndoRobotModel.forward()
            targets: ground truth dict with keys:
                - detection_boxes: [N, 4]
                - detection_labels: [N]
                - nerve_masks: [B, H, W] class indices
                - nerve_present: [B] binary
                - depth_maps: [B, 1, H, W]
                - depth_valid: [B, 1, H, W] mask
                - pose_translation: [B, 3]
                - pose_rotation: [B, 3]

        Returns:
            dict with individual losses + total
        """
        losses = {}
        total = torch.tensor(0.0, device=next(iter(outputs.values())).device
                             if isinstance(next(iter(outputs.values())), torch.Tensor)
                             else "cpu")

        # ── Detection losses ──
        det = outputs.get("detection", {})
        if det.get("class_logits") is not None and targets.get("detection_labels") is not None:
            if det["class_logits"].shape[0] > 0:
                cls_loss = self.classify_loss(
                    det["class_logits"], targets["detection_labels"]
                )
                losses["detect_classify"] = cls_loss
                total = total + self.lambda_classify * cls_loss

            if det.get("size_pred") is not None and targets.get("detection_sizes") is not None:
                size_l = self.size_loss(det["size_pred"].squeeze(-1), targets["detection_sizes"])
                losses["detect_size"] = size_l
                total = total + self.lambda_detect * size_l

        # ── Nerve losses (2× weight) ──
        nerve = outputs.get("nerve", {})
        if nerve.get("seg_logits") is not None and targets.get("nerve_masks") is not None:
            seg = nerve["seg_logits"]
            nerve_target = targets["nerve_masks"]

            # Resize if needed
            if seg.shape[2:] != nerve_target.shape[1:]:
                seg = F.interpolate(seg, size=nerve_target.shape[1:], mode="bilinear", align_corners=False)

            dice = self.nerve_dice(seg, nerve_target)
            focal = self.nerve_focal(seg, nerve_target)
            boundary = self.nerve_boundary(seg, nerve_target)

            losses["nerve_dice"] = dice
            losses["nerve_focal"] = focal
            losses["nerve_boundary"] = boundary
            total = total + self.lambda_nerve * (dice + focal + 0.5 * boundary)

        if nerve.get("presence_logit") is not None and targets.get("nerve_present") is not None:
            presence = self.nerve_presence_loss(
                nerve["presence_logit"], targets["nerve_present"].float()
            )
            losses["nerve_presence"] = presence
            total = total + self.lambda_nerve * presence

        # ── Navigation losses ──
        nav = outputs.get("navigation", {})
        if nav.get("depth") is not None and targets.get("depth_maps") is not None:
            depth_l = self.depth_loss(
                nav["depth"],
                targets["depth_maps"],
                targets.get("depth_valid"),
            )
            losses["depth"] = depth_l
            total = total + self.lambda_depth * depth_l

        if nav.get("pose") is not None and targets.get("pose_translation") is not None:
            pose_out = nav["pose"]
            pose_l = self.pose_loss(
                pose_out["translation"],
                pose_out["rotation"],
                targets["pose_translation"],
                targets["pose_rotation"],
            )
            losses["pose"] = pose_l
            total = total + self.lambda_pose * pose_l

        losses["total"] = total
        return losses
