"""
Detection Head: Polyp Detection + Malignancy Classification
============================================================
Two-stage detection:
  1. Region Proposal Network (RPN) for polyp localization
  2. ROI classification: benign vs malignant + size regression

Trained on: PolypGen → CVC-HDClassif → Polyp-Size
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import RoIAlign, batched_nms, box_iou


class AnchorGenerator(nn.Module):
    """Generate anchor boxes at each spatial position for each FPN level."""

    def __init__(
        self,
        sizes: list[int] = None,
        aspect_ratios: list[float] = None,
    ):
        super().__init__()
        self.sizes = sizes or [32, 64, 128, 256]
        self.aspect_ratios = aspect_ratios or [0.5, 1.0, 2.0]

    def forward(
        self,
        feature_maps: list[torch.Tensor],
        image_size: tuple[int, int],
    ) -> list[torch.Tensor]:
        """Generate anchors for each FPN level.

        Returns:
            List of anchor tensors, each [num_anchors, 4] in (x1, y1, x2, y2) format.
        """
        device = feature_maps[0].device
        all_anchors = []

        for level_idx, fmap in enumerate(feature_maps):
            h, w = fmap.shape[2:]
            stride = image_size[0] // h
            size = self.sizes[min(level_idx, len(self.sizes) - 1)]

            shifts_x = torch.arange(0, w, device=device, dtype=torch.float32) * stride + stride // 2
            shifts_y = torch.arange(0, h, device=device, dtype=torch.float32) * stride + stride // 2
            shift_y, shift_x = torch.meshgrid(shifts_y, shifts_x, indexing="ij")
            shift_x = shift_x.reshape(-1)
            shift_y = shift_y.reshape(-1)

            anchors = []
            for ratio in self.aspect_ratios:
                anchor_w = size * (ratio ** 0.5)
                anchor_h = size / (ratio ** 0.5)
                x1 = shift_x - anchor_w / 2
                y1 = shift_y - anchor_h / 2
                x2 = shift_x + anchor_w / 2
                y2 = shift_y + anchor_h / 2
                anchors.append(torch.stack([x1, y1, x2, y2], dim=1))

            all_anchors.append(torch.cat(anchors, dim=0))

        return all_anchors


class RPNHead(nn.Module):
    """Region Proposal Network head for polyp localization."""

    def __init__(self, in_channels: int = 256, num_anchors: int = 3):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )
        # Objectness score (polyp vs background)
        self.cls_logits = nn.Conv2d(in_channels, num_anchors, kernel_size=1)
        # Bounding box regression
        self.bbox_pred = nn.Conv2d(in_channels, num_anchors * 4, kernel_size=1)

        self._init_weights()

    def _init_weights(self):
        for layer in [self.cls_logits, self.bbox_pred]:
            nn.init.normal_(layer.weight, std=0.01)
            nn.init.zeros_(layer.bias)

    def forward(self, features: list[torch.Tensor]) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        cls_scores = []
        bbox_deltas = []
        for f in features:
            t = self.conv(f)
            cls_scores.append(self.cls_logits(t))
            bbox_deltas.append(self.bbox_pred(t))
        return cls_scores, bbox_deltas


class ClassificationHead(nn.Module):
    """ROI-based polyp classification + size regression.

    Classifies each detected polyp as:
        - Background (false positive)
        - Benign (hyperplastic, non-adenomatous)
        - Malignant (adenomatous, high-risk)

    Also regresses polyp size in mm for malignancy risk scoring.
    """

    def __init__(
        self,
        in_channels: int = 256,
        roi_pool_size: int = 7,
        num_classes: int = 3,
        size_regression: bool = True,
    ):
        super().__init__()
        self.roi_align = RoIAlign(
            output_size=roi_pool_size,
            spatial_scale=1.0,  # will be set per FPN level
            sampling_ratio=2,
        )
        self.roi_pool_size = roi_pool_size

        feature_dim = in_channels * roi_pool_size * roi_pool_size

        # Shared FC layers
        self.shared_fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(feature_dim, 1024),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(1024, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
        )

        # Classification branch
        self.classifier = nn.Linear(512, num_classes)

        # Size regression branch (predicts polyp diameter in mm)
        self.size_regression = size_regression
        if size_regression:
            self.size_regressor = nn.Sequential(
                nn.Linear(512, 64),
                nn.ReLU(inplace=True),
                nn.Linear(64, 1),
                nn.ReLU(),  # size is always positive
            )

        # Malignancy risk scorer (combines class + size)
        self.risk_scorer = nn.Sequential(
            nn.Linear(num_classes + 1, 32),
            nn.ReLU(inplace=True),
            nn.Linear(32, 1),
            nn.Sigmoid(),  # risk score in [0, 1]
        )

    def forward(
        self,
        features: list[torch.Tensor],
        proposals: torch.Tensor,
        image_size: tuple[int, int],
    ) -> dict[str, torch.Tensor]:
        """
        Args:
            features: FPN features [P2, P3, P4, P5]
            proposals: [N, 5] tensor (batch_idx, x1, y1, x2, y2)
            image_size: (H, W)

        Returns:
            dict with keys: class_logits, size_pred, risk_score
        """
        if proposals.shape[0] == 0:
            device = features[0].device
            return {
                "class_logits": torch.empty(0, 3, device=device),
                "size_pred": torch.empty(0, 1, device=device),
                "risk_score": torch.empty(0, 1, device=device),
            }

        # Assign proposals to FPN levels based on box area
        box_areas = (proposals[:, 3] - proposals[:, 1]) * (proposals[:, 4] - proposals[:, 2])
        levels = torch.floor(2 + torch.log2(torch.sqrt(box_areas) / 56 + 1e-6)).long()
        levels = levels.clamp(min=0, max=len(features) - 1)

        # Pool features from appropriate FPN level
        pooled_features = []
        for level_idx, fmap in enumerate(features):
            mask = levels == level_idx
            if mask.any():
                level_proposals = proposals[mask]
                spatial_scale = fmap.shape[2] / image_size[0]
                roi_align = RoIAlign(
                    output_size=self.roi_pool_size,
                    spatial_scale=spatial_scale,
                    sampling_ratio=2,
                )
                pooled = roi_align(fmap, level_proposals)
                pooled_features.append((mask, pooled))

        # Reassemble in original order
        all_pooled = torch.zeros(
            proposals.shape[0],
            features[0].shape[1],
            self.roi_pool_size,
            self.roi_pool_size,
            device=features[0].device,
        )
        for mask, pooled in pooled_features:
            all_pooled[mask] = pooled

        # Shared features
        shared = self.shared_fc(all_pooled)

        # Classification
        class_logits = self.classifier(shared)

        # Size regression
        size_pred = self.size_regressor(shared) if self.size_regression else None

        # Risk scoring
        class_probs = F.softmax(class_logits, dim=1)
        risk_input = torch.cat([class_probs, size_pred], dim=1) if size_pred is not None else class_probs
        risk_score = self.risk_scorer(risk_input)

        return {
            "class_logits": class_logits,
            "size_pred": size_pred,
            "risk_score": risk_score,
        }


class DetectionHead(nn.Module):
    """Complete polyp detection and classification pipeline.

    Combines RPN for proposal generation with classification head
    for malignancy assessment.
    """

    def __init__(
        self,
        in_channels: int = 256,
        num_classes: int = 3,
        anchor_sizes: list[int] = None,
        aspect_ratios: list[float] = None,
        roi_pool_size: int = 7,
        score_threshold: float = 0.5,
        nms_threshold: float = 0.4,
        size_regression: bool = True,
    ):
        super().__init__()
        self.score_threshold = score_threshold
        self.nms_threshold = nms_threshold

        self.anchor_gen = AnchorGenerator(
            sizes=anchor_sizes or [32, 64, 128, 256],
            aspect_ratios=aspect_ratios or [0.5, 1.0, 2.0],
        )
        num_anchors = len(aspect_ratios or [0.5, 1.0, 2.0])
        self.rpn = RPNHead(in_channels, num_anchors)
        self.classifier = ClassificationHead(
            in_channels, roi_pool_size, num_classes, size_regression
        )

    def forward(
        self,
        features: list[torch.Tensor],
        image_size: tuple[int, int],
        targets: Optional[dict] = None,
    ) -> dict[str, torch.Tensor]:
        """
        Args:
            features: FPN features [P2, P3, P4, P5]
            image_size: (H, W) of input
            targets: optional ground truth for training

        Returns:
            dict with: boxes, labels, scores, risk_scores, class_logits, size_pred
        """
        # Generate proposals
        rpn_cls, rpn_bbox = self.rpn(features)
        anchors = self.anchor_gen(features, image_size)

        # Decode proposals from RPN (simplified — full impl would do NMS per level)
        proposals = self._decode_proposals(rpn_cls, rpn_bbox, anchors, image_size)

        # Classify proposals
        results = self.classifier(features, proposals, image_size)
        results["proposals"] = proposals

        return results

    def _decode_proposals(
        self,
        cls_scores: list[torch.Tensor],
        bbox_deltas: list[torch.Tensor],
        anchors: list[torch.Tensor],
        image_size: tuple[int, int],
        pre_nms_top_n: int = 1000,
        post_nms_top_n: int = 300,
    ) -> torch.Tensor:
        """Decode RPN outputs into proposal boxes."""
        device = cls_scores[0].device
        batch_size = cls_scores[0].shape[0]

        all_proposals = []
        for batch_idx in range(batch_size):
            level_proposals = []
            level_scores = []

            for level_cls, level_bbox, level_anchors in zip(cls_scores, bbox_deltas, anchors):
                # Get objectness scores for this batch
                scores = level_cls[batch_idx].sigmoid().reshape(-1)
                deltas = level_bbox[batch_idx].reshape(-1, 4)

                # Expand anchors to match number of predictions
                num_anchors_per_loc = level_cls.shape[1]
                expanded_anchors = level_anchors  # already has correct count

                # Take top-K before NMS
                if scores.shape[0] > pre_nms_top_n:
                    topk_scores, topk_idx = scores.topk(pre_nms_top_n)
                    deltas = deltas[topk_idx]
                    expanded_anchors = expanded_anchors[topk_idx]
                    scores = topk_scores

                # Apply deltas to anchors
                proposals = self._apply_deltas(deltas, expanded_anchors)

                # Clip to image bounds
                proposals[:, 0::2].clamp_(min=0, max=image_size[1])
                proposals[:, 1::2].clamp_(min=0, max=image_size[0])

                level_proposals.append(proposals)
                level_scores.append(scores)

            # Concatenate across levels
            proposals = torch.cat(level_proposals, dim=0)
            scores = torch.cat(level_scores, dim=0)

            # NMS across levels
            keep = batched_nms(
                proposals,
                scores,
                torch.zeros(proposals.shape[0], device=device, dtype=torch.long),
                self.nms_threshold,
            )[:post_nms_top_n]

            proposals = proposals[keep]

            # Add batch index
            batch_indices = torch.full(
                (proposals.shape[0], 1), batch_idx, device=device, dtype=torch.float32
            )
            all_proposals.append(torch.cat([batch_indices, proposals], dim=1))

        return torch.cat(all_proposals, dim=0) if all_proposals else torch.empty(0, 5, device=device)

    @staticmethod
    def _apply_deltas(deltas: torch.Tensor, anchors: torch.Tensor) -> torch.Tensor:
        """Apply bounding box regression deltas to anchor boxes."""
        widths = anchors[:, 2] - anchors[:, 0]
        heights = anchors[:, 3] - anchors[:, 1]
        cx = anchors[:, 0] + 0.5 * widths
        cy = anchors[:, 1] + 0.5 * heights

        dx, dy, dw, dh = deltas[:, 0], deltas[:, 1], deltas[:, 2], deltas[:, 3]
        dw = dw.clamp(max=4.0)
        dh = dh.clamp(max=4.0)

        pred_cx = dx * widths + cx
        pred_cy = dy * heights + cy
        pred_w = torch.exp(dw) * widths
        pred_h = torch.exp(dh) * heights

        x1 = pred_cx - 0.5 * pred_w
        y1 = pred_cy - 0.5 * pred_h
        x2 = pred_cx + 0.5 * pred_w
        y2 = pred_cy + 0.5 * pred_h

        return torch.stack([x1, y1, x2, y2], dim=1)
