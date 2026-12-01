"""
EndoRobot: Complete Multi-Task Model
=====================================
Assembles backbone + FPN + all three heads + fusion layer
into a single forward pass.

    Stereo RGB → Res2Net → FPN → ┬─ DetectionHead  → polyps + malignancy
                                  ├─ NerveHead      → nerve masks + safety
                                  └─ NavigationHead → depth + pose + path
                                            ↓
                                      FusionLayer → Robot commands
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from .backbone import build_res2net50, build_res2net101, FPN
from .heads import DetectionHead, NerveHead, NavigationHead
from .fusion import FusionLayer
from config import ModelConfig


class EndoRobotModel(nn.Module):
    """Multi-task endoscopic robot model.

    This is the complete model that processes a stereo endoscope frame
    and outputs polyp detections, nerve segmentation masks, depth maps,
    and fused robot control commands.
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config

        # ── Shared Backbone ──
        if "101" in config.backbone.name:
            self.backbone = build_res2net101(pretrained=config.backbone.pretrained)
        else:
            self.backbone = build_res2net50(pretrained=config.backbone.pretrained)

        if config.backbone.freeze_stages > 0:
            self.backbone.freeze_stages(config.backbone.freeze_stages)

        # ── Feature Pyramid Network ──
        self.fpn = FPN(
            in_channels_list=self.backbone.out_channels,
            out_channels=config.fpn.out_channels,
            num_levels=config.fpn.num_levels,
            use_depthwise=config.fpn.use_depthwise,
        )

        # ── Task Heads ──
        self.detection_head = None
        if config.detection_head.enabled:
            self.detection_head = DetectionHead(
                in_channels=config.fpn.out_channels,
                num_classes=config.detection_head.num_classes,
                anchor_sizes=config.detection_head.rpn_anchor_sizes,
                aspect_ratios=config.detection_head.rpn_aspect_ratios,
                roi_pool_size=config.detection_head.roi_pool_size,
                score_threshold=config.detection_head.score_threshold,
                nms_threshold=config.detection_head.nms_threshold,
                size_regression=config.detection_head.size_regression,
            )

        self.nerve_head = None
        if config.nerve_head.enabled:
            self.nerve_head = NerveHead(
                fpn_channels=config.fpn.out_channels,
                num_classes=config.nerve_head.num_classes,
                decoder_channels=config.nerve_head.decoder_channels,
                use_attention=config.nerve_head.use_attention,
                two_stage=config.nerve_head.two_stage,
                classifier_threshold=config.nerve_head.classifier_threshold,
            )

        self.navigation_head = None
        if config.navigation_head.enabled:
            self.navigation_head = NavigationHead(
                fpn_channels=config.fpn.out_channels,
                depth_decoder_channels=config.navigation_head.depth_decoder_channels,
                min_depth=config.navigation_head.min_depth,
                max_depth=config.navigation_head.max_depth,
                num_pose_frames=config.navigation_head.num_pose_frames,
                safety_margin_mm=config.navigation_head.safety_margin_mm,
            )

        # ── Fusion Layer ──
        self.fusion = FusionLayer(
            nerve_veto=config.fusion.nerve_veto,
            polyp_priority_by_risk=config.fusion.polyp_priority_by_risk,
            max_velocity_mm_s=config.fusion.max_velocity_mm_s,
            emergency_stop_nerve_dist_mm=config.fusion.emergency_stop_nerve_dist_mm,
        )

    def forward(
        self,
        images: torch.Tensor,
        frame_pairs: Optional[torch.Tensor] = None,
        targets: Optional[dict] = None,
        surgeon_override: Optional[torch.Tensor] = None,
    ) -> dict:
        """
        Full forward pass through the entire pipeline.

        Args:
            images: [B, 3, H, W] RGB endoscope frames
            frame_pairs: [B, 6, H, W] consecutive frame pairs for pose estimation
            targets: ground truth for training (detection boxes, nerve masks, depth maps)
            surgeon_override: [B, 6] manual velocity override

        Returns:
            dict with all outputs from all heads + fusion layer
        """
        image_size = (images.shape[2], images.shape[3])
        output = {}

        # ── Backbone + FPN (shared) ──
        backbone_features = self.backbone(images)  # [C2, C3, C4, C5]
        fpn_features = self.fpn(backbone_features)  # [P2, P3, P4, P5]

        # ── Detection Head ──
        detection_output = {}
        if self.detection_head is not None:
            detection_output = self.detection_head(fpn_features, image_size, targets)
            output["detection"] = detection_output

        # ── Nerve Head ──
        nerve_output = {}
        if self.nerve_head is not None:
            nerve_output = self.nerve_head(
                fpn_features,
                force_full=self.training,
            )
            output["nerve"] = nerve_output

        # ── Navigation Head ──
        navigation_output = {}
        if self.navigation_head is not None:
            # Get nerve mask for path planning
            nerve_mask = None
            if nerve_output.get("seg_logits") is not None:
                nerve_mask = self.nerve_head.get_nerve_mask(nerve_output["seg_logits"])

            # Get polyp boxes for navigation targets
            polyp_boxes = detection_output.get("proposals")

            navigation_output = self.navigation_head(
                fpn_features,
                frame_pairs=frame_pairs,
                nerve_mask=nerve_mask,
                polyp_boxes=polyp_boxes,
                image_size=image_size,
            )
            output["navigation"] = navigation_output

        # ── Fusion (inference only) ──
        if not self.training and detection_output and nerve_output and navigation_output:
            fusion_output = self.fusion(
                detection_output,
                nerve_output,
                navigation_output,
                surgeon_override=surgeon_override,
            )
            output["fusion"] = fusion_output

        return output

    def get_parameter_groups(self, base_lr: float = 1e-4) -> list[dict]:
        """Get parameter groups with differential learning rates.

        Backbone gets lower LR (pretrained), heads get higher LR (training from scratch).
        """
        backbone_params = list(self.backbone.parameters())
        fpn_params = list(self.fpn.parameters())

        head_params = []
        if self.detection_head:
            head_params.extend(self.detection_head.parameters())
        if self.nerve_head:
            head_params.extend(self.nerve_head.parameters())
        if self.navigation_head:
            head_params.extend(self.navigation_head.parameters())

        fusion_params = list(self.fusion.parameters())

        return [
            {"params": backbone_params, "lr": base_lr * 0.1, "name": "backbone"},
            {"params": fpn_params, "lr": base_lr * 0.5, "name": "fpn"},
            {"params": head_params, "lr": base_lr, "name": "heads"},
            {"params": fusion_params, "lr": base_lr, "name": "fusion"},
        ]

    @torch.no_grad()
    def count_parameters(self) -> dict[str, int]:
        """Count parameters per module."""
        counts = {}
        counts["backbone"] = sum(p.numel() for p in self.backbone.parameters())
        counts["fpn"] = sum(p.numel() for p in self.fpn.parameters())
        if self.detection_head:
            counts["detection_head"] = sum(p.numel() for p in self.detection_head.parameters())
        if self.nerve_head:
            counts["nerve_head"] = sum(p.numel() for p in self.nerve_head.parameters())
        if self.navigation_head:
            counts["navigation_head"] = sum(p.numel() for p in self.navigation_head.parameters())
        counts["fusion"] = sum(p.numel() for p in self.fusion.parameters())
        counts["total"] = sum(counts.values())
        return counts
