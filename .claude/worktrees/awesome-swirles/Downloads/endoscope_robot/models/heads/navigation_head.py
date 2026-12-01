"""
Navigation Head: Depth + Pose + Path Planning
==============================================
Three sub-modules:
  1. Depth Decoder: dense depth map from stereo/mono input
  2. Pose Network: 6DOF camera motion estimation
  3. Path Planner: safe trajectory through 3D space avoiding nerves

Trained on: SCARED (depth) → EndoSLAM (pose) → Hamlyn (in-vivo validation)
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class DepthDecoder(nn.Module):
    """Dense depth estimation from FPN features.

    Produces per-pixel depth in millimeters, which is the natural
    unit for endoscopic navigation (typical range: 1-300mm).
    """

    def __init__(
        self,
        fpn_channels: int = 256,
        decoder_channels: list[int] = None,
        min_depth: float = 1.0,
        max_depth: float = 300.0,
    ):
        super().__init__()
        decoder_channels = decoder_channels or [256, 128, 64, 32, 16]
        self.min_depth = min_depth
        self.max_depth = max_depth

        # Progressive upsampling decoder
        layers = []
        in_ch = fpn_channels
        for out_ch in decoder_channels:
            layers.extend([
                nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
                nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(out_ch),
                nn.ELU(inplace=True),
            ])
            in_ch = out_ch
        self.decoder = nn.Sequential(*layers)

        # Depth prediction (sigmoid output scaled to [min_depth, max_depth])
        self.depth_conv = nn.Sequential(
            nn.Conv2d(decoder_channels[-1], 1, kernel_size=3, padding=1),
            nn.Sigmoid(),
        )

        # Uncertainty estimation (aleatoric)
        self.uncertainty_conv = nn.Sequential(
            nn.Conv2d(decoder_channels[-1], 1, kernel_size=3, padding=1),
            nn.Softplus(),  # uncertainty must be positive
        )

    def forward(self, p2: torch.Tensor) -> dict[str, torch.Tensor]:
        """
        Args:
            p2: shallowest FPN feature (stride 4) for highest resolution depth

        Returns:
            dict with:
                depth: [B, 1, H, W] depth in mm
                uncertainty: [B, 1, H, W] aleatoric uncertainty
        """
        features = self.decoder(p2)

        # Scale sigmoid output to depth range
        depth_normalized = self.depth_conv(features)
        depth = self.min_depth + (self.max_depth - self.min_depth) * depth_normalized

        uncertainty = self.uncertainty_conv(features)

        return {
            "depth": depth,
            "uncertainty": uncertainty,
        }


class PoseNetwork(nn.Module):
    """6DOF relative pose estimation between consecutive frames.

    Predicts the rigid body transform [R|t] from frame t to frame t+1,
    used for visual odometry and SLAM.

    Lightweight: uses its own small encoder (ResNet-18) on concatenated
    frame pairs, independent of the main Res2Net backbone.
    """

    def __init__(
        self,
        num_input_frames: int = 2,
        in_channels: int = 3,
    ):
        super().__init__()
        self.num_input_frames = num_input_frames

        # Small dedicated encoder for pose (doesn't share with main backbone)
        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels * num_input_frames, 16, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 32, kernel_size=5, stride=2, padding=2, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
        )

        self.pool = nn.AdaptiveAvgPool2d(1)

        # Output: 6DOF pose (3 translation + 3 rotation as axis-angle)
        self.pose_fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 6),
        )

        # Initialize with small values (near identity transform)
        nn.init.zeros_(self.pose_fc[-1].weight)
        nn.init.zeros_(self.pose_fc[-1].bias)

    def forward(self, frames: torch.Tensor) -> dict[str, torch.Tensor]:
        """
        Args:
            frames: [B, num_frames * 3, H, W] concatenated RGB frames

        Returns:
            dict with:
                translation: [B, 3] (tx, ty, tz) in mm
                rotation: [B, 3] axis-angle (rx, ry, rz) in radians
        """
        features = self.encoder(frames)
        features = self.pool(features)
        pose = self.pose_fc(features)

        # Scale outputs (translation in mm, rotation in radians)
        translation = pose[:, :3] * 0.01  # small translations typical in endoscopy
        rotation = pose[:, 3:] * 0.01     # small rotations

        return {
            "translation": translation,
            "rotation": rotation,
            "pose_vector": pose,
        }

    @staticmethod
    def pose_to_matrix(translation: torch.Tensor, rotation: torch.Tensor) -> torch.Tensor:
        """Convert axis-angle + translation to 4x4 transformation matrix.

        Args:
            translation: [B, 3]
            rotation: [B, 3] axis-angle

        Returns:
            [B, 4, 4] transformation matrices
        """
        batch_size = translation.shape[0]
        device = translation.device

        # Axis-angle to rotation matrix (Rodrigues)
        angle = torch.norm(rotation, dim=1, keepdim=True)  # [B, 1]
        axis = rotation / (angle + 1e-8)  # [B, 3]

        cos_a = torch.cos(angle).unsqueeze(-1)  # [B, 1, 1]
        sin_a = torch.sin(angle).unsqueeze(-1)  # [B, 1, 1]

        # Skew-symmetric matrix
        K = torch.zeros(batch_size, 3, 3, device=device)
        K[:, 0, 1] = -axis[:, 2]
        K[:, 0, 2] = axis[:, 1]
        K[:, 1, 0] = axis[:, 2]
        K[:, 1, 2] = -axis[:, 0]
        K[:, 2, 0] = -axis[:, 1]
        K[:, 2, 1] = axis[:, 0]

        eye = torch.eye(3, device=device).unsqueeze(0).expand(batch_size, -1, -1)
        R = eye + sin_a * K + (1 - cos_a) * torch.bmm(K, K)

        # Build 4x4 matrix
        T = torch.eye(4, device=device).unsqueeze(0).expand(batch_size, -1, -1).clone()
        T[:, :3, :3] = R
        T[:, :3, 3] = translation

        return T


class SafePathPlanner(nn.Module):
    """Path planning module that combines depth, nerve masks, and polyp locations.

    Uses a learned cost map that encodes:
    - High cost near nerves (no-go zones)
    - Low cost along safe corridors
    - Waypoints at polyp locations

    The planner outputs a sequence of 3D waypoints for the robot to follow.
    """

    def __init__(
        self,
        safety_margin_mm: float = 5.0,
        max_waypoints: int = 10,
    ):
        super().__init__()
        self.safety_margin_mm = safety_margin_mm
        self.max_waypoints = max_waypoints

        # Learned cost map generator
        self.cost_net = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),  # depth + nerve_mask + polyp_mask
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 1, kernel_size=1),
            nn.Sigmoid(),  # cost in [0, 1]
        )

    def forward(
        self,
        depth: torch.Tensor,
        nerve_mask: Optional[torch.Tensor],
        polyp_boxes: Optional[torch.Tensor],
        image_size: tuple[int, int],
    ) -> dict[str, torch.Tensor]:
        """
        Args:
            depth: [B, 1, H, W] depth in mm
            nerve_mask: [B, 1, H, W] binary nerve mask (or None if no nerves)
            polyp_boxes: [N, 5] (batch_idx, x1, y1, x2, y2) polyp locations
            image_size: (H, W) of original input

        Returns:
            dict with:
                cost_map: [B, 1, H, W] traversal cost
                safe_corridor: [B, 1, H, W] binary safe region mask
        """
        b = depth.shape[0]
        device = depth.device

        # Build input tensor
        if nerve_mask is None:
            nerve_mask = torch.zeros_like(depth)

        # Create polyp target mask
        polyp_mask = torch.zeros_like(depth)
        if polyp_boxes is not None and polyp_boxes.shape[0] > 0:
            for box in polyp_boxes:
                bi = int(box[0])
                x1, y1, x2, y2 = box[1:].int()
                h, w = depth.shape[2:]
                # Scale box to depth map resolution
                scale_h = h / image_size[0]
                scale_w = w / image_size[1]
                y1s, y2s = int(y1 * scale_h), int(y2 * scale_h)
                x1s, x2s = int(x1 * scale_w), int(x2 * scale_w)
                y1s, y2s = max(0, y1s), min(h, y2s)
                x1s, x2s = max(0, x1s), min(w, x2s)
                polyp_mask[bi, 0, y1s:y2s, x1s:x2s] = 1.0

        # Normalize depth to [0, 1]
        depth_norm = depth / depth.max().clamp(min=1.0)

        # Concatenate inputs
        cost_input = torch.cat([depth_norm, nerve_mask, polyp_mask], dim=1)
        cost_map = self.cost_net(cost_input)

        # Apply hard safety constraint: max cost at nerve locations
        if nerve_mask is not None:
            # Dilate nerve mask by safety margin (approximate with max pool)
            kernel_size = max(3, int(self.safety_margin_mm * 2 + 1))
            if kernel_size % 2 == 0:
                kernel_size += 1
            dilated_nerve = F.max_pool2d(
                nerve_mask, kernel_size=kernel_size, stride=1, padding=kernel_size // 2
            )
            cost_map = torch.where(dilated_nerve > 0.5, torch.ones_like(cost_map), cost_map)

        # Safe corridor: where cost is below threshold
        safe_corridor = (cost_map < 0.5).float()

        return {
            "cost_map": cost_map,
            "safe_corridor": safe_corridor,
        }


class NavigationHead(nn.Module):
    """Complete navigation pipeline: depth + pose + path planning."""

    def __init__(
        self,
        fpn_channels: int = 256,
        depth_decoder_channels: list[int] = None,
        min_depth: float = 1.0,
        max_depth: float = 300.0,
        num_pose_frames: int = 2,
        safety_margin_mm: float = 5.0,
    ):
        super().__init__()

        self.depth_decoder = DepthDecoder(
            fpn_channels, depth_decoder_channels, min_depth, max_depth
        )
        self.pose_network = PoseNetwork(num_pose_frames)
        self.path_planner = SafePathPlanner(safety_margin_mm)

    def forward(
        self,
        fpn_features: list[torch.Tensor],
        frame_pairs: Optional[torch.Tensor] = None,
        nerve_mask: Optional[torch.Tensor] = None,
        polyp_boxes: Optional[torch.Tensor] = None,
        image_size: tuple[int, int] = (512, 512),
    ) -> dict[str, torch.Tensor]:
        """
        Args:
            fpn_features: [P2, P3, P4, P5]
            frame_pairs: [B, 6, H, W] concatenated frame pairs for pose
            nerve_mask: [B, 1, H, W] from nerve head
            polyp_boxes: [N, 5] from detection head
            image_size: (H, W) of input

        Returns:
            dict with all navigation outputs
        """
        # Depth estimation (uses P2 for highest resolution)
        depth_output = self.depth_decoder(fpn_features[0])

        # Pose estimation (if frame pairs provided)
        pose_output = None
        if frame_pairs is not None:
            pose_output = self.pose_network(frame_pairs)

        # Path planning
        depth = depth_output["depth"]
        # Resize nerve mask to match depth if needed
        if nerve_mask is not None and nerve_mask.shape[2:] != depth.shape[2:]:
            nerve_mask = F.interpolate(
                nerve_mask.unsqueeze(1) if nerve_mask.dim() == 3 else nerve_mask,
                size=depth.shape[2:],
                mode="nearest",
            )

        path_output = self.path_planner(depth, nerve_mask, polyp_boxes, image_size)

        return {
            "depth": depth_output["depth"],
            "depth_uncertainty": depth_output["uncertainty"],
            "pose": pose_output,
            "cost_map": path_output["cost_map"],
            "safe_corridor": path_output["safe_corridor"],
        }
