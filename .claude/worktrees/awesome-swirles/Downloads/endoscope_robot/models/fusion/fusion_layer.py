"""
Fusion & Decision Layer
=======================
Combines outputs from all three task heads into a unified control signal
for the robotic endoscope.

Key safety principles:
  1. Nerve detection can VETO any motion (hard safety constraint)
  2. Polyps are prioritized by malignancy risk score
  3. Path planner respects safety corridors at all times
  4. Surgeon override has absolute priority
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class RobotCommand:
    """Output command for the robotic endoscope."""
    # Motion
    velocity: torch.Tensor          # [3] (vx, vy, vz) in mm/s
    angular_velocity: torch.Tensor  # [3] (wx, wy, wz) in rad/s

    # Safety
    emergency_stop: bool = False
    nerve_proximity_warning: bool = False
    nearest_nerve_distance_mm: float = float("inf")

    # Targets
    target_polyp_idx: Optional[int] = None
    target_polyp_risk: float = 0.0

    # Confidence
    depth_confidence: float = 0.0
    nerve_confidence: float = 0.0
    overall_confidence: float = 0.0


class FusionLayer(nn.Module):
    """Fuses multi-task outputs into robot control commands.

    Architecture:
        Detection output   ─┐
        Nerve output        ─┤→ Attention fusion → Control MLP → Robot command
        Navigation output   ─┘

    The attention mechanism learns which task's information is most
    relevant at each spatial location and time step.
    """

    def __init__(
        self,
        feature_dim: int = 128,
        nerve_veto: bool = True,
        polyp_priority_by_risk: bool = True,
        max_velocity_mm_s: float = 10.0,
        emergency_stop_nerve_dist_mm: float = 2.0,
    ):
        super().__init__()
        self.nerve_veto = nerve_veto
        self.polyp_priority_by_risk = polyp_priority_by_risk
        self.max_velocity_mm_s = max_velocity_mm_s
        self.emergency_stop_nerve_dist_mm = emergency_stop_nerve_dist_mm

        # Project each task's output to shared dim
        self.detection_proj = nn.Sequential(
            nn.Linear(7, feature_dim),  # [class_probs(3) + risk(1) + size(1) + box_center(2)]
            nn.ReLU(inplace=True),
        )
        self.nerve_proj = nn.Sequential(
            nn.Linear(3, feature_dim),  # [presence_prob + nearest_dist + area_fraction]
            nn.ReLU(inplace=True),
        )
        self.nav_proj = nn.Sequential(
            nn.Linear(4, feature_dim),  # [mean_depth + depth_std + safe_fraction + cost_mean]
            nn.ReLU(inplace=True),
        )

        # Cross-task attention
        self.attention = nn.MultiheadAttention(
            embed_dim=feature_dim,
            num_heads=4,
            dropout=0.1,
            batch_first=True,
        )

        # Control output MLP
        self.control_mlp = nn.Sequential(
            nn.Linear(feature_dim * 3, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 6),  # 3 velocity + 3 angular velocity
            nn.Tanh(),  # output in [-1, 1], scaled by max velocity
        )

        # Confidence estimator
        self.confidence_head = nn.Sequential(
            nn.Linear(feature_dim * 3, 32),
            nn.ReLU(inplace=True),
            nn.Linear(32, 1),
            nn.Sigmoid(),
        )

    def forward(
        self,
        detection_output: dict,
        nerve_output: dict,
        navigation_output: dict,
        surgeon_override: Optional[torch.Tensor] = None,
    ) -> dict:
        """
        Fuse all task outputs and produce robot control command.

        Args:
            detection_output: from DetectionHead
            nerve_output: from NerveHead
            navigation_output: from NavigationHead
            surgeon_override: [6] manual velocity command (overrides everything)

        Returns:
            dict with velocity, angular_velocity, safety flags, etc.
        """
        device = navigation_output["depth"].device
        batch_size = navigation_output["depth"].shape[0]

        # ── Extract summary features from each head ──

        # Detection summary
        det_summary = self._summarize_detection(detection_output, device, batch_size)

        # Nerve summary
        nerve_summary = self._summarize_nerve(nerve_output, device, batch_size)

        # Navigation summary
        nav_summary = self._summarize_navigation(navigation_output, device, batch_size)

        # ── Project to shared space ──
        det_feat = self.detection_proj(det_summary)     # [B, feature_dim]
        nerve_feat = self.nerve_proj(nerve_summary)     # [B, feature_dim]
        nav_feat = self.nav_proj(nav_summary)           # [B, feature_dim]

        # ── Cross-task attention ──
        # Stack as sequence: [B, 3, feature_dim]
        task_features = torch.stack([det_feat, nerve_feat, nav_feat], dim=1)
        attended, _ = self.attention(task_features, task_features, task_features)

        # ── Generate control signal ──
        fused = attended.reshape(batch_size, -1)  # [B, feature_dim * 3]
        raw_control = self.control_mlp(fused)     # [B, 6] in [-1, 1]
        confidence = self.confidence_head(fused)  # [B, 1]

        # Scale to physical velocities
        velocity = raw_control[:, :3] * self.max_velocity_mm_s
        angular_velocity = raw_control[:, 3:] * 0.5  # max 0.5 rad/s

        # ── Safety checks (non-differentiable, applied at inference) ──
        nearest_nerve_dist = nerve_summary[:, 1]  # mm
        emergency_stop = nearest_nerve_dist < self.emergency_stop_nerve_dist_mm
        nerve_warning = nearest_nerve_dist < (self.emergency_stop_nerve_dist_mm * 3)

        # Apply nerve veto: zero velocity if too close
        if self.nerve_veto:
            stop_mask = emergency_stop.unsqueeze(1).float()
            velocity = velocity * (1.0 - stop_mask)
            angular_velocity = angular_velocity * (1.0 - stop_mask)

            # Slow down proportionally near nerves (soft safety)
            slow_factor = (nearest_nerve_dist / (self.emergency_stop_nerve_dist_mm * 5)).clamp(0, 1)
            velocity = velocity * slow_factor.unsqueeze(1)

        # ── Surgeon override (always respected) ──
        if surgeon_override is not None:
            velocity = surgeon_override[:, :3]
            angular_velocity = surgeon_override[:, 3:]

        return {
            "velocity": velocity,
            "angular_velocity": angular_velocity,
            "emergency_stop": emergency_stop,
            "nerve_warning": nerve_warning,
            "nearest_nerve_dist_mm": nearest_nerve_dist,
            "confidence": confidence.squeeze(-1),
            "target_polyp_risk": det_summary[:, 3] if det_summary is not None else None,
        }

    def _summarize_detection(
        self, output: dict, device: torch.device, batch_size: int
    ) -> torch.Tensor:
        """Extract fixed-size summary from variable detection outputs."""
        summary = torch.zeros(batch_size, 7, device=device)

        if output.get("class_logits") is not None and output["class_logits"].shape[0] > 0:
            logits = output["class_logits"]
            probs = F.softmax(logits, dim=1)

            # Use highest-risk detection
            if output.get("risk_score") is not None and output["risk_score"].shape[0] > 0:
                risk = output["risk_score"].squeeze(-1)
                best_idx = risk.argmax()
                summary[0, :3] = probs[best_idx]
                summary[0, 3] = risk[best_idx]
                if output.get("size_pred") is not None:
                    summary[0, 4] = output["size_pred"][best_idx, 0]
                if output.get("proposals") is not None and output["proposals"].shape[0] > best_idx:
                    box = output["proposals"][best_idx, 1:]
                    summary[0, 5] = (box[0] + box[2]) / 2  # center x
                    summary[0, 6] = (box[1] + box[3]) / 2  # center y

        return summary

    def _summarize_nerve(
        self, output: dict, device: torch.device, batch_size: int
    ) -> torch.Tensor:
        """Extract nerve proximity features."""
        summary = torch.zeros(batch_size, 3, device=device)

        # Presence probability
        if output.get("presence_logit") is not None:
            summary[:, 0] = output["presence_logit"].sigmoid()

        # Nearest nerve distance (from safety map)
        if output.get("seg_logits") is not None:
            nerve_probs = F.softmax(output["seg_logits"], dim=1)[:, 1]  # class 1 = nerve
            # Approximate: if no nerve pixels, distance = max
            nerve_area = nerve_probs.mean(dim=(-2, -1))
            summary[:, 2] = nerve_area  # area fraction
            # Distance: inversely related to max nerve probability near center
            h, w = nerve_probs.shape[-2:]
            center_region = nerve_probs[:, h//4:3*h//4, w//4:3*w//4]
            max_nerve_near_center = center_region.amax(dim=(-2, -1))
            # Convert to approximate distance (higher prob = closer)
            summary[:, 1] = (1.0 - max_nerve_near_center) * 50.0  # rough mm scale
        else:
            summary[:, 1] = 100.0  # far away (no nerve detected)

        return summary

    def _summarize_navigation(
        self, output: dict, device: torch.device, batch_size: int
    ) -> torch.Tensor:
        """Extract navigation summary features."""
        summary = torch.zeros(batch_size, 4, device=device)

        if output.get("depth") is not None:
            depth = output["depth"]
            summary[:, 0] = depth.mean(dim=(-3, -2, -1))   # mean depth
            summary[:, 1] = depth.std(dim=(-3, -2, -1))    # depth variation

        if output.get("safe_corridor") is not None:
            corridor = output["safe_corridor"]
            summary[:, 2] = corridor.mean(dim=(-3, -2, -1))  # fraction that's safe

        if output.get("cost_map") is not None:
            cost = output["cost_map"]
            summary[:, 3] = cost.mean(dim=(-3, -2, -1))  # mean traversal cost

        return summary
