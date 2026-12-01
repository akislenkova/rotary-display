"""
Feature Pyramid Network (FPN)
=============================
Multi-scale feature fusion layer that takes Res2Net outputs (C2-C5)
and produces feature maps (P2-P5) at uniform channel dimension.

All three task heads (detection, nerve segmentation, navigation)
consume these shared FPN features.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class FPN(nn.Module):
    """Feature Pyramid Network with top-down pathway and lateral connections.

    Takes multi-scale backbone features and produces uniform-channel
    feature maps suitable for all downstream task heads.
    """

    def __init__(
        self,
        in_channels_list: list[int],
        out_channels: int = 256,
        num_levels: int = 4,
        use_depthwise: bool = False,
    ):
        super().__init__()
        assert len(in_channels_list) == num_levels

        # Lateral connections (1x1 conv to match channel dim)
        self.lateral_convs = nn.ModuleList()
        # Output convolutions (3x3 conv to reduce aliasing after upsampling)
        self.output_convs = nn.ModuleList()

        for i in range(num_levels):
            lateral = nn.Sequential(
                nn.Conv2d(in_channels_list[i], out_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_channels),
            )
            self.lateral_convs.append(lateral)

            if use_depthwise:
                output = nn.Sequential(
                    nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1,
                              groups=out_channels, bias=False),
                    nn.Conv2d(out_channels, out_channels, kernel_size=1, bias=False),
                    nn.BatchNorm2d(out_channels),
                    nn.ReLU(inplace=True),
                )
            else:
                output = nn.Sequential(
                    nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
                    nn.BatchNorm2d(out_channels),
                    nn.ReLU(inplace=True),
                )
            self.output_convs.append(output)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_uniform_(m.weight, a=1)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, features: list[torch.Tensor]) -> list[torch.Tensor]:
        """
        Args:
            features: [C2, C3, C4, C5] from backbone at strides [4, 8, 16, 32]

        Returns:
            [P2, P3, P4, P5] at strides [4, 8, 16, 32], all with `out_channels` channels
        """
        assert len(features) == len(self.lateral_convs)

        # Apply lateral connections
        laterals = [conv(f) for conv, f in zip(self.lateral_convs, features)]

        # Top-down pathway: start from deepest level
        for i in range(len(laterals) - 1, 0, -1):
            # Upsample deeper level and add to shallower
            upsampled = F.interpolate(
                laterals[i],
                size=laterals[i - 1].shape[2:],
                mode="bilinear",
                align_corners=False,
            )
            laterals[i - 1] = laterals[i - 1] + upsampled

        # Apply output convolutions
        outputs = [conv(lat) for conv, lat in zip(self.output_convs, laterals)]

        return outputs
