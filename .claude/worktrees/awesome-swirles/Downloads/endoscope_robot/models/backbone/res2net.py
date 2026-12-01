"""
Res2Net Backbone
================
Multi-scale residual network for shared feature extraction.
Supports Res2Net-50 and Res2Net-101 with v1b modifications.

References:
    - Gao et al., "Res2Net: A New Multi-scale Backbone Architecture", TPAMI 2021
    - Pretrained weights from: https://shanghuagao.oss-cn-beijing.aliyuncs.com/res2net/
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


MODEL_URLS = {
    "res2net50_v1b_26w_4s": (
        "https://shanghuagao.oss-cn-beijing.aliyuncs.com/res2net/"
        "res2net50_v1b_26w_4s-3cf99910.pth"
    ),
    "res2net101_v1b_26w_4s": (
        "https://shanghuagao.oss-cn-beijing.aliyuncs.com/res2net/"
        "res2net101_v1b_26w_4s-0812c246.pth"
    ),
}


class Bottle2neck(nn.Module):
    """Res2Net bottleneck block with hierarchical residual-like connections.

    Instead of a single 3x3 conv, splits channels into `scales` groups and
    processes them hierarchically, enabling multi-scale feature extraction
    within a single block.
    """

    expansion = 4

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int = 1,
        downsample: Optional[nn.Module] = None,
        base_width: int = 26,
        scales: int = 4,
        norm_layer: type[nn.Module] = nn.BatchNorm2d,
    ):
        super().__init__()
        width = int(math.floor(out_channels * (base_width / 64.0)))
        self.scales = scales

        # 1x1 reduce
        self.conv1 = nn.Conv2d(in_channels, width * scales, kernel_size=1, bias=False)
        self.bn1 = norm_layer(width * scales)

        # Hierarchical 3x3 convolutions (one per scale, except first which is identity)
        self.convs = nn.ModuleList()
        self.bns = nn.ModuleList()
        for i in range(scales - 1):
            self.convs.append(
                nn.Conv2d(width, width, kernel_size=3, stride=stride, padding=1, bias=False)
            )
            self.bns.append(norm_layer(width))

        # 1x1 expand
        self.conv3 = nn.Conv2d(width * scales, out_channels * self.expansion, kernel_size=1, bias=False)
        self.bn3 = norm_layer(out_channels * self.expansion)

        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stride = stride
        self.width = width

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x

        # 1x1 reduce
        out = self.relu(self.bn1(self.conv1(x)))

        # Split into scale groups
        spx = torch.split(out, self.width, dim=1)
        outputs = []

        for i in range(self.scales):
            if i == 0:
                # First scale: identity (no 3x3 conv)
                sp = spx[i]
            elif i == 1:
                sp = self.convs[i - 1](spx[i])
                sp = self.relu(self.bns[i - 1](sp))
            else:
                # Hierarchical connection: add previous scale's output
                sp = spx[i] + outputs[-1]
                sp = self.convs[i - 1](sp)
                sp = self.relu(self.bns[i - 1](sp))
            outputs.append(sp)

        # Concatenate all scales
        out = torch.cat(outputs, dim=1)

        # 1x1 expand
        out = self.bn3(self.conv3(out))

        # Residual connection
        if self.downsample is not None:
            residual = self.downsample(x)

        out += residual
        out = self.relu(out)
        return out


class Res2Net(nn.Module):
    """Res2Net backbone with v1b modifications.

    v1b changes: uses 3x3 convs in stem instead of 7x7,
    which improves feature quality for dense prediction tasks.

    Outputs multi-scale feature maps from stages 1-4 (C2, C3, C4, C5).
    """

    def __init__(
        self,
        block: type[nn.Module] = Bottle2neck,
        layers: list[int] = None,
        base_width: int = 26,
        scales: int = 4,
        num_classes: int = 1000,  # only used if classifier needed
        norm_layer: type[nn.Module] = nn.BatchNorm2d,
    ):
        super().__init__()
        if layers is None:
            layers = [3, 4, 6, 3]  # Res2Net-50

        self.in_channels = 64
        self.base_width = base_width
        self.scales = scales
        self._norm_layer = norm_layer

        # v1b stem: three 3x3 convs instead of one 7x7
        self.conv1 = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1, bias=False),
            norm_layer(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1, bias=False),
            norm_layer(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1, bias=False),
        )
        self.bn1 = norm_layer(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        # Residual stages
        self.layer1 = self._make_layer(block, 64, layers[0])
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2)
        self.layer3 = self._make_layer(block, 256, layers[2], stride=2)
        self.layer4 = self._make_layer(block, 512, layers[3], stride=2)

        # Output channel dims for FPN: [256, 512, 1024, 2048]
        self.out_channels = [
            64 * block.expansion,
            128 * block.expansion,
            256 * block.expansion,
            512 * block.expansion,
        ]

        self._init_weights()

    def _make_layer(
        self,
        block: type[nn.Module],
        out_channels: int,
        num_blocks: int,
        stride: int = 1,
    ) -> nn.Sequential:
        norm_layer = self._norm_layer
        downsample = None

        if stride != 1 or self.in_channels != out_channels * block.expansion:
            downsample = nn.Sequential(
                nn.AvgPool2d(kernel_size=stride, stride=stride, ceil_mode=True, count_include_pad=False),
                nn.Conv2d(self.in_channels, out_channels * block.expansion, kernel_size=1, bias=False),
                norm_layer(out_channels * block.expansion),
            )

        layers = []
        layers.append(
            block(
                self.in_channels, out_channels, stride, downsample,
                base_width=self.base_width, scales=self.scales, norm_layer=norm_layer,
            )
        )
        self.in_channels = out_channels * block.expansion
        for _ in range(1, num_blocks):
            layers.append(
                block(
                    self.in_channels, out_channels,
                    base_width=self.base_width, scales=self.scales, norm_layer=norm_layer,
                )
            )

        return nn.Sequential(*layers)

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        """Extract multi-scale features.

        Returns:
            List of 4 feature maps [C2, C3, C4, C5] at strides [4, 8, 16, 32].
        """
        # Stem
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        # Stages
        c2 = self.layer1(x)   # stride 4
        c3 = self.layer2(c2)  # stride 8
        c4 = self.layer3(c3)  # stride 16
        c5 = self.layer4(c4)  # stride 32

        return [c2, c3, c4, c5]

    def freeze_stages(self, num_stages: int):
        """Freeze early stages for transfer learning.

        Args:
            num_stages: Number of stages to freeze (0=none, 1=stem, 2=stem+layer1, etc.)
        """
        if num_stages >= 1:
            for param in self.conv1.parameters():
                param.requires_grad = False
            for param in self.bn1.parameters():
                param.requires_grad = False

        stage_modules = [self.layer1, self.layer2, self.layer3, self.layer4]
        for i in range(min(num_stages - 1, 4)):
            for param in stage_modules[i].parameters():
                param.requires_grad = False


def build_res2net50(pretrained: bool = True, **kwargs) -> Res2Net:
    """Build Res2Net-50 v1b (26w × 4s)."""
    model = Res2Net(Bottle2neck, [3, 4, 6, 3], base_width=26, scales=4, **kwargs)
    if pretrained:
        state_dict = torch.hub.load_state_dict_from_url(
            MODEL_URLS["res2net50_v1b_26w_4s"],
            map_location="cpu",
        )
        # Remove classifier weights (we only need the backbone)
        state_dict = {k: v for k, v in state_dict.items() if not k.startswith("fc.")}
        model.load_state_dict(state_dict, strict=False)
    return model


def build_res2net101(pretrained: bool = True, **kwargs) -> Res2Net:
    """Build Res2Net-101 v1b (26w × 4s)."""
    model = Res2Net(Bottle2neck, [3, 4, 23, 3], base_width=26, scales=4, **kwargs)
    if pretrained:
        state_dict = torch.hub.load_state_dict_from_url(
            MODEL_URLS["res2net101_v1b_26w_4s"],
            map_location="cpu",
        )
        state_dict = {k: v for k, v in state_dict.items() if not k.startswith("fc.")}
        model.load_state_dict(state_dict, strict=False)
    return model
