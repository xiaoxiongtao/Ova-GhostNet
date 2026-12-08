"""Compact GhostNet backbone (reproducible baseline).

Layer layout follows the compact GhostNet classifier used in the original
PCOS-GhostXAI study, so this module is the reference point for every ablation:

===========  =============  ==========
Stage        Output         Channels
===========  =============  ==========
Stem         112 x 112      16
Stage 1      112 x 112      16
Stage 2       56 x 56       24
Stage 3       28 x 28       40
Stage 4       14 x 14       80
Stage 5       14 x 14       80
GAP           1 x 1         80
Classifier    1 x 1         num_classes
===========  =============  ==========

Stage 3 contains two bottlenecks, stages 1/2/4/5 contain one or two as noted.
Use :func:`build_ghost_stages` to obtain the unmodified stage list that
:class:`~ovaghostnet.models.ova_ghostnet.OvaGhostNet` starts from.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn

STAGE3_CHANNELS = 40
STAGE5_CHANNELS = 80


class GhostModule(nn.Module):
    """Cheap feature generation: primary convolution + linear "ghost" ops."""

    def __init__(
        self,
        inp: int,
        oup: int,
        kernel_size: int = 1,
        ratio: int = 2,
        dw_size: int = 3,
        stride: int = 1,
        relu: bool = True,
    ) -> None:
        super().__init__()
        self.oup = oup
        init_channels = math.ceil(oup / ratio)
        new_channels = init_channels * (ratio - 1)

        self.primary_conv = nn.Sequential(
            nn.Conv2d(
                inp,
                init_channels,
                kernel_size,
                stride,
                kernel_size // 2,
                bias=False,
            ),
            nn.BatchNorm2d(init_channels),
            nn.ReLU(inplace=True) if relu else nn.Identity(),
        )
        self.cheap_operation = nn.Sequential(
            nn.Conv2d(
                init_channels,
                new_channels,
                dw_size,
                1,
                dw_size // 2,
                groups=init_channels,
                bias=False,
            ),
            nn.BatchNorm2d(new_channels),
            nn.ReLU(inplace=True) if relu else nn.Identity(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.primary_conv(x)
        x2 = self.cheap_operation(x1)
        out = torch.cat([x1, x2], dim=1)
        return out[:, : self.oup, :, :]


class GhostBottleneck(nn.Module):
    """Original GhostNet bottleneck, kept unchanged for fair baselines."""

    def __init__(self, inp: int, hidden_dim: int, oup: int, stride: int) -> None:
        super().__init__()
        self.inp = inp
        self.hidden_dim = hidden_dim
        self.oup = oup
        self.stride = stride

        self.ghost1 = GhostModule(inp, hidden_dim, relu=True)

        if stride > 1:
            self.dwconv = nn.Conv2d(
                hidden_dim,
                hidden_dim,
                3,
                stride=stride,
                padding=1,
                groups=hidden_dim,
                bias=False,
            )
            self.bn_dw = nn.BatchNorm2d(hidden_dim)

        self.ghost2 = GhostModule(hidden_dim, oup, relu=False)

        if stride == 1 and inp == oup:
            self.shortcut = nn.Identity()
        else:
            self.shortcut = nn.Sequential(
                nn.Conv2d(inp, inp, 3, stride=stride, padding=1, groups=inp, bias=False),
                nn.BatchNorm2d(inp),
                nn.Conv2d(inp, oup, 1, bias=False),
                nn.BatchNorm2d(oup),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.ghost1(x)
        if self.stride > 1:
            out = self.bn_dw(self.dwconv(out))
        out = self.ghost2(out)
        return out + self.shortcut(x)


def build_stem(in_chans: int = 3) -> nn.Sequential:
    """Convolutional stem: 224 -> 112 with 16 channels."""
    return nn.Sequential(
        nn.Conv2d(in_chans, 16, 3, stride=2, padding=1, bias=False),
        nn.BatchNorm2d(16),
        nn.ReLU(inplace=True),
    )


def build_ghost_stages() -> nn.ModuleList:
    """Return the five unmodified Ghost stages (index 0 == Stage 1)."""
    return nn.ModuleList(
        [
            # Stage 1: 112 x 112 x 16
            nn.Sequential(GhostBottleneck(16, 16, 16, 1)),
            # Stage 2: 56 x 56 x 24
            nn.Sequential(
                GhostBottleneck(16, 48, 24, 2),
                GhostBottleneck(24, 72, 24, 1),
            ),
            # Stage 3: 28 x 28 x 40
            nn.Sequential(
                GhostBottleneck(24, 72, 40, 2),
                GhostBottleneck(40, 120, 40, 1),
            ),
            # Stage 4: 14 x 14 x 80
            nn.Sequential(GhostBottleneck(40, 240, 80, 2)),
            # Stage 5: 14 x 14 x 80
            nn.Sequential(GhostBottleneck(80, 200, 80, 1)),
        ]
    )


class GhostNet(nn.Module):
    """Compact GhostNet classifier used as the original baseline."""

    def __init__(
        self,
        num_classes: int = 2,
        in_chans: int = 3,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.stem = build_stem(in_chans)
        self.stages = build_ghost_stages()
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.classifier = nn.Linear(STAGE5_CHANNELS, num_classes)
        self.num_classes = num_classes

    def forward_features(self, x: torch.Tensor) -> dict[int, torch.Tensor]:
        """Return the output of every stage, keyed by stage number (1-5)."""
        features: dict[int, torch.Tensor] = {}
        x = self.stem(x)
        for index, stage in enumerate(self.stages, start=1):
            x = stage(x)
            features[index] = x
        return features

    def forward(
        self, x: torch.Tensor, return_features: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, dict[int, torch.Tensor]]:
        features = self.forward_features(x)
        pooled = self.global_pool(features[5]).flatten(1)
        logits = self.classifier(self.dropout(pooled))
        if return_features:
            return logits, features
        return logits
