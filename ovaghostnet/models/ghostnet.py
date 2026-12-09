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

# Reference channel layout at ``width_mult=1.0``.  The first entry is the stem
# output; the remaining entries are Stage 1-5 outputs.  ``BASE_HIDDEN`` lists
# the GhostBottleneck hidden dimensions in construction order.
BASE_STAGE_CHANNELS: tuple[int, ...] = (16, 16, 24, 40, 80, 80)
BASE_HIDDEN: tuple[int, ...] = (16, 48, 72, 72, 120, 240, 200)


def make_divisible(value: float, divisor: int = 8, min_value: int | None = None) -> int:
    """Round ``value`` to a multiple of ``divisor`` (MobileNet-style).

    ``width_mult=1.0`` returns the reference channel counts unchanged, so the
    default architecture and its parameter counts are preserved exactly.
    """
    minimum = divisor if min_value is None else min_value
    rounded = max(minimum, int(value + divisor / 2) // divisor * divisor)
    # Avoid rounding down by more than 10% (keeps tiny width multipliers sane).
    if rounded < 0.9 * value:
        rounded += divisor
    return int(rounded)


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


def _validate_width_mult(width_mult: float) -> float:
    width = float(width_mult)
    if not 0.0 < width <= 2.0:
        raise ValueError(f"width_mult must be in (0, 2], got {width_mult!r}.")
    return width


def scaled_channels(width_mult: float = 1.0) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Return ``(stage_channels, hidden_dims)`` for a width multiplier."""
    width = _validate_width_mult(width_mult)
    channels = tuple(make_divisible(value * width) for value in BASE_STAGE_CHANNELS)
    hidden = tuple(make_divisible(value * width) for value in BASE_HIDDEN)
    return channels, hidden


def build_stem(in_chans: int = 3, width_mult: float = 1.0) -> nn.Sequential:
    """Convolutional stem: 224 -> 112 (16 channels at width_mult=1.0)."""
    channels, _ = scaled_channels(width_mult)
    stem_channels = channels[0]
    return nn.Sequential(
        nn.Conv2d(in_chans, stem_channels, 3, stride=2, padding=1, bias=False),
        nn.BatchNorm2d(stem_channels),
        nn.ReLU(inplace=True),
    )


def build_ghost_stages(width_mult: float = 1.0) -> nn.ModuleList:
    """Return the five Ghost stages (index 0 == Stage 1).

    ``width_mult`` scales every channel/hidden dimension with
    :func:`make_divisible`; the default reproduces the reference architecture.
    """
    channels, hidden = scaled_channels(width_mult)
    _, c1, c2, c3, c4, c5 = channels
    h1, h2a, h2b, h3a, h3b, h4, h5 = hidden
    return nn.ModuleList(
        [
            # Stage 1: 112 x 112
            nn.Sequential(GhostBottleneck(c1, h1, c1, 1)),
            # Stage 2: 56 x 56
            nn.Sequential(
                GhostBottleneck(c1, h2a, c2, 2),
                GhostBottleneck(c2, h2b, c2, 1),
            ),
            # Stage 3: 28 x 28
            nn.Sequential(
                GhostBottleneck(c2, h3a, c3, 2),
                GhostBottleneck(c3, h3b, c3, 1),
            ),
            # Stage 4: 14 x 14
            nn.Sequential(GhostBottleneck(c3, h4, c4, 2)),
            # Stage 5: 14 x 14
            nn.Sequential(GhostBottleneck(c4, h5, c5, 1)),
        ]
    )


class GhostNet(nn.Module):
    """Compact GhostNet classifier used as the original baseline.

    ``width_mult`` (default 1.0) scales the network for edge/lite variants;
    0.875 or 0.75 are the recommended deployment settings.
    """

    def __init__(
        self,
        num_classes: int = 2,
        in_chans: int = 3,
        dropout: float = 0.0,
        width_mult: float = 1.0,
    ) -> None:
        super().__init__()
        self.width_mult = _validate_width_mult(width_mult)
        self.stem = build_stem(in_chans, self.width_mult)
        self.stages = build_ghost_stages(self.width_mult)
        self.stage3_channels = int(self.stages[2][-1].oup)
        self.stage5_channels = int(self.stages[4][-1].oup)
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.classifier = nn.Linear(self.stage5_channels, num_classes)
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
