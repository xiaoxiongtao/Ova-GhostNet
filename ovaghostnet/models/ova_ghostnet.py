"""Ova-GhostNet: compact GhostNet with CSLF cross-stage feature fusion.

The model is the reference compact GhostNet backbone plus an optional CSLF
(Cross-Stage Lightweight Feature Fusion) block that fuses Stage 3 detail with
Stage 5 semantics.  With ``use_cslf=False`` the architecture is exactly the
GhostNet baseline (same parameter count and forward topology).

For the edge-lite variants use ``width_mult=0.875`` or ``0.75`` and optionally
``cslf_weighting="uniform"`` / ``cslf_align="downsample"`` to remove the
adaptive gate and the bilinear interpolation.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .cslf import ALIGN_MODES, WEIGHTING_MODES, CSLF
from .ghostnet import build_ghost_stages, build_stem


class OvaGhostNet(nn.Module):
    """Lightweight ovarian ultrasound classifier with CSLF fusion."""

    def __init__(
        self,
        num_classes: int = 2,
        in_chans: int = 3,
        use_cslf: bool = True,
        cslf_dim: int = 24,
        cslf_reduction: int = 4,
        cslf_weighting: str = "dynamic",
        cslf_align: str = "upsample",
        dropout: float = 0.0,
        width_mult: float = 1.0,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.use_cslf = use_cslf
        self.width_mult = float(width_mult)
        self.cslf_weighting = str(cslf_weighting).lower()
        self.cslf_align = str(cslf_align).lower()
        if self.cslf_weighting not in WEIGHTING_MODES:
            raise ValueError(
                f"cslf_weighting must be one of {WEIGHTING_MODES}, "
                f"got {cslf_weighting!r}"
            )
        if self.cslf_align not in ALIGN_MODES:
            raise ValueError(
                f"cslf_align must be one of {ALIGN_MODES}, got {cslf_align!r}"
            )

        self.stem = build_stem(in_chans, self.width_mult)
        self.stages = build_ghost_stages(self.width_mult)
        self.stage3_channels = int(self.stages[2][-1].oup)
        self.stage5_channels = int(self.stages[4][-1].oup)

        self.cslf = (
            CSLF(
                shallow_channels=self.stage3_channels,
                deep_channels=self.stage5_channels,
                dim=cslf_dim,
                reduction=cslf_reduction,
                weighting=self.cslf_weighting,
                align=self.cslf_align,
            )
            if use_cslf
            else None
        )
        if self.cslf is not None:
            self.cslf.short_name = "fusion"

        feature_dim = cslf_dim if use_cslf else self.stage5_channels
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.classifier = nn.Linear(feature_dim, num_classes)

    def forward_features(self, x: torch.Tensor) -> dict[int, torch.Tensor]:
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
        if self.cslf is not None:
            fused, _ = self.cslf(features[3], features[5])
            representation = fused
        else:
            representation = features[5]

        pooled = self.global_pool(representation).flatten(1)
        logits = self.classifier(self.dropout(pooled))
        if return_features:
            return logits, features
        return logits
