"""Ova-GhostNet: GhostNet with AR-Ghost bottlenecks and CSLF fusion.

Both modules can be switched off independently, which yields every cell of the
planned ablation table:

==========  =========  ======  =====================
Variant     AR-Ghost   CSLF    Purpose
==========  =========  ======  =====================
A0          no         no      original GhostNet
A1          yes        no      module 1 contribution
A2          no         yes     module 2 contribution
A3          yes        yes     full model
A4          yes        yes     uniform branch weights
A5          yes        yes     static branch weights
==========  =========  ======  =====================

The AR weighting mode is selectable through ``ar_weighting``.
"""

from __future__ import annotations

from typing import Iterable, Sequence

import torch
import torch.nn as nn

from .ar_ghost import ARGhostBottleneck
from .cslf import CSLF
from .ghostnet import (
    STAGE3_CHANNELS,
    STAGE5_CHANNELS,
    build_ghost_stages,
    build_stem,
)

DEFAULT_AR_BLOCKS: tuple[tuple[int, int], ...] = ((3, 1), (4, 0))


class OvaGhostNet(nn.Module):
    """Lightweight ovarian ultrasound classifier with two structural modules."""

    def __init__(
        self,
        num_classes: int = 2,
        in_chans: int = 3,
        use_ar: bool = True,
        ar_blocks: Sequence[Sequence[int]] = DEFAULT_AR_BLOCKS,
        ar_weighting: str = "dynamic",
        ar_reduction: int = 16,
        ar_min_hidden: int = 4,
        use_cslf: bool = True,
        cslf_dim: int = 24,
        cslf_reduction: int = 4,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.use_ar = use_ar
        self.use_cslf = use_cslf
        self.used_ar_blocks: list[tuple[int, int]] = []

        self.stem = build_stem(in_chans)
        self.stages = build_ghost_stages()

        if use_ar:
            for target in ar_blocks:
                stage_index, block_index = int(target[0]), int(target[1])
                stage = self.stages[stage_index - 1]
                try:
                    old = stage[block_index]
                except IndexError as error:
                    raise ValueError(
                        f"AR-Ghost target stage {stage_index} block {block_index} "
                        "does not exist."
                    ) from error
                replacement = ARGhostBottleneck(
                    old.inp,
                    old.hidden_dim,
                    old.oup,
                    old.stride,
                    weighting=ar_weighting,
                    reduction=ar_reduction,
                    min_hidden=ar_min_hidden,
                )
                replacement.short_name = f"stage{stage_index}_block{block_index}"
                stage[block_index] = replacement
                self.used_ar_blocks.append((stage_index, block_index))

        self.cslf = (
            CSLF(
                shallow_channels=STAGE3_CHANNELS,
                deep_channels=STAGE5_CHANNELS,
                dim=cslf_dim,
                reduction=cslf_reduction,
            )
            if use_cslf
            else None
        )
        if self.cslf is not None:
            self.cslf.short_name = "fusion"

        feature_dim = cslf_dim if use_cslf else STAGE5_CHANNELS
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

    @property
    def ar_modules(self) -> Iterable[tuple[str, ARGhostBottleneck]]:
        for name, module in self.named_modules():
            if isinstance(module, ARGhostBottleneck):
                yield name, module
