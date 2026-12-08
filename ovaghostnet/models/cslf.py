"""CSLF: Cross-Stage Lightweight Feature Fusion (module 2).

Stage 3 (local detail) and Stage 5 (high-level semantics) are projected to a
shared narrow dimension, spatially aligned, combined with input-dependent
softmax weights, and integrated by a depthwise-separable convolution. The fused
feature replaces the usual Stage-5 descriptor for classification.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _conv_bn_act(in_channels: int, out_channels: int, kernel_size: int = 1) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size,
            padding=kernel_size // 2,
            bias=False,
        ),
        nn.BatchNorm2d(out_channels),
        nn.SiLU(inplace=True),
    )


class CSLF(nn.Module):
    """Lightweight fusion of a shallow and a deep feature map."""

    def __init__(
        self,
        shallow_channels: int = 40,
        deep_channels: int = 80,
        dim: int = 24,
        reduction: int = 4,
        min_hidden: int = 8,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.shallow_channels = shallow_channels
        self.deep_channels = deep_channels

        self.proj_shallow = _conv_bn_act(shallow_channels, dim, 1)
        self.proj_deep = _conv_bn_act(deep_channels, dim, 1)

        hidden = max((2 * dim) // max(reduction, 1), min_hidden)
        self.weight_mlp = nn.Sequential(
            nn.Linear(2 * dim, hidden),
            nn.SiLU(inplace=True),
            nn.Linear(hidden, 2),
        )
        nn.init.zeros_(self.weight_mlp[-1].weight)
        nn.init.zeros_(self.weight_mlp[-1].bias)

        # PWConv(DWConv(.)) as specified, with BN + SiLU for stable training.
        self.integrate = nn.Sequential(
            nn.Conv2d(dim, dim, 3, padding=1, groups=dim, bias=False),
            nn.BatchNorm2d(dim),
            nn.SiLU(inplace=True),
            nn.Conv2d(dim, dim, 1, bias=False),
            nn.BatchNorm2d(dim),
            nn.SiLU(inplace=True),
        )

        self.last_beta: torch.Tensor | None = None

    def forward(
        self, shallow: torch.Tensor, deep: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        g_shallow = self.proj_shallow(shallow)
        g_deep = self.proj_deep(deep)
        if g_deep.shape[-2:] != g_shallow.shape[-2:]:
            g_deep = F.interpolate(
                g_deep, size=g_shallow.shape[-2:], mode="bilinear", align_corners=False
            )

        descriptor = torch.cat(
            [g_shallow.mean(dim=(2, 3)), g_deep.mean(dim=(2, 3))], dim=1
        )
        beta = torch.softmax(self.weight_mlp(descriptor), dim=1)  # (B, 2)
        self.last_beta = beta.detach().mean(dim=0)

        fused = (
            beta[:, 0].view(-1, 1, 1, 1) * g_shallow
            + beta[:, 1].view(-1, 1, 1, 1) * g_deep
        )
        return self.integrate(fused), beta
