"""CSLF: Cross-Stage Lightweight Feature Fusion (module 2).

Stage 3 (local detail) and Stage 5 (high-level semantics) are projected to a
shared narrow dimension, spatially aligned, combined with softmax weights, and
integrated by a depthwise-separable convolution. The fused feature replaces the
usual Stage-5 descriptor for classification.

The weights can be input-adaptive (``dynamic``), learned constants (``static``)
or fixed 0.5/0.5 (``uniform``).  Fusion can run at the shallow resolution
(``upsample``) or at the cheap 14x14 deep resolution (``downsample``, the
edge-lite setting).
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


WEIGHTING_MODES = ("dynamic", "static", "uniform")
ALIGN_MODES = ("upsample", "downsample")


class CSLF(nn.Module):
    """Lightweight fusion of a shallow and a deep feature map.

    Parameters
    ----------
    weighting:
        ``dynamic`` (input-adaptive softmax weights, the original design),
        ``static`` (learned constants) or ``uniform`` (fixed 0.5/0.5, no
        parameters).  Ablations show uniform fusion is the most stable and is
        recommended for the edge-lite model.
    align:
        ``upsample`` upsamples the deep map to the shallow resolution (the
        original design).  ``downsample`` pools the shallow map to the deep
        resolution instead; fusion then runs at 14x14, removing bilinear
        interpolation and ~4x of the fusion compute.  Recommended for edge.
    """

    def __init__(
        self,
        shallow_channels: int = 40,
        deep_channels: int = 80,
        dim: int = 24,
        reduction: int = 4,
        min_hidden: int = 8,
        weighting: str = "dynamic",
        align: str = "upsample",
    ) -> None:
        super().__init__()
        weighting = str(weighting).lower()
        align = str(align).lower()
        if weighting not in WEIGHTING_MODES:
            raise ValueError(
                f"cslf_weighting must be one of {WEIGHTING_MODES}, got {weighting!r}"
            )
        if align not in ALIGN_MODES:
            raise ValueError(f"cslf_align must be one of {ALIGN_MODES}, got {align!r}")

        self.dim = dim
        self.shallow_channels = shallow_channels
        self.deep_channels = deep_channels
        self.weighting = weighting
        self.align = align

        self.proj_shallow = _conv_bn_act(shallow_channels, dim, 1)
        self.proj_deep = _conv_bn_act(deep_channels, dim, 1)

        if weighting == "dynamic":
            hidden = max((2 * dim) // max(reduction, 1), min_hidden)
            self.weight_mlp = nn.Sequential(
                nn.Linear(2 * dim, hidden),
                nn.SiLU(inplace=True),
                nn.Linear(hidden, 2),
            )
            nn.init.zeros_(self.weight_mlp[-1].weight)
            nn.init.zeros_(self.weight_mlp[-1].bias)
        elif weighting == "static":
            self.beta_logits = nn.Parameter(torch.zeros(2))
        # uniform: no parameters.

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

        batch = g_shallow.shape[0]
        if self.weighting == "uniform":
            beta = g_shallow.new_full((batch, 2), 0.5)
        else:
            descriptor = torch.cat(
                [g_shallow.mean(dim=(2, 3)), g_deep.mean(dim=(2, 3))], dim=1
            )
            if self.weighting == "static":
                logits = self.beta_logits.unsqueeze(0).expand(batch, -1)
            else:
                logits = self.weight_mlp(descriptor)
            beta = torch.softmax(logits, dim=1)  # (B, 2)
        self.last_beta = beta.detach().mean(dim=0)

        if self.align == "downsample":
            if g_shallow.shape[-2:] != g_deep.shape[-2:]:
                g_shallow = F.adaptive_avg_pool2d(g_shallow, g_deep.shape[-2:])
        elif g_deep.shape[-2:] != g_shallow.shape[-2:]:
            g_deep = F.interpolate(
                g_deep, size=g_shallow.shape[-2:], mode="bilinear", align_corners=False
            )

        fused = (
            beta[:, 0].view(-1, 1, 1, 1) * g_shallow
            + beta[:, 1].view(-1, 1, 1, 1) * g_deep
        )
        return self.integrate(fused), beta
