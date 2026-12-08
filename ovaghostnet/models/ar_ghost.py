"""AR-Ghost: Adaptive Receptive-field Ghost Bottleneck (module 1).

The block expands features with a standard Ghost module, splits the expanded
channels into three groups, processes them with parallel depthwise convolutions
(3x3, 5x5, and a dilated 3x3), weights the branches with input-dependent
softmax weights, shuffles channels, and projects back with a Ghost module.

Three weighting modes are supported for ablation:

``dynamic``
    Weights are predicted from the global descriptor of the expanded feature
    (the proposed mechanism).
``static``
    Weights are learned constants shared by all inputs (isolates the benefit
    of *input-adaptive* weighting).
``uniform``
    Fixed 1/3 weights and no parameters (isolates the benefit of weighting at
    all, leaving only the multi-scale branches).
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .ghostnet import GhostModule


class ChannelShuffle(nn.Module):
    """Channel shuffle used after concatenating the multi-scale branches."""

    def __init__(self, groups: int) -> None:
        super().__init__()
        self.groups = groups

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.groups <= 1:
            return x
        batch, channels, height, width = x.shape
        if channels % self.groups != 0:
            return x
        x = x.view(batch, self.groups, channels // self.groups, height, width)
        x = x.transpose(1, 2).contiguous()
        return x.view(batch, channels, height, width)


class AdaptiveBranchWeighting(nn.Module):
    """Predict branch weights from a global descriptor (or use learned/fixed)."""

    def __init__(
        self,
        in_channels: int,
        num_branches: int = 3,
        reduction: int = 16,
        min_hidden: int = 4,
        mode: str = "dynamic",
    ) -> None:
        super().__init__()
        if mode not in ("dynamic", "static", "uniform"):
            raise ValueError(
                "weighting mode must be one of dynamic/static/uniform, " f"got {mode!r}"
            )
        self.mode = mode
        self.num_branches = num_branches

        if mode == "static":
            # Learned, input-independent branch logits.
            self.logits = nn.Parameter(torch.zeros(num_branches))
        elif mode == "dynamic":
            hidden = max(in_channels // max(reduction, 1), min_hidden)
            self.fc1 = nn.Linear(in_channels, hidden)
            self.act = nn.SiLU(inplace=True)
            self.fc2 = nn.Linear(hidden, num_branches)
            # Start from uniform weights; the predictor learns to deviate.
            nn.init.zeros_(self.fc2.weight)
            nn.init.zeros_(self.fc2.bias)

    def forward(self, expanded: torch.Tensor) -> torch.Tensor:
        batch = expanded.shape[0]
        if self.mode == "uniform":
            return expanded.new_full((batch, self.num_branches), 1.0 / self.num_branches)
        if self.mode == "static":
            weights = torch.softmax(self.logits, dim=0)
            return weights.unsqueeze(0).expand(batch, -1)
        descriptor = expanded.mean(dim=(2, 3))
        logits = self.fc2(self.act(self.fc1(descriptor)))
        return torch.softmax(logits, dim=1)


def _depthwise_branch(
    channels: int, kernel_size: int, stride: int, dilation: int = 1
) -> nn.Sequential:
    padding = dilation * (kernel_size // 2)
    return nn.Sequential(
        nn.Conv2d(
            channels,
            channels,
            kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            groups=channels,
            bias=False,
        ),
        nn.BatchNorm2d(channels),
        nn.SiLU(inplace=True),
    )


class ARGhostBottleneck(nn.Module):
    """Ghost bottleneck with adaptive multi-scale depthwise branches."""

    def __init__(
        self,
        inp: int,
        hidden_dim: int,
        oup: int,
        stride: int,
        weighting: str = "dynamic",
        reduction: int = 16,
        min_hidden: int = 4,
    ) -> None:
        super().__init__()
        if hidden_dim < 3:
            raise ValueError("hidden_dim must be >= 3 to split into three branches.")
        self.inp = inp
        self.hidden_dim = hidden_dim
        self.oup = oup
        self.stride = stride
        self.short_name = "ar"

        # Same expansion stage as the original bottleneck.
        self.ghost_expand = GhostModule(inp, hidden_dim, relu=True)

        base = hidden_dim // 3
        self.branch_sizes = (base, base, hidden_dim - 2 * base)
        self.branch_3x3 = _depthwise_branch(self.branch_sizes[0], 3, stride)
        self.branch_5x5 = _depthwise_branch(self.branch_sizes[1], 5, stride)
        self.branch_dilated = _depthwise_branch(
            self.branch_sizes[2], 3, stride, dilation=2
        )

        self.weighting = AdaptiveBranchWeighting(
            hidden_dim,
            num_branches=3,
            reduction=reduction,
            min_hidden=min_hidden,
            mode=weighting,
        )
        shuffle_groups = 3 if all(size > 0 for size in self.branch_sizes) else 1
        self.shuffle = ChannelShuffle(shuffle_groups)

        # Same projection stage as the original bottleneck.
        self.ghost_project = GhostModule(hidden_dim, oup, relu=False)

        if stride == 1 and inp == oup:
            self.shortcut = nn.Identity()
        else:
            self.shortcut = nn.Sequential(
                nn.Conv2d(inp, inp, 3, stride=stride, padding=1, groups=inp, bias=False),
                nn.BatchNorm2d(inp),
                nn.Conv2d(inp, oup, 1, bias=False),
                nn.BatchNorm2d(oup),
            )

        # Populated on every forward; useful for monitoring and papers.
        self.last_alpha: torch.Tensor | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        expanded = self.ghost_expand(x)
        parts = torch.split(expanded, self.branch_sizes, dim=1)

        branches = [
            self.branch_3x3(parts[0]),
            self.branch_5x5(parts[1]),
            self.branch_dilated(parts[2]),
        ]

        alpha = self.weighting(expanded)  # (B, 3)
        self.last_alpha = alpha.detach().mean(dim=0)

        weighted = [
            branch * alpha[:, index].view(-1, 1, 1, 1)
            for index, branch in enumerate(branches)
        ]
        fused = self.shuffle(torch.cat(weighted, dim=1))
        out = self.ghost_project(fused)
        return out + self.shortcut(x)
