"""Loss construction with optional class weighting and label smoothing."""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np
import torch
import torch.nn as nn


def build_criterion(
    train_config: Mapping[str, Any],
    class_weights: np.ndarray | None = None,
) -> nn.CrossEntropyLoss:
    mode = train_config.get("class_weights")
    weight = None
    if mode in ("balanced", "inverse"):
        if class_weights is None:
            raise ValueError("class_weights='balanced' requires class weights.")
        weight = torch.as_tensor(class_weights, dtype=torch.float32)
    elif mode not in (None, "none"):
        raise ValueError(f"Unsupported train.class_weights: {mode!r}")

    smoothing = float(train_config.get("label_smoothing", 0.0) or 0.0)
    return nn.CrossEntropyLoss(weight=weight, label_smoothing=smoothing)
