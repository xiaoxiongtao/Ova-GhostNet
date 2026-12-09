"""Model factory for Ova-GhostNet, the GhostNet baseline, and comparison CNNs."""

from __future__ import annotations

from typing import Any, Mapping

import torch.nn as nn
from torchvision import models as tv_models

from .ghostnet import GhostNet
from .ova_ghostnet import DEFAULT_AR_BLOCKS, OvaGhostNet

# Input resolution differs for Inception-style models.
MODEL_INPUT_SIZES: dict[str, int] = {
    "inception_v3": 299,
    "inception_resnet_v2": 299,
}

# Models created through timm (optional dependency).
TIMM_MODELS = {
    "vit_base_patch16_224",
    "inception_resnet_v2",
    "ghostnetv2_100",
}

# Additional timm models can be enabled explicitly with ``allow_timm``.
ALIASES = {
    "resnet": "resnet18",
    "resnet_18": "resnet18",
    "inception": "inception_v3",
    "densenet": "densenet121",
    "vit": "vit_base_patch16_224",
    "ghostnet_v2": "ghostnetv2_100",
    "ghostnetv2": "ghostnetv2_100",
    "mobilenetv2": "mobilenet_v2",
    "mobilenetv3_small": "mobilenet_v3_small",
    "mobilenetv3_large": "mobilenet_v3_large",
    "shufflenetv2": "shufflenet_v2_x1_0",
}

DEFAULT_COMPARISON_MODELS: tuple[str, ...] = (
    "ghostnet",
    "ova_ghostnet",
    "resnet18",
    "mobilenet_v2",
    "mobilenet_v3_small",
    "shufflenet_v2_x1_0",
    "efficientnet_b0",
)


def normalize_model_name(name: str) -> str:
    normalized = name.strip().lower().replace("-", "_").replace(" ", "_")
    return ALIASES.get(normalized, normalized)


def get_input_size(model_config: Mapping[str, Any], default: int = 224) -> int:
    """Return the required input resolution for a model configuration."""
    name = normalize_model_name(str(model_config.get("name", "")))
    return int(model_config.get("input_size") or MODEL_INPUT_SIZES.get(name, default))


def count_parameters(model: nn.Module, trainable_only: bool = False) -> int:
    return sum(
        parameter.numel()
        for parameter in model.parameters()
        if (parameter.requires_grad or not trainable_only)
    )


def _build_timm(name: str, num_classes: int, pretrained: bool) -> nn.Module:
    if name not in TIMM_MODELS:
        raise ValueError(
            f"timm model '{name}' is not in the supported list: {sorted(TIMM_MODELS)}"
        )
    try:
        import timm
    except ImportError as error:  # pragma: no cover - optional dependency
        raise RuntimeError(
            f"Model '{name}' requires timm. Install it with `pip install timm`."
        ) from error
    return timm.create_model(name, pretrained=pretrained, num_classes=num_classes)


def _build_torchvision(
    name: str, num_classes: int, pretrained: bool, in_chans: int
) -> nn.Module:
    if in_chans != 3 and pretrained:
        raise ValueError("Pretrained torchvision models require 3 input channels.")
    weights = "DEFAULT" if pretrained else None

    if name == "resnet18":
        model = tv_models.resnet18(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif name == "resnet50":
        model = tv_models.resnet50(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif name == "mobilenet_v2":
        model = tv_models.mobilenet_v2(weights=weights)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    elif name == "mobilenet_v3_small":
        model = tv_models.mobilenet_v3_small(weights=weights)
        model.classifier[3] = nn.Linear(model.classifier[3].in_features, num_classes)
    elif name == "mobilenet_v3_large":
        model = tv_models.mobilenet_v3_large(weights=weights)
        model.classifier[3] = nn.Linear(model.classifier[3].in_features, num_classes)
    elif name == "shufflenet_v2_x1_0":
        model = tv_models.shufflenet_v2_x1_0(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif name == "efficientnet_b0":
        model = tv_models.efficientnet_b0(weights=weights)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    elif name == "googlenet":
        model = tv_models.googlenet(weights=weights, aux_logits=False)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif name == "inception_v3":
        model = tv_models.inception_v3(weights=weights, aux_logits=False)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif name == "densenet121":
        model = tv_models.densenet121(weights=weights)
        model.classifier = nn.Linear(model.classifier.in_features, num_classes)
    else:
        raise ValueError(f"Unknown model: {name}")
    return model


def build_model(
    model_config: Mapping[str, Any],
    num_classes: int,
    in_chans: int = 3,
) -> nn.Module:
    """Build a model from a config mapping (``name`` plus options)."""
    config = dict(model_config)
    raw_name = config.pop("name", None)
    if not raw_name:
        raise ValueError("model.name is required.")
    name = normalize_model_name(str(raw_name))
    pretrained = bool(config.get("pretrained", False))
    dropout = float(config.get("dropout", 0.0))

    width_mult = float(config.get("width_mult", 1.0))

    if name == "ghostnet":
        return GhostNet(
            num_classes=num_classes,
            in_chans=in_chans,
            dropout=dropout,
            width_mult=width_mult,
        )

    if name == "ova_ghostnet":
        ar_blocks = config.get("ar_blocks", DEFAULT_AR_BLOCKS)
        return OvaGhostNet(
            num_classes=num_classes,
            in_chans=in_chans,
            use_ar=bool(config.get("use_ar", True)),
            ar_blocks=ar_blocks,
            ar_weighting=str(config.get("ar_weighting", "dynamic")),
            ar_reduction=int(config.get("ar_reduction", 16)),
            ar_min_hidden=int(config.get("ar_min_hidden", 4)),
            use_cslf=bool(config.get("use_cslf", True)),
            cslf_dim=int(config.get("cslf_dim", 24)),
            cslf_reduction=int(config.get("cslf_reduction", 4)),
            cslf_weighting=str(config.get("cslf_weighting", "dynamic")),
            cslf_align=str(config.get("cslf_align", "upsample")),
            dropout=dropout,
            width_mult=width_mult,
        )

    if name in TIMM_MODELS:
        return _build_timm(name, num_classes, pretrained)

    return _build_torchvision(name, num_classes, pretrained, in_chans)


def format_parameter_count(model: nn.Module) -> str:
    total = count_parameters(model)
    trainable = count_parameters(model, trainable_only=True)
    return (
        f"total={total:,} ({total / 1e6:.3f} M), "
        f"trainable={trainable:,} ({trainable / 1e6:.3f} M)"
    )
