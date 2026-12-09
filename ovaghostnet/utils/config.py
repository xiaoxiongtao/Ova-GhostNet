"""Configuration loading, merging, and CLI overrides."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Iterable, Mapping

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_ROOT = PROJECT_ROOT / "configs"


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Load a YAML file, returning an empty mapping for empty files."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f"Config file must contain a mapping: {path}")
    return data


def deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    """Recursively merge ``override`` into ``base`` without mutating either."""
    result: dict[str, Any] = copy.deepcopy(dict(base))
    for key, value in override.items():
        if (
            key in result
            and isinstance(result[key], Mapping)
            and isinstance(value, Mapping)
        ):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def resolve_path(path: str | Path) -> Path:
    """Resolve a config path relative to the project root."""
    path = Path(path)
    return path if path.is_absolute() else (PROJECT_ROOT / path)


def apply_override(config: dict[str, Any], expression: str) -> None:
    """Apply a dotted ``key.subkey=value`` override in place.

    Values are parsed with YAML so that ``true``, ``1e-4``, ``[1, 2]`` and
    ``null`` keep their natural types.
    """
    key, separator, raw_value = expression.partition("=")
    if not separator or not key:
        raise ValueError(f"Invalid override '{expression}'. Expected key=value.")
    cursor: dict[str, Any] = config
    parts = key.split(".")
    for part in parts[:-1]:
        child = cursor.get(part)
        if not isinstance(child, dict):
            child = {}
            cursor[part] = child
        cursor = child
    cursor[parts[-1]] = yaml.safe_load(raw_value)


def load_config(
    experiment: str | Path,
    dataset: str | None = None,
    overrides: Iterable[str] | None = None,
) -> dict[str, Any]:
    """Compose ``defaults.yaml`` + a dataset file + an experiment file.

    Precedence (low to high): defaults, dataset, experiment, CLI overrides.
    ``dataset`` lets a single experiment file be reused across datasets.
    """
    experiment_path = resolve_path(experiment)
    experiment_cfg = load_yaml(experiment_path)
    defaults = load_yaml(CONFIG_ROOT / "defaults.yaml")

    dataset_name = dataset or experiment_cfg.get("dataset") or defaults.get("dataset")
    if not dataset_name:
        raise ValueError("No dataset specified in the experiment config or CLI.")
    dataset_cfg = load_yaml(CONFIG_ROOT / "datasets" / f"{dataset_name}.yaml")

    config = deep_merge(defaults, {"data": dataset_cfg})
    config = deep_merge(config, experiment_cfg)
    if dataset is not None:
        config["dataset"] = dataset
    config.setdefault("meta", {})
    config["meta"].update(
        {
            "experiment": experiment_cfg.get("experiment", experiment_path.stem),
            "experiment_path": str(experiment_path),
            "dataset_config": str(CONFIG_ROOT / "datasets" / f"{dataset_name}.yaml"),
        }
    )

    for expression in overrides or []:
        apply_override(config, expression)

    validate_config(config)
    return config


def validate_config(config: Mapping[str, Any]) -> None:
    """Fail early on inconsistent dataset/model/training settings."""
    data = config.get("data", {})
    class_names = data.get("class_names")
    if not class_names:
        raise ValueError("data.class_names is required (see configs/datasets/*.yaml).")
    if int(data.get("num_classes", len(class_names))) != len(class_names):
        raise ValueError("data.num_classes does not match len(data.class_names).")

    ratios = data.get("split_ratios", {})
    if ratios:
        total = sum(float(v) for v in ratios.values())
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"data.split_ratios must sum to 1.0, got {total}.")

    train = config.get("train", {})
    if int(train.get("epochs", 1)) < 1:
        raise ValueError("train.epochs must be >= 1.")
    if float(train.get("lr", 0)) <= 0:
        raise ValueError("train.lr must be > 0.")
    sampler = train.get("sampler")
    if sampler not in (None, "weighted"):
        raise ValueError(f"Unsupported train.sampler: {sampler!r}.")

    model = config.get("model", {})
    if not model.get("name"):
        raise ValueError("model.name is required.")

    width_mult = float(model.get("width_mult", 1.0))
    if not 0.0 < width_mult <= 2.0:
        raise ValueError(f"model.width_mult must be in (0, 2], got {width_mult!r}.")

    if model.get("name") == "ova_ghostnet":
        weighting = model.get("ar_weighting", "dynamic")
        if weighting not in ("dynamic", "static", "uniform"):
            raise ValueError(
                "model.ar_weighting must be one of dynamic/static/uniform, "
                f"got {weighting!r}."
            )
        cslf_weighting = model.get("cslf_weighting", "dynamic")
        if cslf_weighting not in ("dynamic", "static", "uniform"):
            raise ValueError(
                "model.cslf_weighting must be one of dynamic/static/uniform, "
                f"got {cslf_weighting!r}."
            )
        cslf_align = model.get("cslf_align", "upsample")
        if cslf_align not in ("upsample", "downsample"):
            raise ValueError(
                "model.cslf_align must be one of upsample/downsample, "
                f"got {cslf_align!r}."
            )
        for stage, block in model.get("ar_blocks", []):
            if not (1 <= int(stage) <= 5) or int(block) < 0:
                raise ValueError(f"Invalid AR-Ghost block target: stage={stage}, block={block}")

    distill = train.get("distill") or {}
    if bool(distill.get("enabled", False)):
        if not distill.get("teacher_checkpoint"):
            raise ValueError(
                "train.distill.teacher_checkpoint is required when distillation is enabled."
            )
        if float(distill.get("temperature", 4.0)) <= 0:
            raise ValueError("train.distill.temperature must be > 0.")
        alpha = float(distill.get("alpha", 0.5))
        if not 0.0 <= alpha <= 1.0:
            raise ValueError("train.distill.alpha must be in [0, 1].")


def config_to_yaml(config: Mapping[str, Any]) -> str:
    """Serialize a config for the run directory snapshot."""
    return yaml.safe_dump(
        dict(config), allow_unicode=True, sort_keys=False, default_flow_style=False
    )
