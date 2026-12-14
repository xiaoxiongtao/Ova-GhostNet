"""DataLoader construction for the prepared train/val/test folders."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import datasets

from ..utils.seed import worker_init_fn
from .paths import resolve_dataset_path
from .preprocessing import build_transforms


@dataclass
class DataBundle:
    loaders: dict[str, DataLoader]
    class_names: list[str]
    class_counts: dict[str, dict[str, int]]
    class_weights: np.ndarray
    root: Path
    input_size: int

    @property
    def num_classes(self) -> int:
        return len(self.class_names)

    @property
    def train_size(self) -> int:
        return sum(self.class_counts["train"].values())


def _class_weights(targets: list[int], num_classes: int) -> np.ndarray:
    counts = np.bincount(np.asarray(targets, dtype=np.int64), minlength=num_classes)
    if np.any(counts == 0):
        missing = [index for index, count in enumerate(counts) if count == 0]
        raise ValueError(f"Training split has no samples for class indices {missing}.")
    # sklearn-style balanced weights: n_samples / (n_classes * class_count).
    weights = counts.sum() / (num_classes * counts)
    return weights.astype(np.float64)


def build_dataloaders(
    config: Mapping[str, Any],
    input_size: int | None = None,
    seed: int | None = None,
    show_test: bool = True,
) -> DataBundle:
    """Create loaders for every available split under ``processed_root``."""
    data_cfg = config["data"]
    train_cfg = config["train"]
    eval_cfg = config.get("eval", {})

    root = resolve_dataset_path(data_cfg["processed_root"])
    if not root.is_dir():
        raise FileNotFoundError(
            f"Prepared dataset not found: {root}\n"
            "Run: python -m scripts.prepare_dataset --dataset "
            f"{data_cfg.get('name', '<name>')}"
        )

    expected_classes = list(data_cfg["class_names"])
    input_size = int(input_size or data_cfg.get("input_size", 224))
    seed = int(seed if seed is not None else config.get("seed", 42))

    datasets_by_split: dict[str, datasets.ImageFolder] = {}
    for split in ("train", "val", "test"):
        split_dir = root / split
        if not split_dir.is_dir():
            continue
        dataset = datasets.ImageFolder(
            split_dir, transform=build_transforms(data_cfg, input_size, train=(split == "train"))
        )
        if dataset.classes != expected_classes:
            raise ValueError(
                f"Class folders under {split_dir} are {dataset.classes}, but the "
                f"config expects {expected_classes}. Ensure configs/datasets/*.yaml "
                "lists class_names in alphabetical order (ImageFolder's order)."
            )
        datasets_by_split[split] = dataset

    if "train" not in datasets_by_split or "val" not in datasets_by_split:
        raise FileNotFoundError(
            f"{root} must contain at least train/ and val/ (test/ optional)."
        )
    if show_test and "test" not in datasets_by_split:
        print(f"[data] WARNING: no test split under {root}; evaluation will use val.")

    class_names = datasets_by_split["train"].classes
    class_counts = {
        split: dict(Counter(dataset.targets)) for split, dataset in datasets_by_split.items()
    }
    # Re-key integer indices to class names for readable logs.
    class_counts = {
        split: {
            class_names[int(index)]: int(count)
            for index, count in counts.items()
        }
        for split, counts in class_counts.items()
    }

    weights = _class_weights(datasets_by_split["train"].targets, len(class_names))

    batch_size = int(train_cfg.get("batch_size", 32))
    eval_batch_size = int(eval_cfg.get("batch_size", batch_size))
    num_workers = int(data_cfg.get("num_workers", train_cfg.get("num_workers", 4)))
    pin_memory = bool(data_cfg.get("pin_memory", True)) and torch.cuda.is_available()
    generator = torch.Generator()
    generator.manual_seed(seed)

    sampler_name = train_cfg.get("sampler")
    train_dataset = datasets_by_split["train"]
    shuffle = sampler_name is None
    sampler = None
    if sampler_name == "weighted":
        sample_weights = torch.as_tensor(
            [weights[target] for target in train_dataset.targets], dtype=torch.double
        )
        sampler = WeightedRandomSampler(
            sample_weights,
            num_samples=len(sample_weights),
            replacement=True,
            generator=generator,
        )
        shuffle = False

    common = {
        "num_workers": num_workers,
        "pin_memory": pin_memory,
        "persistent_workers": num_workers > 0,
        "worker_init_fn": worker_init_fn,
        # Fail fast instead of blocking forever when a worker dies (e.g. OOM).
        "timeout": 180.0 if num_workers > 0 else 0.0,
    }
    loaders: dict[str, DataLoader] = {}
    loaders["train"] = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        sampler=sampler,
        generator=generator,
        drop_last=False,
        **common,
    )
    for split in ("val", "test"):
        if split in datasets_by_split:
            loaders[split] = DataLoader(
                datasets_by_split[split],
                batch_size=eval_batch_size,
                shuffle=False,
                drop_last=False,
                **common,
            )

    return DataBundle(
        loaders=loaders,
        class_names=class_names,
        class_counts=class_counts,
        class_weights=weights,
        root=root,
        input_size=input_size,
    )
