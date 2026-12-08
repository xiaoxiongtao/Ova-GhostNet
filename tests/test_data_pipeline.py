"""Data preparation tests; these run without PyTorch."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from ovaghostnet.data.dedup import (
    clusters_from_pairs,
    dedup_exact,
    find_near_pairs,
    find_split_leakage,
    scan_records,
    split_records,
)
from ovaghostnet.data.prepare import prepare_dataset
from ovaghostnet.utils.config import load_config


def _make_image(path: Path, seed: int, size: int = 96) -> None:
    rng = np.random.default_rng(seed)
    base = np.linspace(0, 255, size, dtype=np.float32)
    image = (base[None, :] + rng.normal(0, 8, (size, size))).clip(0, 255)
    # Add seed-specific structure so different seeds differ perceptually.
    image = (image + seed * 13) % 256
    Image.fromarray(image.astype(np.uint8)).save(path)


def _make_dataset(root: Path) -> None:
    for class_index, class_name in enumerate(("alpha", "beta")):
        folder = root / class_name
        folder.mkdir(parents=True)
        for index in range(8):
            _make_image(folder / f"{class_name}_{index}.png", seed=index + 1 + class_index * 100)

    # Exact duplicate in the same class.
    (root / "alpha" / "duplicate.png").write_bytes(
        (root / "alpha" / "alpha_0.png").read_bytes()
    )
    # Near duplicate: same image resized and re-encoded.
    source = Image.open(root / "alpha" / "alpha_1.png")
    source.resize((80, 80)).save(root / "alpha" / "near_duplicate.jpg", quality=92)
    # Exact duplicate across classes (label conflict).
    (root / "beta" / "conflict.png").write_bytes(
        (root / "alpha" / "alpha_0.png").read_bytes()
    )


def test_dedup_clusters_and_split(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    _make_dataset(raw)
    records = scan_records(raw, ["alpha", "beta"])
    assert len(records) == 19

    exact = dedup_exact(records)
    assert len(exact.duplicates) == 1
    assert len(exact.class_conflicts) == 1
    unique = exact.unique
    assert len(unique) == 17

    pairs = find_near_pairs(unique, threshold=6)
    clusters, cross_class = clusters_from_pairs(unique, pairs)
    total = sum(len(cluster) for cluster in clusters)
    assert total == len(unique)
    # The resized copy should cluster with its source.
    cluster_sizes = sorted(len(cluster) for cluster in clusters)
    assert max(cluster_sizes) >= 2

    ratios = {"train": 0.6, "val": 0.2, "test": 0.2}
    assignment, report = split_records(unique, clusters, ratios, seed=42)
    assert set(assignment) == set(range(len(unique)))
    assert sum(report["alpha"].values()) == 9
    assert sum(report["beta"].values()) == 8
    assert all(value > 0 for value in report["alpha"].values())

    # Every cluster must live entirely in one split.
    for cluster in clusters:
        splits = {assignment[index] for index in cluster}
        assert len(splits) == 1

    leakage = find_split_leakage(unique, assignment, pairs)
    assert not [item for item in leakage if not item["cross_class"]]


def test_prepare_dataset_materializes_manifest(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    _make_dataset(raw)
    dataset_config = {
        "name": "synthetic",
        "class_names": ["alpha", "beta"],
        "raw_root": str(raw),
        "processed_root": str(tmp_path / "processed"),
        "split_ratios": {"train": 0.6, "val": 0.2, "test": 0.2},
        "phash_threshold": 6,
    }
    summary = prepare_dataset(
        dataset_config, seed=7, show_progress=False, copy_mode="copy"
    )
    processed = tmp_path / "processed"
    assert (processed / "manifest.csv").exists()
    assert (processed / "summary.json").exists()
    assert (processed / "train" / "alpha").is_dir()
    assert summary["materialized"] == 17
    stored = json.loads((processed / "summary.json").read_text(encoding="utf-8"))
    assert stored["exact_duplicates_removed"] == 1
    assert stored["class_conflict_count"] == 1


def test_config_composition_and_overrides() -> None:
    config = load_config(
        "configs/experiments/ova_ghostnet_ovarian5.yaml",
        overrides=["train.epochs=3", "model.cslf_dim=16"],
    )
    assert config["dataset"] == "ovarian5"
    assert config["data"]["num_classes"] == 5
    assert config["train"]["epochs"] == 3
    assert config["model"]["cslf_dim"] == 16
    assert config["data"]["class_names"] == sorted(config["data"]["class_names"])

    pcos = load_config("configs/experiments/ghostnet_pcos.yaml")
    assert pcos["model"]["name"] == "ghostnet"
    assert pcos["data"]["num_classes"] == 2
