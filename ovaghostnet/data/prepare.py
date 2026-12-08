"""Build leakage-safe train/val/test folders for one or more datasets."""

from __future__ import annotations

import csv
import json
import os
import shutil
import time
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Mapping

from ..utils.config import PROJECT_ROOT
from ..utils.reporting import to_builtin
from .dedup import (
    cluster_size_histogram,
    clusters_from_pairs,
    dedup_exact,
    find_near_pairs,
    find_split_leakage,
    phash_to_hex,
    scan_records,
    split_records,
)
from .paths import resolve_dataset_path

Logger = Callable[[str], None]


def _copy_file(source: Path, destination: Path, mode: str) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(f"Destination already exists: {destination}")
    if mode == "copy":
        shutil.copy2(source, destination)
    elif mode == "hardlink":
        try:
            os.link(source, destination)
        except (OSError, NotImplementedError):
            shutil.copy2(source, destination)
    elif mode == "symlink":
        try:
            destination.symlink_to(source.resolve())
        except (OSError, NotImplementedError):
            shutil.copy2(source, destination)
    else:
        raise ValueError(f"Unsupported copy mode: {mode}")


def prepare_dataset(
    dataset_config: Mapping[str, Any],
    ratios: Mapping[str, float] | None = None,
    seed: int | None = None,
    phash_threshold: int | None = None,
    copy_mode: str = "copy",
    overwrite: bool = False,
    dry_run: bool = False,
    show_progress: bool = True,
    logger: Logger | None = None,
) -> dict[str, Any]:
    """De-duplicate, split, and materialize one dataset.

    Returns a summary dictionary that is also written to
    ``<processed_root>/summary.json`` (unless ``dry_run``).
    """
    log: Logger = logger or (lambda message: print(message))
    started = time.time()

    name = str(dataset_config["name"])
    class_names = list(dataset_config["class_names"])
    raw_root = resolve_dataset_path(dataset_config["raw_root"])
    processed_root = resolve_dataset_path(dataset_config["processed_root"])
    ratios = dict(ratios or dataset_config.get("split_ratios") or {
        "train": 0.7, "val": 0.15, "test": 0.15
    })
    seed = int(seed if seed is not None else 42)
    threshold = int(
        phash_threshold
        if phash_threshold is not None
        else dataset_config.get("phash_threshold", 6)
    )

    if not raw_root.is_dir():
        raise FileNotFoundError(f"Raw dataset folder not found: {raw_root}")
    log(f"[{name}] raw root      : {raw_root}")
    log(f"[{name}] processed root: {processed_root}")
    log(f"[{name}] classes       : {class_names}")
    log(f"[{name}] split ratios  : {ratios} (seed={seed})")
    log(f"[{name}] pHash threshold: {threshold} bits (64-bit hash)")

    # Fail fast before the expensive fingerprint scan.
    if not dry_run and processed_root.exists() and not overwrite:
        raise FileExistsError(
            f"{processed_root} already exists. Pass --overwrite to rebuild it."
        )

    errors: list[dict[str, str]] = []

    def on_error(path: Path, error: Exception) -> None:
        errors.append({"path": str(path), "error": repr(error)})

    records = scan_records(
        raw_root, class_names, show_progress=show_progress, on_error=on_error
    )
    if not records:
        raise RuntimeError(f"No readable images found under {raw_root}")
    log(f"[{name}] scanned {len(records):,} images ({len(errors)} unreadable)")

    exact = dedup_exact(records)
    unique = exact.unique
    log(
        f"[{name}] exact duplicates removed: {len(exact.duplicates):,}; "
        f"cross-class MD5 conflicts: {len(exact.class_conflicts):,}"
    )

    pairs = find_near_pairs(unique, threshold)
    clusters, cross_class_pairs = clusters_from_pairs(unique, pairs)
    log(
        f"[{name}] near-duplicate pairs (<={threshold} bits): {len(pairs):,}; "
        f"clusters: {len(clusters):,}; cross-class pairs: {len(cross_class_pairs):,}"
    )

    assignment, split_report = split_records(unique, clusters, dict(ratios), seed)
    leakage = find_split_leakage(unique, assignment, pairs)
    same_class_leakage = [item for item in leakage if not item["cross_class"]]
    if same_class_leakage:
        log(
            f"[{name}] WARNING: {len(same_class_leakage)} same-class near-duplicate "
            "pairs cross split boundaries."
        )
    log(f"[{name}] split counts by class: {split_report}")

    cluster_of: dict[int, int] = {}
    for cluster_id, cluster in enumerate(clusters):
        for index in cluster:
            cluster_of[index] = cluster_id

    summary: dict[str, Any] = {
        "dataset": name,
        "raw_root": str(raw_root),
        "processed_root": str(processed_root),
        "class_names": class_names,
        "ratios": dict(ratios),
        "seed": seed,
        "phash_threshold": threshold,
        "total_scanned": len(records),
        "unreadable": errors,
        "exact_duplicates_removed": len(exact.duplicates),
        "class_conflicts": [
            {"kept": str(kept.path), "dropped": str(dropped.path)}
            for kept, dropped in exact.class_conflicts[:50]
        ],
        "class_conflict_count": len(exact.class_conflicts),
        "near_duplicate_pairs": len(pairs),
        "cross_class_near_pairs": [
            {
                "left": str(unique[left].path),
                "right": str(unique[right].path),
                "distance": distance,
            }
            for left, right, distance in cross_class_pairs[:50]
        ],
        "cross_class_near_pair_count": len(cross_class_pairs),
        "cluster_stats": cluster_size_histogram(clusters),
        "split_counts": split_report,
        "split_totals": {
            split: sum(report[split] for report in split_report.values())
            for split in ratios
        },
        "split_leakage": {
            "same_class": same_class_leakage[:50],
            "same_class_count": len(same_class_leakage),
            "cross_class_count": len(leakage) - len(same_class_leakage),
        },
        "dry_run": dry_run,
        "elapsed_seconds": round(time.time() - started, 2),
    }

    if dry_run:
        log(f"[{name}] dry run complete (nothing written).")
        return to_builtin(summary)

    if processed_root.exists():
        if not overwrite:
            raise FileExistsError(
                f"{processed_root} already exists. Pass --overwrite to rebuild it."
            )
        shutil.rmtree(processed_root)
    processed_root.mkdir(parents=True, exist_ok=True)

    iterator = range(len(unique))
    progress = None
    if show_progress:
        try:
            from tqdm import tqdm

            progress = tqdm(total=len(unique), desc="Copying images", unit="img", ascii=True)
        except ImportError:  # pragma: no cover
            progress = None

    manifest_rows: list[dict[str, Any]] = []
    for index in iterator:
        record = unique[index]
        split = assignment[index]
        relative = record.path.relative_to(raw_root)
        destination = processed_root / split / relative
        _copy_file(record.path, destination, copy_mode)
        manifest_rows.append(
            {
                "source": str(relative).replace("\\", "/"),
                "output": str(destination.relative_to(processed_root)).replace("\\", "/"),
                "class_name": record.class_name,
                "split": split,
                "md5": record.md5,
                "phash": phash_to_hex(record.phash),
                "cluster_id": cluster_of[index],
                "width": record.width,
                "height": record.height,
            }
        )
        if progress is not None:
            progress.update(1)
    if progress is not None:
        progress.close()

    manifest_path = processed_root / "manifest.csv"
    with manifest_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(manifest_rows[0].keys()))
        writer.writeheader()
        writer.writerows(manifest_rows)

    summary["manifest"] = str(manifest_path)
    summary["materialized"] = len(manifest_rows)
    summary["split_totals_actual"] = {
        split: sum(1 for row in manifest_rows if row["split"] == split)
        for split in ratios
    }
    summary["class_counts_actual"] = {
        class_name: dict(
            Counter(row["split"] for row in manifest_rows if row["class_name"] == class_name)
        )
        for class_name in class_names
    }
    summary["elapsed_seconds"] = round(time.time() - started, 2)

    summary_path = processed_root / "summary.json"
    summary_path.write_text(
        json.dumps(to_builtin(summary), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    log(f"[{name}] wrote {len(manifest_rows):,} images to {processed_root}")
    log(f"[{name}] manifest: {manifest_path}")
    log(f"[{name}] done in {summary['elapsed_seconds']:.1f}s")
    return to_builtin(summary)


def load_manifest(processed_root: str | Path) -> list[dict[str, str]]:
    """Read a preparation manifest as a list of string dictionaries."""
    path = Path(processed_root) / "manifest.csv"
    if not path.exists():
        raise FileNotFoundError(f"Manifest not found: {path}")
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def manifest_summary(processed_root: str | Path) -> dict[str, Any]:
    """Summarize class/split counts from a manifest."""
    rows = load_manifest(processed_root)
    counts: dict[str, Counter] = {}
    for row in rows:
        counts.setdefault(row["class_name"], Counter())[row["split"]] += 1
    return {
        "total": len(rows),
        "counts": {name: dict(counter) for name, counter in counts.items()},
        "path": str(Path(processed_root) / "manifest.csv"),
        "exists": True,
    }


def project_relative(path: str | Path) -> str:
    """Render a path relative to the project root when possible."""
    path = Path(path).resolve()
    try:
        return str(path.relative_to(PROJECT_ROOT)).replace("\\", "/")
    except ValueError:
        return str(path).replace("\\", "/")
