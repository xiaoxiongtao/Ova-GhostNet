"""Report raw dataset statistics: counts, resolutions, blur, duplicates.

Example
-------
python -m scripts.analyze_dataset --dataset all
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy.ndimage import laplace
from tqdm import tqdm

from ovaghostnet.data.dedup import list_class_files, md5_file
from ovaghostnet.data.paths import resolve_dataset_path
from ovaghostnet.utils.config import CONFIG_ROOT, load_yaml, resolve_path
from ovaghostnet.utils.logging import setup_logger
from ovaghostnet.viz.plots import GRID, INK, PALETTE, set_style

CRITICAL = "#dc3c3d"


def blur_score(image: Image.Image) -> float:
    grayscale = np.asarray(image.convert("L"), dtype=np.float32)
    return float(laplace(grayscale).var())


def scan_raw(raw_root: Path, class_names: list[str], logger) -> list[dict]:
    files = list_class_files(raw_root, class_names)
    rows: list[dict] = []
    progress = tqdm(total=sum(len(v) for v in files.values()), desc="Scanning", unit="img", ascii=True)
    for class_name in class_names:
        for path in files[class_name]:
            try:
                with Image.open(path) as image:
                    width, height = image.size
                    score = blur_score(image)
                rows.append(
                    {
                        "class": class_name,
                        "width": width,
                        "height": height,
                        "resolution": f"{width}x{height}",
                        "format": path.suffix.lower().lstrip("."),
                        "size_kb": path.stat().st_size / 1024.0,
                        "blur": score,
                        "md5": md5_file(path),
                    }
                )
            except Exception as error:
                logger.warning("Skipping unreadable file %s: %r", path, error)
            finally:
                progress.update(1)
    progress.close()
    return rows


def _style_axes(axis) -> None:
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.grid(True, color=GRID)


def plot_overview(rows: list[dict], display_names: dict[str, str], out_path: Path) -> None:
    set_style()
    classes = [name for name in display_names if any(row["class"] == name for row in rows)]
    counts = [sum(1 for row in rows if row["class"] == name) for name in classes]
    resolutions = Counter(row["resolution"] for row in rows).most_common(10)
    blur_values = np.asarray([row["blur"] for row in rows], dtype=float)

    figure, axes = plt.subplots(1, 3, figsize=(15.5, 4.2))

    axes[0].bar(
        [display_names[name] for name in classes],
        counts,
        color=PALETTE[0],
        width=0.62,
    )
    axes[0].set_title("Class balance")
    axes[0].set_ylabel("Images")
    for index, value in enumerate(counts):
        axes[0].text(index, value, f"{value:,}", ha="center", va="bottom", fontsize=8, color=INK)
    axes[0].tick_params(axis="x", rotation=20)
    _style_axes(axes[0])

    labels = [resolution for resolution, _ in resolutions]
    values = [count for _, count in resolutions]
    axes[1].barh(labels[::-1], values[::-1], color=PALETTE[0], height=0.62)
    axes[1].set_title("Top 10 resolutions")
    axes[1].set_xlabel("Images")
    _style_axes(axes[1])

    axes[2].hist(blur_values, bins=50, color=PALETTE[0], alpha=0.9)
    axes[2].axvline(100, color=CRITICAL, linestyle="--", linewidth=1.4, label="Blur threshold (100)")
    axes[2].set_title("Laplacian variance (sharpness)")
    axes[2].set_xlabel("Variance")
    axes[2].set_ylabel("Images")
    axes[2].legend(loc="upper right")
    _style_axes(axes[2])

    figure.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(out_path)
    plt.close(figure)


def analyze(name: str, logger, output_root: Path) -> dict:
    dataset_cfg = load_yaml(CONFIG_ROOT / "datasets" / f"{name}.yaml")
    class_names = list(dataset_cfg["class_names"])
    display_names = dataset_cfg.get("display_names") or {c: c for c in class_names}
    raw_root = resolve_dataset_path(dataset_cfg["raw_root"])
    if not raw_root.is_dir():
        raise FileNotFoundError(f"Raw dataset not found: {raw_root}")

    logger.info("[%s] scanning %s", name, raw_root)
    rows = scan_raw(raw_root, class_names, logger)
    md5_groups: dict[str, list[str]] = defaultdict(list)
    for row in rows:
        md5_groups[row["md5"]].append(row["class"])
    duplicate_groups = {key: value for key, value in md5_groups.items() if len(value) > 1}

    stats = {
        "dataset": name,
        "raw_root": str(raw_root),
        "total_images": len(rows),
        "class_counts": {
            display_names.get(class_name, class_name): sum(
                1 for row in rows if row["class"] == class_name
            )
            for class_name in class_names
        },
        "duplicate_md5_groups": len(duplicate_groups),
        "duplicate_md5_images": sum(len(value) for value in duplicate_groups.values()),
        "cross_class_duplicate_groups": sum(
            1 for value in duplicate_groups.values() if len(set(value)) > 1
        ),
        "blur_below_100": int(sum(1 for row in rows if row["blur"] < 100)),
        "blur_median": float(np.median([row["blur"] for row in rows])),
        "resolution_top10": Counter(row["resolution"] for row in rows).most_common(10),
        "size_mb_total": round(sum(row["size_kb"] for row in rows) / 1024.0, 1),
    }

    processed_summary = resolve_dataset_path(dataset_cfg["processed_root"]) / "summary.json"
    if processed_summary.exists():
        try:
            prepared = json.loads(processed_summary.read_text(encoding="utf-8"))
            stats["prepared"] = {
                "split_totals": prepared.get("split_totals_actual"),
                "exact_duplicates_removed": prepared.get("exact_duplicates_removed"),
                "near_duplicate_pairs": prepared.get("near_duplicate_pairs"),
                "cluster_stats": prepared.get("cluster_stats"),
                "same_class_split_leakage": prepared.get("split_leakage", {}).get(
                    "same_class_count"
                ),
            }
        except json.JSONDecodeError:
            logger.warning("[%s] could not parse %s", name, processed_summary)

    output_dir = output_root / name
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "dataset_stats.json").write_text(
        json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    plot_overview(rows, display_names, output_dir / "dataset_overview.png")
    logger.info("[%s] %s", name, json.dumps(stats, ensure_ascii=False, indent=2))
    return stats


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", default="all", choices=["all", "pcos", "ovarian5"])
    parser.add_argument(
        "--output-dir",
        default="outputs/figures/dataset_analysis",
        help="Where to write figures and JSON.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    logger = setup_logger("analyze_dataset")
    output_root = resolve_path(args.output_dir)
    names = ["pcos", "ovarian5"] if args.dataset == "all" else [args.dataset]
    for name in names:
        analyze(name, logger, output_root)
    return 0


if __name__ == "__main__":
    sys.exit(main())
