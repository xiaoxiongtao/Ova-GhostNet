"""Prepare leakage-safe train/val/test folders from raw datasets.

Examples
--------
python -m scripts.prepare_dataset --dataset all
python -m scripts.prepare_dataset --dataset ovarian5 --dry-run
python -m scripts.prepare_dataset --dataset pcos --overwrite --copy-mode hardlink
"""

from __future__ import annotations

import argparse
import sys

from ovaghostnet.data.prepare import prepare_dataset
from ovaghostnet.utils.config import CONFIG_ROOT, load_yaml
from ovaghostnet.utils.logging import setup_logger


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--dataset",
        default="all",
        choices=["all", "pcos", "ovarian5"],
        help="Dataset config to prepare (default: all).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Split seed.")
    parser.add_argument(
        "--phash-threshold",
        type=int,
        default=None,
        help="Hamming threshold for near-duplicate clustering (default from config).",
    )
    parser.add_argument(
        "--copy-mode",
        default="copy",
        choices=["copy", "hardlink", "symlink"],
        help="How to materialize processed images.",
    )
    parser.add_argument("--overwrite", action="store_true", help="Rebuild existing processed folders.")
    parser.add_argument("--dry-run", action="store_true", help="Scan and split without writing files.")
    parser.add_argument("--no-progress", action="store_true", help="Disable tqdm progress bars.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    logger = setup_logger("prepare_dataset")
    names = ["pcos", "ovarian5"] if args.dataset == "all" else [args.dataset]

    summaries = []
    for name in names:
        dataset_cfg = load_yaml(CONFIG_ROOT / "datasets" / f"{name}.yaml")
        try:
            summary = prepare_dataset(
                dataset_cfg,
                seed=args.seed,
                phash_threshold=args.phash_threshold,
                copy_mode=args.copy_mode,
                overwrite=args.overwrite,
                dry_run=args.dry_run,
                show_progress=not args.no_progress,
                logger=logger.info,
            )
        except FileExistsError as error:
            logger.warning("[%s] skipped: %s", name, error)
            continue
        summaries.append(summary)
        logger.info(
            "[%s] totals: %s | exact dupes: %s | near-dup pairs: %s | clusters: %s",
            name,
            summary.get("split_totals") or summary.get("split_totals_actual"),
            summary.get("exact_duplicates_removed"),
            summary.get("near_duplicate_pairs"),
            summary.get("cluster_stats", {}).get("clusters"),
        )

    if args.dry_run:
        logger.info("Dry run complete for %d dataset(s).", len(summaries))
    else:
        logger.info("Preparation complete for %d dataset(s).", len(summaries))
    return 0


if __name__ == "__main__":
    sys.exit(main())
