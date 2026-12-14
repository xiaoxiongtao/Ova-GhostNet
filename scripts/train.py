"""Train one model on one dataset.

Examples
--------
python -m scripts.train --config configs/experiments/ova_ghostnet_ovarian5.yaml
python -m scripts.train --config configs/experiments/ova_ghostnet_pcos.yaml --seed 43
python -m scripts.train --config configs/experiments/ova_ghostnet_ovarian5.yaml \
    --set model.cslf_dim=16 --run-name ablations/cslf_dim16/seed42
"""

from __future__ import annotations

import argparse
import sys

from ovaghostnet.engine.metrics import format_metrics
from ovaghostnet.engine.runner import run_training_job
from ovaghostnet.utils.config import load_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, help="Experiment YAML under configs/experiments/.")
    parser.add_argument("--dataset", default=None, help="Override the experiment's dataset.")
    parser.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Override any config value, e.g. --set train.epochs=10. Repeatable.",
    )
    parser.add_argument("--seed", type=int, default=None, help="Override the seed.")
    parser.add_argument(
        "--run-name",
        default=None,
        help="Run name relative to outputs/runs/<dataset>/ (default: <experiment>/seed<seed>).",
    )
    parser.add_argument(
        "--resume",
        nargs="?",
        const="auto",
        default=None,
        help="Resume from a checkpoint path (default: last.pt in the run directory).",
    )
    parser.add_argument("--overwrite", action="store_true", help="Replace an existing run directory.")
    parser.add_argument(
        "--splits",
        nargs="+",
        choices=["val", "test"],
        default=None,
        help="Splits to evaluate after training (default from config).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = load_config(args.config, dataset=args.dataset, overrides=args.set)
    summary = run_training_job(
        config,
        run_name=args.run_name,
        seed=args.seed,
        resume=args.resume,
        overwrite=args.overwrite,
        evaluate_splits=args.splits,
    )

    print("\n" + "=" * 78)
    print(f"Run: {summary['run']['run_name']}")
    print(f"Parameters: {summary['run']['parameters']:,}")
    print(f"Best epoch: {summary['best']['epoch']} ({summary['best']['monitor']}"
          f"={summary['best']['value']:.4f})")
    for split, metrics in summary["metrics"].items():
        print(f"\n[{split}]")
        print(format_metrics(metrics))
    print("=" * 78)
    return 0


if __name__ == "__main__":
    sys.exit(main())
