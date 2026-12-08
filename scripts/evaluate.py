"""Evaluate a saved checkpoint (test/val split).

Examples
--------
python -m scripts.evaluate --checkpoint outputs/runs/ovarian5/ova_ghostnet_ovarian5/seed42/checkpoints/best.pt
python -m scripts.evaluate --checkpoint <path> --split val --output-dir outputs/reports/quick_check
"""

from __future__ import annotations

import argparse
import sys

from ovaghostnet.engine.metrics import format_metrics
from ovaghostnet.engine.runner import evaluate_checkpoint


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True, help="Path to best.pt/last.pt.")
    parser.add_argument("--split", default="test", choices=["test", "val"])
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Artifact directory (default: <run_dir>/eval/<split>).",
    )
    parser.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Override config values stored in the checkpoint (e.g. data.num_workers=0).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    metrics = evaluate_checkpoint(
        args.checkpoint,
        split=args.split,
        output_dir=args.output_dir,
        config_overrides=args.set,
    )
    print("\n" + "=" * 78)
    print(f"Checkpoint: {args.checkpoint} | split: {args.split}")
    print(format_metrics(metrics))
    print("=" * 78)
    return 0


if __name__ == "__main__":
    sys.exit(main())
