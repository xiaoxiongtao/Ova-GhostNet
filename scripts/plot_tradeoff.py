"""Plot a performance-complexity trade-off from efficiency + aggregate tables.

Example
-------
python -m scripts.plot_tradeoff \
    --efficiency outputs/tables/efficiency_ovarian5.csv \
    --metrics outputs/tables/aggregate_ovarian5.csv
"""

from __future__ import annotations

import argparse
import sys

import pandas as pd

from ovaghostnet.utils.config import resolve_path
from ovaghostnet.viz import plots


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--efficiency", required=True, help="CSV from benchmark_efficiency.")
    parser.add_argument("--metrics", required=True, help="Aggregate CSV from aggregate_results.")
    parser.add_argument("--output", default="outputs/figures/tradeoff.png")
    parser.add_argument("--x", default="parameters_m", help="Efficiency column for x-axis.")
    parser.add_argument("--y", default="macro_f1_mean", help="Metric column for y-axis.")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--label-column", default="group")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    efficiency = pd.read_csv(resolve_path(args.efficiency))
    metrics = pd.read_csv(resolve_path(args.metrics))

    efficiency = efficiency[
        (efficiency["device"] == args.device) & (efficiency["batch_size"] == args.batch_size)
    ]
    if efficiency.empty:
        print(f"No efficiency rows for device={args.device}, batch={args.batch_size}.", file=sys.stderr)
        return 1
    if args.y not in metrics.columns:
        print(f"Metric column '{args.y}' not in {args.metrics}.", file=sys.stderr)
        return 1

    merged = metrics.merge(
        efficiency[["model", args.x]], on="model", how="inner"
    ).dropna(subset=[args.x, args.y])
    if merged.empty:
        print("No overlapping model names between efficiency and metrics tables.", file=sys.stderr)
        return 1

    output = plots.plot_tradeoff(
        merged,
        x_column=args.x,
        y_column=args.y,
        out_path=resolve_path(args.output),
        label_column=args.label_column,
        x_label=args.x.replace("_", " ").title(),
        y_label=args.y.replace("_", " ").replace("mean", "").strip().title(),
    )
    print(merged[["model", args.label_column, args.x, args.y]].to_markdown(index=False))
    print(f"\nSaved: {output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
