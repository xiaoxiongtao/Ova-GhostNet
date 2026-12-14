"""Aggregate completed runs (mean ± std over seeds) into CSV/Markdown/LaTeX.

Example
-------
python -m scripts.aggregate_results --dataset ovarian5
python -m scripts.aggregate_results --dataset pcos --prefix baseline_pcos
"""

from __future__ import annotations

import argparse
import sys

from ovaghostnet.engine.aggregation import (
    DEFAULT_SUMMARY_METRICS,
    collect_runs,
    format_mean_std,
    summarize_runs,
    write_aggregate_tables,
)
from ovaghostnet.utils.config import resolve_path
from ovaghostnet.utils.reporting import frame_to_markdown
from ovaghostnet.viz import plots


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True, help="Dataset name (pcos / ovarian5).")
    parser.add_argument(
        "--runs-root",
        default=None,
        help="Override the runs root (default: outputs/runs/<dataset>).",
    )
    parser.add_argument(
        "--metrics",
        nargs="+",
        default=list(DEFAULT_SUMMARY_METRICS),
        help="Metrics to aggregate.",
    )
    parser.add_argument("--out-dir", default="outputs/tables", help="Table directory.")
    parser.add_argument("--prefix", default=None, help="Output filename stem.")
    parser.add_argument(
        "--plot-metric",
        default="macro_f1",
        help="Metric to plot as a bar chart (empty string disables).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    runs_root = (
        resolve_path(args.runs_root)
        if args.runs_root
        else resolve_path("outputs/runs") / args.dataset
    )
    rows = collect_runs(runs_root)
    if not rows:
        print(f"No metrics.json found under {runs_root}", file=sys.stderr)
        return 1

    summary = summarize_runs(rows, args.metrics)
    prefix = args.prefix or f"aggregate_{args.dataset}"
    paths = write_aggregate_tables(summary, args.out_dir, prefix, args.metrics)

    display = summary[["group", "model", "seeds"]].copy()
    for metric in args.metrics:
        if f"{metric}_mean" in summary.columns:
            display[metric] = [
                format_mean_std(row, metric, ascii_only=True)
                for _, row in summary.iterrows()
            ]
    print(frame_to_markdown(display))

    if args.plot_metric:
        plots.plot_metric_comparison(
            summary,
            args.plot_metric,
            resolve_path("outputs/figures") / f"{prefix}_{args.plot_metric}.png",
            title=f"{args.plot_metric} ({args.dataset})",
        )
    print("\nWrote:")
    for kind, path in paths.items():
        print(f"  {kind:8}: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
