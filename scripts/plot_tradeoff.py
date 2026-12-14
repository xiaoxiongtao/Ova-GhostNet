"""Plot a performance-complexity trade-off from efficiency + aggregate tables.

The aggregate table contains one row per experiment group (which may contain
several seeds), while the efficiency table contains one row per measured model
configuration.  A model name is *not* a unique key -- every Lite variant is
called ``ova_ghostnet`` -- so the two tables are joined on the architecture
fields (parameters, input size, width, CSLF dimension/weighting/alignment).

Example
-------
python -m scripts.plot_tradeoff \\
    --efficiency outputs/tables/efficiency_ovarian5.csv \\
    --metrics outputs/tables/aggregate_ovarian5.csv
"""

from __future__ import annotations

import argparse
import sys
from typing import Any

import pandas as pd

from ovaghostnet.utils.config import resolve_path
from ovaghostnet.utils.reporting import frame_to_markdown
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
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Fail instead of keeping the first row when architecture keys collide.",
    )
    return parser.parse_args()


def _is_missing(value: Any) -> bool:
    if value is None:
        return True
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def _as_float(value: Any, default: float) -> float:
    if _is_missing(value):
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _as_int(value: Any, default: int) -> int:
    if _is_missing(value):
        return default
    try:
        return int(round(float(value)))
    except (TypeError, ValueError):
        return default


def _as_text(value: Any, default: str = "-") -> str:
    if _is_missing(value):
        return default
    return str(value)


def _as_bool(value: Any, default: bool) -> bool:
    if _is_missing(value):
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"true", "1", "yes", "y"}
    try:
        return bool(value)
    except (TypeError, ValueError):
        return default


def _architecture_key(
    frame: pd.DataFrame,
    *,
    model_col: str,
    parameters_col: str,
    input_size_col: str,
    width_col: str,
    use_cslf_col: str,
    cslf_dim_col: str,
    weight_col: str,
    align_col: str,
) -> pd.Series:
    """Build a stable key from the model name and its actual architecture.

    CSLF fields are ignored for non-``ova_ghostnet`` models.  This also makes
    old baseline runs join correctly when their saved config still contains
    stale CSLF keys.
    """
    keys: list[str] = []
    for _, row in frame.iterrows():
        model = _as_text(row.get(model_col), "").strip().lower()
        parameters = _as_int(row.get(parameters_col), -1)
        input_size = _as_int(row.get(input_size_col), -1)
        width = _as_float(row.get(width_col), 1.0)
        cslf_active = model == "ova_ghostnet" and _as_bool(
            row.get(use_cslf_col), True
        )
        if cslf_active:
            cslf_part = "|".join(
                [
                    str(_as_int(row.get(cslf_dim_col), -1)),
                    _as_text(row.get(weight_col), "-"),
                    _as_text(row.get(align_col), "-"),
                ]
            )
        else:
            cslf_part = "-|-|-"
        keys.append(
            f"{model}|{parameters}|{input_size}|{width:.4f}|{int(cslf_active)}|{cslf_part}"
        )
    return pd.Series(keys, index=frame.index, dtype="object")


def _deduplicate(frame: pd.DataFrame, side: str, strict: bool) -> pd.DataFrame:
    duplicated = frame["_key"].duplicated(keep=False)
    if not duplicated.any():
        return frame
    keys = sorted(frame.loc[duplicated, "_key"].unique())
    message = f"{side}: duplicate architecture keys ({len(keys)}): {', '.join(keys[:5])}"
    if strict:
        raise SystemExit(message + ". Fix the inputs or rerun without --strict.")
    print(message + "; keeping the first row for each key.", file=sys.stderr)
    return frame.drop_duplicates("_key", keep="first")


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
    if args.x not in efficiency.columns:
        print(f"Efficiency column '{args.x}' not in {args.efficiency}.", file=sys.stderr)
        return 1

    efficiency_columns = {
        "model_col": "model",
        "parameters_col": "parameters",
        "input_size_col": "input_size",
        "width_col": "width_mult",
        "use_cslf_col": "use_cslf",
        "cslf_dim_col": "cslf_dim",
        "weight_col": "cslf_weighting",
        "align_col": "cslf_align",
    }
    metrics_columns = {
        "model_col": "model",
        "parameters_col": "parameters_max",
        "input_size_col": "input_size_max",
        "width_col": "width_mult_max",
        "use_cslf_col": "use_cslf_max",
        "cslf_dim_col": "cslf_dim_max",
        "weight_col": "cslf_weighting_max",
        "align_col": "cslf_align_max",
    }

    has_efficiency_arch = all(
        column in efficiency.columns for column in efficiency_columns.values()
    )
    has_metrics_arch = all(
        column in metrics.columns for column in metrics_columns.values()
    )

    if has_efficiency_arch and has_metrics_arch:
        efficiency = efficiency.assign(
            _key=_architecture_key(efficiency, **efficiency_columns)
        )
        metrics = metrics.assign(_key=_architecture_key(metrics, **metrics_columns))
    else:
        # Older aggregate CSVs do not carry architecture fields.  Only allow a
        # model-name merge when that name is unique on both sides; otherwise a
        # many-to-many join silently produces a wrong figure.
        if efficiency["model"].duplicated().any() or metrics["model"].duplicated().any():
            print(
                "ERROR: the inputs do not carry architecture columns and model "
                "names are not unique. Regenerate the aggregate table with the "
                "current scripts.aggregate_results, or benchmark one variant per "
                "efficiency CSV.",
                file=sys.stderr,
            )
            return 1
        print(
            "WARNING: joining on 'model' only (old CSV without architecture columns).",
            file=sys.stderr,
        )
        efficiency = efficiency.assign(_key=efficiency["model"].astype(str))
        metrics = metrics.assign(_key=metrics["model"].astype(str))

    efficiency = _deduplicate(efficiency, "efficiency", args.strict)
    metrics = _deduplicate(metrics, "metrics", args.strict)

    unmatched_metrics = sorted(set(metrics["_key"]) - set(efficiency["_key"]))
    unmatched_efficiency = sorted(set(efficiency["_key"]) - set(metrics["_key"]))
    if unmatched_metrics:
        print(
            "No efficiency row for: " + ", ".join(unmatched_metrics[:8]),
            file=sys.stderr,
        )
    if unmatched_efficiency:
        print(
            "No metrics row for: " + ", ".join(unmatched_efficiency[:8]),
            file=sys.stderr,
        )

    merged = metrics.merge(
        efficiency, on="_key", how="inner", suffixes=("", "_eff")
    ).dropna(subset=[args.x, args.y])
    if merged.empty:
        print(
            "No matching architecture between efficiency and metrics tables. "
            "Make sure every metric variant was benchmarked with the same "
            "width/input/CSLF settings.",
            file=sys.stderr,
        )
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
    display_columns = ["model", args.label_column, args.x, args.y]
    print(frame_to_markdown(merged[display_columns]))
    print(f"\nSaved: {output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
