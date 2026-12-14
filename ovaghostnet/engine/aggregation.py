"""Collect and aggregate experiment results across seeds and variants."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from ..utils.reporting import frame_to_markdown
from .metrics import HISTORY_METRIC_KEYS

DEFAULT_SUMMARY_METRICS = (
    "accuracy",
    "balanced_accuracy",
    "macro_f1",
    "weighted_f1",
    "roc_auc_macro",
    "pr_auc_macro",
    "cohen_kappa",
    "mcc",
    "ece",
)


def _group_from_run_name(run_name: str) -> str:
    parts = Path(run_name).parts
    if len(parts) > 1 and re.fullmatch(r"seed\d+", parts[-1]):
        return "/".join(parts[:-1])
    if len(parts) == 1 and re.fullmatch(r"seed\d+", parts[-1]):
        return run_name
    return "/".join(parts[:-1]) if len(parts) > 1 else run_name


def collect_runs(runs_root: str | Path) -> list[dict[str, Any]]:
    """Read every ``metrics.json`` under ``runs_root`` into flat rows."""
    runs_root = Path(runs_root)
    rows: list[dict[str, Any]] = []
    for metrics_path in sorted(runs_root.rglob("metrics.json")):
        try:
            payload = json.loads(metrics_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        run = payload.get("run", {})
        split_metrics = payload.get("metrics", {})
        metrics = split_metrics.get("test") or split_metrics.get("val") or {}
        if not metrics:
            continue
        model_config = run.get("model_config") or {}
        row: dict[str, Any] = {
            "run_dir": str(metrics_path.parent),
            "run_name": run.get("run_name", ""),
            "group": _group_from_run_name(str(run.get("run_name", ""))),
            "dataset": run.get("dataset", ""),
            "model": run.get("model", ""),
            "seed": run.get("seed"),
            "parameters": run.get("parameters"),
            "split": "test" if "test" in split_metrics else "val",
            # Architecture fields keep the efficiency/trade-off merge unambiguous
            # when several variants share the same model name.
            "input_size": run.get("input_size"),
            "width_mult": model_config.get("width_mult", 1.0),
            "use_cslf": model_config.get("use_cslf"),
            "cslf_dim": model_config.get("cslf_dim"),
            "cslf_weighting": model_config.get("cslf_weighting"),
            "cslf_align": model_config.get("cslf_align"),
        }
        for key in HISTORY_METRIC_KEYS:
            row[key] = metrics.get(key, np.nan)
        rows.append(row)
    return rows


def summarize_runs(
    rows: Sequence[Mapping[str, Any]],
    metrics: Iterable[str] = DEFAULT_SUMMARY_METRICS,
) -> pd.DataFrame:
    """Mean/std across seeds for each (group, model)."""
    if not rows:
        return pd.DataFrame()
    frame = pd.DataFrame(rows)
    metrics = [metric for metric in metrics if metric in frame.columns]
    aggregations: dict[str, list[str]] = {
        metric: ["mean", "std", "count"] for metric in metrics
    }
    # Keep one representative architecture per (group, model) so the aggregate
    # table can be joined to an efficiency table without a many-to-many merge.
    for column in ("parameters", "input_size", "width_mult", "cslf_dim"):
        if column in frame.columns:
            aggregations[column] = ["max"]
    for column in ("use_cslf", "cslf_weighting", "cslf_align"):
        if column in frame.columns:
            aggregations[column] = ["max"]
    grouped = frame.groupby(["group", "model"], dropna=False).agg(aggregations)
    grouped.columns = [
        f"{column}_{stat}" if stat != "count" else f"{column}_n"
        for column, stat in grouped.columns
    ]
    grouped["seeds"] = frame.groupby(["group", "model"], dropna=False)["seed"].apply(
        lambda values: ",".join(str(value) for value in sorted(set(values)) if value is not None)
    )
    grouped = grouped.reset_index()
    for metric in metrics:
        grouped[f"{metric}_std"] = grouped[f"{metric}_std"].fillna(0.0)
    return grouped


def format_mean_std(
    row: Mapping[str, Any], metric: str, digits: int = 4, ascii_only: bool = False
) -> str:
    mean = row.get(f"{metric}_mean", float("nan"))
    std = row.get(f"{metric}_std", float("nan"))
    if mean is None or not np.isfinite(mean):
        return "-"
    if std is None or not np.isfinite(std):
        std = 0.0
    separator = " +/- " if ascii_only else " ± "
    return f"{mean:.{digits}f}{separator}{std:.{digits}f}"


def write_aggregate_tables(
    summary: pd.DataFrame,
    out_dir: str | Path,
    stem: str,
    metrics: Iterable[str] = DEFAULT_SUMMARY_METRICS,
) -> dict[str, Path]:
    """Write CSV, Markdown, and LaTeX versions of an aggregate table."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics = [metric for metric in metrics if f"{metric}_mean" in summary.columns]
    paths: dict[str, Path] = {}

    csv_path = out_dir / f"{stem}.csv"
    summary.to_csv(csv_path, index=False, encoding="utf-8")
    paths["csv"] = csv_path

    display = pd.DataFrame(
        {
            "group": summary["group"],
            "model": summary["model"],
            "seeds": summary.get("seeds", ""),
        }
    )
    for metric in metrics:
        display[metric] = [
            format_mean_std(row, metric) for _, row in summary.iterrows()
        ]
    markdown_path = out_dir / f"{stem}.md"
    markdown_path.write_text(frame_to_markdown(display), encoding="utf-8")
    paths["markdown"] = markdown_path

    latex_columns = ["group", "model", "seeds"] + list(metrics)
    latex_frame = display[latex_columns].copy()
    latex_frame.columns = [
        column.replace("_", r"\_") for column in latex_frame.columns
    ]
    latex_path = out_dir / f"{stem}.tex"
    latex_path.write_text(
        latex_frame.to_latex(index=False, escape=False), encoding="utf-8"
    )
    paths["latex"] = latex_path
    return paths
