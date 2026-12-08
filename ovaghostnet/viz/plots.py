"""Publication-oriented plots for training, evaluation, and ablations.

The categorical palette is the validated colorblind-safe sequence used across
the project (adjacent-pair CVD separation passes; legends and direct labels
carry identity so color is never the only channel). Static figures are saved at
300 dpi with recessive grids and thin marks.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PALETTE = [
    "#257de0",  # blue
    "#f47230",  # orange
    "#00b894",  # aqua
    "#f2a600",  # yellow
    "#ee7fac",  # magenta
    "#008a17",  # green
    "#6a4ce2",  # violet
    "#ec4647",  # red
]
INK = "#191919"
MUTED = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
NEUTRAL = "#9c9c9c"


def set_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": AXIS,
            "axes.labelcolor": INK,
            "axes.titlecolor": INK,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.frameon": False,
            "legend.fontsize": 8.5,
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "lines.linewidth": 2.0,
            "lines.markersize": 4.5,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "figure.dpi": 150,
        }
    )


set_style()


def _save(fig: plt.Figure, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


def history_frame(history: Iterable[Mapping[str, Any]] | pd.DataFrame) -> pd.DataFrame:
    if isinstance(history, pd.DataFrame):
        return history.copy()
    return pd.DataFrame(list(history))


def plot_training_curves(
    history: Iterable[Mapping[str, Any]] | pd.DataFrame,
    out_path: str | Path,
    metrics: Sequence[str] = ("loss", "accuracy", "macro_f1"),
    title: str | None = None,
) -> Path | None:
    """Train/validation curves, one panel per metric (no dual axes)."""
    frame = history_frame(history)
    available = [
        metric
        for metric in metrics
        if f"train_{metric}" in frame.columns and f"val_{metric}" in frame.columns
    ]
    if frame.empty or not available:
        return None
    epochs = frame["epoch"] if "epoch" in frame.columns else np.arange(1, len(frame) + 1)

    fig, axes = plt.subplots(1, len(available), figsize=(4.4 * len(available), 3.6))
    if len(available) == 1:
        axes = [axes]
    for axis, metric in zip(axes, available):
        axis.plot(epochs, frame[f"train_{metric}"], color=PALETTE[0], label="Train")
        axis.plot(epochs, frame[f"val_{metric}"], color=PALETTE[1], label="Validation")
        axis.set_xlabel("Epoch")
        axis.set_ylabel(metric.replace("_", " ").title())
        axis.set_title(metric.replace("_", " ").title())
        axis.legend(loc="best")
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
    if title:
        fig.suptitle(title, fontsize=12)
        fig.tight_layout(rect=(0, 0, 1, 0.95))
    else:
        fig.tight_layout()
    return _save(fig, out_path)


def plot_branch_weights(
    history: Iterable[Mapping[str, Any]] | pd.DataFrame,
    out_path: str | Path,
) -> Path | None:
    """Plot AR-Ghost branch weights / CSLF fusion weights over epochs."""
    frame = history_frame(history)
    if frame.empty or "epoch" not in frame.columns:
        return None

    alpha_columns = [column for column in frame.columns if "_alpha" in column]
    beta_columns = [
        column for column in frame.columns if column.startswith("cslf_") and "beta" in column
    ]
    groups: dict[str, list[str]] = {}
    for column in alpha_columns:
        prefix = column.rsplit("_alpha", 1)[0]
        groups.setdefault(prefix, []).append(column)
    if beta_columns:
        groups["cslf_fusion"] = beta_columns
    if not groups:
        return None

    fig, axes = plt.subplots(
        len(groups), 1, figsize=(6.4, 2.6 * len(groups)), squeeze=False
    )
    for axis, (prefix, columns) in zip(axes[:, 0], groups.items()):
        for index, column in enumerate(sorted(columns)):
            axis.plot(
                frame["epoch"],
                frame[column],
                color=PALETTE[index % len(PALETTE)],
                marker="o",
                markevery=max(1, len(frame) // 10),
                label=column.replace(prefix + "_", "").replace("_", " "),
            )
        axis.set_xlabel("Epoch")
        axis.set_ylabel("Weight")
        axis.set_title(prefix.replace("_", " "))
        axis.set_ylim(0, 1)
        axis.legend(loc="best", ncol=min(len(columns), 4))
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
    fig.tight_layout()
    return _save(fig, out_path)


def plot_confusion_matrix(
    matrix: Sequence[Sequence[int]] | np.ndarray,
    class_names: Sequence[str],
    out_path: str | Path,
    normalize: bool = False,
    title: str = "Confusion matrix",
) -> Path:
    values = np.asarray(matrix, dtype=np.float64)
    if normalize:
        row_sums = values.sum(axis=1, keepdims=True)
        values = np.divide(values, row_sums, out=np.zeros_like(values), where=row_sums > 0)

    fig, axis = plt.subplots(figsize=(1.1 * len(class_names) + 3.0, 1.0 * len(class_names) + 2.6))
    image = axis.imshow(values, cmap="Blues", aspect="equal")
    colorbar = fig.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    colorbar.ax.tick_params(labelsize=8)

    axis.set_xticks(np.arange(len(class_names)))
    axis.set_yticks(np.arange(len(class_names)))
    axis.set_xticklabels(class_names, rotation=35, ha="right")
    axis.set_yticklabels(class_names)
    axis.set_xlabel("Predicted label")
    axis.set_ylabel("True label")
    axis.set_title(title)

    threshold = values.max() * 0.55 if values.size else 0.0
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            value = values[i, j]
            text = f"{value:.2f}" if normalize else f"{int(value)}"
            axis.text(
                j,
                i,
                text,
                ha="center",
                va="center",
                fontsize=9,
                color="white" if value > threshold else INK,
            )

    axis.grid(False)
    fig.tight_layout()
    return _save(fig, out_path)


def plot_roc_curves(
    y_true: Sequence[int],
    y_prob: Sequence[Sequence[float]],
    class_names: Sequence[str],
    out_path: str | Path,
    title: str = "One-vs-rest ROC",
) -> Path | None:
    from sklearn.metrics import auc, roc_curve

    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    fig, axis = plt.subplots(figsize=(5.4, 4.6))
    plotted = 0
    for index, class_name in enumerate(class_names):
        binary_truth = (y_true == index).astype(int)
        if binary_truth.min() == binary_truth.max():
            continue
        fpr, tpr, _ = roc_curve(binary_truth, y_prob[:, index])
        score = auc(fpr, tpr)
        axis.plot(
            fpr,
            tpr,
            color=PALETTE[index % len(PALETTE)],
            label=f"{class_name} (AUC {score:.3f})",
        )
        plotted += 1
    if not plotted:
        plt.close(fig)
        return None
    axis.plot([0, 1], [0, 1], linestyle="--", color=NEUTRAL, linewidth=1.0)
    axis.set_xlabel("False positive rate")
    axis.set_ylabel("True positive rate")
    axis.set_title(title)
    axis.legend(loc="lower right")
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    fig.tight_layout()
    return _save(fig, out_path)


def plot_pr_curves(
    y_true: Sequence[int],
    y_prob: Sequence[Sequence[float]],
    class_names: Sequence[str],
    out_path: str | Path,
    title: str = "One-vs-rest precision-recall",
) -> Path | None:
    from sklearn.metrics import average_precision_score, precision_recall_curve

    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    fig, axis = plt.subplots(figsize=(5.4, 4.6))
    plotted = 0
    for index, class_name in enumerate(class_names):
        binary_truth = (y_true == index).astype(int)
        if binary_truth.min() == binary_truth.max():
            continue
        precision, recall, _ = precision_recall_curve(binary_truth, y_prob[:, index])
        score = average_precision_score(binary_truth, y_prob[:, index])
        axis.plot(
            recall,
            precision,
            color=PALETTE[index % len(PALETTE)],
            label=f"{class_name} (AP {score:.3f})",
        )
        if len(class_names) == 2 and index == 1:
            prevalence = binary_truth.mean()
            axis.axhline(
                prevalence,
                linestyle="--",
                color=NEUTRAL,
                linewidth=1.0,
                label=f"No-skill ({prevalence:.2f})",
            )
        plotted += 1
    if not plotted:
        plt.close(fig)
        return None
    axis.set_xlabel("Recall")
    axis.set_ylabel("Precision")
    axis.set_title(title)
    axis.legend(loc="best")
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    fig.tight_layout()
    return _save(fig, out_path)


def plot_class_metrics(
    metrics: Mapping[str, Any],
    out_path: str | Path,
    title: str = "Per-class scores",
) -> Path:
    class_names = list(metrics["per_class"].keys())
    precision = [metrics["per_class"][name]["precision"] for name in class_names]
    recall = [metrics["per_class"][name]["recall"] for name in class_names]
    f1 = [metrics["per_class"][name]["f1"] for name in class_names]

    x = np.arange(len(class_names))
    width = 0.26
    fig, axis = plt.subplots(figsize=(max(6.0, 1.15 * len(class_names) + 2.5), 4.0))
    for offset, values, label, color in zip(
        (-width, 0.0, width),
        (precision, recall, f1),
        ("Precision", "Recall", "F1"),
        (PALETTE[0], PALETTE[1], PALETTE[2]),
    ):
        axis.bar(x + offset, values, width * 0.92, label=label, color=color)
    axis.set_xticks(x)
    axis.set_xticklabels(class_names, rotation=25, ha="right")
    axis.set_ylim(0, 1.05)
    axis.set_ylabel("Score")
    axis.set_title(title)
    axis.legend(loc="upper right", ncol=3)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    fig.tight_layout()
    return _save(fig, out_path)


def plot_dataset_distribution(
    class_counts: Mapping[str, Mapping[str, int]],
    out_path: str | Path,
    title: str = "Dataset split distribution",
) -> Path:
    classes = list(class_counts.keys())
    splits = [split for split in ("train", "val", "test") if any(
        split in class_counts[name] for name in classes
    )]
    x = np.arange(len(classes))
    width = 0.8 / max(len(splits), 1)
    fig, axis = plt.subplots(figsize=(max(6.4, 1.1 * len(classes) + 2.5), 4.0))
    for index, split in enumerate(splits):
        values = [class_counts[name].get(split, 0) for name in classes]
        offset = (index - (len(splits) - 1) / 2) * width
        axis.bar(
            x + offset,
            values,
            width * 0.9,
            label=split.capitalize(),
            color=PALETTE[index % len(PALETTE)],
        )
    axis.set_xticks(x)
    axis.set_xticklabels(classes, rotation=25, ha="right")
    axis.set_ylabel("Images")
    axis.set_title(title)
    axis.legend(loc="upper right")
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    fig.tight_layout()
    return _save(fig, out_path)


def plot_metric_comparison(
    summary: pd.DataFrame,
    metric: str,
    out_path: str | Path,
    group_column: str = "group",
    model_column: str = "model",
    title: str | None = None,
) -> Path | None:
    """Horizontal mean±std bars for a summary table (one color per model)."""
    mean_column = f"{metric}_mean"
    std_column = f"{metric}_std"
    if summary.empty or mean_column not in summary.columns:
        return None

    frame = summary.sort_values(mean_column, ascending=True).reset_index(drop=True)
    models = list(dict.fromkeys(frame[model_column].astype(str)))
    colors = [PALETTE[models.index(str(model)) % len(PALETTE)] for model in frame[model_column]]

    fig, axis = plt.subplots(figsize=(6.8, max(3.0, 0.42 * len(frame) + 1.8)))
    positions = np.arange(len(frame))
    errors = frame[std_column].to_numpy(dtype=float) if std_column in frame else None
    axis.barh(
        positions,
        frame[mean_column],
        xerr=errors,
        color=colors,
        height=0.62,
        error_kw={"elinewidth": 1.0, "capsize": 2.5, "ecolor": MUTED},
    )
    axis.set_yticks(positions)
    axis.set_yticklabels(frame[group_column].astype(str))
    axis.set_xlabel(metric.replace("_", " ").upper())
    axis.set_title(title or f"{metric.replace('_', ' ').title()} by run")
    for position, value in zip(positions, frame[mean_column]):
        axis.text(
            value,
            position,
            f" {value:.3f}",
            va="center",
            ha="left",
            fontsize=8,
            color=INK,
        )
    axis.set_xlim(0, max(1.0, float(frame[mean_column].max()) * 1.15))
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    fig.tight_layout()
    return _save(fig, out_path)


def plot_tradeoff(
    frame: pd.DataFrame,
    x_column: str,
    y_column: str,
    out_path: str | Path,
    label_column: str = "label",
    x_label: str | None = None,
    y_label: str | None = None,
    title: str = "Performance-complexity trade-off",
) -> Path | None:
    """Single-series scatter with direct labels (identity is not color-coded)."""
    if frame.empty or x_column not in frame or y_column not in frame:
        return None
    fig, axis = plt.subplots(figsize=(6.2, 4.4))
    axis.scatter(
        frame[x_column],
        frame[y_column],
        s=28,
        color=PALETTE[0],
        edgecolor="white",
        linewidth=0.8,
        zorder=3,
    )
    for _, row in frame.iterrows():
        axis.annotate(
            str(row[label_column]),
            (row[x_column], row[y_column]),
            textcoords="offset points",
            xytext=(5, 4),
            fontsize=8,
            color=INK,
        )
    axis.set_xlabel(x_label or x_column.replace("_", " ").title())
    axis.set_ylabel(y_label or y_column.replace("_", " ").title())
    axis.set_title(title)
    axis.grid(True, color=GRID)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    fig.tight_layout()
    return _save(fig, out_path)
