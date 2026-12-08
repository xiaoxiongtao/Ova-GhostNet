"""Classification metrics for binary and multi-class experiments.

Every run stores a superset of metrics so that later analysis does not require
re-inference: accuracy, balanced accuracy, macro/weighted precision-recall-F1,
Cohen's kappa, MCC, log loss, ECE, macro one-vs-rest AUROC/AUPRC, per-class
scores, and the confusion matrix.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    log_loss,
    matthews_corrcoef,
    precision_recall_fscore_support,
    roc_auc_score,
)

HISTORY_METRIC_KEYS = (
    "accuracy",
    "balanced_accuracy",
    "macro_precision",
    "macro_recall",
    "macro_f1",
    "weighted_precision",
    "weighted_recall",
    "weighted_f1",
    "cohen_kappa",
    "mcc",
    "log_loss",
    "ece",
    "roc_auc_macro",
    "pr_auc_macro",
)

MONITOR_CHOICES = ("accuracy", "balanced_accuracy", "macro_f1", "roc_auc_macro", "loss")


def _as_float(value: Any) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return float("nan")
    return result if np.isfinite(result) else float("nan")


def _nanmean(values: Sequence[float]) -> float:
    array = np.asarray(values, dtype=np.float64)
    finite = array[np.isfinite(array)]
    return float(finite.mean()) if finite.size else float("nan")


def expected_calibration_error(
    y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 15
) -> float:
    """Top-label expected calibration error (ECE)."""
    confidences = y_prob.max(axis=1)
    predictions = y_prob.argmax(axis=1)
    correctness = (predictions == y_true).astype(np.float64)
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for index in range(n_bins):
        lower, upper = bin_edges[index], bin_edges[index + 1]
        if index == 0:
            mask = (confidences >= lower) & (confidences <= upper)
        else:
            mask = (confidences > lower) & (confidences <= upper)
        if not np.any(mask):
            continue
        fraction = mask.mean()
        gap = abs(correctness[mask].mean() - confidences[mask].mean())
        ece += fraction * gap
    return float(ece)


def top_k_accuracy(y_true: np.ndarray, y_prob: np.ndarray, k: int) -> float:
    if k >= y_prob.shape[1]:
        return 1.0
    top_k = np.argsort(-y_prob, axis=1)[:, :k]
    return float(np.mean([y_true[i] in top_k[i] for i in range(len(y_true))]))


def compute_metrics(
    y_true: Sequence[int],
    y_prob: Sequence[Sequence[float]],
    class_names: Sequence[str],
) -> dict[str, Any]:
    """Compute the full metric dictionary for one split."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    num_classes = len(class_names)
    if y_prob.ndim == 1:
        y_prob = np.stack([1.0 - y_prob, y_prob], axis=1)
    if y_prob.shape[1] != num_classes:
        raise ValueError(
            f"Expected {num_classes} probability columns, got {y_prob.shape[1]}."
        )
    # Guard against tiny numerical drift from mixed precision.
    y_prob = np.clip(y_prob, 1e-12, 1.0)
    y_prob = y_prob / y_prob.sum(axis=1, keepdims=True)
    y_pred = y_prob.argmax(axis=1)
    labels = np.arange(num_classes)

    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    macro = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="macro", zero_division=0
    )
    weighted = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="weighted", zero_division=0
    )

    per_class: dict[str, dict[str, float]] = {}
    per_class_auc: list[float] = []
    per_class_ap: list[float] = []
    for index, class_name in enumerate(class_names):
        binary_truth = (y_true == index).astype(np.int64)
        auc = float("nan")
        ap = float("nan")
        if binary_truth.min() != binary_truth.max():
            auc = _as_float(roc_auc_score(binary_truth, y_prob[:, index]))
            ap = _as_float(average_precision_score(binary_truth, y_prob[:, index]))
        per_class_auc.append(auc)
        per_class_ap.append(ap)
        per_class[class_name] = {
            "precision": float(precision[index]),
            "recall": float(recall[index]),
            "f1": float(f1[index]),
            "support": int(support[index]),
            "roc_auc": auc,
            "pr_auc": ap,
        }

    try:
        kappa = _as_float(cohen_kappa_score(y_true, y_pred, labels=labels))
    except ValueError:
        kappa = float("nan")
    try:
        mcc = _as_float(matthews_corrcoef(y_true, y_pred))
    except ValueError:
        mcc = float("nan")
    try:
        logloss = _as_float(log_loss(y_true, y_prob, labels=labels))
    except ValueError:
        logloss = float("nan")

    metrics: dict[str, Any] = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_precision": float(macro[0]),
        "macro_recall": float(macro[1]),
        "macro_f1": float(macro[2]),
        "weighted_precision": float(weighted[0]),
        "weighted_recall": float(weighted[1]),
        "weighted_f1": float(weighted[2]),
        "cohen_kappa": kappa,
        "mcc": mcc,
        "log_loss": logloss,
        "ece": expected_calibration_error(y_true, y_prob),
        "roc_auc_macro": _nanmean(per_class_auc),
        "pr_auc_macro": _nanmean(per_class_ap),
        "n_samples": int(len(y_true)),
        "class_names": list(class_names),
        "per_class": per_class,
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }
    if num_classes > 5:
        metrics["top5_accuracy"] = top_k_accuracy(y_true, y_prob, 5)
    return metrics


def flatten_metrics(
    metrics: Mapping[str, Any], prefix: str, include_per_class: bool = True
) -> dict[str, Any]:
    """Flatten a metrics dict into a history-table row."""
    row: dict[str, Any] = {
        f"{prefix}_{key}": metrics.get(key, float("nan")) for key in HISTORY_METRIC_KEYS
    }
    if include_per_class:
        for class_name, values in metrics.get("per_class", {}).items():
            row[f"{prefix}_f1_{class_name}"] = values.get("f1", float("nan"))
    return row


def classification_report_frame(metrics: Mapping[str, Any]) -> Any:
    """Return per-class and averaged scores as a pandas DataFrame."""
    import pandas as pd

    rows = []
    for class_name, values in metrics["per_class"].items():
        rows.append(
            {
                "class": class_name,
                "precision": values["precision"],
                "recall": values["recall"],
                "f1": values["f1"],
                "support": values["support"],
                "roc_auc": values["roc_auc"],
                "pr_auc": values["pr_auc"],
            }
        )
    rows.append(
        {
            "class": "macro avg",
            "precision": metrics["macro_precision"],
            "recall": metrics["macro_recall"],
            "f1": metrics["macro_f1"],
            "support": metrics["n_samples"],
            "roc_auc": metrics["roc_auc_macro"],
            "pr_auc": metrics["pr_auc_macro"],
        }
    )
    rows.append(
        {
            "class": "weighted avg",
            "precision": metrics["weighted_precision"],
            "recall": metrics["weighted_recall"],
            "f1": metrics["weighted_f1"],
            "support": metrics["n_samples"],
            "roc_auc": float("nan"),
            "pr_auc": float("nan"),
        }
    )
    return pd.DataFrame(rows)


def format_metrics(metrics: Mapping[str, Any]) -> str:
    """Human-readable multi-line metric summary."""
    lines = [
        f"  accuracy          : {metrics['accuracy']:.4f}",
        f"  balanced accuracy : {metrics['balanced_accuracy']:.4f}",
        f"  macro precision   : {metrics['macro_precision']:.4f}",
        f"  macro recall      : {metrics['macro_recall']:.4f}",
        f"  macro F1          : {metrics['macro_f1']:.4f}",
        f"  weighted F1       : {metrics['weighted_f1']:.4f}",
        f"  macro AUROC       : {metrics['roc_auc_macro']:.4f}",
        f"  macro AUPRC       : {metrics['pr_auc_macro']:.4f}",
        f"  Cohen's kappa     : {metrics['cohen_kappa']:.4f}",
        f"  MCC               : {metrics['mcc']:.4f}",
        f"  log loss          : {metrics['log_loss']:.4f}",
        f"  ECE               : {metrics['ece']:.4f}",
        f"  samples           : {metrics['n_samples']}",
    ]
    lines.append("  per-class F1      : " + ", ".join(
        f"{name}={values['f1']:.4f}"
        for name, values in metrics["per_class"].items()
    ))
    return "\n".join(lines)
