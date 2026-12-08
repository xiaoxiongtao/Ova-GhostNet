"""Evaluation loop and artifact generation for one split."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import torch

from ..utils.reporting import to_builtin, write_dataframe
from ..viz import plots
from .metrics import classification_report_frame, compute_metrics


def display_class_names(
    config: Mapping[str, Any] | None, class_names: Sequence[str]
) -> list[str]:
    mapping = {}
    if config is not None:
        mapping = config.get("data", {}).get("display_names") or {}
    return [mapping.get(name, name) for name in class_names]


@torch.no_grad()
def predict_loader(
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    device: torch.device | str,
    amp: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ground-truth labels and softmax probabilities."""
    device = torch.device(device)
    use_amp = bool(amp) and device.type == "cuda"
    model.eval()
    all_labels: list[np.ndarray] = []
    all_probabilities: list[np.ndarray] = []
    for inputs, targets in loader:
        inputs = inputs.to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            logits = model(inputs)
        if isinstance(logits, tuple):
            logits = logits[0]
        probabilities = torch.softmax(logits.float(), dim=1)
        all_probabilities.append(probabilities.cpu().numpy())
        all_labels.append(targets.numpy())
    if not all_labels:
        raise RuntimeError("Empty evaluation loader.")
    return np.concatenate(all_labels), np.concatenate(all_probabilities)


def evaluate_and_report(
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    class_names: Sequence[str],
    output_dir: str | Path,
    config: Mapping[str, Any] | None = None,
    split_name: str = "test",
    amp: bool = False,
    save_predictions: bool = True,
    save_plots: bool = True,
) -> dict[str, Any]:
    """Compute metrics for one split and write plots/tables/predictions."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = next(model.parameters()).device

    y_true, y_prob = predict_loader(model, loader, device, amp=amp)
    metrics = compute_metrics(y_true, y_prob, class_names)
    metrics["split"] = split_name
    (output_dir / "metrics.json").write_text(
        json.dumps(to_builtin(metrics), indent=2, ensure_ascii=False), encoding="utf-8"
    )

    report = classification_report_frame(metrics)
    write_dataframe(report, output_dir / "classification_report.csv")

    matrix = np.asarray(metrics["confusion_matrix"], dtype=int)
    write_dataframe(
        pd.DataFrame(matrix, index=list(class_names), columns=list(class_names)),
        output_dir / "confusion_matrix.csv",
    )

    display_names = display_class_names(config, class_names)
    if save_plots:
        plots.plot_confusion_matrix(
            matrix,
            display_names,
            output_dir / "confusion_matrix.png",
            title=f"Confusion matrix ({split_name})",
        )
        plots.plot_confusion_matrix(
            matrix,
            display_names,
            output_dir / "confusion_matrix_normalized.png",
            normalize=True,
            title=f"Normalized confusion matrix ({split_name})",
        )
        plots.plot_roc_curves(
            y_true,
            y_prob,
            display_names,
            output_dir / "roc_curves.png",
            title=f"One-vs-rest ROC ({split_name})",
        )
        plots.plot_pr_curves(
            y_true,
            y_prob,
            display_names,
            output_dir / "pr_curves.png",
            title=f"One-vs-rest precision-recall ({split_name})",
        )
        plots.plot_class_metrics(
            metrics,
            output_dir / "class_metrics.png",
            title=f"Per-class scores ({split_name})",
        )

    if save_predictions:
        samples = getattr(loader.dataset, "samples", None)
        prediction_rows: dict[str, Any] = {
            "path": [str(sample[0]) if samples is not None else "" for sample in (
                samples if samples is not None else [("", 0)] * len(y_true)
            )],
            "true_label": y_true,
            "true_class": [class_names[index] for index in y_true],
            "pred_label": y_prob.argmax(axis=1),
            "pred_class": [class_names[index] for index in y_prob.argmax(axis=1)],
            "correct": (y_prob.argmax(axis=1) == y_true).astype(int),
        }
        for index, class_name in enumerate(class_names):
            prediction_rows[f"prob_{class_name}"] = y_prob[:, index]
        write_dataframe(pd.DataFrame(prediction_rows), output_dir / "predictions.csv")

    return metrics
