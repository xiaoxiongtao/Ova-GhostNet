"""Robustness evaluation under common ultrasound corruptions.

Examples
--------
python -m scripts.evaluate_robustness --checkpoint <path>
python -m scripts.evaluate_robustness --checkpoint <path> --severities 1 2 3
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import torch
from torch.utils.data import DataLoader
from torchvision import datasets

from ovaghostnet.data.corruptions import CORRUPTIONS, build_corruption
from ovaghostnet.data.datasets import build_dataloaders
from ovaghostnet.data.preprocessing import build_transforms
from ovaghostnet.engine.evaluator import predict_loader
from ovaghostnet.engine.metrics import compute_metrics
from ovaghostnet.engine.trainer import load_checkpoint
from ovaghostnet.models.registry import build_model, get_input_size
from ovaghostnet.utils.config import apply_override, resolve_path
from ovaghostnet.utils.logging import setup_logger
from ovaghostnet.utils.reporting import frame_to_markdown
from ovaghostnet.viz.plots import GRID, PALETTE, set_style


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", default="test", choices=["test", "val"])
    parser.add_argument("--corruptions", nargs="+", default=list(CORRUPTIONS))
    parser.add_argument("--severities", nargs="+", type=int, default=[1, 2, 3])
    parser.add_argument("--output", default=None)
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    return parser.parse_args()


def evaluate_loader(model, loader, class_names, device, amp: bool) -> dict:
    y_true, y_prob = predict_loader(model, loader, device, amp=amp)
    return compute_metrics(y_true, y_prob, class_names)


def plot_robustness(frame: pd.DataFrame, out_path: Path) -> None:
    set_style()
    corruptions = list(dict.fromkeys(frame["corruption"]))
    figure, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
    for index, corruption in enumerate(corruptions):
        subset = frame[frame["corruption"] == corruption].sort_values("severity")
        color = PALETTE[index % len(PALETTE)]
        axes[0].plot(
            subset["severity"],
            subset["macro_f1"],
            marker="o",
            color=color,
            label=corruption.replace("_", " "),
        )
        axes[1].plot(
            subset["severity"],
            subset["accuracy"],
            marker="o",
            color=color,
            label=corruption.replace("_", " "),
        )
    for axis, title in zip(axes, ("Macro-F1", "Accuracy")):
        axis.set_xlabel("Severity (0 = clean)")
        axis.set_ylabel(title)
        axis.set_title(title)
        axis.set_xticks([0, 1, 2, 3])
        axis.set_ylim(0, 1.02)
        axis.grid(True, color=GRID)
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
        axis.legend(loc="lower left", fontsize=8)
    figure.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(out_path)
    plt.close(figure)


def main() -> int:
    args = parse_args()
    logger = setup_logger("evaluate_robustness")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    checkpoint = load_checkpoint(args.checkpoint)
    config = checkpoint["config"]
    for expression in args.set:
        apply_override(config, expression)
    seed = int(config.get("seed", 42))
    input_size = get_input_size(config["model"], config["data"].get("input_size", 224))
    data = build_dataloaders(config, input_size=input_size, seed=seed, show_test=False)
    if args.split not in data.loaders:
        raise ValueError(f"Split '{args.split}' not available: {list(data.loaders)}")
    class_names = data.class_names
    split_dir = data.root / args.split

    model = build_model(config["model"], num_classes=len(class_names))
    model.load_state_dict(checkpoint["model_state"])
    model.to(device).eval()

    num_workers = int(config["data"].get("num_workers", 4))
    batch_size = int(config.get("eval", {}).get("batch_size", 64))
    amp = bool(config["train"].get("amp", True))
    run_dir = Path(args.checkpoint).parent.parent
    output_dir = resolve_path(args.output) if args.output else run_dir / "robustness"
    output_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    clean_dataset = datasets.ImageFolder(
        split_dir, transform=build_transforms(config["data"], input_size, train=False)
    )
    clean_loader = DataLoader(
        clean_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )
    clean_metrics = evaluate_loader(model, clean_loader, class_names, device, amp)
    clean_row = {
        "corruption": "clean",
        "severity": 0,
        **{key: clean_metrics[key] for key in (
            "accuracy", "balanced_accuracy", "macro_f1", "roc_auc_macro", "log_loss"
        )},
    }
    rows.append(clean_row)
    logger.info(
        "clean | acc %.4f | macroF1 %.4f | AUROC %.4f",
        clean_metrics["accuracy"],
        clean_metrics["macro_f1"],
        clean_metrics["roc_auc_macro"],
    )

    for corruption in args.corruptions:
        for severity in args.severities:
            transform = build_transforms(
                config["data"],
                input_size,
                train=False,
                extra_ops=[build_corruption(corruption, severity)],
            )
            dataset = datasets.ImageFolder(split_dir, transform=transform)
            loader = DataLoader(
                dataset,
                batch_size=batch_size,
                shuffle=False,
                num_workers=num_workers,
            )
            metrics = evaluate_loader(model, loader, class_names, device, amp)
            (output_dir / corruption).mkdir(parents=True, exist_ok=True)
            (output_dir / corruption / f"severity_{severity}.json").write_text(
                json.dumps(metrics, indent=2), encoding="utf-8"
            )
            rows.append(
                {
                    "corruption": corruption,
                    "severity": severity,
                    **{key: metrics[key] for key in (
                        "accuracy", "balanced_accuracy", "macro_f1", "roc_auc_macro", "log_loss"
                    )},
                }
            )
            logger.info(
                "%-15s sev=%d | acc %.4f | macroF1 %.4f | AUROC %.4f",
                corruption,
                severity,
                metrics["accuracy"],
                metrics["macro_f1"],
                metrics["roc_auc_macro"],
            )

    frame = pd.DataFrame(rows)
    csv_path = output_dir / f"robustness_{args.split}.csv"
    frame.to_csv(csv_path, index=False, encoding="utf-8")
    plot_robustness(frame, output_dir / f"robustness_{args.split}.png")
    print("\n" + frame_to_markdown(frame, floatfmt=".4f"))
    logger.info("Wrote %s", csv_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
