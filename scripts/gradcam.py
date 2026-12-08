"""Grad-CAM for Ova-GhostNet and an optional GhostNet baseline comparison.

Examples
--------
python -m scripts.gradcam \
    --checkpoint outputs/runs/ovarian5/ova_ghostnet_ovarian5/seed42/checkpoints/best.pt \
    --baseline-checkpoint outputs/runs/ovarian5/ghostnet_ovarian5/seed42/checkpoints/best.pt \
    --num-per-class 3
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

from ovaghostnet.data.datasets import build_dataloaders
from ovaghostnet.data.preprocessing import build_preprocess, build_transforms
from ovaghostnet.engine.trainer import load_checkpoint
from ovaghostnet.models.registry import build_model, get_input_size
from ovaghostnet.utils.config import apply_override, resolve_path
from ovaghostnet.utils.logging import setup_logger
from ovaghostnet.utils.seed import set_seed
from ovaghostnet.viz.gradcam import GradCAM, render_cam_panel


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True, help="Primary model checkpoint (Ova-GhostNet).")
    parser.add_argument("--baseline-checkpoint", default=None, help="Optional GhostNet checkpoint.")
    parser.add_argument("--split", default="test", choices=["test", "val"])
    parser.add_argument("--num-per-class", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--target",
        default="true",
        choices=["true", "pred"],
        help="Class to explain: ground truth or the primary model's prediction.",
    )
    parser.add_argument("--output", default=None, help="Output directory for panels.")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    return parser.parse_args()


def load_model_from_checkpoint(path: str | Path, num_classes: int, device: torch.device):
    checkpoint = load_checkpoint(path)
    config = checkpoint["config"]
    model = build_model(config["model"], num_classes=num_classes)
    model.load_state_dict(checkpoint["model_state"])
    model.to(device).eval()
    return model, config


def main() -> int:
    args = parse_args()
    logger = setup_logger("gradcam")
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    primary_checkpoint = load_checkpoint(args.checkpoint)
    config = primary_checkpoint["config"]
    for expression in args.set:
        apply_override(config, expression)

    input_size = get_input_size(config["model"], config["data"].get("input_size", 224))
    data = build_dataloaders(config, input_size=input_size, seed=args.seed, show_test=False)
    if args.split not in data.loaders:
        raise ValueError(f"Split '{args.split}' not available: {list(data.loaders)}")
    dataset = data.loaders[args.split].dataset
    class_names = data.class_names
    display_names = config.get("data", {}).get("display_names") or {}
    pretty_names = {"ova_ghostnet": "Ova-GhostNet", "ghostnet": "GhostNet"}
    primary_label = pretty_names.get(
        str(config["model"]["name"]).lower(), str(config["model"]["name"])
    )

    primary_model, _ = load_model_from_checkpoint(
        args.checkpoint, len(class_names), device
    )
    baseline_model = None
    baseline_transform = None
    if args.baseline_checkpoint:
        baseline_model, baseline_config = load_model_from_checkpoint(
            args.baseline_checkpoint, len(class_names), device
        )
        if list(baseline_config["data"]["class_names"]) != list(class_names):
            raise ValueError("Baseline and primary checkpoints use different class orders.")
        baseline_size = get_input_size(
            baseline_config["model"], baseline_config["data"].get("input_size", 224)
        )
        baseline_transform = build_transforms(
            baseline_config["data"], baseline_size, train=False
        )

    eval_transform = build_transforms(config["data"], input_size, train=False)
    display_transform = build_preprocess(config["data"])

    targets = np.asarray(dataset.targets)
    rng = np.random.default_rng(args.seed)
    selected: list[tuple[int, int]] = []
    for class_index in range(len(class_names)):
        candidates = np.flatnonzero(targets == class_index)
        if candidates.size == 0:
            continue
        take = min(args.num_per_class, candidates.size)
        chosen = rng.choice(candidates, size=take, replace=False)
        selected.extend((int(index), class_index) for index in sorted(chosen))

    run_dir = Path(args.checkpoint).parent.parent
    output_dir = resolve_path(args.output) if args.output else run_dir / "gradcam"
    output_dir.mkdir(parents=True, exist_ok=True)

    primary_cam = GradCAM(primary_model)
    baseline_cam = GradCAM(baseline_model) if baseline_model is not None else None
    manifest: list[dict] = []
    try:
        for index, class_index in tqdm(selected, desc="Grad-CAM", unit="img", ascii=True):
            path, _ = dataset.samples[index]
            with Image.open(path) as opened:
                image = opened.convert("RGB")
            display_image = np.asarray(
                display_transform(
                    image.resize((input_size, input_size), Image.Resampling.BILINEAR)
                )
            )
            tensor = eval_transform(image).unsqueeze(0).to(device)

            if args.target == "true":
                target_index = int(class_index)
                cam, _, probabilities = primary_cam.generate(tensor, target_index)
            else:
                cam, target_index, probabilities = primary_cam.generate(tensor, None)

            cams = [(f"{primary_label} CAM", cam)]
            if baseline_cam is not None:
                baseline_tensor = (
                    baseline_transform(image).unsqueeze(0).to(device)
                    if baseline_transform is not None
                    else tensor
                )
                baseline_heatmap, _, _ = baseline_cam.generate(baseline_tensor, target_index)
                cams = [("GhostNet CAM", baseline_heatmap), (f"{primary_label} CAM", cam)]

            predicted = int(np.argmax(probabilities))
            true_name = display_names.get(class_names[class_index], class_names[class_index])
            pred_name = display_names.get(class_names[predicted], class_names[predicted])
            title = (
                f"{true_name} | pred: {pred_name} "
                f"(p={probabilities[predicted]:.2f})"
            )
            sample_dir = output_dir / class_names[class_index]
            out_path = sample_dir / f"{Path(path).stem}.png"
            render_cam_panel(display_image, cams, out_path, title=title)

            manifest.append(
                {
                    "source": str(path),
                    "true_class": class_names[class_index],
                    "predicted_class": class_names[predicted],
                    "confidence": float(probabilities[predicted]),
                    "target_class": class_names[target_index],
                    "figure": str(out_path),
                }
            )
    finally:
        primary_cam.close()
        if baseline_cam is not None:
            baseline_cam.close()

    manifest_path = output_dir / "manifest.csv"
    with manifest_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(manifest[0].keys()) if manifest else ["source"])
        writer.writeheader()
        writer.writerows(manifest)
    logger.info("Wrote %d Grad-CAM panels to %s", len(manifest), output_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
