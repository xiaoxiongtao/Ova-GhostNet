"""Render the preprocessing chain (original -> CLAHE -> Gaussian smoothing).

Examples
--------
python -m scripts.plot_preprocessing
python -m scripts.plot_preprocessing --image data/Ovarian_US/healthy/<file>.jpg
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from ovaghostnet.utils.config import CONFIG_ROOT, load_yaml, resolve_path
from ovaghostnet.viz.plots import INK, set_style


def find_sample(dataset_cfg: dict) -> Path:
    processed = resolve_path(dataset_cfg["processed_root"])
    for split in ("val", "test", "train"):
        for class_name in dataset_cfg["class_names"]:
            folder = processed / split / class_name
            if folder.is_dir():
                for suffix in ("*.jpg", "*.jpeg", "*.png"):
                    matches = sorted(folder.glob(suffix))
                    if matches:
                        return matches[0]
    raw = resolve_path(dataset_cfg["raw_root"])
    for class_name in dataset_cfg["class_names"]:
        folder = raw / class_name
        if folder.is_dir():
            for suffix in ("*.jpg", "*.jpeg", "*.png"):
                matches = sorted(folder.glob(suffix))
                if matches:
                    return matches[0]
    raise FileNotFoundError("No sample image found; pass --image explicitly.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--image", default=None)
    parser.add_argument("--dataset", default="pcos", choices=["pcos", "ovarian5"])
    parser.add_argument("--output", default="outputs/figures/preprocessing_steps.png")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    dataset_cfg = load_yaml(CONFIG_ROOT / "datasets" / f"{args.dataset}.yaml")
    preprocess_cfg = load_yaml(CONFIG_ROOT / "defaults.yaml")["data"]["preprocessing"]
    image_path = Path(args.image) if args.image else find_sample(dataset_cfg)

    raw = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if raw is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")
    clahe = cv2.createCLAHE(
        clipLimit=float(preprocess_cfg["clip_limit"]),
        tileGridSize=(
            int(preprocess_cfg["tile_grid_size"]),
            int(preprocess_cfg["tile_grid_size"]),
        ),
    )
    enhanced = clahe.apply(raw)
    kernel = int(preprocess_cfg["gaussian_blur_kernel"])
    smoothed = cv2.GaussianBlur(enhanced, (kernel, kernel), 0) if kernel > 1 else enhanced

    set_style()
    figure, axes = plt.subplots(1, 3, figsize=(15, 5.4))
    panels = [
        (raw, "(a) Original ultrasound"),
        (enhanced, "(b) CLAHE enhancement"),
        (smoothed, "(c) Gaussian smoothing"),
    ]
    for axis, (image, title) in zip(axes, panels):
        axis.imshow(image, cmap="gray")
        axis.set_title(title, fontsize=13, color=INK, pad=12)
        axis.axis("off")
    figure.tight_layout()
    output = resolve_path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output)
    plt.close(figure)
    print(f"Saved {output} (source: {image_path})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
