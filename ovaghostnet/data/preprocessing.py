"""Ultrasound-specific preprocessing and torchvision transform builders.

Preprocessing follows the original study: grayscale conversion, CLAHE contrast
enhancement, and Gaussian smoothing, followed by conversion back to 3 channels
for ImageNet-pretrained backbones. The operations are configurable so that the
preprocessing can itself be ablated.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision import transforms


class UltrasoundPreprocess:
    """CLAHE + optional Gaussian smoothing, returned as a 3-channel image."""

    def __init__(
        self,
        enabled: bool = True,
        clip_limit: float = 2.0,
        tile_grid_size: int = 8,
        gaussian_blur_kernel: int = 5,
    ) -> None:
        self.enabled = bool(enabled)
        self.clip_limit = float(clip_limit)
        self.tile_grid_size = int(tile_grid_size)
        kernel = int(gaussian_blur_kernel)
        self.gaussian_blur_kernel = kernel if kernel > 1 else 0
        if self.gaussian_blur_kernel and self.gaussian_blur_kernel % 2 == 0:
            self.gaussian_blur_kernel += 1
        self._clahe: Any = None

    def _get_clahe(self) -> Any:
        if self._clahe is None:
            self._clahe = cv2.createCLAHE(
                clipLimit=self.clip_limit,
                tileGridSize=(self.tile_grid_size, self.tile_grid_size),
            )
        return self._clahe

    # cv2 clahe objects are not picklable; recreate them in DataLoader workers.
    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state["_clahe"] = None
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._clahe = None

    def __call__(self, image: Image.Image) -> Image.Image:
        grayscale = np.asarray(image.convert("L"))
        if self.enabled:
            output = self._get_clahe().apply(grayscale)
        else:
            output = grayscale
        if self.gaussian_blur_kernel:
            output = cv2.GaussianBlur(
                output,
                (self.gaussian_blur_kernel, self.gaussian_blur_kernel),
                0,
            )
        return Image.fromarray(output).convert("RGB")


def build_preprocess(data_config: Mapping[str, Any]) -> UltrasoundPreprocess:
    cfg = data_config.get("preprocessing") or {}
    return UltrasoundPreprocess(
        enabled=bool(cfg.get("clahe", True)),
        clip_limit=float(cfg.get("clip_limit", 2.0)),
        tile_grid_size=int(cfg.get("tile_grid_size", 8)),
        gaussian_blur_kernel=int(cfg.get("gaussian_blur_kernel", 5)),
    )


def build_transforms(
    data_config: Mapping[str, Any],
    input_size: int,
    train: bool = False,
    extra_ops: Sequence[Any] | None = None,
) -> transforms.Compose:
    """Build the full train/eval transform pipeline.

    ``extra_ops`` are inserted after resize/CLAHE and before augmentation; used
    by the robustness evaluation to inject corruptions.
    """
    augmentation = data_config.get("augmentation") or {}
    normalize = data_config.get("normalize") or {}
    mean = list(normalize.get("mean", [0.485, 0.456, 0.406]))
    std = list(normalize.get("std", [0.229, 0.224, 0.225]))

    ops: list[Any] = []
    crop_cfg = augmentation.get("random_resized_crop") if train else None
    if crop_cfg:
        scale = tuple(crop_cfg.get("scale", [0.85, 1.0]))
        ratio = tuple(crop_cfg.get("ratio", [0.9, 1.1]))
        ops.append(
            transforms.RandomResizedCrop(
                (input_size, input_size), scale=scale, ratio=ratio
            )
        )
    else:
        ops.append(transforms.Resize((input_size, input_size)))

    ops.append(build_preprocess(data_config))
    if extra_ops:
        ops.extend(extra_ops)

    if train:
        rotation = float(augmentation.get("random_rotation_degrees", 0) or 0)
        if rotation > 0:
            ops.append(transforms.RandomRotation(rotation))
        flip = float(augmentation.get("horizontal_flip", 0) or 0)
        if flip > 0:
            ops.append(transforms.RandomHorizontalFlip(flip))

    ops.extend([transforms.ToTensor(), transforms.Normalize(mean, std)])

    if train:
        erase = float(augmentation.get("random_erasing", 0) or 0)
        if erase > 0:
            ops.append(transforms.RandomErasing(p=erase))

    return transforms.Compose(ops)


def denormalize(tensor: torch.Tensor, mean: Sequence[float], std: Sequence[float]) -> np.ndarray:
    """Convert a normalized CHW tensor to an HWC uint8 array for plotting."""
    array = tensor.detach().cpu().float().numpy()
    array = array * np.asarray(std).reshape(3, 1, 1) + np.asarray(mean).reshape(3, 1, 1)
    array = np.clip(array, 0.0, 1.0).transpose(1, 2, 0)
    return (array * 255).astype(np.uint8)
