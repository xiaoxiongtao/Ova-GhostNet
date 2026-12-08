"""Common ultrasound corruptions for robustness evaluation.

Severity levels follow the usual 1-3 protocol. Corruptions are applied to the
PIL image after resize/CLAHE and before tensor conversion.
"""

from __future__ import annotations

import io
from typing import Callable

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter


class GaussianNoise:
    def __init__(self, severity: int = 1) -> None:
        self.sigma = {1: 6.0, 2: 12.0, 3: 18.0}[severity]

    def __call__(self, image: Image.Image) -> Image.Image:
        array = np.asarray(image.convert("RGB"), dtype=np.float32)
        noise = np.random.normal(0.0, self.sigma, array.shape).astype(np.float32)
        return Image.fromarray(np.clip(array + noise, 0, 255).astype(np.uint8))


class GaussianBlur:
    def __init__(self, severity: int = 1) -> None:
        self.radius = {1: 0.7, 2: 1.3, 3: 2.0}[severity]

    def __call__(self, image: Image.Image) -> Image.Image:
        return image.filter(ImageFilter.GaussianBlur(radius=self.radius))


class BrightnessShift:
    def __init__(self, severity: int = 1) -> None:
        self.factor = {1: 0.85, 2: 0.7, 3: 0.55}[severity]

    def __call__(self, image: Image.Image) -> Image.Image:
        return ImageEnhance.Brightness(image).enhance(self.factor)


class ContrastShift:
    def __init__(self, severity: int = 1) -> None:
        self.factor = {1: 0.85, 2: 0.7, 3: 0.55}[severity]

    def __call__(self, image: Image.Image) -> Image.Image:
        return ImageEnhance.Contrast(image).enhance(self.factor)


class JpegCompression:
    def __init__(self, severity: int = 1) -> None:
        self.quality = {1: 75, 2: 50, 3: 30}[severity]

    def __call__(self, image: Image.Image) -> Image.Image:
        buffer = io.BytesIO()
        image.convert("RGB").save(buffer, format="JPEG", quality=self.quality)
        buffer.seek(0)
        with Image.open(buffer) as reloaded:
            return reloaded.convert("RGB")


CORRUPTIONS: dict[str, Callable[[int], Callable[[Image.Image], Image.Image]]] = {
    "gaussian_noise": GaussianNoise,
    "gaussian_blur": GaussianBlur,
    "brightness": BrightnessShift,
    "contrast": ContrastShift,
    "jpeg": JpegCompression,
}


def build_corruption(name: str, severity: int) -> Callable[[Image.Image], Image.Image]:
    if name not in CORRUPTIONS:
        raise ValueError(f"Unknown corruption '{name}'. Available: {sorted(CORRUPTIONS)}")
    if severity not in (1, 2, 3):
        raise ValueError("Corruption severity must be 1, 2, or 3.")
    return CORRUPTIONS[name](severity)
