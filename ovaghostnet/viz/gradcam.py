"""Grad-CAM utilities with multi-panel comparison rendering."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import cv2
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

from .plots import INK


def find_last_conv(module: nn.Module) -> nn.Conv2d | None:
    last = None
    for candidate in module.modules():
        if isinstance(candidate, nn.Conv2d):
            last = candidate
    return last


def find_target_layer(model: nn.Module) -> nn.Conv2d:
    """Choose a sensible Grad-CAM layer for GhostNet and Ova-GhostNet."""
    cslf = getattr(model, "cslf", None)
    if cslf is not None:
        layer = find_last_conv(cslf.integrate)
        if layer is not None:
            return layer
    stages = getattr(model, "stages", None)
    if stages is not None and len(stages) > 0:
        layer = find_last_conv(stages[-1])
        if layer is not None:
            return layer
    layer = find_last_conv(model)
    if layer is None:
        raise RuntimeError("No Conv2d layer found for Grad-CAM.")
    return layer


class GradCAM:
    """Grad-CAM for a single target layer (one forward/backward per call)."""

    def __init__(self, model: nn.Module, target_layer: nn.Module | None = None) -> None:
        self.model = model
        self.target_layer = target_layer or find_target_layer(model)
        self.activations: torch.Tensor | None = None
        self.gradients: torch.Tensor | None = None
        self._forward_handle = self.target_layer.register_forward_hook(self._capture_activation)
        self._backward_handle = self.target_layer.register_full_backward_hook(
            self._capture_gradient
        )

    def _capture_activation(self, module, inputs, output) -> None:
        self.activations = output.detach()

    def _capture_gradient(self, module, grad_input, grad_output) -> None:
        self.gradients = grad_output[0].detach()

    def close(self) -> None:
        self._forward_handle.remove()
        self._backward_handle.remove()

    def __enter__(self) -> "GradCAM":
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()

    def generate(
        self, input_tensor: torch.Tensor, class_index: int | None = None
    ) -> tuple[np.ndarray, int, np.ndarray]:
        """Return (normalized CAM, target class, class probabilities)."""
        was_training = self.model.training
        self.model.eval()
        self.model.zero_grad(set_to_none=True)

        with torch.enable_grad():
            logits = self.model(input_tensor)
            if isinstance(logits, tuple):
                logits = logits[0]
            probabilities = torch.softmax(logits.detach().float(), dim=1)[0].cpu().numpy()
            if class_index is None:
                class_index = int(logits.argmax(dim=1).item())
            score = logits[0, class_index]
            score.backward()

        if self.activations is None or self.gradients is None:
            raise RuntimeError("Grad-CAM hooks did not capture activations/gradients.")
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self.activations).sum(dim=1).squeeze(0)
        cam = torch.relu(cam).cpu().numpy().astype(np.float32)
        cam -= cam.min()
        denominator = cam.max()
        if denominator > 1e-8:
            cam /= denominator
        cam = cv2.GaussianBlur(cam, (9, 9), 0)
        cam -= cam.min()
        if cam.max() > 1e-8:
            cam /= cam.max()

        if was_training:
            self.model.train()
        return cam, int(class_index), probabilities


def colorize_cam(cam: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    resized = cv2.resize(cam, size, interpolation=cv2.INTER_LINEAR)
    heat = np.uint8(np.clip(resized, 0, 1) * 255)
    return cv2.applyColorMap(heat, cv2.COLORMAP_TURBO)


def overlay_cam(image_rgb: np.ndarray, cam: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    height, width = image_rgb.shape[:2]
    heat = colorize_cam(cam, (width, height))
    overlay = cv2.addWeighted(image_rgb, 1.0 - alpha, heat, alpha, 0)
    return cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)


def contour_overlay(
    image_rgb: np.ndarray, cam: np.ndarray, threshold: float = 0.6
) -> np.ndarray:
    height, width = image_rgb.shape[:2]
    resized = cv2.resize(cam, (width, height))
    mask = (np.uint8(resized > threshold) * 255).astype(np.uint8)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    canvas = image_rgb.copy()
    cv2.drawContours(canvas, contours, -1, (255, 0, 0), 2)
    return canvas


def render_cam_panel(
    image_rgb: np.ndarray,
    cams: Sequence[tuple[str, np.ndarray]],
    out_path: str | Path,
    title: str | None = None,
    threshold: float = 0.6,
) -> Path:
    """Render input, one overlay per CAM, and a contour view of the last CAM."""
    panels: list[tuple[str, np.ndarray]] = [("Input", image_rgb)]
    for caption, cam in cams:
        panels.append((caption, overlay_cam(image_rgb, cam)))
    if cams:
        panels.append(("Contour", contour_overlay(image_rgb, cams[-1][1], threshold)))

    fig, axes = plt.subplots(1, len(panels), figsize=(3.2 * len(panels), 3.5))
    if len(panels) == 1:
        axes = [axes]
    for axis, (caption, image) in zip(axes, panels):
        axis.imshow(image)
        axis.set_title(caption, fontsize=11, color=INK)
        axis.axis("off")
    if title:
        fig.suptitle(title, fontsize=12, color=INK)
    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    return out_path
