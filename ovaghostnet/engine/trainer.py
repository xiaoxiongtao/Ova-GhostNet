"""Training loop with AMP, warmup + cosine schedule, early stopping, and
per-epoch metric logging (including AR-Ghost / CSLF branch weights)."""

from __future__ import annotations

import logging
import math
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

from ..data.datasets import DataBundle
from ..models.registry import build_model
from ..utils.reporting import ResultsWriter
from ..viz import plots
from .losses import build_criterion
from .metrics import compute_metrics, flatten_metrics


def load_checkpoint(path: str | Path, map_location: str | torch.device = "cpu") -> dict[str, Any]:
    """Load a checkpoint, supporting both old and new torch defaults."""
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:  # pragma: no cover - torch < 2.0
        return torch.load(path, map_location=map_location)


class Trainer:
    """Config-driven trainer for classification experiments."""

    def __init__(
        self,
        config: Mapping[str, Any],
        model: nn.Module,
        data: DataBundle,
        run_dir: str | Path,
        logger: logging.Logger | None = None,
        writer: ResultsWriter | None = None,
    ) -> None:
        self.config = dict(config)
        self.train_config = config["train"]
        self.model = model
        self.data = data
        self.run_dir = Path(run_dir)
        self.writer = writer or ResultsWriter(self.run_dir)
        self.logger = logger or logging.getLogger("ovaghostnet")

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)

        self.distill_config = dict(self.train_config.get("distill") or {})
        self.distill_enabled = bool(self.distill_config.get("enabled", False))
        self.distill_temperature = float(self.distill_config.get("temperature", 4.0))
        self.distill_alpha = float(self.distill_config.get("alpha", 0.5))
        self.teacher: nn.Module | None = None
        if self.distill_enabled:
            self.teacher = self._build_teacher()

        self.epochs = int(self.train_config.get("epochs", 50))
        self.start_epoch = 1
        self.best_metric = float("-inf")
        self.best_epoch = 0
        self.best_val_metrics: dict[str, Any] = {}
        self.epochs_without_improvement = 0

        self.monitor = str(self.train_config.get("monitor", "macro_f1"))
        mode = str(self.train_config.get("mode", "auto"))
        self.mode = ("min" if self.monitor == "loss" else "max") if mode == "auto" else mode
        if self.mode == "min":
            self.best_metric = float("inf")

        self.criterion = build_criterion(self.train_config, data.class_weights).to(
            self.device
        )
        self.optimizer = self._build_optimizer()
        self.scheduler = self._build_scheduler()

        self.amp_enabled = bool(self.train_config.get("amp", True)) and self.device.type == "cuda"
        try:
            self.scaler = torch.amp.GradScaler("cuda", enabled=self.amp_enabled)
        except (AttributeError, TypeError):  # pragma: no cover - older torch
            self.scaler = torch.cuda.amp.GradScaler(enabled=self.amp_enabled)

        self.log_branch_weights = bool(self.train_config.get("log_branch_weights", True))
        self._attention_modules = self._collect_attention_modules()
        self.history: list[dict[str, Any]] = self.writer.read_history()
        self.best_path = self.writer.checkpoint_dir / "best.pt"
        self.last_path = self.writer.checkpoint_dir / "last.pt"

    # ------------------------------------------------------------------ setup
    def _build_optimizer(self) -> torch.optim.Optimizer:
        name = str(self.train_config.get("optimizer", "adamw")).lower()
        lr = float(self.train_config.get("lr", 5e-4))
        weight_decay = float(self.train_config.get("weight_decay", 1e-4))
        parameters = [parameter for parameter in self.model.parameters() if parameter.requires_grad]
        if name == "adamw":
            return torch.optim.AdamW(parameters, lr=lr, weight_decay=weight_decay)
        if name == "adam":
            return torch.optim.Adam(parameters, lr=lr, weight_decay=weight_decay)
        if name == "sgd":
            return torch.optim.SGD(
                parameters,
                lr=lr,
                momentum=float(self.train_config.get("momentum", 0.9)),
                weight_decay=weight_decay,
                nesterov=True,
            )
        raise ValueError(f"Unsupported optimizer: {name!r}")

    def _build_scheduler(self) -> torch.optim.lr_scheduler.LRScheduler:
        name = str(self.train_config.get("scheduler", "cosine")).lower()
        if name in ("none", "constant"):
            return torch.optim.lr_scheduler.LambdaLR(self.optimizer, lambda epoch: 1.0)
        if name != "cosine":
            raise ValueError(f"Unsupported scheduler: {name!r}")

        warmup = int(self.train_config.get("warmup_epochs", 0) or 0)
        min_ratio = float(self.train_config.get("min_lr_ratio", 0.02) or 0.0)
        total = max(self.epochs, 1)

        def factor(epoch: int) -> float:
            if warmup > 0 and epoch < warmup:
                return min_ratio + (1.0 - min_ratio) * (epoch + 1) / warmup
            progress = (epoch - warmup) / max(1, total - warmup)
            progress = min(max(progress, 0.0), 1.0)
            return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))

        return torch.optim.lr_scheduler.LambdaLR(self.optimizer, factor)

    def _build_teacher(self) -> nn.Module:
        checkpoint_path = self.distill_config.get("teacher_checkpoint")
        if not checkpoint_path:
            raise ValueError(
                "train.distill.teacher_checkpoint is required when distillation is enabled."
            )
        checkpoint = load_checkpoint(checkpoint_path, map_location="cpu")
        teacher_config = (checkpoint.get("config") or {}).get("model")
        if not teacher_config:
            raise ValueError(
                f"Teacher checkpoint has no saved model config: {checkpoint_path}"
            )
        teacher = build_model(
            teacher_config, num_classes=len(self.data.class_names)
        )
        teacher.load_state_dict(checkpoint["model_state"])
        teacher.to(self.device).eval()
        for parameter in teacher.parameters():
            parameter.requires_grad_(False)
        self.logger.info(
            "Distillation teacher: %s (%s, T=%.2f, alpha=%.2f)",
            checkpoint_path,
            teacher_config.get("name"),
            self.distill_temperature,
            self.distill_alpha,
        )
        return teacher

    def _distillation_loss(
        self,
        student_logits: torch.Tensor,
        teacher_logits: torch.Tensor,
        ce_loss: torch.Tensor,
    ) -> torch.Tensor:
        temperature = self.distill_temperature
        student = student_logits.float()
        teacher = teacher_logits.float()
        kd = F.kl_div(
            F.log_softmax(student / temperature, dim=1),
            F.softmax(teacher / temperature, dim=1),
            reduction="batchmean",
        ) * (temperature * temperature)
        return (1.0 - self.distill_alpha) * ce_loss + self.distill_alpha * kd

    def _collect_attention_modules(self) -> list[tuple[str, nn.Module, str, tuple[str, ...]]]:
        modules: list[tuple[str, nn.Module, str, tuple[str, ...]]] = []
        if not self.log_branch_weights:
            return modules
        for name, module in self.model.named_modules():
            short_name = getattr(module, "short_name", name.replace(".", "_"))
            if hasattr(module, "last_alpha"):
                modules.append(
                    (f"ar_{short_name}", module, "last_alpha", ("alpha1", "alpha2", "alpha3"))
                )
            elif hasattr(module, "last_beta"):
                modules.append(
                    (f"cslf_{short_name}", module, "last_beta", ("beta_shallow", "beta_deep"))
                )
        return modules

    # ------------------------------------------------------------------ epoch
    def _run_epoch(
        self, phase: str, epoch: int
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        train_mode = phase == "train"
        loader = self.data.loaders[phase]
        self.model.train(train_mode)

        loss_sum = 0.0
        sample_count = 0
        labels_all: list[np.ndarray] = []
        probabilities_all: list[np.ndarray] = []
        grad_norms: list[float] = []
        attention_sums: dict[str, float] = defaultdict(float)
        attention_count = 0
        started = time.perf_counter()

        progress = tqdm(
            loader,
            desc=f"Epoch {epoch:03d}/{self.epochs} [{phase}]",
            leave=False,
            ascii=True,
            disable=not sys.stderr.isatty(),
        )
        for inputs, targets in progress:
            inputs = inputs.to(self.device, non_blocking=True)
            targets = targets.to(self.device, non_blocking=True)
            batch_size = inputs.size(0)

            if train_mode:
                self.optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast(
                    device_type=self.device.type, enabled=self.amp_enabled
                ):
                    logits = self.model(inputs)
                    if isinstance(logits, tuple):
                        logits = logits[0]
                    loss = self.criterion(logits, targets)
                    if self.distill_enabled and self.teacher is not None:
                        with torch.no_grad():
                            teacher_logits = self.teacher(inputs)
                            if isinstance(teacher_logits, tuple):
                                teacher_logits = teacher_logits[0]
                        loss = self._distillation_loss(logits, teacher_logits, loss)
                self.scaler.scale(loss).backward()
                if self.amp_enabled:
                    self.scaler.unscale_(self.optimizer)
                grad_norm = self._gradient_norm()
                if grad_norm is not None:
                    grad_norms.append(grad_norm)
                clip = float(self.train_config.get("grad_clip", 0.0) or 0.0)
                if clip > 0:
                    torch.nn.utils.clip_grad_norm_(
                        [p for p in self.model.parameters() if p.grad is not None], clip
                    )
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                with torch.no_grad():
                    with torch.amp.autocast(
                        device_type=self.device.type, enabled=self.amp_enabled
                    ):
                        logits = self.model(inputs)
                        if isinstance(logits, tuple):
                            logits = logits[0]
                        loss = self.criterion(logits, targets)

            loss_sum += float(loss.detach().item()) * batch_size
            sample_count += batch_size
            probabilities = torch.softmax(logits.detach().float(), dim=1).cpu().numpy()
            probabilities_all.append(probabilities)
            labels_all.append(targets.detach().cpu().numpy())

            if not train_mode and self._attention_modules:
                attention_count += batch_size
                with torch.no_grad():
                    for key, module, attribute, names in self._attention_modules:
                        value = getattr(module, attribute, None)
                        if value is None:
                            continue
                        for index, name in enumerate(names):
                            if index < len(value):
                                attention_sums[f"{key}_{name}"] += float(value[index]) * batch_size

            progress.set_postfix(loss=f"{loss_sum / max(sample_count, 1):.4f}")
        progress.close()

        elapsed = max(time.perf_counter() - started, 1e-9)
        y_true = np.concatenate(labels_all)
        y_prob = np.concatenate(probabilities_all)
        metrics = compute_metrics(y_true, y_prob, self.data.class_names)
        metrics["loss"] = loss_sum / max(sample_count, 1)
        metrics["phase"] = phase

        extras: dict[str, Any] = {
            "throughput_images_per_s": sample_count / elapsed,
            "grad_norm": float(np.mean(grad_norms)) if grad_norms else float("nan"),
        }
        if attention_count:
            extras["attention"] = {
                key: value / attention_count for key, value in attention_sums.items()
            }
        return metrics, extras

    def _gradient_norm(self) -> float | None:
        squared = 0.0
        found = False
        for parameter in self.model.parameters():
            if parameter.grad is None:
                continue
            found = True
            squared += float(parameter.grad.detach().float().pow(2).sum().item())
        return math.sqrt(squared) if found else None

    # ------------------------------------------------------------- checkpoint
    def _save_checkpoint(self, path: Path, epoch: int, metrics: Mapping[str, Any]) -> None:
        payload = {
            "model_state": self.model.state_dict(),
            "optimizer_state": self.optimizer.state_dict(),
            "scheduler_state": self.scheduler.state_dict(),
            "epoch": epoch,
            "monitor": self.monitor,
            "mode": self.mode,
            "best_metric": self.best_metric,
            "best_epoch": self.best_epoch,
            "metrics": dict(metrics),
            "class_names": list(self.data.class_names),
            "config": self.config,
            "parameters": int(sum(p.numel() for p in self.model.parameters())),
        }
        temporary = path.with_suffix(path.suffix + ".tmp")
        torch.save(payload, temporary)
        os.replace(temporary, path)

    def resume_from(self, path: str | Path) -> None:
        checkpoint = load_checkpoint(path, map_location="cpu")
        self.model.load_state_dict(checkpoint["model_state"])
        if "optimizer_state" in checkpoint:
            self.optimizer.load_state_dict(checkpoint["optimizer_state"])
        if "scheduler_state" in checkpoint:
            self.scheduler.load_state_dict(checkpoint["scheduler_state"])
        self.start_epoch = int(checkpoint.get("epoch", 0)) + 1
        self.best_metric = float(checkpoint.get("best_metric", self.best_metric))
        self.best_epoch = int(checkpoint.get("best_epoch", 0))
        if not self.history:
            self.history = self.writer.read_history()
        self.logger.info(
            "Resumed from %s (next epoch %d, best %s=%.4f)",
            path,
            self.start_epoch,
            self.monitor,
            self.best_metric,
        )

    # ------------------------------------------------------------------ train
    def _is_improvement(self, value: float, reference: float) -> bool:
        delta = float(self.train_config.get("min_delta", 0.0) or 0.0)
        return value > reference + delta if self.mode == "max" else value < reference - delta

    def train(self) -> list[dict[str, Any]]:
        self.logger.info(
            "Training on %s | monitor=%s (%s) | epochs=%d | amp=%s | parameters=%s",
            self.device,
            self.monitor,
            self.mode,
            self.epochs,
            self.amp_enabled,
            f"{sum(p.numel() for p in self.model.parameters()):,}",
        )
        early_stopping = bool(self.train_config.get("early_stopping", True))
        patience = int(self.train_config.get("patience", 0) or 0)

        for epoch in range(self.start_epoch, self.epochs + 1):
            learning_rate = self.optimizer.param_groups[0]["lr"]
            if self.device.type == "cuda":
                torch.cuda.reset_peak_memory_stats()
            train_metrics, train_extras = self._run_epoch("train", epoch)
            val_metrics, val_extras = self._run_epoch("val", epoch)
            self.scheduler.step()

            row: dict[str, Any] = {
                "epoch": epoch,
                "lr": learning_rate,
                "train_throughput_images_per_s": train_extras["throughput_images_per_s"],
                "val_throughput_images_per_s": val_extras["throughput_images_per_s"],
                "train_grad_norm": train_extras["grad_norm"],
                "gpu_peak_mb": (
                    torch.cuda.max_memory_allocated() / (1024**2)
                    if self.device.type == "cuda"
                    else float("nan")
                ),
            }
            row.update(flatten_metrics(train_metrics, "train"))
            row.update(flatten_metrics(val_metrics, "val"))
            if "attention" in val_extras:
                row.update(val_extras["attention"])

            self.history.append(row)
            self.writer.append_history(row)

            self.logger.info(
                "Epoch %03d | train loss %.4f acc %.4f | val loss %.4f acc %.4f "
                "macroF1 %.4f AUROC %.4f | lr %.2e",
                epoch,
                train_metrics["loss"],
                train_metrics["accuracy"],
                val_metrics["loss"],
                val_metrics["accuracy"],
                val_metrics["macro_f1"],
                val_metrics["roc_auc_macro"],
                learning_rate,
            )

            monitor_value = float(
                val_metrics["loss"] if self.monitor == "loss" else val_metrics.get(self.monitor, float("nan"))
            )
            if np.isfinite(monitor_value) and self._is_improvement(
                monitor_value, self.best_metric
            ):
                self.best_metric = monitor_value
                self.best_epoch = epoch
                self.best_val_metrics = dict(val_metrics)
                self._save_checkpoint(self.best_path, epoch, val_metrics)
                self.epochs_without_improvement = 0
                self.logger.info(
                    "  -> new best %s=%.4f (epoch %d)", self.monitor, monitor_value, epoch
                )
            else:
                self.epochs_without_improvement += 1

            self._save_checkpoint(self.last_path, epoch, val_metrics)

            if (
                early_stopping
                and patience > 0
                and self.epochs_without_improvement >= patience
            ):
                self.logger.info(
                    "Early stopping at epoch %d (no improvement for %d epochs).",
                    epoch,
                    patience,
                )
                break

        self.writer.write_history_csv(self.history)
        plots.plot_training_curves(
            self.history,
            self.run_dir / "training_curves.png",
            title=f"{self.config.get('dataset', '')} / {self.config.get('model', {}).get('name', '')}",
        )
        plots.plot_branch_weights(self.history, self.run_dir / "branch_weights.png")

        if self.best_path.exists():
            checkpoint = load_checkpoint(self.best_path)
            self.model.load_state_dict(checkpoint["model_state"])
            self.logger.info(
                "Restored best checkpoint from epoch %d (%s=%.4f).",
                checkpoint.get("epoch", self.best_epoch),
                self.monitor,
                float(checkpoint.get("best_metric", self.best_metric)),
            )
        return self.history
