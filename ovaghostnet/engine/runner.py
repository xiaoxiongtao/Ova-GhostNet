"""End-to-end training job: data -> model -> training -> evaluation -> summary."""

from __future__ import annotations

import logging
import shutil
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch

from ..data.datasets import build_dataloaders
from ..models.registry import build_model, count_parameters, get_input_size
from ..utils.config import apply_override, resolve_path
from ..utils.logging import setup_logger
from ..utils.reporting import ResultsWriter
from ..utils.seed import set_seed
from .evaluator import evaluate_and_report
from .metrics import format_metrics
from .trainer import Trainer, load_checkpoint


def default_run_name(config: Mapping[str, Any], seed: int) -> str:
    experiment = config.get("meta", {}).get("experiment", "run")
    return f"{experiment}/seed{seed}"


def resolve_run_dir(config: Mapping[str, Any], run_name: str) -> Path:
    return resolve_path(config["output"]["root"]) / "runs" / config["dataset"] / run_name


def run_training_job(
    config: dict[str, Any],
    run_name: str | None = None,
    seed: int | None = None,
    resume: str | Path | None = None,
    overwrite: bool = False,
    logger: logging.Logger | None = None,
    evaluate_splits: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Train, evaluate the best checkpoint, and write ``metrics.json``."""
    seed = int(seed if seed is not None else config.get("seed", 42))
    config["seed"] = seed
    set_seed(seed, deterministic=bool(config["train"].get("deterministic", False)))

    run_name = run_name or default_run_name(config, seed)
    run_dir = resolve_run_dir(config, run_name)

    if run_dir.exists() and any(run_dir.iterdir()):
        if resume is None:
            if not overwrite:
                raise FileExistsError(
                    f"Run directory already exists: {run_dir}\n"
                    "Use --overwrite, choose another --run-name, or resume with --resume."
                )
            shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    logger = logger or setup_logger("ovaghostnet", log_file=run_dir / "train.log")
    writer = ResultsWriter(run_dir)
    writer.save_config(config)

    started = time.perf_counter()
    logger.info("=" * 78)
    logger.info("Run        : %s", run_name)
    logger.info("Dataset    : %s", config["dataset"])
    logger.info("Model      : %s", config["model"].get("name"))
    logger.info("Seed       : %d", seed)
    logger.info("Run dir    : %s", run_dir)

    input_size = get_input_size(config["model"], config["data"].get("input_size", 224))
    data = build_dataloaders(config, input_size=input_size, seed=seed)
    logger.info("Classes    : %s", data.class_names)
    logger.info("Counts     : %s", data.class_counts)
    logger.info(
        "Class wts  : %s",
        ", ".join(
            f"{name}={weight:.3f}"
            for name, weight in zip(data.class_names, data.class_weights)
        ),
    )

    expected_classes = int(config["data"].get("num_classes", len(data.class_names)))
    if expected_classes != len(data.class_names):
        raise ValueError(
            f"Dataset config expects {expected_classes} classes but found "
            f"{len(data.class_names)} folders."
        )

    model = build_model(config["model"], num_classes=len(data.class_names))
    logger.info("Parameters : %s", f"{count_parameters(model):,}")
    logger.info("Input size : %d", input_size)

    trainer = Trainer(config, model, data, run_dir, logger=logger, writer=writer)
    if resume is not None:
        resume_path = (
            trainer.last_path if str(resume) in ("auto", "last") else Path(resume)
        )
        if not resume_path.exists():
            raise FileNotFoundError(f"Resume checkpoint not found: {resume_path}")
        trainer.resume_from(resume_path)

    history = trainer.train()
    logger.info("Training finished in %.1fs", time.perf_counter() - started)

    splits = list(evaluate_splits or config.get("eval", {}).get("splits", ["val", "test"]))
    evaluations: dict[str, Any] = {}
    amp = bool(config["train"].get("amp", True))
    for split in splits:
        if split not in data.loaders:
            logger.warning("Split '%s' not available; skipping.", split)
            continue
        logger.info("Evaluating split '%s'...", split)
        metrics = evaluate_and_report(
            model,
            data.loaders[split],
            data.class_names,
            run_dir / "eval" / split,
            config=config,
            split_name=split,
            amp=amp,
            save_predictions=bool(config["output"].get("save_predictions", True)),
            save_plots=bool(config["output"].get("save_plots", True)),
        )
        evaluations[split] = metrics
        logger.info("Metrics (%s):\n%s", split, format_metrics(metrics))

    summary: dict[str, Any] = {
        "run": {
            "run_name": run_name,
            "run_dir": str(run_dir),
            "experiment": config.get("meta", {}).get("experiment"),
            "dataset": config["dataset"],
            "model": config["model"].get("name"),
            "model_config": config["model"],
            "seed": seed,
            "parameters": count_parameters(model),
            "input_size": input_size,
            "class_names": data.class_names,
            "class_counts": data.class_counts,
        },
        "best": {
            "epoch": trainer.best_epoch,
            "monitor": trainer.monitor,
            "value": trainer.best_metric,
        },
        "metrics": evaluations,
        "history": {
            "epochs_completed": len(history),
            "csv": str(run_dir / "history.csv"),
            "jsonl": str(run_dir / "history.jsonl"),
        },
        "artifacts": {
            "config": str(run_dir / "config.yaml"),
            "train_log": str(run_dir / "train.log"),
            "training_curves": str(run_dir / "training_curves.png"),
            "branch_weights": (
                str(run_dir / "branch_weights.png")
                if (run_dir / "branch_weights.png").exists()
                else None
            ),
            "best_checkpoint": (
                str(trainer.best_path) if trainer.best_path.exists() else None
            ),
        },
        "elapsed_seconds": round(time.perf_counter() - started, 2),
    }
    writer.save_json("metrics.json", summary)
    logger.info("Run complete. Summary: %s", run_dir / "metrics.json")
    return summary


def evaluate_checkpoint(
    checkpoint_path: str | Path,
    split: str = "test",
    output_dir: str | Path | None = None,
    config_overrides: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Rebuild a model from a checkpoint and evaluate one split."""
    checkpoint = load_checkpoint(checkpoint_path)
    config = checkpoint.get("config")
    if config is None:
        raise ValueError(f"Checkpoint has no embedded config: {checkpoint_path}")
    for expression in config_overrides or []:
        apply_override(config, expression)

    seed = int(config.get("seed", 42))
    set_seed(seed)
    output_dir = (
        Path(output_dir)
        if output_dir
        else Path(checkpoint_path).parent.parent / "eval" / split
    )
    logger = setup_logger("ovaghostnet", log_file=output_dir / "eval.log")

    input_size = get_input_size(config["model"], config["data"].get("input_size", 224))
    data = build_dataloaders(config, input_size=input_size, seed=seed)
    if split not in data.loaders:
        raise ValueError(f"Split '{split}' not available. Options: {list(data.loaders)}")

    model = build_model(config["model"], num_classes=len(data.class_names))
    model.load_state_dict(checkpoint["model_state"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)

    metrics = evaluate_and_report(
        model,
        data.loaders[split],
        data.class_names,
        output_dir,
        config=config,
        split_name=split,
        amp=bool(config["train"].get("amp", True)),
    )
    logger.info("Metrics (%s):\n%s", split, format_metrics(metrics))
    return metrics
