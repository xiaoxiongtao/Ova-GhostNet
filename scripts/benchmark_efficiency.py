"""Benchmark parameters, FLOPs/MACs, latency, memory, and model size.

Examples
--------
python -m scripts.benchmark_efficiency --dataset ovarian5
python -m scripts.benchmark_efficiency --dataset pcos --batch-sizes 1 32 --device cpu
python -m scripts.benchmark_efficiency --dataset ovarian5 \
    --config configs/experiments/lite_edge_ovarian5.yaml --batch-sizes 1 32 --device cpu cuda
python -m scripts.benchmark_efficiency --dataset ovarian5 --models ova_ghostnet \
    --set model.width_mult=0.75 --set data.input_size=224
"""

from __future__ import annotations

import argparse
import sys

import pandas as pd
import torch

from ovaghostnet.engine.efficiency import benchmark_latency, estimate_flops, model_size_mb
from ovaghostnet.models.registry import (
    DEFAULT_COMPARISON_MODELS,
    build_model,
    count_parameters,
    get_input_size,
)
from ovaghostnet.utils.config import (
    CONFIG_ROOT,
    apply_override,
    load_config,
    load_yaml,
    resolve_path,
)
from ovaghostnet.utils.logging import setup_logger
from ovaghostnet.utils.reporting import frame_to_markdown


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--dataset",
        default=None,
        choices=["pcos", "ovarian5"],
        help="Dataset config; defaults to ovarian5 (or the experiment file's dataset).",
    )
    parser.add_argument("--models", nargs="+", default=list(DEFAULT_COMPARISON_MODELS))
    parser.add_argument(
        "--config",
        default=None,
        help="Experiment YAML; benchmark its model config (ignores --models).",
    )
    parser.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Override model/data config, e.g. model.width_mult=0.75. Repeatable.",
    )
    parser.add_argument(
        "--device", nargs="+", default=["cpu"], choices=["cpu", "cuda"], help="Devices to profile."
    )
    parser.add_argument("--batch-sizes", nargs="+", type=int, default=[1])
    parser.add_argument("--runs", type=int, default=30)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--input-size", type=int, default=None)
    parser.add_argument(
        "--output", default=None, help="CSV path (default: outputs/tables/efficiency_<dataset>.csv)."
    )
    parser.add_argument("--no-flops", action="store_true", help="Skip FLOPs estimation.")
    return parser.parse_args()


def model_config_for(name: str, defaults: dict) -> dict:
    if name == "ova_ghostnet":
        config = dict(defaults["model"])
        config["name"] = "ova_ghostnet"
        return config
    config: dict = {"name": name}
    if name == "ghostnet":
        config["width_mult"] = defaults["model"].get("width_mult", 1.0)
    return config


def macs_from_result(flops: float | None, tool: str | None) -> float:
    """fvcore reports MACs as ``flops``; thop(x2) reports true FLOPs."""
    if flops is None:
        return float("nan")
    return flops / 1e9 if tool == "fvcore" else flops / 2e9


def build_jobs(
    args: argparse.Namespace, defaults: dict, dataset_cfg: dict, dataset_name: str
) -> tuple[list[tuple[dict, int, str]], int]:
    """Return ``(jobs, num_classes)`` where each job is
    ``(model_config, default_input_size, dataset)``."""
    if args.config:
        config = load_config(args.config, dataset=args.dataset, overrides=args.set)
        input_size = int(config["data"].get("input_size", 224))
        num_classes = len(config["data"]["class_names"])
        return [(dict(config["model"]), input_size, str(config["dataset"]))], num_classes

    jobs: list[tuple[dict, int, str]] = []
    dataset_input_size = int(dataset_cfg.get("input_size", 224))
    for name in args.models:
        model_config = model_config_for(name, defaults)
        wrapper: dict = {"model": model_config}
        for expression in args.set:
            apply_override(wrapper, expression)
        data_override = wrapper.get("data") or {}
        input_size = int(data_override.get("input_size", dataset_input_size))
        jobs.append((model_config, input_size, dataset_name))
    return jobs, int(dataset_cfg["num_classes"])


def main() -> int:
    args = parse_args()
    logger = setup_logger("benchmark_efficiency")
    defaults = load_yaml(CONFIG_ROOT / "defaults.yaml")
    dataset_name = args.dataset or "ovarian5"
    dataset_cfg = load_yaml(CONFIG_ROOT / "datasets" / f"{dataset_name}.yaml")

    devices: list[str] = []
    for device in args.device:
        if device == "cuda" and not torch.cuda.is_available():
            logger.warning("CUDA requested but unavailable; skipping.")
            continue
        devices.append(device)
    if not devices:
        logger.error("No profiling device available.")
        return 1

    jobs, num_classes = build_jobs(args, defaults, dataset_cfg, dataset_name)
    rows: list[dict] = []
    for model_config, default_input_size, job_dataset in jobs:
        input_size = args.input_size or get_input_size(model_config, default_input_size)
        try:
            model = build_model(model_config, num_classes=num_classes)
        except Exception as error:
            logger.error("Could not build %s: %r", model_config.get("name"), error)
            continue

        parameters = count_parameters(model)
        flops, flops_tool = (
            (None, None)
            if args.no_flops
            else estimate_flops(model, (3, input_size, input_size), device="cpu")
        )
        size_mb = model_size_mb(model)
        logger.info(
            "%-22s width=%.3f input=%d params=%s flops=%s (%s)",
            model_config.get("name"),
            float(model_config.get("width_mult", 1.0)),
            input_size,
            f"{parameters:,}",
            f"{flops / 1e9:.4f} G" if flops else "n/a",
            flops_tool,
        )

        for device in devices:
            for batch_size in args.batch_sizes:
                latency = benchmark_latency(
                    model,
                    input_size=(3, input_size, input_size),
                    device=device,
                    batch_size=batch_size,
                    warmup=args.warmup,
                    runs=args.runs,
                )
                rows.append(
                    {
                        "model": model_config.get("name"),
                        "dataset": job_dataset,
                        "device": device,
                        "batch_size": batch_size,
                        "input_size": input_size,
                        "width_mult": float(model_config.get("width_mult", 1.0)),
                        "use_cslf": model_config.get("use_cslf"),
                        "cslf_dim": model_config.get("cslf_dim"),
                        "cslf_weighting": model_config.get("cslf_weighting"),
                        "cslf_align": model_config.get("cslf_align"),
                        "parameters": parameters,
                        "parameters_m": parameters / 1e6,
                        "flops": flops,
                        "flops_g": flops / 1e9 if flops else float("nan"),
                        "flops_tool": flops_tool,
                        # fvcore counts MACs as "flops"; thop(x2) returns 2*MACs.
                        "macs_g": macs_from_result(flops, flops_tool),
                        "model_size_mb": size_mb,
                        **latency,
                    }
                )
                logger.info(
                    "  %-5s bs=%-3d latency=%.3f+/-%.3f ms/img throughput=%.1f img/s",
                    device,
                    batch_size,
                    latency["latency_ms_per_image"],
                    latency["latency_ms_std"],
                    latency["throughput_images_per_s"],
                )
        del model

    if not rows:
        logger.error("No models were profiled.")
        return 1

    frame = pd.DataFrame(rows)
    output_dataset = jobs[0][2]
    output = (
        resolve_path(args.output)
        if args.output
        else resolve_path("outputs/tables") / f"efficiency_{output_dataset}.csv"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output, index=False, encoding="utf-8")
    logger.info("Wrote %s", output)

    display = frame[frame["batch_size"] == min(args.batch_sizes)]
    columns = [
        "model",
        "width_mult",
        "input_size",
        "device",
        "parameters_m",
        "macs_g",
        "latency_ms_per_image",
        "latency_ms_std",
        "peak_memory_mb",
        "model_size_mb",
    ]
    print("\n" + frame_to_markdown(display[columns], floatfmt=".3f"))
    print(
        "\nNote: fvcore's 'flops' is counted as MACs (1 MAC = 1 flop in fvcore). "
        "Use macs_g for cross-paper comparisons and state the tool in the paper."
    )
    if args.no_flops:
        print("\nFLOPs disabled (--no-flops).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
