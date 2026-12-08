"""Benchmark parameters, FLOPs, latency, memory, and model size.

Examples
--------
python -m scripts.benchmark_efficiency --dataset ovarian5
python -m scripts.benchmark_efficiency --dataset pcos --batch-sizes 1 32 --device cpu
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
from ovaghostnet.utils.config import CONFIG_ROOT, load_yaml, resolve_path
from ovaghostnet.utils.logging import setup_logger


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", default="ovarian5", choices=["pcos", "ovarian5"])
    parser.add_argument("--models", nargs="+", default=list(DEFAULT_COMPARISON_MODELS))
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
    return {"name": name}


def main() -> int:
    args = parse_args()
    logger = setup_logger("benchmark_efficiency")
    defaults = load_yaml(CONFIG_ROOT / "defaults.yaml")
    dataset_cfg = load_yaml(CONFIG_ROOT / "datasets" / f"{args.dataset}.yaml")
    num_classes = int(dataset_cfg["num_classes"])

    devices: list[str] = []
    for device in args.device:
        if device == "cuda" and not torch.cuda.is_available():
            logger.warning("CUDA requested but unavailable; skipping.")
            continue
        devices.append(device)
    if not devices:
        logger.error("No profiling device available.")
        return 1

    rows: list[dict] = []
    for name in args.models:
        model_config = model_config_for(name, defaults)
        input_size = args.input_size or get_input_size(
            model_config, int(dataset_cfg.get("input_size", 224))
        )
        try:
            model = build_model(model_config, num_classes=num_classes)
        except Exception as error:
            logger.error("Could not build %s: %r", name, error)
            continue

        parameters = count_parameters(model)
        flops, flops_tool = (
            (None, None)
            if args.no_flops
            else estimate_flops(model, (3, input_size, input_size), device="cpu")
        )
        size_mb = model_size_mb(model)
        logger.info(
            "%-22s params=%s flops=%s (%s)",
            name,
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
                        "model": name,
                        "dataset": args.dataset,
                        "device": device,
                        "batch_size": batch_size,
                        "input_size": input_size,
                        "parameters": parameters,
                        "parameters_m": parameters / 1e6,
                        "flops": flops,
                        "flops_g": flops / 1e9 if flops else float("nan"),
                        "flops_tool": flops_tool,
                        "macs_g": flops / 2e9 if flops else float("nan"),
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
    output = (
        resolve_path(args.output)
        if args.output
        else resolve_path("outputs/tables") / f"efficiency_{args.dataset}.csv"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output, index=False, encoding="utf-8")
    logger.info("Wrote %s", output)

    display = frame[frame["batch_size"] == min(args.batch_sizes)]
    columns = [
        "model",
        "device",
        "parameters_m",
        "flops_g",
        "latency_ms_per_image",
        "latency_ms_std",
        "peak_memory_mb",
        "model_size_mb",
    ]
    print("\n" + display[columns].to_markdown(index=False, floatfmt=".3f"))
    if args.no_flops:
        print("\nFLOPs disabled (--no-flops).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
