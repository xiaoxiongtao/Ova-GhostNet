"""Export a model to ONNX and benchmark it with ONNX Runtime.

This is the deployment-side complement to ``scripts.benchmark_efficiency``:
PyTorch eager timing is dominated by Python/kernel-launch overhead for a tiny
model, while edge runtimes fuse and quantize the graph.  The script reports
FP32 ONNX Runtime latency, and optionally weights-only INT8 quantization.

Examples
--------
python -m scripts.benchmark_deployment \
    --config configs/experiments/lite_edge_ovarian5.yaml \
    --checkpoint outputs/runs/ovarian5/lite_edge_ovarian5/seed42/checkpoints/best.pt

python -m scripts.benchmark_deployment \
    --config configs/experiments/lite_edge_ovarian5.yaml \
    --provider cuda --int8 --runs 100
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ovaghostnet.engine.trainer import load_checkpoint
from ovaghostnet.models.registry import build_model, count_parameters
from ovaghostnet.utils.config import load_config, resolve_path
from ovaghostnet.utils.logging import setup_logger
from ovaghostnet.utils.reporting import frame_to_markdown


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, help="Experiment YAML (defines the model).")
    parser.add_argument("--dataset", default=None, help="Override the experiment's dataset.")
    parser.add_argument("--checkpoint", default=None, help="Optional best.pt/last.pt to load.")
    parser.add_argument("--input-size", type=int, default=None)
    parser.add_argument("--provider", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--runs", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--int8", action="store_true", help="Also benchmark weights-only INT8.")
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--onnx", default=None, help="ONNX output path.")
    parser.add_argument("--output", default=None, help="CSV output path.")
    return parser.parse_args()


def export_onnx(model: torch.nn.Module, path: Path, input_size: int, opset: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.randn(1, 3, input_size, input_size)
    kwargs = dict(
        input_names=["input"],
        output_names=["logits"],
        opset_version=opset,
        do_constant_folding=True,
    )
    try:
        torch.onnx.export(model, dummy, str(path), dynamo=False, **kwargs)
    except TypeError:  # torch < 2.5 has no ``dynamo`` argument
        torch.onnx.export(model, dummy, str(path), **kwargs)


def ort_session(path: Path, provider: str):
    import onnxruntime as ort

    available = ort.get_available_providers()
    providers = []
    if provider == "cuda" and "CUDAExecutionProvider" in available:
        providers.append("CUDAExecutionProvider")
    providers.append("CPUExecutionProvider")
    return ort.InferenceSession(str(path), providers=providers)


def benchmark_session(session, input_name: str, x: np.ndarray, warmup: int, runs: int) -> dict:
    for _ in range(max(warmup, 0)):
        session.run(None, {input_name: x})

    latencies: list[float] = []
    for _ in range(max(runs, 1)):
        start = time.perf_counter()
        session.run(None, {input_name: x})
        latencies.append((time.perf_counter() - start) * 1000.0)

    latencies.sort()
    mean = statistics.mean(latencies)
    return {
        "latency_ms_per_image": mean,
        "latency_ms_std": statistics.pstdev(latencies) if len(latencies) > 1 else 0.0,
        "latency_ms_p50": statistics.median(latencies),
        "latency_ms_p95": latencies[max(0, int(0.95 * len(latencies)) - 1)],
        "throughput_images_per_s": 1000.0 / mean if mean > 0 else float("nan"),
    }


def main() -> int:
    args = parse_args()
    logger = setup_logger("benchmark_deployment")
    config = load_config(args.config, dataset=args.dataset)
    input_size = int(args.input_size or config["data"].get("input_size", 224))
    num_classes = len(config["data"]["class_names"])

    model = build_model(config["model"], num_classes=num_classes).eval()
    if args.checkpoint:
        checkpoint = load_checkpoint(args.checkpoint, map_location="cpu")
        try:
            model.load_state_dict(checkpoint["model_state"])
        except RuntimeError as error:
            logger.error(
                "Checkpoint does not match the config architecture. Use the "
                "config that produced this checkpoint. (%r)",
                error,
            )
            return 1
        logger.info("Loaded checkpoint: %s", args.checkpoint)
    parameters = count_parameters(model)
    logger.info(
        "Model %s | params=%s | input=%d | width=%.3f",
        config["model"].get("name"),
        f"{parameters:,}",
        input_size,
        float(config["model"].get("width_mult", 1.0)),
    )

    stem = Path(args.config).stem
    onnx_path = (
        resolve_path(args.onnx)
        if args.onnx
        else resolve_path("outputs/deploy") / f"{stem}_{input_size}.onnx"
    )

    try:
        export_onnx(model, onnx_path, input_size, args.opset)
    except ImportError as error:
        logger.error(
            "ONNX export requires the 'onnx' package. Install with "
            "`pip install -r requirements-deploy.txt`. (%r)",
            error,
        )
        return 1
    logger.info("Exported %s (%.3f MB)", onnx_path, onnx_path.stat().st_size / (1024**2))

    try:
        session = ort_session(onnx_path, args.provider)
    except ImportError as error:
        logger.error(
            "ONNX Runtime is not installed. Install with "
            "`pip install -r requirements-deploy.txt`. (%r)",
            error,
        )
        return 1

    input_name = session.get_inputs()[0].name
    x = np.random.randn(1, 3, input_size, input_size).astype(np.float32)

    rows: list[dict] = []

    def record(precision: str, session, size_mb: float) -> None:
        metrics = benchmark_session(session, input_name, x, args.warmup, args.runs)
        rows.append(
            {
                "model": config["model"].get("name"),
                "dataset": config["dataset"],
                "width_mult": float(config["model"].get("width_mult", 1.0)),
                "input_size": input_size,
                "parameters": parameters,
                "precision": precision,
                "providers": ",".join(session.get_providers()),
                "onnx_size_mb": size_mb,
                **metrics,
            }
        )
        logger.info(
            "  %-5s %-20s latency=%.3f ms (p95 %.3f) throughput=%.1f img/s",
            precision,
            ",".join(session.get_providers()),
            metrics["latency_ms_per_image"],
            metrics["latency_ms_p95"],
            metrics["throughput_images_per_s"],
        )

    record("fp32", session, onnx_path.stat().st_size / (1024**2))

    if args.int8:
        try:
            from onnxruntime.quantization import QuantType, quantize_dynamic
        except ImportError:
            logger.warning("onnxruntime.quantization unavailable; skipping INT8.")
        else:
            int8_path = onnx_path.with_name(onnx_path.stem + "_int8.onnx")
            try:
                quantize_dynamic(
                    str(onnx_path), str(int8_path), weight_type=QuantType.QInt8
                )
            except Exception as error:  # quantizer/opset incompatibilities
                logger.warning("INT8 quantization failed: %r", error)
            else:
                logger.info(
                    "Quantized (weights-only) -> %s (%.3f MB). Note: dynamic INT8 "
                    "mainly accelerates MatMul/Gemm; Conv speedups need static QDQ/QAT.",
                    int8_path,
                    int8_path.stat().st_size / (1024**2),
                )
                record(
                    "int8",
                    ort_session(int8_path, args.provider),
                    int8_path.stat().st_size / (1024**2),
                )

    frame = pd.DataFrame(rows)
    output = (
        resolve_path(args.output)
        if args.output
        else resolve_path("outputs/tables") / f"deployment_{config['dataset']}_{stem}.csv"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output, index=False, encoding="utf-8")
    logger.info("Wrote %s", output)
    print("\n" + frame_to_markdown(frame, floatfmt=".3f"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
