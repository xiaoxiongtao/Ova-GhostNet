"""Parameter/FLOP/latency profiling for lightweight-model comparisons."""

from __future__ import annotations

import io
import time
from typing import Any, Sequence

import torch
import torch.nn as nn

from ..models.registry import count_parameters


def estimate_flops(
    model: nn.Module,
    input_size: Sequence[int] = (3, 224, 224),
    device: str | torch.device = "cpu",
) -> tuple[float | None, str | None]:
    """Estimate FLOPs with fvcore (preferred) or thop.

    Returns ``(flops, tool)``. fvcore's convention is used unchanged; when thop
    is the only option its MAC count is multiplied by 2.
    """
    model = model.to(device).eval()
    dummy = torch.randn(1, *input_size, device=device)
    try:
        from fvcore.nn import FlopCountAnalysis

        analysis = FlopCountAnalysis(model, dummy)
        analysis.unsupported_ops_warnings(False)
        analysis.uncalled_modules_warnings(False)
        return float(analysis.total()), "fvcore"
    except Exception:
        pass
    try:
        import thop

        macs, _ = thop.profile(model, inputs=(dummy,), verbose=False)
        return float(macs) * 2.0, "thop(x2)"
    except Exception:
        return None, None


def model_size_mb(model: nn.Module) -> float:
    buffer = io.BytesIO()
    torch.save(model.state_dict(), buffer)
    return buffer.getbuffer().nbytes / (1024**2)


def _infer(model: nn.Module, dummy: torch.Tensor) -> None:
    with torch.no_grad():
        model(dummy)


def benchmark_latency(
    model: nn.Module,
    input_size: Sequence[int] = (3, 224, 224),
    device: str | torch.device = "cpu",
    batch_size: int = 1,
    warmup: int = 10,
    runs: int = 50,
) -> dict[str, float]:
    """Measure per-image latency and peak memory for inference."""
    device = torch.device(device)
    model = model.to(device).eval()
    dummy = torch.randn(batch_size, *input_size, device=device)

    for _ in range(max(warmup, 0)):
        _infer(model, dummy)

    latencies_ms: list[float] = []
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        for _ in range(runs):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            _infer(model, dummy)
            end.record()
            torch.cuda.synchronize(device)
            latencies_ms.append(start.elapsed_time(end))
        peak_memory = torch.cuda.max_memory_allocated(device) / (1024**2)
    else:
        for _ in range(runs):
            start = time.perf_counter()
            _infer(model, dummy)
            latencies_ms.append((time.perf_counter() - start) * 1000.0)
        peak_memory = float("nan")

    per_image = [value / batch_size for value in latencies_ms]
    mean = float(sum(per_image) / len(per_image))
    variance = sum((value - mean) ** 2 for value in per_image) / len(per_image)
    return {
        "latency_ms_per_image": mean,
        "latency_ms_std": variance**0.5,
        "throughput_images_per_s": 1000.0 / mean if mean > 0 else float("nan"),
        "peak_memory_mb": peak_memory,
        "batch_size": batch_size,
    }


def profile_model(
    model: nn.Module,
    input_size: Sequence[int] = (3, 224, 224),
    device: str | torch.device = "cpu",
    batch_size: int = 1,
    warmup: int = 10,
    runs: int = 50,
    compute_flops: bool = True,
) -> dict[str, Any]:
    """Collect parameters, FLOPs, latency, memory, and file size."""
    parameters = count_parameters(model)
    flops, flops_tool = (
        estimate_flops(model, input_size, device) if compute_flops else (None, None)
    )
    latency = benchmark_latency(
        model,
        input_size=input_size,
        device=device,
        batch_size=batch_size,
        warmup=warmup,
        runs=runs,
    )
    result: dict[str, Any] = {
        "parameters": parameters,
        "parameters_m": parameters / 1e6,
        "flops": flops,
        "flops_g": flops / 1e9 if flops is not None else float("nan"),
        "flops_tool": flops_tool,
        # fvcore's "flops" is counted as MACs (1 MAC = 1 flop); thop(x2) is 2*MACs.
        "macs_g": (
            flops / 1e9
            if flops is not None and flops_tool == "fvcore"
            else (flops / 2e9 if flops is not None else float("nan"))
        ),
        "model_size_mb": model_size_mb(model),
        "device": str(device),
        "input_size": "x".join(str(value) for value in input_size),
    }
    result.update(latency)
    return result
