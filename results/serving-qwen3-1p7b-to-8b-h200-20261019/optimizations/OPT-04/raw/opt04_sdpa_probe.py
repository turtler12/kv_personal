#!/usr/bin/env python3
"""Profile PyTorch SDPA backends for the pinned Qwen3-8B one-token GQA shape."""

from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from contextlib import nullcontext
from pathlib import Path
from typing import Any


def percentile(values: list[float], quantile: float) -> float:
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round((len(ordered) - 1) * quantile)))
    return float(ordered[index])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repetitions", type=int, default=100)
    args = parser.parse_args()

    import torch
    import torch.nn.functional as functional
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from torch.profiler import ProfilerActivity, profile

    torch.manual_seed(1)
    device = torch.device("cuda:0")
    dtype = torch.bfloat16
    lengths = (32, 256, 1024, 4096, 13350, 32768)
    backends: list[tuple[str, Any]] = [
        ("auto", None),
        ("flash", SDPBackend.FLASH_ATTENTION),
        ("cudnn", SDPBackend.CUDNN_ATTENTION),
        ("efficient", SDPBackend.EFFICIENT_ATTENTION),
        ("math", SDPBackend.MATH),
    ]
    result: dict[str, Any] = {
        "schema_version": 1,
        "environment": {
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(device),
            "capability": list(torch.cuda.get_device_capability(device)),
            "dtype": str(dtype),
            "q_heads": 32,
            "kv_heads": 8,
            "head_dim": 128,
            "query_length": 1,
        },
        "lengths": {},
    }

    for length in lengths:
        q = torch.randn(1, 32, 1, 128, dtype=dtype, device=device)
        k = torch.randn(1, 8, length, 128, dtype=dtype, device=device)
        v = torch.randn(1, 8, length, 128, dtype=dtype, device=device)
        reference = None
        length_result: dict[str, Any] = {}
        for name, backend in backends:
            context = nullcontext() if backend is None else sdpa_kernel([backend])
            try:
                with context:
                    for _ in range(10):
                        output = functional.scaled_dot_product_attention(
                            q, k, v, is_causal=False, enable_gqa=True
                        )
                    torch.cuda.synchronize(device)
                    samples = []
                    for _ in range(args.repetitions):
                        start = torch.cuda.Event(enable_timing=True)
                        end = torch.cuda.Event(enable_timing=True)
                        start.record()
                        output = functional.scaled_dot_product_attention(
                            q, k, v, is_causal=False, enable_gqa=True
                        )
                        end.record()
                        end.synchronize()
                        samples.append(float(start.elapsed_time(end)))
                output_cpu = output.float().cpu()
                if reference is None:
                    reference = output_cpu
                    max_abs = 0.0
                    mean_abs = 0.0
                else:
                    delta = (output_cpu - reference).abs()
                    max_abs = float(delta.max())
                    mean_abs = float(delta.mean())
                length_result[name] = {
                    "status": "ok",
                    "cuda_ms": {
                        "p50": float(statistics.median(samples)),
                        "p95": percentile(samples, 0.95),
                        "mean": float(statistics.fmean(samples)),
                    },
                    "max_abs_vs_auto": max_abs,
                    "mean_abs_vs_auto": mean_abs,
                }
            except Exception as exc:
                length_result[name] = {
                    "status": "error",
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                }

        kernel_totals: dict[str, float] = defaultdict(float)
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            functional.scaled_dot_product_attention(q, k, v, is_causal=False, enable_gqa=True)
        torch.cuda.synchronize(device)
        for event in prof.events():
            if str(event.device_type).endswith("CUDA"):
                duration = float(getattr(event, "device_time_total", 0.0) or 0.0)
                kernel_totals[event.name] += duration
        length_result["auto_profile_cuda_events_us"] = [
            {"name": name, "total_us": total}
            for name, total in sorted(kernel_totals.items(), key=lambda item: item[1], reverse=True)[:20]
        ]
        result["lengths"][str(length)] = length_result
        print(json.dumps({"length": length, "result": length_result}), flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
