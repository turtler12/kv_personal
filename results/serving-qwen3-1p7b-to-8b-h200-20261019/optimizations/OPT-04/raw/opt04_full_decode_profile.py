#!/usr/bin/env python3
"""Profile a full pinned Qwen3-8B one-token DynamicCache decode step on H200."""

from __future__ import annotations

import argparse
import gc
import json
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any


def category(name: str) -> str:
    lowered = name.lower()
    if "flash_fwd" in lowered or "fmha" in lowered or "attention" in lowered:
        return "attention"
    if "gemm" in lowered or "cublas" in lowered or "cutlass" in lowered:
        return "gemm"
    if "cat" in lowered or "copy" in lowered:
        return "copy_or_cat"
    if "rms" in lowered or "norm" in lowered:
        return "normalization"
    if "rope" in lowered or "rotary" in lowered:
        return "rope"
    return "other"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repetitions", type=int, default=20)
    args = parser.parse_args()

    import torch
    from torch.profiler import ProfilerActivity, profile

    from kvt.cache_adapter import create_dynamic_cache
    from kvt.registry import load_model

    loaded = load_model("8B", device="cuda:0", dtype="bfloat16", local_files_only=True)
    model = loaded.model.eval().requires_grad_(False)
    device = next(model.parameters()).device
    config = model.config
    result: dict[str, Any] = {
        "schema_version": 1,
        "environment": {
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(device),
            "attention_implementation": config._attn_implementation,
            "layers": config.num_hidden_layers,
            "q_heads": config.num_attention_heads,
            "kv_heads": config.num_key_value_heads,
            "head_dim": config.head_dim,
            "dtype": str(next(model.parameters()).dtype),
        },
        "lengths": {},
    }

    for length in (32, 1024, 13350):
        legacy = tuple(
            (
                torch.zeros(1, config.num_key_value_heads, length, config.head_dim, dtype=torch.bfloat16, device=device),
                torch.zeros(1, config.num_key_value_heads, length, config.head_dim, dtype=torch.bfloat16, device=device),
            )
            for _ in range(config.num_hidden_layers)
        )
        cache = create_dynamic_cache(legacy)
        token = torch.tensor([[1]], dtype=torch.long, device=device)
        position = torch.tensor([length], dtype=torch.long, device=device)

        with torch.inference_mode():
            output = model(
                input_ids=token,
                past_key_values=cache,
                cache_position=position,
                position_ids=position.unsqueeze(0),
                use_cache=True,
                logits_to_keep=1,
            )
        cache = output.past_key_values
        torch.cuda.synchronize(device)

        prof_position = torch.tensor([length + 1], dtype=torch.long, device=device)
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            with torch.inference_mode():
                output = model(
                    input_ids=token,
                    past_key_values=cache,
                    cache_position=prof_position,
                    position_ids=prof_position.unsqueeze(0),
                    use_cache=True,
                    logits_to_keep=1,
                )
        cache = output.past_key_values
        torch.cuda.synchronize(device)

        kernel_totals: dict[str, float] = defaultdict(float)
        category_totals: dict[str, float] = defaultdict(float)
        for event in prof.events():
            if not str(event.device_type).endswith("CUDA"):
                continue
            duration = float(getattr(event, "device_time_total", 0.0) or 0.0)
            kernel_totals[event.name] += duration
            category_totals[category(event.name)] += duration
        total_kernel_us = sum(kernel_totals.values())

        samples = []
        for offset in range(args.repetitions):
            step_position = torch.tensor([length + 2 + offset], dtype=torch.long, device=device)
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            with torch.inference_mode():
                output = model(
                    input_ids=token,
                    past_key_values=cache,
                    cache_position=step_position,
                    position_ids=step_position.unsqueeze(0),
                    use_cache=True,
                    logits_to_keep=1,
                )
            end.record()
            end.synchronize()
            samples.append(float(start.elapsed_time(end)))
            cache = output.past_key_values

        length_result = {
            "decode_forward_cuda_ms": {
                "p50": float(statistics.median(samples)),
                "p95": float(sorted(samples)[round(0.95 * (len(samples) - 1))]),
                "mean": float(statistics.fmean(samples)),
            },
            "profile_total_kernel_us": total_kernel_us,
            "category_us": dict(sorted(category_totals.items(), key=lambda item: item[1], reverse=True)),
            "category_share_pct": {
                key: (value / total_kernel_us * 100.0 if total_kernel_us else 0.0)
                for key, value in sorted(category_totals.items(), key=lambda item: item[1], reverse=True)
            },
            "top_cuda_kernels": [
                {"name": name, "total_us": duration, "category": category(name)}
                for name, duration in sorted(kernel_totals.items(), key=lambda item: item[1], reverse=True)[:30]
            ],
        }
        result["lengths"][str(length)] = length_result
        print(json.dumps({"length": length, "result": length_result}), flush=True)

        del cache, legacy, output, token, position, prof_position
        gc.collect()
        torch.cuda.empty_cache()

    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
