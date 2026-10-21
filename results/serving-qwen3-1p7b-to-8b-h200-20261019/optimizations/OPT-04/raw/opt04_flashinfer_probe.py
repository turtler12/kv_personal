from __future__ import annotations

import json
import math
import os
import statistics
import time
from pathlib import Path

import torch
import torch.nn.functional as F

os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0")
import flashinfer

LENGTHS = (32, 256, 1024, 4096, 13350, 32768)
WARMUPS = 20
REPETITIONS = 100
DTYPE = torch.bfloat16
DEVICE = "cuda:0"
NUM_Q_HEADS = 32
NUM_KV_HEADS = 8
HEAD_DIM = 128
SM_SCALE = 1.0 / math.sqrt(HEAD_DIM)


def percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    index = (len(ordered) - 1) * q
    lower = int(index)
    upper = min(lower + 1, len(ordered) - 1)
    weight = index - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def cuda_timings(callable_) -> list[float]:
    for _ in range(WARMUPS):
        callable_()
    torch.cuda.synchronize()
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(REPETITIONS)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(REPETITIONS)]
    for start, end in zip(starts, ends):
        start.record()
        callable_()
        end.record()
    torch.cuda.synchronize()
    return [float(start.elapsed_time(end)) for start, end in zip(starts, ends)]


def summarize(values: list[float]) -> dict[str, float]:
    return {
        "p50_ms": percentile(values, 0.50),
        "p95_ms": percentile(values, 0.95),
        "mean_ms": statistics.fmean(values),
        "min_ms": min(values),
        "max_ms": max(values),
    }


def sdpa(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    return F.scaled_dot_product_attention(
        q.unsqueeze(0).unsqueeze(2),
        k.unsqueeze(0),
        v.unsqueeze(0),
        dropout_p=0.0,
        is_causal=False,
        scale=SM_SCALE,
        enable_gqa=True,
    )[0, :, 0, :]


def main() -> None:
    torch.manual_seed(20261021)
    torch.cuda.manual_seed_all(20261021)
    results: dict[str, object] = {
        "schema_version": 1,
        "environment": {
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "flashinfer": getattr(flashinfer, "__version__", None),
            "gpu": torch.cuda.get_device_name(0),
            "capability": list(torch.cuda.get_device_capability(0)),
            "dtype": str(DTYPE),
            "num_q_heads": NUM_Q_HEADS,
            "num_kv_heads": NUM_KV_HEADS,
            "head_dim": HEAD_DIM,
            "warmups": WARMUPS,
            "repetitions": REPETITIONS,
        },
        "lengths": {},
    }

    for length in LENGTHS:
        print(f"JCODE_PROGRESS {{\"current\":{length},\"total\":32768,\"unit\":\"cached_tokens\",\"message\":\"benchmarking length {length}\"}}", flush=True)
        q = torch.randn(NUM_Q_HEADS, HEAD_DIM, device=DEVICE, dtype=DTYPE)
        k = torch.randn(NUM_KV_HEADS, length, HEAD_DIM, device=DEVICE, dtype=DTYPE)
        v = torch.randn(NUM_KV_HEADS, length, HEAD_DIM, device=DEVICE, dtype=DTYPE)

        baseline = sdpa(q, k, v)
        baseline_times = cuda_timings(lambda: sdpa(q, k, v))
        row: dict[str, object] = {"sdpa": summarize(baseline_times), "flashinfer": {}}

        for use_tensor_cores in (False, True):
            label = "tensor_cores" if use_tensor_cores else "cuda_cores"
            first_start = time.perf_counter()
            candidate = flashinfer.single_decode_with_kv_cache(
                q,
                k,
                v,
                kv_layout="HND",
                pos_encoding_mode="NONE",
                use_tensor_cores=use_tensor_cores,
                sm_scale=SM_SCALE,
            )
            torch.cuda.synchronize()
            first_call_seconds = time.perf_counter() - first_start
            candidate_times = cuda_timings(
                lambda: flashinfer.single_decode_with_kv_cache(
                    q,
                    k,
                    v,
                    kv_layout="HND",
                    pos_encoding_mode="NONE",
                    use_tensor_cores=use_tensor_cores,
                    sm_scale=SM_SCALE,
                )
            )
            difference = (candidate.float() - baseline.float()).abs()
            cosine = F.cosine_similarity(candidate.float().flatten(), baseline.float().flatten(), dim=0)
            candidate_summary = summarize(candidate_times)
            sdpa_p50 = row["sdpa"]["p50_ms"]  # type: ignore[index]
            candidate_summary.update(
                {
                    "first_call_seconds": first_call_seconds,
                    "max_abs_error": float(difference.max().item()),
                    "mean_abs_error": float(difference.mean().item()),
                    "cosine_similarity": float(cosine.item()),
                    "finite": bool(torch.isfinite(candidate).all().item()),
                    "speedup_vs_sdpa": float(sdpa_p50 / candidate_summary["p50_ms"]),
                    "passes_preregistered_numerics": bool(
                        torch.isfinite(candidate).all().item()
                        and difference.max().item() <= 0.015625
                        and difference.mean().item() <= 0.001
                        and cosine.item() >= 0.9999
                    ),
                }
            )
            row["flashinfer"][label] = candidate_summary  # type: ignore[index]
        results["lengths"][str(length)] = row  # type: ignore[index]
        del q, k, v, baseline
        torch.cuda.empty_cache()

    output = Path("/opt/opt04-flashinfer-probe.json")
    output.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n")
    print(json.dumps(results, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
