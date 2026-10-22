#!/usr/bin/env python3
"""Disposable H200 probe for a gather-free canonical Lily mapper GEMM.

This is deliberately NOT integrated into ``kvt.map_fused``.  The candidate is
DEFAULT-OFF and runs only with ``--enable-candidate``.  It consumes the exact
``FusedLinearMapper`` packing already used by production, including the
per-target source-slot order in ``gather_index`` and the BF16 packed weights.
A Triton batched GEMM loads source feature blocks indirectly from
``X [T, S, fh]`` instead of materializing
``X.index_select(...).view(T, target_layers, nu * fh)``.

The kernel writes directly to the production output layout
``[target_layers, target_kv_heads, T, head_dim]``.  Centering is rounded back
to BF16 before ``tl.dot`` to preserve the eager path's in-place BF16
``g.sub_(x_mean)`` semantics.  The dot product still uses a different GEMM
tiling from cuBLAS, so bitwise identity is not expected.  Reported numerical
error is therefore decisive evidence for whether this formulation is usable.

Expected H200 invocation from the repository root::

  python results/serving-qwen3-1p7b-to-8b-h200-20261019/optimizations/\
OPT-06-MAPPER-GATHER/raw/opt06_gather_free_mapper_probe.py \
    --enable-candidate --output /opt/opt06-gather-free-mapper.json
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import statistics
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

MAPPER = "/opt/kvt-artifacts/G2n8sup1k.safetensors"
EXPECTED_DIGEST = "b77057a5a59c88db85b6858d0fd77fdea9fcf667b292248e63742399beaa215a"
DEFAULT_OUTPUT = "/opt/opt06-gather-free-mapper.json"
MIB = 1024**2


@dataclass(frozen=True)
class Geometry:
    target_layers: int
    source_slots: int
    nu: int
    source_features: int
    target_kv_heads: int
    head_dim: int

    @property
    def k(self) -> int:
        return self.nu * self.source_features

    @property
    def n(self) -> int:
        return self.target_kv_heads * self.head_dim


def percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(q * len(ordered)))]


def summary(values: list[float]) -> dict[str, float]:
    return {
        "mean_ms": statistics.fmean(values),
        "p50_ms": statistics.median(values),
        "p95_ms": percentile(values, 0.95),
        "min_ms": min(values),
        "max_ms": max(values),
    }


def build_kernel() -> Any:
    try:
        import triton
        import triton.language as tl
    except ImportError as exc:
        raise RuntimeError("the opt-in candidate requires Triton on the H200 runner") from exc

    # Indirect BF16 activation loads cannot use Hopper cp.async because the
    # selected source-slot address is only known per 2-byte element.  A staged
    # pipeline tries an illegal 2-byte async transfer, so this disposable
    # kernel intentionally uses synchronous single-stage loads.
    configs = [
        triton.Config({"BLOCK_M": 32, "BLOCK_N": 64, "BLOCK_K": 32}, num_warps=4, num_stages=1),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 32}, num_warps=4, num_stages=1),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 128, "BLOCK_K": 32}, num_warps=8, num_stages=1),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 128, "BLOCK_K": 64}, num_warps=8, num_stages=1),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 64, "BLOCK_K": 32}, num_warps=8, num_stages=1),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 32}, num_warps=8, num_stages=1),
    ]

    @triton.autotune(configs=configs, key=["M"])
    @triton.jit
    def gather_free_gemm(
        x_ptr,
        weight_ptr,
        gather_index_ptr,
        x_mean_ptr,
        y_mean_ptr,
        out_ptr,
        M,
        TOKEN_START,
        TOTAL_TOKENS,
        STRIDE_X_TOKEN,
        SOURCE_FEATURES: tl.constexpr,
        NU: tl.constexpr,
        K: tl.constexpr,
        N: tl.constexpr,
        TARGET_LAYERS: tl.constexpr,
        TARGET_KV_HEADS: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        HAS_X_MEAN: tl.constexpr,
        HAS_Y_MEAN: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        target = tl.program_id(0)
        pid_m = tl.program_id(1)
        pid_n = tl.program_id(2)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

        # BLOCK_K divides the canonical source block width (1024), so a K tile
        # never straddles two indirectly selected source layers.
        for k0 in range(0, K, BLOCK_K):
            offs_k = k0 + tl.arange(0, BLOCK_K)
            source_block = offs_k // SOURCE_FEATURES
            feature = offs_k - source_block * SOURCE_FEATURES
            source_slot = tl.load(
                gather_index_ptr + target * NU + source_block,
                mask=offs_k < K,
                other=0,
            )
            x_ptrs = (
                x_ptr
                + offs_m[:, None] * STRIDE_X_TOKEN
                + source_slot[None, :] * SOURCE_FEATURES
                + feature[None, :]
            )
            a = tl.load(x_ptrs, mask=(offs_m[:, None] < M) & (offs_k[None, :] < K), other=0.0)
            if HAS_X_MEAN:
                mean = tl.load(
                    x_mean_ptr + target * K + offs_k,
                    mask=offs_k < K,
                    other=0.0,
                )
                # Eager does in-place subtraction into a BF16 gathered tensor.
                a = (a - mean[None, :]).to(tl.bfloat16)
            weight_ptrs = (
                weight_ptr
                + target * K * N
                + offs_k[:, None] * N
                + offs_n[None, :]
            )
            b = tl.load(
                weight_ptrs,
                mask=(offs_k[:, None] < K) & (offs_n[None, :] < N),
                other=0.0,
            )
            acc += tl.dot(a, b)

        if HAS_Y_MEAN:
            bias = tl.load(y_mean_ptr + target * N + offs_n, mask=offs_n < N, other=0.0)
            # Eager bmm first stores BF16 ``y``, then does an in-place BF16
            # ``y.add_(y_mean)``.  Preserve both rounding points.
            result = (acc.to(tl.bfloat16) + bias[None, :]).to(tl.bfloat16)
        else:
            result = acc.to(tl.bfloat16)

        head = offs_n // HEAD_DIM
        dim = offs_n - head * HEAD_DIM
        out_ptrs = (
            out_ptr
            + target * TARGET_KV_HEADS * TOTAL_TOKENS * HEAD_DIM
            + head[None, :] * TOTAL_TOKENS * HEAD_DIM
            + (TOKEN_START + offs_m[:, None]) * HEAD_DIM
            + dim[None, :]
        )
        mask = (target < TARGET_LAYERS) & (offs_m[:, None] < M) & (offs_n[None, :] < N)
        tl.store(out_ptrs, result, mask=mask)

    return gather_free_gemm


def candidate_apply(
    X: Any,
    fused: Any,
    pack: Any,
    gather_index_i32: Any,
    kernel: Any,
    budget: int,
) -> Any:
    import torch

    batch, tokens, source_slots, source_features = (int(v) for v in X.shape)
    target_layers = len(fused.target_layers)
    target_kv_heads = fused.target_kv_heads
    head_dim = fused.head_dim
    n = target_kv_heads * head_dim
    k = fused.nu * source_features
    out = torch.empty(
        (batch, target_layers, target_kv_heads, tokens, head_dim),
        device=X.device,
        dtype=X.dtype,
    )
    # Candidate needs only the final output allocation.  Keep the same 128-token
    # minimum convention as map_fused, but allow a full 13.35k request in one
    # launch under the existing 1 GiB temporary budget.
    per_token = target_layers * n * X.element_size()
    chunk = max(128, budget // per_token)
    x_mean = pack.x_mean if pack.x_mean is not None else X
    y_mean = pack.y_mean if pack.y_mean is not None else X
    for b in range(batch):
        for start in range(0, tokens, chunk):
            end = min(tokens, start + chunk)
            m = end - start
            xc = X[b, start:end]
            def grid(meta: dict[str, Any]) -> tuple[int, int, int]:
                return (
                    target_layers,
                    math.ceil(m / meta["BLOCK_M"]),
                    math.ceil(n / meta["BLOCK_N"]),
                )
            kernel[grid](
                xc,
                pack.weights,
                gather_index_i32,
                x_mean,
                y_mean,
                out[b],
                m,
                start,
                tokens,
                int(X.stride(1)),
                SOURCE_FEATURES=source_features,
                NU=fused.nu,
                K=k,
                N=n,
                TARGET_LAYERS=target_layers,
                TARGET_KV_HEADS=target_kv_heads,
                HEAD_DIM=head_dim,
                HAS_X_MEAN=pack.x_mean is not None,
                HAS_Y_MEAN=pack.y_mean is not None,
            )
    return out


def validate_geometry(fused: Any) -> tuple[Geometry, dict[str, Any]]:
    import torch

    if fused.mode != "gather":
        raise ValueError(f"canonical probe requires gather mode, got {fused.mode}")
    if fused.nu != 8:
        raise ValueError(f"canonical probe requires nu=8, got {fused.nu}")
    if tuple(fused.target_layers) != tuple(range(36)):
        raise ValueError(f"expected target layers 0..35, got {fused.target_layers}")
    if tuple(fused.source_layers) != tuple(range(28)):
        raise ValueError(f"expected source slots 0..27, got {fused.source_layers}")
    if fused.source_kv_heads != 8 or fused.target_kv_heads != 8 or fused.head_dim != 128:
        raise ValueError(
            "expected canonical 8 source heads, 8 target heads, head_dim=128, got "
            f"{fused.source_kv_heads}/{fused.target_kv_heads}/{fused.head_dim}"
        )
    if fused.gather_index is None:
        raise ValueError("gather index is unexpectedly absent")
    rows = fused.gather_index.view(36, 8).detach().cpu().tolist()
    non_bands: list[dict[str, Any]] = []
    starts: list[int] = []
    for target, row in enumerate(rows):
        ordered = [int(v) for v in row]
        physical = sorted(ordered)
        starts.append(physical[0])
        if physical != list(range(physical[0], physical[0] + 8)):
            non_bands.append({"target": target, "ordered": ordered, "physical": physical})
    if non_bands:
        raise ValueError(f"source selections are not exact eight-layer bands: {non_bands[:3]}")
    geometry = Geometry(
        target_layers=36,
        source_slots=28,
        nu=8,
        source_features=8 * 128,
        target_kv_heads=8,
        head_dim=128,
    )
    return geometry, {
        "ordered_source_slots_by_target": rows,
        "physical_band_starts": starts,
        "unique_physical_bands": len(set(starts)),
        "gather_index_dtype": str(fused.gather_index.dtype),
        "gather_index_device": str(fused.gather_index.device),
        "torch_equal_after_i32_cast": bool(
            torch.equal(fused.gather_index, fused.gather_index.to(torch.int32).to(torch.long))
        ),
    }


def max_and_mean_abs(candidate: Any, reference: Any) -> tuple[float, float]:
    delta = (candidate.float() - reference.float()).abs()
    return float(delta.max().item()), float(delta.mean().item())


def cosine_by_layer(candidate: Any, reference: Any) -> tuple[float, float]:
    import torch

    a = candidate.float().reshape(candidate.shape[0], -1)
    b = reference.float().reshape(reference.shape[0], -1)
    values = torch.nn.functional.cosine_similarity(a, b, dim=1)
    return float(values.min().item()), float(values.mean().item())


def timed(fn: Callable[[], Any], *, warmups: int, repetitions: int) -> tuple[list[float], Any]:
    import torch

    value = None
    for _ in range(warmups):
        if value is not None:
            del value
        value = fn()
    torch.cuda.synchronize()
    samples: list[float] = []
    for _ in range(repetitions):
        if value is not None:
            del value
        started = torch.cuda.Event(enable_timing=True)
        ended = torch.cuda.Event(enable_timing=True)
        started.record()
        value = fn()
        ended.record()
        ended.synchronize()
        samples.append(float(started.elapsed_time(ended)))
    return samples, value


def peak_delta_mib(fn: Callable[[], Any]) -> tuple[float, Any]:
    import torch

    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    value = fn()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated()
    return (peak - before) / MIB, value


def theoretical_memory(tokens: int, geometry: Geometry, element_size: int, budget: int) -> dict[str, Any]:
    gather_per_token = geometry.target_layers * geometry.k * element_size
    output_per_token = geometry.target_layers * geometry.n * element_size
    reference_chunk = max(128, budget // (gather_per_token + output_per_token))
    candidate_chunk = max(128, budget // output_per_token)
    return {
        "full_request_gather_materialization_gib": tokens * gather_per_token / 1024**3,
        "reference_chunk_tokens": reference_chunk,
        "reference_peak_chunk_gather_mib": min(tokens, reference_chunk) * gather_per_token / MIB,
        "candidate_chunk_tokens": candidate_chunk,
        "candidate_activation_gather_bytes": 0,
        "output_gib": tokens * output_per_token / 1024**3,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--enable-candidate", action="store_true", help="explicit opt-in; candidate is default-off")
    parser.add_argument("--mapper", default=MAPPER)
    parser.add_argument("--expected-digest", default=EXPECTED_DIGEST)
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    parser.add_argument("--lengths", type=int, nargs="+", default=[1024, 8192, 13350, 32768])
    parser.add_argument("--warmups", type=int, default=10)
    parser.add_argument("--repetitions", type=int, default=30)
    parser.add_argument("--chunk-mib", type=float, default=1024.0)
    parser.add_argument("--seed", type=int, default=20261022)
    parser.add_argument("--allow-non-h200", action="store_true")
    parser.add_argument("--skip-digest", action="store_true", help="skip the expensive exact artifact digest check")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.enable_candidate:
        print(json.dumps({
            "candidate_enabled": False,
            "default_off": True,
            "status": "NOT_RUN",
            "instruction": "pass --enable-candidate on the isolated H200 runner",
        }, indent=2, sort_keys=True))
        return

    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("this probe requires CUDA")
    device = torch.device("cuda:0")
    capability = torch.cuda.get_device_capability(device)
    name = torch.cuda.get_device_name(device)
    if not args.allow_non_h200 and (capability != (9, 0) or "H200" not in name):
        raise RuntimeError(f"frozen acceptance device is NVIDIA H200 sm90, got {name} sm{capability}")

    from kvt.map_fused import _apply_kind, pack_fused_mapper
    from kvt.mapper import load_mapper_artifact

    started_wall = time.perf_counter()
    artifact = load_mapper_artifact(args.mapper, device="cpu")
    digest = None if args.skip_digest else artifact.digest()
    if digest is not None and digest != args.expected_digest:
        raise ValueError(f"mapper digest {digest} != expected {args.expected_digest}")
    fused = pack_fused_mapper(artifact, device=device, dtype=torch.bfloat16)
    geometry, band_metadata = validate_geometry(fused)
    gather_index_i32 = fused.gather_index.view(geometry.target_layers, geometry.nu).to(torch.int32).contiguous()
    kernel = build_kernel()
    budget = int(args.chunk_mib * MIB)

    result: dict[str, Any] = {
        "schema_version": 1,
        "candidate": "triton-indirect-layer-band-bf16-gemm",
        "candidate_enabled": True,
        "default_off": True,
        "integrated": False,
        "mapper_path": args.mapper,
        "mapper_digest": digest,
        "expected_mapper_digest": args.expected_digest,
        "environment": {
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "device": name,
            "capability": list(capability),
            "triton": __import__("triton").__version__,
        },
        "geometry": {
            **geometry.__dict__,
            "k": geometry.k,
            "n": geometry.n,
            **band_metadata,
        },
        "semantics": {
            "input_dtype": "torch.bfloat16",
            "weight_dtype": str(fused.key.weights.dtype),
            "output_layout": "[B, target_layers, target_kv_heads, T, head_dim]",
            "source_order_preserved": True,
            "center_subtraction_rounded_to_bf16_before_dot": True,
            "fp32_dot_accumulator": True,
            "expected_bitwise_equal": False,
            "reason_bitwise_not_expected": "Triton and cuBLAS use different dot-product tiling/reduction blocking",
        },
        "resident_overhead_bytes": int(gather_index_i32.numel() * gather_index_i32.element_size()),
        "lengths": {},
    }

    generator = torch.Generator(device=device).manual_seed(args.seed)
    for tokens in args.lengths:
        x = torch.randn(
            (1, tokens, geometry.source_slots, geometry.source_features),
            device=device,
            dtype=torch.bfloat16,
            generator=generator,
        )
        length_result: dict[str, Any] = {
            "theoretical_memory": theoretical_memory(tokens, geometry, x.element_size(), budget),
            "kinds": {},
        }
        for kind, pack in (("key", fused.key), ("value", fused.value)):
            def reference_fn(p: Any = pack, features: Any = x) -> Any:
                return _apply_kind(features, fused, p, budget)

            def candidate_fn(p: Any = pack, features: Any = x) -> Any:
                return candidate_apply(features, fused, p, gather_index_i32, kernel, budget)

            # Compile/autotune and check numerical behavior before collecting timing.
            reference = reference_fn()
            candidate = candidate_fn()
            torch.cuda.synchronize()
            maximum, mean = max_and_mean_abs(candidate, reference)
            cosine_min, cosine_mean = cosine_by_layer(candidate[0], reference[0])
            exact_elements = int((candidate == reference).sum().item())
            total_elements = candidate.numel()
            numerical = {
                "shape_equal": tuple(candidate.shape) == tuple(reference.shape),
                "stride_equal": tuple(candidate.stride()) == tuple(reference.stride()),
                "dtype_equal": candidate.dtype == reference.dtype,
                "device_equal": candidate.device == reference.device,
                "finite": bool(torch.isfinite(candidate).all()),
                "bitwise_equal": bool(torch.equal(candidate, reference)),
                "exact_element_fraction": exact_elements / total_elements,
                "max_abs_error": maximum,
                "mean_abs_error": mean,
                "layer_cosine_min": cosine_min,
                "layer_cosine_mean": cosine_mean,
            }
            del reference, candidate
            torch.cuda.synchronize()

            reference_peak, reference_for_peak = peak_delta_mib(reference_fn)
            del reference_for_peak
            candidate_peak, candidate_for_peak = peak_delta_mib(candidate_fn)
            del candidate_for_peak
            torch.cuda.synchronize()

            reference_samples, reference_last = timed(
                reference_fn, warmups=args.warmups, repetitions=args.repetitions
            )
            del reference_last
            candidate_samples, candidate_last = timed(
                candidate_fn, warmups=args.warmups, repetitions=args.repetitions
            )
            del candidate_last
            reference_timing = summary(reference_samples)
            candidate_timing = summary(candidate_samples)
            speedup = reference_timing["p50_ms"] / candidate_timing["p50_ms"]
            kind_result = {
                "numerical": numerical,
                "reference_timing": reference_timing,
                "candidate_timing": candidate_timing,
                "p50_speedup": speedup,
                "p50_reduction_percent": (1.0 - 1.0 / speedup) * 100.0,
                "reference_peak_request_allocated_mib": reference_peak,
                "candidate_peak_request_allocated_mib": candidate_peak,
                "peak_request_allocated_saving_mib": reference_peak - candidate_peak,
            }
            length_result["kinds"][kind] = kind_result
            print(json.dumps({"tokens": tokens, "kind": kind, **kind_result}, sort_keys=True), flush=True)

        result["lengths"][str(tokens)] = length_result
        del reference_fn, candidate_fn
        del x
        gc.collect()
        torch.cuda.empty_cache()

    result["elapsed_seconds"] = time.perf_counter() - started_wall
    encoded = json.dumps(result, indent=2, sort_keys=True) + "\n"
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(encoded)
    result_hash = hashlib.sha256(encoded.encode()).hexdigest()
    print(json.dumps({
        "output": str(output),
        "sha256": result_hash,
        "elapsed_seconds": result["elapsed_seconds"],
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
