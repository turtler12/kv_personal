# pyright: reportMissingImports=false
"""Split-GPU end-to-end TTFT and cost benchmark for Qwen3-4B sibling KV transfer.

This benchmark intentionally measures end-to-end transfer requests separately from
component phases.  E2E direct/mapped/ridge_nn repetitions include source prefill
on cuda:0, explicit cache transfer to cuda:1, optional mapping on cuda:1, target
boundary-token cache injection, and synchronization on both GPUs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
from pathlib import Path
from typing import Any, Callable

from .artifacts import write_json_atomic
from .config import load_config
from .four_way_ttft import _legacy_cache, _model_pin, _real_tokens, _summary_dict
from .latency import PhaseTimingSummary, synchronized_benchmark
from .mapper import (
    load_mapper_artifact,
    map_source_cache_to_target_cache,
    nearest_layer_copy,
    normalise_cache_layers,
)
from .modeling import QwenRotaryAdapter, load_pinned_checkpoint
from .pipeline import _decode_boundary
from .residual_rollout import _apply_residual_to_base, _base_cache, _cache_to_device, _source_cache_rope_for_device, load_residual_for_inference, mapper_provenance

DEFAULT_PREFIX_LENGTHS = (128, 512, 2048, 4096, 8192, 16384)
SCHEMA_VERSION = "qwen3-4b-split-gpu-ttft-cost/v1"


def _sha256_file(path: Path | None) -> str | None:
    if path is None:
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _synchronize_devices(torch: Any, devices: tuple[str, str]) -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize(devices[0])
        torch.cuda.synchronize(devices[1])


def _cache_nbytes(cache: Any) -> int:
    total = 0
    for layer in normalise_cache_layers(cache):
        total += int(layer.keys.numel() * layer.keys.element_size())
        total += int(layer.values.numel() * layer.values.element_size())
    return total



def _dollars_per_1000(gpu_seconds_per_request: float, hourly_price: float, gpu_count: int | None = None) -> float:
    del gpu_count  # Backward-compatible ignored parameter. total GPU-seconds are already summed.
    if hourly_price < 0:
        raise ValueError("hourly price must be non-negative")
    return gpu_seconds_per_request * float(hourly_price) / 3600.0 * 1000.0


def _gpu_seconds_metrics(source_ms: float, target_ms: float) -> dict[str, float]:
    source_seconds = max(0.0, float(source_ms)) / 1000.0
    target_seconds = max(0.0, float(target_ms)) / 1000.0
    return {
        "source_gpu_seconds": source_seconds,
        "target_gpu_seconds": target_seconds,
        "total_gpu_seconds": source_seconds + target_seconds,
    }


def _add_derived_metrics(cells: list[dict[str, Any]], hourly_price: float) -> None:
    for cell in cells:
        native = cell["methods"]["target_native"]["e2e"]["p50_ms"]
        for name, data in cell["methods"].items():
            e2e = data.get("e2e")
            if not e2e:
                continue
            p50 = e2e["p50_ms"]
            data["absolute_ms_saved_vs_target_native_p50"] = native - p50
            data["speedup_vs_target_native_p50"] = native / p50 if p50 > 0 else None
            source_p50_ms = data.get("source_gpu_p50_ms", data.get("source_gpu_ms", 0.0))
            target_p50_ms = data.get("target_gpu_p50_ms", data.get("target_gpu_ms", 0.0))
            source_mean_ms = data.get("source_gpu_mean_ms", source_p50_ms)
            target_mean_ms = data.get("target_gpu_mean_ms", target_p50_ms)
            data["gpu_seconds_p50"] = _gpu_seconds_metrics(source_p50_ms, target_p50_ms)
            data["gpu_seconds_mean"] = _gpu_seconds_metrics(source_mean_ms, target_mean_ms)
            data["total_gpu_seconds_per_request_p50"] = data["gpu_seconds_p50"]["total_gpu_seconds"]
            data["total_gpu_seconds_per_request_mean"] = data["gpu_seconds_mean"]["total_gpu_seconds"]
            native_gpu_seconds_p50 = cell["methods"]["target_native"].get(
                "total_gpu_seconds_per_request_p50",
                float(native) / 1000.0,
            )
            native_gpu_seconds_mean = cell["methods"]["target_native"].get(
                "total_gpu_seconds_per_request_mean",
                float(cell["methods"]["target_native"]["e2e"].get("mean_ms", native)) / 1000.0,
            )
            data["gpu_seconds_saved_vs_target_native_p50"] = native_gpu_seconds_p50 - data["total_gpu_seconds_per_request_p50"]
            data["gpu_seconds_saved_vs_target_native_mean"] = native_gpu_seconds_mean - data["total_gpu_seconds_per_request_mean"]
            data["dollars_per_1000_requests_p50"] = _dollars_per_1000(data["total_gpu_seconds_per_request_p50"], hourly_price)
            data["dollars_per_1000_requests_mean"] = _dollars_per_1000(data["total_gpu_seconds_per_request_mean"], hourly_price)
            data["dollars_per_1000_requests"] = data["dollars_per_1000_requests_p50"]
            reserved_p50 = 2.0 * float(e2e["p50_ms"]) / 1000.0
            reserved_mean = 2.0 * float(e2e.get("mean_ms", e2e["p50_ms"])) / 1000.0
            data["active_compute_cost"] = {
                "total_gpu_seconds_p50": data["total_gpu_seconds_per_request_p50"],
                "total_gpu_seconds_mean": data["total_gpu_seconds_per_request_mean"],
                "dollars_per_1000_requests_p50": data["dollars_per_1000_requests_p50"],
                "dollars_per_1000_requests_mean": data["dollars_per_1000_requests_mean"],
            }
            data["reserved_capacity_cost"] = {
                "reserved_gpu_count": 2,
                "total_gpu_seconds_p50": reserved_p50,
                "total_gpu_seconds_mean": reserved_mean,
                "dollars_per_1000_requests_p50": _dollars_per_1000(reserved_p50, hourly_price),
                "dollars_per_1000_requests_mean": _dollars_per_1000(reserved_mean, hourly_price),
            }


def empirical_break_even(cells: list[dict[str, Any]], method: str, metric: str = "absolute_ms_saved_vs_target_native_p50") -> dict[str, Any]:
    ordered = sorted(cells, key=lambda c: int(c["prefix_length"]))
    previous: tuple[int, float] | None = None
    for cell in ordered:
        data = cell.get("methods", {}).get(method, {})
        value = data.get(metric)
        if value is None:
            continue
        x = int(cell["prefix_length"])
        y = float(value)
        if y >= 0:
            if previous is None:
                return {"status": "crossover", "prefix_length": x, "interpolated_prefix_length": float(x)}
            px, py = previous
            if y == py:
                interp = float(x)
            else:
                interp = float(px + (0.0 - py) * (x - px) / (y - py))
            return {"status": "crossover", "prefix_length": x, "interpolated_prefix_length": interp}
        previous = (x, y)
    best = max(((int(c["prefix_length"]), float(c.get("methods", {}).get(method, {}).get(metric, float("-inf")))) for c in ordered), key=lambda p: p[1], default=None)
    return {"status": "no_crossover", "best_observed_prefix_length": None if best is None else best[0], "best_observed_saved_ms": None if best is None else best[1]}


def _validate_args(args: argparse.Namespace) -> None:
    if args.warmups < 0:
        raise ValueError("warmups must be non-negative")
    if args.repetitions < 30:
        raise ValueError("repetitions must be >= 30 for public benchmark runs")
    if sorted(args.prefix_lengths) != list(args.prefix_lengths) or len(set(args.prefix_lengths)) != len(args.prefix_lengths):
        raise ValueError("prefix lengths must be unique and increasing")
    if any(length < 2 for length in args.prefix_lengths):
        raise ValueError("prefix lengths must be at least two")
    if args.source_device == args.target_device:
        raise ValueError("source and target devices must differ for split-GPU benchmark")
    if not str(args.source_device).startswith("cuda:") or not str(args.target_device).startswith("cuda:"):
        raise ValueError("split-GPU benchmark requires explicit cuda:N devices")
    for p in (args.config, args.ridge_mapper):
        if not p.exists():
            raise ValueError(f"required path does not exist: {p}")
    if args.ridge_nn_checkpoint is not None and not args.ridge_nn_checkpoint.exists():
        raise ValueError(f"ridge_nn checkpoint does not exist: {args.ridge_nn_checkpoint}")
    if args.h100_hourly_price < 0:
        raise ValueError("H100 hourly price must be non-negative")


def _hardware_metadata(torch: Any, devices: tuple[str, str]) -> dict[str, Any]:
    return {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "torch": getattr(torch, "__version__", None),
        "cuda": getattr(getattr(torch, "version", None), "cuda", None),
        "git_commit": subprocess.run(["git", "rev-parse", "HEAD"], text=True, capture_output=True).stdout.strip() or None,
        "devices": {d: {"name": torch.cuda.get_device_name(d), "capability": torch.cuda.get_device_capability(d)} for d in devices},
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    _validate_args(args)
    import torch

    if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
        raise RuntimeError("split-GPU benchmark requires at least two CUDA GPUs")
    cfg = load_config(args.config)
    dtype_name = args.dtype
    dtype = torch.bfloat16 if dtype_name in {"bfloat16", "bf16"} else torch.float32
    devices = (args.source_device, args.target_device)
    source = load_pinned_checkpoint(_model_pin(cfg.source), torch_dtype=dtype_name, device_map={"": devices[0]}, local_files_only=True)
    target = load_pinned_checkpoint(_model_pin(cfg.target), torch_dtype=dtype_name, device_map={"": devices[1]}, local_files_only=True)
    source.model.eval().requires_grad_(False)
    target.model.eval().requires_grad_(False)
    ridge_mapper = load_mapper_artifact(args.ridge_mapper, device=devices[1], dtype=dtype)
    residual = None
    residual_metadata = None
    if args.ridge_nn_checkpoint is not None:
        residual, residual_metadata = load_residual_for_inference(args.ridge_nn_checkpoint, torch=torch, device=devices[1], dtype=dtype, mapper_digest=mapper_provenance(args.ridge_mapper)["mapper_digest"])
        if residual_metadata["feature_mode"] == "oracle_residual":
            raise ValueError("oracle_residual is not deployable and cannot be benchmarked")
    max_len = max(args.prefix_lengths)
    token_ids = _real_tokens(cfg, target.tokenizer, max_len, sample_offset=args.sample_offset)
    source_tokens = torch.tensor([token_ids], device=devices[0], dtype=torch.long)
    target_tokens = torch.tensor([token_ids], device=devices[1], dtype=torch.long)
    source_rope = QwenRotaryAdapter(source.model)
    target_rope = QwenRotaryAdapter(target.model)
    mapping_source_rope = _source_cache_rope_for_device(
        source_model=source.model,
        target_model=target.model,
        source_rope=source_rope,
        target_rope=target_rope,
        source_device=devices[0],
        target_device=devices[1],
    )
    rows: list[dict[str, Any]] = []

    def bench(fn: Callable[[], Any], phase: str) -> PhaseTimingSummary:
        return synchronized_benchmark(fn, phase=phase, warmups=args.warmups, repetitions=args.repetitions, synchronize=lambda: _synchronize_devices(torch, devices))

    for prefix_length in args.prefix_lengths:
        src_prefix = source_tokens[:, : prefix_length - 1]
        tgt_full = target_tokens[:, :prefix_length]
        boundary = target_tokens[:, prefix_length - 1 : prefix_length]
        positions = torch.arange(prefix_length - 1, device=devices[1])

        if torch.cuda.is_available():
            _synchronize_devices(torch, devices)
            for device in devices:
                torch.cuda.reset_peak_memory_stats(device)

        def source_prefill() -> Any:
            with torch.inference_mode():
                return source.model(
                    input_ids=src_prefix, use_cache=True, logits_to_keep=1
                )

        def target_native() -> Any:
            with torch.inference_mode():
                return target.model(
                    input_ids=tgt_full, use_cache=True, logits_to_keep=1
                ).logits[:, -1, :]

        def transfer_cache(cache: Any) -> Any:
            return _cache_to_device(cache, devices[1])

        def ridge_map(cache: Any) -> Any:
            return map_source_cache_to_target_cache(cache, ridge_mapper, positions=positions, source_rope=mapping_source_rope, target_rope=target_rope)

        def direct_map(cache: Any) -> Any:
            return nearest_layer_copy(cache, len(ridge_mapper.layer_maps))

        def optimized_base(cache: Any) -> Any:
            assert residual is not None and residual_metadata is not None
            return _base_cache(cache, ridge_mapper, positions=positions, source_rope=mapping_source_rope, target_rope=target_rope, base_mode=residual_metadata["base_mode"])

        def apply_optimized_residual(base: Any, cache: Any) -> Any:
            assert residual is not None and residual_metadata is not None
            return _apply_residual_to_base(base, residual, positions=positions, base_mode=residual_metadata["base_mode"], source_rope=mapping_source_rope, target_rope=target_rope, source_cache=cache, target_cache=None, feature_mode=residual_metadata["feature_mode"])

        def optimized_map(cache: Any) -> Any:
            return apply_optimized_residual(optimized_base(cache), cache)

        def inject(cache: Any) -> Any:
            return _decode_boundary(target.model, boundary, _legacy_cache(cache)).logits[:, -1, :]

        def e2e(mapper: Callable[[Any], Any] | None) -> Any:
            out = source_prefill()
            _synchronize_devices(torch, devices)
            moved = transfer_cache(out.past_key_values)
            _synchronize_devices(torch, devices)
            mapped = moved if mapper is None else mapper(moved)
            return inject(mapped)

        with torch.inference_mode():
            sample_out = source_prefill()
            sample_moved = transfer_cache(sample_out.past_key_values)
            transferred_bytes = _cache_nbytes(sample_moved)
            sample_ridge = ridge_map(sample_moved)
            ref = target_native()
            for name, logits in {"direct": e2e(direct_map), "ridge_mapped": inject(sample_ridge), "target_native": ref}.items():
                if logits.shape != ref.shape or not bool(torch.isfinite(logits).all().item()):
                    raise ValueError(f"invalid logits for {name}")

        def transfer_only() -> Any:
            return transfer_cache(sample_out.past_key_values)  # noqa: F821

        timings = {
            "source_prefill": bench(source_prefill, "source_prefill"),
            "transfer": bench(transfer_only, "transfer"),
            "target_native": bench(target_native, "target_native_e2e"),
            "direct_e2e": bench(lambda: e2e(direct_map), "direct_e2e"),
            "ridge_mapped_e2e": bench(lambda: e2e(ridge_map), "ridge_mapped_e2e"),
            "ridge_mapping_only": bench(
                lambda: ridge_map(sample_moved), "ridge_mapping_only"  # noqa: F821
            ),
            "injection_target_token": bench(
                lambda: inject(sample_ridge), "injection_target_token"  # noqa: F821
            ),
        }
        del sample_out, sample_ridge
        torch.cuda.empty_cache()
        if residual is not None:
            timings["optimized_mapped_e2e"] = bench(lambda: e2e(optimized_map), "optimized_mapped_e2e")
            timings["optimized_mapped_mapping_only"] = bench(
                lambda: optimized_map(sample_moved),  # noqa: F821
                "optimized_mapped_mapping_only",
            )
            sample_optimized_base = optimized_base(sample_moved)
            timings["optimized_residual_only"] = bench(
                lambda: apply_optimized_residual(
                    sample_optimized_base, sample_moved  # noqa: F821
                ),
                "optimized_residual_only",
            )
            del sample_optimized_base
            torch.cuda.empty_cache()

        def measure_peak(fn: Callable[[], Any]) -> dict[str, int]:
            _synchronize_devices(torch, devices)
            for device in devices:
                torch.cuda.reset_peak_memory_stats(device)
            fn()
            _synchronize_devices(torch, devices)
            return {device: int(torch.cuda.max_memory_allocated(device)) for device in devices}

        method_peaks = {
            "target_native": measure_peak(target_native),
            "direct": measure_peak(lambda: e2e(None)),
            "ridge_mapped": measure_peak(lambda: e2e(ridge_map)),
        }
        if residual is not None:
            method_peaks["optimized_mapped"] = measure_peak(lambda: e2e(optimized_map))

        def method_metrics(timing_key: str, name: str, *, target_native: bool = False) -> dict[str, Any]:
            timing = timings[timing_key]
            source_p50 = 0.0 if target_native else timings["source_prefill"].p50_ms
            source_mean = 0.0 if target_native else timings["source_prefill"].mean_ms
            return {
                "e2e": _summary_dict(timing),
                "source_gpu_p50_ms": source_p50,
                "target_gpu_p50_ms": max(0.0, timing.p50_ms - source_p50),
                "source_gpu_mean_ms": source_mean,
                "target_gpu_mean_ms": max(0.0, timing.mean_ms - source_mean),
                "transferred_bytes": 0 if target_native else transferred_bytes,
                "peak_allocated_gpu_memory_bytes": method_peaks[name],
            }

        cell = {
            "prefix_length": prefix_length,
            "transferred_bytes": transferred_bytes,
            "component_timings": {k: _summary_dict(v) for k, v in timings.items() if not k.endswith("_e2e") and k != "target_native"},
            "methods": {
                "target_native": method_metrics("target_native", "target_native", target_native=True),
                "direct": method_metrics("direct_e2e", "direct"),
                "ridge_mapped": method_metrics("ridge_mapped_e2e", "ridge_mapped"),
            },
        }
        if residual is not None:
            cell["methods"]["optimized_mapped"] = method_metrics("optimized_mapped_e2e", "optimized_mapped")
        rows.append(cell)
        _add_derived_metrics(rows, args.h100_hourly_price)
        write_json_atomic(args.output, {"schema_version": SCHEMA_VERSION, "status": "running", "cells": rows})
        del sample_moved
        torch.cuda.empty_cache()

    payload = {
        "schema_version": SCHEMA_VERSION,
        "status": "complete",
        "config": str(args.config),
        "dtype": dtype_name,
        "warmups": args.warmups,
        "repetitions": args.repetitions,
        "pricing_assumptions": {"gpu_hourly_price_usd": args.h100_hourly_price, "price_applies_to": "summed GPU-seconds, not multiplied by GPU count", "gpu_count": 2},
        "source_device": devices[0],
        "target_device": devices[1],
        "models": {"source": {"id": cfg.source.model_id, "revision": cfg.source.revision}, "target": {"id": cfg.target.model_id, "revision": cfg.target.revision}},
        "artifacts": {"ridge_mapper": {"path": str(args.ridge_mapper), "sha256": _sha256_file(args.ridge_mapper), **mapper_provenance(args.ridge_mapper)}, "ridge_nn_checkpoint": None if args.ridge_nn_checkpoint is None else {"path": str(args.ridge_nn_checkpoint), "sha256": _sha256_file(args.ridge_nn_checkpoint)}},
        "hardware_software": _hardware_metadata(torch, devices),
        "cells": rows,
        "break_even": {m: empirical_break_even(rows, m) for m in rows[0]["methods"] if m != "target_native"},
        "break_even_cost": {m: empirical_break_even(rows, m, metric="gpu_seconds_saved_vs_target_native_mean") for m in rows[0]["methods"] if m != "target_native"},
        "notes": {"e2e_semantics": "direct/ridge_mapped/optimized_mapped include source prefill on source GPU, explicit transfer, mapping where applicable, target cache injection and first target token", "mapping_only_is_component_not_e2e": True, "residual_only_is_component_not_e2e": True, "gpu_time_attribution": "source active time is the separately measured source prefill; target active time is synchronized E2E wall time minus source active time", "cost_views": "active_compute_cost sums attributed active GPU-seconds; reserved_capacity_cost charges both reserved GPUs for E2E wall time"},
    }
    write_json_atomic(args.output, payload)
    return payload


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/kv-transfer/qwen3-4b-instruct-2507-to-thinking-2507.yaml"))
    parser.add_argument("--ridge-mapper", type=Path, required=True, help="Frozen ridge mapper artifact")
    parser.add_argument("--ridge-nn-checkpoint", type=Path, help="Optional selected ridge+linear-residual checkpoint")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prefix-lengths", type=int, nargs="+", default=DEFAULT_PREFIX_LENGTHS)
    parser.add_argument("--warmups", type=int, default=10)
    parser.add_argument("--repetitions", type=int, default=30)
    parser.add_argument("--source-device", default="cuda:0")
    parser.add_argument("--target-device", default="cuda:1")
    parser.add_argument("--dtype", default="bfloat16", choices=("bfloat16", "bf16", "float32"))
    parser.add_argument("--h100-hourly-price", type=float, default=2.0)
    parser.add_argument("--sample-offset", type=int, default=1024)
    args = parser.parse_args(argv)
    try:
        _validate_args(args)
    except ValueError as exc:
        parser.error(str(exc))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    return args


def main() -> None:
    payload = run(parse_args())
    print(json.dumps({"status": payload["status"], "cells": len(payload["cells"]), "output_schema": SCHEMA_VERSION}, sort_keys=True))


if __name__ == "__main__":
    main()
