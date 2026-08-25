# pyright: reportMissingImports=false
"""CUDA-synchronized four-way TTFT benchmark for Minitron-to-Llama transfer."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from .artifacts import write_json_atomic
from .config import load_config
from .latency import PhaseTimingSummary, synchronized_benchmark, torch_cuda_synchronizer
from .mapper import (
    load_mapper_artifact,
    map_source_cache_to_target_cache,
    normalise_cache_layers,
)
from .modeling import PinnedCheckpoint, QwenRotaryAdapter, load_pinned_checkpoint
from .pipeline import _decode_boundary
from .residual_rollout import (
    _apply_residual_to_base,
    _base_cache,
    _cache_to_device,
    load_residual_for_inference,
    mapper_provenance,
)


def _model_pin(pin: Any) -> PinnedCheckpoint:
    return PinnedCheckpoint(model_id=pin.model_id, revision=pin.revision)


def _tensor_hash(tensor: Any) -> str:
    return hashlib.sha256(
        tensor.detach().cpu().contiguous().numpy().tobytes()
    ).hexdigest()


def _real_tokens(
    cfg: Any, tokenizer: Any, length: int, *, sample_offset: int = 1024
) -> list[int]:
    from datasets import load_dataset

    pin = cfg.data.calibration
    dataset = load_dataset(
        pin.dataset_id, pin.name, split=pin.split, revision=pin.revision
    )
    tokens: list[int] = []
    usable = 0
    for row in dataset:
        ids = tokenizer(str(row[pin.text_key]), add_special_tokens=False).input_ids
        if len(ids) < 2:
            continue
        if usable >= sample_offset:
            tokens.extend(int(token) for token in ids)
        usable += 1
        if len(tokens) >= length:
            return tokens[:length]
    raise ValueError(f"could not collect {length} real calibration tokens")


def _summary_dict(summary: PhaseTimingSummary) -> dict[str, Any]:
    return summary.to_dict(include_samples=True)


def _legacy_cache(cache: Any) -> tuple[tuple[Any, Any], ...]:
    """Convert mapper CacheLayer objects to the tuple form boundary decode accepts."""

    return tuple(
        (layer.keys, layer.values) for layer in normalise_cache_layers(cache)
    )


def _cache_nbytes(cache: Any) -> int:
    total = 0
    for layer in normalise_cache_layers(cache):
        total += int(layer.keys.numel() * layer.keys.element_size())
        total += int(layer.values.numel() * layer.values.element_size())
    return total


def _timing_metrics(*, native: PhaseTimingSummary, transfer: PhaseTimingSummary) -> dict[str, float]:
    return {
        "p50_ms": transfer.p50_ms,
        "p95_ms": transfer.p95_ms,
        "mean_ms": transfer.mean_ms,
        "ms_saved_p50": native.p50_ms - transfer.p50_ms,
        "ms_saved_p95": native.p95_ms - transfer.p95_ms,
        "ms_saved_mean": native.mean_ms - transfer.mean_ms,
        "speedup_p50": native.p50_ms / transfer.p50_ms,
        "speedup_p95": native.p95_ms / transfer.p95_ms,
        "speedup_mean": native.mean_ms / transfer.mean_ms,
    }


def _phase_gpu_seconds(summary: PhaseTimingSummary, *, source: bool, target: bool) -> dict[str, float]:
    seconds = summary.mean_ms / 1000.0
    return {
        "source_gpu_seconds_mean": seconds if source else 0.0,
        "target_gpu_seconds_mean": seconds if target else 0.0,
        "total_gpu_seconds_mean": seconds * float(int(source) + int(target)),
    }


def _sync_all(*synchronizers: Any) -> None:
    for synchronize in synchronizers:
        synchronize()


def _benchmark(
    fn: Any,
    *,
    phase: str,
    warmups: int,
    repetitions: int,
    synchronize: Any,
) -> PhaseTimingSummary:
    return synchronized_benchmark(
        fn,
        phase=phase,
        warmups=warmups,
        repetitions=repetitions,
        synchronize=synchronize,
    )


def _cuda_peak_report(torch: Any, device: str, baseline_bytes: int, fn: Any) -> dict[str, Any]:
    """Measure peak allocated CUDA bytes for one method call.

    The reported increment is relative to the post-load resident model baseline so
    the benchmark distinguishes steady resident weights from method-specific cache
    and activation allocations.
    """

    if not str(device).startswith("cuda") or not torch.cuda.is_available():
        return {
            "peak_allocated_bytes": None,
            "incremental_peak_allocated_bytes": None,
            "baseline_allocated_bytes": baseline_bytes,
        }
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    _ = fn()
    torch.cuda.synchronize(device)
    peak_bytes = int(torch.cuda.max_memory_allocated(device))
    return {
        "peak_allocated_bytes": peak_bytes,
        "incremental_peak_allocated_bytes": max(0, peak_bytes - baseline_bytes),
        "baseline_allocated_bytes": baseline_bytes,
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    import torch

    cfg = load_config(args.config)
    runtime = cfg.runtime
    if runtime is None:
        raise ValueError("config must define runtime")
    source_device = args.source_device or args.device or runtime.device
    target_device = args.target_device or args.device or runtime.device
    dtype_name = args.dtype or runtime.dtype
    dtype = torch.bfloat16 if dtype_name in {"bfloat16", "bf16"} else torch.float32
    source = load_pinned_checkpoint(
        _model_pin(cfg.source),
        torch_dtype=dtype_name,
        device_map={"": source_device},
        local_files_only=True,
    )
    target = load_pinned_checkpoint(
        _model_pin(cfg.target),
        torch_dtype=dtype_name,
        device_map={"": target_device},
        local_files_only=True,
    )
    source.model.eval().requires_grad_(False)
    target.model.eval().requires_grad_(False)
    learned_mapper = load_mapper_artifact(args.mapper, device=target_device, dtype=dtype)
    ridge_mapper_path = args.ridge_mapper or args.mapper
    ridge_mapper = load_mapper_artifact(ridge_mapper_path, device=target_device, dtype=dtype)
    provenance = mapper_provenance(args.mapper)
    ridge_provenance = mapper_provenance(ridge_mapper_path)
    residual, residual_metadata = load_residual_for_inference(
        args.checkpoint,
        torch=torch,
        device=target_device,
        dtype=torch.float32,
        mapper_digest=provenance["mapper_digest"],
    )
    if residual_metadata["feature_mode"] == "oracle_residual":
        raise ValueError("oracle_residual is not deployable and cannot be benchmarked")
    source_loaded_model_baseline_bytes = (
        int(torch.cuda.memory_allocated(source_device))
        if str(source_device).startswith("cuda") and torch.cuda.is_available()
        else 0
    )
    target_loaded_model_baseline_bytes = (
        int(torch.cuda.memory_allocated(target_device))
        if str(target_device).startswith("cuda") and torch.cuda.is_available()
        else 0
    )
    source_rope = QwenRotaryAdapter(source.model)
    target_rope = QwenRotaryAdapter(target.model)
    maximum = max(args.prefix_lengths)
    token_ids = _real_tokens(cfg, target.tokenizer, maximum)
    all_tokens_source = torch.tensor([token_ids], device=source_device, dtype=torch.long)
    all_tokens_target = torch.tensor([token_ids], device=target_device, dtype=torch.long)
    source_synchronize = torch_cuda_synchronizer(source_device)
    target_synchronize = torch_cuda_synchronizer(target_device)
    def synchronize() -> None:
        _sync_all(source_synchronize, target_synchronize)

    rows: list[dict[str, Any]] = []

    for prefix_length in args.prefix_lengths:
        full_prefix_source = all_tokens_source[:, :prefix_length]
        full_prefix_target = all_tokens_target[:, :prefix_length]
        source_prefix = full_prefix_source[:, :-1]
        boundary = full_prefix_target[:, -1:]
        positions = torch.arange(prefix_length - 1, device=target_device)
        with torch.inference_mode():
            resident_source_output = source.model(
                input_ids=source_prefix, use_cache=True
            )
            resident_source_cache = _cache_to_device(
                resident_source_output.past_key_values, target_device
            )
        del resident_source_output

        def direct_cache(source_cache: Any = resident_source_cache) -> Any:
            return _base_cache(
                source_cache,
                learned_mapper,
                positions=positions,
                source_rope=source_rope,
                target_rope=target_rope,
                base_mode="direct",
            )

        def ridge_cache(source_cache: Any = resident_source_cache) -> Any:
            return map_source_cache_to_target_cache(
                source_cache,
                ridge_mapper,
                positions=positions,
                source_rope=source_rope,
                target_rope=target_rope,
            )

        def learned_cache(source_cache: Any = resident_source_cache) -> Any:
            base = _base_cache(
                source_cache,
                learned_mapper,
                positions=positions,
                source_rope=source_rope,
                target_rope=target_rope,
                base_mode=residual_metadata["base_mode"],
            )
            return _apply_residual_to_base(
                base,
                residual,
                positions=positions,
                base_mode=residual_metadata["base_mode"],
                source_rope=source_rope,
                target_rope=target_rope,
                source_cache=source_cache,
                target_cache=None,
                feature_mode=residual_metadata["feature_mode"],
            )

        def optimized_base_cache(source_cache: Any = resident_source_cache) -> Any:
            return _base_cache(
                source_cache,
                learned_mapper,
                positions=positions,
                source_rope=source_rope,
                target_rope=target_rope,
                base_mode=residual_metadata["base_mode"],
            )

        def residual_only(base: Any | None = None, source_cache: Any = resident_source_cache) -> Any:
            return _apply_residual_to_base(
                base if base is not None else optimized_base_cache(source_cache),
                residual,
                positions=positions,
                base_mode=residual_metadata["base_mode"],
                source_rope=source_rope,
                target_rope=target_rope,
                source_cache=source_cache,
                target_cache=None,
                feature_mode=residual_metadata["feature_mode"],
            )

        def boundary_logits(cache: Any) -> Any:
            return _decode_boundary(target.model, boundary, _legacy_cache(cache)).logits[
                :, -1, :
            ]

        def direct_online() -> Any:
            return boundary_logits(direct_cache())

        def ridge_online() -> Any:
            return boundary_logits(ridge_cache())

        def learned_online() -> Any:
            return boundary_logits(learned_cache())

        def native_prefill() -> Any:
            with torch.inference_mode():
                return target.model(input_ids=full_prefix_target, use_cache=True).logits[
                    :, -1, :
                ]

        def source_prefill() -> Any:
            with torch.inference_mode():
                return source.model(input_ids=source_prefix, use_cache=True).logits[
                    :, -1, :
                ]

        def cold_online(kind: str) -> Any:
            with torch.inference_mode():
                output = source.model(input_ids=source_prefix, use_cache=True)
            cache = _cache_to_device(output.past_key_values, target_device)
            if kind == "direct":
                mapped = _base_cache(
                    cache,
                    learned_mapper,
                    positions=positions,
                    source_rope=source_rope,
                    target_rope=target_rope,
                    base_mode="direct",
                )
            elif kind == "ridge":
                mapped = map_source_cache_to_target_cache(
                    cache,
                    ridge_mapper,
                    positions=positions,
                    source_rope=source_rope,
                    target_rope=target_rope,
                )
            elif kind == "learned":
                base = _base_cache(
                    cache,
                    learned_mapper,
                    positions=positions,
                    source_rope=source_rope,
                    target_rope=target_rope,
                    base_mode=residual_metadata["base_mode"],
                )
                mapped = _apply_residual_to_base(
                    base,
                    residual,
                    positions=positions,
                    base_mode=residual_metadata["base_mode"],
                    source_rope=source_rope,
                    target_rope=target_rope,
                    source_cache=cache,
                    target_cache=None,
                    feature_mode=residual_metadata["feature_mode"],
                )
            else:
                raise ValueError(kind)
            return boundary_logits(mapped)

        methods = {
            "direct": direct_online,
            "ridge_mapped": ridge_online,
            "optimized_mapped": learned_online,
            "target_native": native_prefill,
        }
        reference = native_prefill()
        correctness: dict[str, Any] = {}
        for name, fn in methods.items():
            logits = fn()
            correctness[name] = {
                "finite": bool(torch.isfinite(logits).all().item()),
                "shape": list(logits.shape),
                "top1": int(logits.argmax(dim=-1).item()),
            }
            if logits.shape != reference.shape or not correctness[name]["finite"]:
                raise ValueError(f"invalid {name} benchmark output")

        cuda_peak_allocated_vram = {
            "source": {
                "source_prefill": _cuda_peak_report(
                    torch, source_device, source_loaded_model_baseline_bytes, source_prefill
                )
            },
            "target": {
                "target_native": _cuda_peak_report(
                    torch, target_device, target_loaded_model_baseline_bytes, native_prefill
                ),
                "direct": _cuda_peak_report(
                    torch, target_device, target_loaded_model_baseline_bytes, direct_online
                ),
                "ridge_mapped": _cuda_peak_report(
                    torch, target_device, target_loaded_model_baseline_bytes, ridge_online
                ),
                "optimized_mapped": _cuda_peak_report(
                    torch, target_device, target_loaded_model_baseline_bytes, learned_online
                ),
            },
        }

        timings = {
            "source_prefill": _benchmark(
                source_prefill,
                phase="source_prefill",
                warmups=args.warmups,
                repetitions=args.repetitions,
                synchronize=synchronize,
            ),
            "direct_online": _benchmark(
                direct_online,
                phase="direct_online",
                warmups=args.warmups,
                repetitions=args.repetitions,
                synchronize=synchronize,
            ),
            "direct_mapping": _benchmark(
                direct_cache,
                phase="direct_mapping",
                warmups=args.warmups,
                repetitions=args.repetitions,
                synchronize=synchronize,
            ),
            "ridge_mapping": _benchmark(
                ridge_cache,
                phase="ridge_mapping",
                warmups=args.warmups,
                repetitions=args.repetitions,
                synchronize=synchronize,
            ),
            "ridge_online": _benchmark(
                ridge_online,
                phase="ridge_online",
                warmups=args.warmups,
                repetitions=args.repetitions,
                synchronize=synchronize,
            ),
            "learned_mapping": _benchmark(
                learned_cache,
                phase="learned_mapping",
                warmups=args.warmups,
                repetitions=args.repetitions,
                synchronize=synchronize,
            ),
            "optimized_base_mapping": _benchmark(
                optimized_base_cache,
                phase="optimized_base_mapping",
                warmups=args.warmups,
                repetitions=args.repetitions,
                synchronize=synchronize,
            ),
            "optimized_residual_only": _benchmark(
                residual_only,
                phase="optimized_residual_only",
                warmups=args.warmups,
                repetitions=args.repetitions,
                synchronize=synchronize,
            ),
            "learned_online": _benchmark(
                learned_online,
                phase="learned_online",
                warmups=args.warmups,
                repetitions=args.repetitions,
                synchronize=synchronize,
            ),
            "native_prefill": _benchmark(
                native_prefill,
                phase="native_prefill",
                warmups=args.warmups,
                repetitions=args.repetitions,
                synchronize=synchronize,
            ),
            "direct_cold_context": _benchmark(
                lambda: cold_online("direct"),
                phase="direct_cold_context",
                warmups=args.warmups,
                repetitions=args.repetitions,
                synchronize=synchronize,
            ),
            "ridge_cold_context": _benchmark(
                lambda: cold_online("ridge"),
                phase="ridge_cold_context",
                warmups=args.warmups,
                repetitions=args.repetitions,
                synchronize=synchronize,
            ),
            "learned_cold_context": _benchmark(
                lambda: cold_online("learned"),
                phase="learned_cold_context",
                warmups=args.warmups,
                repetitions=args.repetitions,
                synchronize=synchronize,
            ),
        }
        transferred_bytes = _cache_nbytes(resident_source_cache)
        arm_timings = {
            "target_native": timings["native_prefill"],
            "direct": timings["direct_cold_context"],
            "ridge_mapped": timings["ridge_cold_context"],
            "optimized_mapped": timings["learned_cold_context"],
        }
        phase_gpu_seconds = {
            "source_prefill": _phase_gpu_seconds(
                timings["source_prefill"], source=True, target=False
            ),
            "target_native": _phase_gpu_seconds(
                timings["native_prefill"], source=False, target=True
            ),
            "direct": _phase_gpu_seconds(
                timings["direct_cold_context"], source=True, target=True
            ),
            "ridge_mapped": _phase_gpu_seconds(
                timings["ridge_cold_context"], source=True, target=True
            ),
            "optimized_mapped": _phase_gpu_seconds(
                timings["learned_cold_context"], source=True, target=True
            ),
        }
        rows.append(
            {
                "prefix_length": prefix_length,
                "token_sha256": _tensor_hash(full_prefix_target),
                "correctness": correctness,
                "arms": {
                    name: _summary_dict(value) for name, value in arm_timings.items()
                },
                "arm_metrics_vs_target_native": {
                    name: _timing_metrics(
                        native=timings["native_prefill"], transfer=value
                    )
                    for name, value in arm_timings.items()
                    if name != "target_native"
                },
                "timings": {
                    name: _summary_dict(value) for name, value in timings.items()
                },
                "mapping_only_timings": {
                    "direct": _summary_dict(timings["direct_mapping"]),
                    "ridge_mapped": _summary_dict(timings["ridge_mapping"]),
                    "optimized_mapped": _summary_dict(timings["optimized_base_mapping"]),
                },
                "residual_only_timings": {
                    "optimized_mapped": _summary_dict(timings["optimized_residual_only"]),
                },
                "transferred_bytes": transferred_bytes,
                "phase_gpu_seconds": phase_gpu_seconds,
                "cuda_peak_allocated_vram": cuda_peak_allocated_vram,
            }
        )
        write_json_atomic(args.output, {"status": "running", "cells": rows})
        del resident_source_cache
        if str(source_device).startswith("cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()
        if str(target_device).startswith("cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()

    payload = {
        "schema_version": "minitron-llama-four-way-ttft/v1",
        "status": "complete",
        "config": str(args.config),
        "learned_mapper": provenance,
        "ridge_mapper": ridge_provenance,
        "residual_checkpoint": str(args.checkpoint),
        "residual_checkpoint_bytes": args.checkpoint.stat().st_size,
        "residual_metadata": residual_metadata,
        "residual_parameter_count": sum(
            parameter.numel() for parameter in residual.parameters()
        ),
        "learned_mapper_bytes": args.mapper.stat().st_size,
        "ridge_mapper_bytes": ridge_mapper_path.stat().st_size,
        "source_device": source_device,
        "target_device": target_device,
        "source_gpu": (
            torch.cuda.get_device_name(source_device)
            if str(source_device).startswith("cuda") and torch.cuda.is_available()
            else None
        ),
        "target_gpu": (
            torch.cuda.get_device_name(target_device)
            if str(target_device).startswith("cuda") and torch.cuda.is_available()
            else None
        ),
        "source_loaded_model_baseline_bytes": source_loaded_model_baseline_bytes,
        "target_loaded_model_baseline_bytes": target_loaded_model_baseline_bytes,
        "dtype": dtype_name,
        "warmups": args.warmups,
        "repetitions": args.repetitions,
        "online_source_prefill_included": False,
        "e2e_arms_include_source_prefill_transfer_mapping_decode_sync": True,
        "cold_context_source_prefill_included": True,
        "provenance": {
            "checkpoint_path": str(args.checkpoint),
            "checkpoint_metadata": residual_metadata,
            "learned_mapper": provenance,
            "ridge_mapper": ridge_provenance,
            "source_checkpoint": {"model_id": cfg.source.model_id, "revision": cfg.source.revision},
            "target_checkpoint": {"model_id": cfg.target.model_id, "revision": cfg.target.revision},
            "feature_mode": residual_metadata.get("feature_mode"),
            "base_mode": residual_metadata.get("base_mode"),
        },
        "cells": rows,
    }
    write_json_atomic(args.output, payload)
    return payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--mapper", type=Path, required=True)
    parser.add_argument("--ridge-mapper", type=Path)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--prefix-lengths",
        type=int,
        nargs="+",
        default=(128, 512, 2048, 4096, 8192, 16384),
    )
    parser.add_argument("--warmups", type=int, default=20)
    parser.add_argument("--repetitions", type=int, default=50)
    parser.add_argument("--device", default="cuda", help="Backward-compatible device used for both source and target unless split devices are supplied")
    parser.add_argument("--source-device", help="Device for the source model and source prefill")
    parser.add_argument("--target-device", help="Device for target model, mapper, residual, injection, and decode")
    parser.add_argument("--dtype", default="bfloat16")
    args = parser.parse_args()
    if any(length < 2 for length in args.prefix_lengths):
        parser.error("prefix lengths must be at least two")
    if args.warmups < 0 or args.repetitions <= 0:
        parser.error("warmups must be non-negative and repetitions positive")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    return args


def main() -> None:
    payload = run(parse_args())
    print(
        json.dumps(
            {"status": payload["status"], "cells": len(payload["cells"])},
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
