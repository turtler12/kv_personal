"""Synthetic paired microbenchmark for selected-layer Ultravox cache transfer.

This hook reads no campaign data and loads no model. It must be launched explicitly
on a two-GPU host. Every timed shape first requires bitwise equality between the
historical per-tensor path and the experimental batched path.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path
from typing import Any, Callable, Sequence

from router.research.real_kv_transfer.mapper import CacheLayer
from router.research.real_kv_transfer.ultravox_70b_to_8b_benchmark import (
    selected_cache_to_device,
)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source-device", default="cuda:0")
    parser.add_argument("--target-device", default="cuda:1")
    parser.add_argument("--source-layers", type=int, default=80)
    parser.add_argument("--selected-layers", type=int, default=64)
    parser.add_argument("--sequence-lengths", type=int, nargs="+", default=(256, 1024, 4096))
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--kv-heads", type=int, default=8)
    parser.add_argument("--head-dim", type=int, default=128)
    parser.add_argument("--warmups", type=int, default=5)
    parser.add_argument("--repetitions", type=int, default=30)
    args = parser.parse_args(argv)
    if (args.source_device, args.target_device) != ("cuda:0", "cuda:1"):
        parser.error("the H100 validation contract requires source cuda:0 and target cuda:1")
    if not 0 < args.selected_layers <= args.source_layers:
        parser.error("selected-layers must be within [1, source-layers]")
    if any(length <= 0 for length in args.sequence_lengths):
        parser.error("sequence lengths must be positive")
    if min(args.batch_size, args.kv_heads, args.head_dim, args.repetitions) <= 0:
        parser.error("tensor dimensions and repetitions must be positive")
    if args.warmups < 1:
        parser.error("warmups must be positive")
    return args


def _synchronize(torch: Any, *devices: str) -> None:
    for device in devices:
        torch.cuda.synchronize(device)


def _timed(
    torch: Any, devices: tuple[str, str], call: Callable[[], Any]
) -> tuple[Any, float]:
    _synchronize(torch, *devices)
    started = time.perf_counter()
    value = call()
    _synchronize(torch, *devices)
    return value, (time.perf_counter() - started) * 1000.0


def _percentile(values: Sequence[float], quantile: float) -> float:
    ordered = sorted(values)
    return float(ordered[round((len(ordered) - 1) * quantile)])


def _summary(values: Sequence[float]) -> dict[str, float]:
    return {
        "median_ms": float(statistics.median(values)),
        "p10_ms": _percentile(values, 0.10),
        "p90_ms": _percentile(values, 0.90),
        "min_ms": float(min(values)),
        "max_ms": float(max(values)),
    }


def _assert_bitwise_equal(
    torch: Any,
    reference: tuple[CacheLayer, ...],
    candidate: tuple[CacheLayer, ...],
    selected: tuple[int, ...],
) -> None:
    selected_set = set(selected)
    if len(reference) != len(candidate):
        raise AssertionError("transfer paths returned different layer counts")
    for index, (expected, actual) in enumerate(zip(reference, candidate, strict=True)):
        if index not in selected_set:
            if not (
                expected.keys is expected.values is actual.keys is actual.values is None
            ):
                raise AssertionError(f"unselected layer {index} was materialized")
            continue
        for kind, expected_tensor, actual_tensor in (
            ("key", expected.keys, actual.keys),
            ("value", expected.values, actual.values),
        ):
            if expected_tensor.dtype != actual_tensor.dtype:
                raise AssertionError(f"layer {index} {kind} dtype differs")
            if expected_tensor.device != actual_tensor.device:
                raise AssertionError(f"layer {index} {kind} device differs")
            if not torch.equal(expected_tensor, actual_tensor):
                raise AssertionError(f"layer {index} {kind} is not bitwise equal")


def run(args: argparse.Namespace) -> dict[str, Any]:
    import torch

    if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
        raise RuntimeError("two visible CUDA GPUs are required")
    if not torch.cuda.can_device_access_peer(0, 1):
        raise RuntimeError("cuda:0 cannot access cuda:1 through peer access")

    selected = tuple(range(args.selected_layers))
    records: list[dict[str, Any]] = []
    shape_prefix = (args.batch_size, args.kv_heads)
    devices = (args.source_device, args.target_device)
    for sequence_length in args.sequence_lengths:
        shape = (*shape_prefix, sequence_length, args.head_dim)
        source_cache = tuple(
            (
                torch.randn(shape, device=args.source_device, dtype=torch.bfloat16),
                torch.randn(shape, device=args.source_device, dtype=torch.bfloat16),
            )
            for _ in range(args.source_layers)
        )

        def transfer(mode: str) -> tuple[CacheLayer, ...]:
            return selected_cache_to_device(
                source_cache,
                selected,
                device=args.target_device,
                dtype=torch.bfloat16,
                mode=mode,  # type: ignore[arg-type]
            )

        reference, _ = _timed(torch, devices, lambda: transfer("per-tensor"))
        candidate, _ = _timed(torch, devices, lambda: transfer("batched"))
        _assert_bitwise_equal(torch, reference, candidate, selected)
        del reference, candidate

        for _ in range(args.warmups):
            for mode in ("per-tensor", "batched"):
                output = transfer(mode)
                _synchronize(torch, *devices)
                del output

        timings = {"per-tensor": [], "batched": []}
        for repetition in range(args.repetitions):
            modes = ("per-tensor", "batched")
            if repetition % 2:
                modes = tuple(reversed(modes))
            for mode in modes:
                output, elapsed_ms = _timed(torch, devices, lambda mode=mode: transfer(mode))
                timings[mode].append(elapsed_ms)
                del output

        baseline = _summary(timings["per-tensor"])
        batched = _summary(timings["batched"])
        records.append(
            {
                "sequence_length": sequence_length,
                "shape_per_tensor": shape,
                "selected_tensors": 2 * len(selected),
                "bitwise_equal": True,
                "per_tensor": baseline,
                "batched": batched,
                "median_speedup": baseline["median_ms"] / batched["median_ms"],
            }
        )
        source_cache = ()
        torch.cuda.empty_cache()

    payload = {
        "schema_version": "ultravox-selected-p2p-microbenchmark/v1",
        "synthetic_only": True,
        "historical_default": "per-tensor",
        "experimental_opt_in": "batched",
        "source_device": args.source_device,
        "target_device": args.target_device,
        "source_layers": args.source_layers,
        "selected_layers": selected,
        "warmups": args.warmups,
        "repetitions": args.repetitions,
        "gpu_names": [torch.cuda.get_device_name(index) for index in (0, 1)],
        "torch_version": torch.__version__,
        "records": records,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    return payload


def main() -> None:
    run(parse_args())


if __name__ == "__main__":
    main()
