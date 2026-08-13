"""Reproducible planning economics for Qwen3 cross-model KV-cache transfer.

The latency anchors come from Heo et al., "Cross-Model KV Cache Transfer in
LLM Families", Table 5. Values beyond 32K are explicitly reported as planning
extrapolations rather than measurements.
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

PAPER_URL = "https://arxiv.org/html/2608.03893"
MEASURED_TOKENS = (64, 8_192, 32_768)
MEASURED_MAPPER_MS = (14.0, 67.8, 277.6)
MEASURED_REPREFILL_MS = (61.7, 1_154.8, 6_975.3)
MAPPER_SIZE_GB = 4.0
MAPPER_FIT_MINUTES = 52.0
MAPPER_FIT_GPU_COUNT = 8


@dataclass(frozen=True, slots=True)
class KvShape:
    """Fields that determine a decoder's unquantized KV-cache footprint."""

    layers: int
    kv_heads: int
    head_dim: int
    dtype_bytes: int = 2


QWEN3_14B = KvShape(layers=40, kv_heads=8, head_dim=128)
QWEN3_32B = KvShape(layers=64, kv_heads=8, head_dim=128)


def kv_cache_bytes(tokens: int, shape: KvShape) -> int:
    """Return K-plus-V cache bytes for one batch element."""

    if tokens <= 0:
        raise ValueError("tokens must be positive")
    return tokens * 2 * shape.layers * shape.kv_heads * shape.head_dim * shape.dtype_bytes


def build_report(
    *,
    tokens: int = 100_000,
    gpu_count: int = 8,
    gpu_hourly_usd: float = 4.0,
    mapper_load_bandwidth_gb_per_s: tuple[float, float] = (25.0, 50.0),
    network_gbps: float = 100.0,
    network_usd_per_gb: float = 0.01,
) -> dict[str, Any]:
    """Build an assumption-explicit cost report for Qwen3 14B to 32B."""

    _require_positive_int(tokens, "tokens")
    _require_positive_int(gpu_count, "gpu_count")
    _require_positive(gpu_hourly_usd, "gpu_hourly_usd")
    slow_load, fast_load = sorted(mapper_load_bandwidth_gb_per_s)
    _require_positive(slow_load, "mapper_load_bandwidth_gb_per_s")
    _require_positive(fast_load, "mapper_load_bandwidth_gb_per_s")
    _require_positive(network_gbps, "network_gbps")
    if not math.isfinite(network_usd_per_gb) or network_usd_per_gb < 0:
        raise ValueError("network_usd_per_gb must be finite and non-negative")

    prefill_seconds = _prefill_seconds(tokens)
    mapper_seconds = _mapper_seconds(tokens)
    prefill_cost = _gpu_cost_range(prefill_seconds, gpu_count, gpu_hourly_usd)
    mapper_hot_cost = _gpu_cost_range(mapper_seconds, gpu_count, gpu_hourly_usd)

    mapper_load_seconds = _ordered_range(
        MAPPER_SIZE_GB / fast_load,
        MAPPER_SIZE_GB / slow_load,
    )
    mapper_cold_seconds = _add_ranges(mapper_seconds, mapper_load_seconds)
    mapper_cold_cost = _gpu_cost_range(mapper_cold_seconds, gpu_count, gpu_hourly_usd)

    source_bytes = kv_cache_bytes(tokens, QWEN3_14B)
    target_bytes = kv_cache_bytes(tokens, QWEN3_32B)
    fit_cost = MAPPER_FIT_GPU_COUNT * gpu_hourly_usd * MAPPER_FIT_MINUTES / 60.0
    savings = _ordered_range(
        prefill_cost["low"] - mapper_hot_cost["high"],
        prefill_cost["high"] - mapper_hot_cost["low"],
    )
    break_even = {
        "low_switches": math.ceil(fit_cost / savings["high"]),
        "high_switches": math.ceil(fit_cost / savings["low"]),
    }

    source_gb = source_bytes / 1e9
    network_seconds = source_bytes * 8 / (network_gbps * 1e9)
    network_charge = source_gb * network_usd_per_gb
    network_wait_cost = _gpu_cost(network_seconds, gpu_count, gpu_hourly_usd)
    cross_host_cost = _ordered_range(
        mapper_hot_cost["low"] + network_charge + network_wait_cost,
        mapper_hot_cost["high"] + network_charge + network_wait_cost,
    )

    amortized = {
        str(switches): _ordered_range(
            mapper_hot_cost["low"] + fit_cost / switches,
            mapper_hot_cost["high"] + fit_cost / switches,
        )
        for switches in (100, 1_000, 10_000)
    }

    return {
        "schema_version": "trustrouter.kv-transfer-economics.v1",
        "status": _evidence_status(tokens),
        "pair": {"source": "Qwen3-14B", "target": "Qwen3-32B"},
        "assumptions": {
            "tokens": tokens,
            "gpu_count": gpu_count,
            "gpu_hourly_usd": gpu_hourly_usd,
            "batch_size": 1,
            "models_already_loaded": True,
            "source_prefill_is_sunk": True,
            "output_decode_excluded": True,
            "dtype": "bfloat16",
            "placement": "same-node NVLink unless cross_host is selected",
            "latency_anchor_gpu_count": 8,
        },
        "measured_evidence": {
            "source": PAPER_URL,
            "hardware": "single 8xH100 NVLink node",
            "tokens": list(MEASURED_TOKENS),
            "mapper_ms": list(MEASURED_MAPPER_MS),
            "target_reprefill_ms": list(MEASURED_REPREFILL_MS),
            "maximum_measured_tokens": max(MEASURED_TOKENS),
        },
        "cache": {
            "source_bytes": source_bytes,
            "source_decimal_gb": source_gb,
            "source_gib": source_bytes / 2**30,
            "target_bytes": target_bytes,
            "target_decimal_gb": target_bytes / 1e9,
            "target_gib": target_bytes / 2**30,
            "target_cache_required_by_both_paths": True,
        },
        "conventional_reprefill": {
            "seconds": prefill_seconds,
            "cost_usd": prefill_cost,
            "target_cache_write_included": True,
        },
        "kv_transfer": {
            "hot_seconds": mapper_seconds,
            "hot_cost_usd": mapper_hot_cost,
            "cold_mapper_load_seconds": mapper_load_seconds,
            "cold_total_seconds": mapper_cold_seconds,
            "cold_total_cost_usd": mapper_cold_cost,
            "mapper_size_gb": MAPPER_SIZE_GB,
        },
        "comparison": {
            "speedup": _ordered_range(
                prefill_seconds["low"] / mapper_seconds["high"],
                prefill_seconds["high"] / mapper_seconds["low"],
            ),
            "cost_reduction_fraction": _ordered_range(
                1.0 - mapper_hot_cost["high"] / prefill_cost["low"],
                1.0 - mapper_hot_cost["low"] / prefill_cost["high"],
            ),
            "savings_per_hot_switch_usd": savings,
        },
        "one_time_mapper_fit": {
            "minutes": MAPPER_FIT_MINUTES,
            "gpu_count": MAPPER_FIT_GPU_COUNT,
            "cost_usd": fit_cost,
            "break_even_switches": break_even,
            "amortized_hot_cost_usd": amortized,
        },
        "cross_host": {
            "network_gbps": network_gbps,
            "network_usd_per_gb": network_usd_per_gb,
            "source_cache_transfer_seconds": network_seconds,
            "network_charge_usd": network_charge,
            "gpu_wait_cost_usd": network_wait_cost,
            "total_cost_usd_before_fit": cross_host_cost,
        },
        "limitations": [
            "Latency beyond 32768 tokens is extrapolated from Table 5, not measured.",
            "Vanilla Qwen3-14B and Qwen3-32B advertise 40960 native positions.",
            "A 100K run requires an extended-context deployment and pair-specific quality gates.",
            "The local TrustRouter Qwen3-0.6B to 1.7B H100 POC failed its 0.80 top-1 gate at 0.61.",
            "Dollar costs are marginal GPU-time economics, not necessarily a cloud invoice change.",
            (
                "Changing gpu_count changes dollar costing only; it does not rescale the "
                "8xH100 timings."
            ),
        ],
    }


def _prefill_seconds(tokens: int) -> dict[str, float]:
    exact = _exact_measurement(tokens, MEASURED_REPREFILL_MS)
    if exact is not None:
        return _ordered_range(exact / 1_000.0, exact / 1_000.0)
    power = _power_law_projection(
        MEASURED_TOKENS[-2],
        MEASURED_REPREFILL_MS[-2],
        MEASURED_TOKENS[-1],
        MEASURED_REPREFILL_MS[-1],
        tokens,
    )
    quadratic = _lagrange_projection(MEASURED_TOKENS, MEASURED_REPREFILL_MS, tokens)
    return _ordered_range(power / 1_000.0, quadratic / 1_000.0)


def _mapper_seconds(tokens: int) -> dict[str, float]:
    exact = _exact_measurement(tokens, MEASURED_MAPPER_MS)
    if exact is not None:
        return _ordered_range(exact / 1_000.0, exact / 1_000.0)
    linear = _linear_projection(MEASURED_TOKENS, MEASURED_MAPPER_MS, tokens)
    proportional = MEASURED_MAPPER_MS[-1] * tokens / MEASURED_TOKENS[-1]
    return _ordered_range(linear / 1_000.0, proportional / 1_000.0)


def _exact_measurement(tokens: int, values: Sequence[float]) -> float | None:
    try:
        index = MEASURED_TOKENS.index(tokens)
    except ValueError:
        return None
    return values[index]


def _evidence_status(tokens: int) -> str:
    if tokens in MEASURED_TOKENS:
        return "measured_latency_anchor"
    if min(MEASURED_TOKENS) < tokens < max(MEASURED_TOKENS):
        return "planning_interpolation"
    return "planning_extrapolation"


def _power_law_projection(x1: float, y1: float, x2: float, y2: float, x: float) -> float:
    exponent = math.log(y2 / y1) / math.log(x2 / x1)
    return y2 * (x / x2) ** exponent


def _lagrange_projection(xs: Sequence[float], ys: Sequence[float], x: float) -> float:
    if len(xs) != len(ys) or len(xs) < 2:
        raise ValueError("projection points must have equal lengths of at least two")
    total = 0.0
    for i, (xi, yi) in enumerate(zip(xs, ys, strict=True)):
        basis = 1.0
        for j, xj in enumerate(xs):
            if i != j:
                basis *= (x - xj) / (xi - xj)
        total += yi * basis
    return total


def _linear_projection(xs: Sequence[float], ys: Sequence[float], x: float) -> float:
    if len(xs) != len(ys) or len(xs) < 2:
        raise ValueError("projection points must have equal lengths of at least two")
    mean_x = sum(xs) / len(xs)
    mean_y = sum(ys) / len(ys)
    denominator = sum((value - mean_x) ** 2 for value in xs)
    slope = (
        sum(
            (x_value - mean_x) * (y_value - mean_y) for x_value, y_value in zip(xs, ys, strict=True)
        )
        / denominator
    )
    intercept = mean_y - slope * mean_x
    return intercept + slope * x


def _gpu_cost(seconds: float, gpu_count: int, gpu_hourly_usd: float) -> float:
    return seconds * gpu_count * gpu_hourly_usd / 3_600.0


def _gpu_cost_range(
    seconds: dict[str, float], gpu_count: int, gpu_hourly_usd: float
) -> dict[str, float]:
    return _ordered_range(
        _gpu_cost(seconds["low"], gpu_count, gpu_hourly_usd),
        _gpu_cost(seconds["high"], gpu_count, gpu_hourly_usd),
    )


def _ordered_range(first: float, second: float) -> dict[str, float]:
    return {"low": min(first, second), "high": max(first, second)}


def _add_ranges(first: dict[str, float], second: dict[str, float]) -> dict[str, float]:
    return _ordered_range(first["low"] + second["low"], first["high"] + second["high"])


def _require_positive(value: float, name: str) -> None:
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")


def _require_positive_int(value: int, name: str) -> None:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive integer")


def _positive_int(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("value must be a positive integer") from exc
    if parsed <= 0:
        raise argparse.ArgumentTypeError("value must be a positive integer")
    return parsed


def _positive_float(value: str) -> float:
    try:
        parsed = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("value must be finite and positive") from exc
    if not math.isfinite(parsed) or parsed <= 0:
        raise argparse.ArgumentTypeError("value must be finite and positive")
    return parsed


def _non_negative_float(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed) or parsed < 0:
        raise argparse.ArgumentTypeError("value must be finite and non-negative")
    return parsed


def build_parser() -> argparse.ArgumentParser:
    """Build the public planning-calculator CLI."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", type=_positive_int, default=100_000)
    parser.add_argument("--gpu-count", type=_positive_int, default=8)
    parser.add_argument("--gpu-hourly-usd", type=_positive_float, default=4.0)
    parser.add_argument("--network-gbps", type=_positive_float, default=100.0)
    parser.add_argument("--network-usd-per-gb", type=_non_negative_float, default=0.01)
    parser.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the planning calculator."""

    args = build_parser().parse_args(argv)
    report = build_report(
        tokens=args.tokens,
        gpu_count=args.gpu_count,
        gpu_hourly_usd=args.gpu_hourly_usd,
        network_gbps=args.network_gbps,
        network_usd_per_gb=args.network_usd_per_gb,
    )
    if args.json:
        print(json.dumps(report, sort_keys=True))
    else:
        print(_render_text(report))
    return 0


def _render_text(report: dict[str, Any]) -> str:
    assumptions = report["assumptions"]
    conventional = report["conventional_reprefill"]
    transfer = report["kv_transfer"]
    comparison = report["comparison"]
    return "\n".join(
        (
            f"Qwen3-14B -> Qwen3-32B at {assumptions['tokens']:,} tokens",
            f"Status: {report['status']}",
            f"Conventional re-prefill: {_format_range(conventional['cost_usd'])} USD",
            f"KV transfer, mapper hot: {_format_range(transfer['hot_cost_usd'])} USD",
            f"KV transfer, mapper cold: {_format_range(transfer['cold_total_cost_usd'])} USD",
            f"Speedup: {_format_range(comparison['speedup'])}x",
            f"Cost reduction: {_format_range(comparison['cost_reduction_fraction'], scale=100)}%",
            f"Evidence: {PAPER_URL}",
        )
    )


def _format_range(value: dict[str, float], *, scale: float = 1.0) -> str:
    return f"{value['low'] * scale:.6f}-{value['high'] * scale:.6f}"


if __name__ == "__main__":
    raise SystemExit(main())
