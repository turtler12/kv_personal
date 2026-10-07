"""Deterministic cache-error metrics for the fixed E64 diagnostic."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

LAYERS = 40
CONTENT_WIDTH = 2048
COMPONENT_WIDTH = 1024
COMPONENTS = ("key", "value")
ENDPOINTS = (
    "pure_kl_control_endpoint_03456",
    "direct_map_endpoint_03456",
)
BUCKETS = ("approximately-256", "approximately-512")
CASES_PER_BUCKET = 32
EXPECTED_CASES = 64
EXPECTED_CASE_ROWS = LAYERS * len(COMPONENTS)
EXPECTED_TOTAL_ROWS = len(ENDPOINTS) * EXPECTED_CASES * EXPECTED_CASE_ROWS


class CacheErrorMetricError(ValueError):
    """Raised when fixed diagnostic metric evidence is malformed."""


def _number(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise CacheErrorMetricError(f"{label} is not a finite number")
    result = float(value)
    if not math.isfinite(result):
        raise CacheErrorMetricError(f"{label} is not finite")
    return result


def _ordered_total(values: Sequence[float], label: str) -> float:
    total = 0.0
    for value in values:
        total = _number(total + value, label)
    return total


def compute_case_metrics(
    mapped: Any,
    native: Any,
) -> list[dict[str, Any]]:
    """Return exact per-layer K/V SSE, centered SST, and normalized error.

    Inputs are FP32 Torch tensors or NumPy arrays with shape
    ``[40, prefix_tokens, 2048]``. Each layer/component is copied into bounded,
    contiguous NumPy FP64 work buffers. ``np.add.accumulate`` fixes token-order
    coordinate sums and C-order flattened SSE/SST sums without Python scalar loops.
    """

    import numpy as np

    expected_shape = (
        (LAYERS, int(mapped.shape[1]), CONTENT_WIDTH)
        if getattr(mapped, "ndim", None) == 3
        else None
    )
    if (
        expected_shape is None
        or tuple(mapped.shape) != expected_shape
        or tuple(native.shape) != expected_shape
        or mapped.shape[1] <= 0
    ):
        raise CacheErrorMetricError(
            "mapped/native tensors must share FP32 [40,prefix_tokens,2048] geometry"
        )
    token_count = int(mapped.shape[1])
    records: list[dict[str, Any]] = []
    for layer_index in range(LAYERS):
        for component_index, component in enumerate(COMPONENTS):
            start = component_index * COMPONENT_WIDTH
            stop = start + COMPONENT_WIDTH
            mapped_component = _numpy_component(mapped, layer_index, start, stop, np)
            native_component = _numpy_component(native, layer_index, start, stop, np)
            coordinate_history = np.add.accumulate(native_component, axis=0)
            coordinate_sums = coordinate_history[-1].copy()
            del coordinate_history
            means = coordinate_sums / token_count
            mapped_component -= native_component
            np.square(mapped_component, out=mapped_component)
            sse = _ordered_numpy_total(mapped_component, np)
            native_component -= means
            np.square(native_component, out=native_component)
            sst = _ordered_numpy_total(native_component, np)
            if sst <= 0.0:
                raise CacheErrorMetricError(
                    f"native centered SST is not positive for {layer_index}/{component}"
                )
            normalized = sse / sst
            if not math.isfinite(normalized):
                raise CacheErrorMetricError("normalized cache error is not finite")
            records.append(
                {
                    "layer": layer_index,
                    "component": component,
                    "sse": sse,
                    "sst": sst,
                    "normalized_error": normalized,
                }
            )
    if len(records) != EXPECTED_CASE_ROWS:
        raise CacheErrorMetricError("per-case layer/component inventory changed")
    return records


def _numpy_component(value: Any, layer: int, start: int, stop: int, np: Any) -> Any:
    component = value[layer, :, start:stop]
    if hasattr(component, "detach"):
        component = component.detach().to(device="cpu").contiguous().numpy()
    array = np.asarray(component)
    if (
        array.dtype != np.float32
        or array.ndim != 2
        or array.shape[1] != COMPONENT_WIDTH
    ):
        raise CacheErrorMetricError("cache content component must be a FP32 matrix")
    if not bool(np.isfinite(array).all()):
        raise CacheErrorMetricError("mapped/native tensor is not finite")
    return np.ascontiguousarray(array, dtype=np.float64)


def _ordered_numpy_total(value: Any, np: Any) -> float:
    flattened = value.reshape(-1, order="C")
    np.add.accumulate(flattened, out=flattened)
    result = float(flattened[-1])
    if not math.isfinite(result):
        raise CacheErrorMetricError("ordered FP64 total is not finite")
    return result


def summarize_e64(
    case_order: Sequence[str],
    bucket_by_case: Mapping[str, str],
    metrics_by_endpoint: Mapping[str, Mapping[str, Sequence[Mapping[str, Any]]]],
) -> dict[str, Any]:
    """Aggregate the fixed two-endpoint E64 without ranking or selection."""

    if (
        len(case_order) != EXPECTED_CASES
        or len(set(case_order)) != EXPECTED_CASES
        or set(bucket_by_case) != set(case_order)
        or set(metrics_by_endpoint) != set(ENDPOINTS)
        or any(set(metrics_by_endpoint[name]) != set(case_order) for name in ENDPOINTS)
    ):
        raise CacheErrorMetricError("fixed E64 endpoint/case inventory changed")
    bucket_cases = {
        bucket: [case_id for case_id in case_order if bucket_by_case[case_id] == bucket]
        for bucket in BUCKETS
    }
    if any(len(bucket_cases[bucket]) != CASES_PER_BUCKET for bucket in BUCKETS):
        raise CacheErrorMetricError("fixed bucket inventory changed")
    if any(bucket_by_case[case_id] not in BUCKETS for case_id in case_order):
        raise CacheErrorMetricError("unexpected prefix bucket")

    indexed: dict[
        str, dict[str, dict[tuple[int, str], tuple[float, float, float]]]
    ] = {}
    for endpoint in ENDPOINTS:
        indexed[endpoint] = {}
        for case_id in case_order:
            rows = metrics_by_endpoint[endpoint][case_id]
            if len(rows) != EXPECTED_CASE_ROWS:
                raise CacheErrorMetricError("per-case metric row count changed")
            by_key: dict[tuple[int, str], tuple[float, float, float]] = {}
            for row in rows:
                layer = row.get("layer")
                component = row.get("component")
                if (
                    type(layer) is not int
                    or not 0 <= layer < LAYERS
                    or component not in COMPONENTS
                ):
                    raise CacheErrorMetricError("metric layer/component changed")
                key = (layer, component)
                if key in by_key:
                    raise CacheErrorMetricError("duplicate metric layer/component")
                sse = _number(row.get("sse"), "sse")
                sst = _number(row.get("sst"), "sst")
                normalized = _number(row.get("normalized_error"), "normalized_error")
                if sse < 0.0 or sst <= 0.0 or normalized != sse / sst:
                    raise CacheErrorMetricError("metric arithmetic changed")
                by_key[key] = (sse, sst, normalized)
            expected_keys = {
                (layer, component)
                for layer in range(LAYERS)
                for component in COMPONENTS
            }
            if set(by_key) != expected_keys:
                raise CacheErrorMetricError("metric layer/component inventory changed")
            indexed[endpoint][case_id] = by_key

    summaries: dict[str, list[dict[str, Any]]] = {}
    for bucket in BUCKETS:
        summaries[bucket] = []
        cases = bucket_cases[bucket]
        for layer in range(LAYERS):
            for component in COMPONENTS:
                endpoint_summary: dict[str, Any] = {}
                for endpoint in ENDPOINTS:
                    triples = [
                        indexed[endpoint][case][(layer, component)] for case in cases
                    ]
                    mean_error = _number(
                        _ordered_total(
                            [item[2] for item in triples], "mean normalized total"
                        )
                        / CASES_PER_BUCKET,
                        "mean_normalized_error",
                    )
                    sum_sse = _ordered_total(
                        [item[0] for item in triples], "pooled sum_sse"
                    )
                    sum_sst = _ordered_total(
                        [item[1] for item in triples], "pooled sum_sst"
                    )
                    pooled = _number(sum_sse / sum_sst, "pooled_sse_over_sst")
                    endpoint_summary[endpoint] = {
                        "mean_normalized_error": mean_error,
                        "pooled_sse_over_sst": pooled,
                        "sum_sse": sum_sse,
                        "sum_sst": sum_sst,
                    }
                deltas = []
                for case in cases:
                    delta = (
                        indexed[ENDPOINTS[1]][case][(layer, component)][2]
                        - indexed[ENDPOINTS[0]][case][(layer, component)][2]
                    )
                    deltas.append(_number(delta, "paired endpoint delta"))
                mean_delta = _number(
                    _ordered_total(deltas, "paired endpoint delta total")
                    / CASES_PER_BUCKET,
                    "mean paired endpoint delta",
                )
                summaries[bucket].append(
                    {
                        "layer": layer,
                        "component": component,
                        "endpoints": endpoint_summary,
                        "mean_direct_minus_control": mean_delta,
                        "strict_direct_improvements": sum(
                            delta < 0.0 for delta in deltas
                        ),
                        "paired_cases": CASES_PER_BUCKET,
                    }
                )
    return {
        "schema": "qwen-granite-cache-error-decomposition-summary/v1",
        "candidate_order": list(ENDPOINTS),
        "cases": EXPECTED_CASES,
        "metric_rows": EXPECTED_TOTAL_ROWS,
        "buckets": summaries,
        "ranking_performed": False,
        "quality_claim_allowed": False,
    }


__all__ = [
    "BUCKETS",
    "COMPONENTS",
    "ENDPOINTS",
    "EXPECTED_TOTAL_ROWS",
    "CacheErrorMetricError",
    "compute_case_metrics",
    "summarize_e64",
]
