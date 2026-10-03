"""Pure CPU reconstruction-error metrics for frozen cache tensors."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import torch


REGION_NAMES = ("all", "queried_fact", "matched_nonfact")
COMPONENTS = (("K", 0, 1024), ("V", 1024, 2048))
STAT_KEYS = (
    "raw_sse",
    "raw_sae",
    "raw_signed_sum",
    "standardized_sse",
    "standardized_sae",
    "standardized_signed_sum",
    "target_centered_standardized_energy",
)


def _tensor(value: Any, name: str, shape: tuple[int, ...]) -> torch.Tensor:
    if not isinstance(value, torch.Tensor) or tuple(value.shape) != shape:
        raise ValueError(f"{name} must have shape {list(shape)}")
    if value.device.type != "cpu" or not value.dtype.is_floating_point:
        raise ValueError(f"{name} must be a floating CPU tensor")
    if not bool(torch.isfinite(value).all().item()):
        raise ValueError(f"{name} must be finite")
    return value.detach()


def _regions(value: Any, tokens: int) -> dict[str, tuple[int, ...]]:
    if not isinstance(value, Mapping) or tuple(value) != REGION_NAMES:
        raise ValueError(f"regions must be ordered as {REGION_NAMES}")
    result: dict[str, tuple[int, ...]] = {}
    for name in REGION_NAMES:
        indices = value[name]
        if not isinstance(indices, Sequence) or isinstance(indices, (str, bytes)):
            raise ValueError(f"region {name} must be an index sequence")
        row = tuple(indices)
        if (not row or any(isinstance(index, bool) or not isinstance(index, int)
                           for index in row)):
            raise ValueError(f"region {name} has invalid indices")
        if tuple(sorted(set(row))) != row or row[0] < 0 or row[-1] >= tokens:
            raise ValueError(f"region {name} indices must be ordered, unique, and in bounds")
        result[name] = row
    if result["all"] != tuple(range(tokens)):
        raise ValueError("all region must contain every token row")
    fact, control = result["queried_fact"], result["matched_nonfact"]
    if len(fact) != len(control) or set(fact) & set(control):
        raise ValueError("fact and matched nonfact regions must be equal-sized and disjoint")
    return result


def _derived(stats: Mapping[str, float | int]) -> dict[str, float | int | None]:
    count = stats["n"]
    if isinstance(count, bool) or not isinstance(count, int) or count <= 0:
        raise ValueError("metric count must be a positive integer")
    raw_mse = float(stats["raw_sse"]) / count
    standardized_mse = float(stats["standardized_sse"]) / count
    energy = float(stats["target_centered_standardized_energy"])
    result: dict[str, float | int | None] = {
        **stats,
        "raw_mse": raw_mse,
        "raw_rmse": math.sqrt(raw_mse),
        "raw_mae": float(stats["raw_sae"]) / count,
        "raw_signed_mean": float(stats["raw_signed_sum"]) / count,
        "standardized_mse": standardized_mse,
        "standardized_rmse": math.sqrt(standardized_mse),
        "standardized_mae": float(stats["standardized_sae"]) / count,
        "standardized_signed_mean": float(stats["standardized_signed_sum"]) / count,
        "standardized_residual_energy_ratio": (
            float(stats["standardized_sse"]) / energy if energy > 0 else None
        ),
    }
    if any(value is not None and isinstance(value, float) and not math.isfinite(value)
           for value in result.values()):
        raise FloatingPointError("cache error metrics produced a nonfinite value")
    return result


def profile_cache(
    prediction: torch.Tensor,
    target: torch.Tensor,
    y_mean: torch.Tensor,
    y_scale: torch.Tensor,
    regions: Mapping[str, Sequence[int]],
) -> list[dict[str, Any]]:
    """Return loss-compatible sufficient statistics by layer, region, and K/V half."""
    if not isinstance(prediction, torch.Tensor) or prediction.ndim != 3:
        raise ValueError("prediction must have shape [36,T,2048]")
    shape = tuple(prediction.shape)
    if shape[0] != 36 or shape[1] <= 0 or shape[2] != 2048:
        raise ValueError("prediction must have shape [36,T,2048]")
    prediction64 = _tensor(prediction, "prediction", shape)
    target64 = _tensor(target, "target", shape)
    mean = _tensor(y_mean, "y_mean", (36, 1, 2048))
    scale = _tensor(y_scale, "y_scale", (36, 1, 2048))
    if not bool((scale > 0).all().item()):
        raise ValueError("y_scale must be strictly positive")
    selected = _regions(regions, shape[1])

    rows: list[dict[str, Any]] = []
    for layer in range(36):
        for region, indices in selected.items():
            index = torch.tensor(indices, dtype=torch.long)
            for component, start, stop in COMPONENTS:
                predicted = prediction64[layer].index_select(0, index)[:, start:stop].to(
                    torch.float64
                )
                expected = target64[layer].index_select(0, index)[:, start:stop].to(
                    torch.float64
                )
                component_mean = mean[layer, :, start:stop].to(torch.float64)
                component_scale = scale[layer, :, start:stop].to(torch.float64)
                error = predicted - expected
                standardized = error / component_scale
                centered_target = (expected - component_mean) / component_scale
                stats: dict[str, float | int] = {
                    "n": int(error.numel()),
                    "raw_sse": float(error.square().sum().item()),
                    "raw_sae": float(error.abs().sum().item()),
                    "raw_signed_sum": float(error.sum().item()),
                    "standardized_sse": float(standardized.square().sum().item()),
                    "standardized_sae": float(standardized.abs().sum().item()),
                    "standardized_signed_sum": float(standardized.sum().item()),
                    "target_centered_standardized_energy": float(
                        centered_target.square().sum().item()
                    ),
                }
                rows.append({"layer": layer, "region": region, "component": component,
                             **_derived(stats)})
    return rows


def aggregate(rows: Sequence[Mapping[str, Any]]) -> dict[str, float | int | None]:
    """Pool any caller-selected rows by summing sufficient statistics."""
    if not isinstance(rows, Sequence) or isinstance(rows, (str, bytes)) or not rows:
        raise ValueError("aggregate requires at least one metric row")
    totals: dict[str, float | int] = {"n": 0, **{key: 0.0 for key in STAT_KEYS}}
    for row in rows:
        count = row.get("n")
        if isinstance(count, bool) or not isinstance(count, int) or count <= 0:
            raise ValueError("aggregate row has an invalid count")
        totals["n"] = int(totals["n"]) + count
        for key in STAT_KEYS:
            value = row.get(key)
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not math.isfinite(float(value)) or float(value) < 0
                    and key not in {"raw_signed_sum", "standardized_signed_sum"}):
                raise ValueError(f"aggregate row has invalid {key}")
            totals[key] = float(totals[key]) + float(value)
    return _derived(totals)


__all__ = ["aggregate", "profile_cache"]
