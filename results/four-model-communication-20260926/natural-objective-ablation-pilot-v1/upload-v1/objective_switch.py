"""Exact two-arm objective switch for the matched ablation pilot."""

from __future__ import annotations

from typing import Any


UNCHANGED = "unchanged_objective"
ABLATION = "kl_cache_ablation"
LABELS = (UNCHANGED, ABLATION)
MSE_COEFFICIENT = 0.02


class ObjectiveSwitchError(ValueError):
    """The requested objective differs from the prospective two-arm contrast."""


def combine(label: str, ce: Any, kl: Any, mse: Any) -> Any:
    if label == UNCHANGED:
        return ce + kl + MSE_COEFFICIENT * mse
    if label == ABLATION:
        return kl + MSE_COEFFICIENT * mse
    raise ObjectiveSwitchError(f"unsupported objective label: {label!r}")


def specification(label: str) -> dict[str, Any]:
    if label not in LABELS:
        raise ObjectiveSwitchError(f"unsupported objective label: {label!r}")
    return {
        "label": label,
        "ce_coefficient": 1.0 if label == UNCHANGED else 0.0,
        "kl_native_to_mapped_coefficient": 1.0,
        "normalized_prefix_cache_mse_coefficient": MSE_COEFFICIENT,
        "weight_sweep": False,
    }


__all__ = ["ABLATION", "LABELS", "MSE_COEFFICIENT", "ObjectiveSwitchError", "UNCHANGED",
           "combine", "specification"]
