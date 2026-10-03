"""Exact three-arm objective switch for the TRAIN-only fitting diagnostic."""
from __future__ import annotations

from typing import Any

CE_KL_CACHE = "ce_kl_cache"
KL_CACHE = "kl_cache"
PURE_KL = "pure_kl"
LABELS = (CE_KL_CACHE, KL_CACHE, PURE_KL)


class ObjectiveSwitchError(ValueError):
    """The requested objective differs from the frozen three-arm contrast."""


def specification(label: str) -> dict[str, Any]:
    values = {
        CE_KL_CACHE: (1.0, 1.0, 0.02),
        KL_CACHE: (0.0, 1.0, 0.02),
        PURE_KL: (0.0, 1.0, 0.0),
    }
    if label not in values:
        raise ObjectiveSwitchError(f"unsupported objective label: {label!r}")
    ce, kl, mse = values[label]
    return {"label": label, "ce_coefficient": ce,
            "kl_native_to_mapped_coefficient": kl,
            "normalized_prefix_cache_mse_coefficient": mse,
            "weight_sweep": False}


def combine(label: str, ce: Any, kl: Any, mse: Any) -> Any:
    spec = specification(label)
    return (spec["ce_coefficient"] * ce
            + spec["kl_native_to_mapped_coefficient"] * kl
            + spec["normalized_prefix_cache_mse_coefficient"] * mse)


__all__ = ["CE_KL_CACHE", "KL_CACHE", "LABELS", "ObjectiveSwitchError", "PURE_KL",
           "combine", "specification"]
