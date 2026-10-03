"""Frozen objective specification for the pure-KL generalization arm."""

from __future__ import annotations

from typing import Any


def specification(label: str) -> dict[str, Any]:
    if label != "pure_kl":
        raise ValueError("unknown objective label")
    return {
        "label": "pure_kl",
        "ce_weight": 0.0,
        "kl_weight": 1.0,
        "normalized_prefix_cache_mse_weight": 0.0,
        "weight_sweep": False,
    }


def combine(label: str, ce: Any, kl: Any, mse: Any) -> Any:
    spec = specification(label)
    return (
        spec["ce_weight"] * ce
        + spec["kl_weight"] * kl
        + spec["normalized_prefix_cache_mse_weight"] * mse
    )
