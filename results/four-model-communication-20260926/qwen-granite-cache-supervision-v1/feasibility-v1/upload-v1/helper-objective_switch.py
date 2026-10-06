"""The two fixed objectives for the Qwen-to-Granite cache supervision study."""

from __future__ import annotations

from typing import Any

CONTROL = "pure_kl_control"
TREATMENT = "kl_cache_0p02_treatment"


def specification(label: str) -> dict[str, Any]:
    if label not in (CONTROL, TREATMENT):
        raise ValueError("unknown objective label")
    return {
        "label": label,
        "ce_weight": 0.0,
        "kl_weight": 1.0,
        "normalized_prefix_cache_mse_weight": 0.02 if label == TREATMENT else 0.0,
        "weight_sweep": False,
    }


def combine(label: str, ce: Any, kl: Any, mse: Any) -> Any:
    spec = specification(label)
    return (
        spec["ce_weight"] * ce
        + spec["kl_weight"] * kl
        + spec["normalized_prefix_cache_mse_weight"] * mse
    )
