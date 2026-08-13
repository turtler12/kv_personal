from __future__ import annotations

from typing import Any, cast

import pytest
from router.research.real_kv_transfer.adaptive_k import analyze_adaptive_k


def _details(values_by_k: dict[int, list[list[float]]]) -> dict[str, Any]:
    return {
        "candidates": [
            {
                "k": k,
                "samples": [
                    {
                        "sample_index": index,
                        "exact_id": f"sample-{index}",
                        "token_hash": f"hash-{index}",
                        "per_layer_attention_output_cosine": values,
                    }
                    for index, values in enumerate(samples)
                ],
            }
            for k, samples in values_by_k.items()
        ]
    }


def test_adaptive_k_uses_tuning_only_and_prefers_smallest_supported_k() -> None:
    details = _details(
        {
            1: [[0.81, 0.40], [0.83, 0.40], [0.90, 0.10], [0.90, 0.10]],
            2: [[0.81, 0.70], [0.83, 0.72], [0.20, 0.80], [0.20, 0.82]],
            4: [[0.82, 0.71], [0.84, 0.73], [0.10, 0.70], [0.10, 0.72]],
        }
    )

    result = analyze_adaptive_k(details, tune_samples=2)

    assert result["selected_k_by_target_layer"] == [1, 2]
    assert result["selected_k_frequency"] == {"1": 1, "2": 1, "4": 0}
    assert result["target_layers"][0]["confirmation_best_k"] == 1
    assert result["target_layers"][1]["confirmation_best_k"] == 2


def test_adaptive_k_rejects_a_split_without_confirmation_samples() -> None:
    details = _details({1: [[0.1], [0.2]], 2: [[0.2], [0.3]]})

    with pytest.raises(ValueError, match="non-empty tuning and confirmation"):
        analyze_adaptive_k(details, tune_samples=2)


def test_adaptive_k_rejects_misaligned_samples() -> None:
    details = _details({1: [[0.1], [0.2]], 2: [[0.2], [0.3]]})
    candidates = cast(list[dict[str, Any]], details["candidates"])
    samples = cast(list[dict[str, Any]], candidates[1]["samples"])
    samples[0]["token_hash"] = "different"

    with pytest.raises(ValueError, match="not aligned"):
        analyze_adaptive_k(details, tune_samples=1)
