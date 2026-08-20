from __future__ import annotations

from pathlib import Path

import pytest

from router.research.real_kv_transfer.thinking_evidence import (
    CATEGORY_LABELS,
    COLORS,
    PLOT_VARIANTS,
    render_plot,
)


def _summary(value: float) -> dict[str, object]:
    return {
        "mean_evidence_score": value,
        "complete_evidence_rate": value,
        "by_category": {
            category: {"complete_evidence_rate": value}
            for category in CATEGORY_LABELS
        },
    }


def test_prompt_memory_plot_omits_direct_reuse_series(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    image_module = pytest.importorskip("PIL.Image")
    output = tmp_path / "prompt-memory.png"
    analysis = {
        "variants": {
            "target_native": _summary(0.99),
            "mapped": _summary(0.91),
            "direct": _summary(0.75),
            "no_context": _summary(0.05),
        }
    }

    render_plot(analysis, output)

    assert PLOT_VARIANTS == ("target_native", "mapped")
    pixels = set(image_module.open(output).convert("RGB").get_flattened_data())
    expected_colors = {
        variant: tuple(bytes.fromhex(COLORS[variant].lstrip("#")))
        for variant in ("target_native", "mapped", "direct")
    }
    assert expected_colors["target_native"] in pixels
    assert expected_colors["mapped"] in pixels
    assert expected_colors["direct"] not in pixels
