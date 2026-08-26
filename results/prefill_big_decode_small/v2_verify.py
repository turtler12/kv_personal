"""Acceptance checks for the committed residual-v2 evidence and graphs."""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
SYSTEMS = json.loads(
    (
        HERE.parent
        / "kv-transfer"
        / "qwen3-32b-to-8b-three-arm-20260825T212500Z"
        / "three-arm-summary.json"
    ).read_text(encoding="utf-8")
)
QUALITY = json.loads((HERE / "v2_quality_report.json").read_text(encoding="utf-8"))
STAGE_A = json.loads((HERE / "v2_stage_a_summary.json").read_text(encoding="utf-8"))
STAGE_B = json.loads((HERE / "v2_stage_b_summary.json").read_text(encoding="utf-8"))
LENGTH = json.loads((HERE / "v2_1024_confirmation_summary.json").read_text(encoding="utf-8"))


def close(actual: float, expected: float, tolerance: float = 1e-12) -> None:
    if abs(actual - expected) > tolerance:
        raise AssertionError(f"{actual} != {expected}")


def main() -> None:
    assert QUALITY["case_count"] == 2000
    assert QUALITY["task_counts"] == {"hellaswag": 1000, "piqa": 1000}
    expected = {
        "hellaswag": {"native_8b": 0.817, "ridge_k2": 0.862, "residual": 0.817, "native_32b": 0.868},
        "piqa": {"native_8b": 0.873, "ridge_k2": 0.906, "residual": 0.905, "native_32b": 0.917},
    }
    for task, variants in expected.items():
        for variant, accuracy in variants.items():
            close(QUALITY["tasks"][task]["variants"][variant]["accuracy"], accuracy)
    piqa_delta = QUALITY["tasks"]["piqa"]["paired_accuracy_deltas"]["residual_minus_native_8b"]
    assert (piqa_delta["estimate"], piqa_delta["lower"], piqa_delta["upper"]) == (0.032, 0.009, 0.055)
    hellaswag_delta = QUALITY["tasks"]["hellaswag"]["paired_accuracy_deltas"]["residual_minus_native_8b"]
    assert (hellaswag_delta["estimate"], hellaswag_delta["lower"], hellaswag_delta["upper"]) == (0.0, -0.026, 0.025)
    close(QUALITY["tasks"]["hellaswag"]["gap_recovery_vs_native_8b_to_32b"], 0.0)
    close(QUALITY["tasks"]["piqa"]["gap_recovery_vs_native_8b_to_32b"], 8 / 11)
    assert QUALITY["tasks"]["hellaswag"]["gap_recovery_vs_native_8b_to_32b"] < 0.5

    assert STAGE_A["promoted_to_stage_b"] == [
        "A6-mlp-teacher-anchor-r16",
        "A5-mlp-teacher-anchor-source-base",
    ]
    assert STAGE_B["promoted_to_stage_c"] is True
    assert STAGE_B["frozen_primary_selection"] == {"arm": "B1-A6-r16-base", "residual_scale": 1.0}
    assert STAGE_B["selected_primary_result"]["passes"] is True
    assert STAGE_B["selected_second_untouched_result"]["passes"] is True
    assert LENGTH["passes"] is True
    assert all(row["passes"] for row in LENGTH["rows"])

    systems_lengths = tuple(sorted(int(value) for value in SYSTEMS["systems"]))
    assert systems_lengths == (1023, 4095, 8191, 16383)
    ridge = [SYSTEMS["systems"][str(length)]["32b_to_8b_mapped"] for length in systems_lengths]
    assert min(row["ttft_p50_ms"] for row in ridge) > 193
    assert max(row["ttft_p50_ms"] for row in ridge) < 3060
    assert min(row["decode_tps_p50"] for row in ridge) > 46.7
    assert max(row["decode_tps_p50"] for row in ridge) < 48.1

    graphs = (
        "v2_quality_accuracy.png",
        "v2_performance_ttft.png",
        "v2_performance_decode_tps.png",
        "v2_cost_active_gpu_seconds.png",
    )
    for name in graphs:
        path = HERE / name
        assert path.is_file() and path.stat().st_size > 50_000
        with Image.open(path) as image:
            image.verify()
            assert image.width >= 1800 and image.height >= 900

    readme = (HERE / "v2_README.md").read_text(encoding="utf-8")
    for name in graphs:
        assert name in readme
    assert "Residual-v2 inference cost is intentionally unmeasured" in readme
    print("v2 acceptance checks passed: paired quality, frozen gates, systems stop, and 4 graphs")


if __name__ == "__main__":
    main()
