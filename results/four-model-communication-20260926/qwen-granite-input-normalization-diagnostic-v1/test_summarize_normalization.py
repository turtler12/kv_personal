from __future__ import annotations

import importlib.util
import struct
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

HERE = Path(__file__).resolve().parent


def load() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "summarize_normalization_under_test", HERE / "summarize_normalization.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def scores(kl: float, nll_delta: float) -> dict[str, Any]:
    return {
        "native_nll": 1.0,
        "arm_nll": 1.0 + nll_delta,
        "nll_delta": nll_delta,
        "kl_native_to_arm": kl,
        "scored_tokens": 64,
        "vocab_size": 128,
        "target_ids_sha256": "a" * 64,
    }


def f32(value: float) -> float:
    return struct.unpack("f", struct.pack("f", value))[0]


def evidence(kl: float, nll_delta: float, *, zero: bool) -> dict[str, Any]:
    value = {
        "metrics": scores(kl, nll_delta),
        "suffix_trace": [{"purpose": "cached"}],
        "suffix_proof": {"valid": True},
    }
    if zero:
        value["control_proof"] = {"exact_zero": True}
    return value


def metric_rows(error: float, case_index: int) -> list[dict[str, Any]]:
    rows = []
    for layer in range(40):
        for component_index, component in enumerate(("key", "value"), start=1):
            sst = float((case_index + 1) * (layer + 1) * component_index)
            sse = error * sst
            rows.append(
                {
                    "layer": layer,
                    "component": component,
                    "sse": sse,
                    "sst": sst,
                    "normalized_error": sse / sst,
                }
            )
    return rows


def rows(*, c_wins: int = 9, a_equals_b: bool = False) -> list[dict[str, Any]]:
    module = load()
    result = []
    for index in range(32):
        within_bucket = index % 16
        arm_rows = []
        for arm_index, arm in enumerate(module.ARMS):
            if arm_index == 0:
                cache_error = 3.0 if a_equals_b else 2.0
                kl, nll = (1.0, 0.2) if a_equals_b else (0.1, 0.05)
            elif arm_index == 1:
                cache_error, kl, nll = 3.0, 1.0, 0.2
            elif within_bucket < c_wins:
                cache_error, kl, nll = 2.5, 0.5, 0.2
            else:
                cache_error, kl, nll = 3.1, 1.1, 0.2
            arm_rows.append(
                {
                    "arm": arm,
                    "metric_rows": metric_rows(cache_error, index),
                    "mapped": evidence(kl, nll, zero=False),
                    "physical_source_zero": evidence(
                        4.0 + arm_index, 0.4 + arm_index / 10, zero=True
                    ),
                    "wrong_source_rerun": False,
                    "seeded_control_rerun": False,
                    **module.FLAGS,
                }
            )
        result.append(
            {
                "case_id": f"case-{index:02d}",
                "article_sha256": f"{index + 1:064x}",
                "bucket": ("approximately-256" if index < 16 else "approximately-512"),
                "native": {
                    "full_trace": [{"purpose": "full"}],
                    "full_proof": {"valid": True},
                    "prefix_trace": [{"purpose": "prefix"}],
                    "prefix_proof": {"valid": True},
                    "cached_trace": [{"purpose": "cached"}],
                    "cached_proof": {"valid": True},
                    "parity": {
                        "kl": 0.0,
                        "nll_delta": 0.0,
                        "argmax_matches": 64,
                        "passed": True,
                    },
                },
                "arms": arm_rows,
                **module.FLAGS,
            }
        )
    return result


def test_summarizes_all_layers_contrasts_conditions_and_controls() -> None:
    module = load()
    summary = module.summarize(rows())

    assert summary["schema"] == "qwen-granite-input-normalization-diagnostic-summary/v1"
    assert summary["cases"] == 32
    assert summary["arm_case_rows"] == 96
    assert summary["metric_rows"] == 7_680
    assert summary["arm_order"] == list(module.ARMS)
    assert summary["bucket_order"] == list(module.BUCKETS)
    assert len(summary["score_domains"]) == 32
    assert summary["score_domains"][0] == {
        "case_id": "case-00",
        "native_nll": 1.0,
        "vocab_size": 128,
        "target_ids_sha256": "a" * 64,
    }
    assert summary["controls_valid"] is True
    assert summary["normalization_recalibration_supported"] is True
    assert summary["functional_recovery_supported"] is True
    assert summary["ranking_performed"] is False
    assert summary["no_quality_or_optimal_map_claim"] is True
    assert all(summary[key] is False for key in module.FLAGS)

    for bucket in module.BUCKETS:
        bucket_row = summary["buckets"][bucket]
        assert bucket_row["cases"] == 16
        assert len(bucket_row["case_order"]) == 16
        assert bucket_row["contrast_order"] == ["B-A", "C-B", "C-A"]
        assert set(bucket_row["arms"]) == set(module.ARMS)
        for arm in module.ARMS:
            assert bucket_row["arms"][arm]["cases"] == 16
            assert len(bucket_row["arms"][arm]["layer_components"]) == 80
        c_minus_b = bucket_row["contrasts"]["C-B"]
        assert c_minus_b["strict_case_cache_error_improvements"] == 9
        assert c_minus_b["mapped"]["strict_kl_improvements"] == 9
        assert len(c_minus_b["layer_components"]) == 80
        assert all(
            item["strict_improvements"] == 9 for item in c_minus_b["layer_components"]
        )
        assert bucket_row["normalization_recalibration_conditions"]["passed"] is True
        assert bucket_row["functional_recovery_conditions"]["passed"] is True
        assert bucket_row["recovery_fractions"]["formula"] == "(B-C)/(B-A)"
        assert len(bucket_row["recovery_fractions"]["layer_components"]) == 80


def test_ordered_denominator_math_and_zero_recovery_are_exact() -> None:
    module = load()
    input_rows = rows(a_equals_b=True)
    summary = module.summarize(input_rows)
    bucket = summary["buckets"][module.BUCKETS[0]]
    assert bucket["recovery_fractions"]["mean_case_cache_error"] is None
    assert bucket["recovery_fractions"]["pooled_cache_error"] is None
    assert bucket["recovery_fractions"]["mapped_kl_mean"] is None
    assert bucket["recovery_fractions"]["mapped_nll_delta_mean"] is None
    assert all(
        row["mean_normalized_error"] is None and row["pooled_sse_over_sst"] is None
        for row in bucket["recovery_fractions"]["layer_components"]
    )

    arm = module.ARMS[1]
    cases = input_rows[:16]
    expected_sse = sum(
        metric["sse"] for case in cases for metric in case["arms"][1]["metric_rows"]
    )
    expected_sst = sum(
        metric["sst"] for case in cases for metric in case["arms"][1]["metric_rows"]
    )
    assert bucket["arms"][arm]["sum_sse"] == expected_sse
    assert bucket["arms"][arm]["sum_sst"] == expected_sst
    assert bucket["arms"][arm]["pooled_cache_error"] == expected_sse / expected_sst


def test_support_requires_nine_strict_wins_in_both_buckets() -> None:
    module = load()
    summary = module.summarize(rows(c_wins=8))
    assert summary["normalization_recalibration_supported"] is False
    assert summary["functional_recovery_supported"] is False
    for bucket in module.BUCKETS:
        assert (
            summary["buckets"][bucket]["contrasts"]["C-B"][
                "strict_case_cache_error_improvements"
            ]
            == 8
        )


def test_functional_recovery_is_separate_and_recovery_is_not_clipped() -> None:
    module = load()
    input_rows = rows()
    for case in input_rows:
        c = case["arms"][2]
        c["mapped"]["metrics"]["arm_nll"] = 1.21
        c["mapped"]["metrics"]["nll_delta"] = 0.21
        for metric in c["metric_rows"]:
            metric["sse"] = 0.5 * metric["sst"]
            metric["normalized_error"] = metric["sse"] / metric["sst"]
    summary = module.summarize(input_rows)
    assert summary["normalization_recalibration_supported"] is True
    assert summary["functional_recovery_supported"] is False
    for bucket in module.BUCKETS:
        fractions = summary["buckets"][bucket]["recovery_fractions"]
        assert fractions["mean_case_cache_error"] == 2.5
        assert fractions["pooled_cache_error"] == 2.5


def test_accepts_fp32_subtraction_rounding_but_rejects_inconsistent_delta() -> None:
    module = load()
    native = f32(9.876543)
    arm = f32(10.123457)
    delta = f32(arm - native)
    value = scores(0.5, delta)
    value["native_nll"] = native
    value["arm_nll"] = arm
    assert module._scores(value, "rounded")[:2] == (0.5, delta)
    value["nll_delta"] = delta + 0.01
    with pytest.raises(module.NormalizationSummaryError):
        module._scores(value, "inconsistent")


@pytest.mark.parametrize(
    "mutation",
    [
        "count",
        "duplicate_case",
        "duplicate_article",
        "bucket_count",
        "arm_order",
        "metric_order",
        "metric_string",
        "metric_nan",
        "metric_arithmetic",
        "native_parity",
        "native_argmax",
        "control_replay",
        "flag",
        "score_tokens",
        "nll_arithmetic",
        "score_domain",
        "empty_trace",
        "overflow",
    ],
)
def test_rejects_malformed_measurements(mutation: str) -> None:
    module = load()
    input_rows = rows()
    if mutation == "count":
        input_rows.pop()
    elif mutation == "duplicate_case":
        input_rows[1]["case_id"] = input_rows[0]["case_id"]
    elif mutation == "duplicate_article":
        input_rows[1]["article_sha256"] = input_rows[0]["article_sha256"]
    elif mutation == "bucket_count":
        input_rows[15]["bucket"] = "approximately-512"
    elif mutation == "arm_order":
        input_rows[0]["arms"][0], input_rows[0]["arms"][1] = (
            input_rows[0]["arms"][1],
            input_rows[0]["arms"][0],
        )
    elif mutation == "metric_order":
        metrics = input_rows[0]["arms"][0]["metric_rows"]
        metrics[0], metrics[1] = metrics[1], metrics[0]
    elif mutation == "metric_string":
        input_rows[0]["arms"][0]["metric_rows"][0]["sse"] = "2.0"
    elif mutation == "metric_nan":
        input_rows[0]["arms"][0]["metric_rows"][0]["sse"] = float("nan")
    elif mutation == "metric_arithmetic":
        input_rows[0]["arms"][0]["metric_rows"][0]["normalized_error"] += 0.1
    elif mutation == "native_parity":
        input_rows[0]["native"]["parity"]["kl"] = 1.0
    elif mutation == "native_argmax":
        input_rows[0]["native"]["parity"]["argmax_matches"] = 63
    elif mutation == "control_replay":
        input_rows[0]["arms"][0]["wrong_source_rerun"] = True
    elif mutation == "flag":
        input_rows[0]["qualification_allowed"] = True
    elif mutation == "score_tokens":
        input_rows[0]["arms"][0]["mapped"]["metrics"]["scored_tokens"] = 16
    elif mutation == "nll_arithmetic":
        input_rows[0]["arms"][2]["mapped"]["metrics"]["nll_delta"] = -100.0
    elif mutation == "score_domain":
        value = input_rows[0]["arms"][2]["mapped"]["metrics"]
        value["target_ids_sha256"] = "b" * 64
        value["vocab_size"] = 999
        value["native_nll"] = 9.0
        value["arm_nll"] = 9.2
        value["nll_delta"] = 0.2
    elif mutation == "empty_trace":
        input_rows[0]["arms"][0]["mapped"]["suffix_trace"] = []
    else:
        for case in input_rows:
            case["arms"][0]["metric_rows"][0]["sse"] = 1e308
            case["arms"][0]["metric_rows"][0]["normalized_error"] = 1e308
    with pytest.raises(module.NormalizationSummaryError):
        module.summarize(input_rows)
