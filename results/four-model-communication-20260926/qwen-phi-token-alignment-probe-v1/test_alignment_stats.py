from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path

import pytest
import torch


ROOT = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("alignment_stats", ROOT / "alignment_stats.py")
assert SPEC and SPEC.loader
stats = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = stats
SPEC.loader.exec_module(stats)

MATH_SPEC = importlib.util.spec_from_file_location(
    "frozen_probe_math", ROOT.parent / "qwen-phi-latent-bottleneck-probe-v1" / "probe_math.py"
)
assert MATH_SPEC and MATH_SPEC.loader
probe_math = importlib.util.module_from_spec(MATH_SPEC)
sys.modules[MATH_SPEC.name] = probe_math
MATH_SPEC.loader.exec_module(probe_math)


def layer_result(values_k: list[float], values_v: list[float]) -> dict[str, object]:
    def channel(values: list[float]) -> dict[str, object]:
        return {
            "documents": len(values),
            "samples_per_document": 8,
            "sse": 1.0,
            "total": 2.0,
            "pooled_r2": 0.5,
            "document_r2": values,
            "article_macro_r2": math.fsum(values) / len(values),
        }

    return {"eval": {"k": channel(values_k), "v": channel(values_v)}}


def arms(documents: int, gain_k: float, gain_v: float, positive_layers: int = 32):
    baseline, treatment = [], []
    for layer in range(32):
        base = [0.1 + article / 10_000 for article in range(documents)]
        k_gain = gain_k if layer < positive_layers else -gain_k
        v_gain = gain_v if layer < positive_layers else -gain_v
        baseline.append(layer_result(base, base))
        treatment.append(layer_result([value + k_gain for value in base], [value + v_gain for value in base]))
    return baseline, treatment


def test_all_32_layer_gates_and_raw_article_vectors_pass() -> None:
    baseline, treatment = arms(32, 0.03, 0.04)
    result = stats.summarize_split(
        baseline, treatment, torch, split="selection", expected_documents=32
    )
    assert result["passed"] is True
    assert result["mean_k_gain"] == pytest.approx(0.03)
    assert result["mean_v_gain"] == pytest.approx(0.04)
    assert result["joint_strictly_improved_layers"] == 32
    assert result["paired_article_bootstrap"]["unit"] == "article"
    assert result["paired_article_bootstrap"]["shared_indices_across_layers_and_channels"] is True
    assert len(result["raw"]["article_layer_delta_k"]) == 32
    assert len(result["raw"]["article_layer_delta_k"][0]) == 32


def test_actual_frozen_probe_math_score_schema_roundtrips() -> None:
    generator = torch.Generator().manual_seed(3)
    fit = torch.randn(32, 6, generator=generator)
    evaluate = torch.randn(256, 6, generator=generator)
    weight = torch.randn(6, 8, generator=generator)
    fit_target = (fit @ weight).reshape(32, 2, 4)
    eval_target = (evaluate @ weight).reshape(256, 2, 4)
    baseline = probe_math.fit_evaluate_kv(
        [fit], [evaluate], fit_target, eval_target, torch, samples_per_document=8
    )
    treatment = probe_math.fit_evaluate_kv(
        [fit * 1.01], [evaluate * 1.01], fit_target, eval_target, torch, samples_per_document=8
    )
    result = stats.summarize_split(
        [baseline] * 32,
        [treatment] * 32,
        torch,
        split="selection",
        expected_documents=32,
    )
    assert result["documents"] == 32


def test_gate_requires_20_of_all_32_layers_not_old_25_layer_constant() -> None:
    baseline, treatment = arms(64, 0.12, 0.12, positive_layers=19)
    result = stats.summarize_split(
        baseline, treatment, torch, split="outer", expected_documents=64
    )
    assert result["mean_k_gain"] > 0.02
    assert result["mean_v_gain"] > 0.02
    assert result["joint_strictly_improved_layers"] == 19
    assert result["criteria"]["joint_layers_at_least_20_of_32"] is False
    assert result["passed"] is False


def test_bootstrap_resamples_articles_after_joint_layer_channel_aggregation() -> None:
    baseline, treatment = arms(32, 0.03, 0.05)
    result = stats.summarize_split(
        baseline, treatment, torch, split="selection", expected_documents=32
    )
    article = torch.tensor(result["raw"]["article_joint_delta"], dtype=torch.float64)
    generator = torch.Generator(device="cpu").manual_seed(2026100213)
    indices = torch.randint(0, 32, (10_000, 32), generator=generator)
    means = article[indices].mean(1)
    expected = torch.quantile(means, torch.tensor([0.025, 0.975], dtype=torch.float64))
    assert result["paired_article_bootstrap"]["lower"] == float(expected[0])
    assert result["paired_article_bootstrap"]["upper"] == float(expected[1])


def test_classification_requires_both_splits_and_keeps_all_flags_false() -> None:
    selection_arms = arms(32, 0.03, 0.03)
    outer_arms = arms(64, 0.03, 0.03)
    selection = stats.summarize_split(
        *selection_arms, torch, split="selection", expected_documents=32
    )
    outer = stats.summarize_split(*outer_arms, torch, split="outer", expected_documents=64)
    result = stats.classify_signal(selection, outer)
    assert result["classification"] == "TOKEN_ENDPOINT_ALIGNMENT_LINEAR_SIGNAL"
    for flag in (
        "quality_certified",
        "qualification_allowed",
        "route_qualified",
        "promotion_allowed",
        "winner_selected",
    ):
        assert result[flag] is False
    failed = dict(outer)
    failed["passed"] = False
    assert stats.classify_signal(selection, failed)["classification"].endswith("NOT_SUPPORTED")


def test_malformed_macro_nonfinite_or_wrong_split_fails_closed() -> None:
    baseline, treatment = arms(32, 0.03, 0.03)
    baseline[0]["eval"]["k"]["article_macro_r2"] = 99  # type: ignore[index]
    with pytest.raises(stats.AlignmentStatisticsError, match="does not replay"):
        stats.summarize_split(
            baseline, treatment, torch, split="selection", expected_documents=32
        )
    baseline, treatment = arms(32, 0.03, 0.03)
    treatment[0]["eval"]["v"]["document_r2"][0] = float("nan")  # type: ignore[index]
    with pytest.raises(stats.AlignmentStatisticsError, match="nonfinite"):
        stats.summarize_split(
            baseline, treatment, torch, split="selection", expected_documents=32
        )
    with pytest.raises(stats.AlignmentStatisticsError, match="document count"):
        stats.summarize_split(
            baseline, treatment, torch, split="outer", expected_documents=32
        )
