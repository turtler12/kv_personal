from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import pytest
import torch


ROOT = Path(__file__).resolve().parent
PROBE_MATH = (
    ROOT.parent / "qwen-phi-latent-bottleneck-probe-v1" / "probe_math.py"
)


def _load():
    spec = importlib.util.spec_from_file_location(
        "source_rms_statistics", ROOT / "rms_statistics.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


STATS = _load()


def _load_probe_math():
    spec = importlib.util.spec_from_file_location("accepted_source_rms_probe_math", PROBE_MATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _score(value: float, documents: int) -> dict[str, object]:
    total = float(documents)
    return {
        "documents": documents,
        "samples_per_document": 8,
        "sse": total * (1.0 - value),
        "total": total,
        "pooled_r2": value,
        "document_r2": [value] * documents,
        "article_macro_r2": value,
    }


def _layers(k: float, v: float, documents: int) -> list[dict[str, object]]:
    return [{"eval": {"k": _score(k, documents), "v": _score(v, documents)}} for _ in range(32)]


@pytest.mark.parametrize(("split", "documents"), [("selection", 32), ("outer", 64)])
def test_frozen_gates_pass_with_article_paired_evidence(split: str, documents: int) -> None:
    summary = STATS.summarize_split(
        _layers(0.0, 0.0, documents),
        _layers(0.03, 0.0, documents),
        _layers(0.01, 0.0, documents),
        _layers(0.015, 0.0, documents),
        torch,
        split=split,
    )
    assert summary["passed"] is True
    assert summary["mean_k_gain"] == pytest.approx(0.03)
    assert summary["mean_v_gain"] == pytest.approx(0.0)
    assert summary["mean_k_gain_over_rotated_rms"] == pytest.approx(0.02)
    assert summary["k_improved_layers"] == 32
    assert summary["treatment_minus_baseline_k_bootstrap"]["lower"] > 0
    assert summary["treatment_minus_rotated_k_bootstrap"]["lower"] > 0
    assert len(summary["raw"]["article_treatment_minus_baseline_k"]) == documents


def test_v_noninferiority_and_rotated_null_are_independent_gates() -> None:
    baseline = _layers(0.0, 0.0, 32)
    treatment = _layers(0.03, -0.02, 32)
    rotated = _layers(0.025, -0.02, 32)
    fit_mean = _layers(0.025, -0.02, 32)
    summary = STATS.summarize_split(
        baseline, treatment, rotated, fit_mean, torch, split="selection"
    )
    assert summary["criteria"]["treatment_minus_baseline_mean_v_at_least_negative_0_01"] is False
    assert summary["criteria"]["treatment_minus_baseline_v_bootstrap_lower_at_least_negative_0_01"] is False
    assert summary["criteria"]["treatment_minus_rotated_mean_k_at_least_0_01"] is False
    assert summary["criteria"]["treatment_minus_fit_mean_mean_k_at_least_0_01"] is False
    assert summary["passed"] is False


def test_pooled_r2_mutation_is_rejected() -> None:
    baseline = _layers(0.0, 0.0, 32)
    baseline[0]["eval"]["k"]["pooled_r2"] = 0.5  # type: ignore[index]
    with pytest.raises(STATS.RMSStatisticsError, match="pooled R2"):
        STATS.summarize_split(
            baseline,
            _layers(0.03, 0.0, 32),
            _layers(0.01, 0.0, 32),
            _layers(0.015, 0.0, 32),
            torch,
            split="selection",
        )


def test_classification_requires_both_splits_and_keeps_flags_false() -> None:
    selection = STATS.summarize_split(
        _layers(0.0, 0.0, 32),
        _layers(0.03, 0.0, 32),
        _layers(0.01, 0.0, 32),
        _layers(0.015, 0.0, 32),
        torch,
        split="selection",
    )
    outer = STATS.summarize_split(
        _layers(0.0, 0.0, 64),
        _layers(0.01, 0.0, 64),
        _layers(0.0, 0.0, 64),
        _layers(0.005, 0.0, 64),
        torch,
        split="outer",
    )
    result = STATS.classify_signal(selection, outer)
    assert result["classification"] == "SOURCE_RMS_METADATA_LINEAR_SIGNAL_NOT_SUPPORTED"
    for name in (
        "quality_certified",
        "qualification_allowed",
        "route_qualified",
        "promotion_allowed",
        "winner_selected",
    ):
        assert result[name] is False


def test_statistics_consumes_actual_probe_math_output() -> None:
    math_module = _load_probe_math()
    generator = torch.Generator().manual_seed(31)
    fit = torch.randn((32, 4), generator=generator)
    evaluation = torch.randn((256, 4), generator=generator)
    coefficient = torch.randn((4, 2, 3), generator=generator)
    target_fit = torch.einsum("nf,fkw->nkw", fit, coefficient)
    target_eval = torch.einsum("nf,fkw->nkw", evaluation, coefficient)
    baseline_fit = torch.randn((32, 4), generator=generator)
    baseline_eval = torch.randn((256, 4), generator=generator)
    rotated_fit = fit.roll(1, dims=0)
    rotated_eval = evaluation.roll(8, dims=0)
    baseline = math_module.fit_evaluate_kv(
        (baseline_fit,), (baseline_eval,), target_fit, target_eval, torch
    )
    treatment = math_module.fit_evaluate_kv(
        (fit,), (evaluation,), target_fit, target_eval, torch
    )
    rotated = math_module.fit_evaluate_kv(
        (rotated_fit,), (rotated_eval,), target_fit, target_eval, torch
    )
    summary = STATS.summarize_split(
        [baseline] * 32,
        [treatment] * 32,
        [rotated] * 32,
        [baseline] * 32,
        torch,
        split="selection",
    )
    assert summary["passed"] is True
    assert summary["mean_k_gain"] > 0.02
    assert summary["mean_v_gain"] > -0.01
