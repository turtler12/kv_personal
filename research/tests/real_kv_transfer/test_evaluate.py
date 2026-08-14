"""CPU-only tests for real KV-transfer quality metrics."""

# pyright: reportUnknownMemberType=false

from __future__ import annotations

import math
from typing import Any, cast

import numpy as np
import pytest
from router.research.real_kv_transfer.evaluate import (
    RolloutCollapseMetrics,
    VariantEvaluation,
    bootstrap_ci,
    build_evaluation_result,
    clamp_cosine_roundoff,
    compute_task_retention,
    kl_divergence_from_logits,
    mean_cosine_similarity,
    negative_log_likelihood,
    next_token_quality_metrics,
    ngram_loop_diagnostics,
    oracle_forced_multistep_fidelity,
    perplexity,
    rollout_fidelity_metrics,
    rollout_quality_metrics,
    top1_agreement,
    top_k_overlap,
)


def test_cosine_roundoff_is_clamped_but_material_overflow_is_rejected() -> None:
    assert clamp_cosine_roundoff(1.0 + 1e-7) == 1.0
    assert clamp_cosine_roundoff(-1.0 - 1e-7) == -1.0
    with pytest.raises(ValueError, match="tolerance"):
        clamp_cosine_roundoff(1.01)


def test_nll_perplexity_and_kl_are_stable_for_large_logits() -> None:
    logits = np.asarray([[1000.0, 999.0], [999.0, 1000.0]])
    targets = np.asarray([0, 1])

    nll = negative_log_likelihood(logits, targets)

    assert math.isfinite(nll)
    assert nll == pytest.approx(math.log1p(math.exp(-1.0)))
    assert perplexity(logits, targets) == pytest.approx(math.exp(nll))
    assert kl_divergence_from_logits(logits, logits) == pytest.approx(0.0, abs=1e-14)


def test_kl_accepts_real_torch_bfloat16_logits() -> None:
    import torch

    logits = torch.tensor([[4.0, 2.0, -1.0]], dtype=torch.bfloat16)

    assert kl_divergence_from_logits(logits, logits) == pytest.approx(0.0, abs=1e-14)


def test_topk_overlap_top1_agreement_and_cosine() -> None:
    oracle = np.asarray([[4.0, 3.0, 2.0, 1.0], [0.0, 5.0, 4.0, 1.0]])
    candidate = np.asarray([[3.0, 4.0, 2.0, 1.0], [0.0, 4.0, 5.0, 1.0]])

    assert top1_agreement(oracle, candidate) == 0.0
    assert top_k_overlap(oracle, candidate, k=2) == 1.0

    reference_vectors = np.asarray([[1.0, 0.0], [1.0, 1.0]])
    candidate_vectors = np.asarray([[1.0, 0.0], [1.0, -1.0]])
    assert mean_cosine_similarity(reference_vectors, candidate_vectors) == pytest.approx(0.5)


def test_next_token_quality_metrics_bundle() -> None:
    oracle = np.asarray([[2.0, 0.0, -1.0]])
    candidate = np.asarray([[1.0, 2.0, -1.0]])

    metrics = next_token_quality_metrics(oracle, candidate, ks=(1, 2))

    assert set(metrics) == {"kl_from_oracle", "top1_agreement", "topk_overlap"}
    assert metrics["top1_agreement"] == 0.0
    assert metrics["topk_overlap"] == {1: 0.0, 2: 1.0}
    assert float(metrics["kl_from_oracle"]) > 0.0


def test_bootstrap_ci_is_reproducible_and_contains_estimate() -> None:
    ci = bootstrap_ci([1.0, 2.0, 3.0, 4.0], n_resamples=500, seed=7)
    ci_again = bootstrap_ci([1.0, 2.0, 3.0, 4.0], n_resamples=500, seed=7)

    assert ci == ci_again
    assert ci.estimate == pytest.approx(2.5)
    assert ci.lower <= ci.estimate <= ci.upper
    assert ci.confidence == 0.95


def test_task_retention_raw_and_floor_normalized() -> None:
    retention = compute_task_retention(
        "hellaswag",
        oracle_score=0.80,
        candidate_score=0.69,
        chance_floor=0.25,
        min_oracle_margin=0.05,
    )

    assert retention.raw_retention == pytest.approx(0.8625)
    assert retention.floor_normalized_retention == pytest.approx((0.69 - 0.25) / (0.80 - 0.25))
    assert retention.oracle_meaningfully_above_floor


def test_evaluation_result_schema_collects_four_paths_retention_and_rollout() -> None:
    oracle = VariantEvaluation(
        name="oracle",
        prefix_perplexity=10.0,
        task_scores={"hellaswag": 0.80, "piqa": 0.75},
    )
    reinjection = VariantEvaluation(name="reinjection", prefix_perplexity=10.01)
    direct = VariantEvaluation(name="direct", prefix_perplexity=16.0, attention_output_cosine=0.4)
    mapped = VariantEvaluation(
        name="mapped",
        prefix_perplexity=12.0,
        task_scores={"hellaswag": 0.69, "piqa": 0.70},
        rollout_collapse=RolloutCollapseMetrics(
            prompts=50,
            continuation_tokens=128,
            collapsed_prompts=2,
            collapse_rate=0.04,
        ),
    )

    result = build_evaluation_result(
        oracle=oracle,
        reinjection=reinjection,
        direct=direct,
        mapped=mapped,
        chance_floors={"hellaswag": 0.25, "piqa": 0.50},
        min_oracle_margin=0.05,
    )

    assert tuple(result.variants) == ("oracle", "reinjection", "direct", "mapped")
    assert set(result.mapped_task_retentions) == {"hellaswag", "piqa"}
    assert result.mean_floor_normalized_task_retention == pytest.approx(
        np.mean([(0.69 - 0.25) / (0.80 - 0.25), (0.70 - 0.50) / (0.75 - 0.50)])
    )
    assert result.rollout_collapse_summary["mapped"].collapse_rate == 0.04


def test_rollout_fidelity_reports_common_prefix_agreement_and_exact_match() -> None:
    oracle = np.asarray([[1, 2, 3, 4], [5, 6, 7, 8], [9, 9, 9, 9]])
    candidate = np.asarray([[1, 2, 0, 4], [5, 6, 7, 8], [0, 9, 9, 9]])

    metrics = rollout_fidelity_metrics(oracle, candidate)

    assert metrics["prompts"] == 3
    assert metrics["continuation_tokens"] == 4
    assert metrics["per_rollout_common_prefix"] == [2, 4, 0]
    assert metrics["mean_common_prefix"] == pytest.approx(2.0)
    assert metrics["token_agreement"] == pytest.approx(10 / 12)
    assert metrics["exact_match_rate"] == pytest.approx(1 / 3)


def test_rollout_fidelity_mask_only_changes_token_agreement() -> None:
    oracle = np.asarray([[1, 2, 3], [4, 5, 6]])
    candidate = np.asarray([[1, 0, 3], [4, 0, 0]])
    mask = np.asarray([[1, 0, 1], [1, 0, 0]])

    metrics = rollout_fidelity_metrics(oracle, candidate, mask=mask)

    assert metrics["per_rollout_common_prefix"] == [1, 1]
    assert metrics["token_agreement"] == pytest.approx(1.0)


def test_ngram_loop_diagnostics_are_relative_to_oracle_not_unique_token_collapse() -> None:
    oracle = np.asarray([[7, 7, 7, 7, 7, 7], [1, 2, 1, 2, 1, 2]])
    faithful_candidate = oracle.copy()
    loopy_candidate = np.asarray([[7, 7, 7, 7, 7, 7], [3, 4, 3, 4, 3, 4]])

    faithful = ngram_loop_diagnostics(oracle, faithful_candidate, n=2, loop_repetitions=3)
    loopy = ngram_loop_diagnostics(oracle, loopy_candidate, n=2, loop_repetitions=3)

    assert faithful["candidate_repeated_ngram_rate"] > 0.5
    assert faithful["excess_repeated_ngram_rate"] == pytest.approx(0.0)
    assert faithful["excess_loop_rate"] == pytest.approx(0.0)
    assert loopy["candidate_loop_rate"] == pytest.approx(1.0)
    assert loopy["excess_repeated_ngram_rate"] == pytest.approx(0.0)
    assert loopy["excess_loop_rate"] == pytest.approx(0.0)


def test_rollout_quality_schema_separates_fidelity_from_degeneration() -> None:
    oracle = np.asarray([[1, 2, 3, 4], [5, 6, 7, 8]])
    candidate = np.asarray([[1, 2, 0, 0], [5, 6, 7, 8]])

    quality = rollout_quality_metrics(oracle, candidate, ns=(2,))

    payload = cast(dict[str, Any], quality.to_dict())

    assert payload["fidelity"]["per_rollout_common_prefix"] == [2, 4]
    assert set(payload["ngram_diagnostics"]) == {2}
    assert payload["ngram_diagnostics"][2]["n"] == 2


def test_oracle_forced_multistep_fidelity_summarizes_per_step_checkpoints() -> None:
    oracle = np.asarray(
        [
            [[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
            [[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
        ]
    )
    candidate = oracle.copy()
    candidate[:, 1, :] = np.asarray([4.0, 0.0, 0.0])

    summary = oracle_forced_multistep_fidelity(oracle, candidate, checkpoints=(1, 2, 8))

    assert len(summary["per_step_kl_from_oracle"]) == 3
    assert summary["per_step_top1_agreement"] == [1.0, 0.0, 1.0]
    assert summary["checkpoints"][1]["mean_top1_agreement"] == pytest.approx(1.0)
    assert summary["checkpoints"][2]["mean_top1_agreement"] == pytest.approx(0.5)
    assert summary["checkpoints"][8]["steps_evaluated"] == 3
    assert summary["checkpoints"][8]["mean_top1_agreement"] == pytest.approx(2 / 3)
    assert summary["checkpoints"][2]["mean_kl_from_oracle"] > 0.0


def test_oracle_forced_multistep_fidelity_supports_step_masks() -> None:
    oracle = np.asarray([[[5.0, 0.0], [0.0, 5.0]], [[5.0, 0.0], [0.0, 5.0]]])
    candidate = oracle.copy()
    candidate[0, 1, :] = np.asarray([5.0, 0.0])
    mask = np.asarray([[1.0, 0.0], [1.0, 1.0]])

    summary = oracle_forced_multistep_fidelity(oracle, candidate, checkpoints=(2,), mask=mask)

    assert summary["per_step_top1_agreement"] == [1.0, 1.0]
    assert summary["checkpoints"][2]["mean_kl_from_oracle"] == pytest.approx(0.0)
