"""Adversarial checks for completeness, strict answers, gates and geometry."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location("heldout_scorer", Path(__file__).with_name("score_heldout.py"))
assert SPEC is not None and SPEC.loader is not None
scorer = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(scorer)


def fixture():
    cases, rows = [], []
    for index in range(192):
        for bucket in scorer.BUCKETS:
            case = dict(id=f"h-{index}-{bucket}", base_id=f"h-{index}", bucket=bucket,
                        answer="red", wrong_answer="blue", source_prefix_tokens=bucket + 40,
                        target_prefix_tokens=bucket, target_suffix_tokens=16, target_empty_tokens=32)
            cases.append(case)
            for arm in scorer.ARMS:
                answer = "blue" if arm in ("wrong_source", "wrong_native") else "red"
                if arm in ("sourcezero", "targetzero", "no_context"):
                    answer = "unknown"
                tokens = 32 if arm == "no_context" else bucket + 16 if arm in ("native", "wrong_native") else 16
                forwards = [tokens, 1]
                if arm == "split_native":
                    forwards.insert(0, bucket)
                rows.append(dict(case=case["id"], arm=arm, raw_arm=scorer.RAW_ARMS.get(arm, arm),
                                 answer=answer, gold="red", counterfactual_gold="blue", terminated=True,
                                 generated_tokens=[1 if answer == "red" else 2],
                                 target_forward_lengths=forwards, target_input_tokens=tokens,
                                 target_prefix_tokens=bucket,
                                 source_tokens=bucket + 40 if arm in scorer.SOURCE_ONLY else 0,
                                 target_context_prefilled=arm in ("native", "split_native", "wrong_native"),
                                 gold_first_token_nll=0.1, correct=True))
    return cases, rows


def test_complete_matrix_passes_without_claiming_general_quality():
    cases, rows = fixture()
    result = scorer.score_heldout(cases, rows)
    assert result["heldout_empirical_gates_passed"]
    assert result["independent_factual_documents"] == 192
    assert not result["quality_certified"] and not result["route_qualification"]
    assert not result["population_noninferiority_established"]
    assert len(result["paired_by_factual_document"]) == 192


@pytest.mark.parametrize("mutation", ["missing", "duplicate", "unknown", "prefix", "source", "arm", "label", "nll", "budget"])
def test_rejects_incomplete_or_corrupt_evidence(mutation):
    cases, rows = fixture()
    mapped = next(r for r in rows if r["arm"] == "mapped")
    if mutation == "missing":
        rows.pop()
    elif mutation == "duplicate":
        rows[-1] = rows[0].copy()
    elif mutation == "unknown":
        rows[-1]["case"] = "unknown"
    elif mutation == "prefix":
        mapped["target_forward_lengths"][0] += 90
    elif mutation == "source":
        mapped["source_tokens"] = 0
    elif mutation == "arm":
        next(r for r in rows if r["arm"] == "sourcezero")["raw_arm"] = "zero"
    elif mutation == "label":
        mapped["gold"] = "blue"
    elif mutation == "nll":
        mapped["gold_first_token_nll"] = float("nan")
    else:
        mapped["terminated"] = False
    with pytest.raises(ValueError):
        scorer.score_heldout(cases, rows)


def test_regressions_cannot_be_hidden_by_other_lengths_or_legacy_booleans():
    cases, rows = fixture()
    failures = [r for r in rows if r["arm"] == "mapped" and r["target_prefix_tokens"] == 1024][:10]
    for row in failures:
        row["answer"] = "red."
        row["correct"] = True  # The old evaluator normalizes punctuation; this scorer does not.
    result = scorer.score_heldout(cases, rows)
    assert not result["heldout_empirical_gates_passed"]
    assert result["metrics"]["1024"]["native_regressions"] == 10
    assert not result["gates"]["1024"]["native_minus_mapped_at_most_9"]
    assert all(result["gates"]["512"].values())


def test_gate_boundary_and_nonterminated_correct_text():
    cases, rows = fixture()
    failures = [r for r in rows if r["arm"] == "mapped" and r["target_prefix_tokens"] == 512][:9]
    for row in failures:
        row.update(terminated=False, generated_tokens=[1] * 8, target_forward_lengths=[16] + [1] * 7)
    assert scorer.score_heldout(cases, rows)["heldout_empirical_gates_passed"]


def test_zero_controls_and_split_reference_are_real_gates():
    cases, rows = fixture()
    for row in [r for r in rows if r["arm"] == "sourcezero" and r["target_prefix_tokens"] == 90][:68]:
        row["answer"] = "red"
    next(r for r in rows if r["arm"] == "split_native")["generated_tokens"] = [99]
    result = scorer.score_heldout(cases, rows)
    assert not result["gates"]["90"]["sourcezero_original_at_most_67"]
    assert not result["gates"]["90"]["split_native_all_192_match"]


def test_duplicate_document_length_or_answer_change_is_rejected():
    cases, rows = fixture()
    cases[1]["bucket"] = 90
    with pytest.raises(ValueError, match="one case"):
        scorer.score_heldout(cases, rows)


def test_wilson_bounds_are_nonzero_for_finite_perfect_samples():
    lo, hi = scorer.wilson_interval(0, 192)
    assert lo == pytest.approx(0) and 0.019 < hi < 0.020
    lo, hi = scorer.wilson_interval(192, 192)
    assert 0.980 < lo < 0.981 and hi == pytest.approx(1)


def test_changed_counterfactual_target_across_lengths_is_rejected():
    cases, rows = fixture()
    cases[1]["wrong_answer"] = "green"
    for row in rows:
        if row["case"] == cases[1]["id"]:
            row["counterfactual_gold"] = "green"
            if row["arm"] in ("wrong_source", "wrong_native"):
                row["answer"] = "green"
    with pytest.raises(ValueError, match="counterfactual answer"):
        scorer.score_heldout(cases, rows)


def test_reordering_complete_arm_is_rejected():
    cases, rows = fixture()
    indices = [i for i, row in enumerate(rows) if row["arm"] == "mapped"]
    a, b = indices[:2]
    rows[a], rows[b] = rows[b], rows[a]
    with pytest.raises(ValueError, match="frozen case order"):
        scorer.score_heldout(cases, rows)


def test_inconsistent_factual_hash_is_rejected():
    cases, rows = fixture()
    for case in cases:
        case["wrong_facts_sha256"] = "wrong-" + case["base_id"]
    cases[1]["wrong_facts_sha256"] = "different-facts"
    with pytest.raises(ValueError, match="factual identity"):
        scorer.score_heldout(cases, rows)
