from __future__ import annotations

from pathlib import Path

import pytest

from router.research.real_kv_transfer.functional_benchmark import (
    CATEGORIES,
    RESULT_SCHEMA,
    evaluate,
    read_jsonl,
    score_response,
    token_prefix_agreement,
    validate_cases,
)

CASES_PATH = (
    Path(__file__).resolve().parents[3]
    / "benchmarks"
    / "kv_transfer_functional_v1"
    / "cases.jsonl"
)


def _correct_response(case: dict[str, object]) -> str:
    scorer = case["scorer"]
    assert isinstance(scorer, dict)
    if scorer["type"] == "exact":
        return str(scorer["expected"])
    groups = scorer["groups"]
    assert isinstance(groups, list)
    return "; ".join(str(group[0]) for group in groups)


def test_committed_suite_is_balanced_and_valid() -> None:
    cases = read_jsonl(CASES_PATH)

    validate_cases(cases)

    assert len(cases) == 40
    assert {category: sum(case["category"] == category for case in cases) for category in CATEGORIES} == {
        category: 5 for category in CATEGORIES
    }


def test_exact_and_concept_scoring() -> None:
    cases = {case["id"]: case for case in read_jsonl(CASES_PATH)}

    assert score_response(cases["exact_recall_01"], "X7Q-19v-K2") == (1.0, True)
    assert score_response(cases["exact_recall_01"], "x7q-19v-k2") == (0.0, False)
    score, passed = score_response(
        cases["semantic_recall_01"],
        "Deduplicate email while preserving the first occurrence and original order.",
    )
    assert score == pytest.approx(0.75)
    assert passed is False


def test_evaluate_reports_quality_controls_and_native_agreement() -> None:
    cases = read_jsonl(CASES_PATH)
    results: list[dict[str, object]] = []
    for case in cases:
        correct = _correct_response(case)
        for variant, response, tokens in (
            ("target_native", correct, [1, 2, 3]),
            ("direct", correct, [1, 2, 3]),
            ("mapped", correct, [1, 2, 4]),
            ("no_context", "unknown", [9]),
        ):
            results.append(
                {
                    "schema_version": RESULT_SCHEMA,
                    "case_id": case["id"],
                    "variant": variant,
                    "response": response,
                    "first_token_id": tokens[0],
                    "continuation_token_ids": tokens,
                }
            )

    report = evaluate(cases, results)

    assert report["task_quality"]["target_native"]["overall"]["pass_rate"] == 1.0
    assert report["task_quality"]["mapped"]["overall"]["pass_rate"] == 1.0
    assert report["task_quality"]["no_context"]["overall"]["pass_rate"] == 0.0
    assert report["task_quality_retention"]["mapped"]["overall"]["native_ratio"] == 1.0
    assert (
        report["task_quality_retention"]["mapped"]["overall"][
            "floor_normalized_retention"
        ]
        == 1.0
    )
    assert report["native_cache_fidelity"]["direct"]["native_first_token_agreement"]["rate"] == 1.0
    assert report["native_cache_fidelity"]["mapped"]["native_continuation_token_agreement_mean"] == pytest.approx(2 / 3)
    assert all(not missing for missing in report["missing_required_results"].values())


def test_missing_candidate_tokens_are_disagreements() -> None:
    assert token_prefix_agreement([1, 2, 3], [1]) == pytest.approx(1 / 3)
    assert token_prefix_agreement([], [1]) is None
