from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
from pathlib import Path

import pytest


PATH = Path(__file__).with_name("score_development.py")
SPEC = importlib.util.spec_from_file_location("development_score", PATH)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def matrix():
    cases, baseline, candidate = [], [], []
    for bucket in MODULE.BUCKETS:
        for i in range(64):
            facts = [{"name": f"box-{i // 8}-{q}", "color": "red"} for q in range(8)]
            identity = hashlib.sha256(json.dumps(
                sorted((fact["name"], fact["color"]) for fact in facts),
                sort_keys=True, separators=(",", ":"),
            ).encode()).hexdigest()
            case = {"id": f"{bucket}-{i}", "base_id": f"base-{i // 8}", "bucket": bucket,
                    "answer": "red", "wrong_answer": "blue", "target_prefix_tokens": bucket,
                    "target_suffix_tokens": 15, "source_prefix_tokens": bucket + 40,
                    "facts": facts, "base_facts_sha256": identity, "evaluation_query_index": i % 8}
            cases.append(case)
            for destination, limit in ((baseline, 60), (candidate, 62)):
                for arm in MODULE.ARMS:
                    answer = "red"
                    if arm == "mapped" and bucket >= 512 and i >= limit:
                        answer = "green"
                    elif arm == "wrong_source":
                        answer = "blue"
                    elif arm == "sourcezero":
                        answer = "green"
                    destination.append({
                        "case": case["id"], "arm": arm, "answer": answer, "gold": "red",
                        "counterfactual_gold": "blue", "terminated": True,
                        "correct": answer == "red", "counterfactual_correct": answer == "blue",
                        "target_prefix_tokens": bucket, "target_context_prefilled": arm == "native",
                        "source_tokens": bucket + 40, "target_input_tokens": 15,
                        "target_forward_lengths": [15, 1],
                    })
    return cases, baseline, candidate


def test_complete_gain_controls_and_clustered_reporting():
    result = MODULE.score_development(*matrix())
    assert result["development_count_gates_passed"]
    assert result["mapped_exact_eos_deltas"] == {"90": 0, "256": 0, "512": 2, "1024": 2}
    assert result["documents_with_net_long_gain"] == 1
    assert not result["quality_certified"] and not result["statistical_significance_claim"]


def test_answer_without_eos_does_not_count_and_missing_or_duplicate_rows_fail():
    cases, baseline, candidate = matrix()
    for row in candidate:
        if row["arm"] == "wrong_source":
            row.update(terminated=False, counterfactual_correct=False)
    result = MODULE.score_development(cases, baseline, candidate)
    assert not result["development_count_gates_passed"]
    assert not result["gates"]["wrong_source_follows_swapped_answer_at_least_52_of_64"]
    with pytest.raises(ValueError, match="incomplete"):
        MODULE.score_development(cases, baseline[:-1], candidate)
    with pytest.raises(ValueError, match="duplicate"):
        MODULE.score_development(cases, baseline + baseline[:1], candidate)


@pytest.mark.parametrize("mutation,match", [
    ({"correct": False}, "correctness"),
    ({"target_context_prefilled": True}, "suffix-only"),
    ({"target_forward_lengths": [90, 1]}, "suffix-only"),
    ({"gold": "blue"}, "label mismatch"),
])
def test_forged_correctness_or_target_prefill_cannot_pass(mutation, match):
    cases, baseline, candidate = matrix()
    candidate = copy.deepcopy(candidate)
    candidate[1].update(mutation)
    with pytest.raises(ValueError, match=match):
        MODULE.score_development(cases, baseline, candidate)


@pytest.mark.parametrize("mutation,match", [
    ({"base_id": "base-1"}, "balance"),
    ({"evaluation_query_index": 1}, "query index"),
    ({"base_facts_sha256": "forged"}, "factual identity"),
])
def test_document_grouping_cannot_hide_repeats_or_unbalanced_sampling(mutation, match):
    cases, baseline, candidate = matrix()
    cases[0].update(mutation)
    with pytest.raises(ValueError, match=match):
        MODULE.score_development(cases, baseline, candidate)
