"""Predeclared development advancement counts; never route qualification."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from typing import Any, Sequence


BUCKETS = (90, 256, 512, 1024)
ARMS = ("native", "mapped", "wrong_source", "sourcezero")


def _validated_rows(
    cases: Sequence[dict[str, Any]], rows: Sequence[dict[str, Any]],
) -> dict[tuple[str, str], dict[str, Any]]:
    by_id = {case["id"]: case for case in cases}
    if len(cases) != 256 or len(by_id) != 256:
        raise ValueError("development must contain 256 unique query cases")
    if Counter(case["bucket"] for case in cases) != dict.fromkeys(BUCKETS, 64):
        raise ValueError("development must contain 64 queries per length")
    bases = {case["base_id"] for case in cases}
    if len(bases) != 8:
        raise ValueError("development must retain eight underlying factual documents")
    groups = Counter((case["base_id"], case["bucket"]) for case in cases)
    if groups != {(base, bucket): 8 for base in bases for bucket in BUCKETS}:
        raise ValueError("development must balance eight queries in each base/length group")
    factual_identities = {}
    for base in bases:
        identities = set()
        for bucket in BUCKETS:
            group = [case for case in cases if case["base_id"] == base and case["bucket"] == bucket]
            if {case.get("evaluation_query_index") for case in group} != set(range(8)):
                raise ValueError("development group must enumerate each query index once")
            for case in group:
                facts = sorted((fact["name"], fact["color"]) for fact in case["facts"])
                if len(facts) != 8 or len({name for name, _ in facts}) != 8:
                    raise ValueError("each development document must contain eight unique facts")
                identity = hashlib.sha256(json.dumps(
                    facts, sort_keys=True, separators=(",", ":")
                ).encode()).hexdigest()
                if identity != case.get("base_facts_sha256"):
                    raise ValueError("development factual identity differs from actual facts")
                identities.add(identity)
        if len(identities) != 1:
            raise ValueError("base factual identity changes across questions or lengths")
        factual_identities[base] = identities.pop()
    if len(set(factual_identities.values())) != 8:
        raise ValueError("eight base IDs do not represent eight distinct factual documents")
    indexed = {}
    for row in rows:
        case = by_id.get(row.get("case"))
        arm = row.get("arm")
        if case is None or arm not in ARMS:
            raise ValueError("unknown development case or semantic arm")
        key = (case["id"], arm)
        if key in indexed:
            raise ValueError("duplicate development observation")
        if (row.get("gold") != case["answer"]
                or row.get("counterfactual_gold") != case["wrong_answer"]
                or case["answer"] == case["wrong_answer"]):
            raise ValueError("development answer or counterfactual label mismatch")
        if not isinstance(row.get("answer"), str) or not isinstance(row.get("terminated"), bool):
            raise ValueError("invalid generated answer or termination record")
        answer = row["answer"].lower().strip(". !\n")
        correct = row["terminated"] and answer == case["answer"]
        swapped = row["terminated"] and answer == case["wrong_answer"]
        if row.get("correct") is not correct or row.get("counterfactual_correct") is not swapped:
            raise ValueError("saved correctness flags disagree with exact answer plus EOS")
        if row.get("target_prefix_tokens") != case["target_prefix_tokens"]:
            raise ValueError("development prefix length mismatch")
        if arm != "native":
            lengths = row.get("target_forward_lengths")
            if (row.get("target_context_prefilled") is not False
                    or row.get("source_tokens") != case["source_prefix_tokens"]
                    or row.get("target_input_tokens") != case["target_suffix_tokens"]
                    or not isinstance(lengths, list) or not lengths
                    or lengths[0] != case["target_suffix_tokens"]
                    or any(length != 1 for length in lengths[1:])):
                raise ValueError("mapped/control row violates declared suffix-only execution")
        indexed[key] = row
    expected = {(case["id"], arm) for case in cases for arm in ARMS}
    if set(indexed) != expected:
        raise ValueError("development arm/case matrix is incomplete")
    return indexed


def score_development(
    cases: Sequence[dict[str, Any]], baseline_rows: Sequence[dict[str, Any]],
    candidate_rows: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Score a frozen selection using complete baseline/candidate control matrices.

    This does not verify training coverage, physical source-zero interventions,
    or checkpoint selection. The experiment runner must separately verify them.
    Questions and length variants share only eight independent base documents.
    """
    baseline = _validated_rows(cases, baseline_rows)
    candidate = _validated_rows(cases, candidate_rows)
    metrics: dict[str, Any] = {}
    for label, indexed in (("baseline", baseline), ("candidate", candidate)):
        metrics[label] = {}
        for bucket in BUCKETS:
            metrics[label][str(bucket)] = {}
            selected = [case for case in cases if case["bucket"] == bucket]
            for arm in ARMS:
                arm_rows = [indexed[case["id"], arm] for case in selected]
                metrics[label][str(bucket)][arm] = {
                    "count": 64,
                    "exact_eos": sum(row["correct"] for row in arm_rows),
                    "swapped_exact_eos": sum(row["counterfactual_correct"] for row in arm_rows),
                    "terminated": sum(row["terminated"] for row in arm_rows),
                }
    deltas = {
        str(bucket): metrics["candidate"][str(bucket)]["mapped"]["exact_eos"]
        - metrics["baseline"][str(bucket)]["mapped"]["exact_eos"]
        for bucket in BUCKETS
    }
    document_deltas: dict[str, Any] = {}
    for base in sorted({case["base_id"] for case in cases}):
        document_deltas[base] = {
            str(bucket): sum(
                int(candidate[case["id"], "mapped"]["correct"])
                - int(baseline[case["id"], "mapped"]["correct"])
                for case in cases if case["base_id"] == base and case["bucket"] == bucket
            ) for bucket in BUCKETS
        }
    gates = {
        "native_at_least_61_of_64_each_bucket": all(
            metrics[label][str(bucket)]["native"]["exact_eos"] >= 61
            for label in ("baseline", "candidate") for bucket in BUCKETS
        ),
        "long_context_gain_at_least_4_of_128": deltas["512"] + deltas["1024"] >= 4,
        "neither_long_bucket_regresses": all(deltas[str(bucket)] >= 0 for bucket in (512, 1024)),
        "short_bucket_loss_at_most_1_of_64": all(deltas[str(bucket)] >= -1 for bucket in (90, 256)),
        "wrong_source_follows_swapped_answer_at_least_52_of_64": all(
            metrics["candidate"][str(bucket)]["wrong_source"]["swapped_exact_eos"] >= 52
            for bucket in (512, 1024)
        ),
        "wrong_source_original_answer_at_most_22_of_64": all(
            metrics["candidate"][str(bucket)]["wrong_source"]["exact_eos"] <= 22
            for bucket in (512, 1024)
        ),
        "sourcezero_original_answer_at_most_22_of_64": all(
            metrics["candidate"][str(bucket)]["sourcezero"]["exact_eos"] <= 22
            for bucket in (512, 1024)
        ),
    }
    return {
        "schema": "long-context-development-advancement/v1",
        "quality_certified": False,
        "route_qualification": False,
        "development_count_gates_passed": all(gates.values()),
        "requires_separate_runtime_and_selection_verification": True,
        "gates": gates,
        "metrics": metrics,
        "mapped_exact_eos_deltas": deltas,
        "paired_deltas_by_underlying_document": document_deltas,
        "documents_with_net_long_gain": sum(
            counts["512"] + counts["1024"] > 0 for counts in document_deltas.values()
        ),
        "independent_factual_documents": 8,
        "statistical_significance_claim": False,
    }
