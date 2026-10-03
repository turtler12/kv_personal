"""Frozen empirical gates for a narrow synthetic held-out length evaluation."""

from __future__ import annotations

import math
from collections import Counter
from typing import Any

BUCKETS = (90, 256, 512, 1024)
ARMS = (
    "native", "split_native", "mapped", "wrong_source", "wrong_native",
    "targetzero", "no_context", "sourcezero",
)
SOURCE_ONLY = {"mapped", "wrong_source", "targetzero", "sourcezero"}
RAW_ARMS = {"targetzero": "zero", "sourcezero": "mapped"}
PER_BUCKET = 192
MAX_NEW_TOKENS = 8


def wilson_interval(successes: int, count: int) -> list[float]:
    """Two-sided 95% Wilson interval for one Bernoulli observation per document."""
    if count <= 0 or not 0 <= successes <= count:
        raise ValueError("invalid interval counts")
    z = 1.959963984540054
    p = successes / count
    denominator = 1 + z * z / count
    center = (p + z * z / (2 * count)) / denominator
    radius = z * math.sqrt(p * (1 - p) / count + z * z / (4 * count * count)) / denominator
    return [max(0.0, center - radius), min(1.0, center + radius)]


def _validate_cases(cases: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    if len(cases) != PER_BUCKET * len(BUCKETS):
        raise ValueError("expected 768 cases")
    indexed: dict[str, dict[str, Any]] = {}
    documents: dict[str, list[dict[str, Any]]] = {}
    for case in cases:
        case_id = case.get("id")
        if not isinstance(case_id, str) or not case_id or case_id in indexed:
            raise ValueError("missing or duplicate case ID")
        if type(case.get("bucket")) is not int or case["bucket"] not in BUCKETS:
            raise ValueError("invalid length bucket")
        base = case.get("base_id")
        if not isinstance(base, str) or not base:
            raise ValueError("missing factual document identity")
        if not isinstance(case.get("answer"), str) or not case["answer"]:
            raise ValueError("missing original answer")
        if not isinstance(case.get("wrong_answer"), str) or not case["wrong_answer"] or case["wrong_answer"] == case["answer"]:
            raise ValueError("counterfactual must change the answer")
        for field in ("source_prefix_tokens", "target_prefix_tokens", "target_suffix_tokens", "target_empty_tokens"):
            if type(case.get(field)) is not int or case[field] <= 0:
                raise ValueError(f"invalid case geometry: {field}")
        indexed[case_id] = case
        documents.setdefault(base, []).append(case)
    if len(documents) != PER_BUCKET:
        raise ValueError("expected 192 independent factual documents")
    for group in documents.values():
        if Counter(c["bucket"] for c in group) != Counter(BUCKETS):
            raise ValueError("each document needs one case in every bucket")
        if len({c["answer"] for c in group}) != 1:
            raise ValueError("original answer changed across length variants")
        if len({c["wrong_answer"] for c in group}) != 1:
            raise ValueError("counterfactual answer changed across length variants")
        for field in ("base_facts_sha256", "wrong_facts_sha256"):
            if any(field in c for c in group) and (
                not all(isinstance(c.get(field), str) and c[field] for c in group)
                or len({c[field] for c in group}) != 1
            ):
                raise ValueError("factual identity changed across length variants")
    return indexed


def _validate_row(row: dict[str, Any], case: dict[str, Any]) -> None:
    arm = row["arm"]
    if row.get("raw_arm") != RAW_ARMS.get(arm, arm):
        raise ValueError("raw/external arm mismatch")
    if row.get("gold") != case["answer"] or row.get("counterfactual_gold") != case["wrong_answer"]:
        raise ValueError("row labels differ from frozen case")
    if not isinstance(row.get("answer"), str) or type(row.get("terminated")) is not bool:
        raise ValueError("invalid generation record")
    generated = row.get("generated_tokens")
    if not isinstance(generated, list) or any(type(t) is not int or t < 0 for t in generated):
        raise ValueError("invalid generated token IDs")
    if row["terminated"]:
        if len(generated) >= MAX_NEW_TOKENS:
            raise ValueError("EOS lies outside generation budget")
        generation_forwards = len(generated) + 1
    else:
        if len(generated) != MAX_NEW_TOKENS:
            raise ValueError("nonterminated output ended before token budget")
        generation_forwards = MAX_NEW_TOKENS
    prefix, suffix = case["target_prefix_tokens"], case["target_suffix_tokens"]
    if arm in ("native", "wrong_native"):
        input_tokens = prefix + suffix
    elif arm == "no_context":
        input_tokens = case["target_empty_tokens"]
    else:
        input_tokens = suffix
    expected_forwards = [input_tokens] + [1] * (generation_forwards - 1)
    if arm == "split_native":
        expected_forwards.insert(0, prefix)
    if row.get("target_forward_lengths") != expected_forwards:
        raise ValueError("unexpected recipient forward geometry")
    if row.get("target_input_tokens") != input_tokens or row.get("target_prefix_tokens") != prefix:
        raise ValueError("row token counts differ from frozen case")
    source_tokens = case["source_prefix_tokens"] if arm in SOURCE_ONLY else 0
    if row.get("source_tokens") != source_tokens:
        raise ValueError("unexpected source forward geometry")
    native_prefill = arm in ("native", "wrong_native", "split_native")
    if row.get("target_context_prefilled") is not native_prefill:
        raise ValueError("recipient prefix prefill declaration invalid")
    nll = row.get("gold_first_token_nll")
    if isinstance(nll, bool) or not isinstance(nll, (int, float)) or not math.isfinite(nll) or nll < -1e-6:
        raise ValueError("invalid gold-token NLL")


def score_heldout(cases: list[dict[str, Any]], rows: list[dict[str, Any]]) -> dict[str, Any]:
    indexed = _validate_cases(cases)
    if len(rows) != len(cases) * len(ARMS):
        raise ValueError("expected all 6144 control and transfer rows")
    by_key: dict[tuple[str, str], dict[str, Any]] = {}
    for row in rows:
        case_id, arm = row.get("case"), row.get("arm")
        if case_id not in indexed or arm not in ARMS:
            raise ValueError("unknown case or arm")
        key = (case_id, arm)
        if key in by_key:
            raise ValueError("duplicate case/arm row")
        _validate_row(row, indexed[case_id])
        by_key[key] = row
    if set(by_key) != {(case_id, arm) for case_id in indexed for arm in ARMS}:
        raise ValueError("incomplete case/arm matrix")
    case_order = [c["id"] for c in cases]
    if any([row["case"] for row in rows if row["arm"] == arm] != case_order for arm in ARMS):
        raise ValueError("arm rows do not follow frozen case order")

    def exact(case_id: str, arm: str, *, swapped: bool = False) -> bool:
        row, case = by_key[(case_id, arm)], indexed[case_id]
        return row["terminated"] and row["answer"] == case["wrong_answer" if swapped else "answer"]

    metrics: dict[str, Any] = {}
    gates: dict[str, Any] = {}
    paired: dict[str, dict[str, Any]] = {}
    for bucket in BUCKETS:
        ids = [c["id"] for c in cases if c["bucket"] == bucket]
        counts = {
            arm: {"count": len(ids), "exact_eos": sum(exact(i, arm) for i in ids),
                  "swapped_exact_eos": sum(exact(i, arm, swapped=True) for i in ids)}
            for arm in ARMS
        }
        native, mapped = counts["native"]["exact_eos"], counts["mapped"]["exact_eos"]
        regressions = sum(exact(i, "native") and not exact(i, "mapped") for i in ids)
        rescues = sum(not exact(i, "native") and exact(i, "mapped") for i in ids)
        split_matches = sum(
            by_key[(i, "native")]["generated_tokens"] == by_key[(i, "split_native")]["generated_tokens"]
            and by_key[(i, "native")]["terminated"] == by_key[(i, "split_native")]["terminated"]
            for i in ids
        )
        metrics[str(bucket)] = {
            "arms": counts, "native_minus_mapped_count": native - mapped,
            "native_minus_mapped_fraction": (native - mapped) / PER_BUCKET,
            "native_regressions": regressions, "mapped_rescues": rescues,
            "split_native_exact_generation_matches": split_matches,
            "native_accuracy_wilson95": wilson_interval(native, PER_BUCKET),
            "mapped_accuracy_wilson95": wilson_interval(mapped, PER_BUCKET),
            "native_regression_rate_wilson95": wilson_interval(regressions, PER_BUCKET),
        }
        gates[str(bucket)] = {
            "native_at_least_183": native >= 183,
            "mapped_at_least_173": mapped >= 173,
            "native_minus_mapped_at_most_9": native - mapped <= 9,
            "split_native_all_192_match": split_matches == PER_BUCKET,
            "wrong_native_swapped_at_least_183": counts["wrong_native"]["swapped_exact_eos"] >= 183,
            "wrong_source_swapped_at_least_154": counts["wrong_source"]["swapped_exact_eos"] >= 154,
            "wrong_source_original_at_most_67": counts["wrong_source"]["exact_eos"] <= 67,
            **{f"{arm}_original_at_most_67": counts[arm]["exact_eos"] <= 67
               for arm in ("no_context", "targetzero", "sourcezero")},
        }
        for case_id in ids:
            case = indexed[case_id]
            paired.setdefault(case["base_id"], {})[str(bucket)] = {
                "case": case_id, "native_correct": exact(case_id, "native"),
                "mapped_correct": exact(case_id, "mapped"),
                "mapped_minus_native": int(exact(case_id, "mapped")) - int(exact(case_id, "native")),
            }
    return {
        "schema": "long-context-heldout-empirical-score/v1",
        "scope": "eight-record synthetic color recall with neutral filler",
        "heldout_empirical_gates_passed": all(all(g.values()) for g in gates.values()),
        "gates": gates, "metrics": metrics, "paired_by_factual_document": paired,
        "independent_factual_documents": PER_BUCKET, "length_variants_per_document": len(BUCKETS),
        "rows": len(rows), "quality_certified": False, "route_qualification": False,
        "statistical_significance_claim": False, "population_noninferiority_established": False,
        "requires_separate_runtime_and_provenance_verification": True,
        "timings_not_speed_benchmark": True,
    }
