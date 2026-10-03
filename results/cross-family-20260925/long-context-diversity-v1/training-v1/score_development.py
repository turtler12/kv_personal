"""Strict CPU scoring for the fixed-budget factual-diversity development run."""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any


BUCKETS = (90, 256, 512, 1024)
STEPS = (0, 128, 256, 384, 512)
REFERENCE_ARMS = ("native", "split_native", "wrong_native", "targetzero", "no_context")
CONTROL_ARMS = ("wrong_source", "sourcezero")
REPORT_ARMS = (
    "native", "split_native", "mapped", "wrong_source", "wrong_native",
    "targetzero", "no_context", "sourcezero",
)
SOURCE_ARMS = {"mapped", "wrong_source", "targetzero", "sourcezero"}
RAW_ARMS = {"targetzero": "zero", "sourcezero": "mapped"}
EVIDENCE_KEYS = {
    "rows", "target_forwards", "source_forwards",
    "sourcezero_pre_mapper", "targetzero_pre_cache",
}
PER_BUCKET = 256
CASE_COUNT = 1024
DOCUMENT_COUNT = 128
BASE_COUNT = 32
MAX_NEW_TOKENS = 8
UNIQUE_MEASURED_ROWS = 14_336


def measurement_labels() -> tuple[str, ...]:
    return (
        *(f"selection-step-{step:05d}-mapped" for step in STEPS),
        *(f"reference-{arm}" for arm in REFERENCE_ARMS),
        *(f"{model}-{arm}" for model in ("baseline", "selected") for arm in CONTROL_ARMS),
    )


def expected_reuse(selected_step: int) -> dict[str, Any]:
    if type(selected_step) is not int or selected_step not in STEPS:
        raise ValueError("selected_step must be a frozen candidate milestone")
    shared = {arm: f"reference-{arm}" for arm in REFERENCE_ARMS}
    return {
        "baseline": {
            **shared,
            "mapped": "selection-step-00000-mapped",
            **{arm: f"baseline-{arm}" for arm in CONTROL_ARMS},
        },
        "selected": {
            **shared,
            "mapped": f"selection-step-{selected_step:05d}-mapped",
            **{arm: f"selected-{arm}" for arm in CONTROL_ARMS},
        },
        "shared_reference_arms": list(REFERENCE_ARMS),
        "selection_mapped_steps": list(STEPS),
        "unique_measured_rows": UNIQUE_MEASURED_ROWS,
    }


def _canonical_sha(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _validate_cases(cases: Sequence[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    if len(cases) != CASE_COUNT:
        raise ValueError("development must contain exactly 1024 query cases")
    indexed: dict[str, dict[str, Any]] = {}
    by_document: dict[str, list[dict[str, Any]]] = {}
    by_base: dict[str, list[dict[str, Any]]] = {}
    for case in cases:
        case_id = case.get("id")
        if not isinstance(case_id, str) or not case_id or case_id in indexed:
            raise ValueError("development case ID is missing or duplicated")
        bucket = case.get("bucket")
        if type(bucket) is not int or bucket not in BUCKETS:
            raise ValueError("development length bucket is invalid")
        base_id, document_id = case.get("base_id"), case.get("evaluation_base_id")
        if not isinstance(base_id, str) or not base_id:
            raise ValueError("development base ID is missing")
        if not isinstance(document_id, str) or not document_id:
            raise ValueError("development document ID is missing")
        query = case.get("evaluation_query_index")
        if type(query) is not int or not 0 <= query < 8 or case.get("query_record_index") != query:
            raise ValueError("development query index is invalid")
        facts = case.get("facts")
        wrong_facts = case.get("wrong_facts")
        if (
            not isinstance(facts, list) or len(facts) != 8
            or not isinstance(wrong_facts, list) or len(wrong_facts) != 8
        ):
            raise ValueError("development case requires eight original and swapped facts")
        pairs: list[tuple[str, str]] = []
        wrong_pairs: list[tuple[str, str]] = []
        for fact, wrong_fact in zip(facts, wrong_facts, strict=True):
            if (
                not isinstance(fact, dict) or set(fact) != {"name", "color"}
                or not isinstance(wrong_fact, dict)
                or set(wrong_fact) != {"name", "color"}
            ):
                raise ValueError("development fact shape is invalid")
            name, color = fact["name"], fact["color"]
            wrong_name, wrong_color = wrong_fact["name"], wrong_fact["color"]
            if any(
                not isinstance(value, str) or not value
                for value in (name, color, wrong_name, wrong_color)
            ):
                raise ValueError("development fact value is invalid")
            pairs.append((name, color))
            wrong_pairs.append((wrong_name, wrong_color))
        if len({name for name, _ in pairs}) != 8:
            raise ValueError("development fact names are not unique")
        if _canonical_sha(sorted(pairs)) != case.get("base_facts_sha256"):
            raise ValueError("development factual identity differs from facts")
        if _canonical_sha(sorted(wrong_pairs)) != case.get("wrong_facts_sha256"):
            raise ValueError("development counterfactual identity differs from facts")
        changed = [
            index for index, pair in enumerate(zip(pairs, wrong_pairs, strict=True))
            if pair[0] != pair[1]
        ]
        if (
            [name for name, _ in pairs] != [name for name, _ in wrong_pairs]
            or sorted(color for _, color in pairs)
            != sorted(color for _, color in wrong_pairs)
            or len(changed) != 2 or query not in changed
        ):
            raise ValueError("development counterfactual is not a queried two-fact swap")
        if (
            not isinstance(case.get("answer"), str) or not case["answer"]
            or not isinstance(case.get("wrong_answer"), str) or not case["wrong_answer"]
            or case["answer"] == case["wrong_answer"]
            or case["answer"] != pairs[query][1]
            or case["wrong_answer"] != wrong_pairs[query][1]
        ):
            raise ValueError("development answer labels are invalid")
        for field in (
            "source_prefix_tokens", "target_prefix_tokens", "target_suffix_tokens",
            "target_empty_tokens",
        ):
            if type(case.get(field)) is not int or case[field] <= 0:
                raise ValueError(f"development geometry is invalid: {field}")
        for field in (
            "source_prefix_ids_sha256", "source_wrong_prefix_ids_sha256",
            "target_prefix_ids_sha256", "target_wrong_prefix_ids_sha256",
            "target_suffix_ids_sha256", "target_full_ids_sha256",
            "target_wrong_full_ids_sha256", "target_empty_ids_sha256",
        ):
            value = case.get(field)
            if not isinstance(value, str) or len(value) != 64:
                raise ValueError(f"development token identity is invalid: {field}")
        indexed[case_id] = case
        by_document.setdefault(document_id, []).append(case)
        by_base.setdefault(base_id, []).append(case)
    if Counter(case["bucket"] for case in cases) != Counter(
        {bucket: PER_BUCKET for bucket in BUCKETS}
    ):
        raise ValueError("development must contain 256 questions per bucket")
    if len(by_document) != DOCUMENT_COUNT or any(
        len(group) != 8
        or len({case["bucket"] for case in group}) != 1
        or {case["evaluation_query_index"] for case in group} != set(range(8))
        for group in by_document.values()
    ):
        raise ValueError("development must contain 128 complete eight-query documents")
    if len(by_base) != BASE_COUNT:
        raise ValueError("development must contain 32 independent factual bases")
    identities: set[str] = set()
    for group in by_base.values():
        if len(group) != 32:
            raise ValueError("each factual base requires four lengths and eight queries")
        if Counter(case["bucket"] for case in group) != Counter(
            {bucket: 8 for bucket in BUCKETS}
        ):
            raise ValueError("base length/query balance is invalid")
        group_identities = {case["base_facts_sha256"] for case in group}
        if len(group_identities) != 1:
            raise ValueError("base factual identity changes across variants")
        if len({tuple((fact["name"], fact["color"]) for fact in case["facts"]) for case in group}) != 1:
            raise ValueError("base fact order or assignments change across variants")
        for query in range(8):
            query_wrong = {
                case["wrong_facts_sha256"]
                for case in group if case["evaluation_query_index"] == query
            }
            if len(query_wrong) != 1:
                raise ValueError("query counterfactual identity changes across lengths")
        identities.update(group_identities)
    if len(identities) != BASE_COUNT:
        raise ValueError("base IDs do not represent distinct factual identities")
    return indexed


def _ids_digest(ids: Sequence[int]) -> str:
    return hashlib.sha256(json.dumps(list(ids), separators=(",", ":")).encode()).hexdigest()


def _validate_row(row: dict[str, Any], case: dict[str, Any], arm: str) -> None:
    if row.get("arm") != arm or row.get("raw_arm") != RAW_ARMS.get(arm, arm):
        raise ValueError("semantic/raw arm mismatch")
    if row.get("gold") != case["answer"] or row.get("counterfactual_gold") != case["wrong_answer"]:
        raise ValueError("row labels differ from frozen case")
    if not isinstance(row.get("answer"), str) or type(row.get("terminated")) is not bool:
        raise ValueError("generation answer or termination is invalid")
    generated = row.get("generated_tokens")
    if not isinstance(generated, list) or any(type(token) is not int or token < 0 for token in generated):
        raise ValueError("generated token IDs are invalid")
    if row["terminated"]:
        if len(generated) >= MAX_NEW_TOKENS:
            raise ValueError("EOS lies outside the generation budget")
        forwards = len(generated) + 1
    else:
        if len(generated) != MAX_NEW_TOKENS:
            raise ValueError("nonterminated generation ended before its budget")
        forwards = MAX_NEW_TOKENS
    prefix = case["target_prefix_tokens"]
    suffix = case["target_suffix_tokens"]
    if arm in ("native", "wrong_native"):
        target_input = prefix + suffix
    elif arm == "no_context":
        target_input = case["target_empty_tokens"]
    else:
        target_input = suffix
    expected_lengths = [target_input] + [1] * (forwards - 1)
    if arm == "split_native":
        expected_lengths.insert(0, prefix)
    if (
        row.get("target_forward_lengths") != expected_lengths
        or row.get("target_input_tokens") != target_input
        or row.get("target_prefix_tokens") != prefix
    ):
        raise ValueError("row recipient geometry differs from frozen case")
    expected_source = case["source_prefix_tokens"] if arm in SOURCE_ARMS else 0
    if row.get("source_tokens") != expected_source:
        raise ValueError("row source geometry differs from frozen case")
    if row.get("target_context_prefilled") is not (
        arm in ("native", "split_native", "wrong_native")
    ):
        raise ValueError("row recipient prefill declaration is invalid")
    nll = row.get("gold_first_token_nll")
    if (
        isinstance(nll, bool) or not isinstance(nll, (int, float))
        or not math.isfinite(nll) or nll < -1e-6
    ):
        raise ValueError("row first-token NLL is invalid")
    correct = row["terminated"] and row["answer"] == case["answer"]
    swapped = row["terminated"] and row["answer"] == case["wrong_answer"]
    if row.get("correct") is not correct or row.get("counterfactual_correct") is not swapped:
        raise ValueError("saved correctness flags disagree with exact answer plus EOS")


def _validate_evidence(
    cases: Sequence[dict[str, Any]], indexed: Mapping[str, dict[str, Any]],
    label: str, arm: str, evidence: Mapping[str, Any],
) -> dict[str, dict[str, Any]]:
    if set(evidence) != EVIDENCE_KEYS:
        raise ValueError(f"{label} evidence fields are incomplete or unexpected")
    for key in EVIDENCE_KEYS:
        if not isinstance(evidence[key], list):
            raise ValueError(f"{label} {key} must be a list")
    rows: list[dict[str, Any]] = evidence["rows"]
    ids = [case["id"] for case in cases]
    if len(rows) != CASE_COUNT or [row.get("case") for row in rows] != ids:
        raise ValueError(f"{label} rows do not have complete frozen case order")
    by_case: dict[str, dict[str, Any]] = {}
    for row in rows:
        case_id = row.get("case")
        if not isinstance(case_id, str) or case_id in by_case:
            raise ValueError(f"{label} contains duplicate case rows")
        if row.get("measurement") != label:
            raise ValueError(f"{label} row measurement provenance is invalid")
        _validate_row(row, indexed[case_id], arm)
        by_case[case_id] = row

    target: list[dict[str, Any]] = evidence["target_forwards"]
    target_by_case: dict[str, list[dict[str, Any]]] = {case_id: [] for case_id in ids}
    target_order: list[str] = []
    for hook in target:
        case_id = hook.get("case_id")
        if case_id not in target_by_case:
            raise ValueError(f"{label} target journal has an unknown case")
        if hook.get("measurement") != label:
            raise ValueError(f"{label} target journal measurement provenance is invalid")
        if not target_order or target_order[-1] != case_id:
            target_order.append(case_id)
        target_by_case[case_id].append(hook)
    if target_order != ids or any(not hooks for hooks in target_by_case.values()):
        raise ValueError(f"{label} target journal coverage/order is invalid")

    source: list[dict[str, Any]] = evidence["source_forwards"]
    if arm in SOURCE_ARMS:
        if (
            len(source) != CASE_COUNT
            or [row.get("case_id") for row in source] != ids
            or any(
                row.get("arm") != arm or row.get("measurement") != label
                for row in source
            )
        ):
            raise ValueError(f"{label} source journal coverage/order is invalid")
    elif source:
        raise ValueError(f"{label} unexpectedly contains source forwards")
    source_by_case = {row["case_id"]: row for row in source}

    for case in cases:
        case_id = case["id"]
        row = by_case[case_id]
        hooks = target_by_case[case_id]
        if any(hook.get("arm") != arm for hook in hooks):
            raise ValueError(f"{label} target journal arm is invalid")
        lengths = row["target_forward_lengths"]
        if [hook.get("input_tokens") for hook in hooks] != lengths:
            raise ValueError(f"{label} target journal differs from row geometry")
        if any(hook.get("batch_size") != 1 for hook in hooks):
            raise ValueError("development target forwards must be batch one")
        first = hooks[0]
        prompt_field = {
            "native": "target_full_ids_sha256",
            "wrong_native": "target_wrong_full_ids_sha256",
            "no_context": "target_empty_ids_sha256",
            "split_native": "target_prefix_ids_sha256",
        }.get(arm, "target_suffix_ids_sha256")
        if first.get("input_ids_sha256") != case[prompt_field]:
            raise ValueError(f"{label} initial target token identity is invalid")
        if arm in SOURCE_ARMS:
            source_hook = source_by_case[case_id]
            source_field = (
                "source_wrong_prefix_ids_sha256"
                if arm == "wrong_source" else "source_prefix_ids_sha256"
            )
            if (
                source_hook.get("batch_size") != 1
                or source_hook.get("input_tokens") != case["source_prefix_tokens"]
                or source_hook.get("has_cache") is not False
                or source_hook.get("cache_length") is not None
                or source_hook.get("input_ids_sha256") != case[source_field]
            ):
                raise ValueError(f"{label} source-only token/geometry invariant failed")
            if (
                lengths[0] != case["target_suffix_tokens"]
                or first.get("has_cache") is not True
                or first.get("cache_length") != case["target_prefix_tokens"]
            ):
                raise ValueError(f"{label} did not use suffix-only transferred context")
            cache_base, decode_start = (
                case["target_prefix_tokens"] + case["target_suffix_tokens"], 1
            )
        elif arm == "split_native":
            if (
                len(hooks) < 2 or hooks[0].get("has_cache") is not False
                or hooks[0].get("cache_length") is not None
                or hooks[1].get("has_cache") is not True
                or hooks[1].get("cache_length") != case["target_prefix_tokens"]
                or hooks[1].get("input_ids_sha256") != case["target_suffix_ids_sha256"]
            ):
                raise ValueError("split-native cache/token geometry is invalid")
            cache_base, decode_start = (
                case["target_prefix_tokens"] + case["target_suffix_tokens"], 2
            )
        elif first.get("has_cache") is not False or first.get("cache_length") is not None:
            raise ValueError(f"{label} unexpectedly began with a recipient cache")
        else:
            cache_base, decode_start = lengths[0], 1
        generated = row["generated_tokens"]
        forwarded = generated if row["terminated"] else generated[:-1]
        decode = hooks[decode_start:]
        if len(decode) != len(forwarded):
            raise ValueError(f"{label} decode forward count is invalid")
        for offset, (hook, token) in enumerate(zip(decode, forwarded, strict=True)):
            if (
                hook.get("input_tokens") != 1
                or hook.get("has_cache") is not True
                or hook.get("cache_length") != cache_base + offset
                or hook.get("input_ids_sha256") != _ids_digest([token])
            ):
                raise ValueError(f"{label} decode token/cache growth is invalid")

    sourcezero: list[dict[str, Any]] = evidence["sourcezero_pre_mapper"]
    if arm == "sourcezero":
        if (
            len(sourcezero) != CASE_COUNT
            or [row.get("case_id") for row in sourcezero] != ids
            or any(
                row.get("arm") != arm or row.get("adapter_input_abs_max") != 0
                or row.get("measurement") != label
                for row in sourcezero
            )
        ):
            raise ValueError("sourcezero was not physically zero before the mapper")
    elif sourcezero:
        raise ValueError(f"{label} contains an unexpected sourcezero journal")
    targetzero: list[dict[str, Any]] = evidence["targetzero_pre_cache"]
    if arm == "targetzero":
        if (
            len(targetzero) != CASE_COUNT
            or [row.get("case_id") for row in targetzero] != ids
            or any(
                row.get("arm") != arm or row.get("target_content_abs_max") != 0
                or row.get("measurement") != label
                for row in targetzero
            )
        ):
            raise ValueError("targetzero was not physically zero before cache construction")
    elif targetzero:
        raise ValueError(f"{label} contains an unexpected targetzero journal")
    return by_case


def _measurement_arm(label: str) -> str:
    if label.startswith("selection-step-"):
        return "mapped"
    if label.startswith("reference-"):
        return label.removeprefix("reference-")
    return label.split("-", 1)[1]


def score_development(
    cases: Sequence[dict[str, Any]],
    measurements: Mapping[str, Mapping[str, Any]], *,
    selected_step: int,
    reuse: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate and score 14,336 unique measurements with explicit reference reuse."""
    indexed_cases = _validate_cases(cases)
    labels = measurement_labels()
    if set(measurements) != set(labels) or len(measurements) != len(labels):
        raise ValueError("development measurement groups are incomplete or unexpected")
    expected = expected_reuse(selected_step)
    if dict(reuse) != expected:
        raise ValueError("development reuse declaration differs from frozen sharing rules")
    if (
        len({id(measurements[label]) for label in labels}) != len(labels)
        or len({id(measurements[label].get("rows")) for label in labels}) != len(labels)
    ):
        raise ValueError("measurement groups must not duplicate row containers")
    indexed: dict[str, dict[str, dict[str, Any]]] = {}
    for label in labels:
        indexed[label] = _validate_evidence(
            cases, indexed_cases, label, _measurement_arm(label), measurements[label]
        )
    if sum(len(measurements[label]["rows"]) for label in labels) != UNIQUE_MEASURED_ROWS:
        raise ValueError("development does not contain exactly 14336 unique measured rows")

    selection: dict[str, Any] = {}
    for step in STEPS:
        label = f"selection-step-{step:05d}-mapped"
        rows = measurements[label]["rows"]
        exact = sum(row["correct"] for row in rows)
        mean_nll = sum(float(row["gold_first_token_nll"]) for row in rows) / CASE_COUNT
        selection[str(step)] = {
            "measurement": label,
            "count": CASE_COUNT,
            "exact_eos": exact,
            "mean_gold_first_token_nll": mean_nll,
        }
    winner = STEPS[0]
    winner_score = (
        selection[str(winner)]["exact_eos"],
        -selection[str(winner)]["mean_gold_first_token_nll"],
    )
    for step in STEPS[1:]:
        score = (
            selection[str(step)]["exact_eos"],
            -selection[str(step)]["mean_gold_first_token_nll"],
        )
        if score > winner_score:
            winner, winner_score = step, score
    if selected_step != winner:
        raise ValueError("selected_step differs from frozen accuracy/NLL selection rule")

    metrics: dict[str, Any] = {"baseline": {}, "selected": {}}
    for report in ("baseline", "selected"):
        for bucket in BUCKETS:
            ids = [case["id"] for case in cases if case["bucket"] == bucket]
            metrics[report][str(bucket)] = {}
            for arm in REPORT_ARMS:
                label = expected[report][arm]
                rows = [indexed[label][case_id] for case_id in ids]
                metrics[report][str(bucket)][arm] = {
                    "measurement": label,
                    "count": PER_BUCKET,
                    "exact_eos": sum(row["correct"] for row in rows),
                    "swapped_exact_eos": sum(
                        row["counterfactual_correct"] for row in rows
                    ),
                    "terminated": sum(row["terminated"] for row in rows),
                }
    split_matches: dict[str, int] = {}
    native_rows = indexed["reference-native"]
    split_rows = indexed["reference-split_native"]
    for bucket in BUCKETS:
        ids = [case["id"] for case in cases if case["bucket"] == bucket]
        split_matches[str(bucket)] = sum(
            native_rows[case_id]["generated_tokens"]
            == split_rows[case_id]["generated_tokens"]
            and native_rows[case_id]["terminated"] is split_rows[case_id]["terminated"]
            for case_id in ids
        )
    deltas = {
        str(bucket): metrics["selected"][str(bucket)]["mapped"]["exact_eos"]
        - metrics["baseline"][str(bucket)]["mapped"]["exact_eos"]
        for bucket in BUCKETS
    }
    gates: dict[str, bool] = {
        "native_at_least_244_each_bucket": all(
            metrics["baseline"][str(bucket)]["native"]["exact_eos"] >= 244
            for bucket in BUCKETS
        ),
        "split_native_exact_tokens_and_termination_all_256_each_bucket": all(
            split_matches[str(bucket)] == PER_BUCKET for bucket in BUCKETS
        ),
        "wrong_native_swapped_at_least_244_each_bucket": all(
            metrics["baseline"][str(bucket)]["wrong_native"]["swapped_exact_eos"] >= 244
            for bucket in BUCKETS
        ),
        "selected_wrong_source_long_swapped_at_least_208": all(
            metrics["selected"][str(bucket)]["wrong_source"]["swapped_exact_eos"] >= 208
            for bucket in (512, 1024)
        ),
        "selected_wrong_source_long_original_at_most_88": all(
            metrics["selected"][str(bucket)]["wrong_source"]["exact_eos"] <= 88
            for bucket in (512, 1024)
        ),
        "selected_sourcezero_original_at_most_88_each_bucket": all(
            metrics["selected"][str(bucket)]["sourcezero"]["exact_eos"] <= 88
            for bucket in BUCKETS
        ),
        "shared_targetzero_original_at_most_88_each_bucket": all(
            metrics["baseline"][str(bucket)]["targetzero"]["exact_eos"] <= 88
            for bucket in BUCKETS
        ),
        "shared_no_context_original_at_most_88_each_bucket": all(
            metrics["baseline"][str(bucket)]["no_context"]["exact_eos"] <= 88
            for bucket in BUCKETS
        ),
        "selected_long_gain_at_least_16_of_512": deltas["512"] + deltas["1024"] >= 16,
        "neither_long_bucket_regresses": deltas["512"] >= 0 and deltas["1024"] >= 0,
        "each_short_bucket_loss_at_most_4": deltas["90"] >= -4 and deltas["256"] >= -4,
    }
    paired: dict[str, dict[str, int]] = {}
    baseline_mapped = indexed[expected["baseline"]["mapped"]]
    selected_mapped = indexed[expected["selected"]["mapped"]]
    for base in sorted({case["base_id"] for case in cases}):
        paired[base] = {
            str(bucket): sum(
                int(selected_mapped[case["id"]]["correct"])
                - int(baseline_mapped[case["id"]]["correct"])
                for case in cases
                if case["base_id"] == base and case["bucket"] == bucket
            )
            for bucket in BUCKETS
        }
    return {
        "schema": "long-context-diversity-development-score/v1",
        "development_count_gates_passed": all(gates.values()),
        "quality_certified": False,
        "route_qualification": False,
        "requires_separate_runtime_training_and_provenance_verification": True,
        "unique_measured_rows": UNIQUE_MEASURED_ROWS,
        "measurement_groups": list(labels),
        "reuse": expected,
        "selected_step": selected_step,
        "selection": selection,
        "gates": gates,
        "metrics": metrics,
        "mapped_exact_eos_deltas": deltas,
        "split_native_exact_generation_matches": split_matches,
        "paired_deltas_by_underlying_base": paired,
        "independent_factual_bases": BASE_COUNT,
        "development_documents": DOCUMENT_COUNT,
        "development_questions": CASE_COUNT,
        "statistical_significance_claim": False,
    }


__all__ = [
    "BUCKETS", "CONTROL_ARMS", "REFERENCE_ARMS", "REPORT_ARMS", "STEPS",
    "UNIQUE_MEASURED_ROWS", "expected_reuse", "measurement_labels",
    "score_development",
]
