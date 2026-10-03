#!/usr/bin/env python3
"""Validate and score the bounded oracle K/V hybrid diagnostic."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import random
import statistics
from typing import Any, Mapping, Sequence

SCHEMA = "kv-hybrid-probe-report/v1"
HYBRID_SCHEMA = "kv-hybrid-measurement/v1"
FROZEN_ROW_SCHEMA = "counterfactual-logit-measurement/v2"
CATEGORIES = ("comparison", "lookup", "prose", "relation")
VARIANTS = ("original", "counterfactual")
BASELINE_ARMS = ("split_native", "mapped", "source_zero")
HYBRID_ARMS = ("oracle_native_k_mapped_v", "oracle_mapped_k_native_v")
ARMS = BASELINE_ARMS + HYBRID_ARMS
HISTORICAL_PRIMARY = BASELINE_ARMS
HISTORICAL_AUXILIARY = ("full_native", "zero_target", "no_context")
TOKEN_LOGP_REPLAY_MAX_ABS = 0.01
PREFERENCE_REPLAY_MAX_ABS = 0.02
BOOTSTRAP_SEED = 20260929
BOOTSTRAP_DRAWS = 10_000


class ProbeContractError(ValueError):
    pass


def _sha(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def _is_hash(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value.lower())
    )


def _finite(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ProbeContractError(f"{label} must be numeric")
    result = float(value)
    if not math.isfinite(result):
        raise ProbeContractError(f"{label} must be finite")
    return result


def _reject_nonfinite(value: Any, label: str = "row") -> None:
    if isinstance(value, float) and not math.isfinite(value):
        raise ProbeContractError(f"{label} contains nonfinite values")
    if isinstance(value, Mapping):
        for key, nested in value.items():
            _reject_nonfinite(nested, f"{label}.{key}")
    elif isinstance(value, (list, tuple)):
        for index, nested in enumerate(value):
            _reject_nonfinite(nested, f"{label}[{index}]")


def _cases(selection: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    cases = selection.get("cases")
    if not isinstance(cases, list) or len(cases) != 32:
        raise ProbeContractError("selection must contain the frozen 32 cases")
    ids: set[str] = set()
    result: list[Mapping[str, Any]] = []
    counts: Counter[str] = Counter()
    for case in cases:
        if not isinstance(case, Mapping):
            raise ProbeContractError("selection cases must be objects")
        case_id, category = case.get("id"), case.get("category")
        if not isinstance(case_id, str) or not case_id or case_id in ids:
            raise ProbeContractError("selection case IDs must be unique nonempty strings")
        if category not in CATEGORIES:
            raise ProbeContractError("selection category inventory changed")
        ids.add(case_id)
        counts[str(category)] += 1
        result.append(case)
    if any(counts[category] != 8 for category in CATEGORIES):
        raise ProbeContractError("selection must contain eight cases per category")
    return result


def select_fixed_case_ids(selection: Mapping[str, Any]) -> tuple[str, ...]:
    """Select two lexical IDs per category without consulting prior outcomes."""

    grouped: dict[str, list[str]] = defaultdict(list)
    for case in _cases(selection):
        grouped[str(case["category"])].append(str(case["id"]))
    return tuple(
        case_id
        for category in CATEGORIES
        for case_id in sorted(grouped[category])[:2]
    )


def _token_cases(tokenization: Mapping[str, Any], selection: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    cases = tokenization.get("cases")
    expected = {str(case["id"]): str(case["category"]) for case in _cases(selection)}
    if not isinstance(cases, list) or len(cases) != 32:
        raise ProbeContractError("tokenization must contain the frozen 32 cases")
    result: dict[str, Mapping[str, Any]] = {}
    for case in cases:
        if not isinstance(case, Mapping):
            raise ProbeContractError("tokenization case must be an object")
        case_id = case.get("case_id")
        if (
            not isinstance(case_id, str)
            or case_id in result
            or case_id not in expected
            or case.get("category") != expected[case_id]
        ):
            raise ProbeContractError("tokenization case inventory differs from selection")
        result[case_id] = case
    if set(result) != set(expected):
        raise ProbeContractError("tokenization case IDs differ from selection")
    return result


def _row_key(row: Mapping[str, Any]) -> tuple[str, str, str]:
    values = (row.get("case_id"), row.get("arm"), row.get("variant"))
    if not all(isinstance(value, str) for value in values):
        raise ProbeContractError("row key fields must be strings")
    return values  # type: ignore[return-value]


def _index(rows: Sequence[Mapping[str, Any]], expected: set[tuple[str, str, str]], label: str) -> dict[tuple[str, str, str], Mapping[str, Any]]:
    keys = [_row_key(row) for row in rows]
    duplicates = [key for key, count in Counter(keys).items() if count > 1]
    if duplicates:
        raise ProbeContractError(f"{label} has duplicate rows: {duplicates[:2]!r}")
    observed = set(keys)
    if observed != expected:
        raise ProbeContractError(
            f"{label} inventory mismatch: missing={sorted(expected-observed)[:2]!r}, extra={sorted(observed-expected)[:2]!r}"
        )
    return dict(zip(keys, rows, strict=True))


def _score_values(score: Any, label: str) -> list[float]:
    if not isinstance(score, Mapping):
        raise ProbeContractError(f"{label} must be an object")
    values = score.get("token_logps")
    if not isinstance(values, list) or not values:
        raise ProbeContractError(f"{label}.token_logps must be nonempty")
    parsed = [_finite(value, f"{label}.token_logps") for value in values]
    total = _finite(score.get("sum_logp"), f"{label}.sum_logp")
    mean = _finite(score.get("mean_logp"), f"{label}.mean_logp")
    if not math.isclose(total, math.fsum(parsed), rel_tol=1e-12, abs_tol=1e-12):
        raise ProbeContractError(f"{label} sum_logp mismatch")
    if not math.isclose(mean, total / len(parsed), rel_tol=1e-12, abs_tol=1e-12):
        raise ProbeContractError(f"{label} mean_logp mismatch")
    if any(value > 1e-6 for value in parsed):
        raise ProbeContractError(f"{label} contains positive log probabilities")
    for key in ("content_ids", "ids"):
        tokens = score.get(key)
        if not isinstance(tokens, list) or any(isinstance(x, bool) or not isinstance(x, int) for x in tokens):
            raise ProbeContractError(f"{label}.{key} must contain integer tokens")
    if (
        score.get("content_count") != len(score["content_ids"])
        or score.get("total_count") != len(score["ids"])
        or len(parsed) != len(score["ids"])
    ):
        raise ProbeContractError(f"{label} token counts mismatch")
    if not isinstance(score.get("instance_id"), str) or not score["instance_id"]:
        raise ProbeContractError(f"{label} instance ID missing")
    return parsed


def _validate_generation(
    row: Mapping[str, Any], runtime: Mapping[str, Any], label: str
) -> None:
    generation = row.get("generation")
    if not isinstance(generation, Mapping):
        raise ProbeContractError(f"{label} generation missing")
    content = generation.get("content_ids")
    if not isinstance(content, list) or any(isinstance(x, bool) or not isinstance(x, int) for x in content):
        raise ProbeContractError(f"{label} generation content invalid")
    if not isinstance(generation.get("recorded_exact"), bool) or not isinstance(generation.get("recorded_eos"), bool):
        raise ProbeContractError(f"{label} generation flags invalid")
    if not isinstance(generation.get("instance_id"), str) or not generation["instance_id"]:
        raise ProbeContractError(f"{label} generation instance ID missing")
    expected = row["teacher_scores"][row["variant"]]["content_ids"]
    if generation["recorded_exact"] is not (content == expected):
        raise ProbeContractError(f"{label} generation exact flag mismatch")
    if generation.get("content_sha256") != _sha(content):
        raise ProbeContractError(f"{label} generation content hash mismatch")
    accepted = runtime.get("accepted_stop_ids")
    stops = runtime.get("generation_stop_ids")
    pad = runtime.get("pad_token_id")
    if (
        not isinstance(accepted, list)
        or not isinstance(stops, list)
        or any(isinstance(x, bool) or not isinstance(x, int) for x in [*accepted, *stops])
        or isinstance(pad, bool)
        or not isinstance(pad, int)
        or runtime.get("pad_stop_counts_as_eos") is not False
        or pad in accepted
    ):
        raise ProbeContractError("tokenization stop-token contract is invalid")
    stop = generation.get("actual_stop_token_id")
    if stop is not None and (isinstance(stop, bool) or not isinstance(stop, int) or stop not in stops):
        raise ProbeContractError(f"{label} generation stop token is invalid")
    if generation["recorded_eos"] is not (stop in accepted):
        raise ProbeContractError(f"{label} generation EOS flag mismatch")


def _validate_token_binding(
    row: Mapping[str, Any], token_case: Mapping[str, Any], label: str
) -> None:
    if row.get("suffix") != token_case.get("suffix"):
        raise ProbeContractError(f"{label} suffix differs from frozen tokenization")
    geometry = token_case.get("geometry")
    if not isinstance(geometry, Mapping) or row.get("geometry") != geometry.get(row["variant"]):
        raise ProbeContractError(f"{label} geometry differs from frozen tokenization")
    gold = token_case.get("gold")
    if not isinstance(gold, Mapping):
        raise ProbeContractError("tokenization gold records missing")
    runtime = token_case.get("_runtime")
    if not isinstance(runtime, Mapping):
        raise ProbeContractError("tokenization runtime binding missing")
    eos = runtime.get("primary_eos_id")
    if isinstance(eos, bool) or not isinstance(eos, int):
        raise ProbeContractError("tokenization primary EOS is invalid")
    for teacher in VARIANTS:
        expected = gold.get(teacher)
        if not isinstance(expected, Mapping) or not isinstance(expected.get("content_ids"), list):
            raise ProbeContractError("tokenization gold content missing")
        score = row["teacher_scores"][teacher]
        content = expected["content_ids"]
        ids = [*content, eos]
        if (
            score.get("content_ids") != content
            or score.get("ids") != ids
            or score.get("ids_sha256") != _sha(ids)
        ):
            raise ProbeContractError(f"{label}/{teacher} gold IDs differ from tokenization")


def _validate_runtime_provenance(value: Any, runtime: Mapping[str, Any]) -> None:
    required = {
        "model_identity", "source_identity", "model_artifacts_sha256",
        "checkpoint_sha256", "device", "process_id", "runtime_measure_sha256",
        "process_artifact_id", "process_artifact_sha256",
    }
    if not isinstance(value, Mapping) or set(value) != required:
        raise ProbeContractError("runtime provenance inventory is invalid")
    if any(
        not isinstance(value[key], str) or not value[key]
        for key in ("model_identity", "source_identity", "process_artifact_id")
    ):
        raise ProbeContractError("runtime provenance identities are invalid")
    if (
        value["model_identity"] != runtime.get("target_identity")
        or value["source_identity"] != runtime.get("source_identity")
    ):
        raise ProbeContractError("runtime provenance model identities changed")
    if any(
        not _is_hash(value[key])
        for key in (
            "model_artifacts_sha256", "checkpoint_sha256",
            "runtime_measure_sha256", "process_artifact_sha256",
        )
    ):
        raise ProbeContractError("runtime provenance hashes are invalid")
    if value["device"] != "cuda:0" or isinstance(value["process_id"], bool) or not isinstance(value["process_id"], int) or value["process_id"] <= 0:
        raise ProbeContractError("runtime CUDA process provenance is invalid")
    if value["process_artifact_id"] != f"cuda-counterfactual-recipient-{value['process_id']}":
        raise ProbeContractError("runtime process artifact ID is invalid")


def _preference(row: Mapping[str, Any]) -> float:
    scores = row.get("teacher_scores")
    if not isinstance(scores, Mapping) or set(scores) != set(VARIANTS):
        raise ProbeContractError("row must contain exactly two teacher scores")
    for teacher in VARIANTS:
        _score_values(scores[teacher], f"{row.get('case_id')}/{row.get('arm')}/{teacher}")
    return _finite(scores["original"].get("mean_logp"), "original mean_logp") - _finite(
        scores["counterfactual"].get("mean_logp"), "counterfactual mean_logp"
    )


def _expected_inputs(row: Mapping[str, Any], role: str) -> list[list[int]]:
    suffix = row.get("suffix")
    if not isinstance(suffix, Mapping) or not isinstance(suffix.get("ids"), list):
        raise ProbeContractError("row suffix IDs missing")
    suffix_ids = list(suffix["ids"])
    if role.startswith("teacher-"):
        teacher = role.removeprefix("teacher-")
        content = row["teacher_scores"][teacher]["content_ids"]
        return [[*suffix_ids, *content]]
    generation = row["generation"]
    content = generation["content_ids"]
    previous = content if generation.get("actual_stop_token_id") is not None else content[:-1]
    return [suffix_ids, *[[token] for token in previous]]


def _validate_trace(
    trace: Any,
    expected_inputs: Sequence[Sequence[int]],
    *,
    prefix_count: int,
    source_only: bool,
    label: str,
) -> None:
    if not isinstance(trace, Mapping):
        raise ProbeContractError(f"{label} trace missing")
    if (
        trace.get("source_only") is not source_only
        or trace.get("cache_present") is not True
        or trace.get("prefix_tokens_forwarded") != 0
        or trace.get("used_native_prefix") is not False
        or trace.get("generated_native_prefix") is not False
    ):
        raise ProbeContractError(f"{label} cached trace semantics mismatch")
    calls = trace.get("forward_calls")
    if not isinstance(calls, list) or len(calls) != len(expected_inputs):
        raise ProbeContractError(f"{label} forward calls missing")
    prior_after = prefix_count
    for index, (call, expected_ids) in enumerate(
        zip(calls, expected_inputs, strict=True)
    ):
        if not isinstance(call, Mapping) or call.get("call_index") != index:
            raise ProbeContractError(f"{label} forward-call order mismatch")
        ids = call.get("input_ids")
        if (
            ids != list(expected_ids)
            or call.get("input_sha256") != _sha(list(expected_ids))
            or call.get("cache_present_before") is not True
            or call.get("cache_present_after") is not True
            or call.get("prefix_tokens_forwarded") != 0
            or call.get("source_only") is not source_only
            or call.get("cache_length_before") != prior_after
            or call.get("cache_length_after") != prior_after + len(expected_ids)
        ):
            raise ProbeContractError(f"{label} forward call is not oracle-cached")
        prior_after += len(expected_ids)
    if trace.get("initial_cache_length") != prefix_count:
        raise ProbeContractError(f"{label} initial cache length mismatch")


def _validate_cache_evidence(
    execution: Mapping[str, Any], artifact: Mapping[str, Any], prefix_count: int,
    label: str,
) -> None:
    evidence = execution.get("cache_evidence")
    if not isinstance(evidence, Mapping):
        raise ProbeContractError(f"{label} cache evidence missing")
    expected = {
        "artifact_id_before": artifact["artifact_id"],
        "artifact_sha256_before": artifact["artifact_sha256"],
        "prefix_sha256_before": artifact["prefix_sha256"],
    }
    for before, value in expected.items():
        after = before.replace("_before", "_after")
        if evidence.get(before) != value or evidence.get(after) != value:
            raise ProbeContractError(f"{label} immutable cache evidence mismatch")
    trace = execution.get("trace")
    calls = trace.get("forward_calls") if isinstance(trace, Mapping) else None
    if (
        evidence.get("observed_prefix_sha256_before") != artifact["prefix_sha256"]
        or evidence.get("observed_prefix_sha256_after") != artifact["prefix_sha256"]
        or evidence.get("prefix_length") != prefix_count
        or evidence.get("sequence_length_before") != prefix_count
        or not isinstance(calls, list)
        or not calls
        or evidence.get("sequence_length_after") != calls[-1].get("cache_length_after")
        or evidence.get("fresh_cache_id") != execution.get("fresh_cache_id")
    ):
        raise ProbeContractError(f"{label} cache length or observed-prefix evidence mismatch")


def _validate_baseline(row: Mapping[str, Any], category: str) -> None:
    if (
        row.get("schema") != FROZEN_ROW_SCHEMA
        or row.get("inventory") != "primary"
        or row.get("category") != category
    ):
        raise ProbeContractError("baseline row must retain the frozen primary schema")
    artifact = row.get("row_cache_artifact")
    if not isinstance(artifact, Mapping) or set(artifact) != {
        "artifact_id", "artifact_sha256", "prefix_sha256"
    }:
        raise ProbeContractError("baseline cache artifact binding is invalid")
    if not _is_hash(artifact["artifact_sha256"]) or not _is_hash(
        artifact["prefix_sha256"]
    ):
        raise ProbeContractError("baseline cache artifact hashes are invalid")
    executions = row.get("executions")
    if not isinstance(executions, Mapping) or set(executions) != {
        "teacher-original", "teacher-counterfactual", "generation"
    }:
        raise ProbeContractError("baseline execution inventory is invalid")
    expected_source_only = row["arm"] in {"mapped", "source_zero"}
    fresh_ids: list[str] = []
    target = row.get("geometry", {}).get("target") if isinstance(row.get("geometry"), Mapping) else None
    prefix_count = target.get("prefix_token_count") if isinstance(target, Mapping) else None
    if isinstance(prefix_count, bool) or not isinstance(prefix_count, int) or prefix_count <= 0:
        raise ProbeContractError("baseline prefix count is invalid")
    for role, execution in executions.items():
        if not isinstance(execution, Mapping):
            raise ProbeContractError("baseline execution must be an object")
        fresh_id = execution.get("fresh_cache_id")
        if not isinstance(fresh_id, str) or not fresh_id:
            raise ProbeContractError("baseline fresh cache ID missing")
        fresh_ids.append(fresh_id)
        _validate_trace(
            execution.get("trace"), _expected_inputs(row, role),
            prefix_count=prefix_count, source_only=expected_source_only,
            label=f"baseline/{role}",
        )
        _validate_cache_evidence(
            execution, artifact, prefix_count, f"baseline/{role}"
        )
    if len(set(fresh_ids)) != 3:
        raise ProbeContractError("baseline executions reused fresh cache IDs")
    prefill = row.get("native_prefill_trace")
    if row["arm"] == "split_native":
        if (
            not isinstance(prefill, Mapping)
            or prefill.get("source_only") is not False
            or prefill.get("cache_present") is not False
            or prefill.get("prefix_tokens_forwarded") != prefix_count
            or prefill.get("used_native_prefix") is not True
            or prefill.get("generated_native_prefix") is not True
            or prefill.get("produced_artifact") != artifact
        ):
            raise ProbeContractError("split-native prefill evidence is invalid")
    elif prefill is not None:
        raise ProbeContractError("non-native baseline carries native prefill evidence")
    intervention = row.get("source_zero_intervention")
    if row["arm"] == "source_zero":
        if (
            not isinstance(intervention, Mapping)
            or set(intervention) != {
                "applied", "accumulation_dtype", "post_zero_frobenius_norm",
                "frobenius_norm", "max_abs", "nonzero_count",
            }
            or intervention.get("applied") is not True
            or intervention.get("accumulation_dtype") != "float32"
            or any(
                _finite(intervention.get(key), f"source-zero {key}") != 0.0
                for key in ("post_zero_frobenius_norm", "frobenius_norm", "max_abs")
            )
            or intervention.get("nonzero_count") != 0
        ):
            raise ProbeContractError("source-zero baseline lacks exact-zero evidence")
        provenance = row.get("cache_provenance")
        derivation = provenance.get("derivation") if isinstance(provenance, Mapping) else None
        if (
            not isinstance(provenance, Mapping)
            or provenance.get("kind") != "source_zero"
            or not isinstance(derivation, Mapping)
            or derivation.get("method") != "zero-source-mapped-content-to-cache"
        ):
            raise ProbeContractError("source-zero cache derivation is invalid")
    elif intervention is not None:
        raise ProbeContractError("source-zero evidence attached to another baseline")
    norms = row.get("perturbation_norms")
    if not isinstance(norms, Mapping) or set(norms) != {"source", "mapped", "zero"}:
        raise ProbeContractError("baseline independent norm evidence is incomplete")


def _validate_hybrid(row: Mapping[str, Any], category: str) -> None:
    if (
        row.get("schema") != HYBRID_SCHEMA
        or row.get("inventory") != "oracle"
        or row.get("category") != category
        or row.get("uses_native_target_cache") is not True
        or row.get("source_only") is not False
        or any(row.get(flag) is not False for flag in ("quality_certified", "promotion_allowed", "training_allowed"))
    ):
        raise ProbeContractError("hybrid row schema or claim flags are invalid")
    artifact = row.get("row_cache_artifact")
    descriptor_keys = {
        "artifact_id", "artifact_sha256", "prefix_sha256", "prefix_length",
        "layer_count", "bytes", "dtype", "shapes", "provenance",
    }
    if not isinstance(artifact, Mapping) or set(artifact) != descriptor_keys:
        raise ProbeContractError("hybrid row artifact binding is invalid")
    if any(not isinstance(artifact.get(key), str) or not artifact[key] for key in ("artifact_id", "artifact_sha256", "prefix_sha256")):
        raise ProbeContractError("hybrid artifact fields must be nonempty strings")
    if not _is_hash(artifact["artifact_sha256"]) or not _is_hash(
        artifact["prefix_sha256"]
    ):
        raise ProbeContractError("hybrid artifact hashes are invalid")
    components = row.get("component_provenance")
    if not isinstance(components, Mapping) or set(components) != {"key_parent", "value_parent"}:
        raise ProbeContractError("hybrid component provenance is incomplete")
    expected_kinds = (
        ("split_native", "mapped")
        if row["arm"] == "oracle_native_k_mapped_v"
        else ("mapped", "split_native")
    )
    for name, expected_kind in zip(("key_parent", "value_parent"), expected_kinds, strict=True):
        parent = components[name]
        required = {"kind", "artifact_sha256", "prefix_sha256", "component_sha256"}
        if not isinstance(parent, Mapping) or set(parent) != required:
            raise ProbeContractError(f"hybrid {name} provenance is invalid")
        if parent["kind"] != expected_kind or any(not _is_hash(parent[key]) for key in required - {"kind"}):
            raise ProbeContractError(f"hybrid {name} provenance does not match arm")
    provenance = artifact["provenance"]
    target = row.get("geometry", {}).get("target") if isinstance(row.get("geometry"), Mapping) else None
    expected_provenance = {
        "case_id": row["case_id"], "variant": row["variant"],
        "kind": "oracle_hybrid", "arm": row["arm"],
        "target_identity": row.get("runtime_provenance", {}).get("model_identity"),
        "geometry_sha256": target.get("geometry_sha256") if isinstance(target, Mapping) else None,
        "prefix_ids_sha256": _sha(target.get("prefix_ids")) if isinstance(target, Mapping) else None,
        "components": components,
    }
    if provenance != expected_provenance:
        raise ProbeContractError("hybrid artifact provenance does not bind row components")
    body = {key: artifact[key] for key in (
        "artifact_id", "prefix_sha256", "layer_count", "prefix_length",
        "bytes", "dtype", "shapes", "provenance",
    )}
    if artifact["artifact_sha256"] != _sha(body):
        raise ProbeContractError("hybrid artifact commitment is invalid")
    executions = row.get("executions")
    if not isinstance(executions, Mapping) or set(executions) != {"teacher-original", "teacher-counterfactual", "generation"}:
        raise ProbeContractError("hybrid executions inventory is invalid")
    fresh_ids: list[str] = []
    prefix_count = target.get("prefix_token_count") if isinstance(target, Mapping) else None
    if isinstance(prefix_count, bool) or not isinstance(prefix_count, int) or prefix_count <= 0:
        raise ProbeContractError("hybrid prefix count is invalid")
    for role, execution in executions.items():
        if not isinstance(execution, Mapping):
            raise ProbeContractError("hybrid execution must be an object")
        fresh_id = execution.get("fresh_cache_id")
        if not isinstance(fresh_id, str) or not fresh_id:
            raise ProbeContractError("hybrid fresh cache ID missing")
        fresh_ids.append(fresh_id)
        _validate_cache_evidence(
            execution, artifact, prefix_count, f"hybrid/{role}"
        )
        _validate_trace(
            execution.get("trace"), _expected_inputs(row, role),
            prefix_count=prefix_count, source_only=False,
            label=f"hybrid/{role}",
        )
    if len(set(fresh_ids)) != 3:
        raise ProbeContractError("hybrid executions reused fresh cache IDs")
    prefill = row.get("native_prefill_trace")
    if (
        not isinstance(prefill, Mapping)
        or prefill.get("source_only") is not False
        or prefill.get("cache_present") is not False
        or prefill.get("prefix_tokens_forwarded") != prefix_count
        or prefill.get("used_native_prefix") is not True
        or prefill.get("generated_native_prefix") is not True
    ):
        raise ProbeContractError("hybrid native prefill provenance is invalid")
    produced = prefill.get("produced_artifact")
    native_parent = (
        components["key_parent"]
        if row["arm"] == "oracle_native_k_mapped_v"
        else components["value_parent"]
    )
    if (
        not isinstance(produced, Mapping)
        or produced.get("artifact_sha256") != native_parent["artifact_sha256"]
        or produced.get("prefix_sha256") != native_parent["prefix_sha256"]
    ):
        raise ProbeContractError("hybrid native prefill is not bound to its native component")


def _validate_current(
    rows: Sequence[Mapping[str, Any]], selection: Mapping[str, Any],
    tokenization: Mapping[str, Any],
) -> dict[tuple[str, str, str], Mapping[str, Any]]:
    selected = select_fixed_case_ids(selection)
    categories = {str(case["id"]): str(case["category"]) for case in _cases(selection)}
    expected = {(case_id, arm, variant) for case_id in selected for arm in ARMS for variant in VARIANTS}
    indexed = _index(rows, expected, "probe rows")
    tokens = _token_cases(tokenization, selection)
    runtime = tokenization.get("runtime")
    if not isinstance(runtime, Mapping):
        raise ProbeContractError("tokenization runtime record missing")
    tokens = {case_id: {**case, "_runtime": runtime} for case_id, case in tokens.items()}
    instance_ids: list[str] = []
    fresh_cache_ids: list[str] = []
    trace_ids: list[str] = []
    artifact_ids: list[str] = []
    runtime_provenance_hashes: list[str] = []
    for key, row in indexed.items():
        _reject_nonfinite(row)
        case_id, arm, variant = key
        if row.get("variant") != variant or row.get("category") != categories[case_id]:
            raise ProbeContractError("probe row category or variant mismatch")
        if arm in BASELINE_ARMS:
            _validate_baseline(row, categories[case_id])
        else:
            _validate_hybrid(row, categories[case_id])
        _preference(row)
        _validate_token_binding(row, tokens[case_id], f"{case_id}/{arm}/{variant}")
        _validate_generation(row, runtime, f"{case_id}/{arm}/{variant}")
        artifact = row.get("row_cache_artifact")
        artifact_id = artifact.get("artifact_id") if isinstance(artifact, Mapping) else None
        if not isinstance(artifact_id, str) or not artifact_id:
            raise ProbeContractError("row artifact ID missing")
        artifact_ids.append(artifact_id)
        provenance = row.get("runtime_provenance")
        _validate_runtime_provenance(provenance, runtime)
        runtime_provenance_hashes.append(_sha(provenance))
        executions = row.get("executions")
        if not isinstance(executions, Mapping):
            raise ProbeContractError("row executions missing")
        for execution in executions.values():
            if not isinstance(execution, Mapping) or not isinstance(execution.get("instance_id"), str):
                raise ProbeContractError("execution instance ID missing")
            instance_ids.append(execution["instance_id"])
            fresh_id = execution.get("fresh_cache_id")
            trace = execution.get("trace")
            trace_id = trace.get("trace_id") if isinstance(trace, Mapping) else None
            if not isinstance(fresh_id, str) or not isinstance(trace_id, str):
                raise ProbeContractError("execution cache or trace ID missing")
            fresh_cache_ids.append(fresh_id)
            trace_ids.append(trace_id)
        expected_instance_ids = {
            row["teacher_scores"]["original"]["instance_id"],
            row["teacher_scores"]["counterfactual"]["instance_id"],
            row["generation"]["instance_id"],
        }
        if {execution["instance_id"] for execution in executions.values()} != expected_instance_ids:
            raise ProbeContractError("execution IDs do not bind row measurements")
    if len(instance_ids) != len(set(instance_ids)):
        raise ProbeContractError("physical execution instance IDs were reused")
    if len(fresh_cache_ids) != 240 or len(set(fresh_cache_ids)) != 240:
        raise ProbeContractError("physical fresh cache IDs were reused")
    if len(trace_ids) != 240 or len(set(trace_ids)) != 240:
        raise ProbeContractError("physical execution trace IDs were reused")
    if len(artifact_ids) != 80 or len(set(artifact_ids)) != 80:
        raise ProbeContractError("row artifact IDs were reused")
    if len(set(runtime_provenance_hashes)) != 1:
        raise ProbeContractError("runtime provenance changed across probe rows")
    native_prefill_ids: list[str] = []
    for case_id in selected:
        for variant in VARIANTS:
            group = [indexed[(case_id, arm, variant)] for arm in ARMS]
            if len({_sha(row.get("suffix")) for row in group}) != 1 or len({_sha(row.get("geometry")) for row in group}) != 1:
                raise ProbeContractError("suffix or geometry changed across probe arms")
            if len({_sha(row.get("runtime_provenance")) for row in group}) != 1:
                raise ProbeContractError("runtime provenance changed across probe arms")
            parents = {
                arm: indexed[(case_id, arm, variant)]["row_cache_artifact"]
                for arm in ("split_native", "mapped")
            }
            native_prefill = indexed[(case_id, "split_native", variant)]["native_prefill_trace"]
            native_prefill_id = native_prefill.get("trace_id") if isinstance(native_prefill, Mapping) else None
            if not isinstance(native_prefill_id, str) or not native_prefill_id:
                raise ProbeContractError("split-native prefill trace ID missing")
            native_prefill_ids.append(native_prefill_id)
            for arm in HYBRID_ARMS:
                hybrid = indexed[(case_id, arm, variant)]
                if hybrid.get("native_prefill_trace") != native_prefill:
                    raise ProbeContractError("hybrid does not reuse the exact native prefill")
                components = hybrid["component_provenance"]
                for component in ("key_parent", "value_parent"):
                    parent = components[component]
                    baseline = parents[parent["kind"]]
                    if any(
                        parent[key] != baseline[key]
                        for key in ("artifact_sha256", "prefix_sha256")
                    ):
                        raise ProbeContractError(
                            "hybrid component is not bound to the measured baseline parent"
                        )
    if len(native_prefill_ids) != 16 or len(set(native_prefill_ids)) != 16:
        raise ProbeContractError("native prefill capture IDs were reused")
    return indexed


def _validate_runtime_replay_binding(
    current: Mapping[tuple[str, str, str], Mapping[str, Any]],
    historical: Mapping[tuple[str, str, str], Mapping[str, Any]],
    selected: Sequence[str],
    runtime: Mapping[str, Any],
) -> None:
    fixed = (
        "model_identity", "source_identity", "model_artifacts_sha256",
        "checkpoint_sha256", "runtime_measure_sha256", "process_artifact_sha256",
        "device",
    )
    historical_signatures: set[tuple[Any, ...]] = set()
    for case_id in selected:
        for arm in BASELINE_ARMS:
            for variant in VARIANTS:
                provenance = historical[(case_id, arm, variant)].get("runtime_provenance")
                _validate_runtime_provenance(provenance, runtime)
                if not isinstance(provenance, Mapping):
                    raise ProbeContractError("historical runtime provenance missing")
                historical_signatures.add(tuple(provenance[key] for key in fixed))
    if len(historical_signatures) != 1:
        raise ProbeContractError("historical runtime provenance is inconsistent")
    expected = next(iter(historical_signatures))
    for row in current.values():
        provenance = row["runtime_provenance"]
        if tuple(provenance[key] for key in fixed) != expected:
            raise ProbeContractError("current runtime provenance differs from frozen replay")


def _validate_historical(
    rows: Sequence[Mapping[str, Any]], selection: Mapping[str, Any],
    tokenization: Mapping[str, Any],
) -> dict[tuple[str, str, str], Mapping[str, Any]]:
    case_ids = {str(case["id"]) for case in _cases(selection)}
    arms = HISTORICAL_PRIMARY + HISTORICAL_AUXILIARY
    expected = {(case_id, arm, variant) for case_id in case_ids for arm in arms for variant in VARIANTS}
    indexed = _index(rows, expected, "historical rows")
    tokens = _token_cases(tokenization, selection)
    runtime = tokenization.get("runtime")
    if not isinstance(runtime, Mapping):
        raise ProbeContractError("tokenization runtime record missing")
    for row in rows:
        _reject_nonfinite(row, "historical row")
        if row.get("schema") != FROZEN_ROW_SCHEMA:
            raise ProbeContractError("historical row schema changed")
        token_case = {**tokens[str(row["case_id"])], "_runtime": runtime}
        expected_suffix = (
            token_case.get("no_context_suffix")
            if row["arm"] == "no_context"
            else token_case.get("suffix")
        )
        if row.get("suffix") != expected_suffix:
            raise ProbeContractError("historical row suffix differs from tokenization")
        geometry = token_case.get("geometry")
        if not isinstance(geometry, Mapping) or row.get("geometry") != geometry.get(row["variant"]):
            raise ProbeContractError("historical row geometry differs from tokenization")
        _preference(row)
        if row["arm"] != "no_context":
            _validate_token_binding(row, token_case, "historical row")
    return indexed


def _validate_replay(
    current: Mapping[tuple[str, str, str], Mapping[str, Any]],
    historical: Mapping[tuple[str, str, str], Mapping[str, Any]],
    selected: Sequence[str],
) -> dict[str, Any]:
    max_logp = 0.0
    max_d = 0.0
    compared = 0
    for case_id in selected:
        for arm in BASELINE_ARMS:
            for variant in VARIANTS:
                key = (case_id, arm, variant)
                left, right = current[key], historical[key]
                for field in ("suffix", "geometry"):
                    if left.get(field) != right.get(field):
                        raise ProbeContractError(f"baseline replay {field} changed for {key!r}")
                for teacher in VARIANTS:
                    a = _score_values(left["teacher_scores"][teacher], "current replay")
                    b = _score_values(right["teacher_scores"][teacher], "historical replay")
                    if len(a) != len(b):
                        raise ProbeContractError("baseline replay token-logp length changed")
                    max_logp = max(max_logp, *(abs(x-y) for x, y in zip(a, b, strict=True)))
                max_d = max(max_d, abs(_preference(left) - _preference(right)))
                a_gen, b_gen = left["generation"], right["generation"]
                if (
                    a_gen.get("content_ids") != b_gen.get("content_ids")
                    or a_gen.get("actual_stop_token_id") != b_gen.get("actual_stop_token_id")
                ):
                    raise ProbeContractError("baseline replay generation or stop changed")
                compared += 1
    if max_logp > TOKEN_LOGP_REPLAY_MAX_ABS:
        raise ProbeContractError("baseline replay exceeded frozen numerical tolerances")
    if max_d > PREFERENCE_REPLAY_MAX_ABS:
        raise ProbeContractError("baseline replay exceeded frozen numerical tolerances")
    return {
        "rows_compared": compared,
        "max_selected_token_logp_abs": max_logp,
        "max_preference_D_abs": max_d,
        "generation_and_stop_exact": True,
        "token_logp_max_abs_allowed": TOKEN_LOGP_REPLAY_MAX_ABS,
        "preference_D_max_abs_allowed": PREFERENCE_REPLAY_MAX_ABS,
    }


def _eligibility(score: Mapping[str, Any], selection: Mapping[str, Any]) -> dict[str, list[str]]:
    if score.get("quality_certified") is not False or score.get("promotion_allowed") is not False:
        raise ProbeContractError("historical score carries a certification or promotion claim")
    cases = score.get("cases")
    expected = {str(case["id"]) for case in _cases(selection)}
    if not isinstance(cases, list) or {item.get("case_id") for item in cases if isinstance(item, Mapping)} != expected:
        raise ProbeContractError("historical score case inventory changed")
    result: dict[str, list[str]] = {}
    for item in cases:
        if not isinstance(item, Mapping) or not isinstance(item.get("exclusions"), list) or any(not isinstance(x, str) for x in item["exclusions"]):
            raise ProbeContractError("historical score exclusions invalid")
        result[str(item["case_id"])] = list(item["exclusions"])
    return result


def _ci(values: Sequence[float]) -> dict[str, float]:
    if not values:
        raise ProbeContractError("bootstrap requires eligible values")
    rng = random.Random(BOOTSTRAP_SEED)
    draws = []
    for _ in range(BOOTSTRAP_DRAWS):
        sample = [values[rng.randrange(len(values))] for _ in values]
        draws.append(statistics.median(sample))
    draws.sort()
    low = draws[int(0.025 * (len(draws) - 1))]
    high = draws[int(0.975 * (len(draws) - 1))]
    return {"median": statistics.median(values), "ci95_low": low, "ci95_high": high}


def _classification(k: Mapping[str, float], v: Mapping[str, float], dominance: Mapping[str, float], gap: Mapping[str, float]) -> str:
    if k["ci95_low"] > 0 and dominance["ci95_low"] > 0:
        return "key-dominant"
    if v["ci95_low"] > 0 and dominance["ci95_high"] < 0:
        return "value-dominant"
    if k["ci95_low"] > 0 and v["ci95_low"] > 0 and dominance["ci95_low"] <= 0 <= dominance["ci95_high"]:
        return "both-contribute"
    if gap["ci95_low"] > 0 and k["ci95_high"] <= 0 and v["ci95_high"] <= 0:
        return "coupled-or-neither-single-component-rescues"
    return "ambiguous"


def score_probe(
    rows: Sequence[Mapping[str, Any]],
    historical_rows: Sequence[Mapping[str, Any]],
    selection: Mapping[str, Any],
    tokenization: Mapping[str, Any],
    historical_score: Mapping[str, Any],
) -> dict[str, Any]:
    current = _validate_current(rows, selection, tokenization)
    historical = _validate_historical(historical_rows, selection, tokenization)
    selected = select_fixed_case_ids(selection)
    runtime = tokenization.get("runtime")
    if not isinstance(runtime, Mapping):
        raise ProbeContractError("tokenization runtime record missing")
    _validate_runtime_replay_binding(current, historical, selected, runtime)
    replay = _validate_replay(current, historical, selected)
    exclusions = _eligibility(historical_score, selection)
    per_case = []
    eligible = []
    for case_id in selected:
        category = str(current[(case_id, "mapped", "original")]["category"])
        by_variant: dict[str, Any] = {}
        aggregates: dict[str, list[float]] = defaultdict(list)
        for variant in VARIANTS:
            sign = 1.0 if variant == "original" else -1.0
            p = {arm: sign * _preference(current[(case_id, arm, variant)]) for arm in ARMS}
            metrics = {
                "P": p,
                "K_gain": p["oracle_native_k_mapped_v"] - p["mapped"],
                "V_gain": p["oracle_mapped_k_native_v"] - p["mapped"],
                "native_mapped_gap": p["split_native"] - p["mapped"],
                "interaction": p["split_native"] - p["oracle_native_k_mapped_v"] - p["oracle_mapped_k_native_v"] + p["mapped"],
            }
            by_variant[variant] = metrics
            for name in ("K_gain", "V_gain", "native_mapped_gap", "interaction"):
                aggregates[name].append(metrics[name])
        summary = {name: statistics.fmean(values) for name, values in aggregates.items()}
        summary["K_minus_V"] = summary["K_gain"] - summary["V_gain"]
        item = {
            "case_id": case_id,
            "category": category,
            "historical_exclusions": exclusions[case_id],
            "eligible": not exclusions[case_id],
            "variants": by_variant,
            "case_mean": summary,
        }
        per_case.append(item)
        if item["eligible"]:
            eligible.append(item)
    if not eligible:
        raise ProbeContractError("fixed subset contains no historically eligible cases")
    vectors = {
        name: [float(item["case_mean"][name]) for item in eligible]
        for name in ("K_gain", "V_gain", "K_minus_V", "native_mapped_gap", "interaction")
    }
    intervals = {name: _ci(values) for name, values in vectors.items()}
    classification = _classification(
        intervals["K_gain"], intervals["V_gain"], intervals["K_minus_V"], intervals["native_mapped_gap"]
    )
    categories: dict[str, Any] = {}
    for category in CATEGORIES:
        items = [item for item in per_case if item["category"] == category]
        active = [item for item in items if item["eligible"]]
        categories[category] = {
            "selected": len(items),
            "eligible": len(active),
            "descriptive_case_mean_medians": {
                name: (statistics.median(float(item["case_mean"][name]) for item in active) if active else None)
                for name in vectors
            },
        }
    generation = {}
    for arm in ARMS:
        arm_rows = [current[(case_id, arm, variant)] for case_id in selected for variant in VARIANTS]
        generation[arm] = {
            "rows": len(arm_rows),
            "exact": sum(bool(row["generation"]["recorded_exact"]) for row in arm_rows),
            "accepted_eos": sum(bool(row["generation"]["recorded_eos"]) for row in arm_rows),
            "exact_and_eos": sum(bool(row["generation"]["recorded_exact"] and row["generation"]["recorded_eos"]) for row in arm_rows),
        }
    return {
        "schema": SCHEMA,
        "quality_certified": False,
        "promotion_allowed": False,
        "training_allowed": False,
        "diagnostic_only": True,
        "posthoc_subset_from_completed_experiment": True,
        "selection_rule": "first two lexicographically sorted case IDs per category",
        "selected_case_ids": list(selected),
        "inventory": {"cases": 8, "variants": 2, "arms": 5, "rows": 80, "physical_measurements": 240, "native_captures": 16},
        "baseline_replay": replay,
        "eligible_cases": len(eligible),
        "excluded_cases": len(per_case) - len(eligible),
        "bootstrap": {"unit": "case with both variants retained", "seed": BOOTSTRAP_SEED, "draws": BOOTSTRAP_DRAWS, "intervals": intervals},
        "classification": classification,
        "classification_is_descriptive": True,
        "generation": generation,
        "categories": categories,
        "cases": per_case,
        "interpretation_limits": [
            "The fixed subset was specified after the completed 32-case experiment and is not an independent test.",
            "Oracle hybrids use target-native cache components and are not source-only or deployable arms.",
            "K/V hybrids are out-of-distribution interventions; interaction can prevent either isolated component from rescuing behavior.",
            "Two cases per category are insufficient for category-level inference.",
            "This diagnostic does not certify quality, promotion, or a training objective.",
        ],
    }


def _read_jsonl(path: Path) -> list[Mapping[str, Any]]:
    rows = []
    with path.open() as stream:
        for line_number, line in enumerate(stream, 1):
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ProbeContractError(f"invalid JSONL at {path}:{line_number}") from exc
            if not isinstance(value, Mapping):
                raise ProbeContractError(f"JSONL row at {path}:{line_number} is not an object")
            rows.append(value)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=Path, required=True)
    parser.add_argument("--historical-rows", type=Path, required=True)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--tokenization", type=Path, required=True)
    parser.add_argument("--historical-score", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = score_probe(
        _read_jsonl(args.rows),
        _read_jsonl(args.historical_rows),
        json.loads(args.selection.read_text()),
        json.loads(args.tokenization.read_text()),
        json.loads(args.historical_score.read_text()),
    )
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
