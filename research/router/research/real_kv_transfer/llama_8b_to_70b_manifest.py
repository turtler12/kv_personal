"""Build the final Llama 8B-to-70B acceptance manifest from paired artifacts.

This compiler is deliberately fail-closed: malformed, incomplete, truncated,
unpaired, unhashed, or native-prefill-contaminated benchmark artifacts raise an
error instead of being summarized as admissible evidence.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import statistics
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .artifacts import sha256_file, write_json_atomic
from .helmet_longqa import (
    CONTEXT_WINDOW as HELMET_CONTEXT_WINDOW,
    DATASET_ID as HELMET_DATASET_ID,
    DATASET_REVISION as INFINITEBENCH_REVISION,
    DATASET_SPLIT as HELMET_DATASET_SPLIT,
    FREEZE_SCHEMA as HELMET_FREEZE_SCHEMA,
    GENERATION_MAX_TOKENS as HELMET_MAX_NEW_TOKENS,
    HELMET_REVISION,
    REPORT_SCHEMA as HELMET_REPORT_SCHEMA,
    SEED as HELMET_SEED,
    SHOTS as HELMET_SHOTS,
    UPSTREAM_CASE_COUNT as EXPECTED_HELMET_CASE_COUNT,
    score_target_artifact,
    validate_cases as validate_helmet_cases,
)
from .llama_8b_to_70b_acceptance import MANIFEST_SCHEMA, MANIFEST_SCHEMA_V2
from .llama_8b_to_70b_saliency_longbench_v2 import (
    SCHEMA_VERSION as LONGBENCH_SCHEMA,
)
from .llama_8b_to_70b_saliency_repair import SCHEMA_VERSION as RULER_SCHEMA
from .llama_8b_to_70b_saliency_controls import (
    SCHEMA_VERSION as CONTROLS_SCHEMA,
    controls_passed as controls_report_passed,
    score_control_rows,
)
from .functional_benchmark_runner import token_ids_sha256
from .longbench_v2 import stable_json_sha256
from .ruler_recall import _score as score_ruler_response

NATIVE_VARIANT = "target_native"
CANDIDATE_VARIANT = "saliency_repaired_kv"
CACHE_MODES = frozenset({"mapped_repair", "sparse_exact"})
CHOICE_ORDER = ("A", "B", "C", "D")
CHOICES = frozenset(CHOICE_ORDER)
EXPECTED_RULER_CASE_COUNT = 80
EXPECTED_RULER_V2_MAX_NEW_TOKENS = 256
EXPECTED_LONGBENCH_CASE_COUNT = 60
BOOTSTRAP_SEED = 20260923
BOOTSTRAP_RESAMPLES = 10_000
FORBIDDEN_CANDIDATE_PHASES = frozenset(
    {
        "native_target_prefill",
        "target_full_document_prefill",
        "target_full_prefix_prefill",
        "target_prefix_prefill",
        "target_prompt_prefill",
    }
)


def _mapping(value: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be an object")
    return value


def _list(value: Any, label: str) -> list[Any]:
    if not isinstance(value, list):
        raise ValueError(f"{label} must be a list")
    return value


def _positive_number(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a positive finite number")
    number = float(value)
    if not math.isfinite(number) or number <= 0.0:
        raise ValueError(f"{label} must be a positive finite number")
    return number


def _nonnegative_int(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{label} must be a non-negative integer")
    return value


def _positive_int(value: Any, label: str) -> int:
    result = _nonnegative_int(value, label)
    if result == 0:
        raise ValueError(f"{label} must be positive")
    return result


def _sha256(value: Any, label: str) -> str:
    if not isinstance(value, str) or len(value) != 64:
        raise ValueError(f"{label} must be a SHA-256 hex digest")
    try:
        int(value, 16)
    except ValueError as exc:
        raise ValueError(f"{label} must be a SHA-256 hex digest") from exc
    return value.lower()


def _retention(candidate: float, native: float) -> float:
    if native == 0.0:
        # A zero baseline provides no positive denominator. Treat an equal or
        # better non-negative candidate as full retention instead of turning an
        # improvement over zero into an artificial quality failure.
        return 1.0 if candidate >= native else 0.0
    return candidate / native


def paired_bootstrap_retention_interval(
    candidate: Sequence[float],
    native: Sequence[float],
    *,
    seed: int = BOOTSTRAP_SEED,
    n_resamples: int = BOOTSTRAP_RESAMPLES,
) -> list[float]:
    """Return a deterministic paired percentile CI for aggregate retention."""

    if len(candidate) != len(native) or not candidate:
        raise ValueError("bootstrap inputs must contain the same non-zero pair count")
    if n_resamples <= 0:
        raise ValueError("n_resamples must be positive")
    pairs = [(float(left), float(right)) for left, right in zip(candidate, native)]
    if any(not math.isfinite(value) for pair in pairs for value in pair):
        raise ValueError("bootstrap inputs must be finite")
    rng = random.Random(seed)
    size = len(pairs)
    draws: list[float] = []
    for _ in range(n_resamples):
        sampled = [pairs[rng.randrange(size)] for _ in range(size)]
        candidate_mean = sum(pair[0] for pair in sampled) / size
        native_mean = sum(pair[1] for pair in sampled) / size
        draws.append(_retention(candidate_mean, native_mean))
    draws.sort()
    return [
        draws[math.floor(0.025 * (n_resamples - 1))],
        draws[math.ceil(0.975 * (n_resamples - 1))],
    ]


def _load_artifact(path: Path, label: str) -> Mapping[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read {label} artifact: {exc}") from exc
    return _mapping(payload, f"{label} artifact")


def _verify_file_sha(path: Path, expected: str, label: str) -> str:
    pinned = _sha256(expected, f"expected {label} SHA-256")
    actual = sha256_file(path)
    if actual != pinned:
        raise ValueError(f"{label} SHA-256 differs from the pinned identity")
    return actual


def _frozen_cases(
    path: Path, *, expected_sha256: str, expected_count: int, label: str
) -> tuple[list[Mapping[str, Any]], str]:
    actual_sha = _verify_file_sha(path, expected_sha256, f"{label} frozen cases")
    cases: list[Mapping[str, Any]] = []
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise ValueError(f"cannot read {label} frozen cases: {exc}") from exc
    for line_number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            case = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"{label} frozen cases line {line_number} is invalid JSON"
            ) from exc
        item = _mapping(case, f"{label} frozen cases line {line_number}")
        case_id = item.get("id")
        if not isinstance(case_id, str) or not case_id:
            raise ValueError(f"{label} frozen case IDs must be non-empty strings")
        cases.append(item)
    case_ids = [str(case["id"]) for case in cases]
    if len(case_ids) != expected_count or len(set(case_ids)) != expected_count:
        raise ValueError(
            f"{label} frozen cases must contain exactly {expected_count} unique cases"
        )
    return cases, actual_sha


def _paired_rows(
    artifact: Mapping[str, Any],
    *,
    label: str,
    schema: str,
    expected_case_ids: Sequence[str],
) -> list[tuple[Mapping[str, Any], Mapping[str, Any]]]:
    if artifact.get("schema_version") != schema:
        raise ValueError(f"{label} artifact schema must be {schema}")
    if artifact.get("complete") is not True:
        raise ValueError(f"{label} artifact is not complete")
    count = _positive_int(artifact.get("case_count"), f"{label}.case_count")
    case_ids_raw = _list(artifact.get("case_ids"), f"{label}.case_ids")
    if (
        len(case_ids_raw) != count
        or any(not isinstance(case_id, str) or not case_id for case_id in case_ids_raw)
        or len(set(case_ids_raw)) != count
    ):
        raise ValueError(f"{label} case IDs must be unique and match case_count")
    if case_ids_raw != list(expected_case_ids):
        raise ValueError(f"{label} case IDs differ from the pinned frozen cases")
    rows = _list(artifact.get("rows"), f"{label}.rows")
    indexed: dict[tuple[str, str], Mapping[str, Any]] = {}
    for index, raw in enumerate(rows):
        row = _mapping(raw, f"{label}.rows[{index}]")
        case_id = row.get("case_id")
        variant = row.get("variant")
        if case_id not in case_ids_raw or variant not in {
            NATIVE_VARIANT,
            CANDIDATE_VARIANT,
        }:
            raise ValueError(f"{label} contains an unexpected result row")
        key = (str(case_id), str(variant))
        if key in indexed:
            raise ValueError(f"{label} contains duplicate row {key[0]}/{key[1]}")
        indexed[key] = row
    expected = {
        (str(case_id), variant)
        for case_id in case_ids_raw
        for variant in (NATIVE_VARIANT, CANDIDATE_VARIANT)
    }
    if set(indexed) != expected:
        missing = sorted(expected - set(indexed))
        raise ValueError(f"{label} paired rows are incomplete: {missing[:3]}")
    return [
        (
            indexed[(str(case_id), NATIVE_VARIANT)],
            indexed[(str(case_id), CANDIDATE_VARIANT)],
        )
        for case_id in case_ids_raw
    ]


def _validate_mapper(artifact: Mapping[str, Any], label: str) -> str | None:
    raw = artifact.get("mapper")
    if raw is None:
        return None
    mapper = _mapping(raw, f"{label}.mapper")
    sha = mapper.get("sha256")
    if sha is None:
        return None
    return _sha256(sha, f"{label}.mapper.sha256")


def _artifact_cache_mode(artifact: Mapping[str, Any], label: str) -> str:
    config = _mapping(artifact.get("repair_config"), f"{label}.repair_config")
    cache_mode = config.get("cache_mode")
    if cache_mode not in CACHE_MODES:
        raise ValueError(
            f"{label}.repair_config.cache_mode must be one of {sorted(CACHE_MODES)}"
        )
    return str(cache_mode)


def _validate_phases(
    row: Mapping[str, Any],
    label: str,
    *,
    expected_phase_sets: Sequence[frozenset[str]],
) -> None:
    phases = _mapping(row.get("phase_timings_ms"), f"{label}.phase_timings_ms")
    if not phases:
        raise ValueError(f"{label}.phase_timings_ms must not be empty")
    forbidden = sorted(FORBIDDEN_CANDIDATE_PHASES.intersection(phases))
    if ".candidate" in label and forbidden:
        raise ValueError(f"{label} performs forbidden native full prefill: {forbidden}")
    if frozenset(phases) not in expected_phase_sets:
        raise ValueError(f"{label} phase set is not an expected pre-first-token path")
    phase_total = 0.0
    for name, value in phases.items():
        if (
            not isinstance(name, str)
            or isinstance(value, bool)
            or not isinstance(value, (int, float))
        ):
            raise ValueError(f"{label} phase timings must be finite numbers")
        if not math.isfinite(float(value)) or float(value) < 0.0:
            raise ValueError(f"{label} phase timings must be finite and non-negative")
        phase_total += float(value)
    ttft = _positive_number(row.get("ttft_ms"), f"{label}.ttft_ms")
    if ttft + 1e-6 < phase_total:
        raise ValueError(f"{label}.ttft_ms must cover all pre-first-token phases")


def _expected_phase_sets(
    *, benchmark: str, variant: str, cache_mode: str
) -> tuple[frozenset[str], ...]:
    if benchmark == "ruler":
        if variant == NATIVE_VARIANT:
            return (
                frozenset({"target_prefix_prefill", "target_query_and_first_token"}),
            )
        common = {
            "source_full_prefix_prefill",
            "source_query_attention_scoring",
            "saliency_selection_and_materialization",
            "selected_target_native_prefill",
            "target_query_and_first_token",
        }
    else:
        if variant == NATIVE_VARIANT:
            return (
                frozenset(
                    {
                        "target_full_document_prefill",
                        "target_identical_query_and_choice_logits",
                    }
                ),
            )
        common = {
            "source_full_document_prefill",
            "source_query_attention_scoring",
            "saliency_selection_and_materialization",
            "selected_target_native_prefill",
            "target_identical_query_and_choice_logits",
        }
    if cache_mode == "mapped_repair":
        common.update(
            {
                "content_rope_strip",
                "mapping_and_shard_transfer",
                "scatter_exact_kv",
                "release_repair_workspace",
            }
        )
    return (frozenset(common),)


def _paired_ttft_ratio(
    native: Mapping[str, Any], candidate: Mapping[str, Any], label: str
) -> float:
    native_ttft = _positive_number(native.get("ttft_ms"), f"{label}.native.ttft_ms")
    candidate_ttft = _positive_number(
        candidate.get("ttft_ms"), f"{label}.candidate.ttft_ms"
    )
    return candidate_ttft / native_ttft


def _validate_selected_positions(
    row: Mapping[str, Any],
    *,
    token_count: int,
    expected_selected_count: int,
    cache_mode: str,
    label: str,
) -> list[int]:
    raw = _list(
        row.get("selected_token_positions"), f"{label}.selected_token_positions"
    )
    if any(isinstance(value, bool) or not isinstance(value, int) for value in raw):
        raise ValueError(f"{label} selected positions must be integers")
    positions = [int(value) for value in raw]
    if (
        len(positions) != expected_selected_count
        or not positions
        or any(right <= left for left, right in zip(positions, positions[1:]))
        or positions[0] < 0
        or positions[-1] >= token_count
    ):
        raise ValueError(
            f"{label} selected positions must be ordered, unique, in range, and count-matched"
        )
    if token_ids_sha256(positions) != _sha256(
        row.get("selected_position_sha256"), f"{label}.selected_position_sha256"
    ):
        raise ValueError(f"{label} selected position hash differs from raw positions")
    selected_count_field = (
        "selected_token_count"
        if "ruler." in label
        else "post_halo_selected_token_count"
    )
    selected_count = _positive_int(
        row.get(selected_count_field), f"{label}.{selected_count_field}"
    )
    if selected_count != expected_selected_count:
        raise ValueError(f"{label} selected token count differs from repair count")
    cache_count_field = (
        "candidate_cache_token_count_before_query"
        if "ruler." in label
        else "candidate_cache_token_count"
    )
    cache_count = _positive_int(
        row.get(cache_count_field), f"{label}.{cache_count_field}"
    )
    expected_cache_count = (
        token_count if cache_mode == "mapped_repair" else expected_selected_count
    )
    if cache_count != expected_cache_count:
        raise ValueError(f"{label} cache count differs from selected/cache mode")
    return positions


def _slice_rows(
    pairs: Sequence[Mapping[str, Any]], group_fields: Sequence[str]
) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[Mapping[str, Any]]] = defaultdict(list)
    for pair in pairs:
        for field in group_fields:
            grouped[(field, str(pair[field]))].append(pair)
    output: list[dict[str, Any]] = []
    for (field, value), rows in sorted(grouped.items()):
        candidate = sum(float(row["candidate_score"]) for row in rows) / len(rows)
        native = sum(float(row["native_score"]) for row in rows) / len(rows)
        output.append(
            {
                "name": f"{field}:{value}",
                "quality_retention": _retention(candidate, native),
                "native_score": native,
                "candidate_score": candidate,
                "sample_count": len(rows),
            }
        )
    return output


def _expected_slice_counts(
    pairs: Sequence[Mapping[str, Any]], group_fields: Sequence[str]
) -> dict[str, int]:
    counts: dict[str, int] = defaultdict(int)
    for pair in pairs:
        for field in group_fields:
            counts[f"{field}:{pair[field]}"] += 1
    return dict(sorted(counts.items()))


def _ruler_evidence(
    artifact: Mapping[str, Any],
    paired_rows: Sequence[tuple[Mapping[str, Any], Mapping[str, Any]]],
    frozen_cases: Sequence[Mapping[str, Any]],
    *,
    expected_max_new_tokens: int | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[int, list[float]]]:
    cases_by_id = {str(case["id"]): case for case in frozen_cases}
    report = _mapping(artifact.get("report"), "ruler.report")
    scored_rows = _list(report.get("per_example"), "ruler.report.per_example")
    scored: dict[tuple[str, str], Mapping[str, Any]] = {}
    for index, raw in enumerate(scored_rows):
        row = _mapping(raw, f"ruler.report.per_example[{index}]")
        key = (str(row.get("case_id")), str(row.get("variant")))
        if key in scored:
            raise ValueError(f"ruler report contains duplicate row {key[0]}/{key[1]}")
        scored[key] = row

    mapper_sha = _validate_mapper(artifact, "ruler")
    cache_mode = _artifact_cache_mode(artifact, "ruler")
    if cache_mode == "mapped_repair" and mapper_sha is None:
        raise ValueError("ruler mapped repair requires a mapper hash")
    repair_config = _mapping(artifact.get("repair_config"), "ruler.repair_config")
    max_new_tokens = _positive_int(
        repair_config.get("max_new_tokens"), "ruler.repair_config.max_new_tokens"
    )
    if (
        expected_max_new_tokens is not None
        and max_new_tokens != expected_max_new_tokens
    ):
        raise ValueError("ruler generation cap differs from the frozen v2 protocol")
    quality_pairs: list[dict[str, Any]] = []
    ttft: dict[int, list[float]] = defaultdict(list)
    truncated_counts = {NATIVE_VARIANT: 0, CANDIDATE_VARIANT: 0}
    f1_values: dict[str, list[float]] = defaultdict(list)
    exact_values: dict[str, list[float]] = defaultdict(list)
    for native, candidate in paired_rows:
        case_id = str(native["case_id"])
        if str(candidate["case_id"]) != case_id:
            raise ValueError("ruler pair IDs differ")
        for field in ("prefix_token_sha256", "query_token_sha256"):
            native_hash = _sha256(native.get(field), f"ruler.{case_id}.native.{field}")
            candidate_hash = _sha256(
                candidate.get(field), f"ruler.{case_id}.candidate.{field}"
            )
            if native_hash != candidate_hash:
                raise ValueError(f"ruler {case_id} paired {field} values differ")
        _sha256(
            candidate.get("selected_position_sha256"),
            f"ruler.{case_id}.candidate.selected_position_sha256",
        )
        _sha256(
            candidate.get("selected_token_sha256"),
            f"ruler.{case_id}.candidate.selected_token_sha256",
        )
        for variant, row in (
            (NATIVE_VARIANT, native),
            (CANDIDATE_VARIANT, candidate),
        ):
            token_ids = row.get("continuation_token_ids")
            if (
                not isinstance(token_ids, list)
                or not token_ids
                or any(
                    isinstance(token_id, bool) or not isinstance(token_id, int)
                    for token_id in token_ids
                )
                or len(token_ids) > max_new_tokens
            ):
                raise ValueError(
                    f"ruler {case_id}/{variant} continuation tokens violate the cap"
                )
            if row.get("first_token_id") != token_ids[0]:
                raise ValueError(
                    f"ruler {case_id}/{variant} first token differs from continuation"
                )
            truncated = row.get("generation_truncated")
            if not isinstance(truncated, bool) or truncated is not (
                len(token_ids) == max_new_tokens
            ):
                raise ValueError(
                    f"ruler {case_id}/{variant} generation cap flag is inconsistent"
                )
            truncated_counts[variant] += int(truncated)
        prefix_count = _positive_int(
            candidate.get("prefix_token_count"),
            f"ruler.{case_id}.candidate.prefix_token_count",
        )
        if candidate.get("cache_mode") != cache_mode:
            raise ValueError(
                f"ruler {case_id} candidate cache mode differs from artifact"
            )
        mapped_count = _nonnegative_int(
            candidate.get("mapped_prefix_token_count"),
            f"ruler.{case_id}.candidate.mapped_prefix_token_count",
        )
        exact_prefill_count = _positive_int(
            candidate.get("exact_target_prefill_tokens"),
            f"ruler.{case_id}.candidate.exact_target_prefill_tokens",
        )
        repair_count = _positive_int(
            candidate.get("exact_target_repair_tokens"),
            f"ruler.{case_id}.candidate.exact_target_repair_tokens",
        )
        candidate_cache_count = _positive_int(
            candidate.get("candidate_cache_token_count_before_query"),
            f"ruler.{case_id}.candidate.candidate_cache_token_count_before_query",
        )
        if exact_prefill_count != repair_count:
            raise ValueError(f"ruler {case_id} exact prefill and repair counts differ")
        if repair_count >= prefix_count:
            raise ValueError(
                f"ruler {case_id} exact target prefill must be less than the full prompt"
            )
        if cache_mode == "mapped_repair":
            if (
                mapped_count <= 0
                or mapped_count > prefix_count
                or candidate_cache_count != prefix_count
            ):
                raise ValueError(
                    f"ruler {case_id} mapped repair must map prompt tokens"
                )
        elif mapped_count != 0 or candidate_cache_count >= prefix_count:
            raise ValueError(
                f"ruler {case_id} sparse exact cache must be positive and partial"
            )
        _validate_selected_positions(
            candidate,
            token_count=prefix_count,
            expected_selected_count=repair_count,
            cache_mode=cache_mode,
            label=f"ruler.{case_id}.candidate",
        )
        _validate_phases(
            native,
            f"ruler.{case_id}.native",
            expected_phase_sets=_expected_phase_sets(
                benchmark="ruler", variant=NATIVE_VARIANT, cache_mode=cache_mode
            ),
        )
        _validate_phases(
            candidate,
            f"ruler.{case_id}.candidate",
            expected_phase_sets=_expected_phase_sets(
                benchmark="ruler", variant=CANDIDATE_VARIANT, cache_mode=cache_mode
            ),
        )
        length = _positive_int(
            candidate.get("context_length"), f"ruler.{case_id}.context_length"
        )
        if native.get("context_length") != length or native.get(
            "task"
        ) != candidate.get("task"):
            raise ValueError(f"ruler {case_id} paired metadata differs")
        native_scored = scored.get((case_id, NATIVE_VARIANT))
        candidate_scored = scored.get((case_id, CANDIDATE_VARIANT))
        if native_scored is None or candidate_scored is None:
            raise ValueError(f"ruler report is missing paired scores for {case_id}")
        case = cases_by_id[case_id]
        scores: dict[str, float] = {}
        for variant, row, stored in (
            (NATIVE_VARIANT, native, native_scored),
            (CANDIDATE_VARIANT, candidate, candidate_scored),
        ):
            response = row.get("response")
            if not isinstance(response, str):
                raise ValueError(f"ruler.{case_id}.{variant}.response must be a string")
            recomputed = score_ruler_response(case["expected_answer_atoms"], response)
            normalized = _unit_interval(
                float(recomputed["official_ruler_containment_score"]) / 100.0,
                f"ruler.{case_id}.{variant}.recomputed_containment",
            )
            stored_normalized = _unit_interval(
                _positive_or_zero(
                    stored.get("official_ruler_containment_score"),
                    f"ruler.{case_id}.{variant}.stored_containment",
                )
                / 100.0,
                f"ruler.{case_id}.{variant}.stored_containment_normalized",
            )
            if not math.isclose(normalized, stored_normalized, abs_tol=1e-12):
                raise ValueError(
                    f"ruler {case_id} containment differs from raw response"
                )
            recomputed_f1 = _unit_interval(
                recomputed["f1"], f"ruler.{case_id}.{variant}.recomputed_f1"
            )
            stored_f1 = _unit_interval(
                stored.get("f1"), f"ruler.{case_id}.{variant}.stored_f1"
            )
            recomputed_exact = recomputed["exact_set_match"]
            stored_exact = stored.get("exact_set_match")
            if not math.isclose(recomputed_f1, stored_f1, abs_tol=1e-12):
                raise ValueError(f"ruler {case_id} F1 differs from raw response")
            if (
                not isinstance(stored_exact, bool)
                or stored_exact is not recomputed_exact
            ):
                raise ValueError(
                    f"ruler {case_id} exact-set score differs from raw response"
                )
            scores[variant] = normalized
            f1_values[variant].append(recomputed_f1)
            exact_values[variant].append(float(recomputed_exact))
        native_score = scores[NATIVE_VARIANT]
        candidate_score = scores[CANDIDATE_VARIANT]
        quality_pairs.append(
            {
                "case_id": case_id,
                "task": str(candidate["task"]),
                "context_length": length,
                "native_score": native_score,
                "candidate_score": candidate_score,
            }
        )
        ttft[length].append(_paired_ttft_ratio(native, candidate, f"ruler.{case_id}"))

    if len(scored) != len(paired_rows) * 2:
        raise ValueError("ruler report score rows do not exactly match result pairs")
    native_values = [float(pair["native_score"]) for pair in quality_pairs]
    candidate_values = [float(pair["candidate_score"]) for pair in quality_pairs]
    native_score = statistics.fmean(native_values)
    candidate_score = statistics.fmean(candidate_values)
    return (
        {
            "native_score": native_score,
            "candidate_score": candidate_score,
            "sample_count": len(quality_pairs),
            "quality_retention": _retention(candidate_score, native_score),
            "paired_ci_95": paired_bootstrap_retention_interval(
                candidate_values, native_values
            ),
            "critical_slices": _slice_rows(quality_pairs, ("task", "context_length")),
            "mapper_sha256": mapper_sha,
            "candidate_cache_mode": cache_mode,
            "generation_cap": {
                "max_new_tokens": max_new_tokens,
                "truncated_count_by_variant": truncated_counts,
            },
            "auxiliary_macro_f1": {
                "native_score": statistics.fmean(f1_values[NATIVE_VARIANT]),
                "candidate_score": statistics.fmean(f1_values[CANDIDATE_VARIANT]),
                "quality_retention": _retention(
                    statistics.fmean(f1_values[CANDIDATE_VARIANT]),
                    statistics.fmean(f1_values[NATIVE_VARIANT]),
                ),
            },
            "auxiliary_exact_set_match": {
                "native_score": statistics.fmean(exact_values[NATIVE_VARIANT]),
                "candidate_score": statistics.fmean(exact_values[CANDIDATE_VARIANT]),
            },
            "expected_slice_counts": _expected_slice_counts(
                quality_pairs, ("task", "context_length")
            ),
        },
        quality_pairs,
        ttft,
    )


def _positive_or_zero(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be finite and non-negative")
    result = float(value)
    if not math.isfinite(result) or result < 0.0:
        raise ValueError(f"{label} must be finite and non-negative")
    return result


def _unit_interval(value: Any, label: str) -> float:
    result = _positive_or_zero(value, label)
    if result > 1.0:
        raise ValueError(f"{label} must be finite and in [0, 1]")
    return result


def _choice_scores(
    value: Any, label: str, *, required: bool
) -> Mapping[str, float] | None:
    if value is None:
        if required:
            raise ValueError(
                f"{label} is required when source logit weight is positive"
            )
        return None
    scores = _mapping(value, label)
    if set(scores) != CHOICES:
        raise ValueError(f"{label} must contain exactly choices A-D")
    normalized: dict[str, float] = {}
    for choice, raw in scores.items():
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            raise ValueError(f"{label} values must be finite numbers")
        number = float(raw)
        if not math.isfinite(number):
            raise ValueError(f"{label} values must be finite numbers")
        normalized[str(choice)] = number
    return normalized


def _normalized_choice_logprobs(
    scores: Mapping[str, float], label: str
) -> dict[str, float]:
    maximum = max(scores.values())
    log_normalizer = maximum + math.log(
        sum(math.exp(scores[choice] - maximum) for choice in CHOICE_ORDER)
    )
    result = {choice: scores[choice] - log_normalizer for choice in CHOICE_ORDER}
    if any(not math.isfinite(value) for value in result.values()):
        raise ValueError(f"{label} normalized log probabilities must be finite")
    return result


def _recomputed_prediction(
    *,
    target_logits: Mapping[str, float],
    source_logits: Mapping[str, float] | None,
    source_weight: float,
    label: str,
) -> tuple[str, dict[str, float]]:
    target = _normalized_choice_logprobs(target_logits, f"{label}.target")
    if source_weight > 0.0:
        if source_logits is None:
            raise ValueError(f"{label}.source logits are required")
        source = _normalized_choice_logprobs(source_logits, f"{label}.source")
        blended = {
            choice: (1.0 - source_weight) * target[choice]
            + source_weight * source[choice]
            for choice in CHOICE_ORDER
        }
    else:
        blended = target
    prediction = max(CHOICE_ORDER, key=blended.__getitem__)
    return prediction, blended


def _validate_derived_choice_evidence(
    row: Mapping[str, Any],
    *,
    label: str,
    source_weight: float,
    require_source: bool,
) -> bool:
    expected = row.get("expected_answer")
    if expected not in CHOICES:
        raise ValueError(f"{label}.expected_answer must be one of A-D")
    target_logits = _choice_scores(
        row.get("choice_logits"), f"{label}.choice_logits", required=True
    )
    assert target_logits is not None
    source_logits = _choice_scores(
        row.get("source_choice_logits"),
        f"{label}.source_choice_logits",
        required=require_source,
    )
    prediction, recomputed_scores = _recomputed_prediction(
        target_logits=target_logits,
        source_logits=source_logits,
        source_weight=source_weight,
        label=label,
    )
    stored_scores = _choice_scores(
        row.get("blended_choice_logprobs"),
        f"{label}.blended_choice_logprobs",
        required=require_source,
    )
    if stored_scores is not None and any(
        not math.isclose(
            stored_scores[choice],
            recomputed_scores[choice],
            rel_tol=0.0,
            abs_tol=1e-9,
        )
        for choice in CHOICE_ORDER
    ):
        raise ValueError(f"{label}.blended_choice_logprobs differ from raw logits")
    if row.get("prediction") != prediction:
        raise ValueError(f"{label}.prediction differs from recomputed logits")
    recomputed_correct = bool(prediction == expected)
    if row.get("correct") is not recomputed_correct:
        raise ValueError(f"{label}.correct differs from recomputed prediction")
    return recomputed_correct


def _cuda_peak_allocated_bytes(value: Any, label: str) -> dict[str, int]:
    peaks = _mapping(value, label)
    if not peaks:
        raise ValueError(f"{label} must contain at least one CUDA device")
    normalized: dict[str, int] = {}
    for device, raw in peaks.items():
        if not isinstance(device, str) or not device:
            raise ValueError(f"{label} device keys must be non-empty strings")
        normalized[device] = _nonnegative_int(raw, f"{label}.{device}")
    return normalized


def _memory_summary(
    values: Mapping[str, Mapping[str, Sequence[int]]],
) -> dict[str, dict[str, dict[str, int | float]]]:
    return {
        variant: {
            device: {
                "max_allocated_bytes": max(samples),
                "median_allocated_bytes": statistics.median(samples),
                "sample_count": len(samples),
            }
            for device, samples in sorted(devices.items())
        }
        for variant, devices in sorted(values.items())
    }


def _longbench_evidence(
    artifact: Mapping[str, Any],
    paired_rows: Sequence[tuple[Mapping[str, Any], Mapping[str, Any]]],
    frozen_cases: Sequence[Mapping[str, Any]],
    *,
    expected_case_count: int = EXPECTED_LONGBENCH_CASE_COUNT,
) -> tuple[
    dict[str, Any],
    list[dict[str, Any]],
    dict[int, list[float]],
    dict[str, list[float]],
]:
    cases_by_id = {str(case["id"]): case for case in frozen_cases}
    frozen_count = _positive_int(
        artifact.get("full_frozen_case_count"),
        "longbench.full_frozen_case_count",
    )
    if (
        frozen_count != expected_case_count
        or artifact.get("case_count") != frozen_count
    ):
        raise ValueError(
            "longbench final evidence must cover exactly "
            f"{expected_case_count} frozen cases"
        )
    _mapping(artifact.get("report"), "longbench.report")
    mapper_sha = _validate_mapper(artifact, "longbench")
    cache_mode = _artifact_cache_mode(artifact, "longbench")
    quality_pairs: list[dict[str, Any]] = []
    exact_ttft: dict[int, list[float]] = defaultdict(list)
    bucket_ttft: dict[str, list[float]] = defaultdict(list)
    candidate_mapper_hashes: set[str] = set()
    peak_allocated: dict[str, dict[str, list[int]]] = {
        NATIVE_VARIANT: defaultdict(list),
        CANDIDATE_VARIANT: defaultdict(list),
    }
    repair_config = _mapping(artifact.get("repair_config"), "longbench.repair_config")
    global_source_weight = _unit_interval(
        repair_config.get("source_logit_weight"),
        "longbench.repair_config.source_logit_weight",
    )
    raw_category_weights = repair_config.get("category_source_logit_weights")
    category_source_weights: dict[str, float] = {}
    if raw_category_weights is not None:
        category_weights = _mapping(
            raw_category_weights,
            "longbench.repair_config.category_source_logit_weights",
        )
        for raw_category, raw_weight in category_weights.items():
            if not isinstance(raw_category, str) or not raw_category:
                raise ValueError(
                    "longbench category source-logit keys must be non-empty strings"
                )
            category_source_weights[raw_category] = _unit_interval(
                raw_weight,
                f"longbench.repair_config.category_source_logit_weights.{raw_category}",
            )
    positive_source_weight_rows = 0
    for native, candidate in paired_rows:
        case_id = str(native["case_id"])
        if str(candidate["case_id"]) != case_id:
            raise ValueError("longbench pair IDs differ")
        frozen = cases_by_id[case_id]
        prompt = frozen.get("prefix")
        probe = frozen.get("probe")
        if not isinstance(prompt, str) or not isinstance(probe, str):
            raise ValueError(f"longbench frozen case {case_id} lacks prompt text")
        recomputed_prompt_hash = hashlib.sha256((prompt + probe).encode()).hexdigest()
        if recomputed_prompt_hash != _sha256(
            frozen.get("prompt_sha256"), f"longbench frozen {case_id}.prompt_sha256"
        ):
            raise ValueError(f"longbench frozen case {case_id} prompt hash differs")
        for field in ("document_token_sha256", "query_token_sha256"):
            native_hash = _sha256(
                native.get(field), f"longbench.{case_id}.native.{field}"
            )
            candidate_hash = _sha256(
                candidate.get(field), f"longbench.{case_id}.candidate.{field}"
            )
            if native_hash != candidate_hash:
                raise ValueError(f"longbench {case_id} paired {field} values differ")
        for field in ("selected_position_sha256", "selected_token_sha256"):
            _sha256(candidate.get(field), f"longbench.{case_id}.candidate.{field}")
        candidate_mapper = candidate.get("mapper_sha256")
        if candidate_mapper is not None:
            candidate_mapper = _sha256(
                candidate_mapper, f"longbench.{case_id}.candidate.mapper_sha256"
            )
            candidate_mapper_hashes.add(candidate_mapper)
            if mapper_sha is not None and candidate_mapper != mapper_sha:
                raise ValueError(f"longbench {case_id} mapper hash differs")
        if cache_mode == "mapped_repair" and (
            mapper_sha is None or candidate_mapper is None
        ):
            raise ValueError(
                f"longbench {case_id} mapped repair requires mapper hashes"
            )
        document_count = _positive_int(
            candidate.get("document_token_count"),
            f"longbench.{case_id}.candidate.document_token_count",
        )
        query_count = _positive_int(
            candidate.get("query_token_count"),
            f"longbench.{case_id}.candidate.query_token_count",
        )
        if (
            native.get("document_token_count") != document_count
            or native.get("query_token_count") != query_count
        ):
            raise ValueError(f"longbench {case_id} paired token counts differ")
        target_token_count = _positive_int(
            frozen.get("target_token_count"),
            f"longbench frozen {case_id}.target_token_count",
        )
        source_token_count = _positive_int(
            frozen.get("source_token_count"),
            f"longbench frozen {case_id}.source_token_count",
        )
        if (
            document_count + query_count != target_token_count
            or source_token_count != target_token_count
        ):
            raise ValueError(
                f"longbench {case_id} token counts differ from frozen case"
            )
        if candidate.get("cache_mode") != cache_mode:
            raise ValueError(
                f"longbench {case_id} candidate cache mode differs from artifact"
            )
        mapped_count = _nonnegative_int(
            candidate.get("mapped_document_token_count"),
            f"longbench.{case_id}.candidate.mapped_document_token_count",
        )
        repair_count = _positive_int(
            candidate.get("exact_target_repair_token_count"),
            f"longbench.{case_id}.candidate.exact_target_repair_token_count",
        )
        cache_count = _positive_int(
            candidate.get("candidate_cache_token_count"),
            f"longbench.{case_id}.candidate.candidate_cache_token_count",
        )
        if repair_count >= document_count:
            raise ValueError(
                f"longbench {case_id} exact target prefill must be less than the full prompt"
            )
        if cache_mode == "mapped_repair":
            if (
                mapped_count <= 0
                or mapped_count > document_count
                or cache_count != document_count
            ):
                raise ValueError(
                    f"longbench {case_id} mapped repair must map document tokens"
                )
        elif mapped_count != 0 or cache_count >= document_count:
            raise ValueError(
                f"longbench {case_id} sparse exact cache must be positive and partial"
            )
        category = candidate.get("category")
        bucket = candidate.get("length_bucket")
        if (
            not isinstance(category, str)
            or not category
            or not isinstance(bucket, str)
            or not bucket
            or native.get("category") != category
            or native.get("length_bucket") != bucket
        ):
            raise ValueError(f"longbench {case_id} paired slice metadata differs")
        if (
            native.get("expected_answer") != candidate.get("expected_answer")
            or candidate.get("expected_answer") != frozen.get("expected_answer")
            or category != frozen.get("category")
            or bucket != frozen.get("length_bucket")
        ):
            raise ValueError(f"longbench {case_id} paired expected answers differ")
        _validate_selected_positions(
            candidate,
            token_count=document_count,
            expected_selected_count=repair_count,
            cache_mode=cache_mode,
            label=f"longbench.{case_id}.candidate",
        )
        _validate_phases(
            native,
            f"longbench.{case_id}.native",
            expected_phase_sets=_expected_phase_sets(
                benchmark="longbench", variant=NATIVE_VARIANT, cache_mode=cache_mode
            ),
        )
        _validate_phases(
            candidate,
            f"longbench.{case_id}.candidate",
            expected_phase_sets=_expected_phase_sets(
                benchmark="longbench", variant=CANDIDATE_VARIANT, cache_mode=cache_mode
            ),
        )
        for variant, row in (
            (NATIVE_VARIANT, native),
            (CANDIDATE_VARIANT, candidate),
        ):
            row_peaks = _cuda_peak_allocated_bytes(
                row.get("peak_cuda_allocated_bytes"),
                f"longbench.{case_id}.{variant}.peak_cuda_allocated_bytes",
            )
            for device, allocated in row_peaks.items():
                peak_allocated[variant][device].append(allocated)

        effective_source_weight = _unit_interval(
            candidate.get("source_logit_weight"),
            f"longbench.{case_id}.candidate.source_logit_weight",
        )
        configured_source_weight = category_source_weights.get(
            category, global_source_weight
        )
        if not math.isclose(
            effective_source_weight,
            configured_source_weight,
            rel_tol=0.0,
            abs_tol=1e-12,
        ):
            raise ValueError(
                f"longbench {case_id} effective source logit weight differs from config"
            )
        source_weight_enabled = effective_source_weight > 0.0
        positive_source_weight_rows += int(source_weight_enabled)
        native_correct = _validate_derived_choice_evidence(
            native,
            label=f"longbench.{case_id}.native",
            source_weight=0.0,
            require_source=False,
        )
        candidate_correct = _validate_derived_choice_evidence(
            candidate,
            label=f"longbench.{case_id}.candidate",
            source_weight=effective_source_weight,
            require_source=source_weight_enabled,
        )
        quality_pairs.append(
            {
                "case_id": case_id,
                "category": category,
                "length_bucket": bucket,
                "native_score": float(native_correct),
                "candidate_score": float(candidate_correct),
            }
        )
        ratio = _paired_ttft_ratio(native, candidate, f"longbench.{case_id}")
        exact_ttft[document_count + query_count].append(ratio)
        bucket_ttft[bucket].append(ratio)

    if len(candidate_mapper_hashes) > 1:
        raise ValueError("longbench candidate rows use inconsistent mapper hashes")

    native_values = [float(pair["native_score"]) for pair in quality_pairs]
    candidate_values = [float(pair["candidate_score"]) for pair in quality_pairs]
    native_score = statistics.fmean(native_values)
    candidate_score = statistics.fmean(candidate_values)
    return (
        {
            "native_score": native_score,
            "candidate_score": candidate_score,
            "sample_count": len(quality_pairs),
            "quality_retention": _retention(candidate_score, native_score),
            "paired_ci_95": paired_bootstrap_retention_interval(
                candidate_values, native_values
            ),
            "critical_slices": _slice_rows(
                quality_pairs, ("category", "length_bucket")
            ),
            "mapper_sha256": mapper_sha,
            "candidate_cache_mode": cache_mode,
            "expected_slice_counts": _expected_slice_counts(
                quality_pairs, ("category", "length_bucket")
            ),
            "source_logit_bridge": {
                "global_weight": global_source_weight,
                "category_weights": dict(sorted(category_source_weights.items())),
                "positive_weight_candidate_count": positive_source_weight_rows,
            },
            "peak_cuda_allocated_bytes_by_variant_device": _memory_summary(
                peak_allocated
            ),
        },
        quality_pairs,
        exact_ttft,
        bucket_ttft,
    )


def _latency_rows(
    values: Mapping[Any, Sequence[float]], key: str
) -> list[dict[str, Any]]:
    return [
        {
            key: group,
            "paired_median_ttft_ratio": statistics.median(ratios),
            "pair_count": len(ratios),
        }
        for group, ratios in sorted(values.items())
    ]


def _validate_controls_artifact(
    controls: Mapping[str, Any],
    *,
    expected_case_ids: Sequence[str],
    frozen_cases: Sequence[Mapping[str, Any]],
    expected_cases_sha256: str,
    cache_mode: str,
) -> float:
    if controls.get("schema_version") != CONTROLS_SCHEMA:
        raise ValueError(f"controls artifact schema must be {CONTROLS_SCHEMA}")
    if controls.get("complete") is not True:
        raise ValueError("controls artifact is not complete")
    if controls.get("case_ids") != list(expected_case_ids):
        raise ValueError("controls case IDs differ from pinned RULER cases")
    if _sha256(controls.get("cases_sha256"), "controls.cases_sha256") != _sha256(
        expected_cases_sha256, "expected RULER frozen cases SHA-256"
    ):
        raise ValueError("controls frozen case SHA-256 differs from RULER")
    config = _mapping(controls.get("control_config"), "controls.control_config")
    if config.get("cache_mode") != cache_mode:
        raise ValueError("controls cache mode differs from benchmark artifacts")
    margin = _positive_or_zero(config.get("margin"), "controls.control_config.margin")
    _mapping(controls.get("report"), "controls.report")
    rows = _list(controls.get("rows"), "controls.rows")
    try:
        recomputed_report = score_control_rows(frozen_cases, rows)
        recomputed = controls_report_passed(recomputed_report, margin=margin)
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("controls raw rows are malformed or incomplete") from exc
    if not recomputed or controls.get("controls_passed") is not True:
        raise ValueError("controls report does not pass when recomputed")
    return margin


def _validate_campaign_locks(
    *,
    freeze_manifest: Mapping[str, Any],
    method_lock: Mapping[str, Any],
    amendments: Sequence[Mapping[str, Any]],
    method_lock_sha256: str,
    longbench_cases: Sequence[Mapping[str, Any]],
    longbench_cases_sha256: str,
    calibration_cases: Sequence[Mapping[str, Any]],
    calibration_cases_sha256: str,
    development_cases: Sequence[Mapping[str, Any]] | None,
    development_cases_sha256: str | None,
    repair_config: Mapping[str, Any],
) -> None:
    longbench_ids = [str(case["id"]) for case in longbench_cases]
    calibration_ids = [str(case["id"]) for case in calibration_cases]
    if (
        len(calibration_ids) != EXPECTED_LONGBENCH_CASE_COUNT
        or len(set(calibration_ids)) != EXPECTED_LONGBENCH_CASE_COUNT
    ):
        raise ValueError("calibration cases must contain exactly 60 unique cases")
    if set(longbench_ids).intersection(calibration_ids):
        raise ValueError("calibration and holdout case IDs must be disjoint")
    stable_holdout_sha = stable_json_sha256(list(longbench_cases))
    stable_calibration_sha = stable_json_sha256(list(calibration_cases))
    if (
        freeze_manifest.get("schema_version") != "kv-transfer-longbench-v2-freeze/v2"
        or freeze_manifest.get("case_count") != EXPECTED_LONGBENCH_CASE_COUNT
        or freeze_manifest.get("ids") != longbench_ids
        or freeze_manifest.get("cases_sha256") != stable_holdout_sha
    ):
        raise ValueError("freeze manifest does not bind the frozen holdout")

    exclusion_files = freeze_manifest.get("exclusion_files")
    if exclusion_files is None:
        if development_cases is not None or development_cases_sha256 is not None:
            raise ValueError(
                "development cases require a multiple-exclusion freeze manifest"
            )
        if (
            freeze_manifest.get("exclusion_case_count") != EXPECTED_LONGBENCH_CASE_COUNT
            or freeze_manifest.get("exclusion_cases_sha256") != stable_calibration_sha
            or freeze_manifest.get("exclusion_ids_sha256")
            != stable_json_sha256(calibration_ids)
        ):
            raise ValueError(
                "freeze manifest does not bind the holdout/calibration split"
            )
    else:
        entries = _list(exclusion_files, "freeze_manifest.exclusion_files")
        if development_cases is None or development_cases_sha256 is None:
            raise ValueError(
                "multiple-exclusion freeze requires pinned development cases"
            )
        development_ids = [str(case["id"]) for case in development_cases]
        if (
            len(development_ids) != EXPECTED_LONGBENCH_CASE_COUNT
            or len(set(development_ids)) != EXPECTED_LONGBENCH_CASE_COUNT
        ):
            raise ValueError("development cases must contain exactly 60 unique cases")
        if set(longbench_ids).intersection(development_ids):
            raise ValueError("development and holdout case IDs must be disjoint")
        if set(calibration_ids).intersection(development_ids):
            raise ValueError("calibration and development case IDs must be disjoint")

        pinned_by_raw_sha = {
            calibration_cases_sha256: ("calibration", list(calibration_cases)),
            development_cases_sha256: ("development", list(development_cases)),
        }
        if len(pinned_by_raw_sha) != 2 or len(entries) != 2:
            raise ValueError(
                "freeze manifest exclusions must be exactly the pinned files"
            )
        ordered_exclusion_cases: list[Mapping[str, Any]] = []
        seen_labels: set[str] = set()
        for index, raw_entry in enumerate(entries):
            entry = _mapping(raw_entry, f"freeze_manifest.exclusion_files[{index}]")
            raw_sha = _sha256(
                entry.get("raw_sha256"),
                f"freeze_manifest.exclusion_files[{index}].raw_sha256",
            )
            pinned = pinned_by_raw_sha.get(raw_sha)
            if pinned is None:
                raise ValueError("freeze manifest contains an unpinned exclusion file")
            label, cases = pinned
            if label in seen_labels:
                raise ValueError("freeze manifest repeats a pinned exclusion file")
            seen_labels.add(label)
            ids = [str(case["id"]) for case in cases]
            if (
                entry.get("case_count") != len(cases)
                or entry.get("stable_sha256") != stable_json_sha256(cases)
                or entry.get("ids_sha256") != stable_json_sha256(ids)
            ):
                raise ValueError(f"freeze manifest does not bind pinned {label} cases")
            ordered_exclusion_cases.extend(cases)
        ordered_exclusion_ids = [str(case["id"]) for case in ordered_exclusion_cases]
        unique_exclusion_ids = sorted(set(ordered_exclusion_ids))
        if (
            seen_labels != {"calibration", "development"}
            or freeze_manifest.get("exclusion_case_count")
            != len(ordered_exclusion_cases)
            or freeze_manifest.get("exclusion_cases_sha256")
            != stable_json_sha256(ordered_exclusion_cases)
            or freeze_manifest.get("exclusion_ids_sha256")
            != stable_json_sha256(ordered_exclusion_ids)
            or freeze_manifest.get("exclusion_unique_case_count")
            != len(unique_exclusion_ids)
            or freeze_manifest.get("exclusion_unique_ids_sha256")
            != stable_json_sha256(unique_exclusion_ids)
            or set(longbench_ids).intersection(ordered_exclusion_ids)
        ):
            raise ValueError("freeze manifest does not bind the exclusion union")
    if method_lock.get("schema_version") != "llama-8b-to-70b-holdout-lock/v1":
        raise ValueError("method lock has an unexpected schema")
    if (
        method_lock.get("case_count") != EXPECTED_LONGBENCH_CASE_COUNT
        or method_lock.get("overlap_with_calibration") != 0
        or method_lock.get("excluded_calibration_case_count")
        != EXPECTED_LONGBENCH_CASE_COUNT
        or method_lock.get("cases_file_sha256") != longbench_cases_sha256
        or method_lock.get("cases_stable_json_sha256") != stable_holdout_sha
    ):
        raise ValueError("method lock does not bind the frozen disjoint holdout")
    locked_method = _mapping(method_lock.get("method"), "method_lock.method")
    key_map = {
        "category_source_logit_weight": "category_source_logit_weights",
    }
    for locked_key, locked_value in locked_method.items():
        config_key = key_map.get(locked_key, locked_key)
        if repair_config.get(config_key) != locked_value:
            raise ValueError(
                f"LongBench repair config differs from method lock: {config_key}"
            )
    for amendment in amendments:
        if (
            amendment.get("schema_version")
            != "llama-8b-to-70b-holdout-lock-amendment/v1"
            or amendment.get("original_lock_sha256") != method_lock_sha256
            or amendment.get("quality_method_changed") is not False
            or amendment.get("benchmark_cases_changed") is not False
        ):
            raise ValueError(
                "method-lock amendment changes or fails to bind the method"
            )
        changes = _mapping(amendment.get("changes"), "method amendment.changes")
        if not changes or not set(changes).issubset(
            {
                "source_max_memory",
                "target_max_memory",
                "pytorch_cuda_alloc_conf",
            }
        ):
            raise ValueError("method-lock amendment contains a non-operational change")
        unchanged = _mapping(
            amendment.get("unchanged_method"), "method amendment.unchanged_method"
        )
        for key, value in unchanged.items():
            if key == "source_logit_weights":
                continue
            if repair_config.get(key) != value:
                raise ValueError(
                    "method-lock amendment unchanged method differs from run"
                )


def _validate_helmet_freeze(
    manifest: Mapping[str, Any],
    *,
    cases: Sequence[Mapping[str, Any]],
    cases_sha256: str,
) -> None:
    case_ids = [str(case["id"]) for case in cases]
    expected = {
        "schema_version": HELMET_FREEZE_SCHEMA,
        "case_count": EXPECTED_HELMET_CASE_COUNT,
        "official_standard_100_count": 100,
        "helmet_revision": HELMET_REVISION,
        "dataset": HELMET_DATASET_ID,
        "dataset_revision": INFINITEBENCH_REVISION,
        "dataset_split": HELMET_DATASET_SPLIT,
        "seed": HELMET_SEED,
        "shots": HELMET_SHOTS,
        "context_window": HELMET_CONTEXT_WINDOW,
        "generation_max_tokens": HELMET_MAX_NEW_TOKENS,
        "cases_raw_sha256": cases_sha256,
        "cases_stable_sha256": stable_json_sha256(list(cases)),
        "case_ids_sha256": stable_json_sha256(case_ids),
    }
    changed = [key for key, value in expected.items() if manifest.get(key) != value]
    if changed:
        raise ValueError(f"HELMET freeze manifest changed: {changed[0]}")


def _validate_helmet_method_lock(
    lock: Mapping[str, Any],
    *,
    lock_sha256: str,
    amendments: Sequence[Mapping[str, Any]],
    artifact: Mapping[str, Any],
    cases_sha256: str,
    freeze_manifest_sha256: str,
) -> None:
    if lock.get("schema_version") != "llama-8b-to-70b-helmet-run-lock/v1":
        raise ValueError("HELMET method lock has an unexpected schema")
    if lock.get("locked_before_gpu_execution") is not True:
        raise ValueError("HELMET method was not locked before GPU execution")
    benchmark = _mapping(lock.get("benchmark"), "HELMET method_lock.benchmark")
    if (
        benchmark.get("case_count") != EXPECTED_HELMET_CASE_COUNT
        or benchmark.get("official_standard_100_count") != 100
        or benchmark.get("independent_final_complement_count") != 129
        or benchmark.get("cases_raw_sha256") != cases_sha256
        or benchmark.get("freeze_manifest_sha256") != freeze_manifest_sha256
        or benchmark.get("helmet_revision") != HELMET_REVISION
        or benchmark.get("infinitebench_revision") != INFINITEBENCH_REVISION
        or benchmark.get("seed") != HELMET_SEED
        or benchmark.get("shots") != HELMET_SHOTS
        or benchmark.get("context_window") != HELMET_CONTEXT_WINDOW
    ):
        raise ValueError("HELMET method lock does not bind the frozen benchmark")
    locked_models = _mapping(lock.get("models"), "HELMET method_lock.models")
    for role in ("source", "target"):
        locked = _mapping(locked_models.get(role), f"HELMET method_lock.models.{role}")
        observed = _mapping(artifact.get(role), f"HELMET artifact.{role}")
        for key, value in locked.items():
            artifact_key = "model_id" if key == "id" else key
            if observed.get(artifact_key) != value:
                raise ValueError(f"HELMET {role} model differs from method lock: {key}")
    method = _mapping(lock.get("method"), "HELMET method_lock.method")
    config = _mapping(artifact.get("repair_config"), "HELMET repair_config")
    for key, value in method.items():
        if key == "name":
            continue
        if config.get(key) != value:
            raise ValueError(f"HELMET repair config differs from method lock: {key}")
    evaluation = _mapping(lock.get("evaluation"), "HELMET method_lock.evaluation")
    if (
        evaluation.get("bootstrap_seed") != HELMET_SEED
        or evaluation.get("bootstrap_samples") != BOOTSTRAP_RESAMPLES
    ):
        raise ValueError("HELMET scoring protocol differs from method lock")
    implementation = _mapping(
        lock.get("implementation"), "HELMET method_lock.implementation"
    )
    for name in ("launcher_sha256", "helmet_module_sha256", "sequential_runner_sha256"):
        _sha256(implementation.get(name), f"HELMET method_lock.implementation.{name}")
    for index, amendment in enumerate(amendments):
        if (
            amendment.get("schema_version")
            != "llama-8b-to-70b-helmet-run-lock-amendment/v1"
            or amendment.get("original_lock_sha256") != lock_sha256
            or amendment.get("quality_method_changed") is not False
            or amendment.get("benchmark_cases_changed") is not False
        ):
            raise ValueError(
                f"HELMET method amendment {index} changes the locked campaign"
            )
        changes = _mapping(
            amendment.get("changes"), f"HELMET amendment {index}.changes"
        )
        if not changes or not set(changes).issubset(
            {"source_max_memory", "target_max_memory", "pytorch_cuda_alloc_conf"}
        ):
            raise ValueError(f"HELMET method amendment {index} is not operational-only")
        unchanged = _mapping(
            amendment.get("unchanged_method"),
            f"HELMET amendment {index}.unchanged_method",
        )
        for key, value in unchanged.items():
            if config.get(key) != value:
                raise ValueError(f"HELMET amendment {index} changes the method")


def _helmet_evidence(
    artifact: Mapping[str, Any],
    report: Mapping[str, Any],
    *,
    cases: Sequence[Mapping[str, Any]],
    cases_sha256: str,
) -> tuple[dict[str, Any], dict[int, list[float]], dict[str, Any], dict[str, float]]:
    validate_helmet_cases(cases)
    case_ids = [str(case["id"]) for case in cases]
    pairs = _paired_rows(
        artifact,
        label="helmet_longqa",
        schema=LONGBENCH_SCHEMA,
        expected_case_ids=case_ids,
    )
    constrained, _, _, _ = _longbench_evidence(
        artifact,
        pairs,
        cases,
        expected_case_count=EXPECTED_HELMET_CASE_COUNT,
    )
    bootstrap = _mapping(report.get("bootstrap"), "HELMET report.bootstrap")
    if (
        report.get("schema_version") != HELMET_REPORT_SCHEMA
        or report.get("benchmark") != "HELMET LongQA infbench_choice_eng_65326"
        or report.get("case_count") != EXPECTED_HELMET_CASE_COUNT
        or bootstrap.get("seed") != HELMET_SEED
        or bootstrap.get("samples") != BOOTSTRAP_RESAMPLES
    ):
        raise ValueError("HELMET report identity or scoring protocol changed")
    recomputed = score_target_artifact(
        cases,
        artifact,
        cases_sha256=cases_sha256,
        bootstrap_seed=HELMET_SEED,
        bootstrap_samples=BOOTSTRAP_RESAMPLES,
    )
    if dict(report) != recomputed:
        raise ValueError("HELMET report differs from recomputed raw-row scoring")
    official = _mapping(
        report.get("official_10_token_greedy_audit"),
        "HELMET report.official_10_token_greedy_audit",
    )
    native = _mapping(official.get("native"), "HELMET official native")
    candidate = _mapping(official.get("candidate"), "HELMET official candidate")
    native_score = _unit_interval(native.get("accuracy"), "HELMET native accuracy")
    candidate_score = _unit_interval(
        candidate.get("accuracy"), "HELMET candidate accuracy"
    )
    native_correct = _nonnegative_int(
        native.get("correct"), "HELMET native correct count"
    )
    candidate_correct = _nonnegative_int(
        candidate.get("correct"), "HELMET candidate correct count"
    )
    if (
        native_correct > EXPECTED_HELMET_CASE_COUNT
        or candidate_correct > EXPECTED_HELMET_CASE_COUNT
        or not math.isclose(
            native_score,
            native_correct / EXPECTED_HELMET_CASE_COUNT,
            rel_tol=0.0,
            abs_tol=1e-12,
        )
        or not math.isclose(
            candidate_score,
            candidate_correct / EXPECTED_HELMET_CASE_COUNT,
            rel_tol=0.0,
            abs_tol=1e-12,
        )
    ):
        raise ValueError("HELMET official accuracy differs from exact correct counts")
    ci = _list(
        official.get("quality_retention_paired_bootstrap_95_ci"),
        "HELMET official quality retention CI",
    )
    if len(ci) != 2:
        raise ValueError("HELMET official quality retention CI must have two bounds")
    paired_ci = [
        _positive_or_zero(ci[0], "HELMET official CI lower"),
        _positive_or_zero(ci[1], "HELMET official CI upper"),
    ]
    if paired_ci[0] > paired_ci[1]:
        raise ValueError("HELMET official quality retention CI is unordered")
    ttft_ratios: list[float] = []
    end_to_end: dict[str, list[float]] = defaultdict(list)
    for native_row, candidate_row in pairs:
        ttft_ratios.append(
            _paired_ttft_ratio(native_row, candidate_row, "helmet_longqa")
        )
        for name, row in (
            (NATIVE_VARIANT, native_row),
            (CANDIDATE_VARIANT, candidate_row),
        ):
            end_to_end[name].append(
                _positive_number(
                    row.get("end_to_end_ms"), f"HELMET {name}.end_to_end_ms"
                )
            )
    ttft = {HELMET_CONTEXT_WINDOW: ttft_ratios}
    memory = constrained["peak_cuda_allocated_bytes_by_variant_device"]
    mapped_memory = {
        "target_native": memory[NATIVE_VARIANT],
        "mapped_cache": memory[CANDIDATE_VARIANT],
    }
    expected_counts = {
        f"context_length:{HELMET_CONTEXT_WINDOW}": EXPECTED_HELMET_CASE_COUNT,
        f"split:{HELMET_DATASET_SPLIT}": EXPECTED_HELMET_CASE_COUNT,
    }
    retention = _retention(candidate_score, native_score)
    benchmark = {
        "native_score": native_score,
        "candidate_score": candidate_score,
        "native_correct": native_correct,
        "candidate_correct": candidate_correct,
        "sample_count": EXPECTED_HELMET_CASE_COUNT,
        "quality_retention": retention,
        "paired_ci_95": paired_ci,
        "critical_slices": [
            {
                "name": name,
                "quality_retention": retention,
                "native_score": native_score,
                "candidate_score": candidate_score,
                "sample_count": count,
            }
            for name, count in expected_counts.items()
        ],
        "expected_slice_counts": expected_counts,
        "provenance": {
            "benchmark": "HELMET",
            "task": "infbench_choice_eng_65326",
            "source_dataset": HELMET_DATASET_ID,
            "source_split": HELMET_DATASET_SPLIT,
            "helmet_revision": HELMET_REVISION,
            "source_dataset_revision": INFINITEBENCH_REVISION,
            "context_length": HELMET_CONTEXT_WINDOW,
            "sample_count": EXPECTED_HELMET_CASE_COUNT,
            "metric": "exact_match",
            "shots": HELMET_SHOTS,
            "max_new_tokens": HELMET_MAX_NEW_TOKENS,
        },
        "metric_protocol": {
            "primary": "official_10_token_greedy_generation_with_pinned_helmet_parser",
            "metric": "exact_match",
            "maximum_new_tokens": HELMET_MAX_NEW_TOKENS,
            "bootstrap": {
                "method": "paired_percentile_relative_retention",
                "seed": HELMET_SEED + 1,
                "resamples": BOOTSTRAP_RESAMPLES,
            },
            "auxiliary": "constrained_abcd_first_token_logits",
        },
        "auxiliary_constrained_choice": constrained,
        "predeclared_dev_selected_logit_bridge": report.get(
            "predeclared_dev_selected_logit_bridge"
        ),
    }
    return (
        benchmark,
        ttft,
        mapped_memory,
        {
            "native_median_ms": statistics.median(end_to_end[NATIVE_VARIANT]),
            "mapped_median_ms": statistics.median(end_to_end[CANDIDATE_VARIANT]),
        },
    )


def build_final_manifest(
    *,
    ruler_path: Path,
    longbench_path: Path,
    controls_path: Path,
    ruler_cases_path: Path,
    longbench_cases_path: Path,
    calibration_cases_path: Path,
    freeze_manifest_path: Path,
    method_lock_path: Path,
    method_amendment_paths: Sequence[Path],
    expected_ruler_artifact_sha256: str,
    expected_longbench_artifact_sha256: str,
    expected_controls_artifact_sha256: str,
    expected_ruler_cases_sha256: str,
    expected_longbench_cases_sha256: str,
    expected_calibration_cases_sha256: str,
    expected_freeze_manifest_sha256: str,
    expected_method_lock_sha256: str,
    expected_method_amendment_sha256s: Sequence[str],
    native_peak_gpu_memory_gib: float | None = None,
    mapped_peak_gpu_memory_gib: float | None = None,
    native_end_to_end_median_ms: float | None = None,
    mapped_end_to_end_median_ms: float | None = None,
    regression_tests_passed: bool = False,
    development_cases_path: Path | None = None,
    expected_development_cases_sha256: str | None = None,
) -> dict[str, Any]:
    """Validate two completed artifacts and compile the evaluator manifest."""

    ruler_sha = _verify_file_sha(
        ruler_path, expected_ruler_artifact_sha256, "RULER artifact"
    )
    longbench_sha = _verify_file_sha(
        longbench_path, expected_longbench_artifact_sha256, "LongBench artifact"
    )
    controls_sha = _verify_file_sha(
        controls_path, expected_controls_artifact_sha256, "controls artifact"
    )
    if not method_amendment_paths or len(method_amendment_paths) != len(
        expected_method_amendment_sha256s
    ):
        raise ValueError("one or more pinned method-lock amendments are required")
    freeze_sha = _verify_file_sha(
        freeze_manifest_path,
        expected_freeze_manifest_sha256,
        "freeze manifest",
    )
    method_lock_sha = _verify_file_sha(
        method_lock_path, expected_method_lock_sha256, "method lock"
    )
    amendment_shas = [
        _verify_file_sha(path, expected, f"method amendment {index}")
        for index, (path, expected) in enumerate(
            zip(method_amendment_paths, expected_method_amendment_sha256s, strict=True)
        )
    ]
    ruler_cases, ruler_cases_sha = _frozen_cases(
        ruler_cases_path,
        expected_sha256=expected_ruler_cases_sha256,
        expected_count=EXPECTED_RULER_CASE_COUNT,
        label="RULER",
    )
    longbench_cases, longbench_cases_sha = _frozen_cases(
        longbench_cases_path,
        expected_sha256=expected_longbench_cases_sha256,
        expected_count=EXPECTED_LONGBENCH_CASE_COUNT,
        label="LongBench",
    )
    calibration_cases, calibration_cases_sha = _frozen_cases(
        calibration_cases_path,
        expected_sha256=expected_calibration_cases_sha256,
        expected_count=EXPECTED_LONGBENCH_CASE_COUNT,
        label="calibration",
    )
    if (development_cases_path is None) != (expected_development_cases_sha256 is None):
        raise ValueError(
            "development cases path and expected SHA-256 must be provided together"
        )
    development_cases: list[Mapping[str, Any]] | None = None
    development_cases_sha: str | None = None
    if (
        development_cases_path is not None
        and expected_development_cases_sha256 is not None
    ):
        development_cases, development_cases_sha = _frozen_cases(
            development_cases_path,
            expected_sha256=expected_development_cases_sha256,
            expected_count=EXPECTED_LONGBENCH_CASE_COUNT,
            label="development",
        )
    ruler_case_ids = [str(case["id"]) for case in ruler_cases]
    longbench_case_ids = [str(case["id"]) for case in longbench_cases]
    ruler = _load_artifact(ruler_path, "ruler")
    longbench = _load_artifact(longbench_path, "longbench")
    controls = _load_artifact(controls_path, "controls")
    freeze_manifest = _load_artifact(freeze_manifest_path, "freeze manifest")
    method_lock = _load_artifact(method_lock_path, "method lock")
    amendments = [
        _load_artifact(path, f"method amendment {index}")
        for index, path in enumerate(method_amendment_paths)
    ]
    ruler_pairs = _paired_rows(
        ruler,
        label="ruler",
        schema=RULER_SCHEMA,
        expected_case_ids=ruler_case_ids,
    )
    longbench_pairs = _paired_rows(
        longbench,
        label="longbench",
        schema=LONGBENCH_SCHEMA,
        expected_case_ids=longbench_case_ids,
    )
    ruler_benchmark, _, ruler_ttft = _ruler_evidence(ruler, ruler_pairs, ruler_cases)
    longbench_benchmark, _, longbench_ttft, longbench_buckets = _longbench_evidence(
        longbench, longbench_pairs, longbench_cases
    )
    ruler_mapper = ruler_benchmark["mapper_sha256"]
    longbench_mapper = longbench_benchmark["mapper_sha256"]
    if (
        ruler_mapper is not None
        and longbench_mapper is not None
        and ruler_mapper != longbench_mapper
    ):
        raise ValueError("RULER and LongBench artifacts use different mapper hashes")
    ruler_cache_mode = ruler_benchmark["candidate_cache_mode"]
    longbench_cache_mode = longbench_benchmark["candidate_cache_mode"]
    if ruler_cache_mode != longbench_cache_mode:
        raise ValueError(
            "RULER and LongBench artifacts use different candidate cache modes"
        )
    controls_margin = _validate_controls_artifact(
        controls,
        expected_case_ids=ruler_case_ids,
        frozen_cases=ruler_cases,
        expected_cases_sha256=ruler_cases_sha,
        cache_mode=ruler_cache_mode,
    )
    cases_file = _mapping(longbench.get("cases_file"), "longbench.cases_file")
    if (
        _sha256(cases_file.get("sha256"), "longbench.cases_file.sha256")
        != longbench_cases_sha
    ):
        raise ValueError(
            "LongBench artifact frozen case SHA-256 differs from pinned cases"
        )
    _validate_campaign_locks(
        freeze_manifest=freeze_manifest,
        method_lock=method_lock,
        amendments=amendments,
        method_lock_sha256=method_lock_sha,
        longbench_cases=longbench_cases,
        longbench_cases_sha256=longbench_cases_sha,
        calibration_cases=calibration_cases,
        calibration_cases_sha256=calibration_cases_sha,
        development_cases=development_cases,
        development_cases_sha256=development_cases_sha,
        repair_config=_mapping(
            longbench.get("repair_config"), "longbench.repair_config"
        ),
    )

    combined_ttft: dict[int, list[float]] = defaultdict(list)
    for source in (ruler_ttft, longbench_ttft):
        for length, ratios in source.items():
            combined_ttft[length].extend(ratios)
    declared_lengths = sorted(combined_ttft)

    native_memory = (
        _positive_number(native_peak_gpu_memory_gib, "native peak GPU memory")
        if native_peak_gpu_memory_gib is not None
        else None
    )
    mapped_memory = (
        _positive_number(mapped_peak_gpu_memory_gib, "mapped peak GPU memory")
        if mapped_peak_gpu_memory_gib is not None
        else None
    )
    native_e2e = (
        _positive_number(native_end_to_end_median_ms, "native end-to-end latency")
        if native_end_to_end_median_ms is not None
        else None
    )
    mapped_e2e = (
        _positive_number(mapped_end_to_end_median_ms, "mapped end-to-end latency")
        if mapped_end_to_end_median_ms is not None
        else None
    )
    return {
        "schema_version": MANIFEST_SCHEMA,
        "mapped_no_native_prefill": True,
        "candidate_cache_mode": ruler_cache_mode,
        "declared_context_lengths": declared_lengths,
        "latency": {
            "by_context_length": _latency_rows(combined_ttft, "context_length"),
            "ruler_by_context_length": _latency_rows(ruler_ttft, "context_length"),
            "longbench_by_exact_context_length": _latency_rows(
                longbench_ttft, "context_length"
            ),
            "longbench_by_length_bucket": _latency_rows(
                longbench_buckets, "length_bucket"
            ),
        },
        "end_to_end_latency": {
            "native_median_ms": native_e2e,
            "mapped_median_ms": mapped_e2e,
        },
        "memory": {
            "native_peak_gpu_memory_gib": native_memory,
            "mapped_peak_gpu_memory_gib": mapped_memory,
            "longbench_peak_cuda_allocated_bytes_by_variant_device": (
                longbench_benchmark["peak_cuda_allocated_bytes_by_variant_device"]
            ),
        },
        "benchmarks": {
            "ruler": ruler_benchmark,
            "real_workload": longbench_benchmark,
        },
        "validity": {
            "controls_passed": True,
            "controls_artifact_validated": True,
            "frozen_cases_verified": True,
            "artifact_identities_verified": True,
            "hashes_verified": True,
            "truncation_passed": True,
            "completeness_passed": True,
        },
        "regression_tests_passed": regression_tests_passed is True,
        "source_artifacts": {
            "ruler": {
                "path": str(ruler_path.resolve()),
                "sha256": ruler_sha,
                "expected_sha256": _sha256(
                    expected_ruler_artifact_sha256,
                    "expected RULER artifact SHA-256",
                ),
            },
            "longbench": {
                "path": str(longbench_path.resolve()),
                "sha256": longbench_sha,
                "expected_sha256": _sha256(
                    expected_longbench_artifact_sha256,
                    "expected LongBench artifact SHA-256",
                ),
            },
            "controls": {
                "path": str(controls_path.resolve()),
                "sha256": controls_sha,
                "expected_sha256": _sha256(
                    expected_controls_artifact_sha256,
                    "expected controls artifact SHA-256",
                ),
                "recomputed_margin": controls_margin,
            },
            "freeze_manifest": {
                "path": str(freeze_manifest_path.resolve()),
                "sha256": freeze_sha,
                "expected_sha256": _sha256(
                    expected_freeze_manifest_sha256,
                    "expected freeze manifest SHA-256",
                ),
            },
            "method_lock": {
                "path": str(method_lock_path.resolve()),
                "sha256": method_lock_sha,
                "expected_sha256": _sha256(
                    expected_method_lock_sha256, "expected method lock SHA-256"
                ),
            },
            "method_amendments": [
                {
                    "path": str(path.resolve()),
                    "sha256": actual,
                    "expected_sha256": _sha256(
                        expected, f"expected method amendment {index} SHA-256"
                    ),
                }
                for index, (path, actual, expected) in enumerate(
                    zip(
                        method_amendment_paths,
                        amendment_shas,
                        expected_method_amendment_sha256s,
                        strict=True,
                    )
                )
            ],
        },
        "frozen_cases": {
            "ruler": {
                "path": str(ruler_cases_path.resolve()),
                "sha256": ruler_cases_sha,
                "expected_sha256": _sha256(
                    expected_ruler_cases_sha256,
                    "expected RULER frozen cases SHA-256",
                ),
                "case_count": EXPECTED_RULER_CASE_COUNT,
            },
            "longbench": {
                "path": str(longbench_cases_path.resolve()),
                "sha256": longbench_cases_sha,
                "expected_sha256": _sha256(
                    expected_longbench_cases_sha256,
                    "expected LongBench frozen cases SHA-256",
                ),
                "case_count": EXPECTED_LONGBENCH_CASE_COUNT,
            },
            "calibration": {
                "path": str(calibration_cases_path.resolve()),
                "sha256": calibration_cases_sha,
                "expected_sha256": _sha256(
                    expected_calibration_cases_sha256,
                    "expected calibration cases SHA-256",
                ),
                "case_count": EXPECTED_LONGBENCH_CASE_COUNT,
            },
            **(
                {
                    "development": {
                        "path": str(development_cases_path.resolve()),
                        "sha256": development_cases_sha,
                        "expected_sha256": _sha256(
                            expected_development_cases_sha256,
                            "expected development cases SHA-256",
                        ),
                        "case_count": EXPECTED_LONGBENCH_CASE_COUNT,
                    }
                }
                if development_cases_path is not None
                and development_cases_sha is not None
                and expected_development_cases_sha256 is not None
                else {}
            ),
        },
        "bootstrap": {
            "method": "paired_percentile_quality_retention",
            "confidence": 0.95,
            "seed": BOOTSTRAP_SEED,
            "resamples": BOOTSTRAP_RESAMPLES,
        },
    }


def build_final_manifest_v2(
    *,
    ruler_path: Path,
    helmet_target_path: Path,
    helmet_report_path: Path,
    controls_path: Path,
    ruler_cases_path: Path,
    helmet_cases_path: Path,
    helmet_freeze_manifest_path: Path,
    method_lock_path: Path,
    method_amendment_paths: Sequence[Path],
    expected_ruler_artifact_sha256: str,
    expected_helmet_target_artifact_sha256: str,
    expected_helmet_report_sha256: str,
    expected_controls_artifact_sha256: str,
    expected_ruler_cases_sha256: str,
    expected_helmet_cases_sha256: str,
    expected_helmet_freeze_manifest_sha256: str,
    expected_method_lock_sha256: str,
    expected_method_amendment_sha256s: Sequence[str],
    native_peak_gpu_memory_gib: float | None = None,
    mapped_peak_gpu_memory_gib: float | None = None,
    regression_tests_passed: bool = False,
    development_path: Path | None = None,
    development_cases_path: Path | None = None,
    expected_development_artifact_sha256: str | None = None,
    expected_development_cases_sha256: str | None = None,
) -> dict[str, Any]:
    """Compile the RULER80 + HELMET229 final campaign manifest."""

    ruler_sha = _verify_file_sha(
        ruler_path, expected_ruler_artifact_sha256, "RULER artifact"
    )
    helmet_target_sha = _verify_file_sha(
        helmet_target_path,
        expected_helmet_target_artifact_sha256,
        "HELMET target artifact",
    )
    helmet_report_sha = _verify_file_sha(
        helmet_report_path, expected_helmet_report_sha256, "HELMET report"
    )
    controls_sha = _verify_file_sha(
        controls_path, expected_controls_artifact_sha256, "controls artifact"
    )
    freeze_sha = _verify_file_sha(
        helmet_freeze_manifest_path,
        expected_helmet_freeze_manifest_sha256,
        "HELMET freeze manifest",
    )
    method_lock_sha = _verify_file_sha(
        method_lock_path, expected_method_lock_sha256, "HELMET method lock"
    )
    if len(method_amendment_paths) != len(expected_method_amendment_sha256s):
        raise ValueError(
            "HELMET method amendment paths and hashes must have equal length"
        )
    amendment_shas = [
        _verify_file_sha(path, expected, f"HELMET method amendment {index}")
        for index, (path, expected) in enumerate(
            zip(method_amendment_paths, expected_method_amendment_sha256s, strict=True)
        )
    ]
    ruler_cases, ruler_cases_sha = _frozen_cases(
        ruler_cases_path,
        expected_sha256=expected_ruler_cases_sha256,
        expected_count=EXPECTED_RULER_CASE_COUNT,
        label="RULER",
    )
    helmet_cases, helmet_cases_sha = _frozen_cases(
        helmet_cases_path,
        expected_sha256=expected_helmet_cases_sha256,
        expected_count=EXPECTED_HELMET_CASE_COUNT,
        label="HELMET LongQA",
    )
    ruler = _load_artifact(ruler_path, "ruler")
    helmet_target = _load_artifact(helmet_target_path, "HELMET target")
    helmet_report = _load_artifact(helmet_report_path, "HELMET report")
    controls = _load_artifact(controls_path, "controls")
    freeze = _load_artifact(helmet_freeze_manifest_path, "HELMET freeze manifest")
    method_lock = _load_artifact(method_lock_path, "HELMET method lock")
    amendments = [
        _load_artifact(path, f"HELMET method amendment {index}")
        for index, path in enumerate(method_amendment_paths)
    ]
    _validate_helmet_freeze(freeze, cases=helmet_cases, cases_sha256=helmet_cases_sha)
    _validate_helmet_method_lock(
        method_lock,
        lock_sha256=method_lock_sha,
        amendments=amendments,
        artifact=helmet_target,
        cases_sha256=helmet_cases_sha,
        freeze_manifest_sha256=freeze_sha,
    )
    ruler_ids = [str(case["id"]) for case in ruler_cases]
    ruler_pairs = _paired_rows(
        ruler,
        label="ruler",
        schema=RULER_SCHEMA,
        expected_case_ids=ruler_ids,
    )
    ruler_benchmark, _, ruler_ttft = _ruler_evidence(
        ruler,
        ruler_pairs,
        ruler_cases,
        expected_max_new_tokens=EXPECTED_RULER_V2_MAX_NEW_TOKENS,
    )
    helmet_cases_file = _mapping(
        helmet_target.get("cases_file"), "HELMET target.cases_file"
    )
    if (
        _sha256(helmet_cases_file.get("sha256"), "HELMET target.cases_file.sha256")
        != helmet_cases_sha
    ):
        raise ValueError("HELMET target artifact frozen case SHA-256 differs")
    helmet_benchmark, helmet_ttft, helmet_memory, e2e = _helmet_evidence(
        helmet_target,
        helmet_report,
        cases=helmet_cases,
        cases_sha256=helmet_cases_sha,
    )
    helmet_benchmark["official_audit_evidence"] = {
        "target_artifact_path": str(helmet_target_path.resolve()),
        "target_artifact_sha256": helmet_target_sha,
        "expected_target_artifact_sha256": _sha256(
            expected_helmet_target_artifact_sha256,
            "expected HELMET target artifact SHA-256",
        ),
        "report_path": str(helmet_report_path.resolve()),
        "report_sha256": helmet_report_sha,
        "expected_report_sha256": _sha256(
            expected_helmet_report_sha256,
            "expected HELMET report SHA-256",
        ),
        "report_schema_version": HELMET_REPORT_SCHEMA,
        "raw_rows_recomputed": True,
        "bootstrap_seed": HELMET_SEED + 1,
        "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
    }
    helmet_benchmark["quality_source_artifact_sha256"] = helmet_target_sha
    ruler_cache_mode = str(ruler_benchmark["candidate_cache_mode"])
    helmet_cache_mode = str(helmet_target["repair_config"]["cache_mode"])
    if ruler_cache_mode != helmet_cache_mode:
        raise ValueError("RULER and HELMET artifacts use different cache modes")
    controls_margin = _validate_controls_artifact(
        controls,
        expected_case_ids=ruler_ids,
        frozen_cases=ruler_cases,
        expected_cases_sha256=ruler_cases_sha,
        cache_mode=ruler_cache_mode,
    )

    optional_values = (
        development_path,
        development_cases_path,
        expected_development_artifact_sha256,
        expected_development_cases_sha256,
    )
    if any(value is not None for value in optional_values) and not all(
        value is not None for value in optional_values
    ):
        raise ValueError(
            "all development artifact and case paths/hashes are required together"
        )
    development_source: dict[str, Any] | None = None
    development_frozen: dict[str, Any] | None = None
    if (
        development_path is not None
        and development_cases_path is not None
        and expected_development_artifact_sha256 is not None
        and expected_development_cases_sha256 is not None
    ):
        development_sha = _verify_file_sha(
            development_path,
            expected_development_artifact_sha256,
            "development LongBench artifact",
        )
        development_cases, development_cases_sha = _frozen_cases(
            development_cases_path,
            expected_sha256=expected_development_cases_sha256,
            expected_count=EXPECTED_LONGBENCH_CASE_COUNT,
            label="development LongBench",
        )
        development = _load_artifact(development_path, "development LongBench")
        development_pairs = _paired_rows(
            development,
            label="development",
            schema=LONGBENCH_SCHEMA,
            expected_case_ids=[str(case["id"]) for case in development_cases],
        )
        _longbench_evidence(development, development_pairs, development_cases)
        development_source = {
            "path": str(development_path.resolve()),
            "sha256": development_sha,
            "expected_sha256": _sha256(
                expected_development_artifact_sha256,
                "expected development artifact SHA-256",
            ),
        }
        development_frozen = {
            "path": str(development_cases_path.resolve()),
            "sha256": development_cases_sha,
            "expected_sha256": _sha256(
                expected_development_cases_sha256,
                "expected development cases SHA-256",
            ),
            "case_count": EXPECTED_LONGBENCH_CASE_COUNT,
        }

    combined_ttft = {
        **{length: list(values) for length, values in ruler_ttft.items()},
        **{length: list(values) for length, values in helmet_ttft.items()},
    }
    native_memory = (
        _positive_number(native_peak_gpu_memory_gib, "native peak GPU memory")
        if native_peak_gpu_memory_gib is not None
        else None
    )
    mapped_memory = (
        _positive_number(mapped_peak_gpu_memory_gib, "mapped peak GPU memory")
        if mapped_peak_gpu_memory_gib is not None
        else None
    )
    return {
        "schema_version": MANIFEST_SCHEMA_V2,
        "mapped_no_native_prefill": True,
        "candidate_cache_mode": ruler_cache_mode,
        "declared_context_lengths": sorted(combined_ttft),
        "latency": {
            "by_context_length": _latency_rows(combined_ttft, "context_length"),
            "ruler_by_context_length": _latency_rows(ruler_ttft, "context_length"),
            "helmet_longqa": {
                "context_length": HELMET_CONTEXT_WINDOW,
                "paired_median_ttft_ratio": statistics.median(
                    helmet_ttft[HELMET_CONTEXT_WINDOW]
                ),
                "pair_count": EXPECTED_HELMET_CASE_COUNT,
            },
        },
        "end_to_end_latency": e2e,
        "memory": {
            "native_peak_gpu_memory_gib": native_memory,
            "mapped_peak_gpu_memory_gib": mapped_memory,
            "helmet_longqa_peak_cuda_allocated_bytes_by_variant_device": helmet_memory,
        },
        "benchmarks": {
            "ruler": ruler_benchmark,
            "helmet_longqa": helmet_benchmark,
            **(
                {
                    "development": {
                        "benchmark": "LongBench-v2",
                        "role": "development_only",
                    }
                }
                if development_source is not None
                else {}
            ),
        },
        "validity": {
            "controls_passed": True,
            "controls_artifact_validated": True,
            "frozen_cases_verified": True,
            "artifact_identities_verified": True,
            "hashes_verified": True,
            "truncation_passed": True,
            "completeness_passed": True,
        },
        "regression_tests_passed": regression_tests_passed is True,
        "source_artifacts": {
            "ruler": {
                "path": str(ruler_path.resolve()),
                "sha256": ruler_sha,
                "expected_sha256": _sha256(
                    expected_ruler_artifact_sha256,
                    "expected RULER artifact SHA-256",
                ),
            },
            "helmet_longqa": {
                "path": str(helmet_target_path.resolve()),
                "sha256": helmet_target_sha,
                "expected_sha256": _sha256(
                    expected_helmet_target_artifact_sha256,
                    "expected HELMET target artifact SHA-256",
                ),
                "report_path": str(helmet_report_path.resolve()),
                "report_sha256": helmet_report_sha,
                "expected_report_sha256": _sha256(
                    expected_helmet_report_sha256,
                    "expected HELMET report SHA-256",
                ),
            },
            "controls": {
                "path": str(controls_path.resolve()),
                "sha256": controls_sha,
                "expected_sha256": _sha256(
                    expected_controls_artifact_sha256,
                    "expected controls artifact SHA-256",
                ),
                "recomputed_margin": controls_margin,
            },
            "freeze_manifest": {
                "path": str(helmet_freeze_manifest_path.resolve()),
                "sha256": freeze_sha,
                "expected_sha256": _sha256(
                    expected_helmet_freeze_manifest_sha256,
                    "expected HELMET freeze manifest SHA-256",
                ),
            },
            "method_lock": {
                "path": str(method_lock_path.resolve()),
                "sha256": method_lock_sha,
                "expected_sha256": _sha256(
                    expected_method_lock_sha256,
                    "expected HELMET method lock SHA-256",
                ),
            },
            "method_amendments": [
                {
                    "path": str(path.resolve()),
                    "sha256": actual,
                    "expected_sha256": _sha256(
                        expected, f"expected HELMET method amendment {index} SHA-256"
                    ),
                }
                for index, (path, actual, expected) in enumerate(
                    zip(
                        method_amendment_paths,
                        amendment_shas,
                        expected_method_amendment_sha256s,
                        strict=True,
                    )
                )
            ],
            **({"development": development_source} if development_source else {}),
        },
        "frozen_cases": {
            "ruler": {
                "path": str(ruler_cases_path.resolve()),
                "sha256": ruler_cases_sha,
                "expected_sha256": _sha256(
                    expected_ruler_cases_sha256,
                    "expected RULER frozen cases SHA-256",
                ),
                "case_count": EXPECTED_RULER_CASE_COUNT,
            },
            "helmet_longqa": {
                "path": str(helmet_cases_path.resolve()),
                "sha256": helmet_cases_sha,
                "expected_sha256": _sha256(
                    expected_helmet_cases_sha256,
                    "expected HELMET frozen cases SHA-256",
                ),
                "case_count": EXPECTED_HELMET_CASE_COUNT,
            },
            **({"development": development_frozen} if development_frozen else {}),
        },
        "bootstrap": {
            "method": "paired_percentile_quality_retention",
            "confidence": 0.95,
            "seed": HELMET_SEED,
            "resamples": BOOTSTRAP_RESAMPLES,
        },
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--schema-version",
        choices=(MANIFEST_SCHEMA, MANIFEST_SCHEMA_V2),
        default=MANIFEST_SCHEMA,
    )
    parser.add_argument("--ruler", type=Path, required=True)
    parser.add_argument("--longbench", type=Path)
    parser.add_argument("--helmet-target", type=Path)
    parser.add_argument("--helmet-report", type=Path)
    parser.add_argument("--controls", type=Path, required=True)
    parser.add_argument("--ruler-cases", type=Path, required=True)
    parser.add_argument("--longbench-cases", type=Path)
    parser.add_argument("--helmet-cases", type=Path)
    parser.add_argument("--calibration-cases", type=Path)
    parser.add_argument("--development-cases", type=Path)
    parser.add_argument("--freeze-manifest", type=Path)
    parser.add_argument("--method-lock", type=Path, required=True)
    parser.add_argument("--method-amendment", type=Path, action="append", default=[])
    parser.add_argument("--expected-ruler-artifact-sha256", required=True)
    parser.add_argument("--expected-longbench-artifact-sha256")
    parser.add_argument("--expected-helmet-target-artifact-sha256")
    parser.add_argument("--expected-helmet-report-sha256")
    parser.add_argument("--expected-controls-artifact-sha256", required=True)
    parser.add_argument("--expected-ruler-cases-sha256", required=True)
    parser.add_argument("--expected-longbench-cases-sha256")
    parser.add_argument("--expected-helmet-cases-sha256")
    parser.add_argument("--expected-calibration-cases-sha256")
    parser.add_argument("--expected-development-cases-sha256")
    parser.add_argument("--expected-freeze-manifest-sha256", required=True)
    parser.add_argument("--expected-method-lock-sha256", required=True)
    parser.add_argument(
        "--expected-method-amendment-sha256", action="append", default=[]
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--native-peak-gpu-memory-gib", type=float)
    parser.add_argument("--mapped-peak-gpu-memory-gib", type=float)
    parser.add_argument("--native-end-to-end-median-ms", type=float)
    parser.add_argument("--mapped-end-to-end-median-ms", type=float)
    parser.add_argument("--regression-tests-passed", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.schema_version == MANIFEST_SCHEMA_V2:
            required = {
                "--helmet-target": args.helmet_target,
                "--helmet-report": args.helmet_report,
                "--helmet-cases": args.helmet_cases,
                "--freeze-manifest": args.freeze_manifest,
                "--expected-helmet-target-artifact-sha256": (
                    args.expected_helmet_target_artifact_sha256
                ),
                "--expected-helmet-report-sha256": args.expected_helmet_report_sha256,
                "--expected-helmet-cases-sha256": args.expected_helmet_cases_sha256,
            }
            missing = [name for name, value in required.items() if value is None]
            if missing:
                raise ValueError(f"v2 requires {', '.join(missing)}")
            manifest = build_final_manifest_v2(
                ruler_path=args.ruler,
                helmet_target_path=args.helmet_target,
                helmet_report_path=args.helmet_report,
                controls_path=args.controls,
                ruler_cases_path=args.ruler_cases,
                helmet_cases_path=args.helmet_cases,
                helmet_freeze_manifest_path=args.freeze_manifest,
                method_lock_path=args.method_lock,
                method_amendment_paths=args.method_amendment,
                expected_ruler_artifact_sha256=args.expected_ruler_artifact_sha256,
                expected_helmet_target_artifact_sha256=(
                    args.expected_helmet_target_artifact_sha256
                ),
                expected_helmet_report_sha256=args.expected_helmet_report_sha256,
                expected_controls_artifact_sha256=(
                    args.expected_controls_artifact_sha256
                ),
                expected_ruler_cases_sha256=args.expected_ruler_cases_sha256,
                expected_helmet_cases_sha256=args.expected_helmet_cases_sha256,
                expected_helmet_freeze_manifest_sha256=(
                    args.expected_freeze_manifest_sha256
                ),
                expected_method_lock_sha256=args.expected_method_lock_sha256,
                expected_method_amendment_sha256s=(
                    args.expected_method_amendment_sha256
                ),
                native_peak_gpu_memory_gib=args.native_peak_gpu_memory_gib,
                mapped_peak_gpu_memory_gib=args.mapped_peak_gpu_memory_gib,
                regression_tests_passed=args.regression_tests_passed,
                development_path=args.longbench,
                development_cases_path=args.development_cases,
                expected_development_artifact_sha256=(
                    args.expected_longbench_artifact_sha256
                ),
                expected_development_cases_sha256=(
                    args.expected_development_cases_sha256
                ),
            )
        else:
            required = {
                "--longbench": args.longbench,
                "--longbench-cases": args.longbench_cases,
                "--calibration-cases": args.calibration_cases,
                "--freeze-manifest": args.freeze_manifest,
                "--expected-longbench-artifact-sha256": (
                    args.expected_longbench_artifact_sha256
                ),
                "--expected-longbench-cases-sha256": (
                    args.expected_longbench_cases_sha256
                ),
                "--expected-calibration-cases-sha256": (
                    args.expected_calibration_cases_sha256
                ),
            }
            missing = [name for name, value in required.items() if value is None]
            if missing:
                raise ValueError(f"v1 requires {', '.join(missing)}")
            manifest = build_final_manifest(
                ruler_path=args.ruler,
                longbench_path=args.longbench,
                controls_path=args.controls,
                ruler_cases_path=args.ruler_cases,
                longbench_cases_path=args.longbench_cases,
                calibration_cases_path=args.calibration_cases,
                development_cases_path=args.development_cases,
                freeze_manifest_path=args.freeze_manifest,
                method_lock_path=args.method_lock,
                method_amendment_paths=args.method_amendment,
                expected_ruler_artifact_sha256=args.expected_ruler_artifact_sha256,
                expected_longbench_artifact_sha256=(
                    args.expected_longbench_artifact_sha256
                ),
                expected_controls_artifact_sha256=(
                    args.expected_controls_artifact_sha256
                ),
                expected_ruler_cases_sha256=args.expected_ruler_cases_sha256,
                expected_longbench_cases_sha256=args.expected_longbench_cases_sha256,
                expected_calibration_cases_sha256=(
                    args.expected_calibration_cases_sha256
                ),
                expected_development_cases_sha256=(
                    args.expected_development_cases_sha256
                ),
                expected_freeze_manifest_sha256=args.expected_freeze_manifest_sha256,
                expected_method_lock_sha256=args.expected_method_lock_sha256,
                expected_method_amendment_sha256s=(
                    args.expected_method_amendment_sha256
                ),
                native_peak_gpu_memory_gib=args.native_peak_gpu_memory_gib,
                mapped_peak_gpu_memory_gib=args.mapped_peak_gpu_memory_gib,
                native_end_to_end_median_ms=args.native_end_to_end_median_ms,
                mapped_end_to_end_median_ms=args.mapped_end_to_end_median_ms,
                regression_tests_passed=args.regression_tests_passed,
            )
    except ValueError as exc:
        print(json.dumps({"built": False, "error": str(exc)}, sort_keys=True))
        return 1
    write_json_atomic(args.output, manifest)
    print(
        json.dumps(
            {
                "built": True,
                "output": str(args.output),
                "schema_version": manifest["schema_version"],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
