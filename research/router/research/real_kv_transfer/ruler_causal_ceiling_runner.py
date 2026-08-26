# pyright: reportMissingImports=false, reportUnknownMemberType=false, reportPrivateUsage=false
"""Real-checkpoint RULER runner for the partial-recomputation causal ceiling.

This is deliberately an operational causal upper bound, not a deployable transfer
candidate.  For every requested target boundary it combines mapped lower-layer KV
with the exact native target hidden state at that boundary, then executes the real
target decoder suffix.  The exact hidden state requires a native target prefill and
is not available to a deployed cross-model cache-transfer system.
"""

from __future__ import annotations

import argparse
import json
import os
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .functional_benchmark_runner import extract_final_response, file_sha256
from .hidden_anchor import execute_target_suffix_layers
from .mapper import TransferMapArtifact, load_mapper_artifact, map_source_cache_to_target_cache
from .modeling import PinnedCheckpoint, QwenRotaryAdapter, infer_model_shape, load_pinned_checkpoint
from .pipeline import _model_device, _runtime_dtype, _torch
from .residual_rollout import _cache_to_device, _source_cache_rope_for_device
from .ruler_recall import (
    RESULT_SCHEMA,
    _score as _score_response,
    atomic_write_json,
    read_jsonl,
    validate_cases,
)
from .ruler_recall_runner import (
    DEFAULT_MAX_NEW_TOKENS,
    _consume_probe,
    _eos_token_ids,
    _greedy_generate,
    _package_version,
    _prefill,
    _require_evaluation_compatibility,
    _require_tokenizer_identity,
    _result_row,
    _shuffle_cache,
    _stable_seed,
    canonical_token_ids,
    needle_normalized_positions,
    token_ids_sha256,
)

RUNNER_SCHEMA = "kv-transfer-ruler-causal-ceiling-runner/v1"
REPORT_SCHEMA = "kv-transfer-ruler-causal-ceiling-report/v1"
INTERPRETATION = (
    "Operational causal ceiling using exact native-8B boundary hidden states; "
    "not a deployable candidate."
)
NATIVE8_VARIANT = "native8"
RIDGE_VARIANT = "ridge"
NO_CONTEXT_VARIANT = "no_context"
SHUFFLED_CACHE_VARIANT = "shuffled_cache"
NATIVE32_VARIANT = "native32"
CONTROL_VARIANTS = (
    NATIVE8_VARIANT,
    RIDGE_VARIANT,
    NO_CONTEXT_VARIANT,
    SHUFFLED_CACHE_VARIANT,
)
_HEX40 = re.compile(r"[0-9a-f]{40}")
_HEX64 = re.compile(r"[0-9a-f]{64}")


def ceiling_variant(boundary: int) -> str:
    """Return the stable per-boundary result key used for resumable JSONL."""

    return f"operational_causal_ceiling_b{int(boundary):02d}"


def parse_boundaries(value: str | Sequence[int]) -> tuple[int, ...]:
    """Parse a comma-separated CLI value or validate an integer sequence."""

    raw: Sequence[Any]
    if isinstance(value, str):
        raw = [item.strip() for item in value.split(",") if item.strip()]
        if not raw:
            raise ValueError("boundaries must contain at least one integer")
    else:
        raw = value
    try:
        boundaries = tuple(int(item) for item in raw)
    except (TypeError, ValueError) as exc:
        raise ValueError("boundaries must be comma-separated integers") from exc
    if not boundaries:
        raise ValueError("boundaries must contain at least one integer")
    if len(set(boundaries)) != len(boundaries):
        raise ValueError("boundaries must not contain duplicates")
    if any(boundary < 0 for boundary in boundaries):
        raise ValueError("boundaries must be non-negative")
    return boundaries


def _variants(boundaries: Sequence[int], *, include_native32: bool) -> tuple[str, ...]:
    controls = CONTROL_VARIANTS + ((NATIVE32_VARIANT,) if include_native32 else ())
    return controls + tuple(ceiling_variant(boundary) for boundary in boundaries)


def _validate_boundaries(boundaries: Sequence[int], target_depth: int) -> tuple[int, ...]:
    parsed = parse_boundaries(boundaries)
    if any(boundary >= target_depth for boundary in parsed):
        raise ValueError(
            "boundaries must be in "
            f"[0, {target_depth - 1}] so at least one real suffix layer executes"
        )
    return parsed


def _validate_pin(label: str, model_id: str, revision: str) -> None:
    if not model_id.strip():
        raise ValueError(f"{label} model_id must not be empty")
    if not _HEX40.fullmatch(revision):
        raise ValueError(f"{label} revision must be an immutable 40-character commit SHA")


def _validate_mapper_pin(path: Path, expected_sha256: str) -> str:
    if not _HEX64.fullmatch(expected_sha256):
        raise ValueError("mapper_sha256 must be a lowercase 64-character SHA-256")
    observed = file_sha256(path)
    if observed != expected_sha256:
        raise ValueError(
            f"mapper SHA-256 mismatch: expected {expected_sha256}, observed {observed}"
        )
    return observed


def _hidden_states(output: Any, *, target_depth: int) -> tuple[Any, ...]:
    hidden = getattr(output, "hidden_states", None)
    if not isinstance(hidden, (tuple, list)) or len(hidden) < target_depth + 1:
        raise RuntimeError(
            f"target prefill returned {0 if hidden is None else len(hidden)} hidden states; "
            f"expected at least {target_depth + 1}"
        )
    return tuple(hidden)


def _base_provenance(
    *,
    source_model_id: str,
    source_revision: str,
    target_model_id: str,
    target_revision: str,
    mapper_path: str,
    mapper_sha256: str,
    runtime_dtype: str,
    attention_implementation: str,
    torch_version: str,
    transformers_version: str,
    max_new_tokens: int,
    boundaries: Sequence[int],
    include_native32: bool,
    source_device: str,
    target_device: str,
    shuffle_seed: int,
) -> dict[str, Any]:
    return {
        "runner_schema_version": RUNNER_SCHEMA,
        "interpretation": INTERPRETATION,
        "deployable_candidate": False,
        "source_model_id": source_model_id,
        "source_revision": source_revision,
        "target_model_id": target_model_id,
        "target_revision": target_revision,
        "mapper_path": mapper_path,
        "mapper_sha256": mapper_sha256,
        "runtime_dtype": runtime_dtype,
        "attention_implementation": attention_implementation,
        "torch_version": torch_version,
        "transformers_version": transformers_version,
        "max_new_tokens": int(max_new_tokens),
        "decoding": "greedy",
        "boundaries": [int(boundary) for boundary in boundaries],
        "include_native32": bool(include_native32),
        "source_device": source_device,
        "target_device": target_device,
        "shuffle_seed": int(shuffle_seed),
    }


def _native32_result_row(
    *,
    case_id: str,
    tokenizer: Any,
    model: Any,
    generated: Sequence[int],
    max_new_tokens: int,
    prefix_count: int,
    probe_count: int,
    prefix_hash: str,
    probe_hash: str,
    positions: Sequence[float],
    provenance: Mapping[str, Any],
) -> dict[str, Any]:
    """Build the optional source-native row without pretending caches are comparable."""

    generated_ids = [int(token) for token in generated]
    eos = _eos_token_ids(tokenizer, model)
    return {
        "schema_version": RESULT_SCHEMA,
        "case_id": case_id,
        "variant": NATIVE32_VARIANT,
        "response": extract_final_response(tokenizer, generated_ids),
        "first_token_id": generated_ids[0] if generated_ids else None,
        "continuation_token_ids": generated_ids,
        "generation_truncated": bool(
            len(generated_ids) == max_new_tokens
            and (not generated_ids or generated_ids[-1] not in eos)
        ),
        "prefix_token_count": prefix_count,
        "probe_token_count": probe_count,
        "prefix_token_sha256": prefix_hash,
        "probe_token_sha256": probe_hash,
        "needle_normalized_positions": list(positions),
        "first_token_kl": None,
        "kl32": None,
        "first_token_top1_agreement": None,
        "continuation_token_agreement": None,
        "fidelity_reference": None,
        "control_alias": "native Qwen3-32B",
        "boundary": None,
        **provenance,
    }


def _validate_resume(
    rows: Sequence[Mapping[str, Any]],
    *,
    cases: Sequence[Mapping[str, Any]],
    variants: Sequence[str],
    provenance: Mapping[str, Any],
) -> dict[tuple[str, str], dict[str, Any]]:
    case_ids = {str(case["id"]) for case in cases}
    allowed = set(variants)
    boundary_by_variant = {
        variant: int(variant.rsplit("b", 1)[1])
        for variant in variants
        if variant.startswith("operational_causal_ceiling_b")
    }
    indexed: dict[tuple[str, str], dict[str, Any]] = {}
    for row in rows:
        key = (str(row.get("case_id")), str(row.get("variant")))
        if key in indexed:
            raise ValueError(f"cannot resume: duplicate result for {key[0]}/{key[1]}")
        if key[0] not in case_ids or key[1] not in allowed:
            raise ValueError(f"cannot resume: unexpected result for {key[0]}/{key[1]}")
        if row.get("schema_version") != RESULT_SCHEMA:
            raise ValueError("cannot resume: unsupported result schema_version")
        if not isinstance(row.get("response"), str) or not isinstance(
            row.get("generation_truncated"), bool
        ):
            raise ValueError(
                f"cannot resume: {key[0]}/{key[1]} has an invalid response row"
            )
        expected_boundary = boundary_by_variant.get(key[1])
        if row.get("boundary") != expected_boundary:
            raise ValueError(
                f"cannot resume: {key[0]}/{key[1]} has boundary={row.get('boundary')!r}, "
                f"expected {expected_boundary!r}"
            )
        for field, expected in provenance.items():
            if row.get(field) != expected:
                raise ValueError(
                    f"cannot resume: {key[0]}/{key[1]} has {field}={row.get(field)!r}, "
                    f"expected {expected!r}"
                )
        indexed[key] = dict(row)
    return indexed


def _validate_case_resume(
    indexed: Mapping[tuple[str, str], Mapping[str, Any]],
    *,
    case_id: str,
    variants: Sequence[str],
    prefix_hash: str,
    probe_hash: str,
    positions: Sequence[float],
) -> None:
    signature = (prefix_hash, probe_hash, [float(value) for value in positions])
    for variant in variants:
        row = indexed.get((case_id, variant))
        if row is None:
            continue
        observed = (
            row.get("prefix_token_sha256"),
            row.get("probe_token_sha256"),
            [float(value) for value in row.get("needle_normalized_positions", [])],
        )
        if observed != signature:
            raise ValueError(
                f"cannot resume: {case_id}/{variant} token hashes or needle positions changed"
            )


def _ordered_rows(
    cases: Sequence[Mapping[str, Any]],
    indexed: Mapping[tuple[str, str], Mapping[str, Any]],
    variants: Sequence[str],
) -> list[dict[str, Any]]:
    return [
        dict(indexed[(str(case["id"]), variant)])
        for case in cases
        for variant in variants
        if (str(case["id"]), variant) in indexed
    ]


def _write_jsonl_atomic(
    path: Path,
    cases: Sequence[Mapping[str, Any]],
    indexed: Mapping[tuple[str, str], Mapping[str, Any]],
    variants: Sequence[str],
) -> None:
    rows = _ordered_rows(cases, indexed, variants)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )
    temporary.replace(path)


def _row_metadata(variant: str, boundary: int | None) -> dict[str, Any]:
    aliases = {
        NATIVE8_VARIANT: "native Qwen3-8B",
        RIDGE_VARIANT: "full ridge-mapped cache",
        NO_CONTEXT_VARIANT: "query without cached context",
        SHUFFLED_CACHE_VARIANT: "native-8B cache with independently shuffled values",
    }
    return {
        "boundary": boundary,
        "control_alias": aliases.get(variant),
        "causal_ceiling": boundary is not None,
        "exact_native_boundary_hidden": boundary is not None,
    }


def run_cases(
    *,
    cases: Sequence[Mapping[str, Any]],
    results_path: Path,
    source_model: Any,
    target_model: Any,
    source_tokenizer: Any,
    target_tokenizer: Any,
    mapper: TransferMapArtifact,
    source_rope: Any,
    target_rope: Any,
    boundaries: Sequence[int],
    source_model_id: str,
    source_revision: str,
    target_model_id: str,
    target_revision: str,
    mapper_path: str,
    mapper_sha256: str,
    runtime_dtype: str = "unknown",
    attention_implementation: str = "unknown",
    torch_version: str = "unknown",
    transformers_version: str = "unknown",
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    include_native32: bool = False,
    shuffle_seed: int = 0,
) -> list[dict[str, Any]]:
    """Execute controls and exact-hidden causal ceilings on frozen RULER cases."""

    validate_cases(cases)
    if max_new_tokens <= 0:
        raise ValueError("max_new_tokens must be positive")
    _validate_pin("source", source_model_id, source_revision)
    _validate_pin("target", target_model_id, target_revision)
    if not _HEX64.fullmatch(mapper_sha256):
        raise ValueError("mapper_sha256 must be a lowercase 64-character SHA-256")
    _require_tokenizer_identity(source_tokenizer, target_tokenizer)
    _source_shape, target_shape = _require_evaluation_compatibility(
        source_model,
        target_model,
        mapper=mapper,
        residual=None,
        source_model_id=source_model_id,
        source_revision=source_revision,
        target_model_id=target_model_id,
        target_revision=target_revision,
        residual_base_mode=None,
        residual_feature_mode=None,
    )
    boundaries = _validate_boundaries(boundaries, target_shape.layers)
    variants = _variants(boundaries, include_native32=include_native32)

    source_model.eval()
    target_model.eval()
    source_device_obj = _model_device(source_model)
    target_device_obj = _model_device(target_model)
    provenance = _base_provenance(
        source_model_id=source_model_id,
        source_revision=source_revision,
        target_model_id=target_model_id,
        target_revision=target_revision,
        mapper_path=mapper_path,
        mapper_sha256=mapper_sha256,
        runtime_dtype=runtime_dtype,
        attention_implementation=attention_implementation,
        torch_version=torch_version,
        transformers_version=transformers_version,
        max_new_tokens=max_new_tokens,
        boundaries=boundaries,
        include_native32=include_native32,
        source_device=str(source_device_obj),
        target_device=str(target_device_obj),
        shuffle_seed=shuffle_seed,
    )
    existing = read_jsonl(results_path) if results_path.exists() else []
    indexed = _validate_resume(
        existing, cases=cases, variants=variants, provenance=provenance
    )
    mapping_source_rope = _source_cache_rope_for_device(
        source_model=source_model,
        target_model=target_model,
        source_rope=source_rope,
        target_rope=target_rope,
        source_device=str(source_device_obj),
        target_device=str(target_device_obj),
    )
    torch = _torch()

    for case in cases:
        case_id = str(case["id"])
        source_prefix_ids, source_probe_ids = canonical_token_ids(source_tokenizer, case)
        target_prefix_ids, target_probe_ids = canonical_token_ids(target_tokenizer, case)
        if source_prefix_ids != target_prefix_ids or source_probe_ids != target_probe_ids:
            raise ValueError(f"{case_id}: source and target raw token IDs differ")
        prefix_hash = token_ids_sha256(target_prefix_ids)
        probe_hash = token_ids_sha256(target_probe_ids)
        positions = needle_normalized_positions(target_tokenizer, case)
        _validate_case_resume(
            indexed,
            case_id=case_id,
            variants=variants,
            prefix_hash=prefix_hash,
            probe_hash=probe_hash,
            positions=positions,
        )
        pending = [variant for variant in variants if (case_id, variant) not in indexed]
        if not pending:
            continue
        needs_ceiling = any(
            variant.startswith("operational_causal_ceiling_b") for variant in pending
        )

        target_prefix = torch.tensor(
            [target_prefix_ids], device=target_device_obj, dtype=torch.long
        )
        target_probe = torch.tensor(
            [target_probe_ids], device=target_device_obj, dtype=torch.long
        )
        no_context_ids = [
            int(token)
            for token in target_tokenizer.encode(
                str(case["probe"]), add_special_tokens=True
            )
        ]
        no_context = torch.tensor(
            [no_context_ids], device=target_device_obj, dtype=torch.long
        )

        with torch.inference_mode():
            target_output = target_model(
                input_ids=target_prefix,
                use_cache=True,
                output_hidden_states=needs_ceiling,
            )
        target_prefix_cache = target_output.past_key_values
        target_hidden = (
            _hidden_states(target_output, target_depth=target_shape.layers)
            if needs_ceiling
            else None
        )
        native_state = _consume_probe(target_model, target_probe, target_prefix_cache)
        native_generated = _greedy_generate(
            target_model,
            native_state[0],
            native_state[1],
            tokenizer=target_tokenizer,
            max_new_tokens=max_new_tokens,
        )

        needs_mapping = RIDGE_VARIANT in pending or needs_ceiling
        needs_source = needs_mapping or NATIVE32_VARIANT in pending
        source_prefix = source_probe = source_output = source_cache = None
        mapped_cache = None
        if needs_source:
            source_prefix = torch.tensor(
                [source_prefix_ids], device=source_device_obj, dtype=torch.long
            )
            source_probe = torch.tensor(
                [source_probe_ids], device=source_device_obj, dtype=torch.long
            )
            with torch.inference_mode():
                source_output = source_model(input_ids=source_prefix, use_cache=True)
            source_cache = source_output.past_key_values
            if needs_mapping:
                target_source_cache = _cache_to_device(source_cache, target_device_obj)
                cache_positions = torch.arange(
                    len(source_prefix_ids), device=target_device_obj, dtype=torch.long
                )
                mapped_layers = map_source_cache_to_target_cache(
                    target_source_cache,
                    mapper,
                    positions=cache_positions,
                    source_rope=mapping_source_rope,
                    target_rope=target_rope,
                )
                if len(mapped_layers) != target_shape.layers:
                    raise ValueError(
                        f"mapped cache has {len(mapped_layers)} layers, "
                        f"expected {target_shape.layers}"
                    )
                mapped_cache = tuple(
                    (layer.keys, layer.values) for layer in mapped_layers
                )

        def save_target_row(
            variant: str, state: tuple[Any, Any], *, boundary: int | None = None
        ) -> None:
            generated = (
                native_generated
                if variant == NATIVE8_VARIANT
                else _greedy_generate(
                    target_model,
                    state[0],
                    state[1],
                    tokenizer=target_tokenizer,
                    max_new_tokens=max_new_tokens,
                )
            )
            row = _result_row(
                case_id=case_id,
                variant=variant,
                tokenizer=target_tokenizer,
                model=target_model,
                generated=generated,
                native_generated=native_generated,
                native_logits=native_state[0],
                candidate_logits=state[0],
                native_cache=native_state[1],
                candidate_cache=state[1],
                max_new_tokens=max_new_tokens,
                prefix_count=len(target_prefix_ids),
                probe_count=len(target_probe_ids),
                prefix_hash=prefix_hash,
                probe_hash=probe_hash,
                positions=positions,
                provenance={**provenance, **_row_metadata(variant, boundary)},
            )
            indexed[(case_id, variant)] = row
            _write_jsonl_atomic(results_path, cases, indexed, variants)

        if NATIVE8_VARIANT in pending:
            save_target_row(NATIVE8_VARIANT, native_state)
        if RIDGE_VARIANT in pending:
            if mapped_cache is None:
                raise RuntimeError("ridge control requires a mapped cache")
            save_target_row(
                RIDGE_VARIANT,
                _consume_probe(target_model, target_probe, mapped_cache),
            )
        if NO_CONTEXT_VARIANT in pending:
            save_target_row(NO_CONTEXT_VARIANT, _prefill(target_model, no_context))
        if SHUFFLED_CACHE_VARIANT in pending:
            shuffled = _shuffle_cache(
                target_prefix_cache,
                seed=_stable_seed(case_id, shuffle_seed),
                device=target_device_obj,
            )
            save_target_row(
                SHUFFLED_CACHE_VARIANT,
                _consume_probe(target_model, target_probe, shuffled),
            )
        if NATIVE32_VARIANT in pending:
            if source_probe is None or source_cache is None:
                raise RuntimeError("native32 control requires a source prefill")
            source_state = _consume_probe(source_model, source_probe, source_cache)
            source_generated = _greedy_generate(
                source_model,
                source_state[0],
                source_state[1],
                tokenizer=source_tokenizer,
                max_new_tokens=max_new_tokens,
            )
            row = _native32_result_row(
                case_id=case_id,
                tokenizer=source_tokenizer,
                model=source_model,
                generated=source_generated,
                max_new_tokens=max_new_tokens,
                prefix_count=len(source_prefix_ids),
                probe_count=len(source_probe_ids),
                prefix_hash=prefix_hash,
                probe_hash=probe_hash,
                positions=positions,
                provenance=provenance,
            )
            indexed[(case_id, NATIVE32_VARIANT)] = row
            _write_jsonl_atomic(results_path, cases, indexed, variants)

        prefix_positions = torch.arange(
            len(target_prefix_ids), device=target_device_obj, dtype=torch.long
        )
        for boundary in boundaries:
            variant = ceiling_variant(boundary)
            if variant not in pending:
                continue
            if mapped_cache is None or target_hidden is None:
                raise RuntimeError("causal ceiling requires mapped KV and native hidden states")
            suffix = execute_target_suffix_layers(
                target_model,
                boundary_hidden=target_hidden[boundary].detach(),
                lower_cache=mapped_cache[:boundary],
                boundary=boundary,
                attention_mask=torch.ones_like(target_prefix),
                cache_position=prefix_positions,
                position_ids=prefix_positions.unsqueeze(0),
            )
            save_target_row(
                variant,
                _consume_probe(target_model, target_probe, suffix.cache),
                boundary=boundary,
            )

        # Drop all long-context tensors before beginning the next frozen case.
        target_output = target_prefix_cache = target_hidden = native_state = None
        source_output = source_cache = mapped_cache = None
        target_prefix = target_probe = no_context = source_prefix = source_probe = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    rows = _ordered_rows(cases, indexed, variants)
    expected_count = len(cases) * len(variants)
    if len(rows) != expected_count:
        raise RuntimeError(f"incomplete result set: expected {expected_count}, found {len(rows)}")
    return rows


def score_results(
    cases: Sequence[Mapping[str, Any]],
    rows: Sequence[Mapping[str, Any]],
    *,
    boundaries: Sequence[int],
    include_native32: bool,
) -> dict[str, Any]:
    """Apply canonical RULER answer parsing/scoring and select the best ceiling."""

    validate_cases(cases)
    boundaries = parse_boundaries(boundaries)
    variants = _variants(boundaries, include_native32=include_native32)
    boundary_by_variant = {
        ceiling_variant(boundary): boundary for boundary in boundaries
    }
    by_case = {str(case["id"]): case for case in cases}
    seen: set[tuple[str, str]] = set()
    scored: list[dict[str, Any]] = []
    for row in rows:
        case_id, variant = str(row.get("case_id")), str(row.get("variant"))
        key = (case_id, variant)
        if key in seen:
            raise ValueError(f"duplicate result for {case_id}/{variant}")
        seen.add(key)
        if case_id not in by_case or variant not in variants:
            raise ValueError(f"unexpected result for {case_id}/{variant}")
        if row.get("schema_version") != RESULT_SCHEMA:
            raise ValueError(f"{case_id}/{variant}: unsupported result schema")
        response = row.get("response")
        if not isinstance(response, str):
            raise ValueError(f"{case_id}/{variant}: response must be a string")
        expected_boundary = boundary_by_variant.get(variant)
        if row.get("boundary") != expected_boundary:
            raise ValueError(
                f"{case_id}/{variant}: boundary={row.get('boundary')!r}, "
                f"expected {expected_boundary!r}"
            )
        case = by_case[case_id]
        scored.append(
            {
                "case_id": case_id,
                "variant": variant,
                "boundary": row.get("boundary"),
                "task": case["task"],
                "context_length": case["context_length"],
                **_score_response(case["expected_answer_atoms"], response),
            }
        )
    missing = [
        f"{case_id}/{variant}"
        for case_id in by_case
        for variant in variants
        if (case_id, variant) not in seen
    ]
    if missing:
        raise ValueError(f"missing result rows: {missing[:5]}{'...' if len(missing) > 5 else ''}")

    summaries: list[dict[str, Any]] = []
    for variant in variants:
        subset = [row for row in scored if row["variant"] == variant]
        summaries.append(
            {
                "variant": variant,
                "boundary": subset[0]["boundary"] if subset else None,
                "count": len(subset),
                "exact_set_match": sum(bool(row["exact_set_match"]) for row in subset)
                / len(subset),
                "precision": sum(float(row["precision"]) for row in subset) / len(subset),
                "recall": sum(float(row["recall"]) for row in subset) / len(subset),
                "f1": sum(float(row["f1"]) for row in subset) / len(subset),
                "official_ruler_containment_score": sum(
                    float(row["official_ruler_containment_score"]) for row in subset
                )
                / len(subset),
                "hallucinated_count": sum(int(row["hallucinated_count"]) for row in subset),
                "missing_count": sum(int(row["missing_count"]) for row in subset),
            }
        )
    ceilings = [summary for summary in summaries if summary["boundary"] is not None]
    selected = max(
        ceilings,
        key=lambda row: (
            float(row["f1"]),
            float(row["official_ruler_containment_score"]),
            int(row["boundary"]),
        ),
    )
    return {
        "schema_version": REPORT_SCHEMA,
        "interpretation": INTERPRETATION,
        "deployable_candidate": False,
        "case_count": len(cases),
        "boundaries": [int(boundary) for boundary in boundaries],
        "selection_rule": (
            "maximum canonical macro exact-set F1, then RULER containment, then largest "
            "boundary (least suffix recomputation)"
        ),
        "selected_boundary": int(selected["boundary"]),
        "selected_variant": selected["variant"],
        "summaries": summaries,
        "per_example": scored,
    }


def run_from_checkpoints(
    *,
    config_path: Path,
    mapper_path: Path,
    mapper_sha256: str,
    cases_path: Path,
    results_path: Path,
    boundaries: Sequence[int],
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    source_device: str | None = None,
    target_device: str | None = None,
    include_native32: bool = False,
    shuffle_seed: int = 0,
) -> list[dict[str, Any]]:
    """Load immutable real checkpoints and execute the causal-ceiling selection."""

    from .config import load_config

    config = load_config(config_path)
    if config.runtime is None:
        raise ValueError("real-checkpoint causal-ceiling runner requires runtime config")
    _validate_pin("source", config.source.model_id, config.source.revision)
    _validate_pin("target", config.target.model_id, config.target.revision)
    if config.source.model_id != "Qwen/Qwen3-32B" or config.target.model_id != "Qwen/Qwen3-8B":
        raise ValueError("this focused runner requires Qwen/Qwen3-32B -> Qwen/Qwen3-8B")
    observed_mapper_sha256 = _validate_mapper_pin(mapper_path, mapper_sha256)
    source_device = source_device or config.runtime.device
    target_device = target_device or config.runtime.device
    common = {
        "cache_dir": os.environ.get("HF_HUB_CACHE"),
        "token": os.environ.get("HF_TOKEN"),
        "torch_dtype": config.runtime.dtype,
        "local_files_only": config.runtime.local_files_only,
        "extra_model_kwargs": {
            "attn_implementation": config.runtime.attention_implementation
        },
    }
    source_loaded = load_pinned_checkpoint(
        PinnedCheckpoint(config.source.model_id, config.source.revision),
        device_map={"": source_device},
        **common,
    )
    target_loaded = load_pinned_checkpoint(
        PinnedCheckpoint(config.target.model_id, config.target.revision),
        device_map={"": target_device},
        **common,
    )
    source_shape = infer_model_shape(source_loaded.model.config)
    target_shape = infer_model_shape(target_loaded.model.config)
    if source_shape.layers != 64 or target_shape.layers != 36:
        raise ValueError(
            "expected real Qwen3 32B/8B depths 64/36, got "
            f"{source_shape.layers}/{target_shape.layers}"
        )
    target_device_obj = _model_device(target_loaded.model)
    mapper = load_mapper_artifact(
        mapper_path, device=str(target_device_obj), dtype=_runtime_dtype(config)
    )
    cases = read_jsonl(cases_path)
    validate_cases(cases)
    torch = _torch()
    torch.manual_seed(config.runtime.seed)
    return run_cases(
        cases=cases,
        results_path=results_path,
        source_model=source_loaded.model,
        target_model=target_loaded.model,
        source_tokenizer=source_loaded.tokenizer,
        target_tokenizer=target_loaded.tokenizer,
        mapper=mapper,
        source_rope=QwenRotaryAdapter(source_loaded.model),
        target_rope=QwenRotaryAdapter(target_loaded.model),
        boundaries=boundaries,
        source_model_id=config.source.model_id,
        source_revision=config.source.revision,
        target_model_id=config.target.model_id,
        target_revision=config.target.revision,
        mapper_path=str(mapper_path.resolve()),
        mapper_sha256=observed_mapper_sha256,
        runtime_dtype=config.runtime.dtype,
        attention_implementation=config.runtime.attention_implementation,
        torch_version=str(torch.__version__),
        transformers_version=_package_version("transformers"),
        max_new_tokens=max_new_tokens,
        include_native32=include_native32,
        shuffle_seed=shuffle_seed,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run the non-deployable exact-hidden RULER causal ceiling for Qwen3-32B -> 8B"
        )
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/kv-transfer/qwen3-32b-to-8b.yaml"),
    )
    parser.add_argument("--mapper", type=Path, required=True)
    parser.add_argument(
        "--mapper-sha256",
        required=True,
        help="Required immutable SHA-256 pin for the mapper file",
    )
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--report", type=Path)
    parser.add_argument(
        "--boundaries",
        type=parse_boundaries,
        required=True,
        help="Comma-separated target layer boundaries in 0..35",
    )
    parser.add_argument("--max-new-tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS)
    parser.add_argument("--source-device", help="For example cuda:0")
    parser.add_argument("--target-device", help="For example cuda:1")
    parser.add_argument("--include-native32", action="store_true")
    parser.add_argument("--shuffle-seed", type=int, default=0)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        rows = run_from_checkpoints(
            config_path=args.config,
            mapper_path=args.mapper,
            mapper_sha256=args.mapper_sha256,
            cases_path=args.cases,
            results_path=args.results,
            boundaries=args.boundaries,
            max_new_tokens=args.max_new_tokens,
            source_device=args.source_device,
            target_device=args.target_device,
            include_native32=args.include_native32,
            shuffle_seed=args.shuffle_seed,
        )
        cases = read_jsonl(args.cases)
        report = score_results(
            cases,
            rows,
            boundaries=args.boundaries,
            include_native32=args.include_native32,
        )
        if args.report is not None:
            atomic_write_json(args.report, report)
    except (FileNotFoundError, ImportError, RuntimeError, ValueError) as exc:
        parser.exit(2, f"RULER causal-ceiling runner error: {exc}\n")
    print(
        json.dumps(
            {
                "complete": True,
                "deployable_candidate": False,
                "interpretation": INTERPRETATION,
                "case_count": len(cases),
                "result_count": len(rows),
                "selected_boundary": report["selected_boundary"],
                "results": str(args.results),
                "report": str(args.report) if args.report is not None else None,
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
