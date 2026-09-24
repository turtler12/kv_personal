# pyright: reportMissingImports=false, reportUnknownMemberType=false
"""Non-resident two-stage sparse-exact LongBench-v2 runner.

The source stage loads only Llama 8B and persists the exact selector result.  The
target stage loads only Llama 70B, validates that result, and performs native and
compact sparse-exact target prefills.  Splitting the stages changes residency,
not the algorithm or the constrained-choice scoring rule.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, cast

from .artifacts import sha256_file, write_json_atomic
from .llama_8b_to_70b_probe import (
    SOURCE_MODEL_ID,
    SOURCE_REVISION,
    TARGET_MODEL_ID,
    TARGET_REVISION,
    _load_model,
    _parse_max_memory,
)
from .llama_8b_to_70b_ruler import (
    DEFAULT_TARGET_MAX_MEMORY,
    _eos_token_ids,
    _state_with_first_token,
    _target_cuda_shards,
)
from .llama_8b_to_70b_saliency_longbench_v2 import (
    LONG_BENCH_SELECTION_MODES,
    SCHEMA_VERSION,
    _context_limit,
    _make_row,
    _prefill_cache_chunked,
    _score_prefix_attention_query_chunked,
    _state_with_split_positions,
    _timed,
    blend_choice_logprobs,
    effective_selected_token_budget,
    expand_positions_with_halo,
    extend_selector_scores_with_zero_tail,
    normalized_category_source_logit_weights,
    normalized_category_selected_token_fractions,
    parse_case_ids,
    parse_category_selection_modes,
    parse_category_selector_max_tokens,
    parse_category_selected_token_fractions,
    parse_category_source_logit_weights,
    read_cuda_peak_allocated,
    reset_cuda_peak_allocated,
    score_rows,
    select_hybrid_lexical_attention_blocks,
    select_pilot_cases,
    selection_mode_for_category,
    selector_max_tokens_for_category,
    selected_token_fraction_for_category,
    source_logit_weight_for_category,
    split_selector_query_tail,
    validate_adaptive_budget_config,
    validate_candidate_selected_positions,
    validate_category_selection_modes,
    validate_category_selector_budgets,
    validate_category_selected_token_fractions,
    validate_category_source_logit_weights,
    validate_hybrid_lexical_weight,
    validate_selector_query_tail_config,
    validate_source_logit_weight,
)
from .llama_8b_to_70b_attention_bridge import (
    select_attention_blocks,
    select_query_coverage_blocks,
)
from .llama_8b_to_70b_attention_longbench_v2 import parse_case, validate_config
from .llama_8b_to_70b_saliency_repair import prefill_selected_at_original_positions
from .longbench_v2_runner import _argmax_choice, _choice_token_ids, _encode_boundary
from .ruler_recall import read_jsonl
from .ruler_recall_runner import token_ids_sha256

SOURCE_SCHEMA_VERSION = "llama-8b-to-70b-sequential-longbench-v2-source/v2"
SEQUENTIAL_EXECUTION = "non_resident_source_then_target"
TARGET_DECODING = "constrained_choice_token_logits"
ATTENTION_QUERY_CHUNK_POLICY = "max_chunk_bounded_by_prefix_token_product"
ATTENTION_QUERY_CHUNK_TOKEN_CEILING = 400_000


def _normalized_memory(value: Mapping[Any, Any] | None) -> dict[str, Any] | None:
    if value is None:
        return None
    return dict(sorted((str(key), item) for key, item in value.items()))


def _model_max_memory(value: Mapping[str, Any] | None) -> dict[Any, Any] | None:
    """Restore integer CUDA keys after JSON-stable config normalization."""

    if value is None:
        return None
    return {
        int(key) if str(key).isdigit() else str(key): item
        for key, item in value.items()
    }


def _source_device_map(
    source_max_memory: Mapping[str, Any] | None,
) -> str | dict[str, str]:
    """Choose a placement consistent with the configured source CUDA budgets."""

    cuda_devices = sorted(
        int(key) for key in (source_max_memory or {}) if str(key).isdigit()
    )
    if len(cuda_devices) > 1:
        return "auto"
    device = cuda_devices[0] if cuda_devices else 0
    return {"": f"cuda:{device}"}


def build_method_config(
    *,
    cases_sha256: str,
    block_size: int,
    selected_token_budget: int,
    category_selector_max_tokens: Mapping[str, int] | None,
    selected_token_fraction: float | None,
    min_selected_token_budget: int,
    raw_head: int,
    raw_tail: int,
    attention_layer_count: int,
    prefill_chunk_size: int,
    attention_query_chunk_size: int,
    block_halo: int,
    selector_query_tail_tokens: int,
    selection_mode: str,
    hybrid_lexical_weight: float,
    source_logit_weight: float,
    category_source_logit_weights: Mapping[str, float] | None,
    category_selection_modes: Mapping[str, str] | None,
    pilot_limit: int | None,
    case_ids: Sequence[str] | None,
    source_nf4: bool,
    source_max_memory: Mapping[Any, Any] | None,
    category_selected_token_fractions: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Return the hash-bound v18-compatible sparse-exact method config."""

    return {
        "cases_sha256": cases_sha256,
        "block_size": block_size,
        "selected_token_budget": selected_token_budget,
        "selector_max_tokens": selected_token_budget,
        "category_selector_max_tokens": (
            None
            if category_selector_max_tokens is None
            else dict(sorted(category_selector_max_tokens.items()))
        ),
        "selected_token_fraction": selected_token_fraction,
        "category_selected_token_fractions": (
            normalized_category_selected_token_fractions(
                category_selected_token_fractions
            )
        ),
        "min_selected_token_budget": min_selected_token_budget,
        "effective_budget_policy": (
            "min(max_budget, document_tokens)"
            if selected_token_fraction is None
            and category_selected_token_fractions is None
            else "min(max_budget, document_tokens, max(min_budget, floor(document_tokens * fraction / block_size) * block_size))"
        ),
        "raw_head": raw_head,
        "raw_tail": raw_tail,
        "attention_layer_count": attention_layer_count,
        "prefill_chunk_size": prefill_chunk_size,
        "attention_query_chunk_size": attention_query_chunk_size,
        "attention_query_chunk_policy": ATTENTION_QUERY_CHUNK_POLICY,
        "attention_query_chunk_token_ceiling": ATTENTION_QUERY_CHUNK_TOKEN_CEILING,
        "block_halo": block_halo,
        "selector_query_tail_tokens": selector_query_tail_tokens,
        "cache_mode": "sparse_exact",
        "selection_mode": selection_mode,
        "hybrid_lexical_weight": hybrid_lexical_weight,
        "source_logit_weight": source_logit_weight,
        "category_source_logit_weights": normalized_category_source_logit_weights(
            category_source_logit_weights
        ),
        "category_selection_modes": (
            None
            if category_selection_modes is None
            else dict(sorted(category_selection_modes.items()))
        ),
        "pilot_limit": pilot_limit,
        "case_ids": list(case_ids) if case_ids is not None else None,
        "source_nf4": source_nf4,
        "source_max_memory": _normalized_memory(source_max_memory),
        "execution": SEQUENTIAL_EXECUTION,
    }


def validate_method_config(config: Mapping[str, Any]) -> None:
    validate_config(
        block_size=int(config["block_size"]),
        selected_token_budget=int(config["selected_token_budget"]),
        raw_head=int(config["raw_head"]),
        raw_tail=int(config["raw_tail"]),
        attention_layer_count=int(config["attention_layer_count"]),
    )
    validate_adaptive_budget_config(
        selected_token_budget=int(config["selected_token_budget"]),
        selected_token_fraction=cast(float | None, config["selected_token_fraction"]),
        min_selected_token_budget=int(config["min_selected_token_budget"]),
        raw_head=int(config["raw_head"]),
        raw_tail=int(config["raw_tail"]),
    )
    validate_category_selector_budgets(
        cast(Mapping[str, int] | None, config["category_selector_max_tokens"]),
        min_selected_token_budget=int(config["min_selected_token_budget"]),
        raw_head=int(config["raw_head"]),
        raw_tail=int(config["raw_tail"]),
    )
    validate_category_selected_token_fractions(
        cast(
            Mapping[str, float] | None,
            config["category_selected_token_fractions"],
        )
    )
    mode = str(config["selection_mode"])
    if mode not in LONG_BENCH_SELECTION_MODES:
        raise ValueError(f"selection_mode must be one of {LONG_BENCH_SELECTION_MODES}")
    validate_category_selection_modes(
        cast(Mapping[str, str] | None, config["category_selection_modes"])
    )
    validate_hybrid_lexical_weight(float(config["hybrid_lexical_weight"]))
    validate_source_logit_weight(float(config["source_logit_weight"]))
    validate_category_source_logit_weights(
        cast(Mapping[str, float] | None, config["category_source_logit_weights"])
    )
    validate_selector_query_tail_config(
        selector_query_tail_tokens=int(config["selector_query_tail_tokens"]),
        raw_tail=int(config["raw_tail"]),
        cache_mode="sparse_exact",
    )
    if int(config["prefill_chunk_size"]) <= 0:
        raise ValueError("prefill_chunk_size must be positive")
    if int(config["attention_query_chunk_size"]) <= 0:
        raise ValueError("attention_query_chunk_size must be positive")
    if config.get("attention_query_chunk_policy") != ATTENTION_QUERY_CHUNK_POLICY:
        raise ValueError("invalid attention query chunk policy")
    if (
        int(config.get("attention_query_chunk_token_ceiling", -1))
        != ATTENTION_QUERY_CHUNK_TOKEN_CEILING
    ):
        raise ValueError("invalid attention query chunk token ceiling")
    if int(config["block_halo"]) < 0:
        raise ValueError("block_halo must be non-negative")
    if config.get("cache_mode") != "sparse_exact":
        raise ValueError("sequential execution supports only sparse_exact")
    if config.get("execution") != SEQUENTIAL_EXECUTION:
        raise ValueError("invalid sequential execution identity")


def build_source_run_identity(
    *,
    cases_sha256: str,
    config: Mapping[str, Any],
    torch_version: str,
    transformers_version: str,
) -> dict[str, Any]:
    return {
        "cases_sha256": cases_sha256,
        "method_config_sha256": _json_sha256(config),
        "source": {
            "model_id": SOURCE_MODEL_ID,
            "revision": SOURCE_REVISION,
            "dtype": "bfloat16",
            "quantization": (
                "bitsandbytes-nf4-double-quant" if config["source_nf4"] else None
            ),
            "device_map": _source_device_map(
                cast(Mapping[str, Any] | None, config["source_max_memory"])
            ),
            "max_memory": config["source_max_memory"],
        },
        "target_contract": {
            "model_id": TARGET_MODEL_ID,
            "revision": TARGET_REVISION,
            "tokenizer_only": True,
        },
        "runtime": {
            "torch_version": torch_version,
            "transformers_version": transformers_version,
        },
    }


def _json_sha256(value: Any) -> str:
    import hashlib

    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def build_native_baseline_identity(
    *,
    cases_sha256: str,
    case_ids: Sequence[str],
    prefill_chunk_size: int,
    target_max_memory: Mapping[Any, Any],
    torch_version: str,
    transformers_version: str,
) -> dict[str, Any]:
    """Return the candidate-independent identity of target-native execution."""

    return {
        "cases_sha256": cases_sha256,
        "case_ids": list(case_ids),
        "target": {
            "model_id": TARGET_MODEL_ID,
            "revision": TARGET_REVISION,
            "quantization": "bitsandbytes-nf4-double-quant",
            "device_map": "auto",
            "minimum_cuda_shards": 2,
            "max_memory": _normalized_memory(target_max_memory),
        },
        "decoding": TARGET_DECODING,
        "prefill_chunk_size": prefill_chunk_size,
        "runtime": {
            "torch_version": torch_version,
            "transformers_version": transformers_version,
        },
    }


def compose_candidate_ttft(
    source_phase_timings_ms: Mapping[str, float],
    target_phase_timings_ms: Mapping[str, float],
) -> float:
    values = [
        float(value)
        for value in (
            *source_phase_timings_ms.values(),
            *target_phase_timings_ms.values(),
        )
    ]
    if any(value < 0.0 for value in values):
        raise ValueError("phase timings must be non-negative")
    return sum(values)


def effective_attention_query_chunk_size(
    *, prefix_token_count: int, configured_max_chunk_size: int
) -> int:
    """Bound query chunks so prefix-token attention intermediates stay stable-sized."""

    if prefix_token_count <= 0:
        raise ValueError("prefix_token_count must be positive")
    if configured_max_chunk_size <= 0:
        raise ValueError("configured_max_chunk_size must be positive")
    ceiling_limited = ATTENTION_QUERY_CHUNK_TOKEN_CEILING // prefix_token_count
    return max(1, min(configured_max_chunk_size, ceiling_limited))


def _merge_peak_memory(
    source: Mapping[str, int], target: Mapping[str, int]
) -> dict[str, int]:
    return {
        device: max(int(source.get(device, 0)), int(target.get(device, 0)))
        for device in sorted(set(source) | set(target))
    }


def _case_tokens(
    case: Mapping[str, Any], tokenizer: Any
) -> tuple[Any, list[int], list[int]]:
    parsed = parse_case(case)
    document, query = _encode_boundary(
        tokenizer,
        parsed.document_text,
        parsed.query_text,
        add_special_tokens=bool(case.get("tokenization_add_special_tokens", True)),
    )
    return parsed, document, query


def _is_helmet_case(case: Mapping[str, Any]) -> bool:
    return case.get("schema_version") == "kv-transfer-helmet-longqa-case/v1"


def _greedy_generate_at_split_positions(
    model: Any,
    logits: Any,
    cache: object,
    *,
    tokenizer: Any,
    max_new_tokens: int,
    original_next_position: int,
    compact_next_position: int,
) -> list[int]:
    """Greedily decode while keeping RoPE and compact-cache positions distinct."""

    import torch

    if max_new_tokens <= 0:
        raise ValueError("max_new_tokens must be positive")
    eos_ids = _eos_token_ids(tokenizer, model)
    generated: list[int] = []
    next_logits = logits
    next_cache = cache
    for offset in range(max_new_tokens):
        token_id = int(torch.argmax(next_logits, dim=-1).item())
        generated.append(token_id)
        if token_id in eos_ids:
            break
        token = torch.tensor([[token_id]], dtype=torch.long)
        next_logits, next_cache, _ = _state_with_split_positions(
            model,
            token,
            next_cache,
            original_position=original_next_position + offset,
            compact_cache_position=compact_next_position + offset,
        )
    return generated


def _attach_helmet_greedy_audit(
    row: dict[str, Any],
    *,
    model: Any,
    tokenizer: Any,
    logits: Any,
    cache: object,
    original_next_position: int,
    compact_next_position: int,
) -> None:
    import torch

    generated, generation_ms = _timed(
        torch,
        lambda: _greedy_generate_at_split_positions(
            model,
            logits,
            cache,
            tokenizer=tokenizer,
            max_new_tokens=10,
            original_next_position=original_next_position,
            compact_next_position=compact_next_position,
        ),
    )
    response = tokenizer.decode(generated, skip_special_tokens=True)
    row.update(
        {
            "official_greedy_max_new_tokens": 10,
            "official_greedy_generated_token_ids": generated,
            "official_greedy_generated_token_sha256": token_ids_sha256(generated),
            "official_greedy_response": response,
            "official_greedy_generation_ms": generation_ms,
            "end_to_end_ms": float(row["ttft_ms"]) + generation_ms,
        }
    )


def _validate_frozen_counts(
    case: Mapping[str, Any],
    document: Sequence[int],
    query: Sequence[int],
    *,
    source: bool,
) -> None:
    key = "source_token_count" if source else "target_token_count"
    if len(document) + len(query) != int(case[key]):
        raise ValueError(f"{case['id']}: frozen {key} changed")


def _selection_for_case(
    *,
    case: Mapping[str, Any],
    document: Sequence[int],
    query: Sequence[int],
    token_scores: Sequence[float],
    query_token_scores: Sequence[Sequence[float]],
    config: Mapping[str, Any],
) -> tuple[Any, tuple[int, ...], int, int, str, float, float | None]:
    category = str(case["category"])
    cap = selector_max_tokens_for_category(
        category,
        selected_token_budget=int(config["selected_token_budget"]),
        category_budgets=cast(
            Mapping[str, int] | None, config["category_selector_max_tokens"]
        ),
    )
    mode = selection_mode_for_category(
        category,
        selection_mode=str(config["selection_mode"]),
        category_modes=cast(
            Mapping[str, str] | None, config["category_selection_modes"]
        ),
    )
    selected_fraction = selected_token_fraction_for_category(
        category,
        selected_token_fraction=cast(float | None, config["selected_token_fraction"]),
        category_fractions=cast(
            Mapping[str, float] | None,
            config["category_selected_token_fractions"],
        ),
    )
    budget = effective_selected_token_budget(
        document_token_count=len(document),
        block_size=int(config["block_size"]),
        selected_token_budget=cap,
        selected_token_fraction=selected_fraction,
        min_selected_token_budget=int(config["min_selected_token_budget"]),
    )
    common = {
        "block_size": int(config["block_size"]),
        "token_budget": budget,
        "raw_head": int(config["raw_head"]),
        "raw_tail": int(config["raw_tail"]),
    }
    if mode == "query_coverage":
        selection = select_query_coverage_blocks(query_token_scores, **common)
    elif mode == "hybrid_lexical":
        selection = select_hybrid_lexical_attention_blocks(
            token_scores,
            document,
            query,
            lexical_weight=float(config["hybrid_lexical_weight"]),
            **common,
        )
    else:
        selection = select_attention_blocks(token_scores, **common)
    positions = expand_positions_with_halo(
        selection.positions,
        token_count=len(document),
        block_halo=int(config["block_halo"]),
    )
    validate_candidate_selected_positions(positions, document_token_count=len(document))
    source_weight = source_logit_weight_for_category(
        category,
        source_logit_weight=float(config["source_logit_weight"]),
        category_weights=cast(
            Mapping[str, float] | None, config["category_source_logit_weights"]
        ),
    )
    return selection, positions, cap, budget, mode, source_weight, selected_fraction


def run_source_cases(
    *,
    cases: Sequence[Mapping[str, Any]],
    source_model: Any,
    source_tokenizer: Any,
    target_tokenizer: Any,
    config: Mapping[str, Any],
    completed_records: Sequence[Mapping[str, Any]] = (),
    checkpoint: Any | None = None,
) -> list[dict[str, Any]]:
    """Run only the 8B selector/logit stage."""

    import torch

    validate_method_config(config)
    source_model.eval()
    source_choice_ids = _choice_token_ids(source_tokenizer)
    if source_choice_ids != _choice_token_ids(target_tokenizer):
        raise ValueError("source and target choice token IDs differ")
    indexed = {str(record["case_id"]): dict(record) for record in completed_records}
    if len(indexed) != len(completed_records):
        raise ValueError("duplicate completed source-stage case")

    for case in cases:
        case_id = str(case["id"])
        _, document, query = _case_tokens(case, source_tokenizer)
        _, target_document, target_query = _case_tokens(case, target_tokenizer)
        if document != target_document or query != target_query:
            raise ValueError(f"{case_id}: source and target tokenizers differ")
        _validate_frozen_counts(case, document, query, source=True)
        _validate_frozen_counts(case, target_document, target_query, source=False)
        if case_id in indexed:
            _validate_source_record(indexed[case_id], document, query)
            _validate_record_policy(indexed[case_id], case, len(document), config)
            continue
        selector_document, selector_query = split_selector_query_tail(
            document,
            query,
            selector_query_tail_tokens=int(config["selector_query_tail_tokens"]),
        )
        peak_devices = reset_cuda_peak_allocated(torch)
        phase: dict[str, float] = {}
        prefix_phase = (
            "source_selector_prefix_prefill"
            if int(config["selector_query_tail_tokens"])
            else "source_full_document_prefill"
        )
        source_timed = _timed(
            torch,
            lambda: _prefill_cache_chunked(
                source_model,
                torch.tensor([selector_document], dtype=torch.long),
                int(config["prefill_chunk_size"]),
            ),
        )
        source_output, source_elapsed = source_timed
        phase[prefix_phase] = source_elapsed
        mode = selection_mode_for_category(
            str(case["category"]),
            selection_mode=str(config["selection_mode"]),
            category_modes=cast(
                Mapping[str, str] | None, config["category_selection_modes"]
            ),
        )
        preserve = mode == "query_coverage"
        reduction = "max" if mode == "query_max" else "mean"
        configured_query_chunk_size = int(config["attention_query_chunk_size"])
        effective_query_chunk_size = effective_attention_query_chunk_size(
            prefix_token_count=len(selector_document),
            configured_max_chunk_size=configured_query_chunk_size,
        )
        scoring_timed = _timed(
            torch,
            lambda: _score_prefix_attention_query_chunked(
                source_model,
                torch.tensor([selector_query], dtype=torch.long),
                source_output.past_key_values,
                len(selector_document),
                int(config["attention_layer_count"]),
                effective_query_chunk_size,
                preserve_query_tokens=preserve,
                query_reduction=reduction,
                return_final_logits=True,
            ),
        )
        scoring, scoring_elapsed = scoring_timed
        phase["source_query_attention_scoring"] = scoring_elapsed
        scores, source_logits = scoring
        _, source_choice_scores = _argmax_choice(source_logits, source_choice_ids)
        token_scores: Sequence[float] = ()
        query_token_scores: Sequence[Sequence[float]] = ()
        if preserve:
            query_token_scores = cast(
                list[list[float]],
                extend_selector_scores_with_zero_tail(
                    scores,
                    prefix_token_count=len(selector_document),
                    selector_query_tail_tokens=int(
                        config["selector_query_tail_tokens"]
                    ),
                    preserve_query_tokens=True,
                ),
            )
        else:
            token_scores = cast(
                list[float],
                extend_selector_scores_with_zero_tail(
                    scores,
                    prefix_token_count=len(selector_document),
                    selector_query_tail_tokens=int(
                        config["selector_query_tail_tokens"]
                    ),
                    preserve_query_tokens=False,
                ),
            )
        selection_started = time.perf_counter()
        (
            selection,
            positions,
            cap,
            budget,
            mode,
            source_weight,
            selected_fraction,
        ) = _selection_for_case(
            case=case,
            document=document,
            query=query,
            token_scores=token_scores,
            query_token_scores=query_token_scores,
            config=config,
        )
        phase["saliency_selection_and_materialization"] = (
            time.perf_counter() - selection_started
        ) * 1000.0
        record = {
            "case_id": case_id,
            "category": str(case["category"]),
            "document_token_count": len(document),
            "query_token_count": len(query),
            "document_token_sha256": token_ids_sha256(document),
            "query_token_sha256": token_ids_sha256(query),
            "selected_token_positions": list(positions),
            "selected_position_sha256": token_ids_sha256(positions),
            "selected_token_sha256": token_ids_sha256(
                [document[position] for position in positions]
            ),
            "selected_block_starts": list(selection.block_starts),
            "selected_block_scores": [float(value) for value in selection.block_scores],
            "pre_halo_selected_token_count": len(selection.positions),
            "post_halo_selected_token_count": len(positions),
            "selector_max_token_cap": cap,
            "effective_selected_token_budget": budget,
            "selected_token_fraction": selected_fraction,
            "selection_mode": mode,
            "source_logit_weight": source_weight,
            "source_choice_logits": source_choice_scores,
            "source_selector_prefix_token_count": len(selector_document),
            "source_selector_query_token_count": len(selector_query),
            "configured_attention_query_chunk_size": configured_query_chunk_size,
            "effective_attention_query_chunk_size": effective_query_chunk_size,
            "source_phase_timings_ms": phase,
            "source_phase_total_ms": compose_candidate_ttft(phase, {}),
            "source_peak_cuda_allocated_bytes": read_cuda_peak_allocated(
                torch, peak_devices
            ),
        }
        indexed[case_id] = record
        del source_logits
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()
        if checkpoint is not None:
            checkpoint(
                [
                    indexed[str(item["id"])]
                    for item in cases
                    if str(item["id"]) in indexed
                ]
            )
    return [indexed[str(case["id"])] for case in cases]


def validate_source_artifact(
    artifact: Mapping[str, Any],
    *,
    cases_sha256: str,
    config: Mapping[str, Any],
    case_ids: Sequence[str],
) -> None:
    if artifact.get("schema_version") != SOURCE_SCHEMA_VERSION:
        raise ValueError("incompatible source-stage artifact")
    if artifact.get("complete") is not True:
        raise ValueError("source-stage artifact is incomplete")
    if (artifact.get("cases_file") or {}).get("sha256") != cases_sha256:
        raise ValueError("source-stage cases SHA-256 changed")
    if artifact.get("method_config") != config:
        raise ValueError("source-stage method configuration changed")
    if artifact.get("case_ids") != list(case_ids):
        raise ValueError("source-stage selected cases changed")
    identity = artifact.get("run_identity") or {}
    if identity.get("cases_sha256") != cases_sha256:
        raise ValueError("source-stage run identity cases changed")
    if identity.get("method_config_sha256") != _json_sha256(config):
        raise ValueError("source-stage run identity config changed")
    source_identity = identity.get("source") or {}
    if (
        source_identity.get("model_id") != SOURCE_MODEL_ID
        or source_identity.get("revision") != SOURCE_REVISION
    ):
        raise ValueError("source-stage model identity changed")
    target_contract = identity.get("target_contract") or {}
    if (
        target_contract.get("model_id") != TARGET_MODEL_ID
        or target_contract.get("revision") != TARGET_REVISION
    ):
        raise ValueError("source-stage target contract changed")
    records = artifact.get("records")
    if not isinstance(records, list) or len(records) != len(case_ids):
        raise ValueError("source-stage records are incomplete")
    if [record.get("case_id") for record in records] != list(case_ids):
        raise ValueError("source-stage record ordering changed")


def _validate_source_record(
    record: Mapping[str, Any], document: Sequence[int], query: Sequence[int]
) -> tuple[int, ...]:
    if record.get("document_token_sha256") != token_ids_sha256(document):
        raise ValueError(f"{record.get('case_id')}: document token hash changed")
    if record.get("query_token_sha256") != token_ids_sha256(query):
        raise ValueError(f"{record.get('case_id')}: query token hash changed")
    raw_positions = record.get("selected_token_positions")
    if not isinstance(raw_positions, list) or any(
        isinstance(value, bool) or not isinstance(value, int) for value in raw_positions
    ):
        raise ValueError("selected positions must be an integer list")
    positions = tuple(raw_positions)
    validate_candidate_selected_positions(positions, document_token_count=len(document))
    if any(right <= left for left, right in zip(positions, positions[1:])):
        raise ValueError("selected positions must be strictly increasing")
    if record.get("selected_position_sha256") != token_ids_sha256(positions):
        raise ValueError("selected position hash changed")
    if record.get("selected_token_sha256") != token_ids_sha256(
        [document[position] for position in positions]
    ):
        raise ValueError("selected token hash changed")
    if int(record.get("post_halo_selected_token_count", -1)) != len(positions):
        raise ValueError("selected token count changed")
    logits = record.get("source_choice_logits")
    if not isinstance(logits, dict) or set(logits) != {"A", "B", "C", "D"}:
        raise ValueError("source choice logits must contain exactly A, B, C, and D")
    if any(
        isinstance(value, bool) or not isinstance(value, (int, float))
        for value in logits.values()
    ):
        raise ValueError("source choice logits must be numeric")
    if any(not math.isfinite(float(value)) for value in logits.values()):
        raise ValueError("source choice logits must be finite")
    for key in (
        "configured_attention_query_chunk_size",
        "effective_attention_query_chunk_size",
    ):
        value = record.get(key)
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"source {key} must be a positive integer")
    phases = record.get("source_phase_timings_ms")
    if not isinstance(phases, dict) or not phases:
        raise ValueError("source phase timings are missing")
    measured_total = compose_candidate_ttft(phases, {})
    if not math.isclose(
        float(record.get("source_phase_total_ms", -1.0)),
        measured_total,
        rel_tol=1e-12,
        abs_tol=1e-9,
    ):
        raise ValueError("source phase timing total changed")
    return positions


def _validate_record_policy(
    record: Mapping[str, Any],
    case: Mapping[str, Any],
    document_token_count: int,
    config: Mapping[str, Any],
) -> None:
    category = str(case["category"])
    expected_cap = selector_max_tokens_for_category(
        category,
        selected_token_budget=int(config["selected_token_budget"]),
        category_budgets=cast(
            Mapping[str, int] | None, config["category_selector_max_tokens"]
        ),
    )
    expected_budget = effective_selected_token_budget(
        document_token_count=document_token_count,
        block_size=int(config["block_size"]),
        selected_token_budget=expected_cap,
        selected_token_fraction=selected_token_fraction_for_category(
            category,
            selected_token_fraction=cast(
                float | None, config["selected_token_fraction"]
            ),
            category_fractions=cast(
                Mapping[str, float] | None,
                config["category_selected_token_fractions"],
            ),
        ),
        min_selected_token_budget=int(config["min_selected_token_budget"]),
    )
    expected_mode = selection_mode_for_category(
        category,
        selection_mode=str(config["selection_mode"]),
        category_modes=cast(
            Mapping[str, str] | None, config["category_selection_modes"]
        ),
    )
    expected_weight = source_logit_weight_for_category(
        category,
        source_logit_weight=float(config["source_logit_weight"]),
        category_weights=cast(
            Mapping[str, float] | None, config["category_source_logit_weights"]
        ),
    )
    if int(record.get("selector_max_token_cap", -1)) != expected_cap:
        raise ValueError("source-stage selector cap differs from method config")
    if int(record.get("effective_selected_token_budget", -1)) != expected_budget:
        raise ValueError("source-stage effective budget differs from method config")
    expected_fraction = selected_token_fraction_for_category(
        category,
        selected_token_fraction=cast(float | None, config["selected_token_fraction"]),
        category_fractions=cast(
            Mapping[str, float] | None,
            config["category_selected_token_fractions"],
        ),
    )
    if record.get("selected_token_fraction") != expected_fraction:
        raise ValueError("source-stage selected token fraction differs from method config")
    if record.get("selection_mode") != expected_mode:
        raise ValueError("source-stage selection mode differs from method config")
    if float(record.get("source_logit_weight", -1.0)) != expected_weight:
        raise ValueError("source-stage logit weight differs from method config")
    configured_query_chunk_size = int(config["attention_query_chunk_size"])
    if (
        int(record.get("configured_attention_query_chunk_size", -1))
        != configured_query_chunk_size
    ):
        raise ValueError(
            "source-stage configured attention chunk differs from method config"
        )
    expected_prefix_count = document_token_count - int(
        config["selector_query_tail_tokens"]
    )
    expected_effective_query_chunk_size = effective_attention_query_chunk_size(
        prefix_token_count=expected_prefix_count,
        configured_max_chunk_size=configured_query_chunk_size,
    )
    if (
        int(record.get("effective_attention_query_chunk_size", -1))
        != expected_effective_query_chunk_size
    ):
        raise ValueError(
            "source-stage effective attention chunk differs from method config"
        )
    starts = record.get("selected_block_starts")
    scores = record.get("selected_block_scores")
    if (
        not isinstance(starts, list)
        or not isinstance(scores, list)
        or len(starts) != len(scores)
    ):
        raise ValueError("source-stage selected block metadata is invalid")
    if any(isinstance(value, bool) or not isinstance(value, int) for value in starts):
        raise ValueError("source-stage block starts must be integers")
    if any(
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
        for value in scores
    ):
        raise ValueError("source-stage block scores must be finite numbers")
    pre_halo = int(record.get("pre_halo_selected_token_count", -1))
    post_halo = int(record.get("post_halo_selected_token_count", -1))
    if pre_halo <= 0 or pre_halo > post_halo:
        raise ValueError("source-stage halo counts are invalid")


def _validate_native_row(
    row: Mapping[str, Any],
    *,
    case: Mapping[str, Any],
    document: Sequence[int],
    query: Sequence[int],
    prefill_chunk_size: int,
) -> dict[str, Any]:
    """Validate a reusable native row against freshly tokenized frozen input."""

    case_id = str(case["id"])
    if row.get("case_id") != case_id or row.get("variant") != "target_native":
        raise ValueError(f"{case_id}: reused row identity changed")
    for key in ("category", "length_bucket", "expected_answer"):
        if row.get(key) != str(case[key]):
            raise ValueError(f"{case_id}: reused native {key} changed")
    if row.get("decoding") != TARGET_DECODING:
        raise ValueError(f"{case_id}: reused native decoding changed")
    if int(row.get("prefill_chunk_size", -1)) != prefill_chunk_size:
        raise ValueError(f"{case_id}: reused native prefill config changed")
    if int(row.get("document_token_count", -1)) != len(document):
        raise ValueError(f"{case_id}: reused native document token count changed")
    if int(row.get("query_token_count", -1)) != len(query):
        raise ValueError(f"{case_id}: reused native query token count changed")
    if row.get("document_token_sha256") != token_ids_sha256(document):
        raise ValueError(f"{case_id}: reused native document token hash changed")
    if row.get("query_token_sha256") != token_ids_sha256(query):
        raise ValueError(f"{case_id}: reused native query token hash changed")
    if row.get("selected_token_positions") != []:
        raise ValueError(f"{case_id}: reused native row contains selected positions")
    if row.get("cache_mode") != "sparse_exact":
        raise ValueError(f"{case_id}: reused native cache mode changed")
    if int(row.get("candidate_cache_token_count", -1)) != 0:
        raise ValueError(f"{case_id}: reused native cache token count changed")
    logits = row.get("choice_logits")
    if not isinstance(logits, dict) or set(logits) != {"A", "B", "C", "D"}:
        raise ValueError(f"{case_id}: reused native choice logits are invalid")
    if any(
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
        for value in logits.values()
    ):
        raise ValueError(f"{case_id}: reused native choice logits are invalid")
    prediction = row.get("prediction")
    if prediction not in logits or prediction != max(logits, key=logits.__getitem__):
        raise ValueError(f"{case_id}: reused native prediction changed")
    if row.get("correct") is not (prediction == str(case["expected_answer"])):
        raise ValueError(f"{case_id}: reused native correctness changed")
    phases = row.get("phase_timings_ms")
    expected_phases = {
        "target_full_document_prefill",
        "target_identical_query_and_choice_logits",
    }
    if not isinstance(phases, dict) or set(phases) != expected_phases:
        raise ValueError(f"{case_id}: reused native phase timings changed")
    measured_ttft = compose_candidate_ttft({}, phases)
    if not math.isclose(
        float(row.get("ttft_ms", -1.0)), measured_ttft, rel_tol=1e-12, abs_tol=1e-9
    ):
        raise ValueError(f"{case_id}: reused native TTFT changed")
    return dict(row)


def load_reused_native_rows(
    artifact: Mapping[str, Any],
    *,
    expected_identity: Mapping[str, Any],
    cases: Sequence[Mapping[str, Any]],
    target_tokenizer: Any,
    requested_case_ids: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    """Load a fully covered requested subset from a validated prior native run."""

    if artifact.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("native baseline artifact schema changed")
    if (artifact.get("cases_file") or {}).get("sha256") != expected_identity[
        "cases_sha256"
    ]:
        raise ValueError("native baseline frozen cases changed")
    artifact_case_ids = artifact.get("case_ids")
    if not isinstance(artifact_case_ids, list) or any(
        not isinstance(case_id, str) for case_id in artifact_case_ids
    ):
        raise ValueError("native baseline selected cases are invalid")
    if len(set(artifact_case_ids)) != len(artifact_case_ids):
        raise ValueError("native baseline selected cases contain duplicates")
    requested = (
        list(expected_identity["case_ids"])
        if requested_case_ids is None
        else list(requested_case_ids)
    )
    if requested != expected_identity["case_ids"]:
        raise ValueError("requested native cases differ from expected identity")
    artifact_positions = {
        case_id: index for index, case_id in enumerate(artifact_case_ids)
    }
    if any(case_id not in artifact_positions for case_id in requested):
        raise ValueError("native baseline is missing a requested selected case")
    requested_positions = [artifact_positions[case_id] for case_id in requested]
    if requested_positions != sorted(requested_positions):
        raise ValueError("native baseline requested cases are reordered")
    run_identity = artifact.get("run_identity") or {}
    repair_config = artifact.get("repair_config") or {}
    observed_identity = artifact.get("native_baseline_identity") or {
        "cases_sha256": run_identity.get("cases_sha256"),
        "case_ids": artifact.get("case_ids"),
        "target": run_identity.get("target"),
        "decoding": TARGET_DECODING,
        "prefill_chunk_size": repair_config.get("prefill_chunk_size"),
        "runtime": run_identity.get("runtime"),
    }
    prior_expected_identity = dict(expected_identity)
    prior_expected_identity["case_ids"] = artifact_case_ids
    if observed_identity != prior_expected_identity:
        raise ValueError("native baseline execution identity changed")
    by_id = {str(case["id"]): case for case in cases}
    foreign_case_ids = set(artifact_case_ids) - set(by_id)
    if foreign_case_ids:
        raise ValueError("native baseline selected cases are foreign to frozen cases")
    reused: dict[str, dict[str, Any]] = {}
    rows = artifact.get("rows")
    if not isinstance(rows, list):
        raise ValueError("native baseline rows are invalid")
    for row in rows:
        if not isinstance(row, dict) or row.get("variant") != "target_native":
            continue
        case_id = str(row.get("case_id"))
        if case_id not in artifact_positions:
            raise ValueError(
                f"{case_id}: reused native case is foreign to artifact identity"
            )
        if case_id not in requested:
            continue
        case = by_id[case_id]
        if case_id in reused:
            raise ValueError(f"{case_id}: duplicate reused native row")
        _, document, query = _case_tokens(case, target_tokenizer)
        _validate_frozen_counts(case, document, query, source=False)
        reused[case_id] = _validate_native_row(
            row,
            case=case,
            document=document,
            query=query,
            prefill_chunk_size=int(expected_identity["prefill_chunk_size"]),
        )
    missing_rows = [case_id for case_id in requested if case_id not in reused]
    if missing_rows:
        raise ValueError("native baseline is missing requested native rows")
    return [reused[case_id] for case_id in requested]


def run_target_cases(
    *,
    cases: Sequence[Mapping[str, Any]],
    source_records: Sequence[Mapping[str, Any]],
    target_model: Any,
    target_tokenizer: Any,
    config: Mapping[str, Any],
    completed_rows: Sequence[Mapping[str, Any]] = (),
    checkpoint: Any | None = None,
) -> list[dict[str, Any]]:
    """Run only native/compact 70B work from validated selector records."""

    import torch

    validate_method_config(config)
    target_model.eval()
    choice_ids = _choice_token_ids(target_tokenizer)
    context_limit = _context_limit(target_model)
    records = {str(record["case_id"]): record for record in source_records}
    if len(records) != len(source_records):
        raise ValueError("duplicate source-stage record")
    indexed = {
        (str(row["case_id"]), str(row["variant"])): dict(row) for row in completed_rows
    }
    if len(indexed) != len(completed_rows):
        raise ValueError("duplicate completed target-stage row")

    for case in cases:
        case_id = str(case["id"])
        record = records.get(case_id)
        if record is None:
            raise ValueError(f"{case_id}: missing source-stage record")
        _, document, query = _case_tokens(case, target_tokenizer)
        _validate_frozen_counts(case, document, query, source=False)
        if len(document) + len(query) > context_limit:
            raise ValueError(f"{case_id}: prompt exceeds target context limit")
        positions = _validate_source_record(record, document, query)
        _validate_record_policy(record, case, len(document), config)
        document_tensor = torch.tensor([document], dtype=torch.long)
        query_tensor = torch.tensor([query], dtype=torch.long)

        if (case_id, "target_native") not in indexed:
            devices = reset_cuda_peak_allocated(torch)
            native_prefix, prefix_ms = _timed(
                torch,
                lambda: _prefill_cache_chunked(
                    target_model, document_tensor, int(config["prefill_chunk_size"])
                ),
            )
            native_state, query_ms = _timed(
                torch,
                lambda: _state_with_first_token(
                    target_model,
                    query_tensor,
                    native_prefix.past_key_values,
                    position=len(document),
                ),
            )
            native_logits, native_cache, _ = native_state
            prediction, logits = _argmax_choice(native_logits, choice_ids)
            native_phase = {
                "target_full_document_prefill": prefix_ms,
                "target_identical_query_and_choice_logits": query_ms,
            }
            native_row = _make_row(
                case=case,
                variant="target_native",
                prediction=prediction,
                choice_logits=logits,
                ttft_ms=compose_candidate_ttft({}, native_phase),
                phase_timings_ms=native_phase,
                document_ids=document,
                query_ids=query,
                selected_positions=(),
                selected_block_starts=(),
                selected_block_scores=(),
                mapper_sha256=None,
                selection_mode=str(record["selection_mode"]),
                hybrid_lexical_weight=float(config["hybrid_lexical_weight"]),
                prefill_chunk_size=int(config["prefill_chunk_size"]),
                attention_query_chunk_size=int(config["attention_query_chunk_size"]),
                effective_selected_token_budget=int(
                    record["effective_selected_token_budget"]
                ),
                cache_mode="sparse_exact",
                block_halo=int(config["block_halo"]),
                pre_halo_selected_token_count=0,
                selector_max_token_cap=int(record["selector_max_token_cap"]),
                selector_query_tail_tokens=int(config["selector_query_tail_tokens"]),
                source_selector_prefix_token_count=int(
                    record["source_selector_prefix_token_count"]
                ),
                source_selector_query_token_count=int(
                    record["source_selector_query_token_count"]
                ),
                source_logit_weight=float(record["source_logit_weight"]),
                peak_cuda_allocated_bytes=read_cuda_peak_allocated(torch, devices),
            )
            if _is_helmet_case(case):
                _attach_helmet_greedy_audit(
                    native_row,
                    model=target_model,
                    tokenizer=target_tokenizer,
                    logits=native_logits,
                    cache=native_cache,
                    original_next_position=len(document) + len(query),
                    compact_next_position=len(document) + len(query),
                )
            indexed[(case_id, "target_native")] = native_row
            del native_prefix, native_state, native_logits, native_cache
            if checkpoint is not None:
                checkpoint(list(indexed.values()))

        if (case_id, "saliency_repaired_kv") not in indexed:
            devices = reset_cuda_peak_allocated(torch)
            selected_ids = [document[position] for position in positions]
            selected_tensor = torch.tensor([selected_ids], dtype=torch.long)
            original_positions = torch.tensor(positions, dtype=torch.long)
            exact_output, selected_ms = _timed(
                torch,
                lambda: prefill_selected_at_original_positions(
                    target_model, selected_tensor, original_positions
                ),
            )
            repaired_state, query_ms = _timed(
                torch,
                lambda: _state_with_split_positions(
                    target_model,
                    query_tensor,
                    exact_output.past_key_values,
                    original_position=len(document),
                    compact_cache_position=len(selected_ids),
                ),
            )
            target_phase = {
                "selected_target_native_prefill": selected_ms,
                "target_identical_query_and_choice_logits": query_ms,
            }
            full_phase = {
                **cast(Mapping[str, float], record["source_phase_timings_ms"]),
                **target_phase,
            }
            repaired_logits, repaired_cache, _ = repaired_state
            _, target_logits = _argmax_choice(repaired_logits, choice_ids)
            source_logits = cast(Mapping[str, float], record["source_choice_logits"])
            blended = blend_choice_logprobs(
                target_logits,
                source_logits,
                source_weight=float(record["source_logit_weight"]),
            )
            prediction = max(blended, key=blended.__getitem__)
            target_peaks = read_cuda_peak_allocated(torch, devices)
            combined_peaks = _merge_peak_memory(
                cast(Mapping[str, int], record["source_peak_cuda_allocated_bytes"]),
                target_peaks,
            )
            row = _make_row(
                case=case,
                variant="saliency_repaired_kv",
                prediction=prediction,
                choice_logits=target_logits,
                ttft_ms=compose_candidate_ttft(
                    cast(Mapping[str, float], record["source_phase_timings_ms"]),
                    target_phase,
                ),
                phase_timings_ms=full_phase,
                document_ids=document,
                query_ids=query,
                selected_positions=positions,
                selected_block_starts=cast(
                    Sequence[int], record["selected_block_starts"]
                ),
                selected_block_scores=cast(
                    Sequence[float], record["selected_block_scores"]
                ),
                mapper_sha256=None,
                selection_mode=str(record["selection_mode"]),
                hybrid_lexical_weight=float(config["hybrid_lexical_weight"]),
                prefill_chunk_size=int(config["prefill_chunk_size"]),
                attention_query_chunk_size=int(config["attention_query_chunk_size"]),
                effective_selected_token_budget=int(
                    record["effective_selected_token_budget"]
                ),
                cache_mode="sparse_exact",
                block_halo=int(config["block_halo"]),
                pre_halo_selected_token_count=int(
                    record["pre_halo_selected_token_count"]
                ),
                selector_max_token_cap=int(record["selector_max_token_cap"]),
                selector_query_tail_tokens=int(config["selector_query_tail_tokens"]),
                source_selector_prefix_token_count=int(
                    record["source_selector_prefix_token_count"]
                ),
                source_selector_query_token_count=int(
                    record["source_selector_query_token_count"]
                ),
                source_choice_logits=source_logits,
                blended_choice_logprobs=blended,
                source_logit_weight=float(record["source_logit_weight"]),
                peak_cuda_allocated_bytes=combined_peaks,
            )
            row["selected_token_fraction"] = record.get("selected_token_fraction")
            row["configured_attention_query_chunk_size"] = int(
                record["configured_attention_query_chunk_size"]
            )
            row["effective_attention_query_chunk_size"] = int(
                record["effective_attention_query_chunk_size"]
            )
            row["stage_peak_cuda_allocated_bytes"] = {
                "source": dict(record["source_peak_cuda_allocated_bytes"]),
                "target": target_peaks,
            }
            if _is_helmet_case(case):
                _attach_helmet_greedy_audit(
                    row,
                    model=target_model,
                    tokenizer=target_tokenizer,
                    logits=repaired_logits,
                    cache=repaired_cache,
                    original_next_position=len(document) + len(query),
                    compact_next_position=len(selected_ids) + len(query),
                )
            indexed[(case_id, "saliency_repaired_kv")] = row
            del exact_output, repaired_state, repaired_logits, repaired_cache
            if checkpoint is not None:
                checkpoint(list(indexed.values()))
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()
    return [
        indexed[(str(case["id"]), variant)]
        for case in cases
        for variant in ("target_native", "saliency_repaired_kv")
    ]


def _selected_cases(
    cases_path: Path, config: Mapping[str, Any]
) -> tuple[list[Any], list[Any]]:
    all_cases = read_jsonl(cases_path)
    cases = select_pilot_cases(
        all_cases,
        cast(int | None, config["pilot_limit"]),
        cast(Sequence[str] | None, config["case_ids"]),
    )
    return all_cases, cases


def run_source_stage(
    *, cases_path: Path, output_path: Path, config: Mapping[str, Any], resume: bool
) -> dict[str, Any]:
    """Load tokenizers and only the source model, then checkpoint selections."""

    import torch
    import transformers
    from transformers import AutoTokenizer

    validate_method_config(config)
    cases_sha = sha256_file(cases_path)
    if config.get("cases_sha256") != cases_sha:
        raise ValueError("method config cases SHA-256 changed")
    all_cases, cases = _selected_cases(cases_path, config)
    identity = build_source_run_identity(
        cases_sha256=cases_sha,
        config=config,
        torch_version=str(torch.__version__),
        transformers_version=str(transformers.__version__),
    )
    previous: Mapping[str, Any] | None = None
    if resume and output_path.exists():
        previous = json.loads(output_path.read_text(encoding="utf-8"))
        if previous.get("schema_version") != SOURCE_SCHEMA_VERSION:
            raise ValueError("cannot resume incompatible source-stage artifact")
        if (
            previous.get("method_config") != config
            or previous.get("run_identity") != identity
        ):
            raise ValueError("cannot resume: source-stage identity changed")
        if (previous.get("cases_file") or {}).get("sha256") != cases_sha:
            raise ValueError("cannot resume: source-stage cases changed")
        if previous.get("case_ids") != [str(case["id"]) for case in cases]:
            raise ValueError("cannot resume: selected source-stage cases changed")
    completed = cast(Sequence[Mapping[str, Any]], (previous or {}).get("records", []))
    source_tokenizer = AutoTokenizer.from_pretrained(
        SOURCE_MODEL_ID, revision=SOURCE_REVISION, local_files_only=True
    )
    target_tokenizer = AutoTokenizer.from_pretrained(
        TARGET_MODEL_ID, revision=TARGET_REVISION, local_files_only=True
    )
    source = _load_model(
        SOURCE_MODEL_ID,
        SOURCE_REVISION,
        device_map=_source_device_map(
            cast(Mapping[str, Any] | None, config["source_max_memory"])
        ),
        load_in_4bit=bool(config["source_nf4"]),
        max_memory=_model_max_memory(
            cast(Mapping[str, Any] | None, config["source_max_memory"])
        ),
    )

    def payload(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        return {
            "schema_version": SOURCE_SCHEMA_VERSION,
            "complete": len(records) == len(cases),
            "cases_file": {"path": str(cases_path.resolve()), "sha256": cases_sha},
            "run_identity": identity,
            "method_config": dict(config),
            "full_frozen_case_count": len(all_cases),
            "case_count": len(cases),
            "case_ids": [str(case["id"]) for case in cases],
            "records": list(records),
        }

    def checkpoint(records: Sequence[Mapping[str, Any]]) -> None:
        write_json_atomic(output_path, payload(records))

    records = run_source_cases(
        cases=cases,
        source_model=source,
        source_tokenizer=source_tokenizer,
        target_tokenizer=target_tokenizer,
        config=config,
        completed_records=completed,
        checkpoint=checkpoint,
    )
    result = payload(records)
    write_json_atomic(output_path, result)
    del source
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result


def run_target_stage(
    *,
    cases_path: Path,
    source_artifact_path: Path,
    output_path: Path,
    target_max_memory: Mapping[Any, Any],
    resume: bool,
    reuse_native_from: Path | None = None,
) -> dict[str, Any]:
    """Load only the target model and consume a complete source artifact."""

    import torch
    import transformers
    from transformers import AutoTokenizer

    source_artifact = json.loads(source_artifact_path.read_text(encoding="utf-8"))
    config = cast(Mapping[str, Any], source_artifact.get("method_config") or {})
    validate_method_config(config)
    cases_sha = sha256_file(cases_path)
    all_cases, cases = _selected_cases(cases_path, config)
    case_ids = [str(case["id"]) for case in cases]
    validate_source_artifact(
        source_artifact,
        cases_sha256=cases_sha,
        config=config,
        case_ids=case_ids,
    )
    source_artifact_sha = sha256_file(source_artifact_path)
    native_baseline_identity = build_native_baseline_identity(
        cases_sha256=cases_sha,
        case_ids=case_ids,
        prefill_chunk_size=int(config["prefill_chunk_size"]),
        target_max_memory=target_max_memory,
        torch_version=str(torch.__version__),
        transformers_version=str(transformers.__version__),
    )
    reuse_native_sha = (
        sha256_file(reuse_native_from) if reuse_native_from is not None else None
    )
    target_identity = {
        "source_artifact_sha256": source_artifact_sha,
        "cases_sha256": cases_sha,
        "method_config_sha256": _json_sha256(config),
        "target": {
            "model_id": TARGET_MODEL_ID,
            "revision": TARGET_REVISION,
            "quantization": "bitsandbytes-nf4-double-quant",
            "device_map": "auto",
            "minimum_cuda_shards": 2,
            "max_memory": _normalized_memory(target_max_memory),
        },
        "runtime": {
            "torch_version": str(torch.__version__),
            "transformers_version": str(transformers.__version__),
        },
        "native_baseline_reuse_sha256": reuse_native_sha,
    }
    previous: Mapping[str, Any] | None = None
    if resume and output_path.exists():
        previous = json.loads(output_path.read_text(encoding="utf-8"))
        if previous.get("schema_version") != SCHEMA_VERSION:
            raise ValueError("cannot resume incompatible target-stage artifact")
        if previous.get("run_identity") != target_identity:
            raise ValueError("cannot resume: target-stage identity changed")
        if previous.get("repair_config") != config:
            raise ValueError("cannot resume: method configuration changed")
    completed = list(
        cast(Sequence[Mapping[str, Any]], (previous or {}).get("rows", []))
    )
    target_tokenizer = AutoTokenizer.from_pretrained(
        TARGET_MODEL_ID, revision=TARGET_REVISION, local_files_only=True
    )
    reused_native_rows: list[dict[str, Any]] = []
    if reuse_native_from is not None:
        reuse_artifact = json.loads(reuse_native_from.read_text(encoding="utf-8"))
        reused_native_rows = load_reused_native_rows(
            reuse_artifact,
            expected_identity=native_baseline_identity,
            cases=all_cases,
            target_tokenizer=target_tokenizer,
            requested_case_ids=case_ids,
        )
        # The explicitly supplied artifact is the sole native-row authority.
        # Preserve resumable candidate rows, but never let an unvalidated native
        # row already present in the output shadow a validated reused baseline.
        completed = [row for row in completed if row.get("variant") != "target_native"]
        completed.extend(reused_native_rows)
    target = _load_model(
        TARGET_MODEL_ID,
        TARGET_REVISION,
        device_map="auto",
        load_in_4bit=True,
        max_memory=target_max_memory,
    )
    shards = _target_cuda_shards(target)
    if len(shards) < 2:
        raise RuntimeError(
            f"target must use at least two CUDA devices; observed {shards}"
        )

    def payload(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        complete = len(rows) == len(cases) * 2
        return {
            "schema_version": SCHEMA_VERSION,
            "complete": complete,
            "execution": SEQUENTIAL_EXECUTION,
            "cases_file": {"path": str(cases_path.resolve()), "sha256": cases_sha},
            "source_stage_artifact": {
                "path": str(source_artifact_path.resolve()),
                "sha256": source_artifact_sha,
                "run_identity": source_artifact["run_identity"],
            },
            "run_identity": target_identity,
            "native_baseline_identity": native_baseline_identity,
            "native_baseline_reuse": (
                None
                if reuse_native_from is None
                else {
                    "path": str(reuse_native_from.resolve()),
                    "sha256": reuse_native_sha,
                    "reused_row_count": len(reused_native_rows),
                }
            ),
            "source": source_artifact["run_identity"]["source"],
            "target": target_identity["target"] | {"cuda_shards": sorted(shards)},
            "mapper": None,
            "repair_config": dict(config),
            "full_frozen_case_count": len(all_cases),
            "selected_case_count": len(cases),
            "selected_case_ids": case_ids,
            "case_id_filter": config["case_ids"],
            "case_count": len(cases),
            "case_ids": case_ids,
            "rows": list(rows),
            "report": score_rows(cases, rows) if complete else None,
        }

    def checkpoint(rows: Sequence[Mapping[str, Any]]) -> None:
        write_json_atomic(output_path, payload(rows))

    rows = run_target_cases(
        cases=cases,
        source_records=cast(Sequence[Mapping[str, Any]], source_artifact["records"]),
        target_model=target,
        target_tokenizer=target_tokenizer,
        config=config,
        completed_rows=completed,
        checkpoint=checkpoint,
    )
    result = payload(rows)
    write_json_atomic(output_path, result)
    del target
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result


def _add_method_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--block-size", type=int, default=64)
    parser.add_argument("--selected-token-budget", type=int, default=4096)
    parser.add_argument(
        "--category-selector-max-tokens", type=parse_category_selector_max_tokens
    )
    parser.add_argument("--selected-token-fraction", type=float)
    parser.add_argument(
        "--category-selected-token-fraction",
        type=parse_category_selected_token_fractions,
    )
    parser.add_argument("--min-selected-token-budget", type=int, default=0)
    parser.add_argument("--raw-head", type=int, default=128)
    parser.add_argument("--raw-tail", type=int, default=128)
    parser.add_argument("--attention-layer-count", type=int, default=4)
    parser.add_argument("--prefill-chunk-size", type=int, default=2048)
    parser.add_argument("--attention-query-chunk-size", type=int, default=16)
    parser.add_argument("--block-halo", type=int, default=0)
    parser.add_argument("--selector-query-tail-tokens", type=int, default=0)
    parser.add_argument(
        "--selection-mode", choices=LONG_BENCH_SELECTION_MODES, default="mean"
    )
    parser.add_argument(
        "--category-selection-mode", type=parse_category_selection_modes
    )
    parser.add_argument("--hybrid-lexical-weight", type=float, default=0.5)
    parser.add_argument("--source-logit-weight", type=float, default=0.0)
    parser.add_argument(
        "--category-source-logit-weight", type=parse_category_source_logit_weights
    )
    parser.add_argument("--pilot-limit", type=int)
    parser.add_argument("--case-ids", type=parse_case_ids)
    parser.add_argument(
        "--source-nf4", action=argparse.BooleanOptionalAction, default=False
    )
    parser.add_argument("--source-max-memory", type=_parse_max_memory)
    parser.add_argument("--no-resume", action="store_true")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="stage", required=True)
    source = subparsers.add_parser("source")
    _add_method_arguments(source)
    target = subparsers.add_parser("target")
    target.add_argument("--cases", type=Path, required=True)
    target.add_argument("--source-artifact", type=Path, required=True)
    target.add_argument("--output", type=Path, required=True)
    target.add_argument(
        "--target-max-memory", type=_parse_max_memory, default=DEFAULT_TARGET_MAX_MEMORY
    )
    target.add_argument("--reuse-native-from", type=Path)
    target.add_argument("--no-resume", action="store_true")
    return parser


def _config_from_args(args: argparse.Namespace) -> dict[str, Any]:
    return build_method_config(
        cases_sha256=sha256_file(args.cases),
        block_size=args.block_size,
        selected_token_budget=args.selected_token_budget,
        category_selector_max_tokens=args.category_selector_max_tokens,
        selected_token_fraction=args.selected_token_fraction,
        min_selected_token_budget=args.min_selected_token_budget,
        raw_head=args.raw_head,
        raw_tail=args.raw_tail,
        attention_layer_count=args.attention_layer_count,
        prefill_chunk_size=args.prefill_chunk_size,
        attention_query_chunk_size=args.attention_query_chunk_size,
        block_halo=args.block_halo,
        selector_query_tail_tokens=args.selector_query_tail_tokens,
        selection_mode=args.selection_mode,
        hybrid_lexical_weight=args.hybrid_lexical_weight,
        source_logit_weight=args.source_logit_weight,
        category_source_logit_weights=args.category_source_logit_weight,
        category_selection_modes=args.category_selection_mode,
        pilot_limit=args.pilot_limit,
        case_ids=args.case_ids,
        source_nf4=args.source_nf4,
        source_max_memory=args.source_max_memory,
        category_selected_token_fractions=args.category_selected_token_fraction,
    )


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.stage == "source":
        result = run_source_stage(
            cases_path=args.cases,
            output_path=args.output,
            config=_config_from_args(args),
            resume=not args.no_resume,
        )
    else:
        result = run_target_stage(
            cases_path=args.cases,
            source_artifact_path=args.source_artifact,
            output_path=args.output,
            target_max_memory=args.target_max_memory,
            resume=not args.no_resume,
            reuse_native_from=args.reuse_native_from,
        )
    print(
        json.dumps(
            {
                "stage": args.stage,
                "complete": result["complete"],
                "output": str(args.output),
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
