# pyright: reportMissingImports=false, reportUnknownMemberType=false
"""Saliency-selected exact KV repair for Llama-3.1-8B -> Llama-3.3-70B.

The source prefills the complete RULER prefix and scores prefix positions with
query-to-cache attention.  Its complete cache is mapped into every target KV
layer.  The target then recomputes only selected exact tokens: token storage is
compact, while ``position_ids`` retain the tokens' original document positions.
Those exact K/V entries either replace positions in the mapped cache or form a
sparse exact cache directly. In both modes the target processes the complete
query at its original RoPE position.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .artifacts import sha256_file, write_json_atomic
from .cache_adapter import create_dynamic_cache, to_legacy_cache
from .functional_benchmark_runner import _eos_token_ids, extract_final_response
from .llama_8b_to_70b_attention_bridge import (
    AttentionScorer,
    CoverageAttentionScorer,
    score_prefix_with_query_attention,
    score_prefix_with_query_attention_coverage,
    select_attention_blocks,
    select_query_coverage_blocks,
    validate_bridge_config,
)
from .llama_8b_to_70b_probe import (
    SOURCE_MODEL_ID,
    SOURCE_REVISION,
    TARGET_MODEL_ID,
    TARGET_REVISION,
    _load_model,
    _model_input_device,
    _parse_max_memory,
    _rotary_device,
    _synchronize,
    _validate_mapper,
)
from .llama_8b_to_70b_ridge_train import source_loader_kwargs
from .llama_8b_to_70b_ruler import (
    DEFAULT_TARGET_MAX_MEMORY,
    _content_cache,
    _greedy_generate,
    _map_and_route,
    _prefill_cache,
    _state_with_first_token,
    _target_cuda_shards,
    filter_cases,
    parse_csv_ints,
    parse_csv_strings,
    score_paired_rows,
)
from .mapper import TransferMapArtifact, load_mapper_artifact
from .ruler_recall import read_jsonl, validate_cases
from .ruler_recall_runner import (
    canonical_token_ids,
    needle_normalized_positions,
    token_ids_sha256,
)

SCHEMA_VERSION = "llama-8b-to-70b-saliency-repair/v6"
VARIANTS = ("target_native", "saliency_repaired_kv")
SELECTION_MODES = ("mean", "query_coverage")
CACHE_MODES = ("mapped_repair", "sparse_exact")


def prefill_selected_at_original_positions(
    model: Any,
    selected_ids: Any,
    original_positions: Any,
) -> Any:
    """Prefill selected tokens into compact cache slots with original RoPE positions."""

    import torch

    backbone = getattr(model, "model", None)
    if backbone is None or not callable(backbone):
        raise TypeError("causal LM does not expose a callable decoder backbone")
    if selected_ids.ndim != 2 or int(selected_ids.shape[0]) != 1:
        raise ValueError("selected_ids must have shape [1, selected_count]")
    if original_positions.ndim != 1:
        raise ValueError("original_positions must be one-dimensional")
    selected_count = int(selected_ids.shape[-1])
    if selected_count <= 0 or int(original_positions.shape[0]) != selected_count:
        raise ValueError("selected ids and original positions must be non-empty and aligned")
    if bool(torch.any(original_positions[1:] <= original_positions[:-1]).item()):
        raise ValueError("original positions must be strictly increasing")

    device = _model_input_device(model)
    selected_ids = selected_ids.to(device)
    original_positions = original_positions.to(device=device, dtype=torch.long)
    compact_positions = torch.arange(selected_count, dtype=torch.long, device=device)
    with torch.inference_mode():
        return backbone(
            input_ids=selected_ids,
            past_key_values=None,
            cache_position=compact_positions,
            position_ids=original_positions.unsqueeze(0),
            use_cache=True,
            return_dict=True,
        )


def scatter_replace_cache_positions(
    mapped_cache: object,
    exact_selected_cache: object,
    selected_positions: Sequence[int],
    *,
    background_value_scale: float = 1.0,
) -> object:
    """Attenuate mapped values, then replace selected positions with exact K/V."""

    import torch

    mapped = to_legacy_cache(mapped_cache)
    exact = to_legacy_cache(exact_selected_cache)
    if not math.isfinite(background_value_scale) or not (
        0.0 <= background_value_scale <= 1.0
    ):
        raise ValueError("background_value_scale must be finite and between 0 and 1")
    if not mapped or len(mapped) != len(exact):
        raise ValueError("mapped and exact caches must have equal non-zero layer counts")
    positions = tuple(int(position) for position in selected_positions)
    if not positions or any(position < 0 for position in positions):
        raise ValueError("selected positions must be non-empty and non-negative")
    if any(right <= left for left, right in zip(positions, positions[1:])):
        raise ValueError("selected positions must be strictly increasing")

    patched: list[tuple[Any, Any]] = []
    for layer_index, ((mapped_key, mapped_value), (exact_key, exact_value)) in enumerate(
        zip(mapped, exact, strict=True)
    ):
        for name, base, replacement in (
            ("key", mapped_key, exact_key),
            ("value", mapped_value, exact_value),
        ):
            if base.ndim != replacement.ndim or base.ndim < 2:
                raise ValueError(f"layer {layer_index} {name} cache ranks differ")
            if tuple(base.shape[:-2]) + tuple(base.shape[-1:]) != (
                tuple(replacement.shape[:-2]) + tuple(replacement.shape[-1:])
            ):
                raise ValueError(f"layer {layer_index} {name} non-sequence shapes differ")
            if int(replacement.shape[-2]) != len(positions):
                raise ValueError(
                    f"layer {layer_index} {name} exact sequence length differs"
                )
            if positions[-1] >= int(base.shape[-2]):
                raise ValueError(f"layer {layer_index} selected position is out of range")
            if base.device != replacement.device:
                raise ValueError(f"layer {layer_index} {name} cache devices differ")
            if base.dtype != replacement.dtype:
                raise ValueError(f"layer {layer_index} {name} cache dtypes differ")

        index = torch.tensor(positions, dtype=torch.long, device=mapped_key.device)
        if background_value_scale != 1.0:
            mapped_value.mul_(background_value_scale)
        mapped_key.index_copy_(-2, index, exact_key)
        mapped_value.index_copy_(-2, index, exact_value)
        patched.append((mapped_key, mapped_value))
    return create_dynamic_cache(tuple(patched))


def _elapsed_ms(started: float) -> float:
    return (time.perf_counter() - started) * 1000.0


def _timed(torch: Any, operation: Any) -> tuple[Any, float]:
    _synchronize(torch)
    started = time.perf_counter()
    result = operation()
    _synchronize(torch)
    return result, _elapsed_ms(started)


def _load_source_model(
    *, source_nf4: bool, source_max_memory: Mapping[Any, Any] | None
) -> Any:
    import torch
    from transformers import AutoModelForCausalLM

    kwargs = source_loader_kwargs(
        torch, nf4=source_nf4, max_memory=source_max_memory
    )
    return AutoModelForCausalLM.from_pretrained(
        SOURCE_MODEL_ID,
        revision=SOURCE_REVISION,
        local_files_only=True,
        **kwargs,
    ).eval()


def forward_with_decoupled_positions(
    model: Any,
    ids: Any,
    cache: object,
    *,
    cache_start: int,
    rope_start: int,
) -> Any:
    """Forward with compact cache indices and independent original RoPE positions."""

    import torch

    if cache_start < 0 or rope_start < 0:
        raise ValueError("cache_start and rope_start must be non-negative")
    if ids.ndim != 2 or int(ids.shape[0]) != 1 or int(ids.shape[-1]) <= 0:
        raise ValueError("ids must have shape [1, positive_length]")
    device = _model_input_device(model)
    ids = ids.to(device)
    length = int(ids.shape[-1])
    cache_positions = torch.arange(
        cache_start, cache_start + length, dtype=torch.long, device=device
    )
    rope_positions = torch.arange(
        rope_start, rope_start + length, dtype=torch.long, device=device
    )
    with torch.inference_mode():
        return model(
            input_ids=ids,
            past_key_values=cache,
            cache_position=cache_positions,
            position_ids=rope_positions.unsqueeze(0),
            use_cache=True,
            return_dict=True,
        )


def validate_sparse_exact_selection(
    *, selected_token_count: int, prefix_token_count: int
) -> None:
    """Guarantee the sparse candidate never degenerates into full target prefill."""

    if prefix_token_count <= 0 or selected_token_count <= 0:
        raise ValueError("sparse exact token counts must be positive")
    if selected_token_count >= prefix_token_count:
        raise ValueError("sparse_exact must select fewer tokens than the full prefix")


def expand_selected_positions(
    positions: Sequence[int], *, token_count: int, block_halo: int
) -> tuple[int, ...]:
    """Expand selected contiguous regions by a clipped, deduplicated token halo."""

    if token_count <= 0:
        raise ValueError("token_count must be positive")
    if block_halo < 0:
        raise ValueError("block_halo must be non-negative")
    selected = tuple(int(position) for position in positions)
    if not selected:
        raise ValueError("positions must not be empty")
    if any(position < 0 or position >= token_count for position in selected):
        raise ValueError("selected position is out of range")
    if any(right <= left for left, right in zip(selected, selected[1:])):
        raise ValueError("selected positions must be strictly increasing")
    expanded: set[int] = set()
    for position in selected:
        expanded.update(
            range(
                max(0, position - block_halo),
                min(token_count, position + block_halo + 1),
            )
        )
    return tuple(sorted(expanded))


def _sparse_state_with_first_token(
    model: Any,
    ids: Any,
    cache: object,
    *,
    cache_start: int,
    rope_start: int,
) -> tuple[Any, object, int]:
    import torch

    output = forward_with_decoupled_positions(
        model,
        ids,
        cache,
        cache_start=cache_start,
        rope_start=rope_start,
    )
    logits = output.logits[:, -1, :]
    first_token = int(torch.argmax(logits, dim=-1).item())
    return logits, output.past_key_values, first_token


def _sparse_greedy_generate(
    model: Any,
    logits: Any,
    cache: object,
    *,
    tokenizer: Any,
    max_new_tokens: int,
    cache_start: int,
    rope_start: int,
) -> list[int]:
    import torch

    eos = _eos_token_ids(tokenizer, model)
    generated: list[int] = []
    next_logits = logits
    next_cache = cache
    for offset in range(max_new_tokens):
        token_id = int(torch.argmax(next_logits, dim=-1).item())
        generated.append(token_id)
        if token_id in eos:
            break
        token = torch.tensor([[token_id]], dtype=torch.long)
        output = forward_with_decoupled_positions(
            model,
            token,
            next_cache,
            cache_start=cache_start + offset,
            rope_start=rope_start + offset,
        )
        next_logits = output.logits[:, -1, :]
        next_cache = output.past_key_values
    return generated


def _make_row(
    *,
    case: Mapping[str, Any],
    variant: str,
    response: str,
    generated: Sequence[int],
    first_token_id: int,
    ttft_ms: float,
    phase_timings_ms: Mapping[str, float],
    prefix_ids: Sequence[int],
    query_ids: Sequence[int],
    selected_positions: Sequence[int],
    selected_block_starts: Sequence[int],
    selected_block_scores: Sequence[float],
    selection_mode: str,
    background_value_scale: float,
    cache_mode: str,
    block_halo: int,
    selector_selected_token_count: int,
    max_new_tokens: int,
    eos_ids: set[int],
    tokenizer: Any,
) -> dict[str, Any]:
    selected_ids = [int(prefix_ids[position]) for position in selected_positions]
    return {
        "case_id": str(case["id"]),
        "task": str(case["task"]),
        "context_length": int(case["context_length"]),
        "variant": variant,
        "response": response,
        "continuation_token_ids": [int(token) for token in generated],
        "first_token_id": first_token_id,
        "generation_truncated": bool(
            len(generated) == max_new_tokens
            and (not generated or int(generated[-1]) not in eos_ids)
        ),
        "ttft_ms": ttft_ms,
        "phase_timings_ms": dict(phase_timings_ms),
        "prefix_token_count": len(prefix_ids),
        "query_token_count": len(query_ids),
        "mapped_prefix_token_count": (
            len(prefix_ids)
            if variant == "saliency_repaired_kv" and cache_mode == "mapped_repair"
            else 0
        ),
        "exact_target_repair_tokens": len(selected_ids),
        "exact_target_prefill_tokens": len(selected_ids),
        "selector_selected_token_count": selector_selected_token_count,
        "selected_token_count": len(selected_ids),
        "target_prefill_token_count": (
            len(prefix_ids) if variant == "target_native" else len(selected_ids)
        ),
        "candidate_cache_token_count_before_query": (
            len(prefix_ids)
            if variant == "target_native" or cache_mode == "mapped_repair"
            else len(selected_ids)
        ),
        "selected_token_positions": [int(position) for position in selected_positions],
        "selected_position_sha256": token_ids_sha256(selected_positions),
        "selected_token_sha256": token_ids_sha256(selected_ids),
        "selected_block_starts": [int(start) for start in selected_block_starts],
        "selected_block_scores": [float(score) for score in selected_block_scores],
        "selection_mode": selection_mode,
        "background_value_scale": background_value_scale,
        "background_value_scale_applied": (
            background_value_scale
            if variant == "saliency_repaired_kv" and cache_mode == "mapped_repair"
            else None
        ),
        "cache_mode": cache_mode,
        "block_halo": block_halo,
        "prefix_token_sha256": token_ids_sha256(prefix_ids),
        "query_token_sha256": token_ids_sha256(query_ids),
        "needle_normalized_positions": needle_normalized_positions(tokenizer, case),
    }


def _score_rows(
    cases: Sequence[Mapping[str, Any]], rows: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    aliased = [
        {
            **row,
            "variant": "mapped" if row["variant"] == "saliency_repaired_kv" else row["variant"],
        }
        for row in rows
    ]
    report = score_paired_rows(cases, aliased)
    report["aggregates"]["saliency_repaired_kv"] = report["aggregates"].pop("mapped")
    report["ttft"]["saliency_repaired_kv_mean_ms"] = report["ttft"].pop(
        "mapped_mean_ms"
    )
    for item in report["per_example"]:
        if item["variant"] == "mapped":
            item["variant"] = "saliency_repaired_kv"
    return report


def run_cases(
    *,
    cases: Sequence[Mapping[str, Any]],
    source_model: Any,
    target_model: Any,
    source_tokenizer: Any,
    target_tokenizer: Any,
    mapper: TransferMapArtifact,
    block_size: int,
    selected_token_budget: int,
    raw_head: int,
    raw_tail: int,
    attention_layer_count: int,
    max_new_tokens: int,
    selection_mode: str = "mean",
    background_value_scale: float = 1.0,
    cache_mode: str = "mapped_repair",
    block_halo: int = 0,
    attention_scorer: AttentionScorer = score_prefix_with_query_attention,
    coverage_attention_scorer: CoverageAttentionScorer = (
        score_prefix_with_query_attention_coverage
    ),
    completed_rows: Sequence[Mapping[str, Any]] = (),
    checkpoint: Any | None = None,
) -> list[dict[str, Any]]:
    """Execute native and saliency-repaired mapped-cache arms."""

    import torch

    validate_cases(cases)
    if selection_mode not in SELECTION_MODES:
        raise ValueError(f"selection_mode must be one of {SELECTION_MODES}")
    if cache_mode not in CACHE_MODES:
        raise ValueError(f"cache_mode must be one of {CACHE_MODES}")
    if block_halo < 0:
        raise ValueError("block_halo must be non-negative")
    if not math.isfinite(background_value_scale) or not (
        0.0 <= background_value_scale <= 1.0
    ):
        raise ValueError("background_value_scale must be finite and between 0 and 1")
    _validate_mapper(mapper, target_layers=int(target_model.config.num_hidden_layers))
    source_model.eval()
    target_model.eval()
    indexed = {
        (str(row["case_id"]), str(row["variant"])): dict(row)
        for row in completed_rows
    }

    for case in cases:
        case_id = str(case["id"])
        if all((case_id, variant) in indexed for variant in VARIANTS):
            continue
        source_prefix, source_query = canonical_token_ids(source_tokenizer, case)
        target_prefix, target_query = canonical_token_ids(target_tokenizer, case)
        if source_prefix != target_prefix or source_query != target_query:
            raise ValueError(f"{case_id}: source and target tokenizers differ")
        prefix_tensor = torch.tensor([target_prefix], dtype=torch.long)
        query_tensor = torch.tensor([target_query], dtype=torch.long)
        eos_ids = _eos_token_ids(target_tokenizer, target_model)

        if (case_id, "target_native") not in indexed:
            started = time.perf_counter()
            native_prefill, prefill_ms = _timed(
                torch, lambda: _prefill_cache(target_model, prefix_tensor, None, position=0)
            )
            native_state, query_ms = _timed(
                torch,
                lambda: _state_with_first_token(
                    target_model,
                    query_tensor,
                    native_prefill.past_key_values,
                    position=len(target_prefix),
                ),
            )
            _synchronize(torch)
            ttft_ms = _elapsed_ms(started)
            logits, cache, first_token = native_state
            generated = _greedy_generate(
                target_model,
                logits,
                cache,
                tokenizer=target_tokenizer,
                max_new_tokens=max_new_tokens,
                start_position=len(target_prefix) + len(target_query),
            )
            indexed[(case_id, "target_native")] = _make_row(
                case=case,
                variant="target_native",
                response=extract_final_response(target_tokenizer, generated),
                generated=generated,
                first_token_id=first_token,
                ttft_ms=ttft_ms,
                phase_timings_ms={
                    "target_prefix_prefill": prefill_ms,
                    "target_query_and_first_token": query_ms,
                },
                prefix_ids=target_prefix,
                query_ids=target_query,
                selected_positions=(),
                selected_block_starts=(),
                selected_block_scores=(),
                selection_mode=selection_mode,
                background_value_scale=background_value_scale,
                cache_mode=cache_mode,
                block_halo=block_halo,
                selector_selected_token_count=0,
                max_new_tokens=max_new_tokens,
                eos_ids=eos_ids,
                tokenizer=target_tokenizer,
            )
            del native_prefill, native_state, logits, cache
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if checkpoint is not None:
                checkpoint(list(indexed.values()))

        if (case_id, "saliency_repaired_kv") not in indexed:
            phase: dict[str, float] = {}
            _synchronize(torch)
            started = time.perf_counter()
            source_output, phase["source_full_prefix_prefill"] = _timed(
                torch,
                lambda: _prefill_cache(source_model, prefix_tensor, None, position=0),
            )
            content: object | None = None
            if cache_mode == "mapped_repair":
                content, phase["content_rope_strip"] = _timed(
                    torch,
                    lambda: _content_cache(
                        source_model, source_output.past_key_values, len(source_prefix)
                    ),
                )
            token_scores: Sequence[float] = ()
            query_token_scores: Sequence[Sequence[float]] = ()
            if selection_mode == "query_coverage":
                query_token_scores, phase["source_query_attention_scoring"] = _timed(
                    torch,
                    lambda: coverage_attention_scorer(
                        source_model,
                        query_tensor,
                        source_output.past_key_values,
                        len(source_prefix),
                        attention_layer_count,
                    ),
                )
                if not query_token_scores or any(
                    len(row) != len(source_prefix) for row in query_token_scores
                ):
                    raise ValueError(
                        "coverage attention scorer returned the wrong shape"
                    )
            else:
                token_scores, phase["source_query_attention_scoring"] = _timed(
                    torch,
                    lambda: attention_scorer(
                        source_model,
                        query_tensor,
                        source_output.past_key_values,
                        len(source_prefix),
                        attention_layer_count,
                    ),
                )
                if len(token_scores) != len(source_prefix):
                    raise ValueError("attention scorer returned the wrong token count")

            selection_started = time.perf_counter()
            if selection_mode == "query_coverage":
                selection = select_query_coverage_blocks(
                    query_token_scores,
                    block_size=block_size,
                    token_budget=selected_token_budget,
                    raw_head=raw_head,
                    raw_tail=raw_tail,
                )
            else:
                selection = select_attention_blocks(
                    token_scores,
                    block_size=block_size,
                    token_budget=selected_token_budget,
                    raw_head=raw_head,
                    raw_tail=raw_tail,
                )
            expanded_positions = expand_selected_positions(
                selection.positions,
                token_count=len(target_prefix),
                block_halo=block_halo,
            )
            selected_ids = [target_prefix[position] for position in expanded_positions]
            if cache_mode == "sparse_exact":
                validate_sparse_exact_selection(
                    selected_token_count=len(selected_ids),
                    prefix_token_count=len(target_prefix),
                )
            selected_tensor = torch.tensor([selected_ids], dtype=torch.long)
            original_positions = torch.tensor(expanded_positions, dtype=torch.long)
            phase["saliency_selection_and_materialization"] = _elapsed_ms(
                selection_started
            )

            exact_output, phase["selected_target_native_prefill"] = _timed(
                torch,
                lambda: prefill_selected_at_original_positions(
                    target_model, selected_tensor, original_positions
                ),
            )
            if cache_mode == "mapped_repair":
                if content is None:
                    raise RuntimeError("mapped repair requires source content cache")
                mapped_cache, phase["mapping_and_shard_transfer"] = _timed(
                    torch,
                    lambda: _map_and_route(
                        content,
                        target_model,
                        mapper,
                        token_count=len(source_prefix),
                        dtype=torch.bfloat16,
                    ),
                )
                candidate_cache, phase["scatter_exact_kv"] = _timed(
                    torch,
                    lambda: scatter_replace_cache_positions(
                        mapped_cache,
                        exact_output.past_key_values,
                        expanded_positions,
                        background_value_scale=background_value_scale,
                    ),
                )
                release_started = time.perf_counter()
                del mapped_cache
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                _synchronize(torch)
                phase["release_repair_workspace"] = _elapsed_ms(release_started)
                repaired_state, phase["target_query_and_first_token"] = _timed(
                    torch,
                    lambda: _state_with_first_token(
                        target_model,
                        query_tensor,
                        candidate_cache,
                        position=len(target_prefix),
                    ),
                )
            else:
                candidate_cache = exact_output.past_key_values
                repaired_state, phase["target_query_and_first_token"] = _timed(
                    torch,
                    lambda: _sparse_state_with_first_token(
                        target_model,
                        query_tensor,
                        candidate_cache,
                        cache_start=len(selected_ids),
                        rope_start=len(target_prefix),
                    ),
                )
            _synchronize(torch)
            ttft_ms = _elapsed_ms(started)
            logits, cache, first_token = repaired_state
            if cache_mode == "sparse_exact":
                generated = _sparse_greedy_generate(
                    target_model,
                    logits,
                    cache,
                    tokenizer=target_tokenizer,
                    max_new_tokens=max_new_tokens,
                    cache_start=len(selected_ids) + len(target_query),
                    rope_start=len(target_prefix) + len(target_query),
                )
            else:
                generated = _greedy_generate(
                    target_model,
                    logits,
                    cache,
                    tokenizer=target_tokenizer,
                    max_new_tokens=max_new_tokens,
                    start_position=len(target_prefix) + len(target_query),
                )
            indexed[(case_id, "saliency_repaired_kv")] = _make_row(
                case=case,
                variant="saliency_repaired_kv",
                response=extract_final_response(target_tokenizer, generated),
                generated=generated,
                first_token_id=first_token,
                ttft_ms=ttft_ms,
                phase_timings_ms=phase,
                prefix_ids=target_prefix,
                query_ids=target_query,
                selected_positions=expanded_positions,
                selected_block_starts=selection.block_starts,
                selected_block_scores=selection.block_scores,
                selection_mode=selection_mode,
                background_value_scale=background_value_scale,
                cache_mode=cache_mode,
                block_halo=block_halo,
                selector_selected_token_count=len(selection.positions),
                max_new_tokens=max_new_tokens,
                eos_ids=eos_ids,
                tokenizer=target_tokenizer,
            )
            del (
                source_output,
                content,
                candidate_cache,
                exact_output,
                repaired_state,
                logits,
                cache,
            )
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if checkpoint is not None:
                checkpoint(list(indexed.values()))

    return [
        indexed[(str(case["id"]), variant)] for case in cases for variant in VARIANTS
    ]


def run_benchmark(
    *,
    cases_path: Path,
    mapper_path: Path,
    output_path: Path,
    context_lengths: Sequence[int] | None,
    tasks: Sequence[str] | None,
    limit: int | None,
    block_size: int,
    selected_token_budget: int,
    raw_head: int,
    raw_tail: int,
    attention_layer_count: int,
    max_new_tokens: int,
    selection_mode: str,
    background_value_scale: float,
    cache_mode: str = "mapped_repair",
    block_halo: int = 0,
    source_nf4: bool = False,
    source_max_memory: Mapping[Any, Any] | None = None,
    target_max_memory: Mapping[Any, Any],
    resume: bool,
) -> dict[str, Any]:
    """Load pinned artifacts, execute paired RULER, and atomically checkpoint."""

    import torch
    from transformers import AutoTokenizer

    validate_bridge_config(
        block_size=block_size,
        selected_token_budget=selected_token_budget,
        raw_head=raw_head,
        raw_tail=raw_tail,
        attention_layer_count=attention_layer_count,
        max_new_tokens=max_new_tokens,
    )
    if selection_mode not in SELECTION_MODES:
        raise ValueError(f"selection_mode must be one of {SELECTION_MODES}")
    if cache_mode not in CACHE_MODES:
        raise ValueError(f"cache_mode must be one of {CACHE_MODES}")
    if block_halo < 0:
        raise ValueError("block_halo must be non-negative")
    if not math.isfinite(background_value_scale) or not (
        0.0 <= background_value_scale <= 1.0
    ):
        raise ValueError("background_value_scale must be finite and between 0 and 1")
    all_cases = read_jsonl(cases_path)
    validate_cases(all_cases)
    cases = filter_cases(
        all_cases, context_lengths=context_lengths, tasks=tasks, limit=limit
    )
    if not cases:
        raise ValueError("case filters selected no RULER rows")
    config = {
        "block_size": block_size,
        "selected_token_budget": selected_token_budget,
        "raw_head": raw_head,
        "raw_tail": raw_tail,
        "attention_layer_count": attention_layer_count,
        "max_new_tokens": max_new_tokens,
        "selection_mode": selection_mode,
        "background_value_scale": background_value_scale,
        "cache_mode": cache_mode,
        "block_halo": block_halo,
        "source_nf4": source_nf4,
        "source_quantization": (
            "bitsandbytes-nf4-double-quant" if source_nf4 else "none"
        ),
        "source_max_memory": (
            {str(key): value for key, value in source_max_memory.items()}
            if source_max_memory
            else None
        ),
    }
    previous: dict[str, Any] | None = None
    if resume and output_path.exists():
        loaded = json.loads(output_path.read_text(encoding="utf-8"))
        if not isinstance(loaded, dict):
            raise ValueError("cannot resume: output artifact is not a JSON object")
        previous = loaded
        if previous.get("schema_version") != SCHEMA_VERSION:
            raise ValueError("cannot resume an incompatible output artifact")
        if previous.get("repair_config") != config:
            raise ValueError("cannot resume: saliency repair configuration changed")
        if previous.get("case_ids") != [str(case["id"]) for case in cases]:
            raise ValueError("cannot resume: selected RULER cases changed")
    completed = previous.get("rows", []) if previous else []

    source_tokenizer = AutoTokenizer.from_pretrained(
        SOURCE_MODEL_ID, revision=SOURCE_REVISION, local_files_only=True
    )
    target_tokenizer = AutoTokenizer.from_pretrained(
        TARGET_MODEL_ID, revision=TARGET_REVISION, local_files_only=True
    )
    source = _load_source_model(
        source_nf4=source_nf4, source_max_memory=source_max_memory
    )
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
            f"target must be sharded over at least two CUDA devices; observed {shards}"
        )
    mapper = load_mapper_artifact(
        mapper_path, device=str(_rotary_device(target)), dtype=torch.bfloat16
    )
    _validate_mapper(mapper, target_layers=int(target.config.num_hidden_layers))
    mapper_sha = sha256_file(mapper_path)
    mapper_device = str(_rotary_device(target))
    if previous is not None and previous.get("mapper", {}).get("sha256") != mapper_sha:
        raise ValueError("cannot resume: mapper SHA-256 changed")

    def build_payload(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        complete = len(rows) == len(cases) * len(VARIANTS)
        return {
            "schema_version": SCHEMA_VERSION,
            "complete": complete,
            "source": {
                "model_id": SOURCE_MODEL_ID,
                "revision": SOURCE_REVISION,
                "dtype": "bfloat16",
                "device": "cuda:0",
                "quantization": (
                    "bitsandbytes-nf4-double-quant" if source_nf4 else "none"
                ),
                "max_memory": (
                    {str(key): value for key, value in source_max_memory.items()}
                    if source_max_memory
                    else None
                ),
            },
            "target": {
                "model_id": TARGET_MODEL_ID,
                "revision": TARGET_REVISION,
                "quantization": "bitsandbytes-nf4-double-quant",
                "cuda_shards": sorted(shards),
                "max_memory": {
                    str(key): value for key, value in target_max_memory.items()
                },
            },
            "mapper": {
                "path": str(mapper_path.resolve()),
                "sha256": mapper_sha,
                "dtype": "bfloat16",
                "device": mapper_device,
                "used": cache_mode == "mapped_repair",
            },
            "repair_config": config,
            "case_count": len(cases),
            "case_ids": [str(case["id"]) for case in cases],
            "rows": list(rows),
            "report": _score_rows(cases, rows) if complete else None,
        }

    def checkpoint(rows: Sequence[Mapping[str, Any]]) -> None:
        write_json_atomic(output_path, build_payload(rows))

    rows = run_cases(
        cases=cases,
        source_model=source,
        target_model=target,
        source_tokenizer=source_tokenizer,
        target_tokenizer=target_tokenizer,
        mapper=mapper,
        block_size=block_size,
        selected_token_budget=selected_token_budget,
        raw_head=raw_head,
        raw_tail=raw_tail,
        attention_layer_count=attention_layer_count,
        max_new_tokens=max_new_tokens,
        selection_mode=selection_mode,
        background_value_scale=background_value_scale,
        cache_mode=cache_mode,
        block_halo=block_halo,
        completed_rows=completed,
        checkpoint=checkpoint,
    )
    payload = build_payload(rows)
    write_json_atomic(output_path, payload)
    del mapper, target, source
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--mapper", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--source-nf4", action=argparse.BooleanOptionalAction, default=False
    )
    parser.add_argument("--source-max-memory", type=_parse_max_memory)
    parser.add_argument("--context-lengths", type=parse_csv_ints)
    parser.add_argument("--tasks", type=parse_csv_strings)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--block-size", type=int, default=64)
    parser.add_argument("--selected-token-budget", type=int, default=2048)
    parser.add_argument("--raw-head", type=int, default=128)
    parser.add_argument("--raw-tail", type=int, default=128)
    parser.add_argument("--attention-layer-count", type=int, default=4)
    parser.add_argument(
        "--selection-mode",
        choices=SELECTION_MODES,
        default="mean",
        help="mean attention or query-token-normalized coverage selection",
    )
    parser.add_argument(
        "--background-value-scale",
        type=float,
        default=1.0,
        help="scale mapped background values before exact selected K/V overwrite",
    )
    parser.add_argument(
        "--cache-mode",
        choices=CACHE_MODES,
        default="mapped_repair",
        help="full mapped cache with exact repair, or selected exact cache only",
    )
    parser.add_argument(
        "--block-halo",
        type=int,
        default=0,
        help="expand selected regions by this many exact tokens on each side",
    )
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument(
        "--target-max-memory",
        type=_parse_max_memory,
        default=DEFAULT_TARGET_MAX_MEMORY,
        help='JSON limits, e.g. {"0":"12GiB","1":"72GiB","cpu":"256GiB"}',
    )
    parser.add_argument("--no-resume", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    payload = run_benchmark(
        cases_path=args.cases,
        mapper_path=args.mapper,
        output_path=args.output,
        context_lengths=args.context_lengths,
        tasks=args.tasks,
        limit=args.limit,
        block_size=args.block_size,
        selected_token_budget=args.selected_token_budget,
        raw_head=args.raw_head,
        raw_tail=args.raw_tail,
        attention_layer_count=args.attention_layer_count,
        max_new_tokens=args.max_new_tokens,
        selection_mode=args.selection_mode,
        background_value_scale=args.background_value_scale,
        cache_mode=args.cache_mode,
        block_halo=args.block_halo,
        source_nf4=args.source_nf4,
        source_max_memory=args.source_max_memory,
        target_max_memory=args.target_max_memory,
        resume=not args.no_resume,
    )
    print(
        json.dumps(
            {
                "complete": payload["complete"],
                "case_count": payload["case_count"],
                "quality_retention": payload["report"]["quality_retention"],
                "output": str(args.output),
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
