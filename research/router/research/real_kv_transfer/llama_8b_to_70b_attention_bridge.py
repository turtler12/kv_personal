# pyright: reportMissingImports=false, reportUnknownMemberType=false
"""Attention-guided prompt bridge from Llama-3.1-8B to Llama-3.3-70B.

The source model prefills the complete frozen RULER document, then processes the
query against that cache.  Query states from its final layers score fixed-size
document blocks with explicit Q.K attention.  The target receives only selected
exact document tokens (in document order), the complete query, and performs a
normal native prefill/decode.  No approximate target KV cache is injected.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .artifacts import write_json_atomic
from .cache_adapter import to_legacy_cache
from .functional_benchmark_runner import _eos_token_ids, extract_final_response
from .llama_8b_to_70b_probe import (
    SOURCE_MODEL_ID,
    SOURCE_REVISION,
    TARGET_MODEL_ID,
    TARGET_REVISION,
    _load_model,
    _model_input_device,
    _parse_max_memory,
    _synchronize,
)
from .llama_8b_to_70b_ruler import (
    DEFAULT_TARGET_MAX_MEMORY,
    _greedy_generate,
    _prefill_cache,
    _state_with_first_token,
    _target_cuda_shards,
    filter_cases,
    parse_csv_ints,
    parse_csv_strings,
    score_paired_rows,
)
from .modeling import QwenRotaryAdapter
from .ruler_recall import read_jsonl, validate_cases
from .ruler_recall_runner import (
    canonical_token_ids,
    needle_normalized_positions,
    token_ids_sha256,
)

SCHEMA_VERSION = "llama-8b-to-70b-attention-bridge/v2"
VARIANTS = ("target_native", "attention_bridge")


@dataclass(frozen=True, slots=True)
class BlockSelection:
    """Deterministic token selection derived from attention-scored blocks."""

    positions: tuple[int, ...]
    block_starts: tuple[int, ...]
    block_scores: tuple[float, ...]


AttentionScorer = Callable[[Any, Any, object, int, int], Sequence[float]]
CoverageAttentionScorer = Callable[
    [Any, Any, object, int, int], Sequence[Sequence[float]]
]


def aggregate_layer_attention_scores(
    layer_scores: Sequence[Sequence[float]],
) -> list[float]:
    """Average aligned per-token scores across attention layers."""

    if not layer_scores:
        raise ValueError("at least one attention layer is required")
    width = len(layer_scores[0])
    if width == 0 or any(len(layer) != width for layer in layer_scores):
        raise ValueError("attention layers must have equal non-zero lengths")
    return [
        sum(float(layer[index]) for layer in layer_scores) / len(layer_scores)
        for index in range(width)
    ]


def select_attention_blocks(
    token_scores: Sequence[float],
    *,
    block_size: int,
    token_budget: int,
    raw_head: int,
    raw_tail: int,
) -> BlockSelection:
    """Reserve raw boundaries, then fill the budget with top attention blocks."""

    token_count = len(token_scores)
    if block_size <= 0 or token_budget <= 0:
        raise ValueError("block_size and token_budget must be positive")
    if raw_head < 0 or raw_tail < 0:
        raise ValueError("raw_head and raw_tail must be non-negative")
    if raw_head + raw_tail > token_budget:
        raise ValueError("raw_head + raw_tail must not exceed token_budget")
    if token_count == 0:
        raise ValueError("token_scores must not be empty")

    budget = min(token_budget, token_count)
    reserved = set(range(min(raw_head, token_count)))
    reserved.update(range(max(0, token_count - raw_tail), token_count))
    if len(reserved) > budget:
        # This can only occur through head/tail overlap on a short sequence.
        reserved = set(sorted(reserved)[:budget])

    ranked: list[tuple[float, int, tuple[int, ...]]] = []
    for start in range(0, token_count, block_size):
        candidates = tuple(
            position
            for position in range(start, min(start + block_size, token_count))
            if position not in reserved
        )
        if candidates:
            score = sum(float(token_scores[position]) for position in candidates)
            ranked.append((score, start, candidates))
    ranked.sort(key=lambda item: (-item[0], item[1]))

    selected = set(reserved)
    chosen: list[tuple[int, float]] = []
    for score, start, candidates in ranked:
        remaining = budget - len(selected)
        if remaining <= 0:
            break
        if len(candidates) <= remaining:
            additions = candidates
        else:
            # Preserve a strict token budget while retaining the strongest part
            # of the final selected block. Final emitted positions remain ordered.
            additions = tuple(
                sorted(
                    candidates,
                    key=lambda position: (-float(token_scores[position]), position),
                )[:remaining]
            )
        selected.update(additions)
        chosen.append((start, score))

    ordered = tuple(sorted(selected))
    return BlockSelection(
        positions=ordered,
        block_starts=tuple(start for start, _ in chosen),
        block_scores=tuple(score for _, score in chosen),
    )


def select_query_coverage_blocks(
    query_token_scores: Sequence[Sequence[float]],
    *,
    block_size: int,
    token_budget: int,
    raw_head: int,
    raw_tail: int,
) -> BlockSelection:
    """Select blocks with concave, query-token-normalized attention coverage.

    Global averaging can erase a low-mass query term when another query token has
    much larger attention magnitudes.  This selector normalizes each query token's
    prefix distribution independently, then greedily maximizes the sum of square
    roots of covered mass.  The concave objective rewards covering another query
    term before repeatedly selecting blocks for an already well-covered term.
    """

    if not query_token_scores:
        raise ValueError("at least one query-token score row is required")
    token_count = len(query_token_scores[0])
    if token_count == 0 or any(
        len(row) != token_count for row in query_token_scores
    ):
        raise ValueError("query-token score rows must have equal non-zero lengths")
    if block_size <= 0 or token_budget <= 0:
        raise ValueError("block_size and token_budget must be positive")
    if raw_head < 0 or raw_tail < 0:
        raise ValueError("raw_head and raw_tail must be non-negative")
    if raw_head + raw_tail > token_budget:
        raise ValueError("raw_head + raw_tail must not exceed token_budget")

    normalized: list[list[float]] = []
    for row in query_token_scores:
        values = [float(value) for value in row]
        if any(not math.isfinite(value) or value < 0.0 for value in values):
            raise ValueError("query-token scores must be finite and non-negative")
        total = sum(values)
        if total > 0.0:
            normalized.append([value / total for value in values])

    if not normalized:
        raise ValueError("at least one query-token score row must have positive mass")
    budget = min(token_budget, token_count)
    reserved = set(range(min(raw_head, token_count)))
    reserved.update(range(max(0, token_count - raw_tail), token_count))
    if len(reserved) > budget:
        reserved = set(sorted(reserved)[:budget])

    coverage = [sum(row[position] for position in reserved) for row in normalized]
    candidates: list[tuple[int, tuple[int, ...], tuple[float, ...]]] = []
    for start in range(0, token_count, block_size):
        positions = tuple(
            position
            for position in range(start, min(start + block_size, token_count))
            if position not in reserved
        )
        if positions:
            mass = tuple(sum(row[position] for position in positions) for row in normalized)
            candidates.append((start, positions, mass))

    selected = set(reserved)
    chosen: list[tuple[int, float]] = []
    while candidates and len(selected) < budget:
        ranked: list[
            tuple[float, int, tuple[int, ...], tuple[float, ...]]
        ] = []
        for start, positions, mass in candidates:
            gain = sum(
                math.sqrt(current + addition) - math.sqrt(current)
                for current, addition in zip(coverage, mass, strict=True)
            )
            ranked.append((gain, start, positions, mass))
        gain, start, positions, mass = min(
            ranked, key=lambda item: (-item[0], item[1])
        )
        remaining = budget - len(selected)
        if len(positions) > remaining:
            positions = tuple(
                sorted(
                    positions,
                    key=lambda position: (
                        -sum(row[position] for row in normalized),
                        position,
                    ),
                )[:remaining]
            )
            mass = tuple(
                sum(row[position] for position in positions) for row in normalized
            )
            gain = sum(
                math.sqrt(current + addition) - math.sqrt(current)
                for current, addition in zip(coverage, mass, strict=True)
            )
        selected.update(positions)
        coverage = [
            current + addition
            for current, addition in zip(coverage, mass, strict=True)
        ]
        chosen.append((start, gain))
        candidates = [candidate for candidate in candidates if candidate[0] != start]

    return BlockSelection(
        positions=tuple(sorted(selected)),
        block_starts=tuple(start for start, _ in chosen),
        block_scores=tuple(score for _, score in chosen),
    )


def validate_bridge_config(
    *,
    block_size: int,
    selected_token_budget: int,
    raw_head: int,
    raw_tail: int,
    attention_layer_count: int,
    max_new_tokens: int,
) -> None:
    if block_size <= 0 or selected_token_budget <= 0:
        raise ValueError("block_size and selected_token_budget must be positive")
    if raw_head < 0 or raw_tail < 0:
        raise ValueError("raw_head and raw_tail must be non-negative")
    if raw_head + raw_tail > selected_token_budget:
        raise ValueError("raw_head + raw_tail must not exceed selected_token_budget")
    if attention_layer_count <= 0 or max_new_tokens <= 0:
        raise ValueError("attention_layer_count and max_new_tokens must be positive")


def score_prefix_with_query_attention(
    model: Any,
    query_ids: Any,
    prefix_cache: object,
    prefix_token_count: int,
    attention_layer_count: int,
) -> list[float]:
    """Score prefix tokens from query-to-cache attention in final source layers.

    The normal cached query pass produces only query hidden states. Q projections
    are then compared with the already-cached prefix K tensors, so memory is
    O(query_tokens * prefix_tokens) one layer at a time rather than storing full
    prefix self-attention matrices.
    """

    import torch

    if attention_layer_count <= 0:
        raise ValueError("attention_layer_count must be positive")
    backbone = getattr(model, "model", None)
    layers = getattr(backbone, "layers", None)
    if backbone is None or layers is None:
        raise TypeError("source model does not expose model.layers")
    layer_count = len(layers)
    if attention_layer_count > layer_count:
        raise ValueError("attention_layer_count exceeds source layer count")

    device = _model_input_device(model)
    query_ids = query_ids.to(device)
    query_length = int(query_ids.shape[-1])
    positions = torch.arange(
        prefix_token_count,
        prefix_token_count + query_length,
        dtype=torch.long,
        device=device,
    )
    with torch.inference_mode():
        output = backbone(
            input_ids=query_ids,
            past_key_values=prefix_cache,
            cache_position=positions,
            position_ids=positions.unsqueeze(0),
            use_cache=False,
            output_hidden_states=True,
            return_dict=True,
        )
    hidden_states = output.hidden_states
    if hidden_states is None or len(hidden_states) < layer_count:
        raise RuntimeError("source model did not return per-layer query hidden states")

    legacy_cache = to_legacy_cache(prefix_cache)
    rotary = QwenRotaryAdapter(model)
    per_layer: list[list[float]] = []
    first_layer = layer_count - attention_layer_count
    with torch.inference_mode():
        for layer_index in range(first_layer, layer_count):
            attention = layers[layer_index].self_attn
            hidden = hidden_states[layer_index]
            query = attention.q_proj(hidden)
            head_count = int(
                getattr(attention, "num_heads", model.config.num_attention_heads)
            )
            head_dim = int(
                getattr(attention, "head_dim", query.shape[-1] // head_count)
            )
            query = query.view(
                query.shape[0], query_length, head_count, head_dim
            ).transpose(1, 2)
            query = rotary.apply_keys(query, positions, layer_index)

            keys = legacy_cache[layer_index][0][..., :prefix_token_count, :]
            kv_heads = int(keys.shape[1])
            if head_count % kv_heads != 0:
                raise ValueError("query heads must be divisible by cached KV heads")
            if kv_heads != head_count:
                keys = keys.repeat_interleave(head_count // kv_heads, dim=1)
            logits = torch.matmul(query.float(), keys.float().transpose(-1, -2))
            weights = torch.softmax(logits / math.sqrt(head_dim), dim=-1)
            scores = weights.mean(dim=(0, 1, 2))
            per_layer.append([float(value) for value in scores.cpu().tolist()])
            del query, keys, logits, weights, scores
    return aggregate_layer_attention_scores(per_layer)


def score_prefix_with_query_attention_coverage(
    model: Any,
    query_ids: Any,
    prefix_cache: object,
    prefix_token_count: int,
    attention_layer_count: int,
) -> list[list[float]]:
    """Return one prefix-attention distribution per query token.

    Scores are averaged over attention heads and the requested final source
    layers, but query tokens remain separate so selection can preserve coverage.
    """

    import torch

    if attention_layer_count <= 0:
        raise ValueError("attention_layer_count must be positive")
    backbone = getattr(model, "model", None)
    layers = getattr(backbone, "layers", None)
    if backbone is None or layers is None:
        raise TypeError("source model does not expose model.layers")
    layer_count = len(layers)
    if attention_layer_count > layer_count:
        raise ValueError("attention_layer_count exceeds source layer count")

    device = _model_input_device(model)
    query_ids = query_ids.to(device)
    query_length = int(query_ids.shape[-1])
    positions = torch.arange(
        prefix_token_count,
        prefix_token_count + query_length,
        dtype=torch.long,
        device=device,
    )
    with torch.inference_mode():
        output = backbone(
            input_ids=query_ids,
            past_key_values=prefix_cache,
            cache_position=positions,
            position_ids=positions.unsqueeze(0),
            use_cache=False,
            output_hidden_states=True,
            return_dict=True,
        )
    hidden_states = output.hidden_states
    if hidden_states is None or len(hidden_states) < layer_count:
        raise RuntimeError("source model did not return per-layer query hidden states")

    legacy_cache = to_legacy_cache(prefix_cache)
    rotary = QwenRotaryAdapter(model)
    accumulated = torch.zeros(
        (query_length, prefix_token_count), dtype=torch.float32, device=device
    )
    first_layer = layer_count - attention_layer_count
    with torch.inference_mode():
        for layer_index in range(first_layer, layer_count):
            attention = layers[layer_index].self_attn
            hidden = hidden_states[layer_index]
            query = attention.q_proj(hidden)
            head_count = int(
                getattr(attention, "num_heads", model.config.num_attention_heads)
            )
            head_dim = int(
                getattr(attention, "head_dim", query.shape[-1] // head_count)
            )
            query = query.view(
                query.shape[0], query_length, head_count, head_dim
            ).transpose(1, 2)
            query = rotary.apply_keys(query, positions, layer_index)
            keys = legacy_cache[layer_index][0][..., :prefix_token_count, :]
            kv_heads = int(keys.shape[1])
            if head_count % kv_heads != 0:
                raise ValueError("query heads must be divisible by cached KV heads")
            if kv_heads != head_count:
                keys = keys.repeat_interleave(head_count // kv_heads, dim=1)
            logits = torch.matmul(query.float(), keys.float().transpose(-1, -2))
            weights = torch.softmax(logits / math.sqrt(head_dim), dim=-1)
            accumulated.add_(weights.mean(dim=(0, 1)))
            del query, keys, logits, weights
    return (accumulated / attention_layer_count).cpu().tolist()


def _elapsed_ms(started: float) -> float:
    return (time.perf_counter() - started) * 1000.0


def _timed(torch: Any, operation: Any) -> tuple[Any, float]:
    _synchronize(torch)
    started = time.perf_counter()
    result = operation()
    _synchronize(torch)
    return result, _elapsed_ms(started)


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
        "target_prefill_token_count": (
            len(prefix_ids) if variant == "target_native" else len(selected_ids)
        ),
        "selected_token_count": len(selected_ids),
        "selected_token_positions": [int(position) for position in selected_positions],
        "selected_position_sha256": token_ids_sha256(selected_positions),
        "selected_token_sha256": token_ids_sha256(selected_ids),
        "selected_block_starts": [int(start) for start in selected_block_starts],
        "selected_block_scores": [float(score) for score in selected_block_scores],
        "prefix_token_sha256": token_ids_sha256(prefix_ids),
        "query_token_sha256": token_ids_sha256(query_ids),
        "needle_normalized_positions": needle_normalized_positions(tokenizer, case),
    }


def _score_bridge_rows(
    cases: Sequence[Mapping[str, Any]], rows: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    """Reuse canonical paired scoring without mislabeling prompt selection as KV mapping."""

    aliased = [
        {
            **row,
            "variant": (
                "mapped" if row["variant"] == "attention_bridge" else row["variant"]
            ),
        }
        for row in rows
    ]
    report = score_paired_rows(cases, aliased)
    report["aggregates"]["attention_bridge"] = report["aggregates"].pop("mapped")
    report["ttft"]["attention_bridge_mean_ms"] = report["ttft"].pop(
        "mapped_mean_ms"
    )
    for item in report["per_example"]:
        if item["variant"] == "mapped":
            item["variant"] = "attention_bridge"
    return report


def run_cases(
    *,
    cases: Sequence[Mapping[str, Any]],
    source_model: Any,
    target_model: Any,
    source_tokenizer: Any,
    target_tokenizer: Any,
    block_size: int,
    selected_token_budget: int,
    raw_head: int,
    raw_tail: int,
    attention_layer_count: int,
    max_new_tokens: int,
    attention_scorer: AttentionScorer = score_prefix_with_query_attention,
    completed_rows: Sequence[Mapping[str, Any]] = (),
    checkpoint: Any | None = None,
) -> list[dict[str, Any]]:
    """Execute paired native-target and attention-bridge RULER cases."""

    import torch

    validate_cases(cases)
    if max_new_tokens <= 0:
        raise ValueError("max_new_tokens must be positive")
    source_model.eval()
    target_model.eval()
    indexed = {
        (str(row["case_id"]), str(row["variant"])): dict(row) for row in completed_rows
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
                torch,
                lambda: _prefill_cache(target_model, prefix_tensor, None, position=0),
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
                max_new_tokens=max_new_tokens,
                eos_ids=eos_ids,
                tokenizer=target_tokenizer,
            )
            del native_prefill, native_state, logits, cache
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if checkpoint is not None:
                checkpoint(list(indexed.values()))

        if (case_id, "attention_bridge") not in indexed:
            phase: dict[str, float] = {}
            _synchronize(torch)
            started = time.perf_counter()
            source_prefill, phase["source_full_prefix_prefill"] = _timed(
                torch,
                lambda: _prefill_cache(source_model, prefix_tensor, None, position=0),
            )
            token_scores, phase["source_query_attention_scoring"] = _timed(
                torch,
                lambda: attention_scorer(
                    source_model,
                    query_tensor,
                    source_prefill.past_key_values,
                    len(source_prefix),
                    attention_layer_count,
                ),
            )
            if len(token_scores) != len(source_prefix):
                raise ValueError(
                    "attention scorer returned "
                    f"{len(token_scores)} scores for {len(source_prefix)} prefix tokens"
                )

            selection_started = time.perf_counter()
            selection = select_attention_blocks(
                token_scores,
                block_size=block_size,
                token_budget=selected_token_budget,
                raw_head=raw_head,
                raw_tail=raw_tail,
            )
            selected_ids = [target_prefix[position] for position in selection.positions]
            selected_tensor = torch.tensor([selected_ids], dtype=torch.long)
            phase["block_selection_and_materialization"] = _elapsed_ms(
                selection_started
            )

            selected_prefill, phase["target_selected_prefix_prefill"] = _timed(
                torch,
                lambda: _prefill_cache(target_model, selected_tensor, None, position=0),
            )
            bridge_state, phase["target_query_and_first_token"] = _timed(
                torch,
                lambda: _state_with_first_token(
                    target_model,
                    query_tensor,
                    selected_prefill.past_key_values,
                    position=len(selected_ids),
                ),
            )
            _synchronize(torch)
            ttft_ms = _elapsed_ms(started)
            logits, cache, first_token = bridge_state
            generated = _greedy_generate(
                target_model,
                logits,
                cache,
                tokenizer=target_tokenizer,
                max_new_tokens=max_new_tokens,
                start_position=len(selected_ids) + len(target_query),
            )
            indexed[(case_id, "attention_bridge")] = _make_row(
                case=case,
                variant="attention_bridge",
                response=extract_final_response(target_tokenizer, generated),
                generated=generated,
                first_token_id=first_token,
                ttft_ms=ttft_ms,
                phase_timings_ms=phase,
                prefix_ids=target_prefix,
                query_ids=target_query,
                selected_positions=selection.positions,
                selected_block_starts=selection.block_starts,
                selected_block_scores=selection.block_scores,
                max_new_tokens=max_new_tokens,
                eos_ids=eos_ids,
                tokenizer=target_tokenizer,
            )
            del source_prefill, selected_prefill, bridge_state, logits, cache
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
    target_max_memory: Mapping[Any, Any],
    resume: bool,
) -> dict[str, Any]:
    """Load pinned models, run frozen paired cases, and checkpoint results."""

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
    }
    previous: dict[str, Any] | None = None
    if resume and output_path.exists():
        loaded = json.loads(output_path.read_text(encoding="utf-8"))
        if not isinstance(loaded, dict):
            raise ValueError("cannot resume: output artifact is not a JSON object")
        previous = loaded
        if previous.get("schema_version") != SCHEMA_VERSION:
            raise ValueError("cannot resume an incompatible output artifact")
        if previous.get("bridge_config") != config:
            raise ValueError("cannot resume: bridge configuration changed")
        if previous.get("case_ids") != [str(case["id"]) for case in cases]:
            raise ValueError("cannot resume: selected RULER cases changed")
    completed = previous.get("rows", []) if previous else []

    source_tokenizer = AutoTokenizer.from_pretrained(
        SOURCE_MODEL_ID, revision=SOURCE_REVISION, local_files_only=True
    )
    target_tokenizer = AutoTokenizer.from_pretrained(
        TARGET_MODEL_ID, revision=TARGET_REVISION, local_files_only=True
    )
    source = _load_model(SOURCE_MODEL_ID, SOURCE_REVISION, device_map={"": "cuda:0"})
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
            "bridge_config": config,
            "case_count": len(cases),
            "case_ids": [str(case["id"]) for case in cases],
            "rows": list(rows),
            "report": _score_bridge_rows(cases, rows) if complete else None,
        }

    def checkpoint(rows: Sequence[Mapping[str, Any]]) -> None:
        write_json_atomic(output_path, build_payload(rows))

    rows = run_cases(
        cases=cases,
        source_model=source,
        target_model=target,
        source_tokenizer=source_tokenizer,
        target_tokenizer=target_tokenizer,
        block_size=block_size,
        selected_token_budget=selected_token_budget,
        raw_head=raw_head,
        raw_tail=raw_tail,
        attention_layer_count=attention_layer_count,
        max_new_tokens=max_new_tokens,
        completed_rows=completed,
        checkpoint=checkpoint,
    )
    payload = build_payload(rows)
    write_json_atomic(output_path, payload)
    del target, source
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--context-lengths", type=parse_csv_ints)
    parser.add_argument("--tasks", type=parse_csv_strings)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--block-size", type=int, default=64)
    parser.add_argument("--selected-token-budget", type=int, default=2048)
    parser.add_argument("--raw-head", type=int, default=128)
    parser.add_argument("--raw-tail", type=int, default=128)
    parser.add_argument("--attention-layer-count", type=int, default=4)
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
    try:
        payload = run_benchmark(
            cases_path=args.cases,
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
            target_max_memory=args.target_max_memory,
            resume=not args.no_resume,
        )
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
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
