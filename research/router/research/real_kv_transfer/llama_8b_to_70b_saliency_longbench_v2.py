# pyright: reportMissingImports=false, reportUnknownMemberType=false
"""Paired LongBench v2 benchmark for saliency-repaired 8B->70B KV transfer.

The candidate maps the complete source document cache into all target layers,
recomputes exact target K/V only for query-salient tokens at their original
positions, scatters those entries into the mapped cache, and evaluates the
identical multiple-choice query with constrained A/B/C/D logits.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, cast

from .artifacts import sha256_file, write_json_atomic
from .cache_adapter import to_legacy_cache
from .llama_8b_to_70b_attention_bridge import (
    AttentionScorer,
    BlockSelection,
    CoverageAttentionScorer,
    select_attention_blocks,
    select_query_coverage_blocks,
)
from .llama_8b_to_70b_attention_longbench_v2 import (
    parse_case,
    score_rows as score_attention_rows,
    validate_config,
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
from .llama_8b_to_70b_ruler import (
    DEFAULT_TARGET_MAX_MEMORY,
    _content_cache,
    _map_and_route,
    _prefill_cache,
    _state_with_first_token,
    _target_cuda_shards,
)
from .llama_8b_to_70b_saliency_repair import (
    SELECTION_MODES,
    prefill_selected_at_original_positions,
    scatter_replace_cache_positions,
)
from .longbench_v2 import CATEGORIES, PILOT_CASE_COUNT, validate_cases
from .longbench_v2_runner import _argmax_choice, _choice_token_ids, _encode_boundary
from .mapper import TransferMapArtifact, load_mapper_artifact
from .modeling import QwenRotaryAdapter
from .ruler_recall import read_jsonl
from .ruler_recall_runner import token_ids_sha256

SCHEMA_VERSION = "llama-8b-to-70b-saliency-longbench-v2/v18"
VARIANTS = ("target_native", "saliency_repaired_kv")
CACHE_MODES = ("mapped_repair", "sparse_exact")
LONG_BENCH_SELECTION_MODES = (*SELECTION_MODES, "hybrid_lexical", "query_max")


def validate_hybrid_lexical_weight(value: float) -> None:
    if not math.isfinite(value) or value < 0.0 or value > 1.0:
        raise ValueError("hybrid_lexical_weight must be finite and in [0, 1]")


def validate_source_logit_weight(value: float) -> None:
    if not math.isfinite(value) or value < 0.0 or value > 1.0:
        raise ValueError("source_logit_weight must be finite and in [0, 1]")


def parse_category_source_logit_weights(value: str) -> dict[str, float]:
    """Parse exact official category-to-source-logit-weight JSON."""

    try:
        loaded = json.loads(value)
    except json.JSONDecodeError as exc:
        raise argparse.ArgumentTypeError(
            "category source logit weights must be valid JSON"
        ) from exc
    if not isinstance(loaded, dict) or not loaded:
        raise argparse.ArgumentTypeError(
            "category source logit weights must be a non-empty JSON object"
        )
    unknown = sorted(set(loaded) - set(CATEGORIES))
    if unknown:
        raise argparse.ArgumentTypeError(
            f"category source logit weights contain unknown category names: {unknown}"
        )
    parsed: dict[str, float] = {}
    for category, weight in loaded.items():
        if isinstance(weight, bool) or not isinstance(weight, (int, float)):
            raise argparse.ArgumentTypeError(
                f"source logit weight for {category!r} must be a finite number in [0, 1]"
            )
        numeric = float(weight)
        try:
            validate_source_logit_weight(numeric)
        except ValueError as exc:
            raise argparse.ArgumentTypeError(str(exc)) from exc
        parsed[str(category)] = numeric
    return parsed


def validate_category_source_logit_weights(
    category_weights: Mapping[str, float] | None,
) -> None:
    if category_weights is None:
        return
    unknown = sorted(set(category_weights) - set(CATEGORIES))
    if unknown:
        raise ValueError(f"unknown LongBench-v2 category source weights: {unknown}")
    for weight in category_weights.values():
        if isinstance(weight, bool) or not isinstance(weight, (int, float)):
            raise ValueError("category source logit weights must be numeric")
        validate_source_logit_weight(float(weight))


def source_logit_weight_for_category(
    category: str,
    *,
    source_logit_weight: float,
    category_weights: Mapping[str, float] | None,
) -> float:
    if category not in CATEGORIES:
        raise ValueError(f"unknown LongBench-v2 category: {category!r}")
    validate_source_logit_weight(source_logit_weight)
    validate_category_source_logit_weights(category_weights)
    if category_weights is None:
        return source_logit_weight
    return float(category_weights.get(category, source_logit_weight))


def normalized_category_source_logit_weights(
    category_weights: Mapping[str, float] | None,
) -> dict[str, float] | None:
    validate_category_source_logit_weights(category_weights)
    if category_weights is None:
        return None
    return {
        category: float(weight)
        for category, weight in sorted(category_weights.items())
    }


def any_source_logit_weight_enabled(
    source_logit_weight: float,
    category_weights: Mapping[str, float] | None,
) -> bool:
    validate_source_logit_weight(source_logit_weight)
    validate_category_source_logit_weights(category_weights)
    return source_logit_weight > 0.0 or any(
        float(weight) > 0.0 for weight in (category_weights or {}).values()
    )


def validate_source_logit_runtime(
    *,
    source_logit_weight: float,
    category_weights: Mapping[str, float] | None,
    cache_mode: str,
    custom_scorer: bool,
) -> None:
    enabled = any_source_logit_weight_enabled(
        source_logit_weight, category_weights
    )
    if enabled and cache_mode != "sparse_exact":
        raise ValueError("positive source logit weights require sparse_exact cache mode")
    if enabled and custom_scorer:
        raise ValueError(
            "positive source logit weights require the native source attention scorer"
        )


def blend_choice_logprobs(
    target_logits: Mapping[str, float],
    source_logits: Mapping[str, float],
    *,
    source_weight: float,
) -> dict[str, float]:
    """Blend normalized four-choice evidence from source and target models."""

    validate_source_logit_weight(source_weight)
    choices = ("A", "B", "C", "D")
    if set(target_logits) != set(choices) or set(source_logits) != set(choices):
        raise ValueError("choice logits must contain exactly A, B, C, and D")

    def normalized(values: Mapping[str, float]) -> dict[str, float]:
        scores = {choice: float(values[choice]) for choice in choices}
        if any(not math.isfinite(value) for value in scores.values()):
            raise ValueError("choice logits must be finite")
        maximum = max(scores.values())
        log_normalizer = maximum + math.log(
            sum(math.exp(value - maximum) for value in scores.values())
        )
        return {choice: scores[choice] - log_normalizer for choice in choices}

    target_logprobs = normalized(target_logits)
    source_logprobs = normalized(source_logits)
    return {
        choice: (1.0 - source_weight) * target_logprobs[choice]
        + source_weight * source_logprobs[choice]
        for choice in choices
    }


def parse_category_selection_modes(value: str) -> dict[str, str]:
    """Parse exact official category-to-selection-mode JSON."""

    try:
        loaded = json.loads(value)
    except json.JSONDecodeError as exc:
        raise argparse.ArgumentTypeError(
            "category selection modes must be valid JSON"
        ) from exc
    if not isinstance(loaded, dict) or not loaded:
        raise argparse.ArgumentTypeError(
            "category selection modes must be a non-empty JSON object"
        )
    unknown = sorted(set(loaded) - set(CATEGORIES))
    if unknown:
        raise argparse.ArgumentTypeError(
            f"category selection modes contain unknown category names: {unknown}"
        )
    parsed: dict[str, str] = {}
    for category, mode in loaded.items():
        if not isinstance(mode, str) or mode not in LONG_BENCH_SELECTION_MODES:
            raise argparse.ArgumentTypeError(
                f"selection mode for {category!r} must be one of "
                f"{LONG_BENCH_SELECTION_MODES}"
            )
        parsed[str(category)] = mode
    return parsed


def validate_category_selection_modes(
    category_modes: Mapping[str, str] | None,
) -> None:
    if category_modes is None:
        return
    unknown = sorted(set(category_modes) - set(CATEGORIES))
    if unknown:
        raise ValueError(f"unknown LongBench-v2 category modes: {unknown}")
    invalid = {
        category: mode
        for category, mode in category_modes.items()
        if mode not in LONG_BENCH_SELECTION_MODES
    }
    if invalid:
        raise ValueError(
            f"invalid LongBench-v2 category selection modes: {invalid}"
        )


def selection_mode_for_category(
    category: str,
    *,
    selection_mode: str,
    category_modes: Mapping[str, str] | None,
) -> str:
    if category not in CATEGORIES:
        raise ValueError(f"unknown LongBench-v2 category: {category!r}")
    if selection_mode not in LONG_BENCH_SELECTION_MODES:
        raise ValueError(
            f"selection_mode must be one of {LONG_BENCH_SELECTION_MODES}"
        )
    if category_modes is None:
        return selection_mode
    return str(category_modes.get(category, selection_mode))


def bm25_lexical_block_scores(
    document_ids: Sequence[int], query_ids: Sequence[int], *, block_size: int
) -> list[float]:
    """Score document blocks with deterministic token-ID BM25 relevance."""

    if block_size <= 0:
        raise ValueError("block_size must be positive")
    if not document_ids:
        raise ValueError("document_ids must not be empty")
    blocks = [
        [int(token) for token in document_ids[start : start + block_size]]
        for start in range(0, len(document_ids), block_size)
    ]
    query_terms = sorted({int(token) for token in query_ids})
    if not query_terms:
        return [0.0] * len(blocks)
    block_term_counts = [Counter(block) for block in blocks]
    document_frequency = {
        term: sum(term in counts for counts in block_term_counts)
        for term in query_terms
    }
    present_terms = [term for term in query_terms if document_frequency[term] > 0]
    if not present_terms:
        return [0.0] * len(blocks)

    block_count = len(blocks)
    average_length = sum(len(block) for block in blocks) / block_count
    k1 = 1.2
    b = 0.75
    scores: list[float] = []
    for block, counts in zip(blocks, block_term_counts, strict=True):
        length_normalizer = 1.0 - b + b * len(block) / average_length
        score = 0.0
        for term in present_terms:
            frequency = counts[term]
            if frequency == 0:
                continue
            frequency_in_blocks = document_frequency[term]
            inverse_document_frequency = math.log(
                1.0
                + (block_count - frequency_in_blocks + 0.5)
                / (frequency_in_blocks + 0.5)
            )
            score += inverse_document_frequency * (
                frequency * (k1 + 1.0)
                / (frequency + k1 * length_normalizer)
            )
        scores.append(score)
    return scores


def robust_minmax_normalize(values: Sequence[float]) -> list[float]:
    """Normalize finite scores; constant/non-finite inputs contribute zero."""

    if not values:
        return []
    finite = [float(value) for value in values]
    if any(not math.isfinite(value) for value in finite):
        raise ValueError("selector scores must be finite")
    minimum = min(finite)
    span = max(finite) - minimum
    if span <= 1e-12:
        return [0.0] * len(finite)
    return [(value - minimum) / span for value in finite]


def select_hybrid_lexical_attention_blocks(
    token_scores: Sequence[float],
    document_ids: Sequence[int],
    query_ids: Sequence[int],
    *,
    block_size: int,
    token_budget: int,
    raw_head: int,
    raw_tail: int,
    lexical_weight: float = 0.5,
) -> BlockSelection:
    """Select blocks from equally weighted normalized lexical/attention scores."""

    token_count = len(document_ids)
    if len(token_scores) != token_count or token_count == 0:
        raise ValueError("token scores and document IDs must align and be non-empty")
    if block_size <= 0 or token_budget <= 0:
        raise ValueError("block_size and token_budget must be positive")
    if raw_head < 0 or raw_tail < 0 or raw_head + raw_tail > token_budget:
        raise ValueError("raw head/tail reservations exceed the token budget")
    validate_hybrid_lexical_weight(lexical_weight)

    budget = min(token_budget, token_count)
    reserved = set(range(min(raw_head, token_count)))
    reserved.update(range(max(0, token_count - raw_tail), token_count))
    if len(reserved) > budget:
        reserved = set(sorted(reserved)[:budget])

    starts = list(range(0, token_count, block_size))
    lexical = bm25_lexical_block_scores(
        document_ids, query_ids, block_size=block_size
    )
    candidates_by_block = [
        tuple(
            position
            for position in range(start, min(start + block_size, token_count))
            if position not in reserved
        )
        for start in starts
    ]
    available_indices = [
        index for index, candidates in enumerate(candidates_by_block) if candidates
    ]
    attention = [
        sum(float(token_scores[position]) for position in candidates_by_block[index])
        for index in available_indices
    ]
    lexical_normalized = robust_minmax_normalize(
        [lexical[index] for index in available_indices]
    )
    attention_normalized = robust_minmax_normalize(attention)
    combined = [
        lexical_weight * lexical_score + (1.0 - lexical_weight) * attention_score
        for lexical_score, attention_score in zip(
            lexical_normalized, attention_normalized, strict=True
        )
    ]
    ranked: list[tuple[float, int, tuple[int, ...]]] = []
    for score, index in zip(combined, available_indices, strict=True):
        ranked.append((score, starts[index], candidates_by_block[index]))
    ranked.sort(key=lambda item: (-item[0], item[1]))

    selected = set(reserved)
    chosen: list[tuple[int, float]] = []
    for score, start, candidates in ranked:
        remaining = budget - len(selected)
        if remaining <= 0:
            break
        additions = candidates
        if len(additions) > remaining:
            additions = tuple(
                sorted(
                    candidates,
                    key=lambda position: (-float(token_scores[position]), position),
                )[:remaining]
            )
        selected.update(additions)
        chosen.append((start, score))
    return BlockSelection(
        positions=tuple(sorted(selected)),
        block_starts=tuple(start for start, _ in chosen),
        block_scores=tuple(score for _, score in chosen),
    )


def split_selector_query_tail(
    document_ids: Sequence[int],
    query_ids: Sequence[int],
    *,
    selector_query_tail_tokens: int,
) -> tuple[list[int], list[int]]:
    """Move a document tail into the source-only selector query."""

    if selector_query_tail_tokens < 0:
        raise ValueError("selector_query_tail_tokens must be non-negative")
    document = [int(token) for token in document_ids]
    query = [int(token) for token in query_ids]
    if selector_query_tail_tokens == 0:
        return document, query
    if selector_query_tail_tokens >= len(document):
        raise ValueError(
            "selector_query_tail_tokens must leave at least one source prefix token"
        )
    split_at = len(document) - selector_query_tail_tokens
    return document[:split_at], document[split_at:] + query


def validate_selector_query_tail_config(
    *, selector_query_tail_tokens: int, raw_tail: int, cache_mode: str
) -> None:
    if selector_query_tail_tokens < 0:
        raise ValueError("selector_query_tail_tokens must be non-negative")
    if selector_query_tail_tokens > raw_tail:
        raise ValueError("raw_tail must be at least selector_query_tail_tokens")
    if selector_query_tail_tokens and cache_mode != "sparse_exact":
        raise ValueError(
            "selector query-tail splitting is supported only for sparse_exact"
        )


def extend_selector_scores_with_zero_tail(
    scores: Sequence[float] | Sequence[Sequence[float]],
    *,
    prefix_token_count: int,
    selector_query_tail_tokens: int,
    preserve_query_tokens: bool,
) -> list[float] | list[list[float]]:
    """Restore selector score width to the unchanged full document length."""

    if selector_query_tail_tokens < 0:
        raise ValueError("selector_query_tail_tokens must be non-negative")
    zero_tail = [0.0] * selector_query_tail_tokens
    if preserve_query_tokens:
        coverage_scores = cast(Sequence[Sequence[float]], scores)
        rows = [[float(value) for value in row] for row in coverage_scores]
        if not rows or any(len(row) != prefix_token_count for row in rows):
            raise ValueError("coverage selector scores have the wrong prefix width")
        return [row + zero_tail for row in rows]
    mean_scores = cast(Sequence[float], scores)
    flat = [float(value) for value in mean_scores]
    if len(flat) != prefix_token_count:
        raise ValueError("mean selector scores have the wrong prefix width")
    return flat + zero_tail


def parse_category_selector_max_tokens(value: str) -> dict[str, int]:
    """Parse strict official LongBench-v2 category-to-budget JSON."""

    try:
        loaded = json.loads(value)
    except json.JSONDecodeError as exc:
        raise argparse.ArgumentTypeError("category budgets must be valid JSON") from exc
    if not isinstance(loaded, dict) or not loaded:
        raise argparse.ArgumentTypeError(
            "category budgets must be a non-empty JSON object"
        )
    unknown = sorted(set(loaded) - set(CATEGORIES))
    if unknown:
        raise argparse.ArgumentTypeError(
            f"category budgets contain unknown category names: {unknown}"
        )
    parsed: dict[str, int] = {}
    for category, budget in loaded.items():
        if isinstance(budget, bool) or not isinstance(budget, int) or budget <= 0:
            raise argparse.ArgumentTypeError(
                f"category budget for {category!r} must be a positive integer"
            )
        parsed[str(category)] = budget
    return parsed


def validate_category_selector_budgets(
    category_budgets: Mapping[str, int] | None,
    *,
    min_selected_token_budget: int,
    raw_head: int,
    raw_tail: int,
) -> None:
    if category_budgets is None:
        return
    unknown = sorted(set(category_budgets) - set(CATEGORIES))
    if unknown:
        raise ValueError(f"unknown LongBench-v2 category budgets: {unknown}")
    required_minimum = max(min_selected_token_budget, raw_head + raw_tail)
    for category, budget in category_budgets.items():
        if isinstance(budget, bool) or not isinstance(budget, int) or budget <= 0:
            raise ValueError(f"category budget for {category!r} must be positive")
        if budget < required_minimum:
            raise ValueError(
                f"category budget for {category!r} must be at least "
                f"{required_minimum} to satisfy minimum/head/tail constraints"
            )


def selector_max_tokens_for_category(
    category: str,
    *,
    selected_token_budget: int,
    category_budgets: Mapping[str, int] | None,
) -> int:
    if category not in CATEGORIES:
        raise ValueError(f"unknown LongBench-v2 category: {category!r}")
    if category_budgets is None:
        return selected_token_budget
    return int(category_budgets.get(category, selected_token_budget))


def parse_category_selected_token_fractions(value: str) -> dict[str, float]:
    """Parse strict official LongBench-v2 category-to-fraction JSON."""

    try:
        loaded = json.loads(value)
    except json.JSONDecodeError as exc:
        raise argparse.ArgumentTypeError(
            "category selected token fractions must be valid JSON"
        ) from exc
    if not isinstance(loaded, dict) or not loaded:
        raise argparse.ArgumentTypeError(
            "category selected token fractions must be a non-empty JSON object"
        )
    try:
        validate_category_selected_token_fractions(loaded)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc
    return {str(category): float(fraction) for category, fraction in loaded.items()}


def validate_category_selected_token_fractions(
    category_fractions: Mapping[str, float] | None,
) -> None:
    if category_fractions is None:
        return
    unknown = sorted(set(category_fractions) - set(CATEGORIES))
    if unknown:
        raise ValueError(
            f"unknown LongBench-v2 category selected token fractions: {unknown}"
        )
    for category, fraction in category_fractions.items():
        if isinstance(fraction, bool) or not isinstance(fraction, (int, float)):
            raise ValueError(
                f"selected token fraction for {category!r} must be numeric"
            )
        numeric = float(fraction)
        if not math.isfinite(numeric) or numeric <= 0.0 or numeric > 1.0:
            raise ValueError(
                f"selected token fraction for {category!r} must be finite and in (0, 1]"
            )


def normalized_category_selected_token_fractions(
    category_fractions: Mapping[str, float] | None,
) -> dict[str, float] | None:
    validate_category_selected_token_fractions(category_fractions)
    if category_fractions is None:
        return None
    return {
        category: float(fraction)
        for category, fraction in sorted(category_fractions.items())
    }


def selected_token_fraction_for_category(
    category: str,
    *,
    selected_token_fraction: float | None,
    category_fractions: Mapping[str, float] | None,
) -> float | None:
    if category not in CATEGORIES:
        raise ValueError(f"unknown LongBench-v2 category: {category!r}")
    validate_category_selected_token_fractions(category_fractions)
    if category_fractions is not None and category in category_fractions:
        return float(category_fractions[category])
    return selected_token_fraction


def expand_positions_with_halo(
    selected_positions: Sequence[int], *, token_count: int, block_halo: int
) -> tuple[int, ...]:
    """Expand selected contiguous regions with clipped, deduplicated halos."""

    if block_halo < 0:
        raise ValueError("block_halo must be non-negative")
    if token_count <= 0:
        raise ValueError("token_count must be positive")
    positions = tuple(int(position) for position in selected_positions)
    if not positions:
        raise ValueError("selected positions must not be empty")
    if any(position < 0 or position >= token_count for position in positions):
        raise ValueError("selected position is out of range")
    if any(right <= left for left, right in zip(positions, positions[1:])):
        raise ValueError("selected positions must be strictly increasing")
    if block_halo == 0:
        return positions

    expanded: set[int] = set()
    region_start = positions[0]
    region_end = positions[0]
    for position in positions[1:]:
        if position == region_end + 1:
            region_end = position
            continue
        expanded.update(
            range(
                max(0, region_start - block_halo),
                min(token_count, region_end + block_halo + 1),
            )
        )
        region_start = region_end = position
    expanded.update(
        range(
            max(0, region_start - block_halo),
            min(token_count, region_end + block_halo + 1),
        )
    )
    return tuple(sorted(expanded))


def validate_candidate_selected_positions(
    positions: Sequence[int], *, document_token_count: int
) -> None:
    """Reject invalid or effectively full target candidate prefills."""

    normalized = [int(position) for position in positions]
    if document_token_count <= 0:
        raise ValueError("document_token_count must be positive")
    if not normalized:
        raise ValueError("candidate selected positions must not be empty")
    if len(set(normalized)) != len(normalized):
        raise ValueError("candidate selected positions must not contain duplicates")
    if any(position < 0 or position >= document_token_count for position in normalized):
        raise ValueError("candidate selected positions are out of range")
    if len(normalized) >= document_token_count:
        raise ValueError(
            "candidate selection must remain smaller than the full document"
        )


def validate_adaptive_budget_config(
    *,
    selected_token_budget: int,
    selected_token_fraction: float | None,
    min_selected_token_budget: int,
    raw_head: int,
    raw_tail: int,
) -> None:
    """Validate fixed or adaptive repair-budget controls."""

    if selected_token_budget <= 0:
        raise ValueError("selected_token_budget must be positive")
    if min_selected_token_budget < 0:
        raise ValueError("min_selected_token_budget must be non-negative")
    if min_selected_token_budget > selected_token_budget:
        raise ValueError(
            "min_selected_token_budget must not exceed selected_token_budget"
        )
    if min_selected_token_budget and (
        min_selected_token_budget < raw_head + raw_tail
    ):
        raise ValueError(
            "nonzero min_selected_token_budget must cover raw_head + raw_tail"
        )
    if selected_token_fraction is not None and (
        not math.isfinite(selected_token_fraction)
        or selected_token_fraction <= 0.0
        or selected_token_fraction > 1.0
    ):
        raise ValueError("selected_token_fraction must be finite and in (0, 1]")


def effective_selected_token_budget(
    *,
    document_token_count: int,
    block_size: int,
    selected_token_budget: int,
    selected_token_fraction: float | None,
    min_selected_token_budget: int,
) -> int:
    """Return the bounded, block-aligned adaptive budget for one document."""

    if document_token_count <= 0:
        raise ValueError("document_token_count must be positive")
    if block_size <= 0:
        raise ValueError("block_size must be positive")
    if selected_token_fraction is None:
        return min(selected_token_budget, document_token_count)
    fractional = (
        math.floor(document_token_count * selected_token_fraction / block_size)
        * block_size
    )
    return min(
        selected_token_budget,
        document_token_count,
        max(min_selected_token_budget, fractional),
    )


def _prefill_cache_chunked(model: Any, ids: Any, chunk_size: int) -> Any:
    """Build one exact cache in deterministic chunks at original positions."""

    if chunk_size <= 0:
        raise ValueError("prefill chunk size must be positive")
    if ids.ndim != 2 or int(ids.shape[0]) != 1 or int(ids.shape[-1]) <= 0:
        raise ValueError("ids must have shape [1, positive_token_count]")
    cache: object | None = None
    output: Any | None = None
    token_count = int(ids.shape[-1])
    for start in range(0, token_count, chunk_size):
        current = _prefill_cache(
            model,
            ids[:, start : min(start + chunk_size, token_count)],
            cache,
            position=start,
        )
        output = current
        cache = current.past_key_values
    if output is None:  # guarded above; keeps the return contract explicit
        raise RuntimeError("chunked prefill produced no output")
    return output


def _state_with_split_positions(
    model: Any,
    ids: Any,
    cache: object,
    *,
    original_position: int,
    compact_cache_position: int,
) -> tuple[Any, object, int]:
    """Consume tokens with original RoPE positions and compact cache slots."""

    import torch

    if original_position < 0 or compact_cache_position < 0:
        raise ValueError("query positions must be non-negative")
    device = _model_input_device(model)
    ids = ids.to(device)
    token_count = int(ids.shape[-1])
    cache_positions = torch.arange(
        compact_cache_position,
        compact_cache_position + token_count,
        dtype=torch.long,
        device=device,
    )
    position_ids = torch.arange(
        original_position,
        original_position + token_count,
        dtype=torch.long,
        device=device,
    )
    with torch.inference_mode():
        output = model(
            input_ids=ids,
            past_key_values=cache,
            cache_position=cache_positions,
            position_ids=position_ids.unsqueeze(0),
            use_cache=True,
            return_dict=True,
        )
    logits = output.logits[:, -1, :]
    first_token = int(torch.argmax(logits, dim=-1).item())
    return logits, output.past_key_values, first_token


def aggregate_query_attention_chunks(
    chunks: Sequence[Sequence[Sequence[float]]], *, reduction: str
) -> list[float]:
    """Reference aggregation for query-attention rows split into chunks."""

    if reduction not in ("mean", "max"):
        raise ValueError("reduction must be 'mean' or 'max'")
    width: int | None = None
    row_count = 0
    aggregate: list[float] = []
    for chunk in chunks:
        for row in chunk:
            values = [float(value) for value in row]
            if width is None:
                width = len(values)
                if width == 0:
                    raise ValueError("query attention rows must not be empty")
                aggregate = values.copy() if reduction == "max" else [0.0] * width
            elif len(values) != width:
                raise ValueError("query attention rows must have equal width")
            if any(not math.isfinite(value) for value in values):
                raise ValueError("query attention scores must be finite")
            if reduction == "max":
                aggregate = [
                    max(current, value)
                    for current, value in zip(aggregate, values, strict=True)
                ]
            else:
                aggregate = [
                    current + value
                    for current, value in zip(aggregate, values, strict=True)
                ]
            row_count += 1
    if row_count == 0:
        raise ValueError("at least one query attention row is required")
    if reduction == "mean":
        aggregate = [value / row_count for value in aggregate]
    return aggregate


def _score_prefix_attention_query_chunked(
    model: Any,
    query_ids: Any,
    prefix_cache: object,
    prefix_token_count: int,
    attention_layer_count: int,
    query_chunk_size: int,
    *,
    preserve_query_tokens: bool,
    query_reduction: str = "mean",
    return_final_logits: bool = False,
) -> Any:
    """Compute exact query-to-prefix attention with bounded query intermediates."""

    import torch

    if query_chunk_size <= 0:
        raise ValueError("attention query chunk size must be positive")
    if attention_layer_count <= 0:
        raise ValueError("attention_layer_count must be positive")
    if query_reduction not in ("mean", "max"):
        raise ValueError("query_reduction must be 'mean' or 'max'")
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
    if query_length <= 0:
        raise ValueError("query_ids must not be empty")
    rotary = QwenRotaryAdapter(model)
    first_layer = layer_count - attention_layer_count
    working_cache = prefix_cache
    reduced = torch.full(
        (prefix_token_count,),
        -torch.inf if query_reduction == "max" else 0.0,
        dtype=torch.float32,
        device=device,
    )
    coverage_rows: list[list[float]] = []
    final_logits: Any | None = None

    with torch.inference_mode():
        for offset in range(0, query_length, query_chunk_size):
            end = min(offset + query_chunk_size, query_length)
            chunk_ids = query_ids[:, offset:end]
            positions = torch.arange(
                prefix_token_count + offset,
                prefix_token_count + end,
                dtype=torch.long,
                device=device,
            )
            output = backbone(
                input_ids=chunk_ids,
                past_key_values=working_cache,
                cache_position=positions,
                position_ids=positions.unsqueeze(0),
                use_cache=True,
                output_hidden_states=True,
                return_dict=True,
            )
            working_cache = output.past_key_values
            hidden_states = output.hidden_states
            if hidden_states is None or len(hidden_states) < layer_count:
                raise RuntimeError(
                    "source model did not return per-layer query hidden states"
                )
            if return_final_logits and end == query_length:
                final_hidden = getattr(output, "last_hidden_state", None)
                if final_hidden is None:
                    raise RuntimeError(
                        "source backbone did not return its final post-norm hidden state"
                    )
                final_logits = model.lm_head(final_hidden[:, -1, :])
            legacy_cache = to_legacy_cache(working_cache)
            chunk_accumulated = torch.zeros(
                (end - offset, prefix_token_count),
                dtype=torch.float32,
                device=device,
            )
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
                    query.shape[0], end - offset, head_count, head_dim
                ).transpose(1, 2)
                query = rotary.apply_keys(query, positions, layer_index)
                keys = legacy_cache[layer_index][0][..., :prefix_token_count, :]
                kv_heads = int(keys.shape[1])
                if head_count % kv_heads != 0:
                    raise ValueError(
                        "query heads must be divisible by cached KV heads"
                    )
                if kv_heads != head_count:
                    keys = keys.repeat_interleave(head_count // kv_heads, dim=1)
                logits = torch.matmul(query.float(), keys.float().transpose(-1, -2))
                weights = torch.softmax(logits / math.sqrt(head_dim), dim=-1)
                layer_scores = weights.mean(dim=(0, 1))
                chunk_accumulated.add_(
                    layer_scores.to(device=device, dtype=chunk_accumulated.dtype)
                )
                del query, keys, logits, weights, layer_scores
            chunk_accumulated.div_(attention_layer_count)
            if preserve_query_tokens:
                coverage_rows.extend(chunk_accumulated.cpu().tolist())
            elif query_reduction == "max":
                reduced.copy_(
                    torch.maximum(reduced, chunk_accumulated.max(dim=0).values)
                )
            else:
                reduced.add_(chunk_accumulated.sum(dim=0))
            del output, hidden_states, legacy_cache, chunk_accumulated

    scores: list[float] | list[list[float]]
    if preserve_query_tokens:
        scores = coverage_rows
    else:
        if query_reduction == "mean":
            reduced.div_(query_length)
        scores = reduced.cpu().tolist()
    if return_final_logits:
        if final_logits is None:
            raise RuntimeError("source query scoring did not produce final logits")
        return scores, final_logits
    return scores


def score_prefix_with_query_attention_chunked(
    model: Any,
    query_ids: Any,
    prefix_cache: object,
    prefix_token_count: int,
    attention_layer_count: int,
    query_chunk_size: int,
) -> list[float]:
    result = _score_prefix_attention_query_chunked(
        model,
        query_ids,
        prefix_cache,
        prefix_token_count,
        attention_layer_count,
        query_chunk_size,
        preserve_query_tokens=False,
        query_reduction="mean",
    )
    return cast(list[float], result)


def score_prefix_with_query_attention_max_chunked(
    model: Any,
    query_ids: Any,
    prefix_cache: object,
    prefix_token_count: int,
    attention_layer_count: int,
    query_chunk_size: int,
) -> list[float]:
    """Maximum mean-head/layer prefix attention over all query tokens."""

    result = _score_prefix_attention_query_chunked(
        model,
        query_ids,
        prefix_cache,
        prefix_token_count,
        attention_layer_count,
        query_chunk_size,
        preserve_query_tokens=False,
        query_reduction="max",
    )
    return cast(list[float], result)


def score_prefix_with_query_attention_coverage_chunked(
    model: Any,
    query_ids: Any,
    prefix_cache: object,
    prefix_token_count: int,
    attention_layer_count: int,
    query_chunk_size: int,
) -> list[list[float]]:
    result = _score_prefix_attention_query_chunked(
        model,
        query_ids,
        prefix_cache,
        prefix_token_count,
        attention_layer_count,
        query_chunk_size,
        preserve_query_tokens=True,
        query_reduction="mean",
    )
    return cast(list[list[float]], result)


def select_pilot_cases(
    cases: Sequence[Mapping[str, Any]],
    pilot_limit: int | None,
    case_ids: Sequence[str] | None = None,
) -> list[Mapping[str, Any]]:
    """Validate the full freeze before applying one diagnostic case filter."""

    helmet_cases = bool(
        cases
        and cases[0].get("schema_version") == "kv-transfer-helmet-longqa-case/v1"
    )
    if helmet_cases:
        from .helmet_longqa import validate_cases as validate_helmet_cases

        validate_helmet_cases(cases)
    else:
        validate_cases(cases)
    if pilot_limit is not None and case_ids is not None:
        raise ValueError("case_ids cannot be combined with pilot_limit")
    if case_ids is not None:
        requested = tuple(str(case_id).strip() for case_id in case_ids)
        if not requested or any(not case_id for case_id in requested):
            raise ValueError("case_ids must contain at least one non-empty ID")
        if len(set(requested)) != len(requested):
            raise ValueError("case_ids must not contain duplicates")
        available = {str(case["id"]) for case in cases}
        unknown = sorted(set(requested) - available)
        if unknown:
            raise ValueError(f"unknown case_ids: {unknown}")
        requested_set = set(requested)
        return [case for case in cases if str(case["id"]) in requested_set]
    if pilot_limit is not None and (pilot_limit <= 0 or pilot_limit > len(cases)):
        raise ValueError(
            f"pilot_limit must be between 1 and {len(cases)}, inclusive"
        )
    if pilot_limit is None:
        return list(cases)
    if helmet_cases and pilot_limit == 100:
        standard = [
            case for case in cases if bool(case.get("official_standard_100"))
        ]
        if len(standard) != 100:
            raise ValueError("HELMET standard-100 membership must select 100 cases")
        return standard
    if pilot_limit == 1:
        return [cases[0]]
    final_index = len(cases) - 1
    indices = [
        index * final_index // (pilot_limit - 1) for index in range(pilot_limit)
    ]
    return [cases[index] for index in indices]


def parse_case_ids(value: str) -> tuple[str, ...]:
    """Parse a non-empty, duplicate-free CSV case filter for argparse."""

    case_ids = tuple(part.strip() for part in value.split(","))
    if not case_ids or any(not case_id for case_id in case_ids):
        raise argparse.ArgumentTypeError(
            "case IDs must be a comma-separated list of non-empty IDs"
        )
    if len(set(case_ids)) != len(case_ids):
        raise argparse.ArgumentTypeError("case IDs must not contain duplicates")
    return case_ids


def score_rows(
    cases: Sequence[Mapping[str, Any]], rows: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    """Reuse paired LongBench scoring while retaining the honest arm name."""

    if len(cases) != PILOT_CASE_COUNT:
        return _score_pilot_rows(cases, rows)
    aliased = [
        {
            **row,
            "variant": (
                "attention_bridge"
                if row.get("variant") == "saliency_repaired_kv"
                else row.get("variant")
            ),
        }
        for row in rows
    ]
    report = score_attention_rows(cases, aliased)
    report["variants"]["saliency_repaired_kv"] = report["variants"].pop(
        "attention_bridge"
    )
    return report


def _score_pilot_rows(
    cases: Sequence[Mapping[str, Any]], rows: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    """Apply the same paired metrics to an explicitly selected pilot subset."""

    if not cases:
        raise ValueError("pilot scoring requires at least one case")
    expected = {str(case["id"]): str(case["expected_answer"]) for case in cases}
    if len(expected) != len(cases):
        raise ValueError("duplicate pilot case id")
    indexed: dict[tuple[str, str], Mapping[str, Any]] = {}
    for row in rows:
        key = (str(row.get("case_id")), str(row.get("variant")))
        if key[0] not in expected or key[1] not in VARIANTS:
            raise ValueError(f"unexpected result row {key[0]}/{key[1]}")
        if key in indexed:
            raise ValueError(f"duplicate result row {key[0]}/{key[1]}")
        indexed[key] = row
    missing = [
        f"{case_id}/{variant}"
        for case_id in expected
        for variant in VARIANTS
        if (case_id, variant) not in indexed
    ]
    if missing:
        raise ValueError(f"missing paired rows: {missing[:5]}")
    variants: dict[str, dict[str, Any]] = {}
    for variant in VARIANTS:
        selected = [indexed[(case_id, variant)] for case_id in expected]
        correct = sum(
            str(row.get("prediction")) == expected[str(row["case_id"])]
            for row in selected
        )
        ttft = [float(row["ttft_ms"]) for row in selected]
        variants[variant] = {
            "total": len(selected),
            "correct": correct,
            "accuracy": correct / len(selected),
            "mean_ttft_ms": sum(ttft) / len(ttft),
        }
    native = variants["target_native"]
    repaired = variants["saliency_repaired_kv"]
    native_accuracy = float(native["accuracy"])
    repaired_accuracy = float(repaired["accuracy"])
    repaired_ttft = float(repaired["mean_ttft_ms"])
    return {
        "case_count": len(cases),
        "variants": variants,
        "quality_retention": (
            repaired_accuracy / native_accuracy
            if native_accuracy > 0.0
            else (1.0 if repaired_accuracy == 0.0 else None)
        ),
        "ttft_speedup": (
            float(native["mean_ttft_ms"]) / repaired_ttft
            if repaired_ttft > 0.0
            else None
        ),
        "category_counts": dict(
            sorted(Counter(str(case["category"]) for case in cases).items())
        ),
    }


def _context_limit(model: Any) -> int:
    limit = getattr(model.config, "max_position_embeddings", None)
    if not isinstance(limit, int) or limit <= 0:
        raise ValueError("target model does not declare a usable context limit")
    return limit


def _timed(torch: Any, operation: Any) -> tuple[Any, float]:
    _synchronize(torch)
    started = time.perf_counter()
    result = operation()
    _synchronize(torch)
    return result, (time.perf_counter() - started) * 1000.0


def reset_cuda_peak_allocated(torch: Any) -> tuple[int, ...]:
    """Synchronize and reset process-local peak stats on visible CUDA devices."""

    try:
        if not torch.cuda.is_available():
            return ()
        device_count = int(torch.cuda.device_count())
    except (AttributeError, RuntimeError, AssertionError):
        return ()
    reset_devices: list[int] = []
    for device in range(device_count):
        try:
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        except (AttributeError, RuntimeError, AssertionError):
            continue
        reset_devices.append(device)
    return tuple(reset_devices)


def read_cuda_peak_allocated(
    torch: Any, devices: Sequence[int]
) -> dict[str, int]:
    """Read deterministic per-device peaks for successfully reset CUDA devices."""

    peaks: dict[str, int] = {}
    for device in sorted({int(value) for value in devices}):
        try:
            torch.cuda.synchronize(device)
            peaks[str(device)] = int(torch.cuda.max_memory_allocated(device))
        except (AttributeError, RuntimeError, AssertionError):
            continue
    return peaks


def _make_row(
    *,
    case: Mapping[str, Any],
    variant: str,
    prediction: str,
    choice_logits: Mapping[str, float],
    ttft_ms: float,
    phase_timings_ms: Mapping[str, float],
    document_ids: Sequence[int],
    query_ids: Sequence[int],
    selected_positions: Sequence[int],
    selected_block_starts: Sequence[int],
    selected_block_scores: Sequence[float],
    mapper_sha256: str | None,
    selection_mode: str,
    hybrid_lexical_weight: float,
    prefill_chunk_size: int,
    attention_query_chunk_size: int,
    effective_selected_token_budget: int,
    cache_mode: str,
    block_halo: int,
    pre_halo_selected_token_count: int,
    selector_max_token_cap: int,
    selector_query_tail_tokens: int,
    source_selector_prefix_token_count: int,
    source_selector_query_token_count: int,
    source_choice_logits: Mapping[str, float] | None = None,
    blended_choice_logprobs: Mapping[str, float] | None = None,
    source_logit_weight: float = 0.0,
    peak_cuda_allocated_bytes: Mapping[str, int] | None = None,
) -> dict[str, Any]:
    selected_ids = [int(document_ids[position]) for position in selected_positions]
    return {
        "case_id": str(case["id"]),
        "category": str(case["category"]),
        "length_bucket": str(case["length_bucket"]),
        "variant": variant,
        "prediction": prediction,
        "expected_answer": str(case["expected_answer"]),
        "correct": prediction == str(case["expected_answer"]),
        "choice_logits": {key: float(value) for key, value in choice_logits.items()},
        "source_choice_logits": (
            None
            if source_choice_logits is None
            else {key: float(value) for key, value in source_choice_logits.items()}
        ),
        "blended_choice_logprobs": (
            None
            if blended_choice_logprobs is None
            else {
                key: float(value) for key, value in blended_choice_logprobs.items()
            }
        ),
        "source_logit_weight": source_logit_weight,
        "peak_cuda_allocated_bytes": dict(
            sorted((peak_cuda_allocated_bytes or {}).items())
        ),
        "decoding": "constrained_choice_token_logits",
        "ttft_ms": float(ttft_ms),
        "phase_timings_ms": dict(phase_timings_ms),
        "document_token_count": len(document_ids),
        "query_token_count": len(query_ids),
        "mapped_document_token_count": (
            len(document_ids)
            if variant == "saliency_repaired_kv" and cache_mode == "mapped_repair"
            else 0
        ),
        "exact_target_repair_token_count": len(selected_ids),
        "candidate_cache_token_count": (
            len(document_ids)
            if variant == "saliency_repaired_kv" and cache_mode == "mapped_repair"
            else len(selected_ids)
        ),
        "query_original_position_start": len(document_ids),
        "query_cache_position_start": (
            len(selected_ids)
            if variant == "saliency_repaired_kv" and cache_mode == "sparse_exact"
            else len(document_ids)
        ),
        "cache_mode": cache_mode,
        "full_mapped_cache_created": bool(
            variant == "saliency_repaired_kv" and cache_mode == "mapped_repair"
        ),
        "document_token_sha256": token_ids_sha256(document_ids),
        "query_token_sha256": token_ids_sha256(query_ids),
        "selected_token_positions": [int(value) for value in selected_positions],
        "selected_position_sha256": token_ids_sha256(selected_positions),
        "selected_token_sha256": token_ids_sha256(selected_ids),
        "selected_block_starts": [int(value) for value in selected_block_starts],
        "selected_block_scores": [float(value) for value in selected_block_scores],
        "mapper_sha256": mapper_sha256,
        "selection_mode": selection_mode,
        "hybrid_lexical_weight": hybrid_lexical_weight,
        "prefill_chunk_size": prefill_chunk_size,
        "attention_query_chunk_size": attention_query_chunk_size,
        "effective_selected_token_budget": effective_selected_token_budget,
        "selector_max_token_cap": selector_max_token_cap,
        "selector_query_tail_tokens": selector_query_tail_tokens,
        "source_selector_prefix_token_count": source_selector_prefix_token_count,
        "source_selector_query_token_count": source_selector_query_token_count,
        "block_halo": block_halo,
        "pre_halo_selected_token_count": pre_halo_selected_token_count,
        "post_halo_selected_token_count": len(selected_ids),
    }


def run_cases(
    *,
    cases: Sequence[Mapping[str, Any]],
    source_model: Any,
    target_model: Any,
    source_tokenizer: Any,
    target_tokenizer: Any,
    mapper: TransferMapArtifact | None,
    mapper_sha256: str | None,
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
    cache_mode: str = "mapped_repair",
    selection_mode: str = "mean",
    hybrid_lexical_weight: float = 0.5,
    source_logit_weight: float = 0.0,
    category_source_logit_weights: Mapping[str, float] | None = None,
    category_selection_modes: Mapping[str, str] | None = None,
    attention_scorer: AttentionScorer | None = None,
    coverage_attention_scorer: CoverageAttentionScorer | None = None,
    completed_rows: Sequence[Mapping[str, Any]] = (),
    checkpoint: Any | None = None,
) -> list[dict[str, Any]]:
    """Execute native and saliency-repaired mapped-cache LongBench arms."""

    import torch

    if not cases:
        raise ValueError("at least one LongBench case is required")
    if len({str(case.get("id")) for case in cases}) != len(cases):
        raise ValueError("duplicate LongBench case id")
    validate_config(
        block_size=block_size,
        selected_token_budget=selected_token_budget,
        raw_head=raw_head,
        raw_tail=raw_tail,
        attention_layer_count=attention_layer_count,
    )
    validate_adaptive_budget_config(
        selected_token_budget=selected_token_budget,
        selected_token_fraction=selected_token_fraction,
        min_selected_token_budget=min_selected_token_budget,
        raw_head=raw_head,
        raw_tail=raw_tail,
    )
    validate_category_selector_budgets(
        category_selector_max_tokens,
        min_selected_token_budget=min_selected_token_budget,
        raw_head=raw_head,
        raw_tail=raw_tail,
    )
    if selection_mode not in LONG_BENCH_SELECTION_MODES:
        raise ValueError(
            f"selection_mode must be one of {LONG_BENCH_SELECTION_MODES}"
        )
    validate_hybrid_lexical_weight(hybrid_lexical_weight)
    validate_source_logit_weight(source_logit_weight)
    validate_category_source_logit_weights(category_source_logit_weights)
    validate_category_selection_modes(category_selection_modes)
    if prefill_chunk_size <= 0:
        raise ValueError("prefill_chunk_size must be positive")
    if attention_query_chunk_size <= 0:
        raise ValueError("attention_query_chunk_size must be positive")
    if block_halo < 0:
        raise ValueError("block_halo must be non-negative")
    if cache_mode not in CACHE_MODES:
        raise ValueError(f"cache_mode must be one of {CACHE_MODES}")
    validate_source_logit_runtime(
        source_logit_weight=source_logit_weight,
        category_weights=category_source_logit_weights,
        cache_mode=cache_mode,
        custom_scorer=(
            attention_scorer is not None or coverage_attention_scorer is not None
        ),
    )
    validate_selector_query_tail_config(
        selector_query_tail_tokens=selector_query_tail_tokens,
        raw_tail=raw_tail,
        cache_mode=cache_mode,
    )
    if cache_mode == "mapped_repair":
        if mapper is None:
            raise ValueError("mapped_repair cache mode requires a mapper")
        _validate_mapper(
            mapper, target_layers=int(target_model.config.num_hidden_layers)
        )
    source_model.eval()
    target_model.eval()
    choice_ids = _choice_token_ids(target_tokenizer)
    source_choice_ids = _choice_token_ids(source_tokenizer)
    if source_choice_ids != choice_ids:
        raise ValueError("source and target choice token IDs differ")
    context_limit = _context_limit(target_model)
    indexed = {
        (str(row["case_id"]), str(row["variant"])): dict(row)
        for row in completed_rows
    }

    for case in cases:
        parsed = parse_case(case)
        add_special_tokens = bool(case.get("tokenization_add_special_tokens", True))
        if add_special_tokens:
            source_document, source_query = _encode_boundary(
                source_tokenizer, parsed.document_text, parsed.query_text
            )
            target_document, target_query = _encode_boundary(
                target_tokenizer, parsed.document_text, parsed.query_text
            )
        else:
            source_document, source_query = _encode_boundary(
                source_tokenizer,
                parsed.document_text,
                parsed.query_text,
                add_special_tokens=False,
            )
            target_document, target_query = _encode_boundary(
                target_tokenizer,
                parsed.document_text,
                parsed.query_text,
                add_special_tokens=False,
            )
        if source_document != target_document or source_query != target_query:
            raise ValueError(f"{parsed.case_id}: source and target tokenizers differ")
        full_count = len(target_document) + len(target_query)
        if full_count != int(case["target_token_count"]):
            raise ValueError(
                f"{parsed.case_id}: frozen target token count changed "
                f"({full_count} != {case['target_token_count']})"
            )
        if len(source_document) + len(source_query) != int(case["source_token_count"]):
            raise ValueError(f"{parsed.case_id}: frozen source token count changed")
        if full_count > context_limit:
            raise ValueError(
                f"{parsed.case_id}: {full_count} tokens exceed target context "
                f"limit {context_limit}; truncation is forbidden"
            )
        document_tensor = torch.tensor([target_document], dtype=torch.long)
        query_tensor = torch.tensor([target_query], dtype=torch.long)
        selector_source_document, selector_source_query = split_selector_query_tail(
            source_document,
            source_query,
            selector_query_tail_tokens=selector_query_tail_tokens,
        )
        selector_document_tensor = torch.tensor(
            [selector_source_document], dtype=torch.long
        )
        selector_max_token_cap = selector_max_tokens_for_category(
            str(case["category"]),
            selected_token_budget=selected_token_budget,
            category_budgets=category_selector_max_tokens,
        )
        effective_selection_mode = selection_mode_for_category(
            str(case["category"]),
            selection_mode=selection_mode,
            category_modes=category_selection_modes,
        )
        effective_source_logit_weight = source_logit_weight_for_category(
            str(case["category"]),
            source_logit_weight=source_logit_weight,
            category_weights=category_source_logit_weights,
        )
        effective_budget = effective_selected_token_budget(
            document_token_count=len(target_document),
            block_size=block_size,
            selected_token_budget=selector_max_token_cap,
            selected_token_fraction=selected_token_fraction,
            min_selected_token_budget=min_selected_token_budget,
        )

        if (parsed.case_id, "target_native") not in indexed:
            native_peak_devices = reset_cuda_peak_allocated(torch)
            _synchronize(torch)
            started = time.perf_counter()
            native_prefix, prefix_ms = _timed(
                torch,
                lambda document_tensor=document_tensor: _prefill_cache_chunked(
                    target_model, document_tensor, prefill_chunk_size
                ),
            )
            native_state, query_ms = _timed(
                torch,
                lambda query_tensor=query_tensor: _state_with_first_token(
                    target_model,
                    query_tensor,
                    native_prefix.past_key_values,
                    position=len(target_document),
                ),
            )
            _synchronize(torch)
            native_ttft_ms = (time.perf_counter() - started) * 1000.0
            native_peaks = read_cuda_peak_allocated(torch, native_peak_devices)
            native_logits, native_cache, _ = native_state
            prediction, scores = _argmax_choice(native_logits, choice_ids)
            indexed[(parsed.case_id, "target_native")] = _make_row(
                case=case,
                variant="target_native",
                prediction=prediction,
                choice_logits=scores,
                ttft_ms=native_ttft_ms,
                phase_timings_ms={
                    "target_full_document_prefill": prefix_ms,
                    "target_identical_query_and_choice_logits": query_ms,
                },
                document_ids=target_document,
                query_ids=target_query,
                selected_positions=(),
                selected_block_starts=(),
                selected_block_scores=(),
                mapper_sha256=mapper_sha256,
                selection_mode=effective_selection_mode,
                hybrid_lexical_weight=hybrid_lexical_weight,
                prefill_chunk_size=prefill_chunk_size,
                attention_query_chunk_size=attention_query_chunk_size,
                effective_selected_token_budget=effective_budget,
                cache_mode=cache_mode,
                block_halo=block_halo,
                pre_halo_selected_token_count=0,
                selector_max_token_cap=selector_max_token_cap,
                selector_query_tail_tokens=selector_query_tail_tokens,
                source_selector_prefix_token_count=len(selector_source_document),
                source_selector_query_token_count=len(selector_source_query),
                source_logit_weight=effective_source_logit_weight,
                peak_cuda_allocated_bytes=native_peaks,
            )
            del native_prefix, native_state, native_logits, native_cache
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if checkpoint is not None:
                checkpoint(list(indexed.values()))

        if (parsed.case_id, "saliency_repaired_kv") not in indexed:
            phase: dict[str, float] = {}
            candidate_peak_devices = reset_cuda_peak_allocated(torch)
            _synchronize(torch)
            started = time.perf_counter()
            source_prefill_phase = (
                "source_selector_prefix_prefill"
                if selector_query_tail_tokens
                else "source_full_document_prefill"
            )
            source_output, phase[source_prefill_phase] = _timed(
                torch,
                lambda selector_document_tensor=selector_document_tensor: _prefill_cache_chunked(
                    source_model, selector_document_tensor, prefill_chunk_size
                ),
            )
            content: object | None = None
            if cache_mode == "mapped_repair":
                content, phase["content_rope_strip"] = _timed(
                    torch,
                    lambda: _content_cache(
                        source_model,
                        source_output.past_key_values,
                        len(source_document),
                    ),
                )
            token_scores: Sequence[float] = ()
            query_token_scores: Sequence[Sequence[float]] = ()
            source_query_logits: Any | None = None
            if effective_selection_mode == "query_coverage":
                if coverage_attention_scorer is not None:
                    query_token_scores, phase[
                        "source_query_attention_scoring"
                    ] = _timed(
                        torch,
                        lambda: coverage_attention_scorer(
                            source_model,
                            torch.tensor([selector_source_query], dtype=torch.long),
                            source_output.past_key_values,
                            len(selector_source_document),
                            attention_layer_count,
                        ),
                    )
                else:
                    scoring_result, phase[
                        "source_query_attention_scoring"
                    ] = _timed(
                        torch,
                        lambda: _score_prefix_attention_query_chunked(
                            source_model,
                            torch.tensor([selector_source_query], dtype=torch.long),
                            source_output.past_key_values,
                            len(selector_source_document),
                            attention_layer_count,
                            attention_query_chunk_size,
                            preserve_query_tokens=True,
                            return_final_logits=True,
                        ),
                    )
                    query_token_scores, source_query_logits = scoring_result
                if not query_token_scores or any(
                    len(row) != len(selector_source_document)
                    for row in query_token_scores
                ):
                    raise ValueError(
                        f"{parsed.case_id}: coverage attention scorer returned "
                        "the wrong shape"
                    )
            elif effective_selection_mode == "query_max":
                scoring_result, phase["source_query_attention_scoring"] = _timed(
                    torch,
                    lambda: _score_prefix_attention_query_chunked(
                        source_model,
                        torch.tensor([selector_source_query], dtype=torch.long),
                        source_output.past_key_values,
                        len(selector_source_document),
                        attention_layer_count,
                        attention_query_chunk_size,
                        preserve_query_tokens=False,
                        query_reduction="max",
                        return_final_logits=True,
                    ),
                )
                token_scores, source_query_logits = scoring_result
                if len(token_scores) != len(selector_source_document):
                    raise ValueError(
                        f"{parsed.case_id}: max attention scorer returned "
                        f"{len(token_scores)} scores for "
                        f"{len(selector_source_document)} tokens"
                    )
            else:
                if attention_scorer is not None:
                    token_scores, phase["source_query_attention_scoring"] = _timed(
                        torch,
                        lambda: attention_scorer(
                            source_model,
                            torch.tensor([selector_source_query], dtype=torch.long),
                            source_output.past_key_values,
                            len(selector_source_document),
                            attention_layer_count,
                        ),
                    )
                else:
                    scoring_result, phase[
                        "source_query_attention_scoring"
                    ] = _timed(
                        torch,
                        lambda: _score_prefix_attention_query_chunked(
                            source_model,
                            torch.tensor([selector_source_query], dtype=torch.long),
                            source_output.past_key_values,
                            len(selector_source_document),
                            attention_layer_count,
                            attention_query_chunk_size,
                            preserve_query_tokens=False,
                            query_reduction="mean",
                            return_final_logits=True,
                        ),
                    )
                    token_scores, source_query_logits = scoring_result
                if len(token_scores) != len(selector_source_document):
                    raise ValueError(
                        f"{parsed.case_id}: attention scorer returned "
                        f"{len(token_scores)} scores for "
                        f"{len(selector_source_document)} tokens"
                    )
            source_choice_scores: dict[str, float] | None = None
            if source_query_logits is not None:
                _, source_choice_scores = _argmax_choice(
                    source_query_logits, source_choice_ids
                )
            if effective_selection_mode == "query_coverage":
                query_token_scores = cast(
                    list[list[float]],
                    extend_selector_scores_with_zero_tail(
                        query_token_scores,
                        prefix_token_count=len(selector_source_document),
                        selector_query_tail_tokens=selector_query_tail_tokens,
                        preserve_query_tokens=True,
                    ),
                )
            else:
                token_scores = cast(
                    list[float],
                    extend_selector_scores_with_zero_tail(
                        token_scores,
                        prefix_token_count=len(selector_source_document),
                        selector_query_tail_tokens=selector_query_tail_tokens,
                        preserve_query_tokens=False,
                    ),
                )
            del source_output
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            selection_started = time.perf_counter()
            if effective_selection_mode == "query_coverage":
                selection = select_query_coverage_blocks(
                    query_token_scores,
                    block_size=block_size,
                    token_budget=effective_budget,
                    raw_head=raw_head,
                    raw_tail=raw_tail,
                )
            elif effective_selection_mode == "hybrid_lexical":
                selection = select_hybrid_lexical_attention_blocks(
                    token_scores,
                    target_document,
                    target_query,
                    block_size=block_size,
                    token_budget=effective_budget,
                    raw_head=raw_head,
                    raw_tail=raw_tail,
                    lexical_weight=hybrid_lexical_weight,
                )
            else:
                selection = select_attention_blocks(
                    token_scores,
                    block_size=block_size,
                    token_budget=effective_budget,
                    raw_head=raw_head,
                    raw_tail=raw_tail,
                )
            expanded_positions = expand_positions_with_halo(
                selection.positions,
                token_count=len(target_document),
                block_halo=block_halo,
            )
            validate_candidate_selected_positions(
                expanded_positions, document_token_count=len(target_document)
            )
            selected_ids = [target_document[position] for position in expanded_positions]
            selected_tensor = torch.tensor([selected_ids], dtype=torch.long)
            original_positions = torch.tensor(expanded_positions, dtype=torch.long)
            phase["saliency_selection_and_materialization"] = (
                time.perf_counter() - selection_started
            ) * 1000.0

            exact_output, phase["selected_target_native_prefill"] = _timed(
                torch,
                lambda: prefill_selected_at_original_positions(
                    target_model, selected_tensor, original_positions
                ),
            )
            candidate_cache: object
            if cache_mode == "mapped_repair":
                mapped_cache, phase["mapping_and_shard_transfer"] = _timed(
                    torch,
                    lambda: _map_and_route(
                        content,
                        target_model,
                        cast(TransferMapArtifact, mapper),
                        token_count=len(source_document),
                        dtype=torch.bfloat16,
                    ),
                )
                candidate_cache, phase["scatter_exact_kv"] = _timed(
                    torch,
                    lambda: scatter_replace_cache_positions(
                        mapped_cache,
                        exact_output.past_key_values,
                        expanded_positions,
                    ),
                )
                release_started = time.perf_counter()
                del exact_output, mapped_cache
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                _synchronize(torch)
                phase["release_repair_workspace"] = (
                    time.perf_counter() - release_started
                ) * 1000.0
                repaired_state, phase[
                    "target_identical_query_and_choice_logits"
                ] = _timed(
                    torch,
                    lambda query_tensor=query_tensor: _state_with_first_token(
                        target_model,
                        query_tensor,
                        candidate_cache,
                        position=len(target_document),
                    ),
                )
            else:
                candidate_cache = exact_output.past_key_values
                repaired_state, phase[
                    "target_identical_query_and_choice_logits"
                ] = _timed(
                    torch,
                    lambda query_tensor=query_tensor: _state_with_split_positions(
                        target_model,
                        query_tensor,
                        candidate_cache,
                        original_position=len(target_document),
                        compact_cache_position=len(selected_ids),
                    ),
                )
                del exact_output
            _synchronize(torch)
            repaired_ttft_ms = (time.perf_counter() - started) * 1000.0
            candidate_peaks = read_cuda_peak_allocated(
                torch, candidate_peak_devices
            )
            repaired_logits, repaired_cache, _ = repaired_state
            _, scores = _argmax_choice(repaired_logits, choice_ids)
            blended_scores = blend_choice_logprobs(
                scores,
                source_choice_scores if source_choice_scores is not None else scores,
                source_weight=effective_source_logit_weight,
            )
            prediction = max(blended_scores, key=blended_scores.__getitem__)
            indexed[(parsed.case_id, "saliency_repaired_kv")] = _make_row(
                case=case,
                variant="saliency_repaired_kv",
                prediction=prediction,
                choice_logits=scores,
                ttft_ms=repaired_ttft_ms,
                phase_timings_ms=phase,
                document_ids=target_document,
                query_ids=target_query,
                selected_positions=expanded_positions,
                selected_block_starts=selection.block_starts,
                selected_block_scores=selection.block_scores,
                mapper_sha256=mapper_sha256,
                selection_mode=effective_selection_mode,
                hybrid_lexical_weight=hybrid_lexical_weight,
                prefill_chunk_size=prefill_chunk_size,
                attention_query_chunk_size=attention_query_chunk_size,
                effective_selected_token_budget=effective_budget,
                cache_mode=cache_mode,
                block_halo=block_halo,
                pre_halo_selected_token_count=len(selection.positions),
                selector_max_token_cap=selector_max_token_cap,
                selector_query_tail_tokens=selector_query_tail_tokens,
                source_selector_prefix_token_count=len(selector_source_document),
                source_selector_query_token_count=len(selector_source_query),
                source_choice_logits=source_choice_scores,
                blended_choice_logprobs=blended_scores,
                source_logit_weight=effective_source_logit_weight,
                peak_cuda_allocated_bytes=candidate_peaks,
            )
            del (
                content,
                candidate_cache,
                repaired_state,
                repaired_logits,
                repaired_cache,
                source_query_logits,
            )
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if checkpoint is not None:
                checkpoint(list(indexed.values()))

        del document_tensor, query_tensor, selector_document_tensor
        gc.collect()

    return [
        indexed[(str(case["id"]), variant)] for case in cases for variant in VARIANTS
    ]


def build_run_identity(
    *,
    cases_sha256: str,
    source_nf4: bool,
    source_max_memory: Mapping[Any, Any] | None,
    target_max_memory: Mapping[Any, Any],
    torch_version: str,
    transformers_version: str,
) -> dict[str, Any]:
    """Build the exact immutable/runtime identity required for safe resume."""

    def normalized_memory(value: Mapping[Any, Any] | None) -> dict[str, Any] | None:
        if value is None:
            return None
        return dict(sorted((str(key), item) for key, item in value.items()))

    return {
        "cases_sha256": cases_sha256,
        "source": {
            "model_id": SOURCE_MODEL_ID,
            "revision": SOURCE_REVISION,
            "dtype": "bfloat16",
            "quantization": "bitsandbytes-nf4-double-quant" if source_nf4 else None,
            "device_map": {"": "cuda:0"},
            "max_memory": normalized_memory(source_max_memory),
        },
        "target": {
            "model_id": TARGET_MODEL_ID,
            "revision": TARGET_REVISION,
            "quantization": "bitsandbytes-nf4-double-quant",
            "device_map": "auto",
            "minimum_cuda_shards": 2,
            "max_memory": normalized_memory(target_max_memory),
        },
        "runtime": {
            "torch_version": torch_version,
            "transformers_version": transformers_version,
        },
    }


def validate_resume_artifact(
    previous: Mapping[str, Any],
    *,
    config: Mapping[str, Any],
    run_identity: Mapping[str, Any],
    case_ids: Sequence[str],
    mapper_sha256: str | None,
) -> None:
    if previous.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("cannot resume an incompatible output artifact")
    if previous.get("repair_config") != config:
        raise ValueError("cannot resume: saliency repair configuration changed")
    if previous.get("run_identity") != run_identity:
        raise ValueError("cannot resume: run identity changed")
    if previous.get("case_ids") != list(case_ids):
        raise ValueError("cannot resume: frozen LongBench cases changed")
    if (previous.get("mapper") or {}).get("sha256") != mapper_sha256:
        raise ValueError("cannot resume: mapper SHA-256 changed")


def run_benchmark(
    *,
    cases_path: Path,
    mapper_path: Path | None,
    output_path: Path,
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
    cache_mode: str,
    selection_mode: str,
    hybrid_lexical_weight: float,
    source_logit_weight: float,
    category_source_logit_weights: Mapping[str, float] | None,
    category_selection_modes: Mapping[str, str] | None,
    pilot_limit: int | None,
    case_ids: Sequence[str] | None,
    source_nf4: bool,
    source_max_memory: Mapping[Any, Any] | None,
    target_max_memory: Mapping[Any, Any],
    resume: bool,
) -> dict[str, Any]:
    """Load pinned models and atomically checkpoint the paired 60-case run."""

    import torch
    import transformers
    from transformers import AutoTokenizer

    validate_config(
        block_size=block_size,
        selected_token_budget=selected_token_budget,
        raw_head=raw_head,
        raw_tail=raw_tail,
        attention_layer_count=attention_layer_count,
    )
    validate_adaptive_budget_config(
        selected_token_budget=selected_token_budget,
        selected_token_fraction=selected_token_fraction,
        min_selected_token_budget=min_selected_token_budget,
        raw_head=raw_head,
        raw_tail=raw_tail,
    )
    validate_category_selector_budgets(
        category_selector_max_tokens,
        min_selected_token_budget=min_selected_token_budget,
        raw_head=raw_head,
        raw_tail=raw_tail,
    )
    if selection_mode not in LONG_BENCH_SELECTION_MODES:
        raise ValueError(
            f"selection_mode must be one of {LONG_BENCH_SELECTION_MODES}"
        )
    validate_hybrid_lexical_weight(hybrid_lexical_weight)
    validate_source_logit_weight(source_logit_weight)
    validate_category_source_logit_weights(category_source_logit_weights)
    validate_category_selection_modes(category_selection_modes)
    if prefill_chunk_size <= 0:
        raise ValueError("prefill_chunk_size must be positive")
    if attention_query_chunk_size <= 0:
        raise ValueError("attention_query_chunk_size must be positive")
    if block_halo < 0:
        raise ValueError("block_halo must be non-negative")
    if cache_mode not in CACHE_MODES:
        raise ValueError(f"cache_mode must be one of {CACHE_MODES}")
    validate_source_logit_runtime(
        source_logit_weight=source_logit_weight,
        category_weights=category_source_logit_weights,
        cache_mode=cache_mode,
        custom_scorer=False,
    )
    validate_selector_query_tail_config(
        selector_query_tail_tokens=selector_query_tail_tokens,
        raw_tail=raw_tail,
        cache_mode=cache_mode,
    )
    if cache_mode == "mapped_repair" and mapper_path is None:
        raise ValueError("mapped_repair cache mode requires --mapper")
    cases_sha = sha256_file(cases_path)
    all_cases = read_jsonl(cases_path)
    cases = select_pilot_cases(all_cases, pilot_limit, case_ids)
    run_identity = build_run_identity(
        cases_sha256=cases_sha,
        source_nf4=source_nf4,
        source_max_memory=source_max_memory,
        target_max_memory=target_max_memory,
        torch_version=str(torch.__version__),
        transformers_version=str(transformers.__version__),
    )
    config = {
        "cases_sha256": cases_sha,
        "block_size": block_size,
        "selected_token_budget": selected_token_budget,
        "selector_max_tokens": selected_token_budget,
        "category_selector_max_tokens": (
            None
            if category_selector_max_tokens is None
            else dict(sorted(category_selector_max_tokens.items()))
        ),
        "selected_token_fraction": selected_token_fraction,
        "min_selected_token_budget": min_selected_token_budget,
        "effective_budget_policy": (
            "min(max_budget, document_tokens)"
            if selected_token_fraction is None
            else "min(max_budget, document_tokens, max(min_budget, floor(document_tokens * fraction / block_size) * block_size))"
        ),
        "raw_head": raw_head,
        "raw_tail": raw_tail,
        "attention_layer_count": attention_layer_count,
        "prefill_chunk_size": prefill_chunk_size,
        "attention_query_chunk_size": attention_query_chunk_size,
        "block_halo": block_halo,
        "selector_query_tail_tokens": selector_query_tail_tokens,
        "cache_mode": cache_mode,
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
        "source_max_memory": (
            None
            if source_max_memory is None
            else {str(key): value for key, value in source_max_memory.items()}
        ),
    }
    mapper_sha = (
        sha256_file(cast(Path, mapper_path))
        if cache_mode == "mapped_repair"
        else None
    )
    previous: dict[str, Any] | None = None
    if resume and output_path.exists():
        loaded = json.loads(output_path.read_text(encoding="utf-8"))
        if not isinstance(loaded, dict):
            raise ValueError("cannot resume: output artifact is not a JSON object")
        previous = loaded
        validate_resume_artifact(
            previous,
            config=config,
            run_identity=run_identity,
            case_ids=[str(case["id"]) for case in cases],
            mapper_sha256=mapper_sha,
        )
    completed = previous.get("rows", []) if previous else []

    source_tokenizer = AutoTokenizer.from_pretrained(
        SOURCE_MODEL_ID, revision=SOURCE_REVISION, local_files_only=True
    )
    target_tokenizer = AutoTokenizer.from_pretrained(
        TARGET_MODEL_ID, revision=TARGET_REVISION, local_files_only=True
    )
    source = _load_model(
        SOURCE_MODEL_ID,
        SOURCE_REVISION,
        device_map={"": "cuda:0"},
        load_in_4bit=source_nf4,
        max_memory=source_max_memory,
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
    mapper: TransferMapArtifact | None = None
    mapper_device: str | None = None
    if cache_mode == "mapped_repair":
        mapper = load_mapper_artifact(
            cast(Path, mapper_path),
            device=str(_rotary_device(target)),
            dtype=torch.bfloat16,
        )
        _validate_mapper(mapper, target_layers=int(target.config.num_hidden_layers))
        mapper_device = str(_rotary_device(target))
    mapper_metadata = (
        None
        if mapper is None
        else {
            "path": str(cast(Path, mapper_path).resolve()),
            "sha256": mapper_sha,
            "dtype": "bfloat16",
            "device": mapper_device,
        }
    )

    def payload(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        complete = len(rows) == len(cases) * len(VARIANTS)
        return {
            "schema_version": SCHEMA_VERSION,
            "complete": complete,
            "cases_file": {
                "path": str(cases_path.resolve()),
                "sha256": cases_sha,
            },
            "run_identity": run_identity,
            "source": {
                "model_id": SOURCE_MODEL_ID,
                "revision": SOURCE_REVISION,
                "dtype": "bfloat16",
                "device": "cuda:0",
                "quantization": (
                    "bitsandbytes-nf4-double-quant" if source_nf4 else None
                ),
                "max_memory": (
                    None
                    if source_max_memory is None
                    else {
                        str(key): value for key, value in source_max_memory.items()
                    }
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
            "mapper": mapper_metadata,
            "repair_config": config,
            "full_frozen_case_count": len(all_cases),
            "selected_case_count": len(cases),
            "selected_case_ids": [str(case["id"]) for case in cases],
            "case_id_filter": list(case_ids) if case_ids is not None else None,
            "case_count": len(cases),
            "case_ids": [str(case["id"]) for case in cases],
            "rows": list(rows),
            "report": score_rows(cases, rows) if complete else None,
        }

    def checkpoint(rows: Sequence[Mapping[str, Any]]) -> None:
        write_json_atomic(output_path, payload(rows))

    rows = run_cases(
        cases=cases,
        source_model=source,
        target_model=target,
        source_tokenizer=source_tokenizer,
        target_tokenizer=target_tokenizer,
        mapper=mapper,
        mapper_sha256=mapper_sha,
        block_size=block_size,
        selected_token_budget=selected_token_budget,
        category_selector_max_tokens=category_selector_max_tokens,
        selected_token_fraction=selected_token_fraction,
        min_selected_token_budget=min_selected_token_budget,
        raw_head=raw_head,
        raw_tail=raw_tail,
        attention_layer_count=attention_layer_count,
        prefill_chunk_size=prefill_chunk_size,
        attention_query_chunk_size=attention_query_chunk_size,
        block_halo=block_halo,
        selector_query_tail_tokens=selector_query_tail_tokens,
        cache_mode=cache_mode,
        selection_mode=selection_mode,
        hybrid_lexical_weight=hybrid_lexical_weight,
        source_logit_weight=source_logit_weight,
        category_source_logit_weights=category_source_logit_weights,
        category_selection_modes=category_selection_modes,
        completed_rows=completed,
        checkpoint=checkpoint,
    )
    result = payload(rows)
    write_json_atomic(output_path, result)
    del mapper, target, source
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument(
        "--mapper", type=Path, help="required for --cache-mode mapped_repair"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--block-size", type=int, default=64)
    parser.add_argument(
        "--selected-token-budget",
        "--selector-max-tokens",
        dest="selected_token_budget",
        type=int,
        default=4096,
    )
    parser.add_argument(
        "--category-selector-max-tokens",
        type=parse_category_selector_max_tokens,
        default=None,
        help="JSON mapping exact LongBench-v2 category names to selector caps",
    )
    parser.add_argument(
        "--selected-token-fraction",
        type=float,
        default=None,
        help="optional per-document repair fraction; selected-token-budget remains the cap",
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
        "--cache-mode", choices=CACHE_MODES, default="mapped_repair"
    )
    parser.add_argument(
        "--selection-mode",
        choices=LONG_BENCH_SELECTION_MODES,
        default="mean",
        help="attention, query-max, coverage, or hybrid lexical selection",
    )
    parser.add_argument(
        "--category-selection-mode",
        type=parse_category_selection_modes,
        default=None,
        help="JSON mapping exact LongBench-v2 category names to selection modes",
    )
    parser.add_argument("--hybrid-lexical-weight", type=float, default=0.5)
    parser.add_argument("--source-logit-weight", type=float, default=0.0)
    parser.add_argument(
        "--category-source-logit-weight",
        type=parse_category_source_logit_weights,
        default=None,
        help="JSON mapping exact LongBench-v2 categories to source-logit weights",
    )
    parser.add_argument(
        "--pilot-limit",
        type=int,
        help="run the first N cases after validating the complete frozen 60-case input",
    )
    parser.add_argument(
        "--case-ids",
        type=parse_case_ids,
        help="diagnostic CSV IDs; mutually exclusive with --pilot-limit",
    )
    parser.add_argument(
        "--source-nf4",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="load the source in bitsandbytes NF4; mapper must match this source",
    )
    parser.add_argument(
        "--source-max-memory",
        type=_parse_max_memory,
        default=None,
        help='optional source limits, e.g. {"0":"20GiB","cpu":"0GiB"}',
    )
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
    result = run_benchmark(
        cases_path=args.cases,
        mapper_path=args.mapper,
        output_path=args.output,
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
        cache_mode=args.cache_mode,
        selection_mode=args.selection_mode,
        hybrid_lexical_weight=args.hybrid_lexical_weight,
        source_logit_weight=args.source_logit_weight,
        category_source_logit_weights=args.category_source_logit_weight,
        category_selection_modes=args.category_selection_mode,
        pilot_limit=args.pilot_limit,
        case_ids=args.case_ids,
        source_nf4=args.source_nf4,
        source_max_memory=args.source_max_memory,
        target_max_memory=args.target_max_memory,
        resume=not args.no_resume,
    )
    print(
        json.dumps(
            {
                "complete": result["complete"],
                "case_count": result["case_count"],
                "quality_retention": result["report"]["quality_retention"],
                "output": str(args.output),
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
