"""Correct greedy/speculative benchmark for Qwen3-8B draft and Qwen3-32B target.

The module keeps model loading behind :func:`run` and exposes a small backend-neutral
speculative engine that is covered by CPU tests.  The four benchmark arms are:

* native target greedy;
* cached speculative greedy with an exact native target cache;
* approximate speculative greedy whose target starts from the mapped draft cache;
* mapped-cache screening followed by exact native-target revalidation.

The hybrid arm can never commit a token that the exact native target did not select.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Protocol, Sequence

from .artifacts import sha256_file, write_json_atomic
from .cache_adapter import create_dynamic_cache, slice_cache, to_legacy_cache
from .config import load_config
from .mapper import (
    CacheLayer,
    load_mapper_artifact,
    map_source_cache_to_target_cache,
    nearest_layer_copy,
)
from .modeling import PinnedCheckpoint, QwenRotaryAdapter, load_pinned_checkpoint
from .residual_rollout import _source_cache_rope_for_device

SCHEMA_VERSION = "qwen3-speculative-greedy-benchmark/v1"
DEFAULT_CONFIG = Path("configs/kv-transfer/qwen3-8b-to-32b.yaml")
CACHE_CALIBRATION_FORMAT = "fp8-bf16-cache-calibration-v1"
DEFAULT_ARMS = (
    "native_draft_greedy",
    "native_target_greedy",
    "cached_speculative_greedy",
    "mapped_cache_approximate_speculative",
    "hybrid_exact_revalidation",
)
CANONICAL_ARMS = (*DEFAULT_ARMS, "mapped_cache_target_greedy")


@dataclass(frozen=True, slots=True)
class CacheCalibration:
    key_weights: Any
    value_weights: Any
    key_bias: Any
    value_bias: Any


def load_cache_calibration(path: Path, *, device: str, dtype: Any) -> CacheCalibration:
    """Load and validate the deliberately narrow cache-calibration schema."""

    import torch
    from safetensors import safe_open

    names = ("key_weights", "value_weights", "key_bias", "value_bias")
    with safe_open(str(path), framework="pt", device="cpu") as handle:
        metadata = handle.metadata() or {}
        if metadata.get("format") != CACHE_CALIBRATION_FORMAT:
            raise ValueError(
                f"cache calibration format must be {CACHE_CALIBRATION_FORMAT!r}"
            )
        missing = [name for name in names if name not in handle.keys()]
        if missing:
            raise ValueError(f"cache calibration missing tensors: {', '.join(missing)}")
        tensors = {name: handle.get_tensor(name) for name in names}

    key_weights = tensors["key_weights"]
    value_weights = tensors["value_weights"]
    key_bias = tensors["key_bias"]
    value_bias = tensors["value_bias"]
    if key_weights.ndim != 4 or key_weights.shape[-1] != key_weights.shape[-2]:
        raise ValueError(
            "cache calibration weights must have shape [layers, heads, dim, dim]"
        )
    if value_weights.shape != key_weights.shape:
        raise ValueError("key/value calibration weight geometry differs")
    expected_bias = key_weights.shape[:2] + key_weights.shape[-1:]
    if key_bias.shape != expected_bias or value_bias.shape != expected_bias:
        raise ValueError(
            "cache calibration biases must have shape [layers, heads, dim]"
        )
    if any(not bool(torch.isfinite(tensor).all()) for tensor in tensors.values()):
        raise ValueError("cache calibration tensors must be finite")
    return CacheCalibration(
        *(tensors[name].to(device=device, dtype=dtype) for name in names)
    )


def apply_cache_calibration(
    direct: tuple[CacheLayer, ...], calibration: CacheCalibration, *, torch: Any
) -> tuple[CacheLayer, ...]:
    """Apply per-layer/per-head affine maps without changing cache shape or dtype."""

    layer_count, head_count, input_dim, output_dim = calibration.key_weights.shape
    if input_dim != output_dim or len(direct) != layer_count:
        raise ValueError(
            "cache calibration layer/dimension geometry does not match direct cache"
        )
    mapped: list[CacheLayer] = []
    for layer_index, layer in enumerate(direct):
        if (
            layer.keys.ndim != 4
            or layer.values.shape != layer.keys.shape
            or layer.keys.shape[1] != head_count
            or layer.keys.shape[-1] != input_dim
        ):
            raise ValueError(
                "cache calibration head/dimension geometry does not match direct cache"
            )
        key_dtype = layer.keys.dtype
        value_dtype = layer.values.dtype
        key_weights = calibration.key_weights[layer_index].to(dtype=key_dtype)
        value_weights = calibration.value_weights[layer_index].to(dtype=value_dtype)
        key_bias = calibration.key_bias[layer_index].to(dtype=key_dtype)
        value_bias = calibration.value_bias[layer_index].to(dtype=value_dtype)
        keys = torch.einsum("bhqd,hde->bhqe", layer.keys, key_weights)
        values = torch.einsum("bhqd,hde->bhqe", layer.values, value_weights)
        mapped.append(
            CacheLayer(
                keys=(keys + key_bias[None, :, None, :]).to(dtype=key_dtype),
                values=(values + value_bias[None, :, None, :]).to(dtype=value_dtype),
            )
        )
    return tuple(mapped)


@dataclass(slots=True)
class DecodeState:
    cache: Any
    next_token: int
    length: int
    next_logits: Any | None = None


@dataclass(slots=True)
class ProposalBatch:
    tokens: tuple[int, ...]
    state: DecodeState
    prediction_logits: tuple[Any, ...] | None = None


@dataclass(slots=True)
class VerificationBatch:
    """Greedy predictions for each proposed position and state after all proposals."""

    predictions: tuple[int, ...]
    state: DecodeState
    prediction_logits: tuple[Any, ...] | None = None


class GreedyBackend(Protocol):
    def propose(self, state: DecodeState, count: int) -> ProposalBatch: ...
    def verify(
        self, state: DecodeState, tokens: Sequence[int]
    ) -> VerificationBatch: ...
    def advance(self, state: DecodeState, token: int) -> DecodeState: ...
    def crop(self, state: DecodeState, length: int) -> DecodeState: ...


@dataclass(frozen=True, slots=True)
class AcceptanceDecision:
    accepted: int
    committed: tuple[int, ...]
    all_accepted: bool
    correction: int | None


@dataclass(frozen=True, slots=True)
class PendingToken:
    """Committed token intentionally left just beyond both cached prefixes."""

    token: int
    source: str


def greedy_accept(
    proposals: Sequence[int], predictions: Sequence[int]
) -> AcceptanceDecision:
    """Apply exact greedy speculative acceptance.

    ``predictions[i]`` is the verifier's greedy token before consuming
    ``proposals[i]``.  The first mismatch commits the verifier token and discards
    that proposal and all later proposals.
    """

    proposed = tuple(int(token) for token in proposals)
    predicted = tuple(int(token) for token in predictions)
    if not proposed:
        raise ValueError("proposals must not be empty")
    if len(proposed) != len(predicted):
        raise ValueError("proposals and predictions must have equal length")
    for index, (draft_token, target_token) in enumerate(
        zip(proposed, predicted, strict=True)
    ):
        if draft_token != target_token:
            return AcceptanceDecision(
                accepted=index,
                committed=proposed[:index] + (target_token,),
                all_accepted=False,
                correction=target_token,
            )
    return AcceptanceDecision(
        accepted=len(proposed),
        committed=proposed,
        all_accepted=True,
        correction=None,
    )


def interpolated_greedy_predictions(
    proposals: ProposalBatch, verified: VerificationBatch, target_weight: float
) -> tuple[int, ...]:
    """Mix draft and mapped-verifier logits before greedy acceptance."""
    if not 0.0 <= target_weight <= 1.0:
        raise ValueError("target_weight must be between zero and one")
    if proposals.prediction_logits is None or verified.prediction_logits is None:
        raise ValueError(
            "logit interpolation requires backend prediction logits "
            f"(draft={proposals.prediction_logits is not None}, "
            f"verifier={verified.prediction_logits is not None})"
        )
    if len(proposals.prediction_logits) != len(verified.prediction_logits):
        raise ValueError("draft and verifier logit counts differ")
    predictions: list[int] = []
    for draft_logits, target_logits in zip(
        proposals.prediction_logits, verified.prediction_logits, strict=True
    ):
        target = target_logits.float()
        draft = draft_logits.to(device=target.device).float()
        mixed = (1.0 - target_weight) * draft + target_weight * target
        predictions.append(int(mixed.argmax(dim=-1).item()))
    return tuple(predictions)


def interpolated_next_token(
    draft_state: DecodeState, target_state: DecodeState, target_weight: float
) -> int:
    """Return the next greedy token of the interpolated policy."""
    if draft_state.next_logits is None or target_state.next_logits is None:
        raise ValueError("interpolated next-token selection requires state logits")
    proposal = ProposalBatch(
        (draft_state.next_token,), draft_state, (draft_state.next_logits,)
    )
    verified = VerificationBatch(
        (target_state.next_token,), target_state, (target_state.next_logits,)
    )
    return interpolated_greedy_predictions(proposal, verified, target_weight)[0]


def confidence_gated_predictions(
    proposals: ProposalBatch,
    verified: VerificationBatch,
    minimum_target_to_draft_margin_ratio: float,
    maximum_draft_rank: int | None = None,
) -> tuple[int, ...]:
    """Use a mapped-verifier override only when its top-two margin dominates."""
    if minimum_target_to_draft_margin_ratio <= 0:
        raise ValueError("minimum margin ratio must be positive")
    if maximum_draft_rank is not None and maximum_draft_rank <= 0:
        raise ValueError("maximum draft rank must be positive")
    if proposals.prediction_logits is None or verified.prediction_logits is None:
        raise ValueError("confidence gating requires backend prediction logits")
    predictions: list[int] = []
    for draft_logits, target_logits in zip(
        proposals.prediction_logits, verified.prediction_logits, strict=True
    ):
        target = target_logits.float()
        draft = draft_logits.to(device=target.device).float()
        draft_values, draft_indices = draft.topk(
            max(2, maximum_draft_rank or 2), dim=-1
        )
        target_values, target_indices = target.topk(2, dim=-1)
        draft_top = int(draft_indices[0, 0].item())
        target_top = int(target_indices[0, 0].item())
        draft_margin = float((draft_values[0, 0] - draft_values[0, 1]).item())
        target_margin = float((target_values[0, 0] - target_values[0, 1]).item())
        target_within_draft_rank = maximum_draft_rank is None or target_top in {
            int(token) for token in draft_indices[0, :maximum_draft_rank].tolist()
        }
        if (
            target_top != draft_top
            and target_within_draft_rank
            and target_margin / max(draft_margin, 1e-6)
            >= minimum_target_to_draft_margin_ratio
        ):
            predictions.append(target_top)
        else:
            predictions.append(draft_top)
    return tuple(predictions)


def confidence_gated_next_token(
    draft_state: DecodeState,
    target_state: DecodeState,
    minimum_margin_ratio: float,
    maximum_draft_rank: int | None = None,
) -> int:
    if draft_state.next_logits is None or target_state.next_logits is None:
        raise ValueError("confidence-gated next-token selection requires state logits")
    proposal = ProposalBatch(
        (draft_state.next_token,), draft_state, (draft_state.next_logits,)
    )
    verified = VerificationBatch(
        (target_state.next_token,), target_state, (target_state.next_logits,)
    )
    return confidence_gated_predictions(
        proposal, verified, minimum_margin_ratio, maximum_draft_rank
    )[0]


@dataclass(slots=True)
class PhaseAccumulator:
    milliseconds: dict[str, float] = field(default_factory=dict)

    def add(self, name: str, elapsed_seconds: float) -> None:
        self.milliseconds[name] = (
            self.milliseconds.get(name, 0.0) + elapsed_seconds * 1000.0
        )


@dataclass(frozen=True, slots=True)
class GenerationResult:
    token_ids: tuple[int, ...]
    ttft_ms: float
    total_latency_ms: float
    committed_tokens_per_second: float
    draft_proposed: int
    draft_accepted: int
    draft_acceptance_rate: float | None
    approximate_proposed: int
    approximate_accepted: int
    approximate_acceptance_rate: float | None
    verifier_forward_calls: int = 0
    authoritative_verifier_calls: int = 0
    all_accepted_calls: int = 0
    correction_calls: int = 0
    known_next_token_fast_path_count: int = 0
    bonus_tokens: int = 0
    parallel_state_sync_count: int = 0
    optimistic_pipeline_hits: int = 0
    optimistic_pipeline_discards: int = 0
    optimistic_pipeline_overlap_count: int = 0
    optimistic_pipeline_overlap_ms: float = 0.0
    recovery_overlap_hits: int = 0
    recovery_overlap_discards: int = 0
    recovery_overlap_count: int = 0
    recovery_overlap_ms: float = 0.0
    pending_token_fusion_count: int = 0
    pending_correction_fusions: int = 0
    pending_bonus_fusions: int = 0
    pending_fast_path_fusions: int = 0
    proposal_growth_promotions: int = 0
    proposal_growth_streak_resets: int = 0
    maximum_proposal_growth_full_streak: int = 0
    accepted_prefix_lengths: tuple[int, ...] = ()
    committed_tokens_per_verifier_call: float | None = None
    committed_tokens_per_authoritative_call: float | None = None
    phase_timings_ms: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _timed(
    clock: Callable[[], float],
    phases: PhaseAccumulator,
    name: str,
    fn: Callable[[], Any],
) -> Any:
    started = clock()
    value = fn()
    phases.add(name, clock() - started)
    return value


def _synchronize_backend(
    backend: GreedyBackend,
    state: DecodeState,
    base_length: int,
    cached_tokens: Sequence[int],
    tokens: Sequence[int],
) -> DecodeState:
    common = 0
    for cached, committed in zip(cached_tokens, tokens, strict=False):
        if int(cached) != int(committed):
            break
        common += 1
    synchronized = backend.crop(state, base_length + common)
    for token in tokens[common:]:
        synchronized = backend.advance(synchronized, int(token))
    return synchronized


def _crop_with_prediction(
    backend: GreedyBackend,
    state: DecodeState,
    length: int,
    *,
    next_token: int,
    next_logits: Any | None,
) -> DecodeState:
    """Crop a mutable cache while restoring prediction metadata for that prefix."""

    cropped = backend.crop(state, length)
    return DecodeState(
        cache=cropped.cache,
        next_token=int(next_token),
        length=length,
        next_logits=next_logits,
    )


def _discard_prefetched_proposal(
    backend: GreedyBackend,
    base_state: DecodeState,
    prefetched: ProposalBatch,
) -> DecodeState:
    """Crop a mutably extended cache while preserving the logical base prediction."""

    cropped = backend.crop(prefetched.state, base_state.length)
    return DecodeState(
        cache=cropped.cache,
        next_token=base_state.next_token,
        length=base_state.length,
        next_logits=base_state.next_logits,
    )


def run_speculative_greedy(
    *,
    draft: GreedyBackend,
    draft_state: DecodeState,
    verifier: GreedyBackend,
    verifier_state: DecodeState,
    max_new_tokens: int,
    proposal_length: int,
    proposal_schedule: str = "constant",
    minimum_proposal_length: int = 1,
    proposal_growth_full_streak: int = 1,
    eos_token_id: int | None = None,
    exact_verifier: GreedyBackend | None = None,
    exact_state: DecodeState | None = None,
    known_next_token_fast_path: bool = False,
    bonus_token: bool = False,
    parallel_state_sync: bool = False,
    optimistic_next_block: bool = False,
    authoritative_recovery_overlap: bool = False,
    pending_token_fusion: bool = False,
    verifier_logit_weight: float | None = None,
    verifier_override_margin_ratio: float | None = None,
    verifier_override_max_draft_rank: int | None = None,
    clock: Callable[[], float] = time.perf_counter,
) -> GenerationResult:
    """Generate with cached greedy speculation.

    When ``exact_verifier`` is supplied, ``verifier`` is only an approximate
    mapped-cache screen.  Its accepted prefix plus correction is revalidated by
    the exact verifier.  Only exact-verifier decisions are committed.
    """

    if max_new_tokens <= 0:
        raise ValueError("max_new_tokens must be positive")
    if proposal_length <= 0:
        raise ValueError("proposal_length must be positive")
    if proposal_schedule not in {"constant", "adaptive", "backoff"}:
        raise ValueError(
            "proposal_schedule must be 'constant', 'adaptive', or 'backoff'"
        )
    if minimum_proposal_length <= 0 or minimum_proposal_length > proposal_length:
        raise ValueError("minimum_proposal_length must be in [1, proposal_length]")
    if proposal_growth_full_streak <= 0:
        raise ValueError("proposal growth full streak must be positive")
    if (exact_verifier is None) != (exact_state is None):
        raise ValueError("exact_verifier and exact_state must be supplied together")
    if optimistic_next_block and exact_verifier is not None:
        raise ValueError(
            "optimistic next-block proposals are unsupported with exact revalidation"
        )
    if optimistic_next_block and bonus_token:
        raise ValueError(
            "optimistic next-block proposals are unsupported with bonus tokens"
        )
    if optimistic_next_block and draft is verifier:
        raise ValueError(
            "optimistic next-block proposals require distinct draft and verifier backends"
        )
    draft_device = getattr(draft, "device", None)
    verifier_device = getattr(verifier, "device", None)
    if (
        optimistic_next_block
        and draft_device is not None
        and draft_device == verifier_device
    ):
        raise ValueError(
            "optimistic next-block proposals require distinct draft and verifier devices"
        )
    if optimistic_next_block and callable(getattr(draft, "bind_target_cache", None)):
        raise ValueError(
            "optimistic next-block proposals are unsupported for target-cache-bound drafts"
        )
    if authoritative_recovery_overlap and exact_verifier is not None:
        raise ValueError("authoritative recovery overlap is unsupported with exact revalidation")
    if authoritative_recovery_overlap and optimistic_next_block:
        raise ValueError("authoritative recovery overlap is incompatible with optimistic next-block proposals")
    if authoritative_recovery_overlap and parallel_state_sync:
        raise ValueError("authoritative recovery overlap is incompatible with parallel state sync")
    if authoritative_recovery_overlap and draft is verifier:
        raise ValueError("authoritative recovery overlap requires distinct backends")
    if (
        authoritative_recovery_overlap
        and draft_device is not None
        and draft_device == verifier_device
    ):
        raise ValueError("authoritative recovery overlap requires distinct devices")
    if authoritative_recovery_overlap and callable(getattr(draft, "bind_target_cache", None)):
        raise ValueError("authoritative recovery overlap is unsupported for target-cache-bound drafts")
    if pending_token_fusion and exact_verifier is not None:
        raise ValueError("pending-token fusion is unsupported with exact revalidation")
    if pending_token_fusion and optimistic_next_block:
        raise ValueError(
            "pending-token fusion is incompatible with optimistic next-block proposals"
        )
    if pending_token_fusion and authoritative_recovery_overlap:
        raise ValueError(
            "pending-token fusion is incompatible with authoritative recovery overlap"
        )
    if pending_token_fusion and parallel_state_sync:
        raise ValueError("pending-token fusion is incompatible with parallel state sync")
    if pending_token_fusion and callable(getattr(draft, "bind_target_cache", None)):
        raise ValueError(
            "pending-token fusion is unsupported for target-cache-bound drafts"
        )
    if verifier_logit_weight is not None:
        if exact_verifier is not None:
            raise ValueError(
                "logit interpolation is only supported without exact revalidation"
            )
    if verifier_override_margin_ratio is not None:
        if exact_verifier is not None:
            raise ValueError("confidence gating is unsupported with exact revalidation")
        if verifier_logit_weight is not None:
            raise ValueError("choose either interpolation or confidence gating")
    elif verifier_override_max_draft_rank is not None:
        raise ValueError("draft-rank guard requires confidence gating")
    if (
        verifier_override_max_draft_rank is not None
        and verifier_override_max_draft_rank <= 0
    ):
        raise ValueError("verifier override maximum draft rank must be positive")

    phases = PhaseAccumulator()
    output: list[int] = []
    draft_proposed = draft_accepted = 0
    approximate_proposed = approximate_accepted = 0
    verifier_forward_calls = authoritative_verifier_calls = 0
    all_accepted_calls = correction_calls = 0
    known_next_token_fast_path_count = bonus_tokens = parallel_state_sync_count = 0
    optimistic_pipeline_hits = optimistic_pipeline_discards = 0
    optimistic_pipeline_overlap_count = 0
    optimistic_pipeline_overlap_seconds = 0.0
    recovery_overlap_hits = recovery_overlap_discards = recovery_overlap_count = 0
    recovery_overlap_seconds = 0.0
    pending_token_fusion_count = 0
    pending_correction_fusions = pending_bonus_fusions = 0
    pending_fast_path_fusions = 0
    proposal_growth_promotions = proposal_growth_streak_resets = 0
    maximum_proposal_growth_full_streak = 0
    current_full_accept_streak = 0
    accepted_prefix_lengths: list[int] = []
    current_width = (
        minimum_proposal_length if proposal_schedule == "adaptive" else proposal_length
    )
    started = clock()
    first_commit_at: float | None = None

    parallel_sync_enabled = parallel_state_sync and exact_verifier is None
    worker_executor = (
        ThreadPoolExecutor(max_workers=2, thread_name_prefix="speculative-pipeline")
        if parallel_sync_enabled or optimistic_next_block or authoritative_recovery_overlap
        else None
    )
    prefetched_proposal: ProposalBatch | None = None
    pending_token: PendingToken | None = None
    try:
        while len(output) < max_new_tokens:
            authoritative_next: int | None = None
            if pending_token is None:
                authoritative_next = (
                    exact_state.next_token
                    if exact_state is not None
                    else verifier_state.next_token
                )
                if verifier_logit_weight is not None:
                    authoritative_next = interpolated_next_token(
                        draft_state, verifier_state, verifier_logit_weight
                    )
                elif verifier_override_margin_ratio is not None:
                    authoritative_next = confidence_gated_next_token(
                        draft_state,
                        verifier_state,
                        verifier_override_margin_ratio,
                        verifier_override_max_draft_rank,
                    )
            if (
                known_next_token_fast_path
                and pending_token is None
                and authoritative_next is not None
                and draft_state.next_token != authoritative_next
            ):
                if prefetched_proposal is not None:
                    draft_state = _timed(
                        clock,
                        phases,
                        "optimistic_pipeline_discard_sync",
                        lambda: _discard_prefetched_proposal(
                            draft, draft_state, prefetched_proposal
                        ),
                    )
                    prefetched_proposal = None
                    if authoritative_recovery_overlap:
                        recovery_overlap_discards += 1
                    else:
                        optimistic_pipeline_discards += 1
                output.append(authoritative_next)
                known_next_token_fast_path_count += 1
                if first_commit_at is None:
                    first_commit_at = clock()
                if (
                    eos_token_id is not None and authoritative_next == eos_token_id
                ) or len(output) >= max_new_tokens:
                    break

                if pending_token_fusion:
                    pending_token = PendingToken(authoritative_next, "fast_path")
                    pending_token_fusion_count += 1
                    pending_fast_path_fusions += 1
                    continue

                def advance_mismatched_states() -> None:
                    nonlocal draft_state, verifier_state, exact_state
                    if parallel_sync_enabled:
                        assert worker_executor is not None
                        draft_future = worker_executor.submit(
                            draft.advance, draft_state, authoritative_next
                        )
                        verifier_future = worker_executor.submit(
                            verifier.advance, verifier_state, authoritative_next
                        )
                        draft_state = draft_future.result()
                        verifier_state = verifier_future.result()
                    else:
                        draft_state = draft.advance(draft_state, authoritative_next)
                        verifier_state = verifier.advance(
                            verifier_state, authoritative_next
                        )
                    if exact_verifier is not None:
                        assert exact_state is not None
                        exact_state = exact_verifier.advance(
                            exact_state, authoritative_next
                        )

                _timed(
                    clock,
                    phases,
                    "known_next_token_fast_path",
                    advance_mismatched_states,
                )
                if parallel_sync_enabled:
                    parallel_state_sync_count += 1
                continue

            fused_pending = pending_token
            if fused_pending is not None:
                draft_state = _timed(
                    clock,
                    phases,
                    "draft_pending_materialization",
                    lambda: draft.advance(draft_state, fused_pending.token),
                )
                pending_token = None

            width = min(current_width, max_new_tokens - len(output))
            draft_base = draft_state.length
            verifier_base = verifier_state.length + int(fused_pending is not None)
            if prefetched_proposal is not None:
                proposals = prefetched_proposal
                prefetched_proposal = None
                if (
                    len(proposals.tokens) != width
                    or proposals.state.length != draft_base + width
                ):
                    raise RuntimeError(
                        "prefetched proposal does not match the current draft state"
                    )
                if authoritative_recovery_overlap:
                    recovery_overlap_hits += 1
                else:
                    optimistic_pipeline_hits += 1
            else:
                bind_target_cache = getattr(draft, "bind_target_cache", None)
                if callable(bind_target_cache):
                    bind_target_cache(verifier_state.cache)
                proposals = _timed(
                    clock,
                    phases,
                    "draft_proposal",
                    lambda: draft.propose(draft_state, width),
                )
            draft_proposed += len(proposals.tokens)
            verification_tokens = (
                ((fused_pending.token,) if fused_pending is not None else ())
                + proposals.tokens
            )
            verification_phase = (
                "mapped_verification"
                if exact_verifier is not None
                else "target_verification"
            )
            next_proposal: ProposalBatch | None = None
            proposal_future: Any | None = None
            proposal_started = proposal_finished = 0.0
            verify_started = verify_finished = 0.0
            optimistic_remaining = max_new_tokens - (
                len(output) + len(proposals.tokens)
            )
            if optimistic_next_block and optimistic_remaining > 0:
                optimistic_width = current_width
                if proposal_schedule in {"adaptive", "backoff"}:
                    optimistic_width = min(
                        proposal_length, max(width + 1, width * 2)
                    )
                optimistic_width = min(optimistic_width, optimistic_remaining)
                assert worker_executor is not None

                def timed_worker(fn: Callable[[], Any]) -> tuple[Any, float, float]:
                    task_started = clock()
                    value = fn()
                    return value, task_started, clock()

                verifier_future = worker_executor.submit(
                    timed_worker,
                    lambda: verifier.verify(verifier_state, verification_tokens),
                )
                proposal_future = worker_executor.submit(
                    timed_worker,
                    lambda: draft.propose(proposals.state, optimistic_width),
                )
                verified, verify_started, verify_finished = verifier_future.result()
                phases.add(verification_phase, verify_finished - verify_started)
            else:
                verified = _timed(
                    clock,
                    phases,
                    verification_phase,
                    lambda: verifier.verify(verifier_state, verification_tokens),
                )
            verifier_forward_calls += 1
            if fused_pending is not None:
                verified = VerificationBatch(
                    predictions=verified.predictions[1:],
                    state=verified.state,
                    prediction_logits=(
                        verified.prediction_logits[1:]
                        if verified.prediction_logits is not None
                        else None
                    ),
                )
            if len(verified.predictions) != len(proposals.tokens):
                raise RuntimeError(
                    "verification predictions do not align with draft proposals"
                )
            decision_predictions = verified.predictions
            if verifier_logit_weight is not None:
                decision_predictions = interpolated_greedy_predictions(
                    proposals, verified, verifier_logit_weight
                )
            elif verifier_override_margin_ratio is not None:
                decision_predictions = confidence_gated_predictions(
                    proposals,
                    verified,
                    verifier_override_margin_ratio,
                    verifier_override_max_draft_rank,
                )
            approximate_decision = greedy_accept(proposals.tokens, decision_predictions)

            if exact_verifier is None:
                decision = approximate_decision
                authoritative_verifier_calls += 1
                authoritative_state = verified.state
                authoritative_backend = verifier
                authoritative_base = verifier_base
            else:
                approximate_proposed += len(proposals.tokens)
                approximate_accepted += approximate_decision.accepted
                candidate = approximate_decision.committed
                assert exact_state is not None
                exact_base = exact_state.length
                exact_batch = _timed(
                    clock,
                    phases,
                    "exact_revalidation",
                    lambda: exact_verifier.verify(exact_state, candidate),
                )
                verifier_forward_calls += 1
                authoritative_verifier_calls += 1
                decision = greedy_accept(candidate, exact_batch.predictions)
                authoritative_state = exact_batch.state
                authoritative_backend = exact_verifier
                authoritative_base = exact_base

            commit = decision.committed[: max_new_tokens - len(output)]
            full_draft_block_accepted = (
                approximate_decision.all_accepted
                and decision.all_accepted
                and len(decision.committed) == len(proposals.tokens)
            )
            if (
                bonus_token
                and full_draft_block_accepted
                and len(commit) < max_new_tokens - len(output)
            ):
                bonus = authoritative_state.next_token
                if verifier_logit_weight is not None:
                    bonus = interpolated_next_token(
                        proposals.state,
                        authoritative_state,
                        verifier_logit_weight,
                    )
                elif verifier_override_margin_ratio is not None:
                    bonus = confidence_gated_next_token(
                        proposals.state,
                        authoritative_state,
                        verifier_override_margin_ratio,
                        verifier_override_max_draft_rank,
                    )
                commit += (bonus,)
                bonus_tokens += 1
            # Count original draft tokens in the committed prefix, not an approximate
            # correction that happened to pass exact revalidation.
            accepted_original = 0
            for committed, proposed in zip(commit, proposals.tokens, strict=False):
                if committed != proposed:
                    break
                accepted_original += 1
            draft_accepted += accepted_original
            accepted_prefix_lengths.append(accepted_original)
            if decision.all_accepted:
                all_accepted_calls += 1
            else:
                correction_calls += 1
            output.extend(commit)
            if first_commit_at is None:
                first_commit_at = clock()

            if proposal_schedule in {"adaptive", "backoff"}:
                if accepted_original == width:
                    current_full_accept_streak = min(
                        proposal_growth_full_streak,
                        current_full_accept_streak + 1,
                    )
                    maximum_proposal_growth_full_streak = max(
                        maximum_proposal_growth_full_streak,
                        current_full_accept_streak,
                    )
                elif current_full_accept_streak > 0:
                    proposal_growth_streak_resets += 1
                    current_full_accept_streak = 0

            reached_eos = eos_token_id is not None and eos_token_id in commit
            reached_limit = len(output) >= max_new_tokens
            if reached_eos or reached_limit:
                if proposal_future is not None:
                    proposal_future.cancel()
                    optimistic_pipeline_discards += 1
                if reached_eos:
                    eos_index = output.index(eos_token_id)
                    output = output[: eos_index + 1]
                break

            if proposal_future is not None:
                next_proposal, proposal_started, proposal_finished = (
                    proposal_future.result()
                )
                phases.add("draft_proposal", proposal_finished - proposal_started)
                overlap_seconds = max(
                    0.0,
                    min(verify_finished, proposal_finished)
                    - max(verify_started, proposal_started),
                )
                if overlap_seconds > 0:
                    optimistic_pipeline_overlap_count += 1
                    optimistic_pipeline_overlap_seconds += overlap_seconds
                    phases.add("optimistic_pipeline_overlap", overlap_seconds)
                if (
                    len(next_proposal.tokens) != optimistic_width
                    or next_proposal.state.length
                    != proposals.state.length + optimistic_width
                ):
                    raise RuntimeError(
                        "optimistic proposal returned an inconsistent state length"
                    )

            authoritative_sync_needed = not (
                decision.all_accepted and len(commit) == len(decision.committed)
            )

            next_width = current_width
            if proposal_schedule in {"adaptive", "backoff"}:
                if accepted_original == width:
                    if current_full_accept_streak >= proposal_growth_full_streak:
                        next_width = min(
                            proposal_length, max(width + 1, width * 2)
                        )
                elif accepted_original == 0:
                    next_width = max(minimum_proposal_length, width // 2)
                else:
                    next_width = max(
                        minimum_proposal_length,
                        min(proposal_length, accepted_original + 1),
                    )
                if next_width != current_width:
                    if next_width > current_width:
                        proposal_growth_promotions += 1
                    if current_full_accept_streak > 0:
                        proposal_growth_streak_resets += 1
                        current_full_accept_streak = 0

            if pending_token_fusion:
                if not decision.all_accepted:
                    accepted = decision.accepted
                    if accepted >= len(proposals.tokens) or decision.correction is None:
                        raise RuntimeError("correction decision is inconsistent with proposals")
                    target_logits = (
                        verified.prediction_logits[accepted]
                        if verified.prediction_logits is not None
                        else None
                    )
                    draft_logits = (
                        proposals.prediction_logits[accepted]
                        if proposals.prediction_logits is not None
                        else None
                    )
                    synchronized_length = verifier_base + accepted
                    verifier_state = _crop_with_prediction(
                        verifier,
                        verified.state,
                        synchronized_length,
                        next_token=verified.predictions[accepted],
                        next_logits=target_logits,
                    )
                    draft_state = _crop_with_prediction(
                        draft,
                        proposals.state,
                        synchronized_length,
                        next_token=proposals.tokens[accepted],
                        next_logits=draft_logits,
                    )
                    pending_token = PendingToken(decision.correction, "correction")
                    pending_token_fusion_count += 1
                    pending_correction_fusions += 1
                elif len(commit) > len(proposals.tokens):
                    verifier_state = verified.state
                    draft_state = proposals.state
                    pending_token = PendingToken(commit[-1], "bonus")
                    pending_token_fusion_count += 1
                    pending_bonus_fusions += 1
                else:
                    verifier_state = verified.state
                    draft_state = proposals.state
                current_width = next_width
                continue

            recovery_prefetch = (
                authoritative_recovery_overlap
                and authoritative_sync_needed
                and (not decision.all_accepted or len(commit) > len(proposals.tokens))
            )
            recovery_future: Any | None = None
            recovery_started = target_recovery_started = target_recovery_finished = 0.0
            if recovery_prefetch:
                remaining = max_new_tokens - len(output)
                recovery_width = min(next_width, remaining)
                assert worker_executor is not None

                def recover_and_propose() -> tuple[DecodeState, ProposalBatch, float, float]:
                    task_started = clock()
                    recovered = _synchronize_backend(
                        draft, proposals.state, draft_base, proposals.tokens, commit
                    )
                    proposal = draft.propose(recovered, recovery_width)
                    logical_base = DecodeState(
                        proposal.state.cache,
                        recovered.next_token,
                        recovered.length,
                        recovered.next_logits,
                    )
                    return logical_base, proposal, task_started, clock()

                recovery_future = worker_executor.submit(recover_and_propose)

            reuse_next_proposal = (
                next_proposal is not None
                and full_draft_block_accepted
                and commit == proposals.tokens
            )
            if next_proposal is not None and not reuse_next_proposal:
                optimistic_pipeline_discards += 1

            if parallel_sync_enabled and authoritative_sync_needed:
                sync_started = clock()
                assert worker_executor is not None
                verifier_future = worker_executor.submit(
                    _synchronize_backend,
                    authoritative_backend,
                    authoritative_state,
                    authoritative_base,
                    proposals.tokens,
                    commit,
                )
                draft_future = worker_executor.submit(
                    _synchronize_backend,
                    draft,
                    proposals.state,
                    draft_base,
                    proposals.tokens,
                    commit,
                )
                new_authoritative = verifier_future.result()
                draft_state = draft_future.result()
                phases.add("parallel_state_sync", clock() - sync_started)
                parallel_state_sync_count += 1
            else:
                if authoritative_sync_needed:
                    target_recovery_started = clock()
                    new_authoritative = _timed(
                        clock,
                        phases,
                        "target_rollback_replay"
                        if exact_verifier is None
                        else "exact_rollback_replay",
                        lambda: _synchronize_backend(
                            authoritative_backend,
                            authoritative_state,
                            authoritative_base,
                            proposals.tokens if exact_verifier is None else candidate,
                            commit,
                        ),
                    )
                    target_recovery_finished = clock()
                else:
                    new_authoritative = authoritative_state

            if recovery_future is not None:
                draft_state, prefetched_proposal, recovery_started, recovery_finished = (
                    recovery_future.result()
                )
                overlap_seconds = max(
                    0.0,
                    min(target_recovery_finished, recovery_finished)
                    - max(target_recovery_started, recovery_started),
                )
                recovery_overlap_count += 1
                recovery_overlap_seconds += overlap_seconds
                phases.add("authoritative_recovery_overlap", overlap_seconds)
                phases.add("draft_proposal", recovery_finished - recovery_started)

            if exact_verifier is None:
                verifier_state = new_authoritative
            else:
                exact_state = new_authoritative
                verifier_state = _timed(
                    clock,
                    phases,
                    "mapped_state_sync",
                    lambda: _synchronize_backend(
                        verifier,
                        verified.state,
                        verifier_base,
                        proposals.tokens,
                        commit,
                    ),
                )

            if reuse_next_proposal:
                # ``draft.propose`` may mutate the cache shared by both states. Keep
                # the logical state at the end of the committed current block, and
                # consume the already-extended ProposalBatch on the next iteration.
                draft_state = proposals.state
                prefetched_proposal = next_proposal
            elif recovery_future is None and not (
                parallel_sync_enabled and authoritative_sync_needed
            ):
                draft_state = _timed(
                    clock,
                    phases,
                    "draft_state_sync",
                    lambda: _synchronize_backend(
                        draft, proposals.state, draft_base, proposals.tokens, commit
                    ),
                )

            current_width = next_width

    finally:
        if worker_executor is not None:
            worker_executor.shutdown(wait=True)

    finished = clock()
    total_seconds = max(finished - started, 0.0)
    ttft_ms = ((first_commit_at or finished) - started) * 1000.0
    return GenerationResult(
        token_ids=tuple(output),
        ttft_ms=ttft_ms,
        total_latency_ms=total_seconds * 1000.0,
        committed_tokens_per_second=(
            len(output) / total_seconds if total_seconds > 0 else math.inf
        ),
        draft_proposed=draft_proposed,
        draft_accepted=draft_accepted,
        draft_acceptance_rate=(
            draft_accepted / draft_proposed if draft_proposed else None
        ),
        approximate_proposed=approximate_proposed,
        approximate_accepted=approximate_accepted,
        approximate_acceptance_rate=(
            approximate_accepted / approximate_proposed
            if approximate_proposed
            else None
        ),
        verifier_forward_calls=verifier_forward_calls,
        authoritative_verifier_calls=authoritative_verifier_calls,
        all_accepted_calls=all_accepted_calls,
        correction_calls=correction_calls,
        known_next_token_fast_path_count=known_next_token_fast_path_count,
        bonus_tokens=bonus_tokens,
        parallel_state_sync_count=parallel_state_sync_count,
        optimistic_pipeline_hits=optimistic_pipeline_hits,
        optimistic_pipeline_discards=optimistic_pipeline_discards,
        optimistic_pipeline_overlap_count=optimistic_pipeline_overlap_count,
        optimistic_pipeline_overlap_ms=optimistic_pipeline_overlap_seconds * 1000.0,
        recovery_overlap_hits=recovery_overlap_hits,
        recovery_overlap_discards=recovery_overlap_discards,
        recovery_overlap_count=recovery_overlap_count,
        recovery_overlap_ms=recovery_overlap_seconds * 1000.0,
        pending_token_fusion_count=pending_token_fusion_count,
        pending_correction_fusions=pending_correction_fusions,
        pending_bonus_fusions=pending_bonus_fusions,
        pending_fast_path_fusions=pending_fast_path_fusions,
        proposal_growth_promotions=proposal_growth_promotions,
        proposal_growth_streak_resets=proposal_growth_streak_resets,
        maximum_proposal_growth_full_streak=maximum_proposal_growth_full_streak,
        accepted_prefix_lengths=tuple(accepted_prefix_lengths),
        committed_tokens_per_verifier_call=(
            len(output) / verifier_forward_calls if verifier_forward_calls else None
        ),
        committed_tokens_per_authoritative_call=(
            len(output) / authoritative_verifier_calls
            if authoritative_verifier_calls
            else None
        ),
        phase_timings_ms=dict(phases.milliseconds),
    )


def run_native_greedy(
    *,
    target: GreedyBackend,
    state: DecodeState,
    max_new_tokens: int,
    eos_token_id: int | None = None,
    clock: Callable[[], float] = time.perf_counter,
) -> GenerationResult:
    if max_new_tokens <= 0:
        raise ValueError("max_new_tokens must be positive")
    phases = PhaseAccumulator()
    output: list[int] = []
    started = clock()
    first_commit_at: float | None = None
    while len(output) < max_new_tokens:
        token = state.next_token
        output.append(token)
        if first_commit_at is None:
            first_commit_at = clock()
        if (eos_token_id is not None and token == eos_token_id) or len(
            output
        ) == max_new_tokens:
            break
        state = _timed(
            clock, phases, "target_decode", lambda: target.advance(state, token)
        )
    finished = clock()
    elapsed = max(finished - started, 0.0)
    return GenerationResult(
        token_ids=tuple(output),
        ttft_ms=((first_commit_at or finished) - started) * 1000.0,
        total_latency_ms=elapsed * 1000.0,
        committed_tokens_per_second=(
            len(output) / elapsed if elapsed > 0 else math.inf
        ),
        draft_proposed=0,
        draft_accepted=0,
        draft_acceptance_rate=None,
        approximate_proposed=0,
        approximate_accepted=0,
        approximate_acceptance_rate=None,
        verifier_forward_calls=0,
        authoritative_verifier_calls=0,
        all_accepted_calls=0,
        correction_calls=0,
        known_next_token_fast_path_count=0,
        bonus_tokens=0,
        accepted_prefix_lengths=(),
        committed_tokens_per_verifier_call=None,
        committed_tokens_per_authoritative_call=None,
        phase_timings_ms=dict(phases.milliseconds),
    )


class HfGreedyBackend:
    """Transformers causal-LM adapter. Torch is injected to preserve lazy imports."""

    def __init__(self, model: Any, *, torch: Any, device: str) -> None:
        self.model = model
        self.torch = torch
        self.device = device

    def _synchronize(self) -> None:
        if self.device.startswith("cuda") and self.torch.cuda.is_available():
            self.torch.cuda.synchronize(self.device)

    def prefill(self, input_ids: Any) -> DecodeState:
        self._synchronize()
        with self.torch.inference_mode():
            output = self.model(input_ids=input_ids, use_cache=True, logits_to_keep=1)
        self._synchronize()
        return DecodeState(
            cache=output.past_key_values,
            next_token=int(output.logits[:, -1, :].argmax(dim=-1).item()),
            length=int(input_ids.shape[-1]),
            next_logits=output.logits[:, -1, :].detach(),
        )

    def propose(self, state: DecodeState, count: int) -> ProposalBatch:
        tokens: list[int] = []
        logits: list[Any] = []
        current = state
        for _ in range(count):
            token = current.next_token
            tokens.append(token)
            if current.next_logits is not None:
                logits.append(current.next_logits)
            current = self.advance(current, token)
        return ProposalBatch(
            tuple(tokens),
            current,
            tuple(logits) if len(logits) == len(tokens) else None,
        )

    def verify(self, state: DecodeState, tokens: Sequence[int]) -> VerificationBatch:
        if not tokens:
            raise ValueError("verification tokens must not be empty")
        tensor = self.torch.tensor(
            [list(tokens)], device=self.device, dtype=self.torch.long
        )
        positions = self.torch.arange(
            state.length,
            state.length + len(tokens),
            device=self.device,
            dtype=self.torch.long,
        )
        self._synchronize()
        with self.torch.inference_mode():
            output = self.model(
                input_ids=tensor,
                past_key_values=state.cache,
                cache_position=positions,
                position_ids=positions.unsqueeze(0),
                use_cache=True,
                return_dict=True,
            )
        self._synchronize()
        following = output.logits[:, :-1, :].argmax(dim=-1)[0].tolist()
        predictions = (state.next_token,) + tuple(int(token) for token in following)
        next_token = int(output.logits[:, -1, :].argmax(dim=-1).item())
        prediction_logits = None
        if state.next_logits is not None:
            prediction_logits = (state.next_logits,) + tuple(
                output.logits[:, index, :].detach() for index in range(len(tokens) - 1)
            )
        return VerificationBatch(
            predictions=predictions,
            state=DecodeState(
                output.past_key_values,
                next_token,
                state.length + len(tokens),
                output.logits[:, -1, :].detach(),
            ),
            prediction_logits=prediction_logits,
        )

    def advance(self, state: DecodeState, token: int) -> DecodeState:
        tensor = self.torch.tensor([[token]], device=self.device, dtype=self.torch.long)
        position = self.torch.tensor(
            [state.length], device=self.device, dtype=self.torch.long
        )
        self._synchronize()
        with self.torch.inference_mode():
            output = self.model(
                input_ids=tensor,
                past_key_values=state.cache,
                cache_position=position,
                position_ids=position.unsqueeze(0),
                use_cache=True,
                return_dict=True,
            )
        self._synchronize()
        return DecodeState(
            output.past_key_values,
            int(output.logits[:, -1, :].argmax(dim=-1).item()),
            state.length + 1,
            output.logits[:, -1, :].detach(),
        )

    def crop(self, state: DecodeState, length: int) -> DecodeState:
        if length < 0 or length > state.length:
            raise ValueError("crop length is outside cached state")
        crop = getattr(state.cache, "crop", None)
        if callable(crop):
            crop(length)
            cache = state.cache
        else:
            cache = slice_cache(state.cache, end=length, preserve_type=True)
        # next-token state remains valid only when no tokens were removed. Replay
        # callers immediately overwrite it by advancing committed tokens otherwise.
        return DecodeState(
            cache,
            state.next_token,
            length,
            state.next_logits if length == state.length else None,
        )


def _model_pin(pin: Any) -> PinnedCheckpoint:
    return PinnedCheckpoint(model_id=pin.model_id, revision=pin.revision)


def _cache_to_device(
    cache: Any, device: str, *, dtype: Any | None = None
) -> tuple[tuple[Any, Any], ...]:
    return tuple(
        (
            key.to(device=device, dtype=dtype),
            value.to(device=device, dtype=dtype),
        )
        for key, value in to_legacy_cache(cache)
    )


def _tokenize(tokenizer: Any, prompt: str, *, torch: Any, device: str) -> Any:
    return tokenizer(prompt, return_tensors="pt", add_special_tokens=True).input_ids.to(
        device
    )


def _token_ids(tensor: Any) -> tuple[int, ...]:
    return tuple(int(token) for token in tensor[0].detach().cpu().tolist())


def _mapped_states(
    *,
    draft_backend: HfGreedyBackend,
    target_backend: HfGreedyBackend,
    draft_ids: Any,
    cache_source_backend: HfGreedyBackend | None = None,
    cache_source_ids: Any | None = None,
    mapper: Any,
    source_rope: Any,
    target_rope: Any,
    target_device: str,
    torch: Any,
    mapping_mode: str = "ridge",
    mapping_alpha: float = 0.5,
    mapping_key_alpha: float | None = None,
    mapping_value_alpha: float | None = None,
    repair_suffix_tokens: int = 0,
    cache_calibration: CacheCalibration | None = None,
) -> tuple[DecodeState, DecodeState, dict[str, float]]:
    """Map the prompt prefix, optionally repair its suffix, then consume the boundary.

    Suffix repair keeps the native draft cache produced by the single small-model
    prefill, but maps only the older prefix into the target.  The target then
    consumes the most recent prompt tokens normally.  This provides a bounded
    target-compute knob between a fully mapped cache and a full target prefill.
    """

    if int(draft_ids.shape[-1]) < 2:
        raise ValueError("mapped-cache arms require at least two prompt tokens")
    prompt_prefix_length = int(draft_ids.shape[-1]) - 1
    if repair_suffix_tokens < 0 or repair_suffix_tokens >= prompt_prefix_length:
        raise ValueError("repair suffix must be non-negative and leave a mapped prefix")
    cache_source_backend = cache_source_backend or draft_backend
    cache_source_ids = cache_source_ids if cache_source_ids is not None else draft_ids
    if _token_ids(cache_source_ids) != _token_ids(draft_ids):
        raise ValueError("cache source and draft token IDs differ")
    timings: dict[str, float] = {}
    started = time.perf_counter()
    source_prefix = cache_source_backend.prefill(cache_source_ids[:, :-1])
    timings["cache_source_prefill_ms"] = (time.perf_counter() - started) * 1000.0
    if cache_source_backend is draft_backend:
        draft_prefix = source_prefix
    else:
        started = time.perf_counter()
        draft_prefix = draft_backend.prefill(draft_ids[:, :-1])
        timings["draft_prefill_ms"] = (time.perf_counter() - started) * 1000.0
    mapped_length = source_prefix.length - repair_suffix_tokens
    cache_for_mapping = (
        source_prefix.cache
        if repair_suffix_tokens == 0
        else slice_cache(source_prefix.cache, end=mapped_length, preserve_type=False)
    )
    positions = torch.arange(mapped_length, device=target_device, dtype=torch.long)
    started = time.perf_counter()
    source_cache = _cache_to_device(
        cache_for_mapping,
        target_device,
        dtype=getattr(target_backend.model, "dtype", None),
    )
    direct = None
    ridge = None
    if mapping_mode in {"direct", "blend", "calibrated"}:
        direct = nearest_layer_copy(source_cache, len(mapper.layer_maps))
    if mapping_mode in {"ridge", "blend"}:
        ridge = map_source_cache_to_target_cache(
            source_cache,
            mapper,
            positions=positions,
            source_rope=source_rope,
            target_rope=target_rope,
        )
    if mapping_mode == "direct":
        mapped = direct
    elif mapping_mode == "ridge":
        mapped = ridge
    elif mapping_mode == "blend":
        assert direct is not None and ridge is not None
        key_alpha = mapping_alpha if mapping_key_alpha is None else mapping_key_alpha
        value_alpha = (
            mapping_alpha if mapping_value_alpha is None else mapping_value_alpha
        )
        mapped = tuple(
            CacheLayer(
                keys=(1.0 - key_alpha) * d.keys + key_alpha * r.keys,
                values=(1.0 - value_alpha) * d.values + value_alpha * r.values,
            )
            for d, r in zip(direct, ridge, strict=True)
        )
    elif mapping_mode == "calibrated":
        assert direct is not None
        if cache_calibration is None:
            raise ValueError("calibrated mapping requires cache calibration")
        mapped = apply_cache_calibration(direct, cache_calibration, torch=torch)
    else:
        raise ValueError(f"unknown mapping mode: {mapping_mode}")
    mapped_cache = create_dynamic_cache(
        tuple((layer.keys, layer.values) for layer in mapped)
    )
    target_backend._synchronize()
    timings["cache_transfer_and_map_ms"] = (time.perf_counter() - started) * 1000.0
    placeholder = DecodeState(mapped_cache, 0, mapped_length)
    target_state = placeholder
    if repair_suffix_tokens:
        started = time.perf_counter()
        repair_tokens = [
            int(token)
            for token in cache_source_ids[0, mapped_length:-1].detach().cpu().tolist()
        ]
        # Repair the suffix as one causal chunk. This preserves the same cache
        # semantics as tokenwise replay while avoiding one target launch per token.
        target_state = target_backend.verify(target_state, repair_tokens).state
        timings["repair_suffix_decode_ms"] = (time.perf_counter() - started) * 1000.0
    boundary = int(draft_ids[0, -1].item())
    started = time.perf_counter()
    draft_state = draft_backend.advance(draft_prefix, boundary)
    # The mapped/repaired target has no authoritative next-token logits until
    # the held-out boundary token is consumed.
    target_state = target_backend.advance(target_state, boundary)
    timings["boundary_decode_ms"] = (time.perf_counter() - started) * 1000.0
    return draft_state, target_state, timings


def _with_prefill(
    result: GenerationResult, timings: dict[str, float], prefill_start: float
) -> GenerationResult:
    merged = dict(timings)
    merged.update(result.phase_timings_ms)
    prefill_ms = sum(value for key, value in timings.items() if key.endswith("_ms"))
    total_ms = (time.perf_counter() - prefill_start) * 1000.0
    return replace(
        result,
        ttft_ms=prefill_ms + result.ttft_ms,
        total_latency_ms=total_ms,
        committed_tokens_per_second=(
            len(result.token_ids) / (total_ms / 1000.0) if total_ms > 0 else math.inf
        ),
        phase_timings_ms=merged,
    )


def _prompt_hash(prompt: str) -> str:
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()


def _device_identity(torch: Any, configured_device: str) -> dict[str, Any]:
    """Describe a configured device without requiring CUDA to be usable."""

    identity: dict[str, Any] = {"configured_device": str(configured_device)}
    try:
        device = torch.device(configured_device)
    except (RuntimeError, TypeError, ValueError):
        identity["available"] = False
        return identity
    identity["type"] = device.type
    if device.type != "cuda":
        identity["available"] = True
        return identity
    try:
        index = device.index if device.index is not None else torch.cuda.current_device()
        if not torch.cuda.is_available() or index >= torch.cuda.device_count():
            identity["available"] = False
            return identity
        properties = torch.cuda.get_device_properties(index)
        identity.update(
            {
                "available": True,
                "index": index,
                "name": torch.cuda.get_device_name(index),
                "total_memory_bytes": properties.total_memory,
            }
        )
    except (AssertionError, RuntimeError, TypeError, ValueError):
        identity["available"] = False
    return identity


def run(args: argparse.Namespace) -> dict[str, Any]:
    """Load pinned models lazily and execute the selected arms on each prompt."""

    import torch

    cfg = load_config(args.config)
    draft_bundle = load_pinned_checkpoint(
        _model_pin(cfg.source),
        torch_dtype=args.dtype,
        device_map={"": args.draft_device},
        local_files_only=args.local_files_only,
    )
    target_bundle = load_pinned_checkpoint(
        _model_pin(cfg.target),
        torch_dtype=args.dtype,
        device_map={"": args.target_device},
        local_files_only=args.local_files_only,
    )
    cache_source_cfg = (
        load_config(args.cache_source_config) if args.cache_source_config else None
    )
    cache_source_bundle = draft_bundle
    if cache_source_cfg is not None:
        cache_source_bundle = load_pinned_checkpoint(
            _model_pin(cache_source_cfg.source),
            torch_dtype=args.dtype,
            device_map={"": args.draft_device},
            local_files_only=args.local_files_only,
        )
    draft_bundle.model.eval().requires_grad_(False)
    target_bundle.model.eval().requires_grad_(False)
    cache_source_bundle.model.eval().requires_grad_(False)
    mapper_dtype = {
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float16": torch.float16,
        "fp16": torch.float16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }.get(args.dtype, torch.bfloat16)
    mapper = load_mapper_artifact(
        args.mapper, device=args.target_device, dtype=mapper_dtype
    )
    cache_calibration = (
        load_cache_calibration(
            args.cache_calibration, device=args.target_device, dtype=mapper_dtype
        )
        if args.cache_calibration is not None
        else None
    )
    draft_backend = HfGreedyBackend(
        draft_bundle.model, torch=torch, device=args.draft_device
    )
    target_backend = HfGreedyBackend(
        target_bundle.model, torch=torch, device=args.target_device
    )
    cache_source_backend = (
        draft_backend
        if cache_source_bundle is draft_bundle
        else HfGreedyBackend(
            cache_source_bundle.model, torch=torch, device=args.draft_device
        )
    )
    source_rope = QwenRotaryAdapter(cache_source_bundle.model)
    target_rope = QwenRotaryAdapter(target_bundle.model)
    mapping_source_rope = _source_cache_rope_for_device(
        source_model=cache_source_bundle.model,
        target_model=target_bundle.model,
        source_rope=source_rope,
        target_rope=target_rope,
        source_device=args.draft_device,
        target_device=args.target_device,
    )
    prompts = _load_prompts(args)
    selected_arms = tuple(args.arms)
    selected_arm_set = set(selected_arms)
    rows: list[dict[str, Any]] = []

    for prompt_index, prompt in enumerate(prompts):
        draft_ids = _tokenize(
            draft_bundle.tokenizer, prompt, torch=torch, device=args.draft_device
        )
        cache_source_ids = _tokenize(
            cache_source_bundle.tokenizer,
            prompt,
            torch=torch,
            device=args.draft_device,
        )
        target_ids = _tokenize(
            target_bundle.tokenizer, prompt, torch=torch, device=args.target_device
        )
        if _token_ids(draft_ids) != _token_ids(target_ids):
            raise ValueError("draft and target token IDs differ")
        if _token_ids(cache_source_ids) != _token_ids(target_ids):
            raise ValueError("cache source and target token IDs differ")
        eos = target_bundle.tokenizer.eos_token_id if args.stop_at_eos else None
        for repetition in range(-args.warmups, args.repetitions):
            # Each arm receives fresh caches because DynamicCache is mutable.
            arm_results: dict[str, GenerationResult] = {}
            if "native_draft_greedy" in selected_arm_set:
                started = time.perf_counter()
                draft_native_state = draft_backend.prefill(draft_ids)
                draft_native_prefill_ms = (time.perf_counter() - started) * 1000.0
                arm_results["native_draft_greedy"] = _with_prefill(
                    run_native_greedy(
                        target=draft_backend,
                        state=draft_native_state,
                        max_new_tokens=args.max_new_tokens,
                        eos_token_id=eos,
                    ),
                    {"draft_prefill_ms": draft_native_prefill_ms},
                    started,
                )

            if "native_target_greedy" in selected_arm_set:
                started = time.perf_counter()
                target_state = target_backend.prefill(target_ids)
                native_prefill_ms = (time.perf_counter() - started) * 1000.0
                arm_results["native_target_greedy"] = _with_prefill(
                    run_native_greedy(
                        target=target_backend,
                        state=target_state,
                        max_new_tokens=args.max_new_tokens,
                        eos_token_id=eos,
                    ),
                    {"target_prefill_ms": native_prefill_ms},
                    started,
                )

            if "cached_speculative_greedy" in selected_arm_set:
                started = time.perf_counter()
                with ThreadPoolExecutor(max_workers=2) as pool:
                    draft_future = pool.submit(draft_backend.prefill, draft_ids)
                    target_future = pool.submit(target_backend.prefill, target_ids)
                    draft_state = draft_future.result()
                    target_state = target_future.result()
                parallel_prefill_ms = (time.perf_counter() - started) * 1000.0
                arm_results["cached_speculative_greedy"] = _with_prefill(
                    run_speculative_greedy(
                        draft=draft_backend,
                        draft_state=draft_state,
                        verifier=target_backend,
                        verifier_state=target_state,
                        max_new_tokens=args.max_new_tokens,
                        proposal_length=args.proposal_length,
                        proposal_schedule=args.proposal_schedule,
                        minimum_proposal_length=args.minimum_proposal_length,
                        proposal_growth_full_streak=args.proposal_growth_full_streak,
                        known_next_token_fast_path=args.known_next_token_fast_path,
                        bonus_token=args.bonus_token,
                        parallel_state_sync=args.parallel_state_sync,
                        optimistic_next_block=args.optimistic_next_block,
                        authoritative_recovery_overlap=(
                            args.authoritative_recovery_overlap
                        ),
                        pending_token_fusion=args.pending_token_fusion,
                        eos_token_id=eos,
                    ),
                    {"parallel_prefill_ms": parallel_prefill_ms},
                    started,
                )

            if "mapped_cache_approximate_speculative" in selected_arm_set:
                started = time.perf_counter()
                mapped_draft, mapped_target, mapped_timing = _mapped_states(
                    draft_backend=draft_backend,
                    target_backend=target_backend,
                    draft_ids=draft_ids,
                    cache_source_backend=cache_source_backend,
                    cache_source_ids=cache_source_ids,
                    mapper=mapper,
                    source_rope=mapping_source_rope,
                    target_rope=target_rope,
                    target_device=args.target_device,
                    torch=torch,
                    mapping_mode=args.mapping_mode,
                    mapping_alpha=args.mapping_alpha,
                    mapping_key_alpha=args.mapping_key_alpha,
                    mapping_value_alpha=args.mapping_value_alpha,
                    repair_suffix_tokens=args.repair_suffix_tokens,
                    cache_calibration=cache_calibration,
                )
                arm_results["mapped_cache_approximate_speculative"] = _with_prefill(
                    run_speculative_greedy(
                        draft=draft_backend,
                        draft_state=mapped_draft,
                        verifier=target_backend,
                        verifier_state=mapped_target,
                        max_new_tokens=args.max_new_tokens,
                        proposal_length=args.proposal_length,
                        proposal_schedule=args.proposal_schedule,
                        minimum_proposal_length=args.minimum_proposal_length,
                        proposal_growth_full_streak=args.proposal_growth_full_streak,
                        known_next_token_fast_path=args.known_next_token_fast_path,
                        bonus_token=args.bonus_token,
                        parallel_state_sync=args.parallel_state_sync,
                        optimistic_next_block=args.optimistic_next_block,
                        authoritative_recovery_overlap=(
                            args.authoritative_recovery_overlap
                        ),
                        pending_token_fusion=args.pending_token_fusion,
                        verifier_logit_weight=args.verifier_logit_weight,
                        verifier_override_margin_ratio=(
                            args.verifier_override_margin_ratio
                        ),
                        verifier_override_max_draft_rank=(
                            args.verifier_override_max_draft_rank
                        ),
                        eos_token_id=eos,
                    ),
                    mapped_timing,
                    started,
                )

            if "mapped_cache_target_greedy" in selected_arm_set:
                started = time.perf_counter()
                _, mapped_native_state, mapped_native_timing = _mapped_states(
                    draft_backend=draft_backend,
                    target_backend=target_backend,
                    draft_ids=draft_ids,
                    cache_source_backend=cache_source_backend,
                    cache_source_ids=cache_source_ids,
                    mapper=mapper,
                    source_rope=mapping_source_rope,
                    target_rope=target_rope,
                    target_device=args.target_device,
                    torch=torch,
                    mapping_mode=args.mapping_mode,
                    mapping_alpha=args.mapping_alpha,
                    mapping_key_alpha=args.mapping_key_alpha,
                    mapping_value_alpha=args.mapping_value_alpha,
                    repair_suffix_tokens=args.repair_suffix_tokens,
                    cache_calibration=cache_calibration,
                )
                arm_results["mapped_cache_target_greedy"] = _with_prefill(
                    run_native_greedy(
                        target=target_backend,
                        state=mapped_native_state,
                        max_new_tokens=args.max_new_tokens,
                        eos_token_id=eos,
                    ),
                    mapped_native_timing,
                    started,
                )

            if "hybrid_exact_revalidation" in selected_arm_set:
                started = time.perf_counter()
                hybrid_draft, hybrid_mapped, hybrid_timing = _mapped_states(
                    draft_backend=draft_backend,
                    target_backend=target_backend,
                    draft_ids=draft_ids,
                    cache_source_backend=cache_source_backend,
                    cache_source_ids=cache_source_ids,
                    mapper=mapper,
                    source_rope=mapping_source_rope,
                    target_rope=target_rope,
                    target_device=args.target_device,
                    torch=torch,
                    mapping_mode=args.mapping_mode,
                    mapping_alpha=args.mapping_alpha,
                    mapping_key_alpha=args.mapping_key_alpha,
                    mapping_value_alpha=args.mapping_value_alpha,
                    repair_suffix_tokens=args.repair_suffix_tokens,
                    cache_calibration=cache_calibration,
                )
                exact_prefill_started = time.perf_counter()
                exact_state = target_backend.prefill(target_ids)
                hybrid_timing["exact_target_prefill_ms"] = (
                    time.perf_counter() - exact_prefill_started
                ) * 1000.0
                arm_results["hybrid_exact_revalidation"] = _with_prefill(
                    run_speculative_greedy(
                        draft=draft_backend,
                        draft_state=hybrid_draft,
                        verifier=target_backend,
                        verifier_state=hybrid_mapped,
                        exact_verifier=target_backend,
                        exact_state=exact_state,
                        max_new_tokens=args.max_new_tokens,
                        proposal_length=args.proposal_length,
                        proposal_schedule=args.proposal_schedule,
                        minimum_proposal_length=args.minimum_proposal_length,
                        proposal_growth_full_streak=args.proposal_growth_full_streak,
                        known_next_token_fast_path=args.known_next_token_fast_path,
                        bonus_token=args.bonus_token,
                        parallel_state_sync=args.parallel_state_sync,
                        pending_token_fusion=args.pending_token_fusion,
                        eos_token_id=eos,
                    ),
                    hybrid_timing,
                    started,
                )

            # Equality is an experimental outcome, not a reason to discard the
            # remainder of a long GPU campaign. Batched and tokenwise BF16
            # forwards can disagree at near-tied logits even when the cache
            # state machine is correct, so preserve the complete counterexample
            # in the result rows and let the acceptance report fail the arm.
            if repetition >= 0:
                native = arm_results.get("native_target_greedy")
                for arm in CANONICAL_ARMS:
                    if arm not in arm_results:
                        continue
                    result = arm_results[arm]
                    row = result.to_dict()
                    row.update(
                        {
                            "arm": arm,
                            "prompt_index": prompt_index,
                            "repetition": repetition,
                            "prompt_sha256": _prompt_hash(prompt),
                            "output_text": target_bundle.tokenizer.decode(
                                result.token_ids, skip_special_tokens=True
                            ),
                            "output_equal_native": (
                                result.token_ids == native.token_ids
                                if native is not None
                                else None
                            ),
                        }
                    )
                    rows.append(row)
            write_json_atomic(
                args.output,
                {
                    "schema_version": SCHEMA_VERSION,
                    "status": "running",
                    "arms": list(selected_arms),
                    "results": rows,
                },
            )

    payload = {
        "schema_version": SCHEMA_VERSION,
        "status": "complete",
        "arms": list(selected_arms),
        "config": str(args.config),
        "config_sha256": sha256_file(args.config),
        "prompts_file_sha256": (
            sha256_file(args.prompts_file) if args.prompts_file is not None else None
        ),
        "benchmark_source_sha256": sha256_file(Path(__file__)),
        "code_revision": os.environ.get("JCODE_CODE_REVISION"),
        "mapper": str(args.mapper),
        "mapper_sha256": sha256_file(args.mapper),
        "draft_model": {
            "model_id": cfg.source.model_id,
            "revision": cfg.source.revision,
        },
        "cache_source_model": {
            "model_id": cache_source_bundle.spec.model_id,
            "revision": cache_source_bundle.spec.revision,
        },
        "target_model": {
            "model_id": cfg.target.model_id,
            "revision": cfg.target.revision,
        },
        "draft_device": args.draft_device,
        "target_device": args.target_device,
        "proposal_length": args.proposal_length,
        "proposal_schedule": args.proposal_schedule,
        "minimum_proposal_length": args.minimum_proposal_length,
        "proposal_growth_full_streak": args.proposal_growth_full_streak,
        "known_next_token_fast_path": args.known_next_token_fast_path,
        "bonus_token": args.bonus_token,
        "parallel_state_sync": args.parallel_state_sync,
        "optimistic_next_block": args.optimistic_next_block,
        "authoritative_recovery_overlap": args.authoritative_recovery_overlap,
        "pending_token_fusion": args.pending_token_fusion,
        "verifier_logit_weight": args.verifier_logit_weight,
        "verifier_override_margin_ratio": args.verifier_override_margin_ratio,
        "verifier_override_max_draft_rank": args.verifier_override_max_draft_rank,
        "mapping_mode": args.mapping_mode,
        "mapping_alpha": args.mapping_alpha,
        "mapping_key_alpha": args.mapping_key_alpha,
        "mapping_value_alpha": args.mapping_value_alpha,
        "cache_calibration": (
            str(args.cache_calibration) if args.cache_calibration is not None else None
        ),
        "repair_suffix_tokens": args.repair_suffix_tokens,
        "max_new_tokens": args.max_new_tokens,
        "prompt_count": len(prompts),
        "warmups": args.warmups,
        "repetitions": args.repetitions,
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "torch": torch.__version__,
            "devices": {
                "draft": _device_identity(torch, args.draft_device),
                "target": _device_identity(torch, args.target_device),
            },
        },
        "results": rows,
    }
    write_json_atomic(args.output, payload)
    return payload


def _load_prompts(args: argparse.Namespace) -> list[str]:
    prompts = list(args.prompt or [])
    if args.prompts_file is not None:
        prompts.extend(
            line for line in args.prompts_file.read_text().splitlines() if line.strip()
        )
    if not prompts:
        raise ValueError("provide at least one --prompt or --prompts-file")
    return [args.prefix + prompt for prompt in prompts]


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--mapper", type=Path, required=True)
    parser.add_argument(
        "--cache-source-config",
        type=Path,
        help="optional config whose source model supplies target-shaped prompt KV",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prompt", action="append")
    parser.add_argument("--prompts-file", type=Path)
    parser.add_argument("--prefix", default="")
    parser.add_argument(
        "--arms",
        nargs="+",
        choices=CANONICAL_ARMS,
        default=list(DEFAULT_ARMS),
        help="benchmark arms to execute (default: the original full arm set)",
    )
    parser.add_argument("--proposal-length", type=int, default=4)
    parser.add_argument(
        "--proposal-schedule",
        choices=("constant", "adaptive", "backoff"),
        default="constant",
        help=(
            "constant width, min-first adaptive growth, or max-first backoff "
            "after a rejected block"
        ),
    )
    parser.add_argument("--minimum-proposal-length", type=int, default=1)
    parser.add_argument(
        "--proposal-growth-full-streak",
        type=int,
        default=1,
        help=(
            "consecutive fully accepted blocks required at one adaptive/backoff "
            "width before growth"
        ),
    )
    parser.add_argument(
        "--known-next-token-fast-path",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="commit a known authoritative mismatch before proposing a draft block",
    )
    parser.add_argument(
        "--parallel-state-sync",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "overlap independent draft and verifier cache synchronization on separate devices; "
            "hybrid same-model state updates remain serial"
        ),
    )
    parser.add_argument(
        "--optimistic-next-block",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "overlap target verification with the next draft proposal; only exact "
            "fully accepted blocks reuse the optimistic proposal"
        ),
    )
    parser.add_argument(
        "--authoritative-recovery-overlap",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "after a correction or bonus, overlap authoritative cache recovery "
            "with draft recovery and the next proposal on a distinct device"
        ),
    )
    parser.add_argument(
        "--pending-token-fusion",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "defer each nonterminal correction, bonus, or known mismatch and "
            "prepend it to the next verifier block"
        ),
    )
    parser.add_argument(
        "--verifier-logit-weight",
        type=float,
        default=None,
        help="interpolate draft and mapped-verifier logits before acceptance",
    )
    parser.add_argument(
        "--verifier-override-margin-ratio",
        type=float,
        default=None,
        help="let mapped logits override the draft only at this confidence ratio",
    )
    parser.add_argument(
        "--verifier-override-max-draft-rank",
        type=int,
        default=None,
        help="also require an override token to be within this draft-logit rank",
    )
    parser.add_argument(
        "--bonus-token",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="commit the authoritative next token after a fully accepted draft block",
    )
    parser.add_argument(
        "--mapping-mode",
        choices=("ridge", "direct", "blend", "calibrated"),
        default="ridge",
    )
    parser.add_argument(
        "--cache-calibration",
        type=Path,
        help="safetensors affine calibration artifact (required for calibrated mapping)",
    )
    parser.add_argument("--mapping-alpha", type=float, default=0.5)
    parser.add_argument("--mapping-key-alpha", type=float, default=None)
    parser.add_argument("--mapping-value-alpha", type=float, default=None)
    parser.add_argument(
        "--repair-suffix-tokens",
        type=int,
        default=0,
        help="recompute this many latest prompt-prefix tokens on the mapped target cache",
    )
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--repetitions", type=int, default=1)
    parser.add_argument("--draft-device", default="cuda:0")
    parser.add_argument("--target-device", default="cuda:1")
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument(
        "--local-files-only", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--stop-at-eos", action="store_true")
    parser.add_argument(
        "--include-mapped-greedy-control",
        action="store_true",
        help="also decode directly from the mapped target state to isolate speculative-loop effects",
    )
    args = parser.parse_args(argv)
    if args.proposal_length <= 0:
        parser.error("--proposal-length must be positive")
    if not 0 < args.minimum_proposal_length <= args.proposal_length:
        parser.error("--minimum-proposal-length must be in [1, --proposal-length]")
    if args.proposal_growth_full_streak <= 0:
        parser.error("--proposal-growth-full-streak must be positive")
    if args.max_new_tokens <= 0:
        parser.error("--max-new-tokens must be positive")
    if args.repair_suffix_tokens < 0:
        parser.error("--repair-suffix-tokens must be non-negative")
    if args.warmups < 0:
        parser.error("--warmups must be non-negative")
    if args.repetitions <= 0:
        parser.error("--repetitions must be positive")
    if args.optimistic_next_block and args.bonus_token:
        parser.error("--optimistic-next-block is incompatible with --bonus-token")
    if args.optimistic_next_block and args.draft_device == args.target_device:
        parser.error("--optimistic-next-block requires distinct draft and target devices")
    if args.authoritative_recovery_overlap and args.optimistic_next_block:
        parser.error(
            "--authoritative-recovery-overlap is incompatible with --optimistic-next-block"
        )
    if args.authoritative_recovery_overlap and args.parallel_state_sync:
        parser.error(
            "--authoritative-recovery-overlap is incompatible with --parallel-state-sync"
        )
    if (
        args.authoritative_recovery_overlap
        and args.draft_device == args.target_device
    ):
        parser.error(
            "--authoritative-recovery-overlap requires distinct draft and target devices"
        )
    if args.pending_token_fusion and args.optimistic_next_block:
        parser.error(
            "--pending-token-fusion is incompatible with --optimistic-next-block"
        )
    if args.pending_token_fusion and args.authoritative_recovery_overlap:
        parser.error(
            "--pending-token-fusion is incompatible with "
            "--authoritative-recovery-overlap"
        )
    if args.pending_token_fusion and args.parallel_state_sync:
        parser.error(
            "--pending-token-fusion is incompatible with --parallel-state-sync"
        )
    if args.pending_token_fusion and "hybrid_exact_revalidation" in args.arms:
        parser.error(
            "--pending-token-fusion is unsupported with the hybrid exact-revalidation arm"
        )
    if (
        args.verifier_override_max_draft_rank is not None
        and args.verifier_override_max_draft_rank <= 0
    ):
        parser.error("--verifier-override-max-draft-rank must be positive")
    if (
        args.verifier_override_max_draft_rank is not None
        and args.verifier_override_margin_ratio is None
    ):
        parser.error(
            "--verifier-override-max-draft-rank requires "
            "--verifier-override-margin-ratio"
        )
    if args.mapping_mode == "calibrated" and args.cache_calibration is None:
        parser.error("--cache-calibration is required for --mapping-mode calibrated")
    if (
        args.include_mapped_greedy_control
        and "mapped_cache_target_greedy" not in args.arms
    ):
        args.arms.append("mapped_cache_target_greedy")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    payload = run(args)
    print(
        json.dumps(
            {
                "status": payload["status"],
                "rows": len(payload["results"]),
                "output": str(args.output),
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
