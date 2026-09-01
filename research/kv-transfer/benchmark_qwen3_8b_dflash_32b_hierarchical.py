#!/usr/bin/env python3
"""Exact hierarchical Qwen3 decoding with an 8B-conditioned DFlash proposer.

The public Qwen3-8B DFlash checkpoint proposes all non-anchor positions in a
block in parallel from native Qwen3-8B hidden states.  Native Qwen3-32B is the
only authority: its first mismatch replaces the draft suffix, and both the 8B
and DFlash mutable caches are cropped to exact committed prefixes.

Heavy dependencies are loaded only by :func:`run`.  The state machine itself is
backend-neutral and is covered by CPU-only tests.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import math
import os
import platform
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Protocol, Sequence

# Standalone scripts in research/kv-transfer are invoked from the repository
# root.  Add research/ so the established Qwen3 speculative package is reusable.
RESEARCH_ROOT = Path(__file__).resolve().parents[1]
if str(RESEARCH_ROOT) not in sys.path:
    sys.path.insert(0, str(RESEARCH_ROOT))

from router.research.real_kv_transfer.qwen3_speculative_greedy_benchmark import (  # noqa: E402
    DecodeState,
    HfGreedyBackend,
    VerificationBatch,
    _crop_with_prediction,
    greedy_accept,
)

SCHEMA_VERSION = "qwen3-8b-dflash-32b-hierarchical/v4"
DEFAULT_CONTEXT_MODEL = "Qwen/Qwen3-8B"
DEFAULT_CONTEXT_REVISION = "b968826d9c46dd6066d109eabc6255188de91218"
DEFAULT_DFLASH_MODEL = "z-lab/Qwen3-8B-DFlash-b16"
DEFAULT_DFLASH_REVISION = "9b41424b7109f9c5413454f481b09a82b85333f4"
DEFAULT_TARGET_MODEL = "Qwen/Qwen3-32B"
DEFAULT_TARGET_REVISION = "9216db5781bf21249d130ec9da846c4624c16137"
DEFAULT_PROMPT = "Explain why the sky appears blue in three concise points."
CASCADE_PROBE_BLOCKS = 2
CASCADE_PROBE_BLOCK_SIZE = 16
CASCADE_ACCEPTED_DFLASH_THRESHOLD = 6
CASCADE_NATIVE_PROPOSAL_LENGTH = 2


@dataclass(slots=True)
class ContextBlock:
    verification: VerificationBatch
    hidden: Any


@dataclass(slots=True)
class DFlashState:
    cache: Any
    length: int


@dataclass(slots=True)
class DFlashProposal:
    tokens: tuple[int, ...]
    state: DFlashState


@dataclass(frozen=True, slots=True)
class StepPlan:
    """An exact commit plan for a block whose first token is already emitted."""

    accepted_candidates: int
    accepted_dflash: int
    consumed_candidates: int
    new_tokens: tuple[int, ...]
    all_accepted: bool
    correction: int | None


@dataclass(slots=True)
class HierarchicalResult:
    token_ids: tuple[int, ...]
    elapsed_ms: float
    phase_timings_ms: dict[str, float]
    steps: list[dict[str, Any]]
    dflash_proposed: int
    dflash_accepted: int
    correction_calls: int
    correction_replay_calls: int
    correction_replay_policy: str
    correction_replay_margin: float
    all_accepted_calls: int
    target_forward_calls: int
    routing_policy: str
    final_route: str
    cascade_probe_blocks_required: int
    cascade_accepted_dflash_threshold: int
    cascade_native_proposal_length: int
    cascade_probe_blocks_completed: int
    cascade_probe_accepted_dflash: int
    cascade_transition_step: int | None
    native_8b_proposed: int
    native_8b_accepted: int

    def to_dict(self) -> dict[str, Any]:
        rate = (
            self.dflash_accepted / self.dflash_proposed
            if self.dflash_proposed
            else None
        )
        accepted_lengths = [
            int(step["accepted_dflash"])
            for step in self.steps
            if step["kind"] == "dflash_block"
        ]
        histogram = {
            str(length): accepted_lengths.count(length)
            for length in sorted(set(accepted_lengths))
        }
        chosen_block_sizes = [
            int(step["chosen_block_size"])
            for step in self.steps
            if step["kind"] == "dflash_block"
        ]
        native_accepted_lengths = [
            int(step["accepted_native_8b"])
            for step in self.steps
            if step["kind"] == "native_8b_sequential"
        ]
        return {
            "token_ids": list(self.token_ids),
            "num_output_tokens": len(self.token_ids),
            "elapsed_ms": self.elapsed_ms,
            "decode_tokens_per_second": (
                len(self.token_ids) / (self.elapsed_ms / 1000.0)
                if self.elapsed_ms > 0
                else None
            ),
            "phase_timings_ms": dict(self.phase_timings_ms),
            "acceptance": {
                "dflash_proposed": self.dflash_proposed,
                "dflash_accepted": self.dflash_accepted,
                "dflash_acceptance_rate": rate,
                "accepted_lengths": accepted_lengths,
                "accepted_length_histogram": histogram,
                "chosen_block_sizes": chosen_block_sizes,
                "chosen_block_size_histogram": {
                    str(width): chosen_block_sizes.count(width)
                    for width in sorted(set(chosen_block_sizes))
                },
                "correction_calls": self.correction_calls,
                "correction_replay_calls": self.correction_replay_calls,
                "correction_replay_policy": self.correction_replay_policy,
                "correction_replay_margin": self.correction_replay_margin,
                "all_accepted_calls": self.all_accepted_calls,
                "target_forward_calls": self.target_forward_calls,
                "emitted_tokens_per_target_call": (
                    max(0, len(self.token_ids) - 1) / self.target_forward_calls
                    if self.target_forward_calls
                    else None
                ),
                "native_8b_proposed": self.native_8b_proposed,
                "native_8b_accepted": self.native_8b_accepted,
                "native_8b_acceptance_rate": (
                    self.native_8b_accepted / self.native_8b_proposed
                    if self.native_8b_proposed
                    else None
                ),
                "native_8b_accepted_lengths": native_accepted_lengths,
            },
            "routing": {
                "policy": self.routing_policy,
                "final_route": self.final_route,
                "probe_blocks_required": self.cascade_probe_blocks_required,
                "probe_block_size": CASCADE_PROBE_BLOCK_SIZE,
                "probe_blocks_completed": self.cascade_probe_blocks_completed,
                "probe_accepted_dflash": self.cascade_probe_accepted_dflash,
                "accepted_dflash_threshold": self.cascade_accepted_dflash_threshold,
                "native_proposal_length": self.cascade_native_proposal_length,
                "transition_step": self.cascade_transition_step,
            },
            "steps": self.steps,
        }


class ContextBackend(Protocol):
    def verify_context(
        self, state: DecodeState, tokens: Sequence[int]
    ) -> ContextBlock: ...

    def crop(self, state: DecodeState, length: int) -> DecodeState: ...


class DFlashBackend(Protocol):
    def propose(
        self,
        state: DFlashState,
        context_hidden: Any,
        anchor: int,
        count: int,
    ) -> DFlashProposal: ...

    def crop(self, state: DFlashState, length: int) -> DFlashState: ...


@dataclass(slots=True)
class PhaseTimings:
    values: dict[str, float] = field(default_factory=dict)

    def add(self, name: str, seconds: float) -> None:
        self.values[name] = self.values.get(name, 0.0) + seconds * 1000.0


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return parsed


def nonnegative_int(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("expected a non-negative integer")
    return parsed


def positive_float(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed) or parsed <= 0:
        raise argparse.ArgumentTypeError("expected a positive finite number")
    return parsed


def nonnegative_float(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed) or parsed < 0:
        raise argparse.ArgumentTypeError("expected a non-negative finite number")
    return parsed


def correction_replay_decision(
    policy: str, logits: Any | None, threshold: float
) -> tuple[bool, float | None]:
    """Return whether to replay and the top-two target-logit margin, if available."""

    if policy not in {"always", "near_tie", "never"}:
        raise ValueError("unknown correction replay policy")
    if not math.isfinite(threshold) or threshold < 0:
        raise ValueError("correction replay margin must be non-negative and finite")

    margin: float | None = None
    if logits is not None:
        try:
            if hasattr(logits, "reshape") and hasattr(logits, "topk"):
                top = logits.reshape(-1).topk(2).values
                margin = float((top[0] - top[1]).item())
            else:
                values = sorted((float(value) for value in logits), reverse=True)
                if len(values) >= 2:
                    margin = values[0] - values[1]
        except (IndexError, TypeError, ValueError, RuntimeError):
            margin = None

    if policy == "always":
        return True, margin
    if policy == "never":
        return False, margin
    return margin is None or margin <= threshold, margin


def next_adaptive_block_size(
    *,
    current_block_size: int,
    maximum_block_size: int,
    minimum_block_size: int,
    accepted_dflash: int,
    proposed_dflash: int,
    verifier_ms: float,
    proposer_ms: float,
    verifier_cost_ratio: float,
) -> int:
    """Choose the next block from recent acceptance and measured GPU costs.

    A rejected block keeps one exploratory DFlash position beyond the recently
    accepted prefix.  When 32B verification meets the configured cost ratio
    relative to DFlash proposal, back off directly to that useful width.  When
    proposal is costlier, halve at most so a noisy timing sample cannot collapse
    throughput.  Fully accepted blocks cautiously grow by one position.
    """

    if not minimum_block_size <= current_block_size <= maximum_block_size:
        raise ValueError("current block size must be within the configured range")
    if proposed_dflash <= 0:
        raise ValueError("adaptive observations require a DFlash proposal")
    if not 0 <= accepted_dflash <= proposed_dflash:
        raise ValueError("accepted DFlash length must be within the proposed length")
    if verifier_ms < 0 or proposer_ms < 0:
        raise ValueError("adaptive timing observations must be non-negative")
    if not math.isfinite(verifier_cost_ratio) or verifier_cost_ratio <= 0:
        raise ValueError("verifier cost ratio must be positive and finite")

    if accepted_dflash == proposed_dflash:
        return min(maximum_block_size, current_block_size + 1)

    acceptance_width = min(
        maximum_block_size,
        max(minimum_block_size, accepted_dflash + 2),
    )
    verifier_is_costly = (
        proposer_ms == 0 or verifier_ms >= proposer_ms * verifier_cost_ratio
    )
    if verifier_is_costly:
        return min(current_block_size, acceptance_width)
    gentle_backoff = max(minimum_block_size, (current_block_size + 1) // 2)
    return min(current_block_size, max(acceptance_width, gentle_backoff))


def load_prompts(values: Sequence[str], path: Path | None) -> list[str]:
    prompts = [value for value in values if value.strip()]
    if path is not None:
        prompts.extend(line.strip() for line in path.read_text().splitlines() if line.strip())
    return prompts or [DEFAULT_PROMPT]


def compare_token_ids(candidate: Sequence[int], native: Sequence[int]) -> dict[str, Any]:
    common = 0
    for left, right in zip(candidate, native):
        if int(left) != int(right):
            break
        common += 1
    return {
        "exact_match": list(candidate) == list(native),
        "common_prefix_tokens": common,
        "candidate_tokens": len(candidate),
        "native_tokens": len(native),
        "first_mismatch_index": (
            None if list(candidate) == list(native) else common
        ),
    }


def plan_greedy_step(
    candidates: Sequence[int],
    predictions: Sequence[int],
    *,
    bonus_token: int,
) -> StepPlan:
    """Reuse exact Qwen3 acceptance and account for the already-emitted anchor."""

    candidate_ids = tuple(int(token) for token in candidates)
    prediction_ids = tuple(int(token) for token in predictions)
    decision = greedy_accept(candidate_ids, prediction_ids)
    if candidate_ids[0] != prediction_ids[0]:
        raise RuntimeError("authoritative anchor mismatch: target state is not synchronized")
    consumed = len(candidate_ids) if decision.all_accepted else decision.accepted
    if decision.all_accepted:
        new_tokens = candidate_ids[1:] + (int(bonus_token),)
    else:
        # committed[0] is the anchor, which was emitted by the preceding step.
        new_tokens = decision.committed[1:]
    return StepPlan(
        accepted_candidates=decision.accepted,
        accepted_dflash=max(0, consumed - 1),
        consumed_candidates=consumed,
        new_tokens=new_tokens,
        all_accepted=decision.all_accepted,
        correction=decision.correction,
    )


def _prediction_logits_at(batch: VerificationBatch, index: int) -> Any | None:
    if batch.prediction_logits is None:
        return None
    return batch.prediction_logits[index]


def resynchronize_verified_states(
    *,
    target: Any,
    context: ContextBackend,
    target_verification: VerificationBatch,
    context_verification: VerificationBatch,
    plan: StepPlan,
    base_length: int,
    candidates: Sequence[int],
    replay_correction: bool = True,
) -> tuple[DecodeState, DecodeState]:
    """Crop speculative suffixes and optionally replay a rejected target boundary.

    SDPA argmax results can differ at a close logit boundary when the verifier
    query width changes.  A correction is an emitted authoritative token, so
    a one-token target replay can canonicalize it rather than trusting the width-
    dependent batched logit.  Without replay, preserve the batched prediction
    while cropping the target cache to the committed prefix.
    """

    synchronized_length = base_length + plan.consumed_candidates
    if plan.all_accepted:
        if plan.consumed_candidates != len(candidates):
            raise AssertionError("all-accepted plan did not consume every candidate")
        return target_verification.state, context_verification.state
    if plan.correction is None or plan.consumed_candidates >= len(candidates):
        raise AssertionError("correction plan is internally inconsistent")

    if replay_correction:
        replay_length = synchronized_length - 1
        target_prefix = target.crop(target_verification.state, replay_length)
        target_state = target.advance(
            target_prefix,
            int(candidates[plan.consumed_candidates - 1]),
        )
    else:
        target_state = _crop_with_prediction(
            target,
            target_verification.state,
            synchronized_length,
            next_token=plan.correction,
            next_logits=_prediction_logits_at(
                target_verification, plan.consumed_candidates
            ),
        )
    context_state = _crop_with_prediction(
        context,
        context_verification.state,
        synchronized_length,
        next_token=context_verification.predictions[plan.consumed_candidates],
        next_logits=_prediction_logits_at(
            context_verification, plan.consumed_candidates
        ),
    )
    return target_state, context_state


def _hidden_length(hidden: Any) -> int:
    shape = getattr(hidden, "shape", None)
    return int(shape[1]) if shape is not None else len(hidden)


def _slice_hidden(hidden: Any, count: int) -> Any:
    if hasattr(hidden, "shape"):
        return hidden[:, :count, :]
    return hidden[:count]


def _timed_call(
    clock: Callable[[], float], phases: PhaseTimings, name: str, fn: Callable[[], Any]
) -> Any:
    started = clock()
    value = fn()
    phases.add(name, clock() - started)
    return value


def _timed_value(clock: Callable[[], float], fn: Callable[[], Any]) -> tuple[Any, float]:
    started = clock()
    value = fn()
    return value, clock() - started


def _verify_pair(
    *,
    context: ContextBackend,
    context_state: DecodeState,
    target: Any,
    target_state: DecodeState,
    candidates: tuple[int, ...],
    parallel: bool,
    clock: Callable[[], float],
    phases: PhaseTimings,
) -> tuple[ContextBlock, VerificationBatch]:
    if parallel:
        started = clock()
        with ThreadPoolExecutor(max_workers=2) as executor:
            context_future = executor.submit(
                _timed_value,
                clock,
                lambda: context.verify_context(context_state, candidates),
            )
            target_future = executor.submit(
                _timed_value,
                clock,
                lambda: target.verify(target_state, candidates),
            )
            context_pair = context_future.result()
            target_pair = target_future.result()
        phases.add("joint_8b_32b_verify_wall", clock() - started)
        context_block, context_seconds = context_pair
        target_block, target_seconds = target_pair
        phases.add("native_8b_context_verify", context_seconds)
        phases.add("authoritative_32b_verify", target_seconds)
        return context_block, target_block

    context_block = _timed_call(
        clock,
        phases,
        "native_8b_context_verify",
        lambda: context.verify_context(context_state, candidates),
    )
    target_block = _timed_call(
        clock,
        phases,
        "authoritative_32b_verify",
        lambda: target.verify(target_state, candidates),
    )
    return context_block, target_block


def _sequential_context_candidates(
    *,
    context: ContextBackend,
    context_state: DecodeState,
    anchor: int,
    proposal_count: int,
    clock: Callable[[], float],
    phases: PhaseTimings,
) -> tuple[tuple[int, ...], ContextBlock]:
    """Consume a pending anchor and draft greedily from the existing 8B cache.

    The returned context state has consumed every candidate, matching the shape
    expected by the common target-authoritative resynchronization path.  No new
    model or cache is created.
    """

    candidates = [int(anchor)]
    predictions: list[int] = []
    prediction_logits: list[Any] = []
    have_all_logits = True
    current = context_state
    for index in range(proposal_count + 1):
        block = _timed_call(
            clock,
            phases,
            "native_8b_sequential_proposal",
            lambda token=candidates[-1], state=current: context.verify_context(
                state, (token,)
            ),
        )
        verification = block.verification
        if len(verification.predictions) != 1:
            raise RuntimeError("native 8B singleton verification returned the wrong width")
        predictions.append(int(verification.predictions[0]))
        if verification.prediction_logits is None:
            have_all_logits = False
        else:
            prediction_logits.append(verification.prediction_logits[0])
        current = verification.state
        if index < proposal_count:
            candidates.append(int(current.next_token))
    return tuple(candidates), ContextBlock(
        verification=VerificationBatch(
            predictions=tuple(predictions),
            state=current,
            prediction_logits=(tuple(prediction_logits) if have_all_logits else None),
        ),
        hidden=None,
    )


def run_hierarchical_greedy(
    *,
    context: ContextBackend,
    context_state: DecodeState,
    initial_context_hidden: Any,
    dflash: DFlashBackend,
    dflash_state: DFlashState,
    target: Any,
    target_state: DecodeState,
    max_new_tokens: int,
    block_size: int,
    block_size_policy: str = "fixed",
    adaptive_min_block_size: int = 2,
    adaptive_verifier_cost_ratio: float = 1.0,
    correction_replay_policy: str = "always",
    correction_replay_margin: float = 0.1,
    cascade_policy: str = "off",
    cascade_probe_blocks: int = CASCADE_PROBE_BLOCKS,
    cascade_accepted_dflash_threshold: int = CASCADE_ACCEPTED_DFLASH_THRESHOLD,
    cascade_native_proposal_length: int = CASCADE_NATIVE_PROPOSAL_LENGTH,
    stop_token_ids: Sequence[int] = (),
    parallel_verifiers: bool = False,
    clock: Callable[[], float] = time.perf_counter,
) -> HierarchicalResult:
    """Run target-authoritative hierarchical greedy decoding.

    At every boundary the final emitted token is pending just beyond both native
    caches.  DFlash is one context chunk behind until its next parallel proposal:
    ``dflash.length + pending_hidden.length == target.length``.
    """

    if max_new_tokens <= 0:
        raise ValueError("max_new_tokens must be positive")
    if block_size < 2:
        raise ValueError("block_size must be at least two")
    if block_size_policy not in {"fixed", "adaptive"}:
        raise ValueError("block_size_policy must be 'fixed' or 'adaptive'")
    if not 2 <= adaptive_min_block_size <= block_size:
        raise ValueError("adaptive minimum block size must be in [2, block_size]")
    if (
        not math.isfinite(adaptive_verifier_cost_ratio)
        or adaptive_verifier_cost_ratio <= 0
    ):
        raise ValueError("adaptive verifier cost ratio must be positive and finite")
    if correction_replay_policy not in {"always", "near_tie", "never"}:
        raise ValueError("unknown correction replay policy")
    if not math.isfinite(correction_replay_margin) or correction_replay_margin < 0:
        raise ValueError("correction replay margin must be non-negative and finite")
    if cascade_policy not in {"off", "wide_or_native"}:
        raise ValueError("cascade policy must be 'off' or 'wide_or_native'")
    if not isinstance(cascade_probe_blocks, int) or cascade_probe_blocks <= 0:
        raise ValueError("cascade probe blocks must be a positive integer")
    if (
        not isinstance(cascade_accepted_dflash_threshold, int)
        or cascade_accepted_dflash_threshold <= 0
    ):
        raise ValueError("cascade accepted DFlash threshold must be a positive integer")
    if (
        not isinstance(cascade_native_proposal_length, int)
        or cascade_native_proposal_length <= 0
    ):
        raise ValueError("cascade native proposal length must be a positive integer")
    if cascade_policy == "wide_or_native" and block_size_policy != "fixed":
        raise ValueError("wide_or_native cascade requires the fixed block-size policy")
    if cascade_policy == "wide_or_native" and block_size != CASCADE_PROBE_BLOCK_SIZE:
        raise ValueError("wide_or_native cascade requires block size 16")
    if target_state.length != context_state.length:
        raise ValueError("8B and 32B prefills have different lengths")
    if dflash_state.length + _hidden_length(initial_context_hidden) != target_state.length:
        raise ValueError("DFlash cache plus pending 8B context is not synchronized")

    stop_ids = {int(token) for token in stop_token_ids}
    emitted = [int(target_state.next_token)]
    phases = PhaseTimings()
    steps: list[dict[str, Any]] = []
    pending_hidden = initial_context_hidden
    proposed_total = accepted_total = corrections = replays = full_calls = target_calls = 0
    native_proposed = native_accepted = probe_blocks = probe_accepted = 0
    route = "dflash" if cascade_policy == "off" else "probing"
    transition_step: int | None = None
    retired_dflash_length: int | None = None
    current_block_size = block_size
    started = clock()

    while len(emitted) < max_new_tokens and emitted[-1] not in stop_ids:
        remaining = max_new_tokens - len(emitted)
        native_route = f"native_8b_k{cascade_native_proposal_length}"
        use_native = route == native_route
        policy_block_size = (
            cascade_native_proposal_length + 1 if use_native else current_block_size
        )
        proposal_count = min(policy_block_size - 1, remaining - 1)
        base_length = target_state.length
        anchor = emitted[-1]
        if context_state.length != base_length:
            raise AssertionError("8B and 32B states diverged")
        if (
            not use_native
            and dflash_state.length + _hidden_length(pending_hidden) != base_length
        ):
            raise AssertionError("DFlash pending-context invariant failed")
        if use_native and dflash_state.length != retired_dflash_length:
            raise AssertionError("retired DFlash state was mutated after cascade transition")

        proposal: DFlashProposal | None = None
        native_step = use_native and proposal_count > 0
        if native_step:
            candidates, context_block = _sequential_context_candidates(
                context=context,
                context_state=context_state,
                anchor=anchor,
                proposal_count=proposal_count,
                clock=clock,
                phases=phases,
            )
            native_proposed += proposal_count
            kind = "native_8b_sequential"
        elif proposal_count:
            proposal = _timed_call(
                clock,
                phases,
                "dflash_parallel_proposal",
                lambda: dflash.propose(
                    dflash_state, pending_hidden, anchor, proposal_count
                ),
            )
            if len(proposal.tokens) != proposal_count:
                raise RuntimeError("DFlash returned the wrong proposal count")
            candidates = (anchor,) + proposal.tokens
            proposed_total += proposal_count
            kind = "dflash_block"
        else:
            # Reserve exact room for a target bonus token.  This one-token tail
            # consumes the pending anchor without invoking DFlash.
            candidates = (anchor,)
            kind = "authoritative_tail"

        if native_step:
            target_block = _timed_call(
                clock,
                phases,
                "authoritative_32b_verify",
                lambda: target.verify(target_state, candidates),
            )
        else:
            context_block, target_block = _verify_pair(
                context=context,
                context_state=context_state,
                target=target,
                target_state=target_state,
                candidates=candidates,
                parallel=parallel_verifiers,
                clock=clock,
                phases=phases,
            )
        target_calls += 1
        plan = plan_greedy_step(
            candidates,
            target_block.predictions,
            bonus_token=target_block.state.next_token,
        )
        if len(plan.new_tokens) > remaining:
            raise AssertionError("step exceeded the remaining token budget")

        before_context_length = context_block.verification.state.length
        before_target_length = target_block.state.length
        correction_margin = None
        replay_correction = False
        if not plan.all_accepted:
            replay_correction, correction_margin = correction_replay_decision(
                correction_replay_policy,
                _prediction_logits_at(target_block, plan.consumed_candidates),
                correction_replay_margin,
            )
        target_state, context_state = _timed_call(
            clock,
            phases,
            "native_state_resynchronization",
            lambda: resynchronize_verified_states(
                target=target,
                context=context,
                target_verification=target_block,
                context_verification=context_block.verification,
                plan=plan,
                base_length=base_length,
                candidates=candidates,
                replay_correction=replay_correction,
            ),
        )
        if not plan.all_accepted:
            # A replay canonicalizes width-sensitive logits. Without one, retain
            # the authoritative batched prediction and its cropped cache state.
            correction = int(target_state.next_token)
            plan = StepPlan(
                accepted_candidates=plan.accepted_candidates,
                accepted_dflash=plan.accepted_dflash,
                consumed_candidates=plan.consumed_candidates,
                new_tokens=plan.new_tokens[:-1] + (correction,),
                all_accepted=False,
                correction=correction,
            )
            target_calls += int(replay_correction)
            replays += int(replay_correction)
        if proposal is not None:
            dflash_state = _timed_call(
                clock,
                phases,
                "dflash_cache_crop",
                lambda: dflash.crop(proposal.state, base_length),
            )
        if not use_native:
            pending_hidden = _slice_hidden(
                context_block.hidden, plan.consumed_candidates
            )

        synchronized_length = base_length + plan.consumed_candidates
        if (
            target_state.length != synchronized_length
            or context_state.length != synchronized_length
        ):
            raise AssertionError("native caches did not synchronize to the commit prefix")
        if (
            proposal is not None
            and dflash_state.length + _hidden_length(pending_hidden)
            != synchronized_length
        ):
            raise AssertionError(
                "DFlash cache did not synchronize lazily to the commit prefix"
            )

        accepted_dflash = plan.accepted_dflash if proposal is not None else 0
        accepted_native = plan.accepted_dflash if native_step else 0
        accepted_total += accepted_dflash
        native_accepted += accepted_native
        route_before = route
        if route == "probing" and proposal is not None:
            probe_blocks += 1
            probe_accepted += accepted_dflash
            if probe_blocks == cascade_probe_blocks:
                route = (
                    "wide_dflash"
                    if probe_accepted >= cascade_accepted_dflash_threshold
                    else native_route
                )
                transition_step = len(steps)
                if route == native_route:
                    retired_dflash_length = dflash_state.length
        corrections += int(not plan.all_accepted)
        full_calls += int(plan.all_accepted and proposal is not None)
        emitted.extend(plan.new_tokens)
        step_timings = {
            name: phases.values[name] - sum(
                float(previous["phase_timings_ms"].get(name, 0.0))
                for previous in steps
            )
            for name in phases.values
        }
        if block_size_policy == "adaptive" and proposal is not None:
            current_block_size = next_adaptive_block_size(
                current_block_size=policy_block_size,
                maximum_block_size=block_size,
                minimum_block_size=adaptive_min_block_size,
                accepted_dflash=plan.accepted_dflash,
                proposed_dflash=proposal_count,
                verifier_ms=step_timings["authoritative_32b_verify"],
                proposer_ms=step_timings["dflash_parallel_proposal"],
                verifier_cost_ratio=adaptive_verifier_cost_ratio,
            )
        steps.append(
            {
                "index": len(steps),
                "kind": kind,
                "policy_block_size": policy_block_size,
                "chosen_block_size": len(candidates),
                "base_length": base_length,
                "candidate_ids": list(candidates),
                "target_prediction_ids": list(target_block.predictions),
                "new_token_ids": list(plan.new_tokens),
                "accepted_candidates_including_anchor": plan.accepted_candidates,
                "accepted_dflash": accepted_dflash,
                "proposed_dflash": proposal_count if proposal is not None else 0,
                "accepted_native_8b": accepted_native,
                "proposed_native_8b": proposal_count if native_step else 0,
                "route_before": route_before,
                "route_after": route,
                "cascade_probe_blocks_completed": probe_blocks,
                "cascade_probe_accepted_dflash": probe_accepted,
                "all_accepted": plan.all_accepted,
                "correction_token_id": plan.correction,
                "correction_margin": correction_margin,
                "correction_replayed": replay_correction,
                "cache_lengths": {
                    "transient_dflash": proposal.state.length if proposal else None,
                    "transient_native_8b": before_context_length,
                    "transient_target_32b": before_target_length,
                    "synchronized_dflash": dflash_state.length,
                    "pending_8b_context": (
                        None if use_native else _hidden_length(pending_hidden)
                    ),
                    "synchronized_native_8b": context_state.length,
                    "synchronized_target_32b": target_state.length,
                },
                "phase_timings_ms": step_timings,
            }
        )
        if any(token in stop_ids for token in plan.new_tokens):
            first_stop = next(
                index for index, token in enumerate(emitted) if token in stop_ids
            )
            emitted = emitted[: first_stop + 1]
            break

    elapsed_ms = (clock() - started) * 1000.0
    return HierarchicalResult(
        token_ids=tuple(emitted[:max_new_tokens]),
        elapsed_ms=elapsed_ms,
        phase_timings_ms=phases.values,
        steps=steps,
        dflash_proposed=proposed_total,
        dflash_accepted=accepted_total,
        correction_calls=corrections,
        correction_replay_calls=replays,
        correction_replay_policy=correction_replay_policy,
        correction_replay_margin=correction_replay_margin,
        all_accepted_calls=full_calls,
        target_forward_calls=target_calls,
        routing_policy=cascade_policy,
        final_route=route,
        cascade_probe_blocks_required=cascade_probe_blocks,
        cascade_accepted_dflash_threshold=cascade_accepted_dflash_threshold,
        cascade_native_proposal_length=cascade_native_proposal_length,
        cascade_probe_blocks_completed=probe_blocks,
        cascade_probe_accepted_dflash=probe_accepted,
        cascade_transition_step=transition_step,
        native_8b_proposed=native_proposed,
        native_8b_accepted=native_accepted,
    )


class HfContextBackend(HfGreedyBackend):
    """Native 8B adapter that also returns DFlash-selected hidden features."""

    def __init__(
        self,
        model: Any,
        *,
        torch: Any,
        device: str,
        extract_context_feature: Callable[[Any, Any], Any],
        target_layer_ids: Sequence[int],
    ) -> None:
        super().__init__(model, torch=torch, device=device)
        self.extract_context_feature = extract_context_feature
        self.target_layer_ids = list(target_layer_ids)

    def _hidden(self, output: Any) -> Any:
        return self.extract_context_feature(
            output.hidden_states, self.target_layer_ids
        ).detach()

    def prefill_context(self, input_ids: Any) -> tuple[DecodeState, Any]:
        self._synchronize()
        with self.torch.inference_mode():
            output = self.model(
                input_ids=input_ids,
                use_cache=True,
                logits_to_keep=1,
                output_hidden_states=True,
                return_dict=True,
            )
        self._synchronize()
        logits = output.logits[:, -1, :].detach()
        state = DecodeState(
            cache=output.past_key_values,
            next_token=int(logits.argmax(dim=-1).item()),
            length=int(input_ids.shape[-1]),
            next_logits=logits,
        )
        return state, self._hidden(output)

    def verify_context(
        self, state: DecodeState, tokens: Sequence[int]
    ) -> ContextBlock:
        if not tokens:
            raise ValueError("context verification tokens must not be empty")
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
                output_hidden_states=True,
                return_dict=True,
            )
        self._synchronize()
        following = output.logits[:, :-1, :].argmax(dim=-1)[0].tolist()
        predictions = (state.next_token,) + tuple(int(token) for token in following)
        next_logits = output.logits[:, -1, :].detach()
        prediction_logits = None
        if state.next_logits is not None:
            prediction_logits = (state.next_logits,) + tuple(
                output.logits[:, index, :].detach()
                for index in range(len(tokens) - 1)
            )
        verification = VerificationBatch(
            predictions=predictions,
            state=DecodeState(
                cache=output.past_key_values,
                next_token=int(next_logits.argmax(dim=-1).item()),
                length=state.length + len(tokens),
                next_logits=next_logits,
            ),
            prediction_logits=prediction_logits,
        )
        return ContextBlock(verification=verification, hidden=self._hidden(output))


class HfDFlashBackend:
    """Narrow stateful adapter around the official DFlash Transformers internals."""

    def __init__(
        self,
        *,
        draft: Any,
        context_model: Any,
        torch: Any,
        device: str,
        draft2_class: type,
        make_cache: Callable[[Any], Any],
        crop_to: Callable[[Any, int], None],
        raw_input_embeddings: Callable[..., Any],
        output_head: Callable[[Any], Any],
        draft_value: Callable[..., Any],
    ) -> None:
        self.draft = draft
        self.context_model = context_model
        self.torch = torch
        self.device = device
        self.draft2_class = draft2_class
        self.make_cache = make_cache
        self.crop_to = crop_to
        self.raw_input_embeddings = raw_input_embeddings
        self.output_head = output_head
        self.draft_value = draft_value

    def _synchronize(self) -> None:
        if self.device.startswith("cuda") and self.torch.cuda.is_available():
            self.torch.cuda.synchronize(self.device)

    def new_state(self) -> DFlashState:
        return DFlashState(self.make_cache(self.draft.config), 0)

    def propose(
        self,
        state: DFlashState,
        context_hidden: Any,
        anchor: int,
        count: int,
    ) -> DFlashProposal:
        if count <= 0:
            raise ValueError("DFlash proposal count must be positive")
        context_length = _hidden_length(context_hidden)
        base_length = state.length + context_length
        width = count + 1
        block_ids = self.torch.full(
            (1, width),
            int(self.draft.mask_token_id),
            device=self.device,
            dtype=self.torch.long,
        )
        block_ids[:, 0] = int(anchor)
        noise = self.raw_input_embeddings(
            self.context_model,
            block_ids,
            float(self.draft_value(self.draft.config, "input_embedding_scale", 1.0)),
        )
        positions = self.torch.arange(
            state.length,
            base_length + width,
            device=self.device,
            dtype=self.torch.long,
        ).unsqueeze(0)
        self._synchronize()
        try:
            with self.torch.inference_mode():
                hidden = self.draft(
                    target_hidden=context_hidden,
                    noise_embedding=noise,
                    position_ids=positions,
                    past_key_values=state.cache,
                    use_cache=True,
                )[:, 1 - width :, :]
                if isinstance(self.draft, self.draft2_class):
                    tokens = self.draft.propose(
                        hidden,
                        block_ids[:, 0],
                        self.output_head(self.context_model),
                        0.0,
                    )[0]
                else:
                    tokens = self.draft.compute_logits(
                        hidden, self.output_head(self.context_model)
                    ).argmax(dim=-1)
            self._synchronize()
        except Exception:
            current = int(state.cache.get_seq_length())
            if current > state.length:
                self.crop_to(state.cache, state.length)
            raise
        transient_length = int(state.cache.get_seq_length())
        expected = base_length + width
        if transient_length != expected:
            self.crop_to(state.cache, state.length)
            raise RuntimeError(
                f"unexpected DFlash cache length {transient_length}; expected {expected}"
            )
        token_ids = tuple(int(token) for token in tokens[0].detach().cpu().tolist())
        return DFlashProposal(token_ids, DFlashState(state.cache, transient_length))

    def crop(self, state: DFlashState, length: int) -> DFlashState:
        if length < 0 or length > state.length:
            raise ValueError("DFlash crop length is outside cached state")
        self.crop_to(state.cache, length)
        actual = int(state.cache.get_seq_length())
        if actual != length:
            raise RuntimeError(f"DFlash cache crop produced length {actual}, expected {length}")
        return DFlashState(state.cache, length)


def _sync(torch: Any, device: str) -> None:
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize(device)


def _tokenize(tokenizer: Any, prompt: str, *, torch: Any, device: str) -> Any:
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    return tokenizer.encode(
        text, return_tensors="pt", add_special_tokens=False
    ).to(device=device, dtype=torch.long)


def _native_once(
    *, torch: Any, target: Any, input_ids: Any, max_new_tokens: int, device: str
) -> dict[str, Any]:
    _sync(torch, device)
    started = time.perf_counter()
    with torch.inference_mode():
        output = target.generate(
            input_ids=input_ids,
            do_sample=False,
            max_new_tokens=max_new_tokens,
            use_cache=True,
        )
    _sync(torch, device)
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    tokens = [int(token) for token in output[0, input_ids.shape[1] :].detach().cpu().tolist()]
    return {
        "token_ids": tokens,
        "num_output_tokens": len(tokens),
        "elapsed_ms": elapsed_ms,
        "tokens_per_second": len(tokens) / (elapsed_ms / 1000.0),
    }


def _prefill_hierarchy(
    *,
    context: HfContextBackend,
    context_ids: Any,
    target: HfGreedyBackend,
    target_ids: Any,
    parallel: bool,
) -> tuple[DecodeState, Any, DecodeState, dict[str, float]]:
    def measured(fn: Callable[[], Any]) -> tuple[Any, float]:
        started = time.perf_counter()
        value = fn()
        return value, (time.perf_counter() - started) * 1000.0

    wall_started = time.perf_counter()
    if parallel:
        with ThreadPoolExecutor(max_workers=2) as executor:
            context_future = executor.submit(measured, lambda: context.prefill_context(context_ids))
            target_future = executor.submit(measured, lambda: target.prefill(target_ids))
            (context_pair, context_ms) = context_future.result()
            (target_state, target_ms) = target_future.result()
    else:
        context_pair, context_ms = measured(lambda: context.prefill_context(context_ids))
        target_state, target_ms = measured(lambda: target.prefill(target_ids))
    wall_ms = (time.perf_counter() - wall_started) * 1000.0
    context_state, hidden = context_pair
    return context_state, hidden, target_state, {
        "native_8b_prefill": context_ms,
        "target_32b_prefill": target_ms,
        "joint_prefill_wall": wall_ms,
    }


def _model_metadata(model: Any, model_id: str, revision: str | None) -> dict[str, Any]:
    first = next(model.parameters(), None)
    return {
        "requested_id": model_id,
        "requested_revision": revision,
        "resolved_revision": getattr(model.config, "_commit_hash", None),
        "architecture": type(model).__name__,
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "dtype": str(first.dtype) if first is not None else None,
        "device": str(first.device) if first is not None else None,
    }


def _summary(rows: Sequence[dict[str, Any]], key: str) -> dict[str, float | None]:
    values = [float(row[key]) for row in rows]
    return {
        "mean": statistics.fmean(values) if values else None,
        "median": statistics.median(values) if values else None,
        "min": min(values) if values else None,
        "max": max(values) if values else None,
    }


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--context-model", default=DEFAULT_CONTEXT_MODEL)
    parser.add_argument("--context-revision", default=DEFAULT_CONTEXT_REVISION)
    parser.add_argument("--draft-model", default=DEFAULT_DFLASH_MODEL)
    parser.add_argument("--draft-revision", default=DEFAULT_DFLASH_REVISION)
    parser.add_argument("--target-model", default=DEFAULT_TARGET_MODEL)
    parser.add_argument("--target-revision", default=DEFAULT_TARGET_REVISION)
    parser.add_argument("--context-device", default="cuda:0")
    parser.add_argument("--target-device", default="cuda:1")
    parser.add_argument("--block-size", type=positive_int, default=16)
    parser.add_argument(
        "--block-size-policy",
        choices=("fixed", "adaptive"),
        default="fixed",
        help=(
            "fixed keeps --block-size unchanged; adaptive backs off from it using "
            "recent DFlash acceptance and measured verifier cost"
        ),
    )
    parser.add_argument(
        "--adaptive-min-block-size",
        type=positive_int,
        default=2,
        help="minimum total block width, including the authoritative anchor",
    )
    parser.add_argument(
        "--adaptive-verifier-cost-ratio",
        type=positive_float,
        default=1.0,
        help=(
            "use direct acceptance-based backoff when 32B verifier time is at "
            "least this multiple of DFlash proposal time"
        ),
    )
    parser.add_argument(
        "--correction-replay-policy",
        choices=("always", "near_tie", "never"),
        default="always",
        help="when to canonicalize a rejected boundary with a one-token target replay",
    )
    parser.add_argument(
        "--correction-replay-margin",
        type=nonnegative_float,
        default=0.1,
        help="top-two target-logit gap at or below which near_tie replays",
    )
    parser.add_argument(
        "--cascade-policy",
        choices=("off", "wide_or_native"),
        default="off",
        help=(
            "wide_or_native probes fixed DFlash b16 blocks, keeps wide DFlash after "
            "the configured accepted-token threshold, and otherwise permanently "
            "switches to cache-reusing sequential native-8B proposals"
        ),
    )
    parser.add_argument(
        "--cascade-probe-blocks",
        type=positive_int,
        default=CASCADE_PROBE_BLOCKS,
        help="number of DFlash blocks sampled before the wide-or-native route decision",
    )
    parser.add_argument(
        "--cascade-accepted-dflash-threshold",
        type=positive_int,
        default=CASCADE_ACCEPTED_DFLASH_THRESHOLD,
        help="minimum accepted DFlash tokens across probes needed to retain DFlash",
    )
    parser.add_argument(
        "--cascade-native-proposal-length",
        type=positive_int,
        default=CASCADE_NATIVE_PROPOSAL_LENGTH,
        help="sequential native-8B proposal length after a weak DFlash probe",
    )
    parser.add_argument("--max-new-tokens", type=positive_int, default=256)
    parser.add_argument("--warmups", type=nonnegative_int, default=1)
    parser.add_argument("--repetitions", type=positive_int, default=3)
    parser.add_argument("--prompt", action="append", default=[])
    parser.add_argument("--prompts-file", type=Path)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument(
        "--serial-verifiers",
        action="store_true",
        help="Run native 8B context and authoritative 32B verification serially.",
    )
    parser.add_argument("--output", type=Path, required=True)
    return parser


def validate_args(args: argparse.Namespace) -> None:
    if args.block_size < 2:
        raise ValueError("block size must be at least two")
    if args.cascade_native_proposal_length <= 0:
        raise ValueError("cascade native proposal length must be a positive integer")
    if not 2 <= args.adaptive_min_block_size <= args.block_size:
        raise ValueError("adaptive minimum block size must be in [2, block size]")
    if args.cascade_policy == "wide_or_native":
        if args.block_size_policy != "fixed":
            raise ValueError("wide_or_native cascade requires --block-size-policy fixed")
        if args.block_size != CASCADE_PROBE_BLOCK_SIZE:
            raise ValueError("wide_or_native cascade requires --block-size 16")
    if not args.context_device.startswith("cuda") or not args.target_device.startswith("cuda"):
        raise ValueError("the full benchmark requires CUDA devices; CPU is for state tests only")
    if args.context_device == args.target_device and not args.serial_verifiers:
        raise ValueError("parallel verifiers require distinct context and target devices")


def requires_quantized_device_map(model_id: str) -> bool:
    """Return whether a pre-quantized target must be loaded directly on its GPU."""
    upper = model_id.upper()
    return upper.endswith("-AWQ") or upper.endswith("-FP8")


def _package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def run(args: argparse.Namespace) -> dict[str, Any]:
    validate_args(args)
    import torch
    import transformers

    if args.target_model.upper().endswith("-AWQ"):
        import transformers.activations as activations

        # AutoAWQ 0.2.9 imports the historical name removed by Transformers.
        if not hasattr(activations, "PytorchGELUTanh"):
            activations.PytorchGELUTanh = activations.GELUTanh
    if args.target_model.upper().endswith("-FP8"):
        from transformers.integrations.finegrained_fp8 import FP8Experts

        # Transformers 5.16 assumes every fine-grained FP8 model selects an
        # experts implementation. Dense Qwen3 leaves it unset, so the TP-plan
        # rewrite otherwise calls ``None.get`` during from_pretrained.
        FP8Experts._impl_tp_layer_overrides.setdefault(None, {})
    from dflash.model import (
        DFlash2DraftModel,
        DFlashDraftModel,
        _crop_to,
        _draft_value,
        _make_cache,
        _output_head,
        _raw_input_embeddings,
        extract_context_feature,
    )
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the full hierarchical benchmark")
    if torch.device(args.context_device).index == torch.device(args.target_device).index:
        raise ValueError("8B/DFlash and 32B must use distinct CUDA devices")

    common = {"local_files_only": args.local_files_only}
    context = AutoModelForCausalLM.from_pretrained(
        args.context_model,
        revision=args.context_revision,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        **common,
    ).to(args.context_device).eval()
    target_load = {
        "revision": args.target_revision,
        "dtype": torch.bfloat16,
        "attn_implementation": "sdpa",
        **common,
    }
    if requires_quantized_device_map(args.target_model):
        target_load["device_map"] = {"": args.target_device}
    target_model = AutoModelForCausalLM.from_pretrained(
        args.target_model,
        **target_load,
    )
    if not requires_quantized_device_map(args.target_model):
        target_model = target_model.to(args.target_device)
    target_model = target_model.eval()
    draft_config = AutoConfig.from_pretrained(
        args.draft_model, revision=args.draft_revision, **common
    )
    draft_class = (
        DFlash2DraftModel
        if "DFlash2DraftModel" in (draft_config.architectures or [])
        else DFlashDraftModel
    )
    draft = draft_class.from_pretrained(
        args.draft_model,
        revision=args.draft_revision,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        **common,
    ).to(args.context_device).eval()
    context_tokenizer = AutoTokenizer.from_pretrained(
        args.context_model, revision=args.context_revision, **common
    )
    target_tokenizer = AutoTokenizer.from_pretrained(
        args.target_model, revision=args.target_revision, **common
    )

    checkpoint_width = int(getattr(draft, "block_size", draft.config.block_size))
    if args.block_size > checkpoint_width:
        raise ValueError(
            f"block size {args.block_size} exceeds checkpoint width {checkpoint_width}"
        )
    if context.config.vocab_size != target_model.config.vocab_size:
        raise ValueError("8B and 32B vocabularies differ")
    if draft.config.vocab_size != context.config.vocab_size:
        raise ValueError("DFlash and native 8B vocabularies differ")
    if max(draft.target_layer_ids) >= context.config.num_hidden_layers:
        raise ValueError("DFlash target layer IDs exceed the native 8B depth")

    context_backend = HfContextBackend(
        context,
        torch=torch,
        device=args.context_device,
        extract_context_feature=extract_context_feature,
        target_layer_ids=draft.target_layer_ids,
    )
    target_backend = HfGreedyBackend(
        target_model, torch=torch, device=args.target_device
    )
    dflash_backend = HfDFlashBackend(
        draft=draft,
        context_model=context,
        torch=torch,
        device=args.context_device,
        draft2_class=DFlash2DraftModel,
        make_cache=_make_cache,
        crop_to=_crop_to,
        raw_input_embeddings=_raw_input_embeddings,
        output_head=_output_head,
        draft_value=_draft_value,
    )
    prompts = load_prompts(args.prompt, args.prompts_file)
    eos_value = target_model.generation_config.eos_token_id or target_tokenizer.eos_token_id
    stop_ids = [] if eos_value is None else ([eos_value] if isinstance(eos_value, int) else list(eos_value))
    native_rows: list[dict[str, Any]] = []
    hierarchical_rows: list[dict[str, Any]] = []
    parallel = not args.serial_verifiers

    def hierarchy_once(context_ids: Any, target_ids: Any) -> dict[str, Any]:
        total_started = time.perf_counter()
        context_state, hidden, target_state, prefill = _prefill_hierarchy(
            context=context_backend,
            context_ids=context_ids,
            target=target_backend,
            target_ids=target_ids,
            parallel=parallel,
        )
        generated = run_hierarchical_greedy(
            context=context_backend,
            context_state=context_state,
            initial_context_hidden=hidden,
            dflash=dflash_backend,
            dflash_state=dflash_backend.new_state(),
            target=target_backend,
            target_state=target_state,
            max_new_tokens=args.max_new_tokens,
            block_size=args.block_size,
            block_size_policy=args.block_size_policy,
            adaptive_min_block_size=args.adaptive_min_block_size,
            adaptive_verifier_cost_ratio=args.adaptive_verifier_cost_ratio,
            correction_replay_policy=args.correction_replay_policy,
            correction_replay_margin=args.correction_replay_margin,
            cascade_policy=args.cascade_policy,
            cascade_probe_blocks=args.cascade_probe_blocks,
            cascade_accepted_dflash_threshold=args.cascade_accepted_dflash_threshold,
            cascade_native_proposal_length=args.cascade_native_proposal_length,
            stop_token_ids=stop_ids,
            parallel_verifiers=parallel,
        ).to_dict()
        generated["prefill_timings_ms"] = prefill
        generated["total_elapsed_ms"] = (time.perf_counter() - total_started) * 1000.0
        return generated

    for prompt_index, prompt in enumerate(prompts):
        context_ids = _tokenize(
            context_tokenizer, prompt, torch=torch, device=args.context_device
        )
        target_ids = _tokenize(
            target_tokenizer, prompt, torch=torch, device=args.target_device
        )
        if context_ids.shape != target_ids.shape or not torch.equal(
            context_ids.cpu(), target_ids.cpu()
        ):
            raise ValueError("8B and 32B tokenizers produced different prompt IDs")
        for _ in range(args.warmups):
            _native_once(
                torch=torch,
                target=target_model,
                input_ids=target_ids,
                max_new_tokens=args.max_new_tokens,
                device=args.target_device,
            )
            hierarchy_once(context_ids, target_ids)
        for repetition in range(args.repetitions):
            native = _native_once(
                torch=torch,
                target=target_model,
                input_ids=target_ids,
                max_new_tokens=args.max_new_tokens,
                device=args.target_device,
            )
            hierarchical = hierarchy_once(context_ids, target_ids)
            exactness = compare_token_ids(
                hierarchical["token_ids"], native["token_ids"]
            )
            shared = {
                "prompt_index": prompt_index,
                "prompt": prompt,
                "prompt_tokens": int(target_ids.shape[1]),
                "repetition": repetition,
            }
            native_rows.append({**shared, "mode": "native_32b_generate", **native})
            hierarchical_rows.append(
                {
                    **shared,
                    "mode": "8b_dflash_to_authoritative_32b",
                    **hierarchical,
                    "native_comparison": exactness,
                }
            )

    exact = all(row["native_comparison"]["exact_match"] for row in hierarchical_rows)
    payload = {
        "schema_version": SCHEMA_VERSION,
        "status": "complete" if exact else "failed_exactness",
        "configuration": {
            "block_size": args.block_size,
            "block_size_policy": args.block_size_policy,
            "adaptive_min_block_size": args.adaptive_min_block_size,
            "adaptive_verifier_cost_ratio": args.adaptive_verifier_cost_ratio,
            "correction_replay_policy": args.correction_replay_policy,
            "correction_replay_margin": args.correction_replay_margin,
            "cascade_policy": args.cascade_policy,
            "cascade_probe_blocks": args.cascade_probe_blocks,
            "cascade_probe_block_size": CASCADE_PROBE_BLOCK_SIZE,
            "cascade_accepted_dflash_threshold": args.cascade_accepted_dflash_threshold,
            "cascade_native_proposal_length": args.cascade_native_proposal_length,
            "max_new_tokens": args.max_new_tokens,
            "warmups": args.warmups,
            "repetitions": args.repetitions,
            "parallel_verifiers": parallel,
            "context_device": args.context_device,
            "target_device": args.target_device,
            "temperature": 0.0,
        },
        "models": {
            "native_8b_context": _model_metadata(
                context, args.context_model, args.context_revision
            ),
            "dflash": _model_metadata(draft, args.draft_model, args.draft_revision),
            "authoritative_32b": _model_metadata(
                target_model, args.target_model, args.target_revision
            ),
        },
        "environment": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "dflash": _package_version("dflash"),
            "cuda_runtime": torch.version.cuda,
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "device_names": {
                args.context_device: torch.cuda.get_device_name(args.context_device),
                args.target_device: torch.cuda.get_device_name(args.target_device),
            },
        },
        "native_rows": native_rows,
        "hierarchical_rows": hierarchical_rows,
        "summary": {
            "all_exact_native_32b": exact,
            "native_total_elapsed_ms": _summary(native_rows, "elapsed_ms"),
            "hierarchical_total_elapsed_ms": _summary(
                hierarchical_rows, "total_elapsed_ms"
            ),
            "hierarchical_decode_elapsed_ms": _summary(
                hierarchical_rows, "elapsed_ms"
            ),
            "mean_dflash_acceptance_rate": (
                statistics.fmean(
                    row["acceptance"]["dflash_acceptance_rate"]
                    for row in hierarchical_rows
                    if row["acceptance"]["dflash_acceptance_rate"] is not None
                )
                if any(
                    row["acceptance"]["dflash_acceptance_rate"] is not None
                    for row in hierarchical_rows
                )
                else None
            ),
            "total_correction_replays": sum(
                row["acceptance"]["correction_replay_calls"]
                for row in hierarchical_rows
            ),
        },
    }
    atomic_write_json(args.output, payload)
    if not exact:
        raise RuntimeError(
            f"hierarchical output diverged from native 32B; details written to {args.output}"
        )
    return payload


def main() -> None:
    args = build_parser().parse_args()
    payload = run(args)
    print(json.dumps(payload["summary"], indent=2, sort_keys=True))
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
