from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from threading import Barrier
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from router.research.real_kv_transfer.mapper import CacheLayer
from router.research.real_kv_transfer import qwen3_speculative_greedy_benchmark as benchmark
from router.research.real_kv_transfer.qwen3_speculative_greedy_benchmark import (
    CACHE_CALIBRATION_FORMAT,
    DEFAULT_ARMS,
    CacheCalibration,
    DEFAULT_CONFIG,
    DecodeState,
    GenerationResult,
    ProposalBatch,
    VerificationBatch,
    _load_prompts,
    _synchronize_backend,
    _with_prefill,
    apply_cache_calibration,
    confidence_gated_predictions,
    greedy_accept,
    interpolated_greedy_predictions,
    interpolated_next_token,
    load_cache_calibration,
    parse_args,
    run_native_greedy,
    run_speculative_greedy,
)


def _calibration(*, layers: int = 1, heads: int = 2, dim: int = 2) -> CacheCalibration:
    identity = torch.eye(dim).expand(layers, heads, dim, dim).clone()
    zeros = torch.zeros(layers, heads, dim)
    return CacheCalibration(identity, identity.clone(), zeros, zeros.clone())


def _write_calibration(path: Path, calibration: CacheCalibration) -> None:
    save_file(
        {
            "key_weights": calibration.key_weights,
            "value_weights": calibration.value_weights,
            "key_bias": calibration.key_bias,
            "value_bias": calibration.value_bias,
        },
        path,
        metadata={"format": CACHE_CALIBRATION_FORMAT},
    )


class SequenceBackend:
    """Mutable-cache fake whose greedy sequence is fixed by absolute position."""

    def __init__(self, sequence: list[int]) -> None:
        self.sequence = sequence
        self.advance_calls = 0
        self.advance_tokens: list[int] = []
        self.verify_calls = 0
        self.verify_inputs: list[tuple[int, ...]] = []
        self.verify_base_lengths: list[int] = []
        self.proposal_widths: list[int] = []
        self.crop_calls = 0

    def state(self, length: int = 0) -> DecodeState:
        return DecodeState(
            cache=list(range(length)), next_token=self.sequence[length], length=length
        )

    def propose(self, state: DecodeState, count: int) -> ProposalBatch:
        self.proposal_widths.append(count)
        current = state
        tokens: list[int] = []
        for _ in range(count):
            tokens.append(current.next_token)
            current = self.advance(current, current.next_token)
        return ProposalBatch(tuple(tokens), current)

    def verify(
        self, state: DecodeState, tokens: list[int] | tuple[int, ...]
    ) -> VerificationBatch:
        self.verify_calls += 1
        self.verify_inputs.append(tuple(int(token) for token in tokens))
        self.verify_base_lengths.append(state.length)
        predictions = tuple(
            self.sequence[state.length + offset] for offset in range(len(tokens))
        )
        cache = list(state.cache) + [int(token) for token in tokens]
        length = state.length + len(tokens)
        return VerificationBatch(
            predictions, DecodeState(cache, self.sequence[length], length)
        )

    def advance(self, state: DecodeState, token: int) -> DecodeState:
        self.advance_calls += 1
        self.advance_tokens.append(int(token))
        length = state.length + 1
        return DecodeState(
            list(state.cache) + [int(token)], self.sequence[length], length
        )

    def crop(self, state: DecodeState, length: int) -> DecodeState:
        self.crop_calls += 1
        return DecodeState(list(state.cache)[:length], self.sequence[length], length)


class FirstAdvanceBarrierBackend(SequenceBackend):
    def __init__(self, sequence: list[int], barrier: Barrier) -> None:
        super().__init__(sequence)
        self.barrier = barrier

    def advance(self, state: DecodeState, token: int) -> DecodeState:
        if self.advance_calls == 0:
            self.barrier.wait(timeout=2.0)
        return super().advance(state, token)


class CropBarrierBackend(SequenceBackend):
    def __init__(self, sequence: list[int], barrier: Barrier) -> None:
        super().__init__(sequence)
        self.barrier = barrier

    def crop(self, state: DecodeState, length: int) -> DecodeState:
        self.barrier.wait(timeout=2.0)
        return super().crop(state, length)


class PipelineDraftBackend(SequenceBackend):
    def __init__(self, sequence: list[int], barrier: Barrier) -> None:
        super().__init__(sequence)
        self.barrier = barrier
        self.propose_calls = 0

    def propose(self, state: DecodeState, count: int) -> ProposalBatch:
        self.propose_calls += 1
        if self.propose_calls == 2:
            self.barrier.wait(timeout=2.0)
        return super().propose(state, count)


class PipelineVerifierBackend(SequenceBackend):
    def __init__(self, sequence: list[int], barrier: Barrier) -> None:
        super().__init__(sequence)
        self.barrier = barrier

    def verify(
        self, state: DecodeState, tokens: list[int] | tuple[int, ...]
    ) -> VerificationBatch:
        if self.verify_calls == 0:
            self.barrier.wait(timeout=2.0)
        return super().verify(state, tokens)


class MutableCacheBackend(SequenceBackend):
    """Fake matching DynamicCache's in-place extension and crop behavior."""

    def __init__(self, sequence: list[int]) -> None:
        super().__init__(sequence)
        self.crop_history: list[tuple[int, int]] = []

    def advance(self, state: DecodeState, token: int) -> DecodeState:
        self.advance_calls += 1
        self.advance_tokens.append(int(token))
        state.cache.append(int(token))
        length = state.length + 1
        return DecodeState(state.cache, self.sequence[length], length)

    def crop(self, state: DecodeState, length: int) -> DecodeState:
        self.crop_calls += 1
        self.crop_history.append((len(state.cache), length))
        del state.cache[length:]
        return DecodeState(state.cache, self.sequence[length], length)


class LogitSequenceBackend(SequenceBackend):
    def __init__(self, sequence: list[int], *, scale: float) -> None:
        super().__init__(sequence)
        self.scale = scale
        self.vocab_size = 16

    def logits(self, length: int) -> torch.Tensor:
        logits = torch.zeros(1, self.vocab_size)
        logits[0, self.sequence[length]] = self.scale
        return logits

    def state(self, length: int = 0) -> DecodeState:
        state = super().state(length)
        state.next_logits = self.logits(length)
        return state

    def advance(self, state: DecodeState, token: int) -> DecodeState:
        advanced = super().advance(state, token)
        advanced.next_logits = self.logits(advanced.length)
        return advanced

    def propose(self, state: DecodeState, count: int) -> ProposalBatch:
        proposal = super().propose(state, count)
        return ProposalBatch(
            tokens=proposal.tokens,
            state=proposal.state,
            prediction_logits=tuple(
                self.logits(state.length + offset) for offset in range(count)
            ),
        )

    def verify(
        self, state: DecodeState, tokens: list[int] | tuple[int, ...]
    ) -> VerificationBatch:
        verified = super().verify(state, tokens)
        verified.state.next_logits = self.logits(verified.state.length)
        return VerificationBatch(
            predictions=verified.predictions,
            state=verified.state,
            prediction_logits=tuple(
                self.logits(state.length + offset) for offset in range(len(tokens))
            ),
        )


class StepClock:
    def __init__(self, step: float = 0.001) -> None:
        self.value = 0.0
        self.step = step

    def __call__(self) -> float:
        current = self.value
        self.value += self.step
        return current


def test_cache_calibration_identity_preserves_shape_dtype_and_values(
    tmp_path: Path,
) -> None:
    artifact = tmp_path / "identity.safetensors"
    _write_calibration(artifact, _calibration())
    calibration = load_cache_calibration(artifact, device="cpu", dtype=torch.float32)
    keys = torch.arange(12, dtype=torch.float32).reshape(1, 2, 3, 2)
    values = keys + 20

    (mapped,) = apply_cache_calibration(
        (CacheLayer(keys=keys, values=values),), calibration, torch=torch
    )

    assert mapped.keys.shape == keys.shape
    assert mapped.keys.dtype == keys.dtype
    torch.testing.assert_close(mapped.keys, keys)
    torch.testing.assert_close(mapped.values, values)


def test_cache_calibration_applies_per_head_affine_transform() -> None:
    calibration = _calibration()
    calibration.key_weights[0, 0] = torch.tensor([[2.0, 0.0], [0.0, 3.0]])
    calibration.key_weights[0, 1] = torch.tensor([[0.0, 1.0], [1.0, 0.0]])
    calibration.key_bias[0] = torch.tensor([[1.0, -1.0], [10.0, 20.0]])
    keys = torch.tensor([[[[1.0, 2.0]], [[3.0, 4.0]]]])

    (mapped,) = apply_cache_calibration(
        (CacheLayer(keys=keys, values=keys),), calibration, torch=torch
    )

    torch.testing.assert_close(
        mapped.keys, torch.tensor([[[[3.0, 5.0]], [[14.0, 23.0]]]])
    )


def test_cache_calibration_rejects_bad_geometry_and_nonfinite(tmp_path: Path) -> None:
    direct = (CacheLayer(keys=torch.zeros(1, 1, 2, 2), values=torch.zeros(1, 1, 2, 2)),)
    with pytest.raises(ValueError, match="head/dimension geometry"):
        apply_cache_calibration(direct, _calibration(heads=2), torch=torch)

    invalid = _calibration()
    invalid.key_bias[0, 0, 0] = torch.nan
    artifact = tmp_path / "nonfinite.safetensors"
    _write_calibration(artifact, invalid)
    with pytest.raises(ValueError, match="must be finite"):
        load_cache_calibration(artifact, device="cpu", dtype=torch.float32)


def test_greedy_accept_all_tokens() -> None:
    decision = greedy_accept([1, 2, 3], [1, 2, 3])

    assert decision.accepted == 3
    assert decision.committed == (1, 2, 3)
    assert decision.all_accepted is True
    assert decision.correction is None


def test_greedy_accept_commits_first_target_mismatch_only() -> None:
    decision = greedy_accept([1, 9, 8], [1, 2, 7])

    assert decision.accepted == 1
    assert decision.committed == (1, 2)
    assert decision.all_accepted is False
    assert decision.correction == 2


def test_greedy_accept_rejects_invalid_batches() -> None:
    with pytest.raises(ValueError, match="must not be empty"):
        greedy_accept([], [])
    with pytest.raises(ValueError, match="equal length"):
        greedy_accept([1], [1, 2])


def test_interpolated_greedy_predictions_switch_with_weight() -> None:
    draft_logits = torch.tensor([[0.0, 3.0, 1.0]])
    target_logits = torch.tensor([[0.0, 1.0, 4.0]])
    proposals = ProposalBatch(
        (1,), DecodeState(None, 1, 1, draft_logits), (draft_logits,)
    )
    verified = VerificationBatch(
        (2,), DecodeState(None, 2, 1, target_logits), (target_logits,)
    )

    assert interpolated_greedy_predictions(proposals, verified, 0.1) == (1,)
    assert interpolated_greedy_predictions(proposals, verified, 0.9) == (2,)
    assert interpolated_next_token(proposals.state, verified.state, 0.1) == 1
    assert interpolated_next_token(proposals.state, verified.state, 0.9) == 2


def test_confidence_gate_requires_dominant_target_margin() -> None:
    draft = torch.tensor([[0.0, 1.0, 0.9]])
    strong_target = torch.tensor([[0.0, 1.0, 3.0]])
    weak_target = torch.tensor([[0.0, 1.0, 1.5]])
    proposals = ProposalBatch((1,), DecodeState(None, 1, 1), (draft,))
    strong = VerificationBatch((2,), DecodeState(None, 2, 1), (strong_target,))
    weak = VerificationBatch((2,), DecodeState(None, 2, 1), (weak_target,))

    assert confidence_gated_predictions(proposals, strong, 10.0) == (2,)
    assert confidence_gated_predictions(proposals, weak, 10.0) == (1,)


def test_confidence_gate_can_restrict_override_to_draft_top_k() -> None:
    draft = torch.tensor([[0.0, 1.0, 0.9, 0.8]])
    target = torch.tensor([[0.0, 1.0, 0.9, 4.0]])
    proposals = ProposalBatch((1,), DecodeState(None, 1, 1), (draft,))
    verified = VerificationBatch((3,), DecodeState(None, 3, 1), (target,))

    assert confidence_gated_predictions(proposals, verified, 10.0) == (3,)
    assert confidence_gated_predictions(proposals, verified, 10.0, 2) == (1,)
    assert confidence_gated_predictions(proposals, verified, 10.0, 3) == (3,)


def test_cache_sync_crops_to_common_prefix_and_only_advances_correction() -> None:
    backend = SequenceBackend([1, 2, 3, 4, 5, 6, 7, 8])
    verified = DecodeState(cache=[10, 11, 1, 9, 8], next_token=6, length=5)

    state = _synchronize_backend(
        backend,
        verified,
        base_length=2,
        cached_tokens=(1, 9, 8),
        tokens=(1, 2),
    )

    assert state.cache == [10, 11, 1, 2]
    assert state.length == 4
    assert backend.advance_calls == 1


def test_standard_cached_speculation_is_exact_and_tracks_acceptance() -> None:
    draft = SequenceBackend([1, 9, 3, 4, 5, 6, 7, 8])
    target = SequenceBackend([1, 2, 3, 4, 5, 6, 7, 8])

    result = run_speculative_greedy(
        draft=draft,
        draft_state=draft.state(),
        verifier=target,
        verifier_state=target.state(),
        max_new_tokens=5,
        proposal_length=3,
        clock=StepClock(),
    )

    assert result.token_ids == (1, 2, 3, 4, 5)
    assert result.draft_proposed >= 5
    assert 0 <= result.draft_accepted < result.draft_proposed
    assert result.draft_acceptance_rate == pytest.approx(
        result.draft_accepted / result.draft_proposed
    )
    assert result.committed_tokens_per_second > 0
    assert result.ttft_ms > 0
    assert result.total_latency_ms >= result.ttft_ms
    assert "target_verification" in result.phase_timings_ms
    assert "target_rollback_replay" in result.phase_timings_ms
    assert result.verifier_forward_calls == target.verify_calls
    assert result.authoritative_verifier_calls == target.verify_calls
    assert result.all_accepted_calls + result.correction_calls == target.verify_calls
    assert len(result.accepted_prefix_lengths) == target.verify_calls
    assert result.committed_tokens_per_verifier_call == pytest.approx(
        len(result.token_ids) / target.verify_calls
    )
    assert result.optimistic_pipeline_hits == 0
    assert result.optimistic_pipeline_discards == 0
    assert result.optimistic_pipeline_overlap_count == 0
    assert result.optimistic_pipeline_overlap_ms == 0.0


def test_pending_correction_is_prepended_to_next_verification_without_target_advance() -> None:
    draft = SequenceBackend([1, 9, 3, 4, 5, 6, 7])
    target = SequenceBackend([1, 2, 3, 4, 5, 6, 7])

    result = run_speculative_greedy(
        draft=draft,
        draft_state=draft.state(),
        verifier=target,
        verifier_state=target.state(),
        max_new_tokens=5,
        proposal_length=2,
        pending_token_fusion=True,
        clock=StepClock(),
    )

    assert result.token_ids == (1, 2, 3, 4, 5)
    assert target.verify_inputs == [(1, 9), (2, 3, 4), (5,)]
    assert target.verify_base_lengths == [0, 1, 4]
    assert target.advance_calls == 0
    assert result.accepted_prefix_lengths == (1, 2, 1)
    assert result.pending_token_fusion_count == 1
    assert result.pending_correction_fusions == 1
    assert result.pending_bonus_fusions == 0
    assert result.pending_fast_path_fusions == 0
    assert "target_rollback_replay" not in result.phase_timings_ms
    assert result.phase_timings_ms["draft_pending_materialization"] > 0


def test_pending_bonus_is_fused_and_preserves_proposal_accounting() -> None:
    draft = SequenceBackend(list(range(1, 8)))
    target = SequenceBackend(list(range(1, 8)))

    result = run_speculative_greedy(
        draft=draft,
        draft_state=draft.state(),
        verifier=target,
        verifier_state=target.state(),
        max_new_tokens=5,
        proposal_length=2,
        bonus_token=True,
        pending_token_fusion=True,
        clock=StepClock(),
    )

    assert result.token_ids == (1, 2, 3, 4, 5)
    assert draft.proposal_widths == [2, 2]
    assert target.verify_inputs == [(1, 2), (3, 4, 5)]
    assert target.verify_base_lengths == [0, 2]
    assert target.advance_calls == 0
    assert result.accepted_prefix_lengths == (2, 2)
    assert result.bonus_tokens == 1
    assert result.pending_token_fusion_count == 1
    assert result.pending_bonus_fusions == 1


def test_known_next_fast_path_uses_pending_fusion_without_target_advance() -> None:
    draft = SequenceBackend([9, 2, 3, 4, 5, 6])
    target = SequenceBackend([1, 2, 3, 4, 5, 6])

    result = run_speculative_greedy(
        draft=draft,
        draft_state=draft.state(),
        verifier=target,
        verifier_state=target.state(),
        max_new_tokens=4,
        proposal_length=2,
        known_next_token_fast_path=True,
        pending_token_fusion=True,
        clock=StepClock(),
    )

    assert result.token_ids == (1, 2, 3, 4)
    assert target.verify_inputs == [(1, 2, 3), (4,)]
    assert target.advance_calls == 0
    assert result.known_next_token_fast_path_count == 1
    assert result.pending_token_fusion_count == 1
    assert result.pending_fast_path_fusions == 1


@pytest.mark.parametrize("proposal_schedule", ["constant", "adaptive", "backoff"])
def test_pending_fusion_preserves_schedule_and_tokenwise_policy(
    proposal_schedule: str,
) -> None:
    draft_sequence = [1, 9, 3, 4, 5, 6, 7, 8, 9, 10]
    target_sequence = list(range(1, 11))
    baseline_draft = SequenceBackend(draft_sequence)
    baseline_target = SequenceBackend(target_sequence)
    fused_draft = SequenceBackend(draft_sequence)
    fused_target = SequenceBackend(target_sequence)
    kwargs = {
        "max_new_tokens": 7,
        "proposal_length": 4,
        "proposal_schedule": proposal_schedule,
        "minimum_proposal_length": 1,
    }

    baseline = run_speculative_greedy(
        draft=baseline_draft,
        draft_state=baseline_draft.state(),
        verifier=baseline_target,
        verifier_state=baseline_target.state(),
        **kwargs,
    )
    fused = run_speculative_greedy(
        draft=fused_draft,
        draft_state=fused_draft.state(),
        verifier=fused_target,
        verifier_state=fused_target.state(),
        pending_token_fusion=True,
        **kwargs,
    )

    assert fused.token_ids == baseline.token_ids
    assert fused_draft.proposal_widths == baseline_draft.proposal_widths
    assert fused.accepted_prefix_lengths == baseline.accepted_prefix_lengths
    assert fused.correction_calls == baseline.correction_calls
    assert fused.verifier_forward_calls == baseline.verifier_forward_calls


@pytest.mark.parametrize(
    "policy_kwargs",
    [
        {"verifier_logit_weight": 0.9},
        {
            "verifier_override_margin_ratio": 2.0,
        },
    ],
)
def test_pending_fusion_slices_logits_for_mapped_policy_gating(
    policy_kwargs: dict[str, float | int],
) -> None:
    draft = LogitSequenceBackend([1, 9, 3, 4, 5, 6], scale=2.0)
    target = LogitSequenceBackend([1, 2, 3, 4, 5, 6], scale=10.0)

    result = run_speculative_greedy(
        draft=draft,
        draft_state=draft.state(),
        verifier=target,
        verifier_state=target.state(),
        max_new_tokens=5,
        proposal_length=2,
        pending_token_fusion=True,
        **policy_kwargs,
    )

    assert result.token_ids == (1, 2, 3, 4, 5)
    assert target.verify_inputs[1] == (2, 3, 4)
    assert result.pending_correction_fusions == 1


def test_pending_fusion_crops_mutable_caches_before_repeated_corrections() -> None:
    draft = MutableCacheBackend([9, 2, 9, 4, 5, 6, 7, 8])
    target = MutableCacheBackend(list(range(1, 9)))
    initial_draft = draft.state()
    initial_target = target.state()

    result = run_speculative_greedy(
        draft=draft,
        draft_state=initial_draft,
        verifier=target,
        verifier_state=initial_target,
        max_new_tokens=5,
        proposal_length=2,
        pending_token_fusion=True,
    )

    assert result.token_ids == (1, 2, 3, 4, 5)
    assert result.pending_correction_fusions == 2
    assert draft.crop_history[:2] == [(2, 0), (3, 2)]
    assert target.crop_history[:2] == [(2, 0), (3, 2)]
    assert initial_draft.cache == [1, 2, 3, 4, 5]


def test_pending_eos_correction_stops_without_materializing_or_counting_fusion() -> None:
    draft = SequenceBackend([9, 2, 3, 4])
    target = SequenceBackend([1, 2, 3, 4])

    result = run_speculative_greedy(
        draft=draft,
        draft_state=draft.state(),
        verifier=target,
        verifier_state=target.state(),
        max_new_tokens=4,
        proposal_length=2,
        eos_token_id=1,
        pending_token_fusion=True,
    )

    assert result.token_ids == (1,)
    assert result.correction_calls == 1
    assert result.pending_token_fusion_count == 0
    assert target.advance_calls == 0
    assert target.crop_calls == 0


def test_pending_fusion_fails_closed_for_unsupported_modes() -> None:
    draft = SequenceBackend(list(range(1, 8)))
    target = SequenceBackend(list(range(1, 8)))
    exact = SequenceBackend(list(range(1, 8)))
    common = {
        "draft": draft,
        "draft_state": draft.state(),
        "verifier": target,
        "verifier_state": target.state(),
        "max_new_tokens": 2,
        "proposal_length": 1,
        "pending_token_fusion": True,
    }

    with pytest.raises(ValueError, match="exact revalidation"):
        run_speculative_greedy(
            **common, exact_verifier=exact, exact_state=exact.state()
        )
    with pytest.raises(ValueError, match="optimistic"):
        run_speculative_greedy(**common, optimistic_next_block=True)
    with pytest.raises(ValueError, match="recovery overlap"):
        run_speculative_greedy(**common, authoritative_recovery_overlap=True)
    with pytest.raises(ValueError, match="parallel state sync"):
        run_speculative_greedy(**common, parallel_state_sync=True)

    draft.bind_target_cache = lambda _: None  # type: ignore[attr-defined]
    with pytest.raises(ValueError, match="target-cache-bound"):
        run_speculative_greedy(**common)


def test_authoritative_recovery_overlap_preserves_exact_output_after_correction() -> None:
    barrier = Barrier(2)
    draft = CropBarrierBackend([1, 9, 3, 4, 5, 6, 7, 8], barrier)
    target = CropBarrierBackend([1, 2, 3, 4, 5, 6, 7, 8], barrier)

    result = run_speculative_greedy(
        draft=draft,
        draft_state=draft.state(),
        verifier=target,
        verifier_state=target.state(),
        max_new_tokens=5,
        proposal_length=3,
        authoritative_recovery_overlap=True,
    )

    assert result.token_ids == (1, 2, 3, 4, 5)
    assert result.recovery_overlap_count == 1
    assert result.recovery_overlap_hits == 1
    assert result.recovery_overlap_discards == 0
    assert result.recovery_overlap_ms > 0


def test_recovery_prefetch_mismatch_is_discarded_to_mutable_cache_base() -> None:
    draft = MutableCacheBackend([1, 9, 8, 8, 8, 8, 8, 8, 8])
    target = SequenceBackend([1, 2, 3, 4, 5, 6, 7, 8, 9])

    result = run_speculative_greedy(
        draft=draft,
        draft_state=draft.state(),
        verifier=target,
        verifier_state=target.state(),
        max_new_tokens=4,
        proposal_length=2,
        known_next_token_fast_path=True,
        authoritative_recovery_overlap=True,
    )

    assert result.token_ids == (1, 2, 3, 4)
    assert result.recovery_overlap_discards >= 1
    assert result.known_next_token_fast_path_count >= 1
    assert any(before > after for before, after in draft.crop_history)


def test_recovery_overlap_prefetches_adaptive_width_after_correction() -> None:
    draft = SequenceBackend([9, 2, 3, 4, 5, 6, 7, 8])
    target = SequenceBackend([1, 2, 3, 4, 5, 6, 7, 8])

    result = run_speculative_greedy(
        draft=draft,
        draft_state=draft.state(),
        verifier=target,
        verifier_state=target.state(),
        max_new_tokens=5,
        proposal_length=4,
        proposal_schedule="adaptive",
        minimum_proposal_length=1,
        authoritative_recovery_overlap=True,
    )

    assert result.token_ids == (1, 2, 3, 4, 5)
    assert draft.proposal_widths[:2] == [1, 1]
    assert result.recovery_overlap_hits == 1


def test_recovery_overlap_handles_bonus_without_fusing_pending_tokens() -> None:
    draft = SequenceBackend(list(range(1, 10)))
    target = SequenceBackend(list(range(1, 10)))

    result = run_speculative_greedy(
        draft=draft,
        draft_state=draft.state(),
        verifier=target,
        verifier_state=target.state(),
        max_new_tokens=5,
        proposal_length=2,
        bonus_token=True,
        authoritative_recovery_overlap=True,
    )

    assert result.token_ids == (1, 2, 3, 4, 5)
    assert result.bonus_tokens == 1
    assert result.recovery_overlap_count == 1
    assert result.recovery_overlap_hits == 1


def test_optimistic_pipeline_overlaps_and_reuses_fully_accepted_block() -> None:
    barrier = Barrier(2)
    draft = PipelineDraftBackend(list(range(1, 8)), barrier)
    target = PipelineVerifierBackend(list(range(1, 8)), barrier)

    result = run_speculative_greedy(
        draft=draft,
        draft_state=draft.state(),
        verifier=target,
        verifier_state=target.state(),
        max_new_tokens=4,
        proposal_length=2,
        optimistic_next_block=True,
    )

    assert result.token_ids == (1, 2, 3, 4)
    assert draft.proposal_widths == [2, 2]
    assert target.verify_calls == 2
    assert result.optimistic_pipeline_hits == 1
    assert result.optimistic_pipeline_discards == 0
    assert result.optimistic_pipeline_overlap_count == 1
    assert result.optimistic_pipeline_overlap_ms > 0
    assert result.phase_timings_ms["optimistic_pipeline_overlap"] > 0


def test_optimistic_pipeline_prefetches_the_adaptive_success_width() -> None:
    draft = SequenceBackend(list(range(1, 12)))
    target = SequenceBackend(list(range(1, 12)))

    result = run_speculative_greedy(
        draft=draft,
        draft_state=draft.state(),
        verifier=target,
        verifier_state=target.state(),
        max_new_tokens=7,
        proposal_length=4,
        proposal_schedule="adaptive",
        minimum_proposal_length=1,
        optimistic_next_block=True,
    )

    assert result.token_ids == tuple(range(1, 8))
    assert draft.proposal_widths == [1, 2, 4]
    assert result.optimistic_pipeline_hits == 2
    assert result.optimistic_pipeline_discards == 0


def test_optimistic_pipeline_discards_and_crops_mutable_cache_on_correction() -> None:
    draft = MutableCacheBackend([1, 9, 3, 4, 5, 6, 7, 8])
    target = SequenceBackend(list(range(1, 9)))
    initial_draft_state = draft.state()

    result = run_speculative_greedy(
        draft=draft,
        draft_state=initial_draft_state,
        verifier=target,
        verifier_state=target.state(),
        max_new_tokens=5,
        proposal_length=2,
        optimistic_next_block=True,
    )

    assert result.token_ids == (1, 2, 3, 4, 5)
    assert result.optimistic_pipeline_discards == 1
    assert result.optimistic_pipeline_hits == 1
    assert draft.crop_history[0] == (4, 1)
    assert initial_draft_state.cache == [1, 2, 3, 4, 5]


def test_optimistic_pipeline_discards_before_known_token_fast_path() -> None:
    draft = MutableCacheBackend([1, 2, 9, 4, 5, 6, 7, 8])
    target = SequenceBackend(list(range(1, 9)))
    initial_draft_state = draft.state()

    result = run_speculative_greedy(
        draft=draft,
        draft_state=initial_draft_state,
        verifier=target,
        verifier_state=target.state(),
        max_new_tokens=5,
        proposal_length=2,
        known_next_token_fast_path=True,
        optimistic_next_block=True,
    )

    assert result.token_ids == (1, 2, 3, 4, 5)
    assert result.known_next_token_fast_path_count == 1
    assert result.optimistic_pipeline_hits == 0
    assert result.optimistic_pipeline_discards == 1
    assert draft.crop_history[0] == (4, 2)
    assert initial_draft_state.cache == [1, 2, 3, 4, 5]
    assert result.phase_timings_ms["optimistic_pipeline_discard_sync"] > 0


def test_optimistic_pipeline_rejects_exact_revalidation_and_bonus_tokens() -> None:
    draft = SequenceBackend(list(range(1, 8)))
    verifier = SequenceBackend(list(range(1, 8)))
    exact = SequenceBackend(list(range(1, 8)))

    with pytest.raises(ValueError, match="exact revalidation"):
        run_speculative_greedy(
            draft=draft,
            draft_state=draft.state(),
            verifier=verifier,
            verifier_state=verifier.state(),
            exact_verifier=exact,
            exact_state=exact.state(),
            max_new_tokens=2,
            proposal_length=1,
            optimistic_next_block=True,
        )
    with pytest.raises(ValueError, match="bonus tokens"):
        run_speculative_greedy(
            draft=draft,
            draft_state=draft.state(),
            verifier=verifier,
            verifier_state=verifier.state(),
            max_new_tokens=2,
            proposal_length=1,
            bonus_token=True,
            optimistic_next_block=True,
        )


def test_known_next_token_mismatch_fast_path_skips_proposal_and_verification() -> None:
    draft = SequenceBackend([9, 2, 3, 4, 5])
    target = SequenceBackend([1, 2, 3, 4, 5])

    result = run_speculative_greedy(
        draft=draft,
        draft_state=draft.state(),
        verifier=target,
        verifier_state=target.state(),
        max_new_tokens=3,
        proposal_length=2,
        known_next_token_fast_path=True,
        clock=StepClock(),
    )

    assert result.token_ids == (1, 2, 3)
    assert result.known_next_token_fast_path_count == 1
    assert draft.proposal_widths == [2]
    assert target.verify_calls == 1
    assert result.correction_calls == 0
    assert result.accepted_prefix_lengths == (2,)
    assert result.phase_timings_ms["known_next_token_fast_path"] > 0


def test_parallel_fast_path_advances_both_states_and_remains_exact() -> None:
    barrier = Barrier(2)
    draft = FirstAdvanceBarrierBackend([9, 2, 3, 4], barrier)
    target = FirstAdvanceBarrierBackend([1, 2, 3, 4], barrier)

    result = run_speculative_greedy(
        draft=draft,
        draft_state=draft.state(),
        verifier=target,
        verifier_state=target.state(),
        max_new_tokens=3,
        proposal_length=2,
        known_next_token_fast_path=True,
        parallel_state_sync=True,
        clock=StepClock(),
    )

    assert result.token_ids == (1, 2, 3)
    assert draft.advance_calls >= 1
    assert target.advance_calls == 1
    assert result.parallel_state_sync_count == 1


def test_parallel_correction_sync_advances_both_states_and_remains_exact() -> None:
    barrier = Barrier(2)
    draft = CropBarrierBackend([9, 2, 3, 4], barrier)
    target = CropBarrierBackend([1, 2, 3, 4], barrier)

    result = run_speculative_greedy(
        draft=draft,
        draft_state=draft.state(),
        verifier=target,
        verifier_state=target.state(),
        max_new_tokens=3,
        proposal_length=2,
        parallel_state_sync=True,
        clock=StepClock(),
    )

    assert result.token_ids == (1, 2, 3)
    assert draft.crop_calls == target.crop_calls == 1
    assert draft.advance_calls > 2
    assert target.advance_calls == 1
    assert result.parallel_state_sync_count == 1
    assert result.phase_timings_ms["parallel_state_sync"] > 0


def test_hybrid_fast_path_uses_exact_next_token_and_advances_all_states() -> None:
    draft = SequenceBackend([9, 2, 3, 4])
    approximate = SequenceBackend([9, 2, 3, 4])
    exact = SequenceBackend([1, 2, 3, 4])

    result = run_speculative_greedy(
        draft=draft,
        draft_state=draft.state(),
        verifier=approximate,
        verifier_state=approximate.state(),
        exact_verifier=exact,
        exact_state=exact.state(),
        max_new_tokens=3,
        proposal_length=2,
        known_next_token_fast_path=True,
        parallel_state_sync=True,
        clock=StepClock(),
    )

    assert result.token_ids == (1, 2, 3)
    assert result.known_next_token_fast_path_count == 1
    assert draft.advance_calls >= 1
    assert approximate.advance_calls >= 1
    assert exact.advance_calls >= 1
    assert approximate.verify_calls == exact.verify_calls == 1
    assert result.parallel_state_sync_count == 0


def test_bonus_token_is_exact_and_reduces_fully_accepted_blocks() -> None:
    draft = SequenceBackend(list(range(1, 8)))
    target = SequenceBackend(list(range(1, 8)))

    result = run_speculative_greedy(
        draft=draft,
        draft_state=draft.state(),
        verifier=target,
        verifier_state=target.state(),
        max_new_tokens=5,
        proposal_length=2,
        bonus_token=True,
        clock=StepClock(),
    )

    assert result.token_ids == (1, 2, 3, 4, 5)
    assert result.bonus_tokens == 1
    assert draft.proposal_widths == [2, 2]
    assert target.verify_calls == 2
    assert result.all_accepted_calls == 2


def test_approximate_mapped_cache_arm_may_differ_from_native() -> None:
    draft = SequenceBackend([1, 2, 3, 4, 5, 6, 7])
    approximate = SequenceBackend([1, 8, 8, 8, 8, 8, 8])

    result = run_speculative_greedy(
        draft=draft,
        draft_state=draft.state(),
        verifier=approximate,
        verifier_state=approximate.state(),
        max_new_tokens=4,
        proposal_length=3,
        clock=StepClock(),
    )

    assert result.token_ids == (1, 8, 8, 8)
    assert result.token_ids != (1, 2, 3, 4)


def test_hybrid_revalidation_matches_exact_native_despite_bad_mapped_cache() -> None:
    draft = SequenceBackend([1, 2, 9, 4, 5, 6, 7, 8, 9, 10])
    approximate = SequenceBackend([1, 8, 8, 8, 8, 8, 8, 8, 8, 8])
    exact = SequenceBackend([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])

    result = run_speculative_greedy(
        draft=draft,
        draft_state=draft.state(),
        verifier=approximate,
        verifier_state=approximate.state(),
        exact_verifier=exact,
        exact_state=exact.state(),
        max_new_tokens=6,
        proposal_length=4,
        clock=StepClock(),
    )

    assert result.token_ids == (1, 2, 3, 4, 5, 6)
    assert result.approximate_proposed > 0
    assert result.approximate_accepted < result.approximate_proposed
    assert result.draft_accepted <= result.draft_proposed
    assert "mapped_verification" in result.phase_timings_ms
    assert "exact_revalidation" in result.phase_timings_ms
    assert "mapped_state_sync" in result.phase_timings_ms


def test_native_greedy_does_not_advance_after_final_committed_token() -> None:
    target = SequenceBackend([1, 2, 3, 4])

    result = run_native_greedy(
        target=target,
        state=target.state(),
        max_new_tokens=3,
        clock=StepClock(),
    )

    assert result.token_ids == (1, 2, 3)
    assert target.advance_calls == 2
    assert result.draft_acceptance_rate is None
    assert result.verifier_forward_calls == 0
    assert result.committed_tokens_per_verifier_call is None


def test_adaptive_schedule_grows_after_fully_accepted_blocks() -> None:
    draft = SequenceBackend(list(range(1, 12)))
    target = SequenceBackend(list(range(1, 12)))

    result = run_speculative_greedy(
        draft=draft,
        draft_state=draft.state(),
        verifier=target,
        verifier_state=target.state(),
        max_new_tokens=7,
        proposal_length=4,
        proposal_schedule="adaptive",
        minimum_proposal_length=1,
        clock=StepClock(),
    )

    assert result.token_ids == tuple(range(1, 8))
    assert draft.proposal_widths == [1, 2, 4]
    assert result.accepted_prefix_lengths == (1, 2, 4)
    assert result.verifier_forward_calls == 3
    assert result.all_accepted_calls == 3
    assert result.correction_calls == 0
    assert result.proposal_growth_promotions == 2
    assert result.proposal_growth_streak_resets == 2
    assert result.maximum_proposal_growth_full_streak == 1
    assert result.committed_tokens_per_verifier_call == pytest.approx(7 / 3)


def test_growth_full_streak_one_is_exactly_backwards_compatible() -> None:
    implicit_draft = SequenceBackend(list(range(1, 12)))
    implicit_target = SequenceBackend(list(range(1, 12)))
    explicit_draft = SequenceBackend(list(range(1, 12)))
    explicit_target = SequenceBackend(list(range(1, 12)))
    kwargs = {
        "max_new_tokens": 7,
        "proposal_length": 4,
        "proposal_schedule": "adaptive",
        "minimum_proposal_length": 1,
    }

    implicit = run_speculative_greedy(
        draft=implicit_draft,
        draft_state=implicit_draft.state(),
        verifier=implicit_target,
        verifier_state=implicit_target.state(),
        **kwargs,
    )
    explicit = run_speculative_greedy(
        draft=explicit_draft,
        draft_state=explicit_draft.state(),
        verifier=explicit_target,
        verifier_state=explicit_target.state(),
        proposal_growth_full_streak=1,
        **kwargs,
    )

    assert explicit.token_ids == implicit.token_ids
    assert explicit_draft.proposal_widths == implicit_draft.proposal_widths == [1, 2, 4]
    assert explicit.accepted_prefix_lengths == implicit.accepted_prefix_lengths


def test_proposal_growth_full_streak_must_be_positive() -> None:
    draft = SequenceBackend(list(range(1, 5)))
    target = SequenceBackend(list(range(1, 5)))

    with pytest.raises(ValueError, match="growth full streak must be positive"):
        run_speculative_greedy(
            draft=draft,
            draft_state=draft.state(),
            verifier=target,
            verifier_state=target.state(),
            max_new_tokens=2,
            proposal_length=1,
            proposal_growth_full_streak=0,
        )


def test_adaptive_growth_waits_for_consecutive_full_blocks_at_each_width() -> None:
    draft = SequenceBackend(list(range(1, 16)))
    target = SequenceBackend(list(range(1, 16)))

    result = run_speculative_greedy(
        draft=draft,
        draft_state=draft.state(),
        verifier=target,
        verifier_state=target.state(),
        max_new_tokens=10,
        proposal_length=4,
        proposal_schedule="adaptive",
        minimum_proposal_length=1,
        proposal_growth_full_streak=2,
    )

    assert result.token_ids == tuple(range(1, 11))
    assert draft.proposal_widths == [1, 1, 2, 2, 4]
    assert result.accepted_prefix_lengths == (1, 1, 2, 2, 4)
    assert result.proposal_growth_promotions == 2
    assert result.proposal_growth_streak_resets == 2
    assert result.maximum_proposal_growth_full_streak == 2


def test_growth_full_streak_is_inert_for_constant_schedule() -> None:
    draft = SequenceBackend(list(range(1, 9)))
    target = SequenceBackend(list(range(1, 9)))

    result = run_speculative_greedy(
        draft=draft,
        draft_state=draft.state(),
        verifier=target,
        verifier_state=target.state(),
        max_new_tokens=6,
        proposal_length=2,
        proposal_schedule="constant",
        proposal_growth_full_streak=3,
    )

    assert draft.proposal_widths == [2, 2, 2]
    assert result.proposal_growth_promotions == 0
    assert result.proposal_growth_streak_resets == 0
    assert result.maximum_proposal_growth_full_streak == 0


@pytest.mark.parametrize(
    ("draft_sequence", "expected_widths"),
    [
        ([1, 2, 9, 4, 5, 6, 7, 8, 9], [2, 2, 2, 2]),
        ([1, 2, 3, 9, 5, 6, 7, 8, 9], [2, 2, 2, 1]),
    ],
)
def test_partial_and_zero_acceptance_reset_growth_streak(
    draft_sequence: list[int], expected_widths: list[int]
) -> None:
    draft = SequenceBackend(draft_sequence)
    target = SequenceBackend(list(range(1, 10)))

    result = run_speculative_greedy(
        draft=draft,
        draft_state=draft.state(),
        verifier=target,
        verifier_state=target.state(),
        max_new_tokens=7,
        proposal_length=4,
        proposal_schedule="adaptive",
        minimum_proposal_length=2,
        proposal_growth_full_streak=2,
        pending_token_fusion=True,
    )

    assert result.token_ids == tuple(range(1, 8))
    assert draft.proposal_widths == expected_widths
    assert result.pending_correction_fusions == 1
    assert result.proposal_growth_streak_resets >= 1
    assert result.maximum_proposal_growth_full_streak == 2


def test_backoff_growth_streak_restarts_after_width_reduction() -> None:
    draft = SequenceBackend([1, 2, 3, 4, 99, 6, 7, 8, 9, 10, 11, 12, 13, 14])
    target = SequenceBackend(list(range(1, 15)))

    result = run_speculative_greedy(
        draft=draft,
        draft_state=draft.state(),
        verifier=target,
        verifier_state=target.state(),
        max_new_tokens=13,
        proposal_length=4,
        proposal_schedule="backoff",
        minimum_proposal_length=1,
        proposal_growth_full_streak=2,
    )

    assert result.token_ids == tuple(range(1, 14))
    assert draft.proposal_widths == [4, 4, 2, 2, 4]
    assert result.proposal_growth_promotions == 1
    assert result.proposal_growth_streak_resets == 2
    assert result.maximum_proposal_growth_full_streak == 2


def test_growth_streak_is_compatible_with_bonus_and_pending_token_fusion() -> None:
    draft = SequenceBackend(list(range(1, 12)))
    target = SequenceBackend(list(range(1, 12)))

    result = run_speculative_greedy(
        draft=draft,
        draft_state=draft.state(),
        verifier=target,
        verifier_state=target.state(),
        max_new_tokens=7,
        proposal_length=4,
        proposal_schedule="adaptive",
        minimum_proposal_length=1,
        proposal_growth_full_streak=2,
        bonus_token=True,
        pending_token_fusion=True,
    )

    assert result.token_ids == tuple(range(1, 8))
    assert draft.proposal_widths == [1, 1, 2]
    assert target.verify_inputs == [(1,), (2, 3), (4, 5, 6)]
    assert result.bonus_tokens == 3
    assert result.pending_bonus_fusions == 2
    assert result.proposal_growth_promotions == 1
    assert result.maximum_proposal_growth_full_streak == 2


def test_backoff_schedule_starts_wide_then_recovers_after_rejection() -> None:
    draft = SequenceBackend([1, 9, 3, 4, 5, 6, 7, 8])
    target = SequenceBackend(list(range(1, 9)))

    result = run_speculative_greedy(
        draft=draft,
        draft_state=draft.state(),
        verifier=target,
        verifier_state=target.state(),
        max_new_tokens=7,
        proposal_length=4,
        proposal_schedule="backoff",
        minimum_proposal_length=1,
        clock=StepClock(),
    )

    assert result.token_ids == tuple(range(1, 8))
    assert draft.proposal_widths == [4, 2, 3]
    assert result.accepted_prefix_lengths == (1, 2, 3)
    assert result.verifier_forward_calls == 3
    assert result.correction_calls == 1


def test_terminal_block_skips_unobservable_cache_synchronization() -> None:
    draft = SequenceBackend([1, 9, 3, 4, 5, 6])
    target = SequenceBackend([1, 2, 3, 4, 5, 6])

    result = run_speculative_greedy(
        draft=draft,
        draft_state=draft.state(),
        verifier=target,
        verifier_state=target.state(),
        max_new_tokens=2,
        proposal_length=2,
        clock=StepClock(),
    )

    assert result.token_ids == (1, 2)
    assert result.correction_calls == 1
    assert draft.crop_calls == 0
    assert target.crop_calls == 0


def test_with_prefill_preserves_verifier_efficiency_metrics() -> None:
    draft = SequenceBackend(list(range(1, 8)))
    target = SequenceBackend(list(range(1, 8)))
    result = run_speculative_greedy(
        draft=draft,
        draft_state=draft.state(),
        verifier=target,
        verifier_state=target.state(),
        max_new_tokens=4,
        proposal_length=2,
        clock=StepClock(),
    )

    wrapped = _with_prefill(result, {"target_prefill_ms": 3.0}, 0.0)

    assert wrapped.verifier_forward_calls == result.verifier_forward_calls
    assert wrapped.authoritative_verifier_calls == result.authoritative_verifier_calls
    assert (
        wrapped.known_next_token_fast_path_count
        == result.known_next_token_fast_path_count
    )
    assert wrapped.bonus_tokens == result.bonus_tokens
    assert wrapped.accepted_prefix_lengths == result.accepted_prefix_lengths
    assert (
        wrapped.committed_tokens_per_verifier_call
        == result.committed_tokens_per_verifier_call
    )
    assert wrapped.phase_timings_ms["target_prefill_ms"] == 3.0


def test_eos_stops_native_generation() -> None:
    target = SequenceBackend([1, 2, 3, 4])

    result = run_native_greedy(
        target=target,
        state=target.state(),
        max_new_tokens=4,
        eos_token_id=2,
        clock=StepClock(),
    )

    assert result.token_ids == (1, 2)


def test_parse_args_defaults_to_qwen8b_32b_and_split_h100s(tmp_path: Path) -> None:
    args = parse_args(
        [
            "--mapper",
            "mapper.safetensors",
            "--output",
            str(tmp_path / "result.json"),
            "--prompt",
            "hello",
        ]
    )

    assert args.config == DEFAULT_CONFIG
    assert args.draft_device == "cuda:0"
    assert args.target_device == "cuda:1"
    assert args.proposal_length == 4
    assert args.proposal_schedule == "constant"
    assert args.minimum_proposal_length == 1
    assert args.proposal_growth_full_streak == 1
    assert args.known_next_token_fast_path is False
    assert args.bonus_token is False
    assert args.parallel_state_sync is False
    assert args.optimistic_next_block is False
    assert args.pending_token_fusion is False
    assert args.repair_suffix_tokens == 0
    assert args.local_files_only is True
    assert args.arms == list(DEFAULT_ARMS)


def test_parse_args_accepts_selected_arms_and_rejects_unknown_or_empty(
    tmp_path: Path,
) -> None:
    base = [
        "--mapper",
        "mapper.safetensors",
        "--output",
        str(tmp_path / "result.json"),
        "--prompt",
        "hello",
    ]

    args = parse_args(
        [*base, "--arms", "mapped_cache_approximate_speculative"]
    )
    assert args.arms == ["mapped_cache_approximate_speculative"]
    with pytest.raises(SystemExit):
        parse_args([*base, "--arms", "not_an_arm"])
    with pytest.raises(SystemExit):
        parse_args([*base, "--arms"])


@pytest.mark.parametrize(
    ("extra_args", "propagated_key", "expected_value"),
    [
        (
            ["--authoritative-recovery-overlap"],
            "authoritative_recovery_overlap",
            True,
        ),
        (["--pending-token-fusion"], "pending_token_fusion", True),
        (["--proposal-growth-full-streak", "3"], "proposal_growth_full_streak", 3),
    ],
)
def test_run_approximate_arm_alone_skips_other_arm_compute_and_propagates_mode(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    extra_args: list[str],
    propagated_key: str,
    expected_value: object,
) -> None:
    mapper_path = tmp_path / "mapper.safetensors"
    mapper_path.write_bytes(b"mapper")
    config_path = tmp_path / "config.yaml"
    config_path.write_text("source: test\n")
    prompts_path = tmp_path / "prompts.txt"
    prompts_path.write_text("hello\n")
    args = parse_args(
        [
            "--config",
            str(config_path),
            "--draft-device",
            "cpu:0",
            "--target-device",
            "cpu:1",
            "--mapper",
            str(mapper_path),
            "--output",
            str(tmp_path / "result.json"),
            "--prompts-file",
            str(prompts_path),
            "--arms",
            "mapped_cache_approximate_speculative",
            *extra_args,
        ]
    )
    draft_spec = SimpleNamespace(model_id="draft", revision="draft-revision")
    target_spec = SimpleNamespace(model_id="target", revision="target-revision")
    config = SimpleNamespace(source=draft_spec, target=target_spec)

    class FakeModel:
        def eval(self) -> FakeModel:
            return self

        def requires_grad_(self, enabled: bool) -> FakeModel:
            assert enabled is False
            return self

    class FakeTokenizer:
        eos_token_id = 0

        def decode(self, token_ids: tuple[int, ...], **_: object) -> str:
            return "decoded"

    class NoPrefillBackend:
        def __init__(self, model: FakeModel, **_: object) -> None:
            self.model = model

        def prefill(self, _token_ids: object) -> DecodeState:
            raise AssertionError("an unselected arm performed a native prefill")

    draft_bundle = SimpleNamespace(
        model=FakeModel(), tokenizer=FakeTokenizer(), spec=draft_spec
    )
    target_bundle = SimpleNamespace(
        model=FakeModel(), tokenizer=FakeTokenizer(), spec=target_spec
    )
    bundles = iter((draft_bundle, target_bundle))
    mapped_calls = 0
    speculative_calls = 0
    speculative_kwargs: list[dict[str, object]] = []

    def fake_mapped_states(**_: object) -> tuple[DecodeState, DecodeState, dict[str, float]]:
        nonlocal mapped_calls
        mapped_calls += 1
        return DecodeState([], 1, 2), DecodeState([], 1, 2), {"map_ms": 1.0}

    def fake_speculative(**kwargs: object) -> GenerationResult:
        nonlocal speculative_calls
        speculative_calls += 1
        speculative_kwargs.append(kwargs)
        return GenerationResult(
            token_ids=(7,),
            ttft_ms=1.0,
            total_latency_ms=2.0,
            committed_tokens_per_second=500.0,
            draft_proposed=1,
            draft_accepted=1,
            draft_acceptance_rate=1.0,
            approximate_proposed=1,
            approximate_accepted=1,
            approximate_acceptance_rate=1.0,
        )

    monkeypatch.setattr(benchmark, "load_config", lambda _: config)
    monkeypatch.setattr(benchmark, "load_pinned_checkpoint", lambda *_, **__: next(bundles))
    monkeypatch.setattr(benchmark, "load_mapper_artifact", lambda *_, **__: object())
    monkeypatch.setattr(benchmark, "HfGreedyBackend", NoPrefillBackend)
    monkeypatch.setattr(benchmark, "QwenRotaryAdapter", lambda _: object())
    monkeypatch.setattr(benchmark, "_source_cache_rope_for_device", lambda **_: object())
    monkeypatch.setattr(benchmark, "_tokenize", lambda *_, **__: torch.tensor([[1, 2]]))
    monkeypatch.setattr(benchmark, "_mapped_states", fake_mapped_states)
    monkeypatch.setattr(benchmark, "run_speculative_greedy", fake_speculative)
    monkeypatch.setenv("JCODE_CODE_REVISION", "test-revision")

    payload = benchmark.run(args)

    assert mapped_calls == 2  # one warmup and one recorded repetition
    assert speculative_calls == 2
    assert all(
        call[propagated_key] == expected_value for call in speculative_kwargs
    )
    assert payload[propagated_key] == expected_value
    assert payload["arms"] == ["mapped_cache_approximate_speculative"]
    assert [row["arm"] for row in payload["results"]] == [
        "mapped_cache_approximate_speculative"
    ]
    assert payload["results"][0]["output_equal_native"] is None
    assert payload["results"][0]["proposal_growth_promotions"] == 0
    assert payload["results"][0]["proposal_growth_streak_resets"] == 0
    assert payload["results"][0]["maximum_proposal_growth_full_streak"] == 0
    assert payload["config_sha256"] == hashlib.sha256(config_path.read_bytes()).hexdigest()
    assert payload["prompts_file_sha256"] == hashlib.sha256(
        prompts_path.read_bytes()
    ).hexdigest()
    assert payload["benchmark_source_sha256"] == benchmark.sha256_file(
        Path(benchmark.__file__)
    )
    assert payload["code_revision"] == "test-revision"
    assert payload["warmups"] == 1
    assert payload["environment"]["devices"] == {
        "draft": {"configured_device": "cpu:0", "type": "cpu", "available": True},
        "target": {"configured_device": "cpu:1", "type": "cpu", "available": True},
    }


def test_device_identity_cuda_is_safe_when_cuda_is_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    assert benchmark._device_identity(torch, "cuda:7") == {
        "configured_device": "cuda:7",
        "type": "cuda",
        "available": False,
    }


def test_parse_args_rejects_nonpositive_proposal_length(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        parse_args(
            [
                "--mapper",
                "mapper.safetensors",
                "--output",
                str(tmp_path / "result.json"),
                "--prompt",
                "hello",
                "--proposal-length",
                "0",
            ]
        )


@pytest.mark.parametrize("value", ["0", "-1"])
def test_parse_args_rejects_nonpositive_proposal_growth_streak(
    tmp_path: Path, value: str
) -> None:
    with pytest.raises(SystemExit):
        parse_args(
            [
                "--mapper",
                "mapper.safetensors",
                "--output",
                str(tmp_path / "result.json"),
                "--prompt",
                "hello",
                "--proposal-growth-full-streak",
                value,
            ]
        )


def test_parse_args_enables_optimistic_pipeline_and_rejects_incompatible_modes(
    tmp_path: Path,
) -> None:
    base = [
        "--mapper",
        "mapper.safetensors",
        "--output",
        str(tmp_path / "result.json"),
        "--prompt",
        "hello",
        "--optimistic-next-block",
    ]

    assert parse_args(base).optimistic_next_block is True
    with pytest.raises(SystemExit):
        parse_args([*base, "--bonus-token"])
    with pytest.raises(SystemExit):
        parse_args([*base, "--target-device", "cuda:0"])


def test_parse_args_enables_pending_fusion_and_rejects_incompatible_modes(
    tmp_path: Path,
) -> None:
    base = [
        "--mapper",
        "mapper.safetensors",
        "--output",
        str(tmp_path / "result.json"),
        "--prompt",
        "hello",
        "--arms",
        "mapped_cache_approximate_speculative",
        "--pending-token-fusion",
    ]

    assert parse_args(base).pending_token_fusion is True
    with pytest.raises(SystemExit):
        parse_args([*base, "--optimistic-next-block"])
    with pytest.raises(SystemExit):
        parse_args([*base, "--authoritative-recovery-overlap"])
    with pytest.raises(SystemExit):
        parse_args([*base, "--parallel-state-sync"])
    with pytest.raises(SystemExit):
        parse_args(
            [
                *base,
                "--arms",
                "mapped_cache_approximate_speculative",
                "hybrid_exact_revalidation",
            ]
        )


def test_parse_args_rejects_minimum_above_maximum_proposal_length(
    tmp_path: Path,
) -> None:
    with pytest.raises(SystemExit):
        parse_args(
            [
                "--mapper",
                "mapper.safetensors",
                "--output",
                str(tmp_path / "result.json"),
                "--prompt",
                "hello",
                "--proposal-length",
                "4",
                "--minimum-proposal-length",
                "5",
            ]
        )


def test_parse_args_rejects_negative_repair_suffix(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        parse_args(
            [
                "--mapper",
                "mapper.safetensors",
                "--output",
                str(tmp_path / "result.json"),
                "--prompt",
                "hello",
                "--repair-suffix-tokens",
                "-1",
            ]
        )


def test_parse_args_requires_calibration_for_calibrated_mapping(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        parse_args(
            [
                "--mapper",
                "mapper.safetensors",
                "--output",
                str(tmp_path / "result.json"),
                "--prompt",
                "hello",
                "--mapping-mode",
                "calibrated",
            ]
        )


def test_load_prompts_combines_inline_file_and_prefix(tmp_path: Path) -> None:
    prompts = tmp_path / "prompts.txt"
    prompts.write_text("file one\n\nfile two\n")
    args = argparse.Namespace(prompt=["inline"], prompts_file=prompts, prefix="P: ")

    assert _load_prompts(args) == ["P: inline", "P: file one", "P: file two"]
