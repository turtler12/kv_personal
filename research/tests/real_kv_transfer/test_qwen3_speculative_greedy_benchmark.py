from __future__ import annotations

import argparse
from pathlib import Path

import pytest

from router.research.real_kv_transfer.qwen3_speculative_greedy_benchmark import (
    DEFAULT_CONFIG,
    DecodeState,
    ProposalBatch,
    VerificationBatch,
    _load_prompts,
    _synchronize_backend,
    greedy_accept,
    parse_args,
    run_native_greedy,
    run_speculative_greedy,
)


class SequenceBackend:
    """Mutable-cache fake whose greedy sequence is fixed by absolute position."""

    def __init__(self, sequence: list[int]) -> None:
        self.sequence = sequence
        self.advance_calls = 0
        self.verify_calls = 0

    def state(self, length: int = 0) -> DecodeState:
        return DecodeState(cache=list(range(length)), next_token=self.sequence[length], length=length)

    def propose(self, state: DecodeState, count: int) -> ProposalBatch:
        current = state
        tokens: list[int] = []
        for _ in range(count):
            tokens.append(current.next_token)
            current = self.advance(current, current.next_token)
        return ProposalBatch(tuple(tokens), current)

    def verify(self, state: DecodeState, tokens: list[int] | tuple[int, ...]) -> VerificationBatch:
        self.verify_calls += 1
        predictions = tuple(self.sequence[state.length + offset] for offset in range(len(tokens)))
        cache = list(state.cache) + [int(token) for token in tokens]
        length = state.length + len(tokens)
        return VerificationBatch(predictions, DecodeState(cache, self.sequence[length], length))

    def advance(self, state: DecodeState, token: int) -> DecodeState:
        self.advance_calls += 1
        length = state.length + 1
        return DecodeState(list(state.cache) + [int(token)], self.sequence[length], length)

    def crop(self, state: DecodeState, length: int) -> DecodeState:
        return DecodeState(list(state.cache)[:length], self.sequence[length], length)


class StepClock:
    def __init__(self, step: float = 0.001) -> None:
        self.value = 0.0
        self.step = step

    def __call__(self) -> float:
        current = self.value
        self.value += self.step
        return current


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
        ["--mapper", "mapper.safetensors", "--output", str(tmp_path / "result.json"), "--prompt", "hello"]
    )

    assert args.config == DEFAULT_CONFIG
    assert args.draft_device == "cuda:0"
    assert args.target_device == "cuda:1"
    assert args.proposal_length == 4
    assert args.repair_suffix_tokens == 0
    assert args.local_files_only is True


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


def test_load_prompts_combines_inline_file_and_prefix(tmp_path: Path) -> None:
    prompts = tmp_path / "prompts.txt"
    prompts.write_text("file one\n\nfile two\n")
    args = argparse.Namespace(prompt=["inline"], prompts_file=prompts, prefix="P: ")

    assert _load_prompts(args) == ["P: inline", "P: file one", "P: file two"]
