from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parents[1] / "benchmark_qwen3_8b_dflash_32b_hierarchical.py"
SPEC = importlib.util.spec_from_file_location(
    "benchmark_qwen3_8b_dflash_32b_hierarchical", SCRIPT
)
assert SPEC and SPEC.loader
benchmark = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = benchmark
SPEC.loader.exec_module(benchmark)

DecodeState = benchmark.DecodeState
VerificationBatch = benchmark.VerificationBatch


class SequenceBackend:
    """Mutable-cache CPU fake with predictions fixed by absolute position."""

    def __init__(self, sequence: list[int]) -> None:
        self.sequence = sequence
        self.crop_history: list[tuple[int, int]] = []
        self.verify_inputs: list[tuple[int, ...]] = []

    def state(self, length: int) -> DecodeState:
        return DecodeState(list(range(length)), self.sequence[length], length)

    def verify(self, state: DecodeState, tokens: tuple[int, ...]) -> VerificationBatch:
        self.verify_inputs.append(tuple(tokens))
        predictions = tuple(
            self.sequence[state.length + offset] for offset in range(len(tokens))
        )
        state.cache.extend(tokens)
        length = state.length + len(tokens)
        return VerificationBatch(
            predictions=predictions,
            state=DecodeState(state.cache, self.sequence[length], length),
        )

    def crop(self, state: DecodeState, length: int) -> DecodeState:
        self.crop_history.append((len(state.cache), length))
        del state.cache[length:]
        return DecodeState(state.cache, self.sequence[length], length)

    def advance(self, state: DecodeState, token: int) -> DecodeState:
        state.cache.append(token)
        length = state.length + 1
        return DecodeState(state.cache, self.sequence[length], length)


class WidthSensitiveTarget(SequenceBackend):
    """Mimic a close-logit SDPA argmax that changes with verifier width."""

    def verify(self, state: DecodeState, tokens: tuple[int, ...]) -> VerificationBatch:
        verification = super().verify(state, tokens)
        if len(tokens) == 3 and state.length == 4:
            predictions = list(verification.predictions)
            predictions[1] = 999
            verification.predictions = tuple(predictions)
        return verification


class LogitTarget(SequenceBackend):
    def __init__(self, sequence: list[int], correction_logits: list[float]) -> None:
        super().__init__(sequence)
        self.correction_logits = correction_logits

    def verify(self, state: DecodeState, tokens: tuple[int, ...]) -> VerificationBatch:
        verification = super().verify(state, tokens)
        verification.prediction_logits = tuple(
            self.correction_logits for _ in verification.predictions
        )
        return verification


class CascadeWidthSensitiveTarget(SequenceBackend):
    """Change a native-route batched boundary that singleton replay canonicalizes."""

    def verify(self, state: DecodeState, tokens: tuple[int, ...]) -> VerificationBatch:
        verification = super().verify(state, tokens)
        if len(tokens) == 3 and state.length == 3:
            predictions = list(verification.predictions)
            predictions[1] = 999
            verification.predictions = tuple(predictions)
        return verification


class ContextSequenceBackend(SequenceBackend):
    def verify_context(
        self, state: DecodeState, tokens: tuple[int, ...]
    ) -> benchmark.ContextBlock:
        verification = self.verify(state, tokens)
        # One CPU-only stand-in feature per consumed token.
        return benchmark.ContextBlock(verification, list(tokens))


class ScriptedDFlash:
    def __init__(self, proposals: list[tuple[int, ...]]) -> None:
        self.proposals = list(proposals)
        self.propose_context_lengths: list[int] = []
        self.crop_history: list[tuple[int, int]] = []

    def propose(
        self,
        state: benchmark.DFlashState,
        context_hidden: list[int],
        anchor: int,
        count: int,
    ) -> benchmark.DFlashProposal:
        self.propose_context_lengths.append(len(context_hidden))
        tokens = self.proposals.pop(0)
        assert len(tokens) == count
        # Match the official cache shape: pending context followed by anchor/noise.
        state.cache.extend(context_hidden)
        state.cache.extend([anchor] + [-1] * count)
        return benchmark.DFlashProposal(
            tokens, benchmark.DFlashState(state.cache, len(state.cache))
        )

    def crop(
        self, state: benchmark.DFlashState, length: int
    ) -> benchmark.DFlashState:
        self.crop_history.append((len(state.cache), length))
        del state.cache[length:]
        return benchmark.DFlashState(state.cache, length)


class TickClock:
    def __init__(self) -> None:
        self.value = 0.0

    def __call__(self) -> float:
        self.value += 0.001
        return self.value


def test_step_plan_reuses_exact_acceptance_and_excludes_pending_anchor() -> None:
    corrected = benchmark.plan_greedy_step(
        [10, 99, 98], [10, 20, 30], bonus_token=40
    )
    assert corrected == benchmark.StepPlan(
        accepted_candidates=1,
        accepted_dflash=0,
        consumed_candidates=1,
        new_tokens=(20,),
        all_accepted=False,
        correction=20,
    )

    full = benchmark.plan_greedy_step([20, 30], [20, 30], bonus_token=40)
    assert full == benchmark.StepPlan(
        accepted_candidates=2,
        accepted_dflash=1,
        consumed_candidates=2,
        new_tokens=(30, 40),
        all_accepted=True,
        correction=None,
    )

    with pytest.raises(RuntimeError, match="anchor mismatch"):
        benchmark.plan_greedy_step([10, 20], [11, 20], bonus_token=30)


def test_target_correction_crops_8b_and_dflash_then_resynchronizes() -> None:
    # Absolute target tokens after a two-token prompt are 10, 20, 30, 40.
    target = SequenceBackend([0, 0, 10, 20, 30, 40, 50])
    context = ContextSequenceBackend([0, 0, 70, 71, 72, 73, 74])
    dflash = ScriptedDFlash([(99, 98), (30,)])

    result = benchmark.run_hierarchical_greedy(
        context=context,
        context_state=context.state(2),
        initial_context_hidden=[100, 101],
        dflash=dflash,
        dflash_state=benchmark.DFlashState([], 0),
        target=target,
        target_state=target.state(2),
        max_new_tokens=4,
        block_size=3,
        parallel_verifiers=False,
    )

    assert result.token_ids == (10, 20, 30, 40)
    assert result.dflash_proposed == 3
    assert result.dflash_accepted == 1
    assert result.correction_calls == 1
    assert result.all_accepted_calls == 1
    assert target.crop_history == [(5, 2)]
    assert context.crop_history == [(5, 3)]
    # Each DFlash block discards every noisy query position.  The second block
    # first incorporates only the single native-8B hidden state accepted before
    # the prior correction.
    assert dflash.crop_history == [(5, 2), (5, 3)]
    assert dflash.propose_context_lengths == [2, 1]

    first, second = result.steps
    assert first["correction_token_id"] == 20
    assert first["accepted_dflash"] == 0
    assert first["cache_lengths"] == {
        "transient_dflash": 5,
        "transient_native_8b": 5,
        "transient_target_32b": 5,
        "synchronized_dflash": 2,
        "pending_8b_context": 1,
        "synchronized_native_8b": 3,
        "synchronized_target_32b": 3,
    }
    assert second["all_accepted"] is True
    assert second["new_token_ids"] == [30, 40]
    assert result.to_dict()["acceptance"]["chosen_block_sizes"] == [3, 2]
    assert result.correction_replay_calls == 1
    assert first["correction_replayed"] is True
    assert first["correction_margin"] is None


@pytest.mark.parametrize(
    ("policy", "logits", "threshold", "expected_replay", "expected_margin"),
    [
        ("always", [4.0, 1.0], 0.1, True, 3.0),
        ("never", [4.0, 3.95], 0.1, False, pytest.approx(0.05)),
        ("near_tie", [4.0, 3.95], 0.1, True, pytest.approx(0.05)),
        ("near_tie", [4.0, 3.0], 0.1, False, 1.0),
        ("near_tie", None, 0.1, True, None),
    ],
)
def test_correction_replay_decisions(
    policy: str,
    logits: list[float] | None,
    threshold: float,
    expected_replay: bool,
    expected_margin: float | None,
) -> None:
    replay, margin = benchmark.correction_replay_decision(policy, logits, threshold)
    assert replay is expected_replay
    assert margin == expected_margin


def test_never_policy_uses_batched_prediction_without_target_replay() -> None:
    target = WidthSensitiveTarget([0, 10, 20, 30, 40, 50, 60, 70])
    context = ContextSequenceBackend([0, 70, 71, 72, 73, 74, 75, 76])
    result = benchmark.run_hierarchical_greedy(
        context=context,
        context_state=context.state(4),
        initial_context_hidden=[100],
        dflash=ScriptedDFlash([(88, 87)]),
        dflash_state=benchmark.DFlashState([0, 1, 2], 3),
        target=target,
        target_state=target.state(4),
        max_new_tokens=4,
        block_size=3,
        correction_replay_policy="never",
        stop_token_ids=[999],
    )

    assert result.token_ids == (40, 999)
    assert result.correction_replay_calls == 0
    assert result.target_forward_calls == 1
    assert target.crop_history == [(7, 5)]
    assert result.steps[0]["correction_replayed"] is False


@pytest.mark.parametrize(("logits", "expected"), [([4.0, 3.95], True), ([4.0, 3.0], False)])
def test_near_tie_policy_controls_state_replay(logits: list[float], expected: bool) -> None:
    target = LogitTarget([0, 10, 20, 30, 40], logits)
    context = ContextSequenceBackend([0, 70, 71, 72, 73])
    result = benchmark.run_hierarchical_greedy(
        context=context,
        context_state=context.state(1),
        initial_context_hidden=[100],
        dflash=ScriptedDFlash([(99,)]),
        dflash_state=benchmark.DFlashState([], 0),
        target=target,
        target_state=target.state(1),
        max_new_tokens=3,
        block_size=2,
        correction_replay_policy="near_tie",
        correction_replay_margin=0.1,
        stop_token_ids=[20],
    )
    assert result.steps[0]["correction_replayed"] is expected
    assert result.correction_replay_calls == int(expected)


def test_adaptive_policy_uses_acceptance_and_verifier_cost_for_backoff() -> None:
    common = {
        "current_block_size": 16,
        "maximum_block_size": 16,
        "minimum_block_size": 2,
        "proposed_dflash": 15,
        "verifier_cost_ratio": 1.0,
    }
    assert benchmark.next_adaptive_block_size(
        **common,
        accepted_dflash=3,
        verifier_ms=12.0,
        proposer_ms=4.0,
    ) == 5
    assert benchmark.next_adaptive_block_size(
        **common,
        accepted_dflash=0,
        verifier_ms=2.0,
        proposer_ms=4.0,
    ) == 8
    assert benchmark.next_adaptive_block_size(
        current_block_size=5,
        maximum_block_size=16,
        minimum_block_size=2,
        accepted_dflash=4,
        proposed_dflash=4,
        verifier_ms=12.0,
        proposer_ms=4.0,
        verifier_cost_ratio=1.0,
    ) == 6


def test_adaptive_decode_backs_off_after_zero_acceptance_and_records_widths() -> None:
    target = SequenceBackend([0, 10, 20, 30, 40, 50])
    context = ContextSequenceBackend([0, 70, 71, 72, 73, 74])
    dflash = ScriptedDFlash([(99, 98, 97), (30,)])

    result = benchmark.run_hierarchical_greedy(
        context=context,
        context_state=context.state(1),
        initial_context_hidden=[100],
        dflash=dflash,
        dflash_state=benchmark.DFlashState([], 0),
        target=target,
        target_state=target.state(1),
        max_new_tokens=5,
        block_size=4,
        block_size_policy="adaptive",
        clock=TickClock(),
    )

    assert result.token_ids == (10, 20, 30, 40, 50)
    assert [step["chosen_block_size"] for step in result.steps] == [4, 2, 1]
    assert [
        step["policy_block_size"]
        for step in result.steps
        if step["kind"] == "dflash_block"
    ] == [4, 2]
    assert result.to_dict()["acceptance"]["chosen_block_sizes"] == [4, 2]
    assert result.to_dict()["acceptance"]["chosen_block_size_histogram"] == {
        "2": 1,
        "4": 1,
    }


def test_adaptive_width_change_replays_rejected_boundary_before_emitting() -> None:
    target = WidthSensitiveTarget([0, 10, 20, 30, 40, 50, 60, 70])
    context = ContextSequenceBackend([0, 80, 81, 82, 83, 84, 85, 86])
    dflash = ScriptedDFlash([(99, 98), (30,), (88, 87)])

    result = benchmark.run_hierarchical_greedy(
        context=context,
        context_state=context.state(1),
        initial_context_hidden=[100],
        dflash=dflash,
        dflash_state=benchmark.DFlashState([], 0),
        target=target,
        target_state=target.state(1),
        max_new_tokens=7,
        block_size=3,
        block_size_policy="adaptive",
        stop_token_ids=[50],
        clock=TickClock(),
    )

    # The width-three batch reports 999 after anchor 40. Native one-token replay
    # reports 50, which must be both emitted and recorded as the correction.
    assert result.token_ids == (10, 20, 30, 40, 50)
    assert [step["policy_block_size"] for step in result.steps] == [3, 2, 3]
    assert result.steps[-1]["target_prediction_ids"][:2] == [40, 999]
    assert result.steps[-1]["correction_token_id"] == 50
    assert result.target_forward_calls == 5


def test_repeated_corrections_and_authoritative_tail_remain_exact() -> None:
    target = SequenceBackend([0, 10, 20, 30, 40, 50])
    context = ContextSequenceBackend([0, 91, 92, 93, 94, 95])
    dflash = ScriptedDFlash([(99, 98), (88,)])

    result = benchmark.run_hierarchical_greedy(
        context=context,
        context_state=context.state(1),
        initial_context_hidden=[100],
        dflash=dflash,
        dflash_state=benchmark.DFlashState([], 0),
        target=target,
        target_state=target.state(1),
        max_new_tokens=4,
        block_size=3,
    )

    assert result.token_ids == (10, 20, 30, 40)
    assert result.correction_calls == 2
    assert [step["kind"] for step in result.steps] == [
        "dflash_block",
        "dflash_block",
        "authoritative_tail",
    ]
    assert [
        step["policy_block_size"]
        for step in result.steps
        if step["kind"] == "dflash_block"
    ] == [3, 3]
    assert target.crop_history == [(4, 1), (4, 2)]
    assert context.crop_history == [(4, 2), (4, 3)]
    assert dflash.crop_history == [(4, 1), (4, 2)]


def test_stop_token_and_max_one_need_no_speculative_forward() -> None:
    target = SequenceBackend([0, 10, 20])
    context = ContextSequenceBackend([0, 70, 71])
    dflash = ScriptedDFlash([])
    result = benchmark.run_hierarchical_greedy(
        context=context,
        context_state=context.state(1),
        initial_context_hidden=[100],
        dflash=dflash,
        dflash_state=benchmark.DFlashState([], 0),
        target=target,
        target_state=target.state(1),
        max_new_tokens=1,
        block_size=2,
        stop_token_ids=[10],
    )
    assert result.token_ids == (10,)
    assert result.steps == []
    assert result.target_forward_calls == 0


def test_wide_or_native_switches_after_two_weak_probes_and_reuses_context_cache() -> None:
    target = SequenceBackend([0] + list(range(10, 1010, 10)))
    context = ContextSequenceBackend([0] + list(range(10, 1010, 10)))
    dflash = ScriptedDFlash([(99,) * 15, (98,) * 15])

    result = benchmark.run_hierarchical_greedy(
        context=context,
        context_state=context.state(1),
        initial_context_hidden=[100],
        dflash=dflash,
        dflash_state=benchmark.DFlashState([], 0),
        target=target,
        target_state=target.state(1),
        max_new_tokens=40,
        block_size=16,
        cascade_policy="wide_or_native",
        stop_token_ids=[60],
    )

    assert result.token_ids == (10, 20, 30, 40, 50, 60)
    assert [step["kind"] for step in result.steps] == [
        "dflash_block",
        "dflash_block",
        "native_8b_sequential",
    ]
    assert result.final_route == "native_8b_k2"
    assert result.cascade_transition_step == 1
    assert result.cascade_probe_accepted_dflash == 0
    assert (result.native_8b_proposed, result.native_8b_accepted) == (2, 2)
    assert context.verify_inputs[-3:] == [(30,), (40,), (50,)]
    assert target.verify_inputs[-1] == (30, 40, 50)
    # DFlash is cropped after each probe and is never touched after retirement.
    assert len(dflash.crop_history) == 2
    assert len(dflash.proposals) == 0
    routing = result.to_dict()["routing"]
    assert routing["final_route"] == "native_8b_k2"
    assert routing["probe_blocks_completed"] == 2


def test_wide_or_native_custom_k4_fallback_preserves_state_and_correctness() -> None:
    target = SequenceBackend([0] + list(range(10, 1010, 10)))
    context = ContextSequenceBackend([0] + list(range(10, 1010, 10)))
    dflash = ScriptedDFlash([(99,) * 15, (98,) * 15])

    result = benchmark.run_hierarchical_greedy(
        context=context,
        context_state=context.state(1),
        initial_context_hidden=[100],
        dflash=dflash,
        dflash_state=benchmark.DFlashState([], 0),
        target=target,
        target_state=target.state(1),
        max_new_tokens=40,
        block_size=16,
        cascade_policy="wide_or_native",
        cascade_native_proposal_length=4,
        stop_token_ids=[80],
    )

    assert result.token_ids == tuple(range(10, 90, 10))
    assert result.final_route == "native_8b_k4"
    assert (result.native_8b_proposed, result.native_8b_accepted) == (4, 4)
    native_step = result.steps[-1]
    assert native_step["candidate_ids"] == [30, 40, 50, 60, 70]
    assert native_step["cache_lengths"]["synchronized_native_8b"] == 8
    assert native_step["cache_lengths"]["synchronized_target_32b"] == 8
    assert result.to_dict()["routing"]["native_proposal_length"] == 4
    assert len(dflash.crop_history) == 2


@pytest.mark.parametrize("proposal_length", [0, -1, 1.5])
def test_native_fallback_rejects_non_positive_integer_length(
    proposal_length: object,
) -> None:
    target = SequenceBackend([0, 10])
    context = ContextSequenceBackend([0, 10])
    with pytest.raises(ValueError, match="native proposal length must be a positive integer"):
        benchmark.run_hierarchical_greedy(
            context=context,
            context_state=context.state(1),
            initial_context_hidden=[100],
            dflash=ScriptedDFlash([]),
            dflash_state=benchmark.DFlashState([], 0),
            target=target,
            target_state=target.state(1),
            max_new_tokens=2,
            block_size=16,
            cascade_policy="wide_or_native",
            cascade_native_proposal_length=proposal_length,
        )


def test_wide_or_native_keeps_b16_at_threshold_without_native_calls() -> None:
    target = SequenceBackend([0] + list(range(10, 1010, 10)))
    context = ContextSequenceBackend([0] + list(range(70, 1070, 10)))
    dflash = ScriptedDFlash(
        [
            (20, 30, 40) + (99,) * 12,
            (60, 70, 80) + (98,) * 12,
            (100,) + (97,) * 14,
        ]
    )

    result = benchmark.run_hierarchical_greedy(
        context=context,
        context_state=context.state(1),
        initial_context_hidden=[100],
        dflash=dflash,
        dflash_state=benchmark.DFlashState([], 0),
        target=target,
        target_state=target.state(1),
        max_new_tokens=40,
        block_size=16,
        cascade_policy="wide_or_native",
        stop_token_ids=[100],
    )

    assert result.token_ids == tuple(range(10, 110, 10))
    assert result.cascade_probe_accepted_dflash == 6
    assert result.final_route == "wide_dflash"
    assert result.native_8b_proposed == 0
    assert [step["kind"] for step in result.steps] == ["dflash_block"] * 3
    assert result.steps[1]["route_after"] == "wide_dflash"


def test_wide_or_native_uses_custom_probe_count_and_threshold() -> None:
    target = SequenceBackend([0] + list(range(10, 1010, 10)))
    context = ContextSequenceBackend([0] + list(range(70, 1070, 10)))
    dflash = ScriptedDFlash(
        [tuple(range(start, start + 20, 10)) + (999,) * 13 for start in range(20, 170, 30)]
    )

    result = benchmark.run_hierarchical_greedy(
        context=context,
        context_state=context.state(1),
        initial_context_hidden=[100],
        dflash=dflash,
        dflash_state=benchmark.DFlashState([], 0),
        target=target,
        target_state=target.state(1),
        max_new_tokens=40,
        block_size=16,
        cascade_policy="wide_or_native",
        cascade_probe_blocks=5,
        cascade_accepted_dflash_threshold=10,
        stop_token_ids=[160],
    )

    assert result.final_route == "wide_dflash"
    assert result.cascade_transition_step == 4
    assert result.cascade_probe_accepted_dflash == 10
    routing = result.to_dict()["routing"]
    assert routing["probe_blocks_required"] == 5
    assert routing["accepted_dflash_threshold"] == 10


@pytest.mark.parametrize(
    ("policy", "stop_token", "expected_tokens", "expected_replays"),
    [
        ("always", 40, (10, 20, 30, 40), 3),
        ("never", 999, (10, 20, 30, 999), 0),
    ],
)
def test_native_fallback_uses_configured_canonical_correction_replay(
    policy: str,
    stop_token: int,
    expected_tokens: tuple[int, ...],
    expected_replays: int,
) -> None:
    target = CascadeWidthSensitiveTarget([0] + list(range(10, 1010, 10)))
    context = ContextSequenceBackend([0] + list(range(10, 1010, 10)))
    result = benchmark.run_hierarchical_greedy(
        context=context,
        context_state=context.state(1),
        initial_context_hidden=[100],
        dflash=ScriptedDFlash([(99,) * 15, (98,) * 15]),
        dflash_state=benchmark.DFlashState([], 0),
        target=target,
        target_state=target.state(1),
        max_new_tokens=40,
        block_size=16,
        cascade_policy="wide_or_native",
        correction_replay_policy=policy,
        stop_token_ids=[stop_token],
    )

    assert result.token_ids == expected_tokens
    native_step = result.steps[-1]
    assert native_step["kind"] == "native_8b_sequential"
    assert native_step["target_prediction_ids"][:2] == [30, 999]
    assert native_step["correction_token_id"] == stop_token
    assert native_step["correction_replayed"] is (policy == "always")
    assert result.correction_replay_calls == expected_replays


def test_cli_pins_public_models_and_comparison_is_json_ready(tmp_path: Path) -> None:
    args = benchmark.build_parser().parse_args(["--output", str(tmp_path / "out.json")])
    assert (args.context_model, args.context_revision) == (
        "Qwen/Qwen3-8B",
        "b968826d9c46dd6066d109eabc6255188de91218",
    )
    assert (args.draft_model, args.draft_revision) == (
        "z-lab/Qwen3-8B-DFlash-b16",
        "9b41424b7109f9c5413454f481b09a82b85333f4",
    )
    assert (args.target_model, args.target_revision) == (
        "Qwen/Qwen3-32B",
        "9216db5781bf21249d130ec9da846c4624c16137",
    )
    assert (args.block_size, args.block_size_policy) == (16, "fixed")
    assert args.cascade_policy == "off"
    assert (
        args.cascade_probe_blocks,
        args.cascade_accepted_dflash_threshold,
        args.cascade_native_proposal_length,
    ) == (2, 6, 2)
    assert (args.correction_replay_policy, args.correction_replay_margin) == (
        "always",
        0.1,
    )
    assert (args.adaptive_min_block_size, args.adaptive_verifier_cost_ratio) == (
        2,
        1.0,
    )
    benchmark.validate_args(args)
    assert benchmark.compare_token_ids([1, 2, 4], [1, 2, 3]) == {
        "exact_match": False,
        "common_prefix_tokens": 2,
        "candidate_tokens": 3,
        "native_tokens": 3,
        "first_mismatch_index": 2,
    }
    assert benchmark.requires_quantized_device_map("Qwen/Qwen3-32B-AWQ") is True
    assert benchmark.requires_quantized_device_map("Qwen/Qwen3-32B-FP8") is True
    assert benchmark.requires_quantized_device_map("Qwen/Qwen3-32B") is False


def test_cli_accepts_adaptive_policy_and_rejects_invalid_minimum(tmp_path: Path) -> None:
    parser = benchmark.build_parser()
    args = parser.parse_args(
        [
            "--output",
            str(tmp_path / "out.json"),
            "--block-size-policy",
            "adaptive",
            "--adaptive-min-block-size",
            "4",
            "--adaptive-verifier-cost-ratio",
            "1.5",
        ]
    )
    benchmark.validate_args(args)
    assert (args.block_size_policy, args.adaptive_min_block_size) == ("adaptive", 4)
    assert args.adaptive_verifier_cost_ratio == 1.5

    invalid = parser.parse_args(
        [
            "--output",
            str(tmp_path / "invalid.json"),
            "--block-size",
            "3",
            "--adaptive-min-block-size",
            "4",
        ]
    )
    with pytest.raises(ValueError, match="adaptive minimum block size"):
        benchmark.validate_args(invalid)

    replay_args = parser.parse_args(
        [
            "--output",
            str(tmp_path / "replay.json"),
            "--correction-replay-policy",
            "near_tie",
            "--correction-replay-margin",
            "0",
        ]
    )
    assert (replay_args.correction_replay_policy, replay_args.correction_replay_margin) == (
        "near_tie",
        0.0,
    )
    with pytest.raises(SystemExit):
        parser.parse_args(
            ["--output", str(tmp_path / "bad.json"), "--correction-replay-margin", "-1"]
        )

    cascade = parser.parse_args(
        [
            "--output",
            str(tmp_path / "cascade.json"),
            "--cascade-policy",
            "wide_or_native",
        ]
    )
    benchmark.validate_args(cascade)
    assert cascade.cascade_policy == "wide_or_native"

    custom_cascade = parser.parse_args(
        [
            "--output",
            str(tmp_path / "custom-cascade.json"),
            "--cascade-policy",
            "wide_or_native",
            "--cascade-probe-blocks",
            "5",
            "--cascade-accepted-dflash-threshold",
            "10",
            "--cascade-native-proposal-length",
            "4",
        ]
    )
    benchmark.validate_args(custom_cascade)
    assert (
        custom_cascade.cascade_probe_blocks,
        custom_cascade.cascade_accepted_dflash_threshold,
        custom_cascade.cascade_native_proposal_length,
    ) == (5, 10, 4)
    for flag in (
        "--cascade-probe-blocks",
        "--cascade-accepted-dflash-threshold",
        "--cascade-native-proposal-length",
    ):
        with pytest.raises(SystemExit):
            parser.parse_args(["--output", str(tmp_path / "bad.json"), flag, "0"])

    incompatible = parser.parse_args(
        [
            "--output",
            str(tmp_path / "incompatible.json"),
            "--cascade-policy",
            "wide_or_native",
            "--block-size-policy",
            "adaptive",
        ]
    )
    with pytest.raises(ValueError, match="requires --block-size-policy fixed"):
        benchmark.validate_args(incompatible)
