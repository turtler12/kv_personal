from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

MODULE_PATH = Path(__file__).parents[1] / "benchmark_exact_dflash_hybrid.py"
SPEC = importlib.util.spec_from_file_location(
    "benchmark_exact_dflash_hybrid", MODULE_PATH
)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


class FakeCache:
    def __init__(self, length: int) -> None:
        self.length = length
        self.crop_calls: list[int] = []

    def get_seq_length(self) -> int:
        return self.length

    def crop(self, length: int) -> None:
        self.crop_calls.append(length)
        self.length = length


def test_longest_matching_prefix() -> None:
    assert MODULE.longest_matching_prefix([1, 2, 3], [1, 9, 3]) == 1
    assert MODULE.longest_matching_prefix([1, 2, 3], [1, 2, 3]) == 3
    assert MODULE.longest_matching_prefix([], []) == 0
    with pytest.raises(ValueError, match="equal length"):
        MODULE.longest_matching_prefix([1], [])


def test_rejection_commits_only_target_authoritative_correction() -> None:
    decision = MODULE.plan_greedy_commit(
        [10, 20, 30],
        [10, 99, 77, 66],
        remaining=8,
    )
    assert decision == MODULE.GreedyCommit(
        additions=(10, 99),
        accepted_proposals=1,
        matched_prefix=1,
        consumed_inputs=2,
        next_target_token=99,
        outcome="correction",
        stopped=False,
    )


def test_full_accept_uses_target_bonus_and_respects_terminal_budget() -> None:
    decision = MODULE.plan_greedy_commit(
        [10, 20, 30],
        [10, 20, 30, 40],
        remaining=8,
    )
    assert decision.additions == (10, 20, 30, 40)
    assert decision.accepted_proposals == 3
    assert decision.next_target_token == 40
    assert decision.outcome == "full_accept_bonus"

    terminal = MODULE.plan_greedy_commit(
        [10, 20, 30],
        [10, 20, 30, 40],
        remaining=2,
    )
    assert terminal.additions == (10, 20)
    assert terminal.accepted_proposals == 2
    assert terminal.consumed_inputs == 2


def test_eos_truncates_commit_and_cache_advance() -> None:
    accepted_eos = MODULE.plan_greedy_commit(
        [10, 2, 30],
        [10, 2, 30, 40],
        remaining=8,
        stop_token_ids=[2],
    )
    assert accepted_eos.additions == (10, 2)
    assert accepted_eos.accepted_proposals == 2
    assert accepted_eos.consumed_inputs == 2
    assert accepted_eos.stopped is True

    correction_eos = MODULE.plan_greedy_commit(
        [10, 20],
        [99, 50, 60],
        remaining=8,
        stop_token_ids=[99],
    )
    assert correction_eos.additions == (99,)
    assert correction_eos.accepted_proposals == 0
    assert correction_eos.consumed_inputs == 1
    assert correction_eos.stopped is True


def test_commit_plan_validation() -> None:
    with pytest.raises(ValueError, match="remaining"):
        MODULE.plan_greedy_commit([], [1], remaining=0)
    with pytest.raises(ValueError, match="one target token"):
        MODULE.plan_greedy_commit([1, 2], [1, 2], remaining=3)


def test_cache_crop_is_absolute_checked_and_noop_safe() -> None:
    cache = FakeCache(12)
    assert MODULE.crop_cache_to(cache, 7) == 5
    assert cache.length == 7
    assert cache.crop_calls == [7]

    assert MODULE.crop_cache_to(cache, 7) == 0
    assert cache.crop_calls == [7]
    with pytest.raises(ValueError, match="cannot grow"):
        MODULE.crop_cache_to(cache, 8)
    with pytest.raises(ValueError, match="negative"):
        MODULE.crop_cache_to(cache, -1)


def test_state_tracks_pending_features_and_correction_without_stale_kv() -> None:
    state = MODULE.HybridState.after_prefill(prompt_length=5, first_token=100)
    assert state.expected_cache_length == 5
    assert state.target_cache_length == 5
    assert state.draft_cache_length == 0
    assert state.pending_feature_rows == 5

    state.integrate_pending_features()
    assert state.draft_cache_length == 5
    assert state.pending_feature_rows == 0

    rejection = MODULE.plan_greedy_commit(
        [101, 102, 103],
        [101, 999, 555, 444],
        remaining=10,
    )
    state.commit(rejection)
    assert state.generated == [100, 101, 999]
    assert state.expected_cache_length == 7
    assert state.target_cache_length == 7
    assert state.draft_cache_length == 5
    assert state.pending_feature_rows == 2

    state.integrate_pending_features()
    assert state.draft_cache_length == 7
    state.validate()


def test_state_detects_cache_or_feature_drift() -> None:
    state = MODULE.HybridState.after_prefill(3, 8)
    state.target_cache_length = 2
    with pytest.raises(RuntimeError, match="target cache"):
        state.validate()

    state.target_cache_length = 3
    state.pending_feature_rows = 2
    with pytest.raises(RuntimeError, match="draft cache plus pending"):
        state.validate()


def test_cli_defaults_pin_public_qwen_checkpoint_and_reject_nonparallel(
    tmp_path: Path,
) -> None:
    args = MODULE.build_parser().parse_args(["--output", str(tmp_path / "result.json")])
    MODULE.validate_args(args)
    assert args.model == "Qwen/Qwen3-8B"
    assert args.model_revision == "b968826d9c46dd6066d109eabc6255188de91218"
    assert args.draft == "z-lab/Qwen3-8B-DFlash-b16"
    assert args.block_size == 16
    assert args.repetitions == 3

    args.block_size = 1
    with pytest.raises(ValueError, match="at least 2"):
        MODULE.validate_args(args)
    args.block_size = 16
    args.target_device = "cpu"
    with pytest.raises(ValueError, match="CUDA"):
        MODULE.validate_args(args)


def test_prompt_summary_comparison_and_atomic_json(tmp_path: Path) -> None:
    prompts_file = tmp_path / "prompts.txt"
    prompts_file.write_text("file one\n\n file two \n")
    assert MODULE.load_prompts(["direct"], prompts_file) == [
        "direct",
        "file one",
        "file two",
    ]
    assert MODULE.summarize([30.0, 10.0, 20.0]) == {
        "samples": [30.0, 10.0, 20.0],
        "median": 20.0,
        "mean": 20.0,
        "p95": 30.0,
    }
    assert MODULE.compare_token_ids([1, 2, 9], [1, 2, 3]) == {
        "exact_match": False,
        "common_prefix_tokens": 2,
        "candidate_tokens": 3,
        "native_tokens": 3,
    }

    output = tmp_path / "nested" / "result.json"
    MODULE.atomic_write_json(output, {"ok": True})
    assert json.loads(output.read_text()) == {"ok": True}
    assert not output.with_suffix(".json.tmp").exists()
