from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Sequence

import pytest
import torch

from router.research.real_kv_transfer.qwen3_speculative_greedy_benchmark import (
    DecodeState,
    GenerationResult,
    ProposalBatch,
    VerificationBatch,
    run_speculative_greedy,
)
from router.research.real_kv_transfer.qwen3_target_cache_mapped_draft_benchmark import (
    DEFAULT_CONFIG,
    BenchmarkRow,
    include_setup,
    initialize_independent_states,
    initialize_mapped_draft_states,
    parse_args,
    validate_mapper_direction,
)


class FakeBackend:
    def __init__(self, name: str, sequence: Sequence[int]) -> None:
        self.name = name
        self.sequence = tuple(sequence)
        self.prefill_calls: list[tuple[int, ...]] = []
        self.advance_inputs: list[DecodeState] = []
        self.model = SimpleNamespace(dtype=torch.float32)

    def prefill(self, input_ids: torch.Tensor) -> DecodeState:
        tokens = tuple(int(token) for token in input_ids[0].tolist())
        self.prefill_calls.append(tokens)
        length = len(tokens)
        return DecodeState(
            cache=[(self.name, token) for token in tokens],
            next_token=self.sequence[length],
            length=length,
        )

    def propose(self, state: DecodeState, count: int) -> ProposalBatch:
        tokens: list[int] = []
        current = state
        for _ in range(count):
            tokens.append(current.next_token)
            current = self.advance(current, current.next_token)
        return ProposalBatch(tuple(tokens), current)

    def verify(
        self, state: DecodeState, tokens: Sequence[int]
    ) -> VerificationBatch:
        predictions = tuple(
            self.sequence[state.length + offset] for offset in range(len(tokens))
        )
        length = state.length + len(tokens)
        return VerificationBatch(
            predictions=predictions,
            state=DecodeState(
                cache=list(state.cache) + [(self.name, int(token)) for token in tokens],
                next_token=self.sequence[length],
                length=length,
            ),
        )

    def advance(self, state: DecodeState, token: int) -> DecodeState:
        self.advance_inputs.append(state)
        length = state.length + 1
        return DecodeState(
            cache=list(state.cache) + [(self.name, int(token))],
            next_token=self.sequence[length],
            length=length,
        )

    def crop(self, state: DecodeState, length: int) -> DecodeState:
        return DecodeState(
            cache=list(state.cache)[:length],
            next_token=self.sequence[length],
            length=length,
        )


class StepClock:
    def __init__(self, step: float = 0.001) -> None:
        self.value = 0.0
        self.step = step

    def __call__(self) -> float:
        value = self.value
        self.value += self.step
        return value


def test_mapped_setup_reuses_one_exact_target_prefix_and_never_prefills_draft() -> None:
    target = FakeBackend("target", range(100, 120))
    draft = FakeBackend("draft", range(200, 220))
    target_ids = torch.tensor([[7, 8, 9]])
    draft_ids = target_ids.clone()
    observed: dict[str, Any] = {}
    original_target_advance = target.advance

    def target_advance(state: DecodeState, token: int) -> DecodeState:
        assert "transfer_input" in observed
        observed["target_advance_after_transfer"] = True
        return original_target_advance(state, token)

    target.advance = target_advance  # type: ignore[method-assign]

    def transfer(cache: Any, device: str, *, dtype: Any) -> Any:
        observed["transfer_input"] = cache
        observed["transfer_device"] = device
        observed["transfer_dtype"] = dtype
        return ("transferred", tuple(cache))

    def map_cache(
        cache: Any,
        mapper: Any,
        *,
        positions: torch.Tensor,
        source_rope: Any,
        target_rope: Any,
    ) -> tuple[Any, ...]:
        observed.update(
            cache=cache,
            mapper=mapper,
            positions=positions.tolist(),
            source_rope=source_rope,
            target_rope=target_rope,
        )
        return (SimpleNamespace(keys="mapped-k", values="mapped-v"),)

    setup = initialize_mapped_draft_states(
        target_backend=target,
        draft_backend=draft,
        target_ids=target_ids,
        draft_ids=draft_ids,
        mapper="mapper",
        source_rope="source-rope",
        draft_rope="draft-rope",
        draft_device="cpu",
        torch=torch,
        clock=StepClock(),
        cache_to_device=transfer,
        map_cache=map_cache,
        make_dynamic_cache=lambda layers: list(layers),
    )

    assert target.prefill_calls == [(7, 8)]
    assert draft.prefill_calls == []
    assert observed["transfer_input"] == [("target", 7), ("target", 8)]
    assert observed["cache"][0] == "transferred"
    assert observed["positions"] == [0, 1]
    assert observed["mapper"] == "mapper"
    assert observed["source_rope"] == "source-rope"
    assert observed["target_rope"] == "draft-rope"
    assert observed["target_advance_after_transfer"] is True
    assert target.advance_inputs[0].cache is observed["transfer_input"]
    assert setup.target.length == 3
    assert setup.target.cache == [("target", 7), ("target", 8), ("target", 9)]
    assert setup.draft.length == 3
    assert setup.draft.cache[-1] == ("draft", 9)
    assert set(setup.phase_timings_ms) == {
        "target_prefix_prefill_ms",
        "exact_target_boundary_decode_ms",
        "target_cache_transfer_ms",
        "target_cache_mapping_ms",
        "mapped_cache_materialization_ms",
        "mapped_draft_boundary_decode_ms",
        "mapped_draft_setup_wall_ms",
    }
    assert all(value > 0 for value in setup.phase_timings_ms.values())


def test_mapped_draft_speculation_commits_only_exact_target_tokens() -> None:
    target = FakeBackend("target", [0, 0, 0, 11, 12, 13, 14, 15, 16, 17])
    draft = FakeBackend("draft", [0, 0, 0, 11, 99, 13, 14, 15, 16, 17])
    ids = torch.tensor([[7, 8, 9]])
    setup = initialize_mapped_draft_states(
        target_backend=target,
        draft_backend=draft,
        target_ids=ids,
        draft_ids=ids.clone(),
        mapper=object(),
        source_rope=None,
        draft_rope=None,
        draft_device="cpu",
        torch=torch,
        clock=StepClock(),
        cache_to_device=lambda cache, _device, dtype=None: cache,
        map_cache=lambda *_args, **_kwargs: (
            SimpleNamespace(keys=torch.zeros(1), values=torch.zeros(1)),
        ),
        make_dynamic_cache=lambda _layers: [],
    )

    result = run_speculative_greedy(
        draft=draft,
        draft_state=setup.draft,
        verifier=target,
        verifier_state=setup.target,
        max_new_tokens=4,
        proposal_length=2,
        clock=StepClock(),
    )

    assert result.token_ids == (11, 12, 13, 14)
    assert result.draft_accepted < result.draft_proposed
    assert result.approximate_proposed == 0
    assert "target_verification" in result.phase_timings_ms


def test_speculative_loop_rebinds_authoritative_cache_before_each_proposal() -> None:
    target = FakeBackend("target", [0, 0, 0, 11, 12, 13, 14, 15, 16, 17])
    draft = FakeBackend("draft", [0, 0, 0, 11, 12, 13, 14, 15, 16, 17])
    bound: list[Any] = []
    draft.bind_target_cache = bound.append  # type: ignore[attr-defined]
    ids = torch.tensor([[7, 8, 9]])
    target_state = target.prefill(ids)
    draft_state = draft.prefill(ids)

    result = run_speculative_greedy(
        draft=draft,
        draft_state=draft_state,
        verifier=target,
        verifier_state=target_state,
        max_new_tokens=4,
        proposal_length=2,
    )

    assert result.token_ids == (11, 12, 13, 14)
    assert len(bound) == 2
    assert len(bound[0]) == 3
    assert len(bound[1]) == 5


def test_mapped_setup_rejects_short_or_token_mismatched_prompts() -> None:
    target = FakeBackend("target", range(20))
    draft = FakeBackend("draft", range(20))
    common = {
        "target_backend": target,
        "draft_backend": draft,
        "mapper": object(),
        "source_rope": None,
        "draft_rope": None,
        "draft_device": "cpu",
        "torch": torch,
    }

    with pytest.raises(ValueError, match="at least two"):
        initialize_mapped_draft_states(
            target_ids=torch.tensor([[1]]), draft_ids=torch.tensor([[1]]), **common
        )
    with pytest.raises(ValueError, match="token IDs differ"):
        initialize_mapped_draft_states(
            target_ids=torch.tensor([[1, 2]]),
            draft_ids=torch.tensor([[1, 3]]),
            **common,
        )
    assert target.prefill_calls == []
    assert draft.prefill_calls == []


def test_independent_setup_prefills_both_models_and_records_parallel_wall() -> None:
    target = FakeBackend("target", range(20))
    draft = FakeBackend("draft", range(20))
    ids = torch.tensor([[1, 2, 3]])

    setup = initialize_independent_states(
        draft_backend=draft,
        target_backend=target,
        draft_ids=ids,
        target_ids=ids,
    )

    assert draft.prefill_calls == [(1, 2, 3)]
    assert target.prefill_calls == [(1, 2, 3)]
    assert setup.draft.length == setup.target.length == 3
    assert set(setup.phase_timings_ms) == {
        "draft_prompt_prefill_ms",
        "target_prompt_prefill_ms",
        "parallel_prompt_prefill_wall_ms",
    }
    assert setup.setup_wall_ms == setup.phase_timings_ms[
        "parallel_prompt_prefill_wall_ms"
    ]


def test_include_setup_uses_setup_wall_not_sum_of_diagnostic_phases() -> None:
    generation = GenerationResult(
        token_ids=(1, 2),
        ttft_ms=3.0,
        total_latency_ms=5.0,
        committed_tokens_per_second=400.0,
        draft_proposed=2,
        draft_accepted=2,
        draft_acceptance_rate=1.0,
        approximate_proposed=0,
        approximate_accepted=0,
        approximate_acceptance_rate=None,
        phase_timings_ms={"target_verification": 2.0},
    )

    result = include_setup(
        generation,
        phase_timings_ms={
            "draft_prompt_prefill_ms": 10.0,
            "target_prompt_prefill_ms": 12.0,
            "parallel_prompt_prefill_wall_ms": 13.0,
        },
        setup_wall_ms=13.0,
        end_to_end_wall_ms=20.0,
    )

    assert result.ttft_ms == 16.0
    assert result.total_latency_ms == 20.0
    assert result.committed_tokens_per_second == 100.0
    assert result.phase_timings_ms["target_verification"] == 2.0


def test_benchmark_row_flattens_generation_metrics() -> None:
    generation = GenerationResult(
        token_ids=(1,),
        ttft_ms=2.0,
        total_latency_ms=3.0,
        committed_tokens_per_second=333.0,
        draft_proposed=1,
        draft_accepted=1,
        draft_acceptance_rate=1.0,
        approximate_proposed=0,
        approximate_accepted=0,
        approximate_acceptance_rate=None,
        phase_timings_ms={"target_verification": 1.0},
    )
    row = BenchmarkRow(
        arm="mapped_draft_exact_speculation",
        prompt_index=0,
        repetition=1,
        prompt_sha256="hash",
        output_equal_native=True,
        draft_prefill_eliminated=True,
        output_text="x",
        result=generation,
    ).to_dict()

    assert "result" not in row
    assert row["token_ids"] == (1,)
    assert row["draft_acceptance_rate"] == 1.0
    assert row["draft_prefill_eliminated"] is True


def test_parse_args_defaults_to_32b_to_8b_split_devices(tmp_path: Any) -> None:
    args = parse_args(
        [
            "--mapper",
            "mapper.safetensors",
            "--output",
            str(tmp_path / "out.json"),
            "--prompt",
            "hello",
        ]
    )

    assert args.config == DEFAULT_CONFIG
    assert args.draft_device == "cuda:0"
    assert args.target_device == "cuda:1"
    assert args.proposal_length == 2
    assert args.local_files_only is True


def test_mapper_direction_must_match_exact_target_to_draft() -> None:
    mapper = SimpleNamespace(
        source_model_id="Qwen/Qwen3-32B",
        source_revision="source-sha",
        target_model_id="Qwen/Qwen3-8B",
        target_revision="draft-sha",
    )
    expected = {
        "source_model_id": "Qwen/Qwen3-32B",
        "source_revision": "source-sha",
        "target_model_id": "Qwen/Qwen3-8B",
        "target_revision": "draft-sha",
    }

    validate_mapper_direction(mapper, **expected)
    mapper.target_model_id = "Qwen/Qwen3-32B"
    with pytest.raises(ValueError, match="target_model_id"):
        validate_mapper_direction(mapper, **expected)


@pytest.mark.parametrize(
    "extra",
    [
        ["--proposal-length", "0"],
        ["--max-new-tokens", "0"],
        ["--warmups", "-1"],
        ["--repetitions", "0"],
    ],
)
def test_parse_args_rejects_invalid_counts(tmp_path: Any, extra: list[str]) -> None:
    with pytest.raises(SystemExit):
        parse_args(
            [
                "--mapper",
                "mapper.safetensors",
                "--output",
                str(tmp_path / "out.json"),
                "--prompt",
                "hello",
                *extra,
            ]
        )
