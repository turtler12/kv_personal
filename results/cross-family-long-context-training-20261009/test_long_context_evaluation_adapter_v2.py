from __future__ import annotations

import sys
from pathlib import Path
import inspect

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
CAMPAIGN = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT / "research"))
sys.path.insert(0, str(CAMPAIGN))

import canonical_mapper  # noqa: E402
import long_context_runtime_v2  # noqa: E402
import streamed_mapper  # noqa: E402
from long_context_evaluation_adapter import (  # noqa: E402
    LongContextEvaluationAdapter as LegacyAdapter,
)
from long_context_evaluation_adapter_v2 import (  # noqa: E402
    ARMS,
    SCHEMA_VERSION,
    LongContextEvaluationAdapterV2,
)
from test_long_context_evaluation_adapter import (  # noqa: E402
    TickClock,
    case,
    make_runtime,
)


def make_adapter_v2(
    mode: str, *, events: list[str] | None = None
) -> tuple[LongContextEvaluationAdapterV2, object]:
    runtime, source_tokenizer, target_tokenizer = make_runtime()
    adapter = LongContextEvaluationAdapterV2(
        runtime,
        source_tokenizer,
        target_tokenizer,
        alignment_mode=mode,
        token_chunk_size=2,
        dense_target_chunk_size=2,
        clock=TickClock(),
        event_hook=None if events is None else events.append,
    )
    return adapter, runtime


@pytest.mark.parametrize("arm", ARMS)
def test_v2_preserves_output_eos_timing_geometry_and_placement(arm: str) -> None:
    mode = "dense" if arm == "dense" else "sparse"
    events: list[str] = []
    adapter, runtime = make_adapter_v2(mode, events=events)
    row = adapter.evaluate_case(
        case(), arm, instrument=arm not in {"native", "dense", "sparse"}
    )

    assert row["schema_version"] == SCHEMA_VERSION
    assert row["generated_ids"] == [7]
    assert row["generated_ids_with_terminal"] == [7, 2]
    assert row["terminal_token_id"] == 2
    assert row["eos_token_ids"] == [2]
    assert row["answer"] == "blue"
    assert row["terminated"] is True
    assert row["finite_logits"] is True
    assert row["total_first_logit_ms"] > 0
    assert row["decode_ms"] > 0
    assert row["receiver_placement"] == runtime.target_device_map
    assert row["target_prefix_tokens"] == 3
    assert row["suffix_tokens"] == 1
    assert row["first_result_cache_tokens"] == (1 if arm == "no_context" else 4)
    assert row["final_cache_tokens"] == (2 if arm == "no_context" else 5)
    assert events[0] == "cold_metadata_reset"
    assert events[1] == "first_logit_timer_start"
    assert events[-1] == "first_logit_ready"


def test_v2_predicted_cache_is_statically_bound_only_to_canonical_mapper() -> None:
    assert (
        long_context_runtime_v2.iter_layer_chunks is canonical_mapper.iter_layer_chunks
    )
    assert (
        long_context_runtime_v2.iter_layer_chunks
        is not streamed_mapper.iter_layer_chunks
    )
    assert (
        long_context_runtime_v2.build_mapped_cache_chunked.__globals__[
            "iter_layer_chunks"
        ]
        is canonical_mapper.iter_layer_chunks
    )
    assert (
        inspect.unwrap(LongContextEvaluationAdapterV2.evaluate_case).__globals__[
            "build_mapped_cache_chunked"
        ]
        is long_context_runtime_v2.build_mapped_cache_chunked
    )


def test_all_predicted_cache_controls_call_canonical_and_never_legacy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original = canonical_mapper.iter_layer_chunks
    calls: list[str] = []

    def canonical_spy(*args, **kwargs):
        calls.append("canonical")
        yield from original(*args, **kwargs)

    def forbidden_legacy(*_args, **_kwargs):
        raise AssertionError("v2 predicted cache called legacy mapper")

    monkeypatch.setattr(long_context_runtime_v2, "iter_layer_chunks", canonical_spy)
    monkeypatch.setattr(streamed_mapper, "iter_layer_chunks", forbidden_legacy)

    for mode, arm in (
        ("dense", "dense"),
        ("sparse", "sparse"),
        ("sparse", "wrong_source"),
        ("sparse", "source_zero"),
    ):
        adapter, _runtime = make_adapter_v2(mode)
        row = adapter.evaluate_case(case(), arm)
        assert row["generated_ids_with_terminal"] == [7, 2]

    assert calls == ["canonical"] * 4

    # target-zero retains established semantics: fresh source prefill followed
    # by a directly constructed zero receiver cache, with no mapper invocation.
    adapter, runtime = make_adapter_v2("sparse")
    before = len(calls)
    row = adapter.evaluate_case(case(), "target_zero")
    assert row["source_prefill_performed"] is True
    assert row["generated_ids_with_terminal"] == [7, 2]
    assert len(calls) == before
    assert all(parameter.grad is None for parameter in runtime.mapper.parameters())


def test_v2_and_v1_public_row_contract_match_except_version() -> None:
    v1_runtime, v1_source, v1_target = make_runtime()
    legacy = LegacyAdapter(
        v1_runtime,
        v1_source,
        v1_target,
        alignment_mode="sparse",
        token_chunk_size=2,
        dense_target_chunk_size=2,
        clock=TickClock(),
    )
    v2, _runtime = make_adapter_v2("sparse")
    old = legacy.evaluate_case(case(), "sparse")
    new = v2.evaluate_case(case(), "sparse")

    excluded = {"schema_version", "gold_first_token_nll"}
    assert {key: value for key, value in new.items() if key not in excluded} == {
        key: value for key, value in old.items() if key not in excluded
    }
    assert new["gold_first_token_nll"] == pytest.approx(
        old["gold_first_token_nll"], rel=1e-6, abs=1e-6
    )
