from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import torch

import vjp_qualification_runner_v1 as runner


def test_preserves_matrix_and_adds_prospective_boundaries() -> None:
    values = runner.configurations()
    assert len(values) == 16
    assert values[:12] == runner.legacy.matrix(runner.qualified.load_policy())
    assert [v["prefix_tokens"][0] for v in values[12:]] == [1023, 1024, 1025, 2053]
    assert all(
        v["seed"] == 2026101004 and v["chunk_tokens"] == 1024 for v in values[12:]
    )
    policy = runner.load_policy()
    assert policy["qualification"] == runner.qualified.load_policy()["qualification"]
    assert policy["objective"] == runner.qualified.load_policy()["objective"]
    assert runner.reference_update is runner.qualified.reference_update


def counters(prefixes: list[int]) -> dict[str, int]:
    chunks = 16 * sum((n + 1023) // 1024 for n in prefixes)
    return {
        "receiver_backward_calls": 32,
        "receiver_leaf_groups": 64,
        "receiver_leaf_tensors": 128,
        "cotangent_tensors_cpu": 128,
        "mapper_replay_chunks": chunks,
        "mapper_vjp_calls": chunks,
        "live_mapper_chunks": 0,
        "max_live_mapper_chunks": 1,
    }


@pytest.mark.parametrize("field", list(counters([1023, 1025, 1022, 1024])))
def test_counter_mutations_refuse(field: str) -> None:
    prefixes = [1023, 1025, 1022, 1024]
    proof = counters(prefixes)
    runner.validate_vjp_counters(proof, prefixes)
    proof[field] += 1
    with pytest.raises(ValueError, match="VJP execution"):
        runner.validate_vjp_counters(proof, prefixes)


def test_counter_bool_cannot_replace_count() -> None:
    value: dict[str, Any] = counters([7, 9, 6, 8])
    value["max_live_mapper_chunks"] = True
    with pytest.raises(ValueError):
        runner.validate_vjp_counters(value, [7, 9, 6, 8])


def test_source_import_origin_and_unchanged_cache_identity(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    assert "long_context_runtime_v7.py" in runner.source_index()
    monkeypatch.setattr(
        runner.runtime, "__file__", str(tmp_path / "long_context_runtime_v7.py")
    )
    with pytest.raises(ValueError, match="outside source bundle"):
        runner.source_index()


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_real_cpu_runner_uses_independent_reference_and_streamed_vjp(
    monkeypatch: pytest.MonkeyPatch, dtype: torch.dtype
) -> None:
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    monkeypatch.setattr(runner, "memory", lambda: {})
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 0)
    try:
        runner.attention.register_attention_recompute()
        with runner.legacy.configured_original(2026101002, [7, 9, 6, 8], 3):
            source, target = runner.original.tiny_models(cuda=False)
            source = source.to(dtype=dtype)
            target = target.to(dtype=dtype)
            captures, _ = runner.compare_captures(source, target)
            reference = runner.original.fresh_mapper(torch.device("cpu"))
            actual = runner.original.fresh_mapper(torch.device("cpu"))
            groups = runner.original.question_groups()
            expected = runner.update_variant(
                reference, target, captures, groups, streamed=False, chunk_tokens=3
            )
            measured = runner.update_variant(
                actual, target, captures, groups, streamed=True, chunk_tokens=3
            )
            result = runner.diagnostic.compare_variants(measured, expected)
            assert runner.legacy.global_norm_pass(result, runner.load_policy())
            if dtype == torch.float32:
                assert runner.legacy.strict_original_pass(result)
            assert all(v == 0 for v in expected["vjp_execution"].values())
            runner.validate_vjp_counters(measured["vjp_execution"], [7, 9, 6, 8])
    finally:
        torch.set_num_threads(threads)
