"""Focused CPU contract tests for the prospective capacity-v5 runner."""

from __future__ import annotations

import inspect
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

import run_public_capacity_v5 as capacity


def test_source_closure_extends_exact_v3_without_replacing_it() -> None:
    old = capacity.predecessor.source_index()
    actual = capacity.source_index(old)
    assert all(actual[name] == value for name, value in old.items())
    for name, expected in {
        "long_context_runtime_v4.py": capacity.RUNTIME_V4_SHA256,
        "qwen_mlp_chunk_v1.py": capacity.MLP_CHUNK_SHA256,
        "qualify_qwen_mlp_chunk_v1.py": capacity.MLP_QUALIFICATION_RUNNER_SHA256,
    }.items():
        assert actual[name]["sha256"] == expected
    assert "run_public_capacity_v5.py" in actual
    assert "verify_qwen_mlp_qualification_v1.py" in actual


def test_run_is_explicit_v4_composition_without_v3_global_monkeypatch() -> None:
    source = inspect.getsource(capacity.run)
    assert "implementation.LongContextRuntime.from_pretrained" in source
    assert "predecessor.run(" not in source
    assert "predecessor.implementation" not in source
    assert "old_sources = predecessor.source_index()" in source
    assert source.index("verify_canonical_qualification") < source.index(
        "sources = source_index(old_sources)"
    )
    assert "torch.cuda.empty_cache" not in inspect.getsource(capacity)
    assert capacity.BUDGETS == (8192, 16384, 32768, 49152, 65536)


def test_allocator_policy_refuses_before_qualification_or_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(capacity.ALLOCATOR_ENVIRONMENT, raising=False)
    monkeypatch.setattr(capacity.torch.cuda, "is_initialized", lambda: False)
    monkeypatch.setattr(
        capacity.predecessor,
        "source_index",
        lambda: pytest.fail("qualification ran before allocator admission"),
    )
    with pytest.raises(ValueError, match="allocator/original-host"):
        capacity.run(
            output=tmp_path / "never",
            public_manifest=tmp_path / "manifest",
            source_model=tmp_path / "source",
            target_model=tmp_path / "target",
            canonical_qualification_done=tmp_path / "canonical",
            canonical_qualification_done_sha256="0" * 64,
            mlp_qualification_done=tmp_path / "mlp",
            mlp_qualification_done_sha256="0" * 64,
        )
    assert not (tmp_path / "never").exists()


def _groups(lengths: list[int]) -> list[list[Any]]:
    return [
        [SimpleNamespace(input_ids=torch.zeros(1, length, dtype=torch.long)) for length in lengths]
        for _ in range(4)
    ]


def test_exact_mlp_counter_geometry_covers_prefill_and_suffix_branches() -> None:
    contexts = [
        {"target_prefix_tokens": value} for value in (8190, 8189, 8188, 8187)
    ]
    groups = _groups([3, 4, 5, 6, 7, 8, 9, 10])
    prefixes = [context["target_prefix_tokens"] for context in contexts]
    suffix = sum(range(3, 11)) * 4
    expected = {
        "calls": 80 * 36,
        "delegated_short_calls": 80 * 32,
        "chunked_no_grad_calls": 80 * 4,
        "chunked_grad_calls": 0,
        "original_forward_calls": 80
        * (sum(math.ceil(value / 1024) for value in prefixes) + 32),
        "tokens": 80 * (sum(prefixes) + suffix),
        "max_sequence_tokens": max(prefixes),
    }
    assert capacity.validate_mlp_counters(expected, contexts, groups) == expected
    with pytest.raises(ValueError, match="exact full update"):
        capacity.validate_mlp_counters(
            {**expected, "chunked_no_grad_calls": 0}, contexts, groups
        )


def test_runtime_verifier_requires_stable_installed_policy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    policy = {
        "chunk_tokens": 1024,
        "modules": 80,
        "hooked_modules": 80,
        "parameters_unchanged": True,
        "placement_unchanged": True,
        "class_patch_used": False,
    }
    target = object()
    runtime = SimpleNamespace(target=target, mlp_chunk_provenance=policy)
    monkeypatch.setattr(
        capacity.predecessor,
        "verify_loaded_runtime",
        lambda actual, config: {"base": True},
    )
    monkeypatch.setattr(
        capacity.mlp_chunk,
        "verify_qwen_mlp_chunking",
        lambda actual: policy,
    )
    binding = capacity.verify_loaded_runtime(runtime, {})
    assert binding["base"] is True
    assert binding["qwen_mlp_chunking"] == policy
    runtime.mlp_chunk_provenance = {**policy, "chunk_tokens": 2048}
    with pytest.raises(ValueError, match="policy differs"):
        capacity.verify_loaded_runtime(runtime, {})


def test_capacity_contract_remains_one_priming_and_one_full_update() -> None:
    source = inspect.getsource(capacity.run)
    assert source.count('"zero_gradient_optimizer_priming"') == 1
    assert source.count('"full_four_context_update_with_resident_moments"') == 1
    assert '"optimizer_steps": 2' in source
    assert '"full_objective_updates": 1' in source
    assert "mlp_chunk.reset_qwen_mlp_chunk_counters" in source
    assert "attention_recompute.reset_attention_recompute_counters" in source
