from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any

import pytest
import torch


HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("train_core", HERE / "train_core.py")
assert SPEC is not None and SPEC.loader is not None
core = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(core)

SCORING_PATH = (
    HERE.parent / "native-relative-transfer-v1" / "continuation_scoring.py"
)
SCORING_SPEC = importlib.util.spec_from_file_location("continuation_scoring", SCORING_PATH)
assert SCORING_SPEC is not None and SCORING_SPEC.loader is not None
scoring = importlib.util.module_from_spec(SCORING_SPEC)
SCORING_SPEC.loader.exec_module(scoring)


def canonical(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


class Cache:
    def __init__(
        self, content: torch.Tensor,
        pairs: tuple[tuple[torch.Tensor, torch.Tensor], ...] | None = None,
    ) -> None:
        self.content = content
        self.pairs = pairs

    def get_seq_length(self) -> int:
        return int(self.content.shape[1])


class Output:
    def __init__(self, logits: torch.Tensor, cache: Cache | None) -> None:
        self.logits = logits
        self.past_key_values = cache


class TinyModel(torch.nn.Module):
    def __init__(
        self, *, layers: int = 2, mutate_cache: bool = False, detach_mapped: bool = False,
    ) -> None:
        super().__init__()
        self.coefficient = torch.nn.Parameter(torch.tensor(0.25), requires_grad=False)
        self.layers = layers
        self.mutate_cache = mutate_cache
        self.detach_mapped = detach_mapped
        self.runtime: Runtime | None = None
        self.calls: list[dict[str, Any]] = []

    def forward(
        self,
        *,
        input_ids: torch.Tensor,
        past_key_values: Cache | None = None,
        use_cache: bool,
        logits_to_keep: int,
    ) -> Output:
        assert self.runtime is not None
        runtime = self.runtime
        cache_length = 0 if past_key_values is None else past_key_values.get_seq_length()
        runtime.trace.append(
            {
                "model_id": runtime.alias,
                "purpose": runtime._forward_purpose,
                "input_tokens": int(input_ids.shape[-1]),
                "input_ids_sha256": canonical(input_ids.tolist()),
                "cache_present": past_key_values is not None,
                "cache_seq_length": cache_length,
                "prefix_tokens_forwarded": runtime._native_prefix_length,
                "used_native_prefix": bool(runtime._native_prefix_length),
                "generated_native_prefix": bool(runtime._native_prefix_length),
            }
        )
        self.calls.append(
            {
                "cache": past_key_values is not None,
                "use_cache": use_cache,
                "tokens": int(input_ids.shape[-1]),
            }
        )
        if past_key_values is None:
            total = int(input_ids.shape[-1])
            content = torch.zeros((self.layers, total, 3), dtype=torch.float32)
            logits = torch.zeros((1, logits_to_keep, 8), dtype=torch.float32)
            logits[..., 0] = 1.0
            return Output(logits, Cache(content))
        if self.mutate_cache:
            past_key_values.content.add_(0.125)
        cache_inputs = ([tensor for pair in past_key_values.pairs for tensor in pair]
                        if past_key_values.pairs is not None else [past_key_values.content])
        signal = sum(tensor.mean() for tensor in cache_inputs) / len(cache_inputs)
        logits = torch.stack(
            [signal * (index + 1) * self.coefficient for index in range(8)]
        ).reshape(1, 1, 8).expand(1, logits_to_keep, 8)
        if self.detach_mapped:
            logits = logits.detach()
        return Output(logits, None)


class Runtime:
    alias = "granite"

    def __init__(self, model: TinyModel) -> None:
        self.model = model.eval().requires_grad_(False)
        model.runtime = self
        self.trace: list[dict[str, Any]] = []
        self._native_prefix_length = 0
        self._forward_purpose: str | None = None

    def ids(self, values: list[int]) -> torch.Tensor:
        return torch.tensor([values], dtype=torch.long)


class TinyAdapter(torch.nn.Module):
    def __init__(self, *, target_layers: int = 2) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.eye(3) * 0.5)
        self.bias = torch.nn.Parameter(torch.full((1, 1, 3), 0.1))
        self.register_buffer("y_scale", torch.ones((target_layers, 1, 3)))

    def forward(self, source: torch.Tensor) -> torch.Tensor:
        target_layers = self.get_buffer("y_scale").shape[0]
        if source.shape[0] != target_layers:
            source = source.mean(dim=0, keepdim=True).expand(target_layers, -1, -1)
        return source @ self.weight + self.bias


def rendered() -> dict[str, Any]:
    targets = [index % 8 for index in range(64)]
    return {
        "prefix_ids": [10, 11],
        "continuation_ids": [7, *targets],
        "target_ids": targets,
    }


def install_modules(
    monkeypatch: pytest.MonkeyPatch, *, detach_mapping: bool = False,
    cache_pair_count: int | None = None,
) -> None:
    def content_to_cache(content: torch.Tensor, _model: Any) -> Cache:
        if cache_pair_count is None:
            return Cache(content, ((content, content),))
        assert content.shape[0] == cache_pair_count
        pairs = tuple((content[layer:layer + 1] * 0.75,
                       content[layer:layer + 1] * 1.25)
                      for layer in range(cache_pair_count))
        return Cache(content, pairs)

    monkeypatch.setitem(sys.modules, "continuation_scoring", scoring)
    monkeypatch.setitem(
        sys.modules,
        "mesh_adapter",
        SimpleNamespace(
            map_content=lambda adapter, source, _plan: (
                adapter(source).detach() if detach_mapping else adapter(source)
            )
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "mesh_architectures",
        SimpleNamespace(
            cache_to_content=lambda cache, _model: cache.content,
            content_to_cache=content_to_cache,
            cache_pairs=lambda cache: cache.pairs,
        ),
    )


def test_train_step_updates_only_adapter_with_exact_objective_and_proofs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    install_modules(monkeypatch)
    model = TinyModel()
    runtime = Runtime(model)
    adapter = TinyAdapter()
    optimizer = core.build_optimizer(adapter, torch)
    source = torch.full((2, 2, 3), 0.5)
    source_before = source.clone()
    model_before = model.coefficient.detach().clone()
    adapter_before = adapter.weight.detach().clone()

    row = core.train_step(
        runtime, adapter, source, object(), rendered(), optimizer, torch
    )

    assert row["loss"] == pytest.approx(
        row["ce"] + row["kl_native_to_mapped"] + 0.02 * row["normalized_prefix_cache_mse"]
    )
    assert row["pre_clip_grad_norm"] > 0
    assert row["input_cache_gradient_norm"] > 0
    assert row["input_cache_gradient_tensors"] == 1
    assert row["scored_tokens"] == 64
    assert row["teacher_forward_calls"] == row["mapped_forward_calls"] == 1
    assert row["source_mappings"] == row["optimizer_updates"] == 1
    assert row["teacher_full_prefix_proof"]["execution_kind"] == "native_full"
    assert row["mapped_suffix_only_proof"]["execution_kind"] == "cached_suffix"
    assert model.calls == [
        {"cache": False, "use_cache": True, "tokens": 66},
        {"cache": True, "use_cache": False, "tokens": 64},
    ]
    assert torch.equal(source, source_before)
    assert source.grad is None
    assert torch.equal(model.coefficient, model_before)
    assert not torch.equal(adapter.weight, adapter_before)
    assert all(parameter.grad is None for parameter in adapter.parameters())
    json.dumps(row, allow_nan=False)


def test_train_step_tracks_all_forty_granite_layer_key_value_gradients(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    install_modules(monkeypatch, cache_pair_count=40)
    runtime = Runtime(TinyModel(layers=40))
    adapter = TinyAdapter(target_layers=40)
    optimizer = core.build_optimizer(adapter, torch)
    source = torch.full((32, 2, 3), 0.5)
    row = core.train_step(
        runtime, adapter, source, object(), rendered(), optimizer, torch
    )
    assert runtime.alias == "granite"
    assert source.shape[0] == 32
    assert adapter.get_buffer("y_scale").shape[0] == 40
    assert row["input_cache_gradient_tensors"] == 80
    assert row["input_cache_gradient_norm"] > 0


@pytest.mark.parametrize("kind", ["nonfinite_source", "detached_mapping", "wrong_optimizer"])
def test_train_step_rejects_nonfinite_missing_graph_and_optimizer_drift(
    monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    install_modules(monkeypatch, detach_mapping=kind == "detached_mapping")
    runtime = Runtime(TinyModel())
    adapter = TinyAdapter()
    optimizer = core.build_optimizer(adapter, torch)
    source = torch.ones((2, 2, 3))
    if kind == "nonfinite_source":
        source[0, 0, 0] = float("nan")
        match = "source must be"
    elif kind == "detached_mapping":
        match = "graph-connected"
    else:
        optimizer.param_groups[0]["lr"] = 2e-5
        match = "AdamW"
    with pytest.raises(core.TrainingCoreError, match=match):
        core.train_step(runtime, adapter, source, object(), rendered(), optimizer, torch)


def test_train_step_rejects_recipient_input_cache_mutation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    install_modules(monkeypatch)
    runtime = Runtime(TinyModel(mutate_cache=True))
    adapter = TinyAdapter()
    optimizer = core.build_optimizer(adapter, torch)
    with pytest.raises(core.TrainingCoreError, match="mutated"):
        core.train_step(
            runtime,
            adapter,
            torch.ones((2, 2, 3)),
            object(),
            rendered(),
            optimizer,
            torch,
        )


def schedule() -> list[dict[str, Any]]:
    return [
        {"step": step + 1, "block": step // 128 + 1, "case_id": f"case-{step:04d}"}
        for step in range(128)
    ]


def test_train_128_validates_schedule_streams_rows_without_retention(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = 0

    def fake_step(*_args: Any) -> dict[str, Any]:
        nonlocal calls
        calls += 1
        return {"loss": float(calls), "pre_clip_grad_norm": 0.5}

    monkeypatch.setattr(core, "train_step", fake_step)
    rows: list[dict[str, Any]] = []
    result = core.train_128(
        object(),
        object(),
        schedule(),
        lambda _record: (object(), object(), {}),
        object(),
        torch,
        lambda row: rows.append(dict(row)),
    )
    assert calls == len(rows) == 128
    assert rows[-1]["step"] == 128
    assert rows[-1]["block"] == 1
    assert result == {
        "updates": 128,
        "epochs": 1,
        "blocks": 1,
        "cases_per_block": 128,
        "unique_cases": 128,
        "teacher_forward_calls": 128,
        "mapped_forward_calls": 128,
        "source_mappings": 128,
        "optimizer_updates": 128,
        "first_loss": 1.0,
        "last_loss": 128.0,
        "minimum_pre_clip_grad_norm": 0.5,
        "maximum_pre_clip_grad_norm": 0.5,
    }


@pytest.mark.parametrize("mutation", ["duplicate", "block", "extra", "step"])
def test_train_128_rejects_duplicate_or_changed_block_inventory(mutation: str) -> None:
    broken = schedule()
    if mutation == "duplicate":
        broken[-1]["case_id"] = "case-0000"
    elif mutation == "block":
        broken[127]["block"] = 2
    elif mutation == "extra":
        broken[0]["epoch"] = 1
    else:
        broken[8]["step"] = 10
    with pytest.raises(core.TrainingCoreError, match="schedule|unique"):
        core.train_128(
            object(),
            object(),
            broken,
            lambda _record: (object(), object(), {}),
            object(),
            torch,
            lambda _row: None,
        )
