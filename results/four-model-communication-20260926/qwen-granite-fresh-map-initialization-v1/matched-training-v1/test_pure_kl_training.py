from __future__ import annotations

import importlib.util
from pathlib import Path
import types
from typing import Any

import pytest
import torch

ROOT = Path(__file__).resolve().parent


def load(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


subject = load(ROOT / "pure_kl_training.py", "pure_kl_training_test")


class Adapter(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(0.5))

    def forward(self, source: torch.Tensor) -> torch.Tensor:
        return source * self.weight


class Recipient(torch.nn.Module):
    def __init__(self, trace: list[dict[str, Any]], runtime: Any) -> None:
        super().__init__()
        self.frozen = torch.nn.Parameter(torch.tensor(0.25), requires_grad=False)
        self.trace = trace
        self.runtime = runtime
        self.calls: list[dict[str, Any]] = []

    def forward(self, **kwargs: Any) -> Any:
        self.calls.append(dict(kwargs))
        ids = kwargs["input_ids"]
        length = int(ids.shape[1])
        cache = kwargs.get("past_key_values")
        self.trace[:] = [{"purpose": self.runtime._forward_purpose}]
        positions = torch.arange(length, dtype=torch.float32).reshape(1, length, 1)
        base = torch.cat((positions, -positions, positions * 0.5), dim=-1)
        if cache is not None:
            base = base + cache[0][0].sum()
        return types.SimpleNamespace(logits=base, past_key_values=None)


class Runtime:
    def __init__(self) -> None:
        self.trace: list[dict[str, Any]] = []
        self._native_prefix_length = 0
        self._forward_purpose = None
        self.alias = "granite"
        self.model = Recipient(self.trace, self).eval()

    @staticmethod
    def ids(values: list[int]) -> torch.Tensor:
        return torch.tensor([[value % 3 for value in values]], dtype=torch.long)


class Architectures:
    @staticmethod
    def content_to_cache(predicted: torch.Tensor, _model: Any) -> Any:
        return ((predicted, predicted),)

    @staticmethod
    def cache_pairs(cache: Any) -> Any:
        return cache

    @staticmethod
    def cache_to_content(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("teacher cache content must never be materialized")


def test_logits_only_pure_kl_executes_without_teacher_cache_or_mse() -> None:
    runtime = Runtime()
    adapter = Adapter().train()
    source = torch.ones((1, 2, 2), dtype=torch.float32)
    source.requires_grad_(False)
    modules = {
        "continuation_scoring": types.SimpleNamespace(
            validate_execution=lambda *_args, **kwargs: {
                "execution_kind": kwargs["execution_kind"]
            }
        ),
        "mesh_architectures": Architectures,
        "mesh_adapter": types.SimpleNamespace(
            map_content=lambda candidate, value, _plan: candidate(value)
        ),
    }
    rendered = {
        "prefix_ids": [7, 8],
        "continuation_ids": list(range(65)),
        "target_ids": list(range(1, 65)),
    }
    result = subject.forward_backward_pure_kl(
        runtime,
        adapter,
        source,
        object(),
        rendered,
        modules,
        torch,
        arm="fresh_normalized_depth",
        pass_index=1,
    )
    assert runtime.model.calls[0]["use_cache"] is False
    assert "past_key_values" not in runtime.model.calls[0]
    assert runtime.model.calls[1]["use_cache"] is False
    assert runtime.model.calls[1]["past_key_values"] is not None
    assert result["teacher_cache_materialized"] is False
    assert result["native_prefix_content_used"] is False
    assert result["cache_mse_computed"] is False
    assert result["cache_supervision_contribution"] == 0.0
    assert result["loss_raw_equal_kl"] is True
    assert result["input_cache_gradient_norm"] > 0.0
    assert result["gradients"]["arm"] == "fresh_normalized_depth"
    assert adapter.weight.grad is not None and float(adapter.weight.grad.abs()) > 0.0
    assert source.grad is None
    assert runtime.model.frozen.grad is None


def test_teacher_cache_materialization_fails_closed() -> None:
    runtime = Runtime()
    original = runtime.model.forward

    def bad(**kwargs: Any) -> Any:
        value = original(**kwargs)
        if kwargs.get("past_key_values") is None:
            value.past_key_values = ((torch.zeros(1), torch.zeros(1)),)
        return value

    runtime.model.forward = bad  # type: ignore[method-assign]
    adapter = Adapter().train()
    modules = {
        "continuation_scoring": types.SimpleNamespace(
            validate_execution=lambda *_a, **_k: {}
        ),
        "mesh_architectures": Architectures,
        "mesh_adapter": types.SimpleNamespace(
            map_content=lambda candidate, value, _plan: candidate(value)
        ),
        "reference_training_phase": types.SimpleNamespace(CONTROL="pure_kl_control"),
    }
    with pytest.raises(subject.PureKLTrainingError, match="materialized"):
        subject.forward_backward_pure_kl(
            runtime,
            adapter,
            torch.ones((1, 2, 2)),
            object(),
            {
                "prefix_ids": [1],
                "continuation_ids": list(range(65)),
                "target_ids": list(range(1, 65)),
            },
            modules,
            torch,
            arm="fresh_normalized_depth",
            pass_index=1,
        )
