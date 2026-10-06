from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import torch
from torch import nn


def load_subject() -> ModuleType:
    path = Path(__file__).with_name("direct_map_initialization.py")
    spec = importlib.util.spec_from_file_location("direct_map_initialization", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


subject = load_subject()


class TinyAdapter(nn.Module):
    selected: torch.Tensor
    x_mean: torch.Tensor
    x_scale: torch.Tensor

    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.arange(6, dtype=torch.float32).reshape(2, 3))
        self.register_buffer("selected", torch.tensor(subject.NORMALIZED_DEPTH_MAP))
        self.register_buffer("x_mean", torch.tensor([1.25], dtype=torch.float32))
        self.register_buffer("x_scale", torch.tensor([2.5], dtype=torch.float32))


def common_state() -> dict[str, torch.Tensor]:
    return {name: value.clone() for name, value in TinyAdapter().state_dict().items()}


def assert_plain_metadata(value: Any) -> None:
    if isinstance(value, torch.Tensor):
        raise AssertionError("proof leaked a raw tensor")
    if isinstance(value, dict):
        for child in value.values():
            assert_plain_metadata(child)
    elif isinstance(value, list):
        for child in value:
            assert_plain_metadata(child)


def test_strict_load_overrides_only_selected_and_emits_plain_proof() -> None:
    adapter = TinyAdapter()
    state = common_state()
    expected_weight = state["weight"].clone()
    expected_mean = state["x_mean"].clone()
    expected_scale = state["x_scale"].clone()

    proof = subject.load_common_state_with_direct_map(adapter, state, torch=torch)

    assert torch.equal(adapter.selected, torch.tensor(subject.DIRECT_MAP))
    assert adapter.selected.dtype == torch.int64
    assert adapter.selected.device.type == "cpu"
    torch.testing.assert_close(adapter.weight, expected_weight)
    torch.testing.assert_close(adapter.x_mean, expected_mean)
    torch.testing.assert_close(adapter.x_scale, expected_scale)
    assert proof["changed_state_entries"] == ["selected"]
    assert proof["selected"]["source0_anchor"] is True
    assert proof["selected"]["canonical_map_sha256"] == subject.DIRECT_MAP_SHA256
    assert_plain_metadata(proof)
    json.dumps(proof)


@pytest.mark.parametrize(
    "selected",
    [
        torch.tensor(subject.NORMALIZED_DEPTH_MAP, dtype=torch.int32),
        torch.tensor(subject.NORMALIZED_DEPTH_MAP[:-1], dtype=torch.int64),
        torch.tensor((1, *subject.NORMALIZED_DEPTH_MAP[1:]), dtype=torch.int64),
    ],
)
def test_rejects_invalid_common_selected_buffers(selected: torch.Tensor) -> None:
    adapter = TinyAdapter()
    state = common_state()
    state["selected"] = selected
    with pytest.raises(subject.DirectMapInitializationError):
        subject.load_common_state_with_direct_map(adapter, state, torch=torch)


def test_rejects_nonfrozen_map_and_strict_state_mismatch() -> None:
    adapter = TinyAdapter()
    wrong_map = list(subject.DIRECT_MAP)
    wrong_map[-1] = 34
    with pytest.raises(subject.DirectMapInitializationError, match="frozen map"):
        subject.load_common_state_with_direct_map(
            adapter, common_state(), torch=torch, direct_map=wrong_map
        )
    missing = common_state()
    del missing["weight"]
    with pytest.raises(RuntimeError):
        subject.load_common_state_with_direct_map(adapter, missing, torch=torch)


def test_rejects_collateral_mutation_from_aliased_buffer() -> None:
    class AliasedAdapter(TinyAdapter):
        def __init__(self) -> None:
            super().__init__()
            del self._buffers["x_mean"]
            self.register_buffer("x_mean", self.selected[1:2])

    adapter = AliasedAdapter()
    state = {name: value.clone() for name, value in adapter.state_dict().items()}
    with pytest.raises(subject.DirectMapInitializationError, match="forbidden"):
        subject.load_common_state_with_direct_map(adapter, state, torch=torch)


class FakeCuda:
    def __init__(self, events: list[str]) -> None:
        self.events = events
        self.states = [torch.tensor([3, 4], dtype=torch.uint8)]

    def get_rng_state_all(self) -> list[torch.Tensor]:
        self.events.append("cuda-get")
        return [state.clone() for state in self.states]

    def manual_seed_all(self, seed: int) -> None:
        self.events.append(f"cuda-seed:{seed}")
        self.states = [torch.tensor([5, seed % 251], dtype=torch.uint8)]


class FakeRandom:
    def __init__(self, owner: "FakeTorch") -> None:
        self.owner = owner

    def get_rng_state(self) -> torch.Tensor:
        self.owner.events.append("cpu-get")
        return self.owner.cpu_state.clone()


class FakeTorch:
    uint8 = torch.uint8

    def __init__(self) -> None:
        self.events: list[str] = []
        self.cpu_state = torch.tensor([1, 2], dtype=torch.uint8)
        self.random = FakeRandom(self)
        self.cuda = FakeCuda(self.events)

    def manual_seed(self, seed: int) -> None:
        self.events.append(f"cpu-seed:{seed}")
        self.cpu_state = torch.tensor([2, seed % 251], dtype=torch.uint8)


def test_rng_reset_precedes_construction_and_records_only_digests() -> None:
    fake = FakeTorch()

    def construct() -> str:
        fake.events.append("construct")
        return "runtime-and-adapter"

    result, proof = subject.reset_rng_then_construct(construct, torch=fake)

    assert result == "runtime-and-adapter"
    assert fake.events == [
        "cpu-get",
        "cuda-get",
        f"cpu-seed:{subject.SEED}",
        f"cuda-seed:{subject.SEED}",
        "cpu-get",
        "cuda-get",
        "construct",
    ]
    assert proof["visible_cuda_device_count"] == 1
    assert proof["lifecycle_boundary"] == "before-runtime-and-adapter-construction"
    assert_plain_metadata(proof)
    json.dumps(proof)


def test_rng_reset_rejects_seed_drift_and_visible_cuda_count_change() -> None:
    fake = FakeTorch()
    with pytest.raises(subject.DirectMapInitializationError, match="frozen seed"):
        subject.reset_training_rng(torch=fake, seed=subject.SEED + 1)

    class CountChangingCuda(FakeCuda):
        def manual_seed_all(self, seed: int) -> None:
            super().manual_seed_all(seed)
            self.states.append(torch.tensor([9], dtype=torch.uint8))

    fake = FakeTorch()
    fake.cuda = CountChangingCuda(fake.events)
    with pytest.raises(subject.DirectMapInitializationError, match="count changed"):
        subject.reset_training_rng(torch=fake)
