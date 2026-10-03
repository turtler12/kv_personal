from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

import pytest
import torch


HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("fresh_adapter_init", HERE / "fresh_adapter_init.py")
assert SPEC is not None and SPEC.loader is not None
fresh = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(fresh)


class FakePlan:
    def __init__(self, source_tokens: int = 1, target_tokens: int = 1) -> None:
        self.source_tokens = source_tokens
        self.target_tokens = target_tokens
        self.weight = torch.ones(target_tokens)

    def to_dense(self) -> torch.Tensor:
        return torch.full(
            (self.target_tokens, self.source_tokens),
            1.0 / self.source_tokens,
            dtype=torch.float32,
        )


class FakeRendering:
    @staticmethod
    def alignment_plan(source: dict[str, int], target: dict[str, int], device: str) -> FakePlan:
        assert device == "cpu"
        return FakePlan(source["tokens"], target["tokens"])


class FakeAdapter(torch.nn.Module):
    last_initialize: tuple[Any, float, int] | None = None

    def __init__(self, **dimensions: int) -> None:
        super().__init__()
        self.dimensions = dimensions
        self.weight = torch.nn.Parameter(torch.tensor([1.0], dtype=torch.float32))

    def initialize(
        self, captures: list[dict[str, torch.Tensor]], *, ridge: float, maximum_tokens: int
    ) -> list[dict[str, float | int]]:
        FakeAdapter.last_initialize = (captures, ridge, maximum_tokens)
        assert len(captures) == 16
        assert all(not row["source"].requires_grad for row in captures)
        return [
            {"layer": layer, "rows": 16, "normalized_mse": layer / 100.0}
            for layer in range(32)
        ]


def _pair(index: int) -> tuple[dict[str, Any], dict[str, Any]]:
    case_id = f"train-{index:02d}"
    source_ids = [100 + index, 300 + index]
    target_ids = [200 + index, 400 + index, 500 + index]
    source_geometry = {"tokens": 2, "side": "source"}
    target_geometry = {"tokens": 3, "side": "target"}
    source = torch.full((36, 2, 2048), index + 1.0, dtype=torch.float32)
    target = torch.full((32, 3, 6144), index + 2.0, dtype=torch.float32)
    binding = {
        "case_id": case_id,
        "article_sha256": f"{index + 1:064x}",
        "source_capture_sha256": f"{index + 101:064x}",
        "source_tensor_sha256": fresh._tensor_digest(source),
        "source_render_sha256": fresh._canonical(
            {"prefix_ids": source_ids, "geometry": source_geometry}
        ),
        "target_render_sha256": fresh._canonical(
            {"prefix_ids": target_ids, "geometry": target_geometry}
        ),
    }
    pair = {
        **binding,
        "study_split": "training",
        "source": source,
        "target": target,
        "source_geometry": source_geometry,
        "target_geometry": target_geometry,
        "source_prefix_ids": source_ids,
        "target_prefix_ids": target_ids,
        "target_native_prefix_proof": {
            "input_tokens": 3,
            "consumed_input_ids": target_ids,
            "input_ids_sha256": fresh._canonical([target_ids]),
            "resulting_cache_tokens": 3,
        },
    }
    return pair, binding


def _inventory() -> tuple[list[dict[str, Any]], list[dict[str, Any]], set[str]]:
    rows = [_pair(index) for index in range(16)]
    return [row[0] for row in rows], [row[1] for row in rows], {
        row[1]["case_id"] for row in rows
    }


def _initialize(
    monkeypatch: pytest.MonkeyPatch,
    pairs: list[dict[str, Any]],
    bindings: list[dict[str, Any]],
    train_ids: set[str],
) -> tuple[Any, dict[str, Any]]:
    monkeypatch.setattr(fresh, "EXPECTED_PARAMETERS", 1)
    return fresh.init_from_paired_captures(
        pairs,
        predeclared=bindings,
        training_case_ids=train_ids,
        adapter_class=FakeAdapter,
        rendering=FakeRendering,
        torch=torch,
    )


def test_valid_train_only_pairs_initialize_with_frozen_contract(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pairs, bindings, train_ids = _inventory()
    adapter, proof = _initialize(monkeypatch, pairs, bindings, train_ids)
    assert adapter.dimensions == fresh.DIMENSIONS
    assert proof["case_ids"] == [f"train-{index:02d}" for index in range(16)]
    assert proof["training_only"] is True
    assert proof["ridge"] == 0.01
    assert proof["maximum_tokens"] == 16_384
    assert proof["runtime_io_performed"] is False
    assert proof["quality_certified"] is False
    assert len(proof["reports"]) == 32
    assert FakeAdapter.last_initialize is not None
    captures, ridge, maximum_tokens = FakeAdapter.last_initialize
    assert ridge == 0.01 and maximum_tokens == 16_384
    assert len(captures) == 16
    assert tuple(captures[0]["source"].shape) == (36, 3, 2048)
    assert fresh.EXPECTED_PARAMETERS == 1
    assert (
        32
        * (
            2 * 2048 * 256
            + 256 * 6144
            + 6144
            + 256 * 64
            + 64 * 6144
            + 2 * 8 * 256
            + 2 * 256
        )
        == 97_337_344
    )


@pytest.mark.parametrize(
    "mutation",
    [
        "dev",
        "duplicate",
        "not_train",
        "article_binding",
        "source_hash",
        "render_binding",
        "teacher_proof",
        "nonfinite",
        "source_shape",
        "target_shape",
        "geometry",
    ],
)
def test_hostile_inventory_and_tensor_mutations_fail_closed(
    monkeypatch: pytest.MonkeyPatch, mutation: str
) -> None:
    pairs, bindings, train_ids = _inventory()
    if mutation == "dev":
        pairs[0]["study_split"] = "validation"
    elif mutation == "duplicate":
        bindings[1] = dict(bindings[0])
        pairs[1] = dict(pairs[0])
    elif mutation == "not_train":
        train_ids.remove(pairs[0]["case_id"])
    elif mutation == "article_binding":
        pairs[0]["article_sha256"] = "f" * 64
    elif mutation == "source_hash":
        pairs[0]["source"][0, 0, 0] += 1
    elif mutation == "render_binding":
        pairs[0]["source_prefix_ids"] = [999]
    elif mutation == "teacher_proof":
        pairs[0]["target_native_prefix_proof"]["resulting_cache_tokens"] = 2
    elif mutation == "nonfinite":
        pairs[0]["target"][0, 0, 0] = float("nan")
    elif mutation == "source_shape":
        pairs[0]["source"] = torch.zeros((35, 2, 2048), dtype=torch.float32)
    elif mutation == "target_shape":
        pairs[0]["target"] = torch.zeros((32, 3, 6143), dtype=torch.float32)
    else:
        pairs[0]["source_geometry"] = {"tokens": 3, "side": "source"}
        pairs[0]["source_render_sha256"] = fresh._canonical(
            {"prefix_ids": [100, 300], "geometry": pairs[0]["source_geometry"]}
        )
        bindings[0]["source_render_sha256"] = pairs[0]["source_render_sha256"]
    with pytest.raises(fresh.FreshAdapterInitError):
        _initialize(monkeypatch, pairs, bindings, train_ids)


def test_adapter_parameter_inventory_and_ridge_report_fail_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pairs, bindings, train_ids = _inventory()
    monkeypatch.setattr(fresh, "EXPECTED_PARAMETERS", 2)
    with pytest.raises(fresh.FreshAdapterInitError, match="parameter count"):
        fresh.init_from_paired_captures(
            pairs,
            predeclared=bindings,
            training_case_ids=train_ids,
            adapter_class=FakeAdapter,
            rendering=FakeRendering,
            torch=torch,
        )

    class BadReportAdapter(FakeAdapter):
        def initialize(self, *_args: Any, **_kwargs: Any) -> list[dict[str, Any]]:
            return [{"layer": 0, "rows": 16, "normalized_mse": float("nan")}]

    monkeypatch.setattr(fresh, "EXPECTED_PARAMETERS", 1)
    with pytest.raises(fresh.FreshAdapterInitError, match="report"):
        fresh.init_from_paired_captures(
            pairs,
            predeclared=bindings,
            training_case_ids=train_ids,
            adapter_class=BadReportAdapter,
            rendering=FakeRendering,
            torch=torch,
        )
