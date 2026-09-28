from __future__ import annotations

import ast
import copy
import inspect
from collections.abc import Mapping
from typing import Any

import pytest
import torch

from router.research.real_kv_transfer import mesh_rendering
from router.research.real_kv_transfer.mesh_adapter import (
    DirectedAdapter,
    PositionAwareAdapter,
    map_content,
    map_content_layers,
)
from router.research.real_kv_transfer.mesh_alignment_fast import (
    sparse_alignment_plan,
    sparse_map_content,
    sparse_map_content_layers,
)
from router.research.real_kv_transfer.mesh_rendering import alignment_matrix, alignment_plan


torch.set_num_threads(1)


def _region(
    name: str,
    kind: str,
    length: int,
    pieces: list[tuple[int, int, int]],
    points: list[tuple[int, float, float]] | None = None,
) -> dict[str, Any]:
    return {
        "name": name,
        "kind": kind,
        "char_start": 0,
        "char_end": length,
        "token_pieces": [
            {"token": token, "start": start, "end": end}
            for token, start, end in pieces
        ],
        "added_points": [
            {
                "token": token,
                "anchor": anchor,
                "group_position": position,
                "group_count": len(points or []),
            }
            for token, anchor, position in points or []
        ],
    }


def _geometry(token_count: int, *regions: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "schema_version": "mesh-render-geometry/v1",
        "token_count": token_count,
        "region_count": len(regions),
        "regions": [dict(region) for region in regions],
    }


def _cases() -> list[tuple[str, dict[str, Any], dict[str, Any]]]:
    return [
        (
            "split-merge-unicode-name",
            _geometry(2, _region("文档🙂", "semantic", 6, [(0, 0, 2), (1, 2, 6)])),
            _geometry(3, _region("文档🙂", "semantic", 6, [(0, 0, 1), (1, 1, 4), (2, 4, 6)])),
        ),
        (
            "unsorted-overlapping-duplicates",
            _geometry(
                4,
                _region(
                    "document",
                    "semantic",
                    8,
                    [(2, 4, 8), (0, 0, 4), (3, 2, 6), (1, 0, 4)],
                ),
            ),
            _geometry(
                4,
                _region(
                    "document",
                    "semantic",
                    8,
                    [(2, 5, 8), (0, 1, 5), (3, 0, 1), (1, 3, 7)],
                ),
            ),
        ),
        (
            "native-wrapper-normalization-and-crossing",
            _geometry(
                3,
                _region("document", "semantic", 4, [(0, 0, 4), (2, 0, 1)]),
                _region("wrapper", "wrapper", 10, [(1, 0, 5), (2, 5, 10)]),
            ),
            _geometry(
                4,
                _region("document", "semantic", 4, [(0, 0, 2), (1, 2, 4), (3, 3, 4)]),
                _region("wrapper", "wrapper", 20, [(2, 0, 15), (3, 15, 20)]),
            ),
        ),
        (
            "fallback-and-added-anchor-tie",
            _geometry(
                3,
                _region("document", "semantic", 4, [(0, 0, 4)]),
                _region(
                    "wrapper",
                    "wrapper",
                    8,
                    [],
                    [(2, 0.5, 0.5), (1, 0.5, 0.5)],
                ),
            ),
            _geometry(
                3,
                _region("document", "semantic", 4, [(0, 0, 4)]),
                _region("wrapper", "wrapper", 16, [(1, 0, 4)], [(2, 0.5, 0.5)]),
            ),
        ),
    ]


def _assert_plan_equal(
    source: Mapping[str, Any], target: Mapping[str, Any]
) -> tuple[mesh_rendering.AlignmentPlan, mesh_rendering.AlignmentPlan]:
    expected = alignment_plan(source, target)
    actual = sparse_alignment_plan(source, target)
    assert torch.equal(actual.target_index, expected.target_index)
    assert torch.equal(actual.source_index, expected.source_index)
    weight_difference = float((actual.weight - expected.weight).abs().max())
    geometry_difference = float((actual.edge_geometry - expected.edge_geometry).abs().max())
    torch.testing.assert_close(
        actual.weight,
        expected.weight,
        rtol=1e-5,
        atol=1e-6,
        msg=lambda message: f"{message}\nmax weight difference={weight_difference}",
    )
    torch.testing.assert_close(
        actual.edge_geometry,
        expected.edge_geometry,
        rtol=1e-5,
        atol=1e-6,
        msg=lambda message: f"{message}\nmax geometry difference={geometry_difference}",
    )
    dense_difference = float((actual.to_dense() - alignment_matrix(source, target)).abs().max())
    assert dense_difference <= 1e-6, f"max dense difference={dense_difference}"
    return expected, actual


@pytest.mark.parametrize("_name,source,target", _cases(), ids=lambda value: value if isinstance(value, str) else None)
def test_sparse_plan_regresses_frozen_matrix_and_features(
    _name: str, source: dict[str, Any], target: dict[str, Any]
) -> None:
    _assert_plan_equal(source, target)


@pytest.mark.parametrize("adapter_type", [DirectedAdapter, PositionAwareAdapter], ids=["v1", "v2"])
@pytest.mark.parametrize("zero_source", [False, True], ids=["random-source", "source-zero-control"])
def test_sparse_mapping_preserves_outputs_and_source_gradients(
    adapter_type: type[DirectedAdapter], zero_source: bool
) -> None:
    source_geometry, target_geometry = _cases()[2][1:]
    reference, sparse = _assert_plan_equal(source_geometry, target_geometry)
    torch.manual_seed(20260928)
    adapter = adapter_type(2, 3, 2, 4, rank=5, residual_rank=2)
    with torch.no_grad():
        for parameter in adapter.parameters():
            parameter.normal_(std=0.15)
        adapter.x_scale.uniform_(0.5, 1.5)
        adapter.y_scale.uniform_(0.5, 1.5)
    source = torch.zeros(2, reference.source_tokens, 3) if zero_source else torch.randn(2, reference.source_tokens, 3)
    reference_source = source.clone().requires_grad_()
    sparse_source = source.clone().requires_grad_()
    expected = map_content(adapter, reference_source, reference)
    actual = sparse_map_content(adapter, sparse_source, sparse, edge_chunk_size=2)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
    upstream = torch.randn_like(expected)
    expected_gradient = torch.autograd.grad((expected * upstream).sum(), reference_source)[0]
    actual_gradient = torch.autograd.grad((actual * upstream).sum(), sparse_source)[0]
    torch.testing.assert_close(actual_gradient, expected_gradient, rtol=1e-5, atol=1e-6)

    reference_layer_source = source.clone().requires_grad_()
    sparse_layer_source = source.clone().requires_grad_()
    expected_layers = map_content_layers(adapter, reference_layer_source, reference)
    actual_layers = sparse_map_content_layers(
        adapter, sparse_layer_source, sparse, edge_chunk_size=2
    )
    assert len(actual_layers) == len(expected_layers)
    for expected_layer, actual_layer in zip(expected_layers, actual_layers, strict=True):
        torch.testing.assert_close(actual_layer, expected_layer, rtol=1e-5, atol=1e-6)
    layer_upstream = tuple(torch.randn_like(layer) for layer in expected_layers)
    expected_objective = (expected_layers[0] * layer_upstream[0]).sum()
    actual_objective = (actual_layers[0] * layer_upstream[0]).sum()
    for expected_layer, actual_layer, gradient in zip(
        expected_layers[1:], actual_layers[1:], layer_upstream[1:], strict=True
    ):
        expected_objective = expected_objective + (expected_layer * gradient).sum()
        actual_objective = actual_objective + (actual_layer * gradient).sum()
    expected_layer_gradient = torch.autograd.grad(
        expected_objective,
        reference_layer_source,
    )[0]
    actual_layer_gradient = torch.autograd.grad(
        actual_objective,
        sparse_layer_source,
    )[0]
    torch.testing.assert_close(
        actual_layer_gradient, expected_layer_gradient, rtol=1e-5, atol=1e-6
    )


def test_sparse_builder_never_calls_or_allocates_dense_alignment(monkeypatch: pytest.MonkeyPatch) -> None:
    source, target = _cases()[1][1:]
    target_count = int(target["token_count"])
    source_count = int(source["token_count"])

    def reject_reference(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("dense reference called")

    monkeypatch.setattr(mesh_rendering, "alignment_matrix", reject_reference)
    monkeypatch.setattr(mesh_rendering, "alignment_plan", reject_reference)
    original_zeros = torch.zeros

    def guarded_zeros(*args: Any, **kwargs: Any) -> torch.Tensor:
        shape = args[0] if args else kwargs.get("size")
        if shape == (target_count, source_count):
            raise AssertionError("dense target-by-source allocation")
        return original_zeros(*args, **kwargs)

    monkeypatch.setattr(torch, "zeros", guarded_zeros)
    sparse_alignment_plan(source, target)

    tree = ast.parse(inspect.getsource(sparse_alignment_plan))
    called_names = {
        node.func.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    }
    assert "alignment_matrix" not in called_names
    assert "alignment_plan" not in called_names


@pytest.mark.parametrize("adapter_type", [DirectedAdapter, PositionAwareAdapter], ids=["v1", "v2"])
def test_sparse_mapping_wrappers_never_reconstruct_dense_plan(
    monkeypatch: pytest.MonkeyPatch, adapter_type: type[DirectedAdapter]
) -> None:
    source_geometry, target_geometry = _cases()[0][1:]
    plan = sparse_alignment_plan(source_geometry, target_geometry)
    adapter = adapter_type(1, 2, 1, 3, rank=4, residual_rank=2)
    source = torch.randn(1, plan.source_tokens, 2)

    def reject_dense(_plan: mesh_rendering.AlignmentPlan) -> torch.Tensor:
        raise AssertionError("dense alignment reconstructed")

    monkeypatch.setattr(mesh_rendering.AlignmentPlan, "to_dense", reject_dense)
    output = sparse_map_content(adapter, source, plan, edge_chunk_size=1)
    layers = sparse_map_content_layers(adapter, source, plan, edge_chunk_size=1)
    assert output.shape == (1, plan.target_tokens, 3)
    assert len(layers) == 1 and layers[0].shape == (plan.target_tokens, 3)


@pytest.mark.parametrize(
    "mutation",
    [
        "schema",
        "region-names",
        "region-kind",
        "semantic-length",
        "source-index",
        "target-index",
        "missing-target",
        "empty-source",
        "nonfinite-added-anchor",
    ],
)
def test_sparse_builder_matches_reference_validation(mutation: str) -> None:
    source = _geometry(1, _region("document", "semantic", 4, [(0, 0, 4)]))
    target = copy.deepcopy(source)
    if mutation == "schema":
        source["schema_version"] = "wrong"
    elif mutation == "region-names":
        target["regions"][0]["name"] = "other"
    elif mutation == "region-kind":
        target["regions"][0]["kind"] = "wrapper"
    elif mutation == "semantic-length":
        target["regions"][0]["char_end"] = 5
    elif mutation == "source-index":
        source["regions"][0]["token_pieces"][0]["token"] = 1
    elif mutation == "target-index":
        target["regions"][0]["token_pieces"][0]["token"] = 1
    elif mutation == "missing-target":
        target["regions"][0]["token_pieces"] = []
    elif mutation == "empty-source":
        source["regions"][0]["token_pieces"] = []
    elif mutation == "nonfinite-added-anchor":
        source["regions"][0]["added_points"] = [
            {"token": 0, "anchor": float("nan"), "group_position": 0.5}
        ]

    with pytest.raises(Exception) as reference_error:
        alignment_plan(source, target)
    with pytest.raises(type(reference_error.value), match=".*") as sparse_error:
        sparse_alignment_plan(source, target)
    assert str(sparse_error.value) == str(reference_error.value)
