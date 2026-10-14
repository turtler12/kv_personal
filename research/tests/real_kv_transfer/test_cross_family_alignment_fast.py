"""Regression tests for sparse cross-family token alignment."""

from __future__ import annotations

import inspect
import random
from unittest.mock import patch

import pytest
import torch
from router.research.real_kv_transfer.cross_family_alignment import (
    token_overlap_weights,
)
from router.research.real_kv_transfer.cross_family_alignment_fast import (
    SparseTokenAlignment,
    apply_alignment,
    token_overlap_plan,
)


def _reference(source, target, text_length: int) -> torch.Tensor:
    return torch.tensor(
        token_overlap_weights(source, target, text_length=text_length),
        dtype=torch.float32,
    ).reshape(len(target), len(source))


def _partition(length: int, rng: random.Random) -> list[tuple[int, int]]:
    cuts = sorted(rng.sample(range(1, length), rng.randrange(length)))
    points = [0, *cuts, length]
    return list(zip(points, points[1:]))


def _duplicate_some(
    spans: list[tuple[int, int]], rng: random.Random
) -> list[tuple[int, int]]:
    result: list[tuple[int, int]] = []
    for span in spans:
        result.extend([span] * (2 if rng.random() < 0.35 else 1))
    return result


def test_plan_matches_dense_reference_for_adversarial_offsets() -> None:
    cases = [
        ([(0, 2), (2, 4)], [(0, 4)], 4),
        ([(0, 4)], [(0, 1), (1, 4)], 4),
        ([(0, 2), (0, 2), (2, 4)], [(0, 4), (0, 4)], 4),
        ([(0, 3), (2, 4)], [(0, 4), (2, 4)], 4),
        ([(0, 2), (0, 2), (1, 2)], [(0, 2), (1, 2)], 2),
        (
            [(0, 0), (0, 1), (1, 1), (1, 3), (1, 3), (3, 3)],
            [(0, 0), (0, 2), (2, 2), (2, 3), (3, 3)],
            3,
        ),
        ([], [], 0),
    ]
    for source, target, text_length in cases:
        dense = _reference(source, target, text_length)
        plan = token_overlap_plan(source, target, text_length=text_length)
        torch.testing.assert_close(plan.to_dense(), dense, rtol=0, atol=0)
        expected_edges = torch.nonzero(dense > 0, as_tuple=False)
        assert torch.equal(plan.target_index, expected_edges[:, 0])
        assert torch.equal(plan.source_index, expected_edges[:, 1])
        assert plan.weight.dtype == torch.float32
        assert plan.target_index.dtype == plan.source_index.dtype == torch.long


def test_randomized_plans_outputs_and_input_gradients_match_dense_reference() -> None:
    rng = random.Random(4137)
    max_output_difference = 0.0
    max_gradient_difference = 0.0
    for _ in range(50):
        text_length = rng.randint(1, 18)
        source = _duplicate_some(_partition(text_length, rng), rng)
        target = _duplicate_some(_partition(text_length, rng), rng)
        special_count = rng.randrange(4)
        source = [(0, 0)] * special_count + source
        target = [(0, 0)] * special_count + target

        dense = _reference(source, target, text_length)
        plan = token_overlap_plan(source, target, text_length=text_length)
        torch.testing.assert_close(plan.to_dense(), dense, rtol=0, atol=0)

        sparse_input = torch.randn(2, 3, len(source), 5, requires_grad=True)
        dense_input = sparse_input.detach().clone().requires_grad_(True)
        sparse_output = apply_alignment(sparse_input, plan, edge_chunk_size=3)
        dense_output = torch.einsum(
            "ts,...sf->...tf", dense.to(dtype=dense_input.dtype), dense_input
        )
        output_difference = float(
            (sparse_output - dense_output).detach().abs().max()
        )
        max_output_difference = max(max_output_difference, output_difference)
        torch.testing.assert_close(sparse_output, dense_output, rtol=1e-5, atol=1e-6)

        gradient = torch.randn_like(sparse_output)
        sparse_output.backward(gradient)
        dense_output.backward(gradient)
        assert sparse_input.grad is not None and dense_input.grad is not None
        gradient_difference = float(
            (sparse_input.grad - dense_input.grad).abs().max()
        )
        max_gradient_difference = max(max_gradient_difference, gradient_difference)
        torch.testing.assert_close(
            sparse_input.grad, dense_input.grad, rtol=1e-5, atol=1e-6
        )

    assert max_output_difference <= 1e-5
    assert max_gradient_difference <= 1e-5


@pytest.mark.parametrize(
    ("source", "target", "text_length", "message"),
    [
        ([(0, 3), (1, 2)], [(0, 3)], 3, "monotonic"),
        ([(2, 4), (0, 2)], [(0, 4)], 4, "monotonic"),
        ([(0, 5)], [(0, 4)], 4, "outside"),
        ([(0, 2)], [(0, 3)], 3, "not completely covered"),
        ([(0, 1), (2, 3)], [(0, 3)], 3, "not completely covered"),
        ([(0, 2), (1, 2), (3, 4)], [(0, 4)], 4, "not completely covered"),
        ([(0, 2)], [(0, 0), (0, 2)], 2, "same number.*special-token"),
        ([], [], 1, "non-empty text"),
    ],
)
def test_plan_preserves_dense_reference_validation(
    source, target, text_length: int, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        token_overlap_plan(source, target, text_length=text_length)


@pytest.mark.parametrize(
    ("source", "target", "text_length"),
    [
        ([(0, 1)], [(0, 1)], True),
        ([(0, 1)], [(0, 1)], -1),
        ([(0, 1, 2)], [(0, 1)], 2),
        ([(False, 1)], [(0, 1)], 1),
        ([(0, 1.5)], [(0, 1)], 2),
        ([(0, 2)], [(0, 2), (0, 1)], 2),
    ],
)
def test_plan_and_dense_reference_reject_the_same_invalid_geometry(
    source, target, text_length
) -> None:
    with pytest.raises(ValueError) as dense_error:
        token_overlap_weights(source, target, text_length=text_length)
    with pytest.raises(ValueError) as sparse_error:
        token_overlap_plan(source, target, text_length=text_length)
    assert str(sparse_error.value) == str(dense_error.value)


def test_random_overlaps_match_independent_character_mass_oracle_and_gradients() -> None:
    rng = random.Random(727)
    for _ in range(50):
        length = rng.randint(2, 18)
        source = [(0, 0)]
        end = 0
        for start in range(length):
            end = rng.randint(max(end, start + 1), length)
            source.extend([(start, end)] * rng.randint(1, 3))
        source.insert(len(source) // 2, (0, 0))
        target = [(0, 0)]
        end = 0
        for start in range(length):
            end = rng.randint(max(end, start + 1), length)
            target.append((start, end))
        target.append((length, length))

        # Independent, deliberately slow character-wise oracle for small spans.
        oracle = torch.zeros(len(target), len(source), dtype=torch.float64)
        source_special = iter(i for i, (a, b) in enumerate(source) if a == b)
        for row, (a, b) in enumerate(target):
            if a == b:
                oracle[row, next(source_special)] = 1
                continue
            for char in range(a, b):
                covering = [i for i, (s, e) in enumerate(source) if s <= char < e]
                for i in covering:
                    oracle[row, i] += 1 / len(covering) / (b - a)
        plan = token_overlap_plan(source, target, text_length=length)
        torch.testing.assert_close(plan.to_dense().double(), oracle, rtol=1e-6, atol=1e-7)
        torch.testing.assert_close(_reference(source, target, length), plan.to_dense(), rtol=0, atol=0)
        features = torch.randn(2, len(source), 3, dtype=torch.float64, requires_grad=True)
        actual = apply_alignment(features, plan, edge_chunk_size=7)
        expected = torch.einsum("ts,bsf->btf", oracle, features)
        torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-7)
        actual_grad, = torch.autograd.grad(actual.sum(), features)
        expected_grad, = torch.autograd.grad(expected.sum(), features)
        torch.testing.assert_close(actual_grad, expected_grad, rtol=1e-6, atol=1e-7)


def test_apply_alignment_supports_empty_target_and_validates_inputs() -> None:
    empty = token_overlap_plan([], [], text_length=0)
    features = torch.randn(2, 0, 4)
    assert apply_alignment(features, empty).shape == (2, 0, 4)

    plan = token_overlap_plan([(0, 2)], [(0, 2)], text_length=2)
    with pytest.raises(ValueError, match="at least two dimensions"):
        apply_alignment(torch.ones(1), plan)
    with pytest.raises(ValueError, match="source dimension"):
        apply_alignment(torch.ones(2, 3), plan)
    with pytest.raises(ValueError, match="positive integer"):
        apply_alignment(torch.ones(1, 3), plan, edge_chunk_size=0)


def test_plan_to_moves_all_tensors_and_dataclass_rejects_bad_layout() -> None:
    plan = token_overlap_plan([(0, 2)], [(0, 2)], text_length=2).to("cpu")
    assert plan.target_index.device.type == "cpu"
    assert plan.source_index.device.type == "cpu"
    assert plan.weight.device.type == "cpu"
    with pytest.raises(TypeError, match="torch.long"):
        SparseTokenAlignment(
            torch.tensor([0], dtype=torch.int32),
            torch.tensor([0]),
            torch.tensor([1.0]),
            1,
            1,
        )


def test_optimized_path_never_calls_dense_conversion_and_chunks_edges() -> None:
    source = [(index, index + 1) for index in range(20)]
    target = [(index, index + 5) for index in range(0, 20, 5)]
    plan = token_overlap_plan(source, target, text_length=20)
    features = torch.randn(2, len(source), 4)

    import router.research.real_kv_transfer.cross_family_alignment_fast as fast

    original = fast._gather_edge_chunk
    observed_chunk_sizes: list[int] = []

    def tracked_gather(tensor: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
        observed_chunk_sizes.append(indices.numel())
        return original(tensor, indices)

    with (
        patch.object(SparseTokenAlignment, "to_dense", side_effect=AssertionError),
        patch.object(fast, "_gather_edge_chunk", side_effect=tracked_gather),
    ):
        result = apply_alignment(features, plan, edge_chunk_size=4)

    assert result.shape == (2, len(target), 4)
    assert observed_chunk_sizes
    assert max(observed_chunk_sizes) <= 4
    source_text = inspect.getsource(token_overlap_plan)
    assert "to_dense" not in source_text
    assert "token_overlap_weights" not in source_text


def test_degree_buckets_group_rows_without_exceeding_edge_chunk_size() -> None:
    plan = token_overlap_plan(
        [(index, index + 1) for index in range(10)],
        [(0, 1), (1, 2), (2, 4), (4, 6), (6, 10)],
        text_length=10,
    )
    features = torch.randn(3, 10, 4)

    import router.research.real_kv_transfer.cross_family_alignment_fast as fast

    original = fast._gather_edge_chunk
    observed_chunk_sizes: list[int] = []

    def tracked_gather(tensor: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
        observed_chunk_sizes.append(indices.numel())
        return original(tensor, indices)

    with patch.object(fast, "_gather_edge_chunk", side_effect=tracked_gather):
        apply_alignment(features, plan, edge_chunk_size=4)

    assert observed_chunk_sizes == [2, 4, 4]


def test_application_is_repeatable_and_does_not_use_atomic_index_add() -> None:
    plan = token_overlap_plan(
        [(index, index + 1) for index in range(12)],
        [(0, 5), (5, 12)],
        text_length=12,
    )
    features = torch.randn(2, 12, 7)
    first = apply_alignment(features, plan, edge_chunk_size=3)
    second = apply_alignment(features, plan, edge_chunk_size=3)
    torch.testing.assert_close(first, second, rtol=0, atol=0)
    source_text = inspect.getsource(apply_alignment)
    assert "index_add" not in source_text
    assert "scatter" not in source_text
    assert "bincount" not in source_text
    assert "index_copy_" in source_text


def test_plan_constructed_on_another_device_places_group_indices_there() -> None:
    # Meta tests placement without launching work on the occupied MPS device.
    from router.research.real_kv_transfer.cross_family_alignment_fast import SparseTokenAlignment
    plan = SparseTokenAlignment(
        torch.empty(3, dtype=torch.long, device="meta"),
        torch.empty(3, dtype=torch.long, device="meta"),
        torch.empty(3, dtype=torch.float32, device="meta"),
        2, 3, (1, 2),
    )
    assert plan._degree_buckets is not None
    for bucket in plan._degree_buckets:
        assert bucket.target_index.device == plan.weight.device
        assert bucket.edge_index.device == plan.weight.device
    with pytest.raises(ValueError, match="share the plan device"):
        SparseTokenAlignment(torch.tensor([0, 1, 1]), torch.tensor([0, 1, 2]),
                             torch.ones(3), 2, 3, (1, 2), plan._degree_buckets)
