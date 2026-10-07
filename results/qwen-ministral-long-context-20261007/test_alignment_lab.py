"""CPU-only tests for the laboratory sparse overlap adapter."""

from __future__ import annotations

import random
import sys
from pathlib import Path
from unittest.mock import patch

import pytest
import torch


HERE = Path(__file__).resolve().parent
REPOSITORY = HERE.parents[1]
sys.path.insert(0, str(REPOSITORY / "research"))
sys.path.insert(0, str(HERE))

from alignment_lab import (  # noqa: E402
    SEMANTIC_IDENTITY,
    apply_lab_alignment,
    build_alignment,
    select_alignment_range,
    select_alignment_rows,
)
from tokenization import boundary_alignment  # noqa: E402


def _dense_oracle(source, target):
    matrix = torch.zeros(len(target), len(source), dtype=torch.float32)
    duplicate_count = {span: source.count(span) for span in set(source)}
    for target_row, (target_start, target_end) in enumerate(target):
        overlaps = [
            max(0, min(target_end, source_end) - max(target_start, source_start))
            / duplicate_count[(source_start, source_end)]
            for source_start, source_end in source
        ]
        total = sum(overlaps)
        if total:
            matrix[target_row] = torch.tensor(overlaps, dtype=torch.float32) / total
    return matrix


def _partition(length: int, rng: random.Random):
    cuts = sorted(rng.sample(range(1, length), rng.randrange(length)))
    points = [0, *cuts, length]
    return list(zip(points, points[1:]))


def test_nonce_overlap_retains_constituent_signals_and_reports_crossing() -> None:
    source = [(0, 5), (5, 7), (7, 9), (9, 10)]
    target = [(0, 6), (6, 10)]
    plan = build_alignment(source, target, text_length=10)

    assert boundary_alignment(source, target) == [0, 3]
    assert plan.sparse.target_index.tolist() == [0, 0, 1, 1, 1]
    assert plan.sparse.source_index.tolist() == [0, 1, 1, 2, 3]
    torch.testing.assert_close(
        plan.sparse.weight,
        torch.tensor([5 / 6, 1 / 6, 1 / 4, 1 / 2, 1 / 4]),
    )
    one_hot = torch.eye(4)
    overlapped = apply_lab_alignment(one_hot, plan)
    baseline = one_hot[boundary_alignment(source, target)]
    assert torch.count_nonzero(overlapped[0]).item() == 2
    assert torch.count_nonzero(overlapped[1]).item() == 3
    assert torch.count_nonzero(baseline[0]).item() == 1
    assert torch.count_nonzero(baseline[1]).item() == 1
    assert plan.diagnostics.edge_count == 5
    assert plan.diagnostics.max_degree == 3
    assert plan.diagnostics.crossing_right_boundary_rows == (0,)
    assert SEMANTIC_IDENTITY["version"] == 1


def test_random_partitions_match_small_dense_oracle_with_duplicate_sources() -> None:
    rng = random.Random(7713)
    for _ in range(50):
        length = rng.randint(1, 24)
        source = _partition(length, rng)
        source = [span for item in source for span in ([item, item] if rng.random() < .3 else [item])]
        target = _partition(length, rng)
        plan = build_alignment(source, target, text_length=length)
        torch.testing.assert_close(plan.sparse.to_dense(), _dense_oracle(source, target))


def test_row_selection_reorders_repeats_and_matches_full_then_select() -> None:
    plan = build_alignment(
        [(0, 2), (2, 5), (5, 8)],
        [(0, 1), (1, 4), (4, 8)],
        text_length=8,
    )
    features = torch.randn(2, 3, 5, requires_grad=True)
    full = apply_lab_alignment(features, plan)
    rows = [2, 0, 2, 1]
    selected = select_alignment_rows(plan, rows)
    torch.testing.assert_close(apply_lab_alignment(features, selected), full[..., rows, :])
    ranged = select_alignment_range(plan, 1, 3)
    torch.testing.assert_close(apply_lab_alignment(features, ranged), full[..., 1:3, :])


def test_repeated_lab_selections_use_cached_offsets_without_recounting() -> None:
    plan = build_alignment(
        [(index, index + 1) for index in range(64)],
        [(index, index + 4) for index in range(0, 64, 4)],
        text_length=64,
    )
    features = torch.randn(64, 3)
    full = apply_lab_alignment(features, plan)
    expected_subset = full[[11, 2, 11, 7]]
    expected_range = full[3:13]

    with (
        patch.object(
            torch,
            "bincount",
            side_effect=AssertionError("selection recounted target rows"),
        ),
        patch.object(
            torch.Tensor,
            "detach",
            side_effect=AssertionError("selection inspected full target_index"),
        ),
    ):
        for _ in range(5):
            subset = select_alignment_rows(plan, [11, 2, 11, 7])
            ranged = select_alignment_range(plan, 3, 13)
            raw_subset = select_alignment_rows(plan.sparse, [11, 2, 11, 7])
            raw_range = select_alignment_range(plan.sparse, 3, 13)

    torch.testing.assert_close(apply_lab_alignment(features, subset), expected_subset)
    torch.testing.assert_close(apply_lab_alignment(features, ranged), expected_range)
    torch.testing.assert_close(apply_lab_alignment(features, raw_subset), expected_subset)
    torch.testing.assert_close(apply_lab_alignment(features, raw_range), expected_range)


def test_chunked_application_and_input_gradients_match_dense_oracle() -> None:
    source = [(0, 2), (2, 5), (5, 7), (7, 11)]
    target = [(0, 4), (4, 6), (6, 11)]
    plan = build_alignment(source, target, text_length=11)
    sparse_input = torch.randn(2, 4, 6, requires_grad=True)
    dense_input = sparse_input.detach().clone().requires_grad_(True)
    sparse = apply_lab_alignment(sparse_input, plan, edge_chunk_size=1)
    torch.testing.assert_close(
        sparse, apply_lab_alignment(sparse_input, plan, edge_chunk_size=99)
    )
    dense = torch.einsum("ts,...sf->...tf", _dense_oracle(source, target), dense_input)
    torch.testing.assert_close(sparse, dense, rtol=1e-5, atol=1e-6)
    gradient = torch.randn_like(sparse)
    sparse.backward(gradient)
    dense.backward(gradient)
    torch.testing.assert_close(sparse_input.grad, dense_input.grad, rtol=1e-5, atol=1e-6)


def test_unequal_zero_width_fragments_use_explicit_target_fallback_only() -> None:
    source = [(0, 1), (1, 1), (1, 2), (2, 2), (2, 3)]
    target = [(0, 1), (1, 2), (2, 3)]
    plan = build_alignment(source, target, text_length=3)
    assert plan.sparse.source_index.tolist() == [0, 2, 4]
    assert 1 not in plan.sparse.source_index.tolist()
    assert 3 not in plan.sparse.source_index.tolist()
    assert plan.diagnostics.zero_width_fallback_rows == ()

    target_with_fragment = [(0, 1), (1, 1), (1, 2), (2, 3)]
    fragmented = build_alignment(source, target_with_fragment, text_length=3)
    assert fragmented.diagnostics.zero_width_fallback_rows == (1,)
    assert fragmented.sparse.source_index.tolist() == [0, 1, 2, 4]


@pytest.mark.parametrize(
    ("source", "target", "length", "message"),
    [
        ([(0, 2), (1, 3)], [(0, 3)], 3, "non-overlapping"),
        ([(1, 3), (0, 1)], [(0, 3)], 3, "monotonic"),
        ([(0, 4)], [(0, 3)], 3, "outside"),
        ([(0, 1), (2, 3)], [(0, 3)], 3, "unsupported gap"),
        ([(0, 3)], [(0, 1), (2, 3)], 3, "unsupported gap"),
        ([(0, 0)], [(0, 0)], 1, "do not cover"),
        ([(False, 1)], [(0, 1)], 1, "integers"),
    ],
)
def test_malformed_bounds_and_unsupported_geometry_are_rejected(
    source, target, length, message
) -> None:
    with pytest.raises(ValueError, match=message):
        build_alignment(source, target, text_length=length)


def test_selection_validation() -> None:
    plan = build_alignment([(0, 2)], [(0, 1), (1, 2)], text_length=2)
    for rows in ([True], [-1], [2]):
        with pytest.raises(ValueError):
            select_alignment_rows(plan, rows)
    with pytest.raises(ValueError):
        select_alignment_range(plan, 2, 1)


def test_long_input_stays_sparse_and_application_never_converts_to_dense() -> None:
    length = 20_000
    source = [(index, index + 1) for index in range(length)]
    target = [(index, min(index + 5, length)) for index in range(0, length, 5)]
    plan = build_alignment(source, target, text_length=length)
    assert plan.sparse.weight.numel() == length
    assert plan.sparse.weight.numel() < plan.sparse.target_tokens * plan.sparse.source_tokens / 1000
    features = torch.randn(length, 2)
    with patch.object(type(plan.sparse), "to_dense", side_effect=AssertionError("dense path")):
        output = apply_lab_alignment(features, plan, edge_chunk_size=37)
    assert output.shape == (len(target), 2)
