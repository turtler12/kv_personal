"""Tests for tokenizer-independent cross-family token alignment."""

from __future__ import annotations

import pytest
import torch
from router.research.real_kv_transfer.cross_family_alignment import (
    align_token_features,
    token_overlap_weights,
    token_right_edge_weights,
)


def test_overlap_weights_support_target_merges_and_splits() -> None:
    merged = token_overlap_weights(
        [(0, 2), (2, 4)], [(0, 4)], text_length=4
    )
    split = token_overlap_weights(
        [(0, 4)], [(0, 1), (1, 4)], text_length=4
    )
    assert merged == [[0.5, 0.5]]
    assert split == [[1.0], [1.0]]


def test_duplicate_source_spans_share_weight_and_rows_are_normalized() -> None:
    weights = token_overlap_weights(
        [(0, 2), (0, 2), (2, 4)], [(0, 4)], text_length=4
    )
    assert weights[0] == pytest.approx([0.25, 0.25, 0.5])
    assert sum(weights[0]) == pytest.approx(1.0)


@pytest.mark.parametrize(
    ("source", "target", "expected"),
    [
        # Observed byte-piece geometry for a space followed by Š.
        ([(0, 2), (1, 2)], [(0, 2)], [[0.75, 0.25]]),
        ([(0, 1), (1, 2)], [(0, 2), (1, 2)], [[0.5, 0.5], [0.0, 1.0]]),
        ([(0, 2), (1, 2)], [(0, 2), (1, 2)], [[0.75, 0.25], [0.5, 0.5]]),
        ([(0, 2), (0, 2), (1, 2)], [(0, 2)], [[5 / 12, 5 / 12, 1 / 6]]),
    ],
)
def test_partial_overlap_shares_each_characters_mass(source, target, expected) -> None:
    actual = token_overlap_weights(source, target, text_length=2)
    for row, wanted in zip(actual, expected, strict=True):
        assert row == pytest.approx(wanted)


def test_right_edge_supports_partial_overlap_and_keeps_last_source_state() -> None:
    assert token_right_edge_weights(
        [(0, 2), (1, 2)], [(0, 2), (1, 2)], text_length=2
    ) == [[0.0, 1.0], [0.0, 1.0]]


def test_right_edge_selects_final_source_piece_for_merged_target_word() -> None:
    weights = token_right_edge_weights(
        [(0, 3), (3, 6)], [(0, 6)], text_length=6
    )
    assert weights == [[0.0, 1.0]]


def test_right_edge_target_splits_can_select_the_same_source_token() -> None:
    weights = token_right_edge_weights(
        [(0, 6)], [(0, 2), (2, 6)], text_length=6
    )
    assert weights == [[1.0], [1.0]]


def test_right_edge_duplicate_terminal_spans_select_last_source_index() -> None:
    weights = token_right_edge_weights(
        [(0, 2), (2, 4), (2, 4)], [(0, 4)], text_length=4
    )
    assert weights == [[0.0, 0.0, 1.0]]


def test_right_edge_special_tokens_align_by_ordinal() -> None:
    weights = token_right_edge_weights(
        [(0, 0), (0, 2), (2, 4), (4, 4)],
        [(0, 0), (0, 4), (4, 4)],
        text_length=4,
    )
    assert weights == [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]


def test_right_edge_rejects_source_coverage_gap() -> None:
    with pytest.raises(ValueError, match="not completely covered"):
        token_right_edge_weights(
            [(0, 2), (3, 5)], [(0, 5)], text_length=5
        )


def test_unicode_offsets_are_character_intervals() -> None:
    weights = token_overlap_weights(
        [(0, 1), (1, 2), (2, 3)], [(0, 2), (2, 3)], text_length=3
    )
    assert weights == [[0.5, 0.5, 0.0], [0.0, 0.0, 1.0]]


def test_special_tokens_align_by_ordinal() -> None:
    weights = token_overlap_weights(
        [(0, 0), (0, 2), (2, 2), (2, 4)],
        [(0, 0), (0, 4), (4, 4)],
        text_length=4,
    )
    assert weights == [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 0.5, 0.0, 0.5],
        [0.0, 0.0, 1.0, 0.0],
    ]


def test_mismatched_special_tokens_are_rejected() -> None:
    with pytest.raises(ValueError, match="same number.*special-token"):
        token_overlap_weights([(0, 2)], [(0, 0), (0, 2)], text_length=2)


def test_empty_text_and_empty_offsets_produce_empty_matrix() -> None:
    assert token_overlap_weights([], [], text_length=0) == []
    with pytest.raises(ValueError, match="non-empty text"):
        token_overlap_weights([], [], text_length=1)


@pytest.mark.parametrize(
    ("source", "target", "text_length", "message"),
    [
        ([(0, 3), (1, 2)], [(0, 3)], 3, "monotonic"),
        ([(2, 4), (0, 2)], [(0, 4)], 4, "monotonic"),
        ([(0, 5)], [(0, 4)], 4, "outside"),
        ([(0, 2)], [(0, 3)], 3, "not completely covered"),
        ([(0, 1), (2, 3)], [(0, 3)], 3, "not completely covered"),
    ],
)
def test_invalid_offsets_and_source_coverage_gaps_are_rejected(
    source, target, text_length, message
) -> None:
    with pytest.raises(ValueError, match=message):
        token_overlap_weights(source, target, text_length=text_length)


def test_align_token_features_preserves_values_dtype_and_autograd() -> None:
    features = torch.tensor(
        [[1.0, 3.0], [5.0, 7.0]], dtype=torch.float64, requires_grad=True
    )
    aligned = align_token_features(features, [[0.25, 0.75], [1.0, 0.0]])
    torch.testing.assert_close(
        aligned, torch.tensor([[4.0, 6.0], [1.0, 3.0]], dtype=torch.float64)
    )
    assert aligned.dtype == features.dtype
    assert aligned.device == features.device
    aligned.sum().backward()
    torch.testing.assert_close(
        features.grad, torch.tensor([[1.25, 1.25], [0.75, 0.75]], dtype=torch.float64)
    )


def test_align_token_features_validates_shapes_and_supports_empty_target() -> None:
    features = torch.ones(2, 3)
    assert align_token_features(features, []).shape == (0, 3)
    with pytest.raises(ValueError, match="rectangular"):
        align_token_features(features, [[1.0, 0.0], [1.0]])
    with pytest.raises(ValueError, match="source dimension"):
        align_token_features(features, [[1.0]])
    with pytest.raises(ValueError, match="features must have shape"):
        align_token_features(torch.ones(2, 3, 1), [[0.5, 0.5]])
