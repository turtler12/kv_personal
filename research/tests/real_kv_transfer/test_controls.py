"""Tests for real KV-transfer boundary and negative controls."""

from __future__ import annotations

from typing import cast

import numpy as np
import pytest
from numpy.typing import NDArray
from router.research.real_kv_transfer.controls import (
    corrupt_cache,
    run_cache_control_suite,
    split_boundary_token,
    validate_rope_roundtrip,
    validate_target_cache_reinjection,
)

FloatArray = NDArray[np.float64]
Cache = tuple[tuple[FloatArray, FloatArray], ...]


def test_boundary_token_protocol_uses_last_token_as_boundary() -> None:
    protocol = split_boundary_token([3, 1, 4, 1, 5])

    assert protocol.prefix_token_ids == (3, 1, 4, 1)
    assert protocol.boundary_token_id == 5
    assert protocol.prefix_length == 4


def test_boundary_token_protocol_rejects_degenerate_input() -> None:
    with pytest.raises(ValueError, match="at least two tokens"):
        split_boundary_token([1])


def test_positive_target_cache_reinjection_matches_full_prefill() -> None:
    result = validate_target_cache_reinjection(
        input_ids=[2, 5, 7, 11],
        prefill=_prefill,
        decode_boundary=_decode_boundary,
        cache_roundtrip=_copy_cache,
        atol=1e-12,
        rtol=1e-12,
    )

    assert result.passed
    assert result.max_abs_error == 0.0


def test_layer_head_and_position_negative_controls_are_detected() -> None:
    report = run_cache_control_suite(
        input_ids=[2, 5, 7, 11],
        prefill=_prefill,
        decode_boundary=_decode_boundary,
        cache_roundtrip=_copy_cache,
        atol=1e-12,
        rtol=1e-12,
    )

    assert report.passed
    assert report.positive.passed
    assert {result.kind for result in report.negatives} == {"layer", "head", "position"}
    assert all(result.max_abs_error > 0 for result in report.negatives)


def test_corrupt_cache_preserves_tuple_cache_shape() -> None:
    cache = _make_cache((2, 5, 7))
    corrupted = cast(Cache, corrupt_cache(cache, "head"))

    assert isinstance(corrupted, tuple)
    assert len(corrupted) == len(cache)
    assert corrupted[0][0].shape == cache[0][0].shape
    np.testing.assert_allclose(corrupted[0][0][:, 0], cache[0][0][:, -1])


def test_rope_roundtrip_control_passes_and_fails() -> None:
    positions = np.arange(3)
    offsets = positions.reshape(1, 1, 3, 1).astype(np.float64)
    keys = np.arange(6, dtype=np.float64).reshape(1, 2, 3, 1) + offsets

    passed = validate_rope_roundtrip(
        keys,
        positions=positions,
        strip=lambda value, pos: value - pos.reshape(1, 1, 3, 1),
        apply=lambda value, pos: value + pos.reshape(1, 1, 3, 1),
        atol=1e-12,
        rtol=1e-12,
    )
    failed = validate_rope_roundtrip(
        keys,
        positions=positions,
        strip=lambda value, pos: value,
        apply=lambda value, pos: value + 1.0,
        atol=1e-12,
        rtol=1e-12,
    )

    assert passed.passed
    assert not failed.passed
    assert failed.max_abs_error == 1.0


def _prefill(tokens: tuple[int, ...]) -> tuple[FloatArray, Cache]:
    rows: list[FloatArray] = []
    for boundary_index, token in enumerate(tokens):
        rows.append(_decode_boundary(token, _make_cache(tokens[:boundary_index])))
    return np.asarray(rows, dtype=np.float64), _make_cache(tokens)


def _decode_boundary(boundary_token_id: int, cache: Cache) -> FloatArray:
    score = float(boundary_token_id)
    for layer_index, (keys, values) in enumerate(cache):
        if keys.shape[2] == 0:
            continue
        head_weights = np.arange(1, keys.shape[1] + 1, dtype=np.float64).reshape(1, -1, 1, 1)
        pos_weights = np.arange(1, keys.shape[2] + 1, dtype=np.float64).reshape(1, 1, -1, 1)
        score += float(np.sum(keys * head_weights * pos_weights * (layer_index + 1)))
        score += float(np.sum(values * (head_weights + 1.0) * pos_weights * (layer_index + 2)))
    return np.array([score, score / 2.0, -score], dtype=np.float64)


def _make_cache(tokens: tuple[int, ...]) -> Cache:
    seq = len(tokens)
    token_array = np.asarray(tokens, dtype=np.float64).reshape(1, 1, seq, 1)
    head_offsets = np.array([0.0, 100.0], dtype=np.float64).reshape(1, 2, 1, 1)
    pos_offsets = np.arange(seq, dtype=np.float64).reshape(1, 1, seq, 1)
    layers: list[tuple[FloatArray, FloatArray]] = []
    for layer_index in range(2):
        keys = token_array + head_offsets + pos_offsets + 1000.0 * layer_index
        values = token_array + 2.0 * head_offsets + 3.0 * pos_offsets + 2000.0 * layer_index
        layers.append((keys.copy(), values.copy()))
    return tuple(layers)


def _copy_cache(cache: Cache) -> Cache:
    return tuple((keys.copy(), values.copy()) for keys, values in cache)
