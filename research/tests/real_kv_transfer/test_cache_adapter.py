"""Tests for legacy tuple and DynamicCache cache adapters."""

from __future__ import annotations

import builtins
import importlib
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Self

import pytest
from router.research.real_kv_transfer import cache_adapter as adapter


class FakeDynamicCache:
    """Small feature-compatible fake for Transformers DynamicCache."""

    def __init__(self, layers: Sequence[adapter.LayerPair] = ()) -> None:
        self._legacy = tuple(layers)

    @classmethod
    def from_legacy_cache(cls, cache: Sequence[adapter.LayerPair]) -> Self:
        return cls(cache)

    def to_legacy_cache(self) -> adapter.LegacyCache:
        return self._legacy


class KeyValueDynamicCache:
    def __init__(self, layers: Sequence[adapter.LayerPair]) -> None:
        self.key_cache = [key for key, _value in layers]
        self.value_cache = [value for _key, value in layers]


def test_import_does_not_import_transformers(monkeypatch: pytest.MonkeyPatch) -> None:
    real_import = builtins.__import__

    def blocked_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "transformers":
            raise AssertionError("transformers was imported during module import")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", blocked_import)

    importlib.reload(adapter)


def test_legacy_cache_slice_and_shape_validation() -> None:
    torch = pytest.importorskip("torch")
    legacy = _legacy_cache(torch)

    sliced = adapter.slice_cache(legacy, start=1, end=4)

    assert adapter.is_legacy_cache(sliced)
    assert adapter.cache_shapes(sliced) == (((1, 2, 3, 3), (1, 2, 3, 3)),) * 2
    first_key = adapter.to_legacy_cache(sliced)[0][0]
    torch.testing.assert_close(first_key, legacy[0][0][:, :, 1:4, :])
    adapter.validate_cache_shapes(sliced, expected_layers=2)


def test_dynamic_cache_feature_detection_and_preserved_slice_type() -> None:
    torch = pytest.importorskip("torch")
    dynamic = FakeDynamicCache(_legacy_cache(torch))

    sliced = adapter.slice_cache(dynamic, start=0, end=2)

    assert isinstance(sliced, FakeDynamicCache)
    assert adapter.is_dynamic_cache(sliced)
    assert adapter.cache_shapes(sliced) == (((1, 2, 2, 3), (1, 2, 2, 3)),) * 2


def test_dynamic_cache_key_value_lists_are_supported() -> None:
    torch = pytest.importorskip("torch")
    dynamic = KeyValueDynamicCache(_legacy_cache(torch))

    legacy = adapter.to_legacy_cache(dynamic)

    assert len(legacy) == 2
    assert adapter.cache_shapes(dynamic)[0] == ((1, 2, 5, 3), (1, 2, 5, 3))


def test_safetensors_round_trip_and_metadata(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("safetensors.torch")
    legacy = _legacy_cache(torch)
    path = tmp_path / "cache.safetensors"

    adapter.save_cache_safetensors(legacy, path, metadata={"run": "unit"})
    loaded = adapter.load_cache_safetensors(path)
    metadata = adapter.load_cache_metadata(path)

    assert metadata["format"] == adapter.CACHE_METADATA_FORMAT
    assert metadata["layers"] == "2"
    assert metadata["run"] == "unit"
    for (expected_key, expected_value), (actual_key, actual_value) in zip(
        legacy,
        adapter.to_legacy_cache(loaded),
        strict=True,
    ):
        torch.testing.assert_close(actual_key, expected_key)
        torch.testing.assert_close(actual_value, expected_value)


def test_create_cache_rejects_mismatched_sequence_lengths() -> None:
    torch = pytest.importorskip("torch")
    bad = ((torch.zeros(1, 2, 5, 3), torch.zeros(1, 2, 4, 3)),)

    with pytest.raises(ValueError, match="sequence lengths"):
        adapter.create_cache(bad)


def _legacy_cache(torch: Any) -> adapter.LegacyCache:
    first_key = torch.arange(30, dtype=torch.float32).reshape(1, 2, 5, 3)
    first_value = first_key + 100
    second_key = first_key + 200
    second_value = first_key + 300
    return ((first_key, first_value), (second_key, second_value))
