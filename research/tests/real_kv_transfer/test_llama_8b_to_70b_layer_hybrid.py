from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from router.research.real_kv_transfer.llama_8b_to_70b_layer_hybrid import (
    combine_exact_early_with_mapped_later,
    prefill_exact_early_layers,
)


class FakeCache:
    def __init__(self, layers: tuple[tuple[Any, Any], ...] = ()) -> None:
        self.layers = list(layers)

    def to_legacy_cache(self) -> tuple[tuple[Any, Any], ...]:
        return tuple(self.layers)


class FakeHandle:
    def __init__(self, layer: "FakeLayer") -> None:
        self.layer = layer

    def remove(self) -> None:
        self.layer.hook = None


class FakeLayer:
    def __init__(self, index: int) -> None:
        self.index = index
        self.hook: Any | None = None

    def register_forward_pre_hook(self, hook: Any) -> FakeHandle:
        self.hook = hook
        return FakeHandle(self)

    def run(self, cache: FakeCache) -> None:
        if self.hook is not None:
            self.hook(self, ())
        cache.layers.append((f"k{self.index}", f"v{self.index}"))


class FakeModel:
    def __init__(self, depth: int) -> None:
        self.model = SimpleNamespace(
            layers=[FakeLayer(index) for index in range(depth)]
        )


def fake_prefill(
    model: FakeModel, _ids: Any, cache: FakeCache, *, position: int
) -> Any:
    assert position == 0
    for layer in model.model.layers:
        layer.run(cache)
    return SimpleNamespace(past_key_values=cache)


def test_partial_prefill_stops_before_boundary_and_removes_hook() -> None:
    model = FakeModel(5)
    cache = prefill_exact_early_layers(
        model,
        object(),
        exact_prefix_layers=3,
        cache_factory=FakeCache,
        prefill=fake_prefill,
    )

    assert cache.to_legacy_cache() == (("k0", "v0"), ("k1", "v1"), ("k2", "v2"))
    assert all(layer.hook is None for layer in model.model.layers)


@pytest.mark.parametrize("boundary", [0, 4])
def test_partial_prefill_supports_edge_boundaries(boundary: int) -> None:
    model = FakeModel(4)
    cache = prefill_exact_early_layers(
        model,
        object(),
        exact_prefix_layers=boundary,
        cache_factory=FakeCache,
        prefill=fake_prefill,
    )
    assert len(cache.to_legacy_cache()) == boundary


def test_partial_prefill_validates_boundary() -> None:
    with pytest.raises(ValueError, match=r"\[0, 4\]"):
        prefill_exact_early_layers(
            FakeModel(4),
            object(),
            exact_prefix_layers=5,
            cache_factory=FakeCache,
            prefill=fake_prefill,
        )


def test_combines_exact_early_and_mapped_later_without_reordering() -> None:
    exact = FakeCache((("exact-k0", "exact-v0"), ("exact-k1", "exact-v1")))
    mapped = FakeCache(
        tuple((f"mapped-k{index}", f"mapped-v{index}") for index in range(5))
    )

    combined = combine_exact_early_with_mapped_later(
        exact,
        mapped,
        exact_prefix_layers=2,
        target_layers=5,
        cache_factory=FakeCache,
    )

    assert combined.to_legacy_cache() == (
        ("exact-k0", "exact-v0"),
        ("exact-k1", "exact-v1"),
        ("mapped-k2", "mapped-v2"),
        ("mapped-k3", "mapped-v3"),
        ("mapped-k4", "mapped-v4"),
    )


def test_combination_validates_layer_counts() -> None:
    with pytest.raises(ValueError, match="exact cache layer count"):
        combine_exact_early_with_mapped_later(
            FakeCache(()),
            FakeCache((("k0", "v0"),)),
            exact_prefix_layers=1,
            target_layers=1,
            cache_factory=FakeCache,
        )
