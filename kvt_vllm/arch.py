"""Per-architecture vLLM cache plugins: how kvt writes a receiver's prefix rows to a cache file (``save``, kvt side)
and how :class:`kvt_vllm.inject.KvtInjectConnector` checks and fills vLLM's paged caches from one (``cache``, vLLM
side). A new receiver family is a new plugin here, never a fork of the generator or the connector.
Imports torch and safetensors only."""

from __future__ import annotations

import importlib
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Protocol

from torch import Tensor

PLUGINS: Mapping[str, str] = {
    "mla_dsa": "kvt_vllm.mla_dsa:MlaDsa", "mla": "kvt_vllm.mla_dsa:Mla", "gqa": "kvt_vllm.gqa:Gqa",
    "gemma4": "kvt_vllm.gemma4:Gemma4", "dsv4": "kvt_vllm.dsv4:Dsv4"}
"""Plugin name -> ``module:class``."""


class CacheLayout(Protocol):
    """vLLM side of one plugin, bound to a model config: registers the worker's KV caches, fills a request's blocks
    from a file, dumps a request's rows, captures a source's rows. Optional ``bind(modules, block_sizes)`` (before
    ``register``): the model's layers by prefix and each cache layer's block size in tokens; optional strided capture
    (plugin ``step_slots``): ``step_rows(kv_caches, slots, positions)`` after each step, ``block_rows`` at the end."""

    def register(self, kv_caches: Mapping[str, Tensor], group_of: Mapping[str, int]) -> None: ...

    def fill(self, kv_caches: Mapping[str, Tensor], path: str, start: int, end: int,
             slots: Sequence[Tensor]) -> None: ...

    def dump(self, kv_caches: Mapping[str, Tensor], path: str, slots: Sequence[Tensor]) -> None: ...

    def capture(self, kv_caches: Mapping[str, Tensor], slots: Sequence[Tensor]) -> dict[str, list[Tensor | None]]:
        """Optional (source prefill on vLLM, TP 1): a request's rows at ``slots`` of the plugin's ``captured`` slots, as
        the kvt source adapter's slots before the RoPE strip (slot -> per layer [n, width] on CPU, HF dim order), or
        its ``cache_rows`` when the adapter converts them (``slots_from_rows``)."""
        ...


class Plugin(Protocol):
    """``kvt_kinds`` = kvt adapter kinds it writes, ``model_types`` = HF model types it fills; ``served`` = the
    cache provenance rows record. Optional: ``replicated`` (every TP rank holds every row: captures at any TP)."""

    name: str
    kvt_kinds: tuple[str, ...]
    model_types: tuple[str, ...]
    served: Mapping[str, str]

    def save(self, path: str | Path, rows: Mapping[str, Sequence[Tensor | None]], *,
             extra: Mapping[str, str] | None = None) -> int: ...

    def file_bytes(self, receiver: Any, n: int) -> int:
        """Tensor bytes of the file ``save`` writes for an ``n``-token prefix of kvt receiver ``receiver`` (sizing;
        the header adds a few KB)."""
        ...

    def cache(self, hf_config: Any, cache_dtype: str) -> CacheLayout: ...


def _load(name: str) -> Plugin:
    module, _, cls = PLUGINS[name].partition(":")
    return getattr(importlib.import_module(module), cls)()


def for_kind(kind: str) -> Plugin:
    """The plugin writing caches of kvt adapter kind ``kind``."""
    for name in PLUGINS:
        p = _load(name)
        if kind in p.kvt_kinds:
            return p
    raise KeyError(f"no kvt_vllm cache plugin writes adapter kind {kind!r} (plugins: {sorted(PLUGINS)})")


def for_model_type(model_type: str) -> Plugin:
    """The plugin filling vLLM caches of HF model type ``model_type``."""
    for name in PLUGINS:
        p = _load(name)
        if model_type in p.model_types:
            return p
    raise KeyError(f"no kvt_vllm cache plugin fills model type {model_type!r} (plugins: {sorted(PLUGINS)})")
