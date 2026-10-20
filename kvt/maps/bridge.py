"""The one mapped-cache path: source prefill -> ``to_slots`` (RoPE-free) -> map -> receiver ``from_slots`` (the
receiver's RoPE re-applied). Eval mapped prefixes (``kvt/evals/arms.py``), select_k's per-candidate caches, the
stage-2 student pass and student rollouts all build their receiver caches here, so the order of operations (strip in
the source's cache dtype, map in the map dtype, re-apply in the receiver's dtype) is written once.

A "mapper" is a :class:`~kvt.maps.artifact.SlotMap` (applied at ``map_dtype``) or any callable ``Slots -> Slots``
(the stage-2 trainable map, which owns its own dtype).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, TypeAlias

import torch
from torch import Tensor

from kvt.maps.artifact import SlotMap

if TYPE_CHECKING:
    from kvt.models.base import ModelAdapter, NativeCache, Slots

Mapper: TypeAlias = "SlotMap | Callable[[Slots], Slots]"

__all__ = ["Mapper", "map_slots", "mapped_cache", "mapped_prefix", "source_slots"]


def source_slots(source: ModelAdapter, ids: Tensor, *, stride: int = 1) -> Slots:
    """The source's RoPE-free slots of unpadded ``ids`` [B, T] (positions 0..T-1): its prefill, then ``to_slots``.
    The native cache is dropped before returning."""
    if ids.ndim != 2:
        raise ValueError(f"source_slots takes ids [B, T], got {tuple(ids.shape)}")
    out = source.prefill(ids.to(source.input_device), logits_to_keep=1)
    slots = source.to_slots(out.cache, stride=stride)
    del out
    return slots


def map_slots(slots: Slots, mapper: Mapper, *, map_dtype: torch.dtype | None) -> Slots:
    """Source slots -> target slots: ``SlotMap.apply(dtype=map_dtype)`` (``map_dtype`` required), or the callable
    (``map_dtype`` must be None: a callable owns its dtype)."""
    if isinstance(mapper, SlotMap):
        if map_dtype is None:
            raise ValueError("a SlotMap needs an explicit map_dtype")
        return mapper.apply(slots, dtype=map_dtype)
    if map_dtype is not None:
        raise ValueError("map_dtype is only for SlotMap mappers")
    return mapper(slots)


def mapped_cache(slots: Slots, mapper: Mapper, receiver: ModelAdapter, *, positions: Tensor,
                 map_dtype: torch.dtype | None, cache_dtype: torch.dtype | None = None,
                 frozen: bool) -> NativeCache:
    """The receiver cache of already captured source ``slots``: map them (:func:`map_slots`), then
    ``receiver.from_slots`` at token ``positions`` ([T] or [B, T]; left-padded rows: pads clamped to 0) in
    ``cache_dtype`` (default the receiver's ``dtype``). ``frozen=True`` = a grad-carrying stage-2 prefix."""
    mapped = map_slots(slots, mapper, map_dtype=map_dtype)
    dtype = receiver.dtype if cache_dtype is None else cache_dtype
    cache = receiver.from_slots(mapped, positions=positions.to(receiver.input_device), dtype=dtype, frozen=frozen)
    del mapped
    return cache


def mapped_prefix(source: ModelAdapter, receiver: ModelAdapter, mapper: Mapper, ids: Tensor, *,
                  map_dtype: torch.dtype | None, cache_dtype: torch.dtype | None = None,
                  frozen: bool = False) -> NativeCache:
    """A mapped prefix of unpadded ``ids`` [B, T] end to end: the source prefills and strips
    (:func:`source_slots`), the map runs, the receiver re-applies its RoPE at 0..T-1 (:func:`mapped_cache`). The
    eval arm path: ``map_dtype`` = ``EvalSpec.map_dtype``, ``frozen=False``. Runs under the caller's grad mode."""
    slots = source_slots(source, ids)
    positions = torch.arange(ids.shape[1], dtype=torch.long)
    return mapped_cache(slots, mapper, receiver, positions=positions, map_dtype=map_dtype, cache_dtype=cache_dtype,
                        frozen=frozen)
