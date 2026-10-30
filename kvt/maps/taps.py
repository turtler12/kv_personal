"""Context taps (``ReldepthRidgeConfig.context_taps``): a tapped stage-1 map also reads its source inputs k tokens back
(slots ``<slot>@<k>``, zeros before a sequence start), each projected onto a rank-r basis of its own inputs
(:attr:`kvt.maps.artifact.SlotLayerMap.proj`). Every producer of source slots passes them through a :class:`Stream` of
an :func:`enable`-d source, as for :mod:`kvt.maps.tokfeat`; a stream carries the last rows across pieces, so pieces
equal the whole sequence."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING

import torch
from torch import Tensor

from kvt.stats.base import FeatureGroup, split_tap, tap_name

if TYPE_CHECKING:
    from kvt.maps.artifact import SlotMap
    from kvt.models.base import ModelAdapter, Slots

ATTR = "_kvt_context_taps"
"""Adapter attribute holding the switched-on ``(lags, source slot names)`` (:func:`enable`)."""
Taps = tuple[tuple[int, ...], frozenset[str]]


def enable(adapter: ModelAdapter, lags: Sequence[int], names: Iterable[str]) -> None:
    """Switch the source ``adapter``'s taps on for ``names`` at ``lags`` (no lags: nothing); refuses other taps."""
    want = (tuple(int(k) for k in lags), frozenset(names))
    if not want[0]:
        return
    have = getattr(adapter, ATTR, None)
    if have is not None and have != want:
        raise ValueError(f"source adapter already has context taps {have}, not {want}")
    setattr(adapter, ATTR, want)


def of(adapter: ModelAdapter) -> Taps | None:
    """The taps switched on for ``adapter`` (None: off)."""
    return getattr(adapter, ATTR, None)


def token_bytes(adapter: ModelAdapter) -> int:
    """Bytes per token the switched-on taps add to the source slots (one shifted copy per tapped slot and layer; the
    lags are views of it): memory sizing only."""
    taps = of(adapter)
    if taps is None:
        return 0
    from kvt.maps import tokfeat

    n = 0
    for name in taps[1]:
        if name in tokfeat.KINDS.values():
            n += tokfeat.token_bytes(adapter)
        else:
            slot = adapter.cache.slot(name)
            n += slot.width * len(slot.layers) * adapter.dtype.itemsize
    return n


def of_map(m: SlotMap) -> Taps:
    """(lags, tapped source slots) a map reads; no lags for a map without taps."""
    reads = [split_tap(slot) for lm in m.layers for _layer, slot in lm.inputs]
    return tuple(sorted({k for _, k in reads if k})), frozenset(s for s, k in reads if k)


def of_groups(groups: Sequence[FeatureGroup]) -> Taps:
    """(lags, tapped source slots) of stage-1 feature groups (every slot and shared block of a tapped group)."""
    lags = {g.taps for g in groups if g.taps}
    if len(lags) > 1:
        raise ValueError(f"feature groups with different taps {sorted(lags)}")
    return (lags.pop() if lags else ()), frozenset(s for g in groups if g.taps for s in (*g.slots, *g.shared))


def with_taps(groups: Sequence[FeatureGroup], fed: dict[str, list[str]], slots: Sequence[str], lags: Sequence[int]
              ) -> tuple[FeatureGroup, ...]:
    """``groups`` with ``lags`` on every group that feeds one of target ``slots`` (``fed``: group -> target slots)."""
    from dataclasses import replace

    return tuple(replace(g, taps=tuple(lags)) if set(fed[g.name]) & set(slots) else g for g in groups)


class Stream:
    """The taps of one sequence's source slots, attached piece by piece (consecutive pieces; the last ``max(lags)``
    rows carried over); ``positions`` (packed sequences) zero a tap whose position is below its lag."""

    def __init__(self, adapter: ModelAdapter) -> None:
        self.taps = of(adapter)
        self.prev: dict[str, list[Tensor | None]] | None = None

    def __call__(self, slots: Slots, positions: Tensor | None = None) -> Slots:
        if self.taps is None:
            return slots
        lags, names = self.taps
        back = max(lags)
        out = dict(slots)
        keep: dict[str, list[Tensor | None]] = {}
        for name in sorted(names):
            per = slots.get(name)
            if per is None:
                raise KeyError(f"context taps: the source slots lack {name!r}")
            tapped: dict[int, list[Tensor | None]] = {k: [] for k in lags}
            keep[name] = []
            for i, x in enumerate(per):
                if x is None:
                    for k in lags:
                        tapped[k].append(None)
                    keep[name].append(None)
                    continue
                t = int(x.shape[1])
                last = None if self.prev is None else self.prev[name][i]
                if last is None:
                    last = x.new_zeros((x.shape[0], back, *x.shape[2:]))
                ext = torch.cat([last.to(x.device, x.dtype), x], dim=1)
                for k in lags:
                    y = ext[:, back - k:back - k + t]
                    if positions is not None:
                        ok = (positions.reshape(-1, t) >= k).to(y.device)
                        y = torch.where(ok.reshape(*ok.shape, *([1] * (y.ndim - 2))), y, torch.zeros((), dtype=y.dtype,
                                                                                                      device=y.device))
                    tapped[k].append(y)
                keep[name].append(ext[:, -back:].clone())
            for k in lags:
                out[tap_name(name, k)] = tapped[k]
        self.prev = keep
        return out
