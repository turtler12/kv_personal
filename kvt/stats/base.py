"""Stage-1 statistics types: feature groups (from slot routing), nu-free fp64 moments.
Feature layout (frozen): SLOT-MAJOR over a group's source slots, then layer-major, then any shared blocks (read once
by every target layer, on :data:`SHARED_LAYER`), then per context tap k that whole layout k tokens back (slots
``<slot>@<k>``). Features are rounded to bf16 before the fp64 accumulation."""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

MOMENTS_SCHEME = "stream-bf16round-fp64-v1"   # capture + accumulation scheme recorded in stats files and stats_key
SHARED_LAYER = 0
"""The source layer a shared block lives on in slots and map inputs (module doc)."""
_NEUTRAL = {"key_neutral": True}   # ``kvt.config.schema.KEY_NEUTRAL`` (not imported: stats types stay config-free)
TAP_SEP = "@"
"""``<slot>@<k>``: source slot ``slot`` k tokens back (a context tap, ``kvt.maps.taps``)."""


def tap_name(slot: str, lag: int) -> str:
    """The name of source slot ``slot`` ``lag`` tokens back."""
    return f"{slot}{TAP_SEP}{int(lag)}"


def split_tap(name: str) -> tuple[str, int]:
    """(source slot, lag) of a slot name; lag 0 for a plain slot."""
    base, sep, lag = name.rpartition(TAP_SEP)
    return (base, int(lag)) if sep and lag.isdigit() else (name, 0)


@dataclass(frozen=True)
class FeatureGroup:
    """Source slots that some target slot co-reads (union-find over routing); ``widths`` per slot in ``slots`` order;
    empty ``shared`` / ``slot_layers`` are key-neutral."""

    name: str
    slots: tuple[str, ...]
    layers: tuple[int, ...]
    widths: tuple[int, ...]
    shared: tuple[str, ...] = field(default=(), metadata=_NEUTRAL)
    shared_widths: tuple[int, ...] = field(default=(), metadata=_NEUTRAL)
    slot_layers: tuple[tuple[int, ...], ...] = field(default=(), metadata=_NEUTRAL)
    """Per slot (``slots`` order) the source layers holding it, when they differ between slots (module doc); empty:
    every slot on ``layers``."""
    taps: tuple[int, ...] = field(default=(), metadata=_NEUTRAL)
    """Context taps (strictly increasing lags >= 1): the base features again that many tokens back (module doc)."""

    def __post_init__(self) -> None:
        if any(int(k) < 1 for k in self.taps) or list(self.taps) != sorted(set(self.taps)):
            raise ValueError(f"group {self.name}: taps {self.taps} must be strictly increasing lags >= 1")
        if len(self.shared) != len(self.shared_widths) or set(self.shared) & set(self.slots):
            raise ValueError(f"group {self.name}: shared {self.shared} / widths {self.shared_widths} malformed")
        if self.slot_layers and (len(self.slot_layers) != len(self.slots)
                                 or tuple(sorted({x for ls in self.slot_layers for x in ls})) != self.layers):
            raise ValueError(f"group {self.name}: slot_layers {self.slot_layers} malformed for layers {self.layers}")

    def layers_of(self, slot: str) -> tuple[int, ...]:
        """The source layers holding per-layer slot ``slot``."""
        return self.slot_layers[self.slots.index(slot)] if self.slot_layers else self.layers

    @property
    def width(self) -> int:
        """Features per source layer; a group with ``slot_layers`` has none."""
        if self.slot_layers:
            raise ValueError(f"group {self.name}: slots on different layers have no per-layer width")
        return sum(self.widths)

    @property
    def base_features(self) -> int:
        """Features of one token (the layout without taps)."""
        per = sum(w * len(self.layers_of(s)) for s, w in zip(self.slots, self.widths, strict=True))
        return per + sum(self.shared_widths)

    @property
    def n_features(self) -> int:
        return self.base_features * (1 + len(self.taps))

    def slot_width(self, slot: str) -> int:
        slot = split_tap(slot)[0]
        if slot in self.shared:
            return self.shared_widths[self.shared.index(slot)]
        return self.widths[self.slots.index(slot)]

    def blocks(self) -> list[tuple[str, int]]:
        """(slot, source layer) of every block in feature order: slot-major per-layer blocks, the shared ones, then
        all of them again per tap."""
        base = ([(s, layer) for s in self.slots for layer in self.layers_of(s)]
                + [(s, SHARED_LAYER) for s in self.shared])
        return base + [(tap_name(s, k), layer) for k in self.taps for s, layer in base]

    def offset(self, slot: str, layer: int) -> int:
        """Start of (slot, layer)'s block in the group feature vector."""
        slot, lag = split_tap(slot)
        if lag:
            if lag not in self.taps:
                raise ValueError(f"group {self.name} has no tap {lag} (taps {self.taps})")
            return (self.taps.index(lag) + 1) * self.base_features + self.offset(slot, layer)
        if slot in self.shared:
            if layer != SHARED_LAYER:
                raise ValueError(f"shared block {slot!r} lives on layer {SHARED_LAYER}, not {layer}")
            return self.base_features - sum(self.shared_widths[self.shared.index(slot):])
        si = self.slots.index(slot)
        li = self.layers_of(slot).index(layer)
        before = sum(w * len(self.layers_of(s)) for s, w in zip(self.slots[:si], self.widths[:si], strict=True))
        return before + li * self.widths[si]

    def index(self, inputs: tuple[tuple[int, str], ...]) -> torch.Tensor:
        """Feature indices (int64) of a map's ``inputs`` ((source layer, slot) blocks in concat order)."""
        parts = []
        for layer, slot in inputs:
            start = self.offset(slot, layer)
            parts.append(torch.arange(start, start + self.slot_width(slot), dtype=torch.int64))
        return torch.cat(parts) if parts else torch.empty(0, dtype=torch.int64)


@dataclass
class GroupMoments:
    """Uncentered fp64 sums of one feature group over n samples: ``G`` = sum x x^T, ``xs``; per target slot ``C`` = sum
    x y^T, ``ys``, ``yy_diag`` (+ ``yy_block`` with ``target_cov``)."""

    group: FeatureGroup
    n: int
    G: torch.Tensor
    xs: torch.Tensor
    C: dict[str, torch.Tensor]
    ys: dict[str, torch.Tensor]
    yy_diag: dict[str, torch.Tensor]
    yy_block: dict[str, torch.Tensor] | None

    def target_slots(self) -> tuple[str, ...]:
        return tuple(self.C)


@dataclass
class Moments:
    """All groups of one (pair, stage-1 doc set, stride) capture (train docs only)."""

    groups: dict[str, GroupMoments]
    docs_sha: str
    stride: int
    n_docs: int
    target_cov: bool
    scheme: str

    def group_of(self, slot: str) -> GroupMoments:
        """The group whose source slots include ``slot``."""
        for g in self.groups.values():
            if slot in g.group.slots:
                return g
        raise KeyError(slot)
