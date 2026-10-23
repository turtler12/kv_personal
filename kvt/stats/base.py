"""Stage-1 statistics types: feature groups (derived from slot routing), nu-free fp64 moments and the rwridge capture
set. Owners: phase 1 (types); ``kvt/stats/{capture,moments}.py`` (agent C) fill them.

Feature layout (frozen): a group's feature vector for one sample is SLOT-MAJOR over its source slots, then layer-major
inside a slot: ``[slot_0 @ layer_0 | slot_0 @ layer_1 | ... | slot_1 @ layer_0 | ...]``, each block the slot's
``width`` features of that source layer (GQA: head-major, ``h * head_dim + d``). So the inputs of a map that reads a
band in slot-major order (``kvt.models.base.input_order``) are a gather of whole blocks. Features are rounded to bf16
before the fp64 accumulation (as the GLM moments were, critic #18), so migrated moments can be extended.

**Shared blocks** (``FeatureGroup.shared``; empty for every group before 2026-10-23, and then left out of the keys):
source features that are not per source layer but read ONCE by every target layer the group feeds, appended after the
per-layer blocks: ``[... per-layer blocks ... | shared_0 | shared_1 | ...]``. A map reads one as the input block
``(SHARED_LAYER, name)``; the source slots carry it on that layer only. Today: the token-identity features of
``kvt.maps.tokfeat`` (``ReldepthRidgeConfig.token_features``).

**Per-slot layers** (``FeatureGroup.slot_layers``; empty for every group before 2026-10-24, and then left out of the
keys): the slots of a group may live on DIFFERENT source layers (``ReldepthRidgeConfig.band = "type_abs_depth"`` on
a Gemma-4 source: own K/V on the KV-owning layers of a type, the attention input h on its KV-shared layers). Each slot
then has a block on its own layers only; ``layers`` = their union. The layout stays slot-major, then layer.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Protocol

import torch

if TYPE_CHECKING:
    from kvt.models.base import Slots

MOMENTS_SCHEME = "stream-bf16round-fp64-v1"   # capture + accumulation scheme recorded in stats files and stats_key
SHARED_LAYER = 0
"""The source layer a shared block lives on in slots and map inputs (module doc)."""
_NEUTRAL = {"key_neutral": True}   # ``kvt.config.schema.KEY_NEUTRAL`` (not imported: stats types stay config-free)


@dataclass(frozen=True)
class FeatureGroup:
    """Source slots that some target slot co-reads (union-find over routing): GQA ``k``, ``v``; MLA
    ``rope_k+latent``. ``layers`` = the source layers holding every slot of the group (equal for all its slots);
    ``widths`` = per-slot width, in ``slots`` order. ``shared`` / ``shared_widths`` = the shared blocks (module doc;
    key-neutral while empty)."""

    name: str
    slots: tuple[str, ...]
    layers: tuple[int, ...]
    widths: tuple[int, ...]
    shared: tuple[str, ...] = field(default=(), metadata=_NEUTRAL)
    shared_widths: tuple[int, ...] = field(default=(), metadata=_NEUTRAL)
    slot_layers: tuple[tuple[int, ...], ...] = field(default=(), metadata=_NEUTRAL)
    """Per slot (``slots`` order) the source layers holding it, when they differ between slots (module doc); empty:
    every slot on ``layers``."""

    def __post_init__(self) -> None:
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
        """Features per source layer (all per-layer slots); a group with ``slot_layers`` has none."""
        if self.slot_layers:
            raise ValueError(f"group {self.name}: slots on different layers have no per-layer width")
        return sum(self.widths)

    @property
    def n_features(self) -> int:
        per = sum(w * len(self.layers_of(s)) for s, w in zip(self.slots, self.widths, strict=True))
        return per + sum(self.shared_widths)

    def slot_width(self, slot: str) -> int:
        if slot in self.shared:
            return self.shared_widths[self.shared.index(slot)]
        return self.widths[self.slots.index(slot)]

    def blocks(self) -> list[tuple[str, int]]:
        """(slot, source layer) of every block in feature order: slot-major per-layer blocks, then the shared ones."""
        return ([(s, layer) for s in self.slots for layer in self.layers_of(s)]
                + [(s, SHARED_LAYER) for s in self.shared])

    def offset(self, slot: str, layer: int) -> int:
        """Start of (slot, layer)'s block in the group feature vector (slot-major, then layer; shared blocks last)."""
        if slot in self.shared:
            if layer != SHARED_LAYER:
                raise ValueError(f"shared block {slot!r} lives on layer {SHARED_LAYER}, not {layer}")
            return self.n_features - sum(self.shared_widths[self.shared.index(slot):])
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
    """Sufficient statistics of one feature group over n samples (fp64, nu-free, uncentered sums).

    ``G`` [D, D] = sum x x^T and ``xs`` [D] = sum x over the group's features (D = ``group.n_features``).
    Per TARGET slot s fed by this group, over the slot's target layers (``Slot.layers`` order, layer-major,
    ``w_s`` = target slot width): ``C[s]`` [D, Lt_s * w_s] = sum x y^T, ``ys[s]`` [Lt_s * w_s] = sum y,
    ``yy_diag[s]`` [Lt_s * w_s] = sum y^2, and (only when collected with ``target_cov``, Recolor)
    ``yy_block[s]`` [Lt_s, w_s, w_s] = per-target-layer sum y y^T."""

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
    """All groups of one (pair, stage-1 doc set, stride) capture. Train-doc moments only; held-out docs feed
    select_k / NRMSE by re-prefill. ``docs_sha`` = the DocSet sha; ``scheme`` = :data:`MOMENTS_SCHEME`."""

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


class CaptureSet(Protocol):
    """Hot-disk per-doc paired captures (rwridge only): strided RoPE-free slots of both models plus the receiver's
    retrieval attention mass. Docs are in DocSet train order; tensors are bf16 on CPU."""

    def __len__(self) -> int: ...

    def doc_ids(self) -> tuple[str, ...]: ...

    def source(self, i: int) -> Slots:
        """Source slots of doc i at the capture stride: slot -> per layer [1, T', width] (None where absent)."""
        ...

    def target(self, i: int) -> Slots:
        """Receiver slots of doc i at the capture stride."""
        ...

    def attention_mass(self, i: int) -> torch.Tensor:
        """Raw retrieval mass [L_target, heads, T'] (``ModelAdapter.attention_mass``) of doc i, fp32."""
        ...

    def __iter__(self) -> Iterator[int]: ...
