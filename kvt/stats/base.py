"""Stage-1 statistics types: feature groups (derived from slot routing), nu-free fp64 moments and the rwridge capture
set. Owners: phase 1 (types); ``kvt/stats/{capture,moments}.py`` (agent C) fill them.

Feature layout (frozen): a group's feature vector for one sample is SLOT-MAJOR over its source slots, then layer-major
inside a slot: ``[slot_0 @ layer_0 | slot_0 @ layer_1 | ... | slot_1 @ layer_0 | ...]``, each block the slot's
``width`` features of that source layer (GQA: head-major, ``h * head_dim + d``). So the inputs of a map that reads a
band in slot-major order (``kvt.models.base.input_order``) are a gather of whole blocks. Features are rounded to bf16
before the fp64 accumulation (as the GLM moments were, critic #18), so migrated moments can be extended.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

import torch

if TYPE_CHECKING:
    from kvt.models.base import Slots

MOMENTS_SCHEME = "stream-bf16round-fp64-v1"   # capture + accumulation scheme recorded in stats files and stats_key


@dataclass(frozen=True)
class FeatureGroup:
    """Source slots that some target slot co-reads (union-find over routing): GQA ``k``, ``v``; MLA
    ``rope_k+latent``. ``layers`` = the source layers holding every slot of the group (equal for all its slots);
    ``widths`` = per-slot width, in ``slots`` order."""

    name: str
    slots: tuple[str, ...]
    layers: tuple[int, ...]
    widths: tuple[int, ...]

    @property
    def width(self) -> int:
        """Features per source layer (all slots)."""
        return sum(self.widths)

    @property
    def n_features(self) -> int:
        return self.width * len(self.layers)

    def offset(self, slot: str, layer: int) -> int:
        """Start of (slot, layer)'s block in the group feature vector (slot-major, then layer)."""
        si = self.slots.index(slot)
        li = self.layers.index(layer)
        return sum(self.widths[:si]) * len(self.layers) + li * self.widths[si]

    def index(self, inputs: tuple[tuple[int, str], ...]) -> torch.Tensor:
        """Feature indices (int64) of a map's ``inputs`` ((source layer, slot) blocks in concat order)."""
        parts = []
        for layer, slot in inputs:
            start = self.offset(slot, layer)
            parts.append(torch.arange(start, start + self.widths[self.slots.index(slot)], dtype=torch.int64))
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


def group_widths(groups: tuple[FeatureGroup, ...]) -> Mapping[str, int]:
    """Group name -> feature count (memory planning for ``SpeedConfig.moments_device``)."""
    return {g.name: g.n_features for g in groups}
