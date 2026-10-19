"""TrainableMap: a frozen SlotMap + an AdapterConfig adapter (lowrank | mlp | full) on its trainable slots, fp32 and
differentiable; ``fold()`` -> SlotMap (lowrank / full folded into W, mlp kept as a residual). Owner: agent D (phase
2). STUB."""

from __future__ import annotations

from collections.abc import Iterable

from torch import nn

from kvt.config.schema import AdapterConfig
from kvt.maps.artifact import SlotMap
from kvt.models.base import Slots

_OWNER = "agent D: kvt/maps/trainable.py"


class TrainableMap(nn.Module):
    def __init__(self, base: SlotMap, cfg: AdapterConfig, slots: Iterable[str]) -> None:
        super().__init__()
        raise NotImplementedError(_OWNER)

    def forward(self, src: Slots) -> Slots:
        raise NotImplementedError(_OWNER)

    def fold(self) -> SlotMap:
        raise NotImplementedError(_OWNER)
