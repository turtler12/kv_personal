"""Stage1 top-k R^2 ridge: every k of the grid fitted from moments, then select_k.select (canonical rule). Owner: agent C (phase 2). STUB."""

from __future__ import annotations

from typing import ClassVar, Literal

from kvt.config.schema import TopkRidgeConfig
from kvt.maps.artifact import SlotMap
from kvt.methods.base import Record, Stage1Context, register_stage1
from kvt.models.base import Capability

_OWNER = "agent C: kvt/methods/topk_ridge.py"


@register_stage1
class TopkRidge:
    kind: ClassVar[str] = "topk_ridge"
    Config: ClassVar[type] = TopkRidgeConfig
    requires: ClassVar[Capability] = Capability.NONE
    stats: ClassVar[Literal["moments", "captures"]] = "moments"
    target_cov: ClassVar[bool] = False

    def fit(self, cfg: TopkRidgeConfig, ctx: Stage1Context) -> tuple[SlotMap, Record]:
        raise NotImplementedError(_OWNER)
