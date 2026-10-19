"""Stage1 relative-depth ridge (KVLingo stage 1): band of nu source layers per target layer, routed slots, uncentered or centered, per-slot intercept none | fit | auto (held-out NRMSE). Owner: agent C (phase 2). STUB."""

from __future__ import annotations

from typing import ClassVar, Literal

from kvt.config.schema import ReldepthRidgeConfig
from kvt.maps.artifact import SlotMap
from kvt.methods.base import Record, Stage1Context, register_stage1
from kvt.models.base import Capability

_OWNER = "agent C: kvt/methods/reldepth_ridge.py"


@register_stage1
class ReldepthRidge:
    kind: ClassVar[str] = "reldepth_ridge"
    Config: ClassVar[type] = ReldepthRidgeConfig
    requires: ClassVar[Capability] = Capability.NONE
    stats: ClassVar[Literal["moments", "captures"]] = "moments"
    target_cov: ClassVar[bool] = False

    def fit(self, cfg: ReldepthRidgeConfig, ctx: Stage1Context) -> tuple[SlotMap, Record]:
        raise NotImplementedError(_OWNER)
