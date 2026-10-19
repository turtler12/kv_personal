"""Stage1 retrieval-weighted ridge: per-head weighted centered ridge (x_mean G = heads) from captures and the receiver's ATTENTION_SCORES mass, then select_k.select. Owner: agent C (phase 2). STUB."""

from __future__ import annotations

from typing import ClassVar, Literal

from kvt.config.schema import RwridgeConfig
from kvt.maps.artifact import SlotMap
from kvt.methods.base import Record, Stage1Context, register_stage1
from kvt.models.base import Capability

_OWNER = "agent C: kvt/methods/rwridge.py"


@register_stage1
class Rwridge:
    kind: ClassVar[str] = "rwridge"
    Config: ClassVar[type] = RwridgeConfig
    requires: ClassVar[Capability] = Capability.ATTENTION_SCORES
    stats: ClassVar[Literal["moments", "captures"]] = "captures"
    target_cov: ClassVar[bool] = False

    def fit(self, cfg: RwridgeConfig, ctx: Stage1Context) -> tuple[SlotMap, Record]:
        raise NotImplementedError(_OWNER)
