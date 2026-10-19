"""Stage1 Recolor (HeteroFold base): moment matching over {pi-radius, pi, pi+radius}; requires ATTENTION_OUTPUT so MLA pairs fail at plan (critic #5). Owner: agent C (phase 2). STUB."""

from __future__ import annotations

from typing import ClassVar, Literal

from kvt.config.schema import RecolorConfig
from kvt.maps.artifact import SlotMap
from kvt.methods.base import Record, Stage1Context, register_stage1
from kvt.models.base import Capability

_OWNER = "agent C: kvt/methods/recolor.py"


@register_stage1
class Recolor:
    kind: ClassVar[str] = "recolor"
    Config: ClassVar[type] = RecolorConfig
    requires: ClassVar[Capability] = Capability.ATTENTION_OUTPUT
    stats: ClassVar[Literal["moments", "captures"]] = "moments"
    target_cov: ClassVar[bool] = True

    def fit(self, cfg: RecolorConfig, ctx: Stage1Context) -> tuple[SlotMap, Record]:
        raise NotImplementedError(_OWNER)
