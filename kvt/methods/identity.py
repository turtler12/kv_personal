"""Stats-free identity stage 1 for cache specs with exactly matching mapped geometry."""

from __future__ import annotations

from typing import ClassVar, Literal

import torch

from kvt.config.schema import IdentityConfig
from kvt.maps.artifact import SlotLayerMap, SlotMap
from kvt.methods.base import Record, Stage1Context, register_stage1
from kvt.methods.ridge import build_map
from kvt.models.base import CacheSpec, Capability, Slot


def _geometry(slot: Slot) -> tuple[tuple[int, ...], int, int]:
    return slot.layers, slot.width, slot.heads


def _compatible(source: CacheSpec, receiver: CacheSpec) -> None:
    """Require exactly the slot/layer/width/head geometry needed by a literal identity map."""
    src = {slot.name: slot for slot in source.slots}
    tgt = {slot.name: slot for slot in receiver.slots}
    if src.keys() != tgt.keys():
        missing = sorted(tgt.keys() - src.keys())
        extra = sorted(src.keys() - tgt.keys())
        raise ValueError(f"identity: slot names differ (missing from source {missing}, extra in source {extra})")
    if source.n_layers != receiver.n_layers:
        raise ValueError(f"identity: layer counts differ (source {source.n_layers}, receiver {receiver.n_layers})")
    for name in sorted(tgt):
        s, t = src[name], tgt[name]
        if _geometry(s) != _geometry(t):
            raise ValueError(
                f"identity: slot {name!r} geometry differs: source layers={s.layers}, width={s.width}, heads={s.heads}; "
                f"receiver layers={t.layers}, width={t.width}, heads={t.heads}"
            )
        if s.mapped != t.mapped:
            raise ValueError(f"identity: slot {name!r} mapped flags differ (source {s.mapped}, receiver {t.mapped})")


@register_stage1
class Identity:
    kind: ClassVar[str] = "identity"
    Config: ClassVar[type] = IdentityConfig
    requires: ClassVar[Capability] = Capability.NONE
    stats: ClassVar[Literal["none"]] = "none"
    target_cov: ClassVar[bool] = False

    def fit(self, cfg: IdentityConfig, ctx: Stage1Context) -> tuple[SlotMap, Record]:
        del cfg
        _compatible(ctx.src_cache, ctx.tgt_cache)
        layers = [
            SlotLayerMap(target_layer=layer, target_slot=slot.name, inputs=((layer, slot.name),), heads=slot.heads,
                         W=torch.eye(slot.width, dtype=torch.float32), x_mean=None, y_mean=None)
            for slot in ctx.tgt_cache.mapped_slots
            for layer in slot.layers
        ]
        result = build_map(ctx.src_spec.identity(), ctx.tgt_spec.identity(), ctx.tgt_cache, layers)
        return result, {"kind": self.kind, "stats": "none"}
