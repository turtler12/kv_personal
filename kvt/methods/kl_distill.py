"""Stage2 KVLingo learner on ``kvt/train/loop.py``: TrainableMap(adapter) over the stage-1 map, forward KL (LossConfig
terms via ``compute_loss``), padded batches, teacher memo, held-out forward-KL early stopping, resume.
Owner: agent D (phase 2). STUB."""

from __future__ import annotations

from typing import ClassVar

from kvt.config.schema import KLDistillConfig
from kvt.maps.artifact import SlotMap
from kvt.methods.base import Record, Stage2Context, register_stage2
from kvt.models.base import Capability

_OWNER = "agent D: kvt/methods/kl_distill.py"


@register_stage2
class KLDistill:
    kind: ClassVar[str] = "kl_distill"
    Config: ClassVar[type] = KLDistillConfig
    requires: ClassVar[Capability] = Capability.NONE   # per-layer loss terms add ATTENTION_PROBS (methods.base)

    def train(self, cfg: KLDistillConfig, base: SlotMap, ctx: Stage2Context) -> tuple[SlotMap, Record]:
        raise NotImplementedError(_OWNER)
