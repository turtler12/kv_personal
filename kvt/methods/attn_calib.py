"""Stage2 HeteroFold output-side rank-r calibration y0 + (y0 B) G per target layer x {k, v}, folded into W and y_mean.
Its own per-layer-group loop (memory-sized layer groups) with (B, G) snapshots every ``stop.eval_every`` per-layer
steps and post-hoc whole-map snapshot selection by the held-out e2e KL (critic #2); shares only PatienceTracker, the
held-out KL evaluator and Checkpoint. Resume unit: (layer group, per-layer step) + the snapshot set.
Owner: agent E (phase 2, wave 2). STUB."""

from __future__ import annotations

from typing import ClassVar

from kvt.config.schema import AttnCalibConfig
from kvt.maps.artifact import SlotMap
from kvt.methods.base import Record, Stage2Context, register_stage2
from kvt.models.base import Capability

_OWNER = "agent E: kvt/methods/attn_calib.py"


@register_stage2
class AttnCalib:
    kind: ClassVar[str] = "attn_calib"
    Config: ClassVar[type] = AttnCalibConfig
    requires: ClassVar[Capability] = Capability.ATTENTION_OUTPUT

    def train(self, cfg: AttnCalibConfig, base: SlotMap, ctx: Stage2Context) -> tuple[SlotMap, Record]:
        raise NotImplementedError(_OWNER)
