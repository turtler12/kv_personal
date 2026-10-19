"""Controls: A+LoRA (``LoraKLControl``: LoRA on the source trained by forward KL to the receiver on the task-map's trace
items, same loop / stopping) and A+FT (``SftControl``: full | lora, CE [+ KD], targets gold | traces). Checkpoints in
``controls/<pair>/<control_key>/`` (SCHEMAS.md "Control checkpoint"). Owner: agent E (phase 2, wave 2). STUB."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from kvt.config.schema import LoraKLControl, ModelSpec, SftControl, SpeedConfig
from kvt.models.base import ModelAdapter
from kvt.store.checkpoint import Checkpoint
from kvt.train.base import StopSignal

_OWNER = "agent E: kvt/controls/finetune.py"


@dataclass
class ControlContext:
    source: ModelSpec
    receiver: ModelSpec
    control_key: str
    out_dir: Path
    ckpt: Checkpoint
    speed: SpeedConfig
    stop: StopSignal
    log: Callable[[str], None]


def train_lora_kl(cfg: LoraKLControl, ctx: ControlContext) -> str:
    """Train and save; return the checkpoint digest."""
    raise NotImplementedError(_OWNER)


def train_sft(cfg: SftControl, ctx: ControlContext) -> str:
    raise NotImplementedError(_OWNER)


def apply_control(base: ModelAdapter, ckpt_dir: Path) -> ModelAdapter:
    """The source adapter with the control's weights (LoRA merged for decoding / full weights loaded)."""
    raise NotImplementedError(_OWNER)
