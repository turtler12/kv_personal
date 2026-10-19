"""The one stage-2 optimizer loop (kl_distill, lora_kl control): deterministic example order from the step, lr
schedule, held-out forward-KL checks (step 0 = the base), PatienceTracker, best snapshot, Checkpoint resume (params,
AdamW, best, tracker, step), stop signal. Owner: agent D (phase 2). STUB."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

from torch import Tensor, nn

from kvt.config.schema import OptimConfig, StopConfig
from kvt.data.base import Example
from kvt.train.base import StopSignal

_OWNER = "agent D: kvt/train/loop.py"


class PatienceTracker:
    def __init__(self, patience: int, min_delta: float) -> None:
        raise NotImplementedError(_OWNER)

    def update(self, step: int, value: float) -> bool:
        """Record a check; True when it is a new best."""
        raise NotImplementedError(_OWNER)

    @property
    def should_stop(self) -> bool:
        raise NotImplementedError(_OWNER)


def lr_at(step: int, optim: OptimConfig) -> float:
    raise NotImplementedError(_OWNER)


@dataclass
class LoopResult:
    best_step: int
    best_kl: float
    stopped_at: int
    curve: list[tuple[int, float]]
    best_state: dict[str, Tensor]


def train_loop(params: nn.Module, train: Sequence[Example], *, optim: OptimConfig, stop: StopConfig,
               step_loss: Callable[[Sequence[Example]], Tensor], heldout_kl: Callable[[], float],
               ckpt_name: str, stop_signal: StopSignal, log: Callable[[str], None]) -> LoopResult:
    raise NotImplementedError(_OWNER)
