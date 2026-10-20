"""Stop rules over held-out checks: the ``StopConfig`` tagged union -> ``STOPPERS`` (shared by ``train_loop``, the
lora_kl control and attn_calib's snapshot selection).

A stopper sees checks ``(step, value)`` in order, lower is better. ``update`` returns True for a new best (``value <
best * (1 - min_delta)``; NaN never is), any other check adds one to ``bad``, and ``should_stop`` holds once ``bad >=
patience``. ``early_stop`` = that rule; ``fixed_best`` = never stop, strictly lower wins (patience inf, min_delta 0).
Ties go to the earliest check. ``state`` / ``load`` resume a stopper bit-exactly (floats as ``float.hex``).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field

from kvt.config.schema import EarlyStop, FixedBest, StopConfig
from kvt.store.checkpoint import hexf, unhexf


@dataclass
class PatienceTracker:
    """The stop rule of the module doc; ``curve`` = every check."""

    patience: float
    min_delta: float
    best: float = math.inf
    best_step: int | None = None
    bad: int = 0
    curve: dict[int, float] = field(default_factory=dict)

    def update(self, step: int, value: float) -> bool:
        """Record a check; True when it is a new best."""
        self.curve[int(step)] = float(value)
        if value == value and value < self.best * (1.0 - self.min_delta):
            self.best, self.best_step, self.bad = float(value), int(step), 0
            return True
        self.bad += 1
        return False

    @property
    def should_stop(self) -> bool:
        return self.bad >= self.patience

    def state(self) -> dict[str, object]:
        return {"best": hexf(self.best), "best_step": self.best_step, "bad": self.bad,
                "curve": [[k, hexf(v)] for k, v in sorted(self.curve.items())]}

    def load(self, state: Mapping[str, object]) -> None:
        self.best = unhexf(str(state["best"]))
        bs = state["best_step"]
        self.best_step = None if bs is None else int(bs)  # type: ignore[arg-type]
        self.bad = int(state["bad"])  # type: ignore[arg-type]
        self.curve = {int(k): unhexf(v) for k, v in state["curve"]}  # type: ignore[union-attr]


def _early_stop(cfg: EarlyStop) -> PatienceTracker:
    return PatienceTracker(cfg.patience, cfg.min_delta)


def _fixed_best(cfg: FixedBest) -> PatienceTracker:
    return PatienceTracker(math.inf, 0.0)


STOPPERS: dict[str, Callable[..., PatienceTracker]] = {"early_stop": _early_stop, "fixed_best": _fixed_best}


def stopper(cfg: StopConfig) -> PatienceTracker:
    """A fresh stopper of ``cfg``."""
    return STOPPERS[cfg.kind](cfg)
