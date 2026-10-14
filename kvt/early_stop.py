"""Early stopping of the learned second stages (KVLingo distillation, HeteroFold calibration) by END-TO-END held-out
continuation KL.

Both stages take a ``stopping`` field:

* ``"fixed_best"`` (default) -- the historical behaviour, bit-for-bit unchanged: train the whole budget, keep the
  stage's own best checkpoint (KVLingo: held-out KL every ``eval_every`` steps; HeteroFold: per-layer best epoch by
  the per-layer held-out attention loss).
* ``"early_stop"`` -- checks of the end-to-end held-out continuation KL (mean over the stage's held-out docs of the
  full-vocab forward KL(B native || B on the mapped prefix) over the last ``continuation`` tokens) at step 0 (the
  untrained first-stage map, always a candidate) and every N steps; a check is a NEW BEST iff
  ``kl < best * (1 - es_min_delta)``; after ``es_patience`` consecutive checks without a new best, stop; return the
  best checkpoint. :class:`PatienceTracker` is that rule, shared by both stages.

The KL is the same quantity in both stages but computed by two code paths: HeteroFold scores through the evaluation
path (``kvt.attn_calib.e2e_heldout_kl`` -> ``kvt.arm.bridge_cache``, map applied in bf16); generic KVLingo scores
through its training objective (``DocObjective.loss(pure_kl=True)``, map applied in fp32). Docs, positions and teacher
are identical. Task mode (``data="traces"``): both stages score the val-item trace KL with ``kvt.task_stage2.TraceKL``
(the evaluation path).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field

STOPPING = ("fixed_best", "early_stop")


def validate(owner: str, stopping: str, es_patience: int, es_min_delta: float, *,
             defaults: dict[str, object], values: dict[str, object]) -> None:
    """Refuse unknown ``stopping`` values, bad early-stopping knobs, and early-stopping knobs set away from their
    defaults under ``fixed_best`` (they would change the run hash without changing the run)."""

    if stopping not in STOPPING:
        raise ValueError(f"{owner}: stopping must be one of {STOPPING}, got {stopping!r}")
    if stopping == "fixed_best":
        moved = [k for k, v in values.items() if v != defaults[k]]
        if moved:
            raise ValueError(f"{owner}: {moved} apply only to stopping='early_stop' (stopping='fixed_best')")
        return
    if int(es_patience) < 1:
        raise ValueError(f"{owner}: es_patience must be >= 1, got {es_patience}")
    if not 0.0 <= float(es_min_delta) < 1.0:
        raise ValueError(f"{owner}: es_min_delta must be in [0, 1), got {es_min_delta}")


@dataclass
class PatienceTracker:
    """The early-stopping rule over a sequence of checks ``(step, value)`` (lower is better).

    ``update`` returns True when the check is a new best (``value < best * (1 - min_delta)``; NaN never is). A check
    that is not a new best increments ``bad``; ``exhausted`` once ``bad >= patience``."""

    patience: int
    min_delta: float
    best: float = math.inf
    best_step: int | None = None
    bad: int = 0
    curve: dict[int, float] = field(default_factory=dict)

    def update(self, step: int, value: float) -> bool:
        self.curve[int(step)] = float(value)
        if value == value and value < self.best * (1.0 - self.min_delta):
            self.best, self.best_step, self.bad = float(value), int(step), 0
            return True
        self.bad += 1
        return False

    @property
    def exhausted(self) -> bool:
        return self.bad >= self.patience

    def curve_json(self) -> str:
        return json.dumps({str(k): v for k, v in sorted(self.curve.items())})
