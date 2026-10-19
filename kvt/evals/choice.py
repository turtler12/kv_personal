"""Choice mode (local only): letters argmax with option mass, or option-text mean NLL; batch 1 per doc with the prefix
shared across the doc's questions, options batched. Owner: agent H. STUB."""

from __future__ import annotations

from collections.abc import Sequence

from kvt.config.schema import EvalSpec, SpeedConfig
from kvt.evals.base import ArmId, BenchItem, ResultRow
from kvt.models.base import ModelAdapter

_OWNER = "agent H: kvt/evals/choice.py"


def run_choice(spec: EvalSpec, arm: ArmId, items: Sequence[BenchItem], receiver: ModelAdapter,
               source: ModelAdapter | None, *, speed: SpeedConfig) -> list[ResultRow]:
    raise NotImplementedError(_OWNER)
