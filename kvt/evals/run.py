"""The eval step body: (EvalSpec, ArmId, n, items, shard) -> the result RowLog (todo = wanted - present).
Owner: agent H. STUB."""

from __future__ import annotations

from pathlib import Path

from kvt.config.schema import EvalSpec, PairConfig, SpeedConfig
from kvt.evals.base import ArmId, ItemSet

_OWNER = "agent H: kvt/evals/run.py"


def run_eval(spec: EvalSpec, arm: ArmId, pair: PairConfig | None, *, n: int, items: ItemSet, shard: int | None,
             n_shards: int, speed: SpeedConfig) -> Path:
    raise NotImplementedError(_OWNER)
