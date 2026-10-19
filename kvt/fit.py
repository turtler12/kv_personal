"""stage 1 -> stage 2 -> save SlotMap + record.json for one (pair, map). Owner: phase 3 (integration). STUB."""

from __future__ import annotations

from kvt.config.schema import PairConfig, SpeedConfig

_OWNER = "phase 3: kvt/fit.py"


def fit(pair: PairConfig, map_name: str, *, speed: SpeedConfig) -> str:
    """Fit (resumable) and return the run_key."""
    raise NotImplementedError(_OWNER)
