"""Step bodies (scorer_env, answers, traces, stats, fit, native, eval, control, score, plot, parity) implementing
``kvt.pipeline.base.Step``, and ``kvt step <key>``. Owner: phase 3 (integration). STUB."""

from __future__ import annotations

_OWNER = "phase 3: kvt/pipeline/steps.py"


def run_step(key: str) -> int:
    """Body of ``python -m kvt step <key>``: rebuild the DAG, find the step, run it; exit code."""
    raise NotImplementedError(_OWNER)
