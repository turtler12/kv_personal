"""One config-driven 1013_p1-style plot (``kind=pair|ladder``): groups from the eval registry, bars from the pair's
arms, chance + qonly lines, screen phase on the common prefix with pending k/N, footer with backend / GPU / commit per
arm and mix warnings. Owner: agent I (phase 2). STUB."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from kvt.config.schema import PipelineConfig, PlotConfig

_OWNER = "agent I: kvt/analysis/plot.py"


def plot(cfg: PlotConfig, pipeline: PipelineConfig, *, phase: Literal["screen", "full"], out: Path) -> Path:
    raise NotImplementedError(_OWNER)
