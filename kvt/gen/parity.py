"""Optional ~20-row local-vs-OpenRouter parity report (teacher-forced per-token NLL of OpenRouter text through local HF
vs local samples; prompt-token agreement). Never blocks. Owner: agent F (phase 2). STUB."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from kvt.config.schema import ModelSpec, OpenRouterEndpoint

_OWNER = "agent F: kvt/gen/parity.py"


def parity_report(spec: ModelSpec, endpoint: OpenRouterEndpoint, *, n: int, out: Path) -> Mapping[str, object]:
    raise NotImplementedError(_OWNER)
