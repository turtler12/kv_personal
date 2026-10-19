"""``_hot/ledger.sqlite``: step status, attempt, pid / pgid, heartbeat, rc, OOM knob halving, events
(SCHEMAS.md "Ledger"). Advisory: ``Step.done()`` decides. Owner: agent J (phase 2). STUB."""

from __future__ import annotations

from pathlib import Path

from kvt.pipeline.base import StepKey

_OWNER = "agent J: kvt/pipeline/ledger.py"


class Ledger:
    def __init__(self, path: Path) -> None:
        raise NotImplementedError(_OWNER)

    def status(self, key: StepKey) -> str:
        raise NotImplementedError(_OWNER)

    def mark(self, key: StepKey, status: str, **fields: object) -> None:
        raise NotImplementedError(_OWNER)

    def heartbeat(self, key: StepKey) -> None:
        raise NotImplementedError(_OWNER)
