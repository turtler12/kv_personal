"""Letter / choice answer extraction scorer (in-run benches; re-scoring). Owner: agent I (phase 2). STUB."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path

from kvt.evals.base import BenchItem, ResultRow, ScoreRow

_OWNER = "agent I: kvt/scoring/letter.py"

NAME = "letter"
VERSION = "TODO"   # code constant; set by agent I to the plotted legacy version


def score(rows: Sequence[ResultRow], items: Mapping[str, BenchItem], *, harness: Path | None) -> Iterator[ScoreRow]:
    raise NotImplementedError(_OWNER)
