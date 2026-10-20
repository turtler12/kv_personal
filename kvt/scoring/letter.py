"""Letter scorer of the reasoning-on letter evals (ZebraLogic, long QA ``*_think``): re-extracts the option letter
from the stored text and checks it against the item's gold letter, exactly as the old analyzers re-scored at read time
(``kvt.reason.read_results`` with the bench + ``outcome``): ``pred`` = the bench's letter parse
(``kvt.evals.benches.extract.letter_extractor``: last ``Answer: X``, else a letter inside the last box) of
:meth:`Reply.final` when the row finished, else None; outcome = ``looped`` | ``out_of_budget`` | ``unparseable``
(finished, no letter) | ``correct`` | ``wrong``; only ``correct`` counts (a looped row never does, even when its
letter matches). Pure Python, no harness."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path

from kvt.evals.base import BenchItem, ResultRow, ScoreRow
from kvt.evals.benches.extract import letter_extractor
from kvt.scoring.base import SCORERS, score_file_name
from kvt.scoring.common import Reply, score_row

NAME = "letter"
VERSION = SCORERS[NAME].version


def harness_lock(harness: Path | None) -> None:
    return None


def outcome(row: ResultRow, pred: str | None, gold: str) -> str:
    if row.looped:
        return "looped"
    if row.finish != "stop":
        return "out_of_budget"
    if pred is None:
        return "unparseable"
    return "correct" if pred == gold else "wrong"


def score(rows: Sequence[ResultRow], items: Mapping[str, BenchItem], *, harness: Path | None,
          reply: Reply) -> Iterator[ScoreRow]:
    extract = letter_extractor()
    name = score_file_name(NAME)
    for r in rows:
        item = items[r.id]
        pred = extract(reply.final(r.text or "")) if r.finish == "stop" else None
        oc = outcome(r, pred, item.gold)
        yield score_row(r, name, correct=oc == "correct", score=float(oc == "correct"), harness_lock=None,
                        detail={"pred": pred, "outcome": oc})
