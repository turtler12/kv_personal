"""Letter scorer of the reasoning-on letter evals (ZebraLogic, long QA ``*_think``): re-reads the option letter from
the stored text and checks it against the item's gold letter, as the old analyzers re-scored at read time
(``kvt.reason.read_results`` with the bench + ``outcome``): ``pred`` = :meth:`Reply.letter` (the eval's
``answer_pattern`` / ``boxed_fallback``) of :meth:`Reply.text` when the row finished, else None; outcome =
``looped`` | ``out_of_budget`` | ``unparseable`` (finished, no letter, or no answer: an unclosed think block under
``score_after_think``) | ``correct`` | ``wrong``; only ``correct`` counts (a looped row never does, even when its
letter matches). Pure Python, no harness."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path

from kvt.evals.base import BenchItem, ResultRow, ScoreRow
from kvt.scoring.base import SCORERS, register_scorer, score_file_name
from kvt.scoring.common import Reply, gen_outcome, score_row

NAME = "letter"
VERSION = SCORERS[NAME].version


def harness_lock(harness: Path | None) -> None:
    return None


def outcome(row: ResultRow, pred: str | None, gold: str) -> str:
    kind = gen_outcome(row)
    if kind is not None:
        return kind
    if pred is None:
        return "unparseable"
    return "correct" if pred == gold else "wrong"


@register_scorer(NAME)
def score(rows: Sequence[ResultRow], items: Mapping[str, BenchItem], *, harness: Path | None,
          reply: Reply) -> Iterator[ScoreRow]:
    name = score_file_name(NAME)
    for r in rows:
        item = items[r.id]
        text = reply.text(r) if r.finish == "stop" else None
        pred = reply.letter(text) if text is not None else None
        oc = outcome(r, pred, item.gold)
        yield score_row(r, name, correct=oc == "correct", score=float(oc == "correct"), harness_lock=None,
                        detail={"pred": pred, "outcome": oc})
