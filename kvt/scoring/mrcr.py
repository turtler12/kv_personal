"""OpenAI MRCR scorer (the dataset card's ``grade``): 0 unless the reply starts with the item's random prefix, else the
SequenceMatcher ratio with the prefix removed. Out-of-budget rows are graded as returned; looped rows score 0."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from difflib import SequenceMatcher
from pathlib import Path

from kvt.evals.base import BenchItem, ResultRow, ScoreRow
from kvt.scoring.base import SCORERS, register_scorer, score_file_name
from kvt.scoring.common import Reply, score_row

NAME = "mrcr"
VERSION = SCORERS[NAME].version


def harness_lock(harness: Path | None) -> None:
    return None


def grade(response: str, answer: str, prefix: str) -> float:
    """The dataset card's grade."""
    if not response.startswith(prefix):
        return 0.0
    return SequenceMatcher(None, response.removeprefix(prefix), answer.removeprefix(prefix)).ratio()


@register_scorer(NAME)
def score(rows: Sequence[ResultRow], items: Mapping[str, BenchItem], *, harness: Path | None,
          reply: Reply) -> Iterator[ScoreRow]:
    name = score_file_name(NAME)
    for r in rows:
        item = items[r.id]
        text = None if r.looped else reply.text(r)
        s = 0.0 if text is None else grade(text.lstrip(), item.gold, item.meta["prefix"])
        kind = "looped" if r.looped else "prefix_missing" if text is not None and not text.lstrip().startswith(
            item.meta["prefix"]) else "ok"
        yield score_row(r, name, correct=s == 1.0, score=s, harness_lock=None,
                        detail={"kind": kind, "finish": r.finish, "needles": item.meta["needles"],
                                "bin": item.meta["bin"]})
