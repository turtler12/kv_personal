"""RULER scorer (the RULER reference metric, ``NVIDIA/RULER`` ``eval/synthetic/constants.py``): the reply
(:meth:`Reply.text`, non-printable characters dropped, stripped) against the item's reference strings (``gold`` = their
JSON list), case-insensitive substring tests: ``string_match_all`` (the share of references the reply contains) for
the needle, variable-tracking and word-extraction tasks, ``string_match_part`` (1 when it contains any reference) for
``qa_1`` / ``qa_2``. Kinds: ``looped`` / ``out_of_budget`` (score 0, as every free-text scorer here), ``ok``. Pure
Python, no harness."""

from __future__ import annotations

import json
import re
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path

from kvt.evals.base import BenchItem, ResultRow, ScoreRow
from kvt.scoring.base import SCORERS, register_scorer, score_file_name
from kvt.scoring.common import Reply, gen_outcome, score_row

NAME = "ruler"
VERSION = SCORERS[NAME].version
PART_TASKS = frozenset({"qa_1", "qa_2"})
_NONPRINT = re.compile(r"[\x00-\x1f]")


def harness_lock(harness: Path | None) -> None:
    return None


def ruler_score(pred: str, refs: Sequence[str], task: str) -> float:
    """RULER's string_match_all / string_match_part of one reply (module doc)."""
    p = _NONPRINT.sub("\n", pred).strip().lower()
    hits = [r.lower() in p for r in refs]
    if not hits:
        return 0.0
    return float(any(hits)) if task in PART_TASKS else sum(hits) / len(hits)


@register_scorer(NAME)
def score(rows: Sequence[ResultRow], items: Mapping[str, BenchItem], *, harness: Path | None,
          reply: Reply) -> Iterator[ScoreRow]:
    name = score_file_name(NAME)
    for r in rows:
        item = items[r.id]
        kind = gen_outcome(r)
        text = reply.text(r) if kind is None else None
        s = 0.0 if text is None else ruler_score(text, json.loads(item.gold), item.meta["task"])
        yield score_row(r, name, correct=s == 1.0, score=s, harness_lock=None,
                        detail={"kind": kind or "ok", "task": item.meta["task"], "length": item.meta["length"]})
