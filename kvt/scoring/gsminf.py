"""GSM-Infinite scorer: the official answer extraction of ``Infini-AI-Lab/gsm_infinite`` ``pred/eval_realistic.py``
(ordered keywords, the integer up to each keyword's end mark) and an exact integer match; ``looped`` /
``out_of_budget`` / ``unparseable`` score 0. Pure Python."""

from __future__ import annotations

import re
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path

from kvt.evals.base import BenchItem, ResultRow, ScoreRow
from kvt.scoring.base import SCORERS, register_scorer, score_file_name
from kvt.scoring.common import Reply, gen_outcome, score_row

NAME = "gsminf"
VERSION = SCORERS[NAME].version
# (keyword, end mark; None = the digits after it), in the official order; "oxed{" and "is " search from the end.
KEYWORDS = (("answer: ", "."), ("solution: ", "."), ("oxed{", "}"), ("**answer:** ", "."), ("**answer: ", "**"),
            ("final answer: answer: ", "."), ("\nanswer: ", "."), (r"\text{answer: } ", None), ("is ", "."),
            ("answer: ", "\n"))
FROM_END = frozenset({"oxed{", "is "})


def harness_lock(harness: Path | None) -> None:
    return None


def official_answer(text: str) -> int | None:
    """The integer the official ``criteriaoutput`` reads from a reply, else None."""
    t = re.sub(".\x08", "b", text).lower()
    for kw, end in KEYWORDS:
        b = t.rfind(kw) if kw in FROM_END else t.find(kw)
        if b == -1:
            continue
        s = b + len(kw)
        if end is None:
            e = s
            while e < len(t) and t[e].isdigit():
                e += 1
        else:
            e = t.find(end, s)
            e = len(t) if e == -1 else e
        try:
            return int(t[s:e])
        except ValueError:
            continue
    return None


@register_scorer(NAME)
def score(rows: Sequence[ResultRow], items: Mapping[str, BenchItem], *, harness: Path | None,
          reply: Reply) -> Iterator[ScoreRow]:
    name = score_file_name(NAME)
    for r in rows:
        item = items[r.id]
        kind = gen_outcome(r)
        text = reply.text(r) if kind is None else None
        pred = official_answer(text) if text is not None else None
        oc = kind or ("unparseable" if pred is None else "correct" if pred == int(item.gold) else "wrong")
        yield score_row(r, name, correct=oc == "correct", score=float(oc == "correct"), harness_lock=None,
                        detail={"pred": pred, "outcome": oc, "bucket": item.meta.get("bucket")})
