"""LoCoMo scorer: the official evaluation of ``snap-research/locomo`` @ 3eb6f2c585f5, reproduced line by line.

1. **Answer post-processing** = ``task_eval/hf_llm_utils.py`` ``get_hf_answers`` (the open-model path, batch size 1):
   the reply (:meth:`Reply.text`) with ``\\"`` replaced by ``'``, stripped, its first line; category 5: lower-cased,
   option a if it contains ``(a)`` else option b (``meta["option_a"]`` / ``["option_b"]``: a reply without a letter
   counts as option b, exactly as the official code); otherwise lower-cased with ``(a)``, ``(b)``, ``a)``, ``b)`` and
   ``answer:`` removed, stripped.
2. **Score** = ``task_eval/evaluation.py`` ``eval_question_answering`` per row: categories 2 / 3 / 4 = ``f1_score``
   (category 3: the reference before its first ``;``); category 1 (multi-hop) = ``f1`` (prediction and reference split
   on commas, the mean over the reference parts of the best prediction part's ``f1_score``); category 5 = 1 when the
   answer contains ``no information available`` or ``not mentioned`` (case-insensitive), else 0. ``f1_score`` = token
   F1 of the Porter-stemmed (``nltk`` ``PorterStemmer``) words of ``normalize_answer`` (commas dropped, lower case,
   punctuation removed, the words a / an / the / and removed, whitespace collapsed).

Looped rows score 0 (no answer); a row that ran out of budget is graded on the text it has (the official evaluation
scores whatever the model returned within its 50 new tokens). ``correct`` = score 1. ``nltk`` (pinned 3.10.3 in uv.lock,
a dependency of the ``scorers`` extra's ``rouge-score``) and ``regex`` are imported on first use.
"""

from __future__ import annotations

import string
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from functools import cache
from pathlib import Path
from typing import Any

from kvt.evals.base import BenchItem, ResultRow, ScoreRow
from kvt.scoring.base import SCORERS, register_scorer, score_file_name
from kvt.scoring.common import Reply, score_row

NAME = "locomo"
VERSION = SCORERS[NAME].version
ADVERSARIAL_HITS = ("no information available", "not mentioned")
"""The official category-5 rule's accepted phrases (evaluation.py ``eval_question_answering``)."""


def harness_lock(harness: Path | None) -> None:
    return None


@cache
def _stem() -> Any:
    from nltk.stem import PorterStemmer

    return PorterStemmer().stem


@cache
def _articles() -> Any:
    import regex

    return regex.compile(r"\b(a|an|the|and)\b")


def official_answer(text: str, category: str, options: Mapping[str, str]) -> str:
    """hf_llm_utils.get_hf_answers' post-processing of one reply (module doc)."""
    answer = text.replace('\\"', "'").strip()
    answer = [w.strip() for w in answer.split("\n") if not w.strip().isspace()][0]
    if category == "5":
        answer = answer.lower().strip()
        return options["option_a"] if "(a)" in answer else options["option_b"]
    return answer.lower().replace("(a)", "").replace("(b)", "").replace("a)", "").replace("b)", "") \
        .replace("answer:", "").strip()


def normalize_answer(s: str) -> str:
    s = s.replace(",", "")
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = _articles().sub(" ", s)
    return " ".join(s.split())


def f1_score(prediction: str, ground_truth: str) -> float:
    stem = _stem()
    p = [stem(w) for w in normalize_answer(prediction).split()]
    g = [stem(w) for w in normalize_answer(ground_truth).split()]
    same = sum((Counter(p) & Counter(g)).values())
    if same == 0:
        return 0.0
    precision, recall = same / len(p), same / len(g)
    return (2 * precision * recall) / (precision + recall)


def f1_multi(prediction: str, ground_truth: str) -> float:
    preds = [p.strip() for p in prediction.split(",")]
    golds = [g.strip() for g in ground_truth.split(",")]
    return sum(max(f1_score(p, g) for p in preds) for g in golds) / len(golds)


def locomo_score(answer: str, gold: str, category: str) -> float:
    """evaluation.eval_question_answering's score of one post-processed answer (module doc)."""
    if category == "3":
        gold = gold.split(";")[0].strip()
    if category in ("2", "3", "4"):
        return f1_score(answer, gold)
    if category == "1":
        return f1_multi(answer, gold)
    if category == "5":
        return float(any(h in answer.lower() for h in ADVERSARIAL_HITS))
    raise ValueError(f"locomo: unknown category {category!r}")


@register_scorer(NAME)
def score(rows: Sequence[ResultRow], items: Mapping[str, BenchItem], *, harness: Path | None,
          reply: Reply) -> Iterator[ScoreRow]:
    name = score_file_name(NAME)
    for r in rows:
        item = items[r.id]
        cat = item.meta["cat"]
        text = None if r.looped else reply.text(r)
        answer = None if text is None else official_answer(text, cat, item.meta)
        s = 0.0 if answer is None else locomo_score(answer, item.gold, cat)
        yield score_row(r, name, correct=s == 1.0, score=s, harness_lock=None,
                        detail={"kind": "looped" if r.looped else "ok", "finish": r.finish,
                                "category": item.meta["category"], "answer": answer})
