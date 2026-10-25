"""LoCoMo scorer: the official ``snap-research/locomo`` @ 3eb6f2c585f5 evaluation, reproduced line by line.
Answers are post-processed as ``hf_llm_utils.get_hf_answers`` (:func:`official_answer`) and scored as
``evaluation.eval_question_answering`` (:func:`locomo_score`: Porter-stemmed token F1; category 1 multi-part F1;
category 5 = 1 iff a "no information" phrase). Looped rows score 0; ``correct`` = score 1. ``nltk`` / ``regex`` load
lazily."""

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
    """hf_llm_utils.get_hf_answers' post-processing of one reply (category 5: option a iff ``(a)`` appears, else b)."""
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
    """evaluation.eval_question_answering's score of one post-processed answer."""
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
