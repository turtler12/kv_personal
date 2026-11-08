"""QuALITY: multiple-choice reading comprehension over long documents (NYU, Pang et al. 2022).

Each question has 4 options and a single correct answer, so it scores exactly like our other
MC benchmarks (per-option continuation NLL, argmin). Unlike PIQA/HellaSwag/ARC the prompt needs
TWO dynamic fields -- the article (context) and the question -- which arrive as SEPARATE columns
in the dataset, so we hand them to `context=`/`tail=` instead of the single-field prompt_template.

The split is what makes the transfer experiment interesting: the A->B arm can prefill the long
article on model A and run only the question on model B (`A->B(ctx)`), or prefill the whole
prompt on A and let B decode just the answer (`A->B`, the full-prefill boundary). Both are
reported automatically because the row carries `context` and `tail`.

Why this is the long-context QA pick for the Qwen3 grid: articles average ~5k tokens (vs ARC's
one-line questions), which stresses prefill -- the stage where the A->B KV-cache transfer happens
-- while staying inside the 32k native window of 0.6B/1.7B/4B/8B. The `tasksource/QuALITY`
mirror is already flattened to one row per question (the original QuALITY jsonl is article-grouped),
so no expansion is needed here.

Dataset notes (verified against revision below):
  - `gold_label` is 1-INDEXED into `options` (1..4); we subtract 1 for the 0-indexed row label.
  - the `validation` split carries gold labels (2,086 questions); `train` has 2,523.
  - `difficult` (0/1) is carried through for an optional hard-only subset later; unused for now.

Safety: QuALITY articles fit 32k comfortably, but the benchmark path does no truncation, so we
cap the article at `_MAX_ARTICLE_CHARS` as a last-resort guard against a pathological outlier
overflowing the context window (keeps the head; a full-length article is never touched).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from .spec import mc_benchmark, register

_REV = "4892b065e6a40f44fa61bc406df4c35fe91e9290"

# ~25k tokens of article at ~4 chars/token, leaving headroom for the question, 4 options, the
# scored continuation and generation inside a 32k window. Normal QuALITY articles are far shorter.
_MAX_ARTICLE_CHARS = 100_000


def _choices(m: Mapping[str, Any]) -> list[str]:
    return [" " + str(opt) for opt in m["options"]]


def _label(m: Mapping[str, Any]) -> int:
    return int(m["gold_label"]) - 1  # QuALITY gold_label is 1-indexed


def _context(m: Mapping[str, Any]) -> str:
    """Prefill span (model A): the article, with a trailing separator before the question."""
    article = str(m["article"])
    if len(article) > _MAX_ARTICLE_CHARS:
        article = article[:_MAX_ARTICLE_CHARS]
    return f"{article}\n\n"


def _tail(m: Mapping[str, Any]) -> str:
    """Tail span (model B in A->B(ctx)): the question + answer cue."""
    return f"Question: {m['question']}\nAnswer:"


register(mc_benchmark(
    "quality",
    dataset_id="tasksource/QuALITY",
    revision=_REV,
    split="validation",
    question_key="question",          # used for deterministic selection + content hashing
    id_key="question_unique_id",
    choices=_choices,
    label=_label,                     # fn -> 0-indexed correct option
    context=_context,                 # article -> prefill on A
    tail=_tail,                       # question -> runs on B in the context-only split
    group_key="article_id",           # whole articles -> one context prefill per article
    metadata_keys=("article", "article_id", "question", "options", "gold_label", "difficult"),
    num_choices=4,
    examples=500,
))
