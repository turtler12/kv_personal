"""Prompt building per (EvalSpec, item, decoding model): the eval set and its order, the thinking flag, and the token
ids of one item's prompt.

* **Raw (choice) formats** (old ``evaluate-benchmark``): ``letters`` = context + question + lettered options + answer
  cue, scored on the letters' continuations (single-token letter argmax + option mass); ``option_nll`` = context +
  question + answer cue, scored on each option's text continuation (mean token NLL). Raw prompts start with the
  decoding model's ``seq_prefix`` (Mistral ``<s>``; Qwen / ERNIE none), checked by ``exactly_one_start``.
* **Chat format** (generate / traces; old ``kvt.reason.build_ids``): the decoding model's chat format
  (``ModelSpec.chat``; a mapped arm's source prefills the receiver's ids), tokenised piecewise ``[head + context +
  "\\n\\n"] + [question + assistant opening]`` by :func:`kvt.models.chat.prompt_ids`. The chat question of an option
  bench = question + lettered options (stripped, or verbatim for ZebraLogic) + the bench's chat instruction.
* **Split** (critic #14): ``ctx`` = the source prefills the context piece (``context_len`` = its tokens);
  ``full`` = the source prefills everything but the last prompt token (short QA, whose rows have no context).
* **qonly** arms: choice formats replace the context by the bench's placeholder (old ``<bench>_qonly``; the
  placeholder piece is the native prefix); chat formats drop it (old ``Bq`` / ``Aq``; ``context_len`` = 0).

Every text piece comes from the bench's templates (``configs/evals/prompts/templates.toml``).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

from kvt.config.schema import EvalSpec, ModelSpec
from kvt.evals.base import BenchItem, ItemSet
from kvt.evals.benches.core import RENDERED, BenchBase
from kvt.evals.benches.templates import Templates
from kvt.models.base import exactly_one_start
from kvt.models.chat import encode, for_spec, prompt_ids, seq_prefix_ids

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase

__all__ = ["Prompt", "build_prompt", "chat_question", "eval_items", "resolve_thinking", "round_robin"]

QUESTION_FALLBACK = "Question: "   # old evaluate_benchmark._encode: a raw prompt of < 2 tokens is re-encoded with it


@dataclass(frozen=True)
class Prompt:
    """``ids`` = the whole prompt; ``context_len`` = leading tokens the arm's prefix covers (the mapped prefix of a
    ``ctx`` arm: the context piece; ``full``: all but the last token; 0 for chat qonly); ``options`` = per-option
    continuation ids (choice formats); ``thinking`` = the resolved thinking flag (chat); ``user`` = the user-turn
    content text (chat; what an OpenRouter backend receives)."""

    ids: tuple[int, ...]
    context_len: int
    options: tuple[tuple[int, ...], ...]
    thinking: bool = False
    user: str = ""


def resolve_thinking(spec: EvalSpec, model: ModelSpec) -> bool:
    """The thinking flag the decoding model runs ``spec`` with: ``toggle`` models follow the eval; an eval that needs
    a mode the model lacks (thinking on a ``never`` model, off on an ``always`` model) is refused (DECISIONS #23: the
    pair config must substitute or drop the eval)."""
    if spec.format != "chat":
        if spec.thinking:
            raise ValueError(f"{spec.id}: choice formats have no thinking mode")
        return False
    if model.thinking == "never" and spec.thinking:
        raise ValueError(f"{spec.id}: thinking on, but {model.name} has no thinking mode")
    if model.thinking == "always" and not spec.thinking:
        raise ValueError(f"{spec.id}: thinking off, but {model.name} always thinks (substitute a _think eval)")
    return spec.thinking


def round_robin(items: Sequence[BenchItem]) -> list[BenchItem]:
    """Interleave items across documents in first-seen order: question 1 of every document, then 2, ... (old
    ``reason_benches.round_robin``, keyed by the context)."""
    by_doc: dict[str, list[BenchItem]] = {}
    for it in items:
        by_doc.setdefault(it.context, []).append(it)
    docs = list(by_doc)
    depth = max((len(v) for v in by_doc.values()), default=0)
    return [by_doc[d][r] for r in range(depth) for d in docs if r < len(by_doc[d])]


def eval_items(spec: EvalSpec, bench: BenchBase, which: ItemSet,
               filter_tok: PreTrainedTokenizerBase | None) -> list[BenchItem]:
    """The items of ``spec`` on ``which`` in eval order (the first n are the eval's n items): the bench's canonical
    order, interleaved across documents for chat-format evals of document benches (old ``<bench>_think``)."""
    if spec.bench != bench.name:
        raise ValueError(f"{spec.id} runs bench {spec.bench!r}, not {bench.name!r}")
    items = list(bench.items(which, filter_tok))
    if which == "eval" and spec.format == "chat" and bench.round_robin_chat:
        items = round_robin(items)
    return items


def chat_question(t: Templates, item: BenchItem) -> str:
    """The chat-format question of an item: rendered task items as stored; otherwise question + lettered options
    (stripped when ``strip_before_instruction``) + the chat instruction."""
    if item.meta.get(RENDERED) == "chat":
        return item.question
    body = item.question + (t.option_list(item.options) if item.options else "")
    return (body.strip() if t.strip_before_instruction else body) + t.chat_instruction


def _context_len(spec: EvalSpec, n_ids: int, split: int, qonly: bool, item: BenchItem) -> int:
    if qonly and spec.mode != "choice":
        return 0
    if spec.split == "full":
        return n_ids - 1
    if split == 0:
        raise ValueError(f"{spec.id}: split ctx, but item {item.id} has no context piece (use split full)")
    return split


def _choice_prompt(spec: EvalSpec, t: Templates, item: BenchItem, model: ModelSpec, tok: PreTrainedTokenizerBase,
                   qonly: bool) -> Prompt:
    if item.meta.get(RENDERED) == "chat":
        raise ValueError(f"{spec.id}: item {item.id} carries a rendered chat question; choice formats need raw items")
    pre = list(seq_prefix_ids(model, tok))
    if spec.format == "letters":
        tail = item.question + t.option_list(item.options) + t.answer_cue
        conts = [t.continuation.format(option=letter) for letter in t.letters[: len(item.options)]]
    else:
        tail = item.question + t.answer_cue
        conts = [t.continuation.format(option=o) for o in item.options]
    if qonly and not item.context:
        raise ValueError(f"{spec.id}: qonly needs a context to replace (item {item.id})")
    context = t.qonly_context if qonly else item.context
    if context:
        ctx_ids, tail_ids = pre + encode(tok, context), encode(tok, tail)
        if len(ctx_ids) == len(pre) or not tail_ids:
            raise ValueError(f"{spec.id}: item {item.id} has an empty context or tail after tokenization")
        ids, split = ctx_ids + tail_ids, len(ctx_ids)
    else:
        body = encode(tok, tail)
        if len(body) < 2:
            body = encode(tok, QUESTION_FALLBACK + tail)
        ids, split = pre + body, 0
    exactly_one_start(ids, pre)
    return Prompt(ids=tuple(ids), context_len=_context_len(spec, len(ids), split, qonly, item),
                  options=tuple(tuple(encode(tok, c)) for c in conts))


def build_prompt(spec: EvalSpec, item: BenchItem, model: ModelSpec, tok: PreTrainedTokenizerBase, *,
                 qonly: bool, templates: Templates | None = None) -> Prompt:
    """The prompt of ``item`` under ``spec`` for decoding model ``model`` (module doc). ``templates`` default to the
    eval's bench's."""
    if templates is None:
        from kvt.evals.benches import bench

        templates = bench(spec.bench).templates
    thinking = resolve_thinking(spec, model)
    if spec.mode == "choice":
        return _choice_prompt(spec, templates, item, model, tok, qonly)
    question = chat_question(templates, item)
    context = None if qonly else item.context
    ids, split = prompt_ids(for_spec(model), tok, context=context, question=question, thinking=thinking)
    if context is None:
        user = question.strip()
    else:
        user = context.strip() + "\n\n" + question.strip() if question.strip() else context
    return Prompt(ids=tuple(ids), context_len=_context_len(spec, len(ids), split, qonly, item), options=(),
                  thinking=thinking, user=user)
