"""Prompt building per (EvalSpec, item, decoding model): the eval's items in fill order and the token ids of one
item's prompt. Every text piece comes from the eval's templates (``EvalSpec.prompt``, DECISIONS #16).

* **Raw (choice) formats** (old ``evaluate-benchmark``): ``letters`` = context + question + lettered options + answer
  cue, scored on the letters' continuations (single-token letter argmax + option mass); ``option_nll`` = context +
  question + answer cue, scored on each option's text continuation (mean token NLL). Raw prompts start with the
  decoding model's ``seq_prefix`` (Mistral ``<s>``; Qwen none), checked by ``exactly_one_start``; a prompt of
  fewer than 2 tokens is re-encoded with ``short_fallback``.
* **Chat format** (generate / traces; old ``kvt.reason.build_ids``): the decoding model's chat format, tokenised
  piecewise by :func:`kvt.models.chat.prompt_ids`: ``first`` = the stripped context + ``chat_joiner`` (the context
  verbatim when the question is blank), ``rest`` = the stripped question. The chat question of an option bench =
  question + lettered options (stripped, or verbatim with ``strip_before_instruction`` false) + ``chat_instruction``.
  The thinking flag is the eval's, resolved by :func:`kvt.models.thinking.resolve_thinking` (refused when the model
  lacks the mode).
* **Split** (critic #14): ``ctx`` = the source prefills the context piece (``context_len`` = its tokens);
  ``full`` = the source prefills everything but the last prompt token (short QA, whose rows have no context).
* **qonly** arms: choice formats replace the context by ``qonly_context`` (old ``<bench>_qonly``; the placeholder
  piece is the native prefix); chat formats drop it (``globals [evals].qonly_chat = "drop"``, old ``Bq`` / ``Aq``;
  ``context_len`` = 0).
* **Multi-turn items** (``BenchItem.history``; MRCR, lily-merge decision 6d): the prior turns are rendered as REAL
  chat turns in the decoding model's format and the question is a new final user turn
  (:func:`kvt.models.chat.conversation_ids`); ``context_len`` = the history's tokens (the mapped piece: the opener and
  every prior turn with its markers), the final user turn and the assistant opening are native. qonly drops the
  history (the ask alone). An API backend receives the prior turns + the ask as messages (:attr:`Prompt.messages`).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

from kvt.config.schema import EvalSpec, GlobalsConfig, ModelSpec, PromptTemplate
from kvt.evals.base import BenchItem, ItemSet
from kvt.evals.benches.core import RENDERED, BenchBase
from kvt.models.base import exactly_one_start
from kvt.models.chat import conversation_ids, encode, for_spec, prompt_ids, seq_prefix_ids
from kvt.models.thinking import resolve_thinking

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase

__all__ = ["Prompt", "api_messages", "build_prompt", "chat_question", "eval_items", "head_ids", "option_list", "round_robin"]


@dataclass(frozen=True)
class Prompt:
    """``ids`` = the whole prompt; ``context_len`` = leading tokens the arm's prefix covers (the mapped prefix of a
    ``ctx`` arm: the context piece; ``full``: all but the last token; 0 for chat qonly); ``options`` = per-option
    continuation ids (choice formats); ``thinking`` = the resolved thinking flag (chat); ``messages`` = the chat
    messages an OpenRouter backend receives (chat: the prior turns of a multi-turn item + the user turn)."""

    ids: tuple[int, ...]
    context_len: int
    options: tuple[tuple[int, ...], ...]
    thinking: bool = False
    messages: tuple[Mapping[str, str], ...] = ()


def round_robin(items: Sequence[BenchItem]) -> list[BenchItem]:
    """Interleave items across documents in first-seen order: question 1 of every document, then 2, ... (old
    ``reason_benches.round_robin``, keyed by the context)."""
    by_doc: dict[str, list[BenchItem]] = {}
    for it in items:
        by_doc.setdefault(it.context, []).append(it)
    depth = max((len(v) for v in by_doc.values()), default=0)
    return [v[r] for r in range(depth) for v in by_doc.values() if r < len(v)]


def eval_items(spec: EvalSpec, bench: BenchBase, which: ItemSet, *, rules: GlobalsConfig) -> list[BenchItem]:
    """The items of ``spec`` on ``which``, rendered with its templates, in fill order (the first n are the eval's n
    items): eval items in ``spec.order`` (``bench`` canonical, ``round_robin`` across documents); task splits in
    their own order."""
    if spec.bench != bench.name:
        raise ValueError(f"{spec.id} runs bench {spec.bench!r}, not {bench.name!r}")
    items = list(bench.items(which, prompt=spec.prompt, rules=rules))
    return round_robin(items) if which == "eval" and spec.order == "round_robin" else items


def option_list(t: PromptTemplate, options: Sequence[str]) -> str:
    """The lettered option lines (``option_line`` per option, letters in order)."""
    if len(options) > len(t.letters):
        raise ValueError(f"too many options to letter: {len(options)}")
    return "".join(t.option_line.format(letter=letter, option=o) for letter, o in zip(t.letters, options, strict=False))


def chat_question(t: PromptTemplate, item: BenchItem) -> str:
    """The chat-format question of an item: rendered task items as stored; otherwise question + lettered options
    (stripped when ``strip_before_instruction``) + the chat instruction."""
    if item.meta.get(RENDERED) == "chat":
        return item.question
    body = item.question + (option_list(t, item.options) if item.options else "")
    return (body.strip() if t.strip_before_instruction else body) + t.chat_instruction


def _context_len(spec: EvalSpec, n_ids: int, split: int, qonly: bool, item: BenchItem) -> int:
    if qonly and spec.mode != "choice":
        return 0
    if spec.split == "full":
        return n_ids - 1
    if split == 0:
        raise ValueError(f"{spec.id}: split ctx, but item {item.id} has no context piece (use split full)")
    return split


def _choice_prompt(spec: EvalSpec, item: BenchItem, model: ModelSpec, tok: PreTrainedTokenizerBase,
                   qonly: bool) -> Prompt:
    t = spec.prompt
    if item.meta.get(RENDERED) == "chat":
        raise ValueError(f"{spec.id}: item {item.id} carries a rendered chat question; choice formats need raw items")
    pre = list(seq_prefix_ids(model, tok))
    if spec.format == "letters":
        tail = item.question + option_list(t, item.options) + t.answer_cue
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
            body = encode(tok, t.short_fallback + tail)
        ids, split = pre + body, 0
    exactly_one_start(ids, pre)
    return Prompt(ids=tuple(ids), context_len=_context_len(spec, len(ids), split, qonly, item),
                  options=tuple(tuple(encode(tok, c)) for c in conts))


def head_ids(spec: EvalSpec, model: ModelSpec, tok: PreTrainedTokenizerBase, thinking: bool) -> tuple[int, ...]:
    """The context-free head every prompt of ``spec`` opens with for decoding model ``model``: a chat prompt's
    ``encode(head_for(thinking))`` (Gemma 4: ``<bos><|turn>user\n``), a raw (choice) prompt's ``seq_prefix`` ids
    (``()`` = none). Every mapped arm's receiver-native head (D27; ``kvt.maps.bridge.head_rows`` checks that the
    prompt's own ids open with it)."""
    if spec.mode == "choice":
        return tuple(seq_prefix_ids(model, tok))
    return tuple(encode(tok, for_spec(model).head_for(thinking)))


def build_prompt(spec: EvalSpec, item: BenchItem, model: ModelSpec, tok: PreTrainedTokenizerBase, *,
                 qonly: bool) -> Prompt:
    """The prompt of ``item`` under ``spec`` for decoding model ``model`` (module doc)."""
    if spec.mode == "choice":
        return _choice_prompt(spec, item, model, tok, qonly)
    thinking = resolve_thinking(spec.thinking, model, None, None)
    question, first = _chat_parts(spec, item, qonly)
    if first is None:
        ids, split = conversation_ids(for_spec(model), tok, item.history, question, thinking=thinking)
    else:
        ids, split = prompt_ids(for_spec(model), tok, first=first, rest=question, thinking=thinking)
    return Prompt(ids=tuple(ids), context_len=_context_len(spec, len(ids), split, qonly, item), options=(),
                  thinking=thinking, messages=api_messages(spec, item, qonly=qonly))


def _chat_parts(spec: EvalSpec, item: BenchItem, qonly: bool) -> tuple[str, str | None]:
    """(question, first) of a chat prompt: ``first`` = the text before the question in ONE user turn, None for a
    multi-turn item (its prior turns are the history)."""
    question = chat_question(spec.prompt, item).strip()
    if item.history and not qonly:
        if item.context:
            raise ValueError(f"{spec.id}: item {item.id} has both a context and a chat history")
        return question, None
    if qonly:
        return question, ""
    return question, (item.context.strip() + spec.prompt.chat_joiner if question else item.context)


def api_messages(spec: EvalSpec, item: BenchItem, *, qonly: bool) -> tuple[Mapping[str, str], ...]:
    """The chat messages an API backend receives for a chat prompt of ``item`` (:attr:`Prompt.messages`; no
    tokenizer needed)."""
    question, first = _chat_parts(spec, item, qonly)
    if first is None:
        return (*(m.as_api() for m in item.history), {"role": "user", "content": question})
    return ({"role": "user", "content": first + question},)
