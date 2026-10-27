"""Prompt building per (EvalSpec, item, decoding model): the eval's items in fill order and the token ids of one
item's prompt.

Every text piece comes from ``EvalSpec.prompt``. Raw (choice) prompts start with the model's ``seq_prefix``; chat
prompts use the model's own chat format, multi-turn items as real chat turns. ``context_len`` = the tokens the arm's
prefix covers (``ctx``: the context piece; ``question``: question + options, the instruction and opening native;
``full``: all but the last token; qonly chat: 0)."""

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

__all__ = ["Prompt", "api_messages", "build_prompt", "chat_question", "eval_items", "head_ids", "native_head", "option_list",
           "round_robin"]


@dataclass(frozen=True)
class Prompt:
    """One prompt: ``ids``, ``context_len`` (leading tokens the arm's prefix covers), choice ``options``, resolved
    ``thinking`` and the API ``messages``."""

    ids: tuple[int, ...]
    context_len: int
    options: tuple[tuple[int, ...], ...]
    thinking: bool = False
    messages: tuple[Mapping[str, str], ...] = ()


def round_robin(items: Sequence[BenchItem]) -> list[BenchItem]:
    """Interleave items across documents in first-seen order: question 1 of every document, then 2, ..."""
    by_doc: dict[str, list[BenchItem]] = {}
    for it in items:
        by_doc.setdefault(it.context, []).append(it)
    depth = max((len(v) for v in by_doc.values()), default=0)
    return [v[r] for r in range(depth) for v in by_doc.values() if r < len(v)]


def eval_items(spec: EvalSpec, bench: BenchBase, which: ItemSet, *, rules: GlobalsConfig) -> list[BenchItem]:
    """The items of ``spec`` on ``which``, rendered, in fill order (the first n are the eval's n items)."""
    if spec.bench != bench.name:
        raise ValueError(f"{spec.id} runs bench {spec.bench!r}, not {bench.name!r}")
    items = list(bench.items(which, prompt=spec.prompt, rules=rules))
    return round_robin(items) if which == "eval" and spec.order == "round_robin" else items


def option_list(t: PromptTemplate, options: Sequence[str]) -> str:
    """The lettered option lines (``option_line`` per option, letters in order)."""
    if len(options) > len(t.letters):
        raise ValueError(f"too many options to letter: {len(options)}")
    return "".join(t.option_line.format(letter=letter, option=o) for letter, o in zip(t.letters, options, strict=False))


def _question_body(t: PromptTemplate, item: BenchItem) -> str:
    body = item.question + (option_list(t, item.options) if item.options else "")
    return body.strip() if t.strip_before_instruction else body


def chat_question(t: PromptTemplate, item: BenchItem) -> str:
    """The chat-format question of an item: task items as stored; otherwise question + lettered options + the chat
    instruction."""
    if item.meta.get(RENDERED) == "chat":
        return item.question
    return _question_body(t, item) + t.chat_instruction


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


def native_head(model: ModelSpec, tok: PreTrainedTokenizerBase, thinking: bool | None) -> tuple[int, ...]:
    """The receiver-native head of a mapped prefix: the encoded chat head for ``thinking``; None = raw (``seq_prefix``)."""
    if thinking is None:
        return tuple(seq_prefix_ids(model, tok))
    return tuple(encode(tok, for_spec(model).head_for(thinking)))


def head_ids(spec: EvalSpec, model: ModelSpec, tok: PreTrainedTokenizerBase, thinking: bool) -> tuple[int, ...]:
    """The :func:`native_head` every prompt of ``spec`` opens with for ``model``; every mapped arm's native head."""
    return native_head(model, tok, None if spec.mode == "choice" else thinking)


def build_prompt(spec: EvalSpec, item: BenchItem, model: ModelSpec, tok: PreTrainedTokenizerBase, *,
                 qonly: bool) -> Prompt:
    """The prompt of ``item`` under ``spec`` for decoding model ``model``."""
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
    """(question, first) of a chat prompt: ``first`` = text before the question in one user turn; None for a
    multi-turn item."""
    if spec.split in ("question", "stem"):
        if item.context or item.history or qonly or item.meta.get(RENDERED) == "chat":
            raise ValueError(f"{spec.id}: split {spec.split} needs a raw item without context or history ({item.id})")
        t = spec.prompt
        if spec.split == "stem":   # the same user text; only the question stem is mapped, the options stay native
            options = option_list(t, item.options).rstrip() if item.options else ""
            return options + t.chat_joiner + t.chat_instruction.strip(), item.question.rstrip()
        return t.chat_instruction.strip(), _question_body(t, item).strip() + t.chat_joiner
    question = chat_question(spec.prompt, item).strip()
    if item.history and not qonly:
        if item.context:
            raise ValueError(f"{spec.id}: item {item.id} has both a context and a chat history")
        return question, None
    if qonly:
        return question, ""
    context = item.context.strip()
    if spec.split == "ctx" and not context:
        raise ValueError(f"{spec.id}: split ctx, but item {item.id} has an empty context (use split full)")
    return question, (context + spec.prompt.chat_joiner if question else context)


def api_messages(spec: EvalSpec, item: BenchItem, *, qonly: bool) -> tuple[Mapping[str, str], ...]:
    """The chat messages an API backend receives for ``item`` (no tokenizer needed)."""
    question, first = _chat_parts(spec, item, qonly)
    if first is None:
        return (*(m.as_api() for m in item.history), {"role": "user", "content": question})
    return ({"role": "user", "content": first + question},)
