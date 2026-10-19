"""Chat formats as data: the one-user-turn markup of every model family, selected by ``ModelSpec.chat`` (+
``chat_options``). There is no tokenizer sniffing and no model-name lookup: the format is named in the model TOML, and
the chat format always follows the DECODING model (a mapped arm's source prefills in the receiver's format).

A one-user-turn prompt is laid out as ::

    head + <user content> + tail + (think_on | think_off)        (the model then generates its assistant turn)

``head`` opens the conversation and the user turn (it owns the format's start tokens: Mistral ``<s>``, GLM
``[gMASK]<sop>``, ERNIE ``<|begin_of_sentence|>``); ``tail`` closes the user turn and opens the assistant turn;
``think_on`` / ``think_off`` follow ``tail`` for a thinking-on / -off turn (Qwen3 off = the empty think block of
``enable_thinking=False``; GLM-4.7 on = the template's own ``<think>``). A format without a thinking toggle serves every
request as the plain turn (``tail`` alone). Every string is byte-equal to the pinned ``chat_template`` output
(``tests/models/test_chat.py``):

=============  =========================================================================================================
qwen3          ``<|im_start|>user\\n`` .. ``<|im_end|>\\n<|im_start|>assistant\\n``; off: + ``<think>\\n\\n</think>\\n\\n``
mistral3       Mistral-Medium-3.5-128B's template (used by BOTH Mistral models, so every arm sees identical ids) with
               an empty system prompt and ``reasoning_effort="none"``: ``<s>[SYSTEM_PROMPT][/SYSTEM_PROMPT]
               [MODEL_SETTINGS]{"reasoning_effort": "none"}[/MODEL_SETTINGS][INST]`` .. ``[/INST]``; no toggle
ernie4_5       ``<|begin_of_sentence|>User: `` .. ``\\nAssistant: ``; no toggle
glm4_flash     GLM-4.7-Flash's own template (its native arms): ``[gMASK]<sop><|user|>`` .. ``<|assistant|>`` + ``<think>``
               (on) / ``</think>`` (off, ``enable_thinking=False``)
glm5           GLM-5.3's template with ``reasoning_effort`` = option ``effort`` (max | high | low):
               ``[gMASK]<sop><|system|>Reasoning Effort: High<|user|>`` .. ``<|assistant|>`` + ``<think>`` (on) /
               ``<think></think>`` (off: the empty block the template renders for a non-thinking assistant turn)
=============  =========================================================================================================

Encoding always uses ``add_special_tokens=False``; the start tokens come from the head, and every builder checks them
with :func:`kvt.models.base.exactly_one_start`. Eval prompts are tokenised piecewise exactly as the old
``kvt.reason.build_ids`` (:func:`prompt_ids`).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

from kvt.models.base import exactly_one_start

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase

    from kvt.config.schema import ModelSpec


@dataclass(frozen=True)
class ChatFormat:
    """One family's one-user-turn markup (see the module docstring). ``options`` declares the format's options and
    their allowed values, each mapped to the text substituted for ``{<option>}`` in ``head``; ``chosen`` holds the
    resolved values (:func:`chat_format`). ``merge_trailing_space``: a first piece ending in a space is tokenised
    together with the rest (SentencePiece glues the space to the next word; ERNIE's ``User: `` head without context);
    False keeps the frozen Qwen3 piecewise encoding."""

    name: str
    start: tuple[str, ...]            # start tokens the head opens with (() = none)
    head: str
    tail: str
    think_on: str                     # after ``tail`` for a thinking-on turn ("" = the model opens its own block)
    think_off: str                    # after ``tail`` for a thinking-off turn ("" = no toggle)
    supports_thinking: bool
    think_open: str | None            # reasoning block markers (None = the family has no reasoning block)
    think_close: str | None
    stop: tuple[str, ...]             # tokens that end an assistant turn (the tokenizer's eos among them)
    merge_trailing_space: bool
    options: Mapping[str, Mapping[str, str]] = field(default_factory=dict)
    chosen: Mapping[str, str] = field(default_factory=dict)

    def assistant_open(self, thinking: bool) -> str:
        """The text after the user content: ``tail`` + the thinking-on / -off opening (a format without a toggle:
        ``tail`` alone, whatever ``thinking`` says)."""
        if not self.supports_thinking:
            return self.tail
        return self.tail + (self.think_on if thinking else self.think_off)

    def turn(self, content: str, thinking: bool) -> str:
        """The whole one-user-turn prompt text (== the template's generation prompt)."""
        return self.head + content + self.assistant_open(thinking)

    def strip_stops(self, text: str) -> str:
        """``text`` without the stop-token strings (stored generations keep the token that ended them)."""
        for s in self.stop:
            text = text.replace(s, "")
        return text


_GLM_START = ("[gMASK]", "<sop>")
_GLM_STOP = ("<|user|>", "<|observation|>", "<|endoftext|>")

FORMATS: dict[str, ChatFormat] = {f.name: f for f in (
    ChatFormat(
        name="qwen3", start=(), head="<|im_start|>user\n", tail="<|im_end|>\n<|im_start|>assistant\n",
        think_on="", think_off="<think>\n\n</think>\n\n", supports_thinking=True, think_open="<think>",
        think_close="</think>", stop=("<|im_end|>", "<|endoftext|>"), merge_trailing_space=False),
    ChatFormat(
        name="mistral3", start=("<s>",),
        head='<s>[SYSTEM_PROMPT][/SYSTEM_PROMPT][MODEL_SETTINGS]{"reasoning_effort": "none"}[/MODEL_SETTINGS][INST]',
        tail="[/INST]", think_on="", think_off="", supports_thinking=False, think_open=None, think_close=None,
        stop=("</s>",), merge_trailing_space=True),
    ChatFormat(
        name="ernie4_5", start=("<|begin_of_sentence|>",), head="<|begin_of_sentence|>User: ", tail="\nAssistant: ",
        think_on="", think_off="", supports_thinking=False, think_open=None, think_close=None,
        stop=("<|end_of_sentence|>", "</s>"), merge_trailing_space=True),
    ChatFormat(
        name="glm4_flash", start=_GLM_START, head="[gMASK]<sop><|user|>", tail="<|assistant|>", think_on="<think>",
        think_off="</think>", supports_thinking=True, think_open="<think>", think_close="</think>", stop=_GLM_STOP,
        merge_trailing_space=True),
    ChatFormat(
        name="glm5", start=_GLM_START, head="[gMASK]<sop><|system|>Reasoning Effort: {effort}<|user|>",
        tail="<|assistant|>", think_on="<think>", think_off="<think></think>", supports_thinking=True,
        think_open="<think>", think_close="</think>", stop=_GLM_STOP, merge_trailing_space=True,
        options={"effort": {"max": "Max", "high": "High", "low": "Low"}}),
)}


def chat_format(name: str, options: Mapping[str, str]) -> ChatFormat:
    """The resolved format ``name`` with ``options`` (every declared option required, nothing else allowed)."""
    if name not in FORMATS:
        raise KeyError(f"unknown chat format {name!r} (known: {sorted(FORMATS)})")
    fmt = FORMATS[name]
    if set(options) != set(fmt.options):
        raise ValueError(f"chat format {name!r} takes options {sorted(fmt.options)}, got {sorted(options)}")
    head = fmt.head
    for key, value in options.items():
        allowed = fmt.options[key]
        if value not in allowed:
            raise ValueError(f"chat format {name!r}: {key} must be one of {sorted(allowed)}, got {value!r}")
        head = head.replace("{" + key + "}", allowed[value])
    return replace(fmt, head=head, chosen=dict(options))


def for_spec(spec: ModelSpec) -> ChatFormat:
    """The chat format of a model (``spec.chat`` + ``spec.chat_options``)."""
    return chat_format(spec.chat, spec.chat_options)


# ------------------------------------------------------------------------------------------------- ids
def encode(tok: PreTrainedTokenizerBase, text: str) -> list[int]:
    """``text`` -> ids with ``add_special_tokens=False`` (start tokens always come from the text itself)."""
    return [int(i) for i in tok.encode(text, add_special_tokens=False)]


def token_ids(tok: PreTrainedTokenizerBase, tokens: Sequence[str], what: str) -> tuple[int, ...]:
    """Each token string -> its single vocabulary id; raises when the tokenizer lacks one."""
    unk = getattr(tok, "unk_token_id", None)
    out = []
    for t in tokens:
        i = tok.convert_tokens_to_ids(t)
        if not isinstance(i, int) or i < 0 or (i == unk and t != getattr(tok, "unk_token", None)):
            raise ValueError(f"{what}: the tokenizer has no single token {t!r} (got {i!r})")
        out.append(int(i))
    return tuple(out)


def start_ids(fmt: ChatFormat, tok: PreTrainedTokenizerBase) -> tuple[int, ...]:
    """Ids every prompt of ``fmt`` opens with (its head's start tokens; () for Qwen3)."""
    return token_ids(tok, fmt.start, f"chat {fmt.name} start")


def stop_ids(fmt: ChatFormat, tok: PreTrainedTokenizerBase) -> frozenset[int]:
    """Ids that end an assistant turn (every format lists the tokenizer's eos among its stop tokens)."""
    return frozenset(token_ids(tok, fmt.stop, f"chat {fmt.name} stop"))


def seq_prefix_ids(spec: ModelSpec, tok: PreTrainedTokenizerBase) -> tuple[int, ...]:
    """``spec.seq_prefix`` token strings -> ids: the start of RAW (non-chat) sequences only (stage-1 docs, choice-mode
    raw prompts). Chat sequences take :func:`start_ids` from their head instead."""
    return token_ids(tok, spec.seq_prefix, f"model {spec.name} seq_prefix")


def raw_ids(spec: ModelSpec, tok: PreTrainedTokenizerBase, text: str) -> list[int]:
    """A raw (non-chat) sequence: ``seq_prefix`` ids + ``encode(text)``, checked to open with the prefix once."""
    pre = seq_prefix_ids(spec, tok)
    ids = list(pre) + encode(tok, text)
    exactly_one_start(ids, pre)
    return ids


def user_ids(fmt: ChatFormat, tok: PreTrainedTokenizerBase, content: str) -> list[int]:
    """``head + content`` encoded in ONE piece (stage-2 self-study prompts), start tokens checked."""
    ids = encode(tok, fmt.head + content)
    exactly_one_start(ids, start_ids(fmt, tok))
    return ids


def tail_ids(fmt: ChatFormat, tok: PreTrainedTokenizerBase, thinking: bool) -> list[int]:
    """``encode(fmt.assistant_open(thinking))``: the assistant opening a policy turn is sampled after."""
    return encode(tok, fmt.assistant_open(thinking))


def prompt_ids(fmt: ChatFormat, tok: PreTrainedTokenizerBase, *, context: str | None, question: str,
               thinking: bool) -> tuple[list[int], int]:
    """(ids, split) of one eval prompt, tokenised piecewise exactly as the old ``kvt.reason.build_ids``:
    ``[head + context + "\\n\\n"]`` + ``[question + assistant_open(thinking)]``; ``split`` = tokens of the first
    piece (the span the source prefills). ``context=None`` = question only (first piece = the head). A blank
    ``question`` keeps the context verbatim (the user turn is the context itself). With ``merge_trailing_space``, a
    first piece ending in a space is tokenised with the rest and ``split`` = the tokens of its space-stripped text
    (asserted to be a token boundary)."""
    if context is None:
        ctx = ""
    else:
        ctx = context.strip() + "\n\n" if question.strip() else context
    first = fmt.head + ctx
    rest = question.strip() + fmt.assistant_open(thinking)
    if fmt.merge_trailing_space and first.endswith(" "):
        ids = encode(tok, first + rest)
        a = encode(tok, first.rstrip(" "))
        if ids[: len(a)] != a:
            raise ValueError(f"prompt_ids: {first.rstrip(' ')!r} is not a token boundary of the {fmt.name} turn")
        split = len(a)
    else:
        a = encode(tok, first)
        ids, split = a + encode(tok, rest), len(a)
    exactly_one_start(ids, start_ids(fmt, tok))
    return ids, split
