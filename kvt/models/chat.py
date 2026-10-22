"""Chat formats as data: the one-user-turn markup of every model family, selected by ``ModelSpec.chat`` (+
``chat_options``). There is no tokenizer sniffing and no model-name lookup: the format is named in the model TOML, and
the chat format always follows the DECODING model (a mapped arm's source prefills in the receiver's format).

A one-user-turn prompt is laid out as ::

    head + <user content> + tail + (think_on | think_off)        (the model then generates its assistant turn)

where a format whose thinking switch sits BEFORE the user turn (Gemma 4: ``<|think|>`` opens a system turn) has a
second head, ``head_think``, for thinking-on turns (:meth:`ChatFormat.head_for`; ``head`` stays the thinking-off /
flag-free head). Every builder that knows the flag (:func:`prompt_ids`, :meth:`ChatFormat.turn`, :func:`user_ids`
with ``thinking=``) picks the head through ``head_for``; :func:`user_ids` without the flag refuses such a format.

``head`` opens the conversation and the user turn (it owns the format's start tokens: Mistral ``<s>``, GLM
``[gMASK]<sop>``, ERNIE ``<|begin_of_sentence|>``); ``tail`` closes the user turn and opens the assistant turn;
``think_on`` / ``think_off`` follow ``tail`` for a thinking-on / -off turn (Qwen3 off = the empty think block of
``enable_thinking=False``; GLM-4.7 on = the template's own ``<think>``). A format without a thinking toggle serves every
request as the plain turn (``tail`` alone). Every string is byte-equal to the pinned ``chat_template`` output
(``tests/models/test_chat.py``):

=============  =========================================================================================================
qwen3          ``<|im_start|>user\\n`` .. ``<|im_end|>\\n<|im_start|>assistant\\n``; off: + ``<think>\\n\\n</think>\\n\\n``
qwen3_5        Qwen3.5 (both sizes): qwen3's turn, but the TAIL opens the reasoning block: on: + ``<think>\\n``, off: +
               ``<think>\\n\\n</think>\\n\\n`` (rendered from the flag, never the template default: 0.8B off, 4B on)
mistral3       Mistral-Medium-3.5-128B's template (used by BOTH Mistral models, so every arm sees identical ids) with
               an empty system prompt and ``reasoning_effort="none"``: ``<s>[SYSTEM_PROMPT][/SYSTEM_PROMPT]
               [MODEL_SETTINGS]{"reasoning_effort": "none"}[/MODEL_SETTINGS][INST]`` .. ``[/INST]``; no toggle
ernie4_5       ``<|begin_of_sentence|>User: `` .. ``\\nAssistant: ``; no toggle
glm4_flash     GLM-4.7-Flash's own template (its native arms): ``[gMASK]<sop><|user|>`` .. ``<|assistant|>`` + ``<think>``
               (on) / ``</think>`` (off, ``enable_thinking=False``)
glm5           GLM-5.3's template with ``reasoning_effort`` = option ``effort`` (max | high | low):
               ``[gMASK]<sop><|system|>Reasoning Effort: High<|user|>`` .. ``<|assistant|>`` + ``<think>`` (on) /
               ``<think></think>`` (off: the empty block the template renders for a non-thinking assistant turn)
gemma4         Gemma-4-31B's template (the receiver; ``enable_thinking``): ``<bos><|turn>user\n`` ..
               ``<turn|>\n<|turn>model\n``; on: the head is ``<bos><|turn>system\n<|think|>\n<turn|>\n<|turn>user\n``
               and the model opens its own ``<|channel>thought\n`` block; off: + ``<|channel>thought\n<channel|>`` (the
               empty block the 31B / 26B template prefills for a thinking-off turn)
gemma4_e2b     Gemma-4-E2B's template (its native arms): gemma4, but thinking off adds nothing after the tail (the
               E2B / E4B template has no empty block; the card: those sizes emit no tags when thinking is off)
=============  =========================================================================================================

Encoding always uses ``add_special_tokens=False``; the start tokens come from the head, and every builder checks them
with :func:`kvt.models.base.exactly_one_start`. Eval prompts are tokenised piecewise exactly as the old
``kvt.reason.build_ids`` (:func:`prompt_ids`).

**The assistant turn** (DECISIONS #17; the ONLY place that knows reasoning markers). A turn = the ids the model
generates after ``assistant_open(thinking)`` (what answer rows, eval rows and traces store). :meth:`ChatFormat.split_turn`
cuts it on token ids into :class:`TurnSpans`:

* thinking off, or a format without a reasoning block: ``think`` empty, ``answer`` = the whole turn, ``closed`` True;
* thinking on: ``think`` = the reasoning block up to and including the FIRST close marker (it starts at 0: Qwen3's
  model opens the block with its own ``<think>`` token, GLM's tail already opened it), ``answer`` = everything after
  it (the stop token included when the turn finished); a block that never closes (cut at the budget) gives
  ``think`` = the whole turn, ``answer`` empty and ``closed`` False.

The markers must be single special tokens of the real tokenizer: :meth:`ChatFormat.bind` asserts that and stores
their ids (:meth:`ChatFormat.think_marker_ids`); ``split_turn`` needs a bound format. :meth:`ChatFormat.strip_think`
is the same rule on decoded text (``strip_think(decode(turn)) == decode(turn[answer])``), and
:meth:`ChatFormat.join_turn` rebuilds a turn from a separate reasoning / content pair (OpenRouter replies) with the
family's own markers and whitespace:

=============  =========================================================================================================
qwen3          ``<think>\n`` + reasoning.strip() + ``\n</think>\n\n`` + content.strip() (old ``gold_traces`` /
               ``selfstudy_teacher`` layout, == the template's rendering of a stripped reasoning turn)
qwen3_5        reasoning.strip() + ``\n</think>\n\n`` + content.strip() (the tail opened the block; == the template's
               rendering of a reasoning turn after its ``<think>\n``)
glm4_flash,    reasoning + ``</think>`` + content, verbatim (the tail opened the block; old ``or_native.reply_text``)
glm5
gemma4,        ``<|channel>thought\n`` + reasoning + ``<channel|>`` + content, verbatim (the model card's generation
gemma4_e2b     layout ``<|channel>thought\n[reasoning]<channel|>[answer]``; the model opens the block itself)
mistral3,      no reasoning block: content only (thinking on is refused)
ernie4_5
=============  =========================================================================================================
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

from kvt.models.base import exactly_one_start

__all__ = ["FORMATS", "ChatFormat", "ThinkIds", "TurnSpans", "chat_format", "encode", "for_spec", "prompt_ids",
           "raw_ids", "seq_prefix_ids", "start_ids", "stop_ids", "tail_ids", "token_ids", "user_ids"]


@dataclass(frozen=True)
class TurnSpans:
    """Spans of one assistant turn (ids after the assistant-open tail): ``think`` = the reasoning block (close marker
    included), ``answer`` = the tokens after it, ``closed`` = the block was closed (False: ``answer`` is empty)."""

    think: slice
    answer: slice
    closed: bool


@dataclass(frozen=True)
class ThinkIds:
    """The reasoning markers of a format as single token ids of the bound tokenizer."""

    open: int
    close: int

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
    reasoning_open: str | None        # join_turn: text before the reasoning ("" = the tail opened the block)
    reasoning_close: str | None       # join_turn: text between reasoning and content (the close marker + whitespace)
    reasoning_strip: bool             # join_turn strips the reasoning and the content
    options: Mapping[str, Mapping[str, str]] = field(default_factory=dict)
    chosen: Mapping[str, str] = field(default_factory=dict)
    think_ids: ThinkIds | None = None  # set by bind(): the markers' ids in the bound tokenizer
    head_think: str | None = None     # head of a thinking-ON turn when it differs from ``head`` (Gemma 4's system
    #                                   ``<|think|>`` turn); None = ``head`` serves both flags

    def head_for(self, thinking: bool | None) -> str:
        """The head of a turn with this thinking flag: ``head_think`` for a thinking-on turn of a format that has one,
        else ``head``. ``thinking`` None (a caller that does not know the flag) is refused for such a format."""
        if self.head_think is None or not self.supports_thinking:
            return self.head
        if thinking is None:
            raise ValueError(f"chat {self.name}: the head depends on the thinking flag; pass thinking=")
        return self.head_think if thinking else self.head

    @property
    def has_reasoning(self) -> bool:
        """The family has a reasoning block (markers) and a thinking toggle in this markup."""
        return self.think_open is not None and self.supports_thinking

    def _need_reasoning(self, what: str) -> None:
        if not self.has_reasoning:
            raise ValueError(f"chat {self.name}: {what} with thinking on, but the format has no reasoning block")

    def bind(self, tok: PreTrainedTokenizerBase) -> ChatFormat:
        """This format with its marker ids resolved in ``tok`` (asserted single special tokens)."""
        ids = self.think_marker_ids(tok)
        return replace(self, think_ids=None if ids is None else ThinkIds(open=ids[0][0], close=ids[1][0]))

    def think_marker_ids(self, tok: PreTrainedTokenizerBase) -> tuple[tuple[int, ...], tuple[int, ...]] | None:
        """((open id,), (close id,)) of the reasoning markers in ``tok``, or None for a format without them. Each
        marker must be ONE added / special token that plain text never splits: ``encode(marker) == [id]`` and the id is
        in the tokenizer's added-token table; anything else raises."""
        if self.think_open is None or self.think_close is None:
            return None
        added = set(getattr(tok, "added_tokens_decoder", {}) or {})
        out = []
        for marker in (self.think_open, self.think_close):
            got = encode(tok, marker)
            (single,) = token_ids(tok, (marker,), f"chat {self.name} reasoning marker")
            if got != [single] or single not in added:
                raise ValueError(f"chat {self.name}: reasoning marker {marker!r} is not a single special token of the "
                                 f"tokenizer (encodes to {got}, added: {single in added})")
            out.append((single,))
        if out[0] == out[1]:
            raise ValueError(f"chat {self.name}: open and close markers share id {out[0][0]}")
        return out[0], out[1]

    def split_turn(self, turn_ids: Sequence[int], *, thinking: bool) -> TurnSpans:
        """The think / answer spans of ``turn_ids`` (module doc). Thinking on needs a bound format (:meth:`bind`)."""
        n = len(turn_ids)
        if not thinking:
            return TurnSpans(think=slice(0, 0), answer=slice(0, n), closed=True)
        self._need_reasoning("split_turn")
        if self.think_ids is None:
            raise ValueError(f"chat {self.name}: split_turn needs a bound format (ChatFormat.bind(tok))")
        close = self.think_ids.close
        for i, t in enumerate(turn_ids):
            if int(t) == close:
                return TurnSpans(think=slice(0, i + 1), answer=slice(i + 1, n), closed=True)
        return TurnSpans(think=slice(0, n), answer=slice(n, n), closed=False)

    def think_stats(self, turn_ids: Sequence[int]) -> tuple[bool, int]:
        """(``think_closed``, ``think_tokens``) of a generated turn, the eval-row fields: closed = a close marker was
        generated; think tokens = the ids before the first close marker (every id when none was generated). The same
        values for thinking-on and -off turns (an off turn normally has no marker: (False, len)), and (False, 0) for a
        format without reasoning markers: the old ``reason.generate`` values, reproduced on migrated rows."""
        if self.think_open is None:
            return False, 0
        spans = self.split_turn(turn_ids, thinking=True)
        return spans.closed, spans.think.stop - (1 if spans.closed else 0)

    def strip_think(self, text: str, *, thinking: bool) -> str:
        """The answer part of a decoded turn: the text after the FIRST close marker (thinking on; "" when the block
        never closed), the whole text when thinking is off. Stop-token strings are kept (:meth:`strip_stops`)."""
        if not thinking:
            return text
        self._need_reasoning("strip_think")
        assert self.think_close is not None
        i = text.find(self.think_close)
        return "" if i < 0 else text[i + len(self.think_close):]

    def join_turn(self, reasoning: str, content: str, *, thinking: bool, closed: bool = True) -> str:
        """The turn text a local generation would have produced after ``assistant_open(thinking)``, from a separate
        reasoning / content pair (module doc table). ``closed=False``: the reasoning was cut by the budget before the
        block closed (``content`` must be empty), so the text has no close marker. Thinking off: ``reasoning`` must be
        empty and the turn is the content."""
        if not thinking:
            if reasoning:
                raise ValueError(f"chat {self.name}: reasoning text for a thinking-off turn")
            if not closed:
                raise ValueError(f"chat {self.name}: a thinking-off turn has no block to leave open")
            return content.strip() if self.reasoning_strip else content
        self._need_reasoning("join_turn")
        assert self.reasoning_open is not None and self.reasoning_close is not None
        r, c = (reasoning.strip(), content.strip()) if self.reasoning_strip else (reasoning, content)
        if not closed:
            if content:
                raise ValueError(f"chat {self.name}: an unclosed reasoning block cannot have content")
            return self.reasoning_open + r
        return self.reasoning_open + r + self.reasoning_close + c

    def assistant_open(self, thinking: bool) -> str:
        """The text after the user content: ``tail`` + the thinking-on / -off opening (a format without a toggle:
        ``tail`` alone, whatever ``thinking`` says)."""
        if not self.supports_thinking:
            return self.tail
        return self.tail + (self.think_on if thinking else self.think_off)

    def turn(self, content: str, thinking: bool) -> str:
        """The whole one-user-turn prompt text (== the template's generation prompt)."""
        return self.head_for(thinking) + content + self.assistant_open(thinking)

    def strip_stops(self, text: str) -> str:
        """``text`` without the stop-token strings (stored generations keep the token that ended them)."""
        for s in self.stop:
            text = text.replace(s, "")
        return text


_GLM_START = ("[gMASK]", "<sop>")
_GLM_STOP = ("<|user|>", "<|observation|>", "<|endoftext|>")
# Gemma 4 (pinned chat_template.jinja of google/gemma-4-31B-it / -E2B-it): enable_thinking puts ``<|think|>`` at the top
# of a system turn BEFORE the user turn; stop = generation_config.json eos_token_id [1, 106, 50] = <eos>, <turn|>,
# <|tool_response>.
_GEMMA4_HEAD_THINK = "<bos><|turn>system\n<|think|>\n<turn|>\n<|turn>user\n"
_GEMMA4_STOP = ("<turn|>", "<eos>", "<|tool_response>")

FORMATS: dict[str, ChatFormat] = {f.name: f for f in (
    ChatFormat(
        name="qwen3", start=(), head="<|im_start|>user\n", tail="<|im_end|>\n<|im_start|>assistant\n",
        think_on="", think_off="<think>\n\n</think>\n\n", supports_thinking=True, think_open="<think>",
        think_close="</think>", stop=("<|im_end|>", "<|endoftext|>"), merge_trailing_space=False,
        reasoning_open="<think>\n", reasoning_close="\n</think>\n\n", reasoning_strip=True),
    ChatFormat(
        name="qwen3_5", start=(), head="<|im_start|>user\n", tail="<|im_end|>\n<|im_start|>assistant\n",
        think_on="<think>\n", think_off="<think>\n\n</think>\n\n", supports_thinking=True, think_open="<think>",
        think_close="</think>", stop=("<|im_end|>", "<|endoftext|>"), merge_trailing_space=False,
        reasoning_open="", reasoning_close="\n</think>\n\n", reasoning_strip=True),
    ChatFormat(
        name="mistral3", start=("<s>",),
        head='<s>[SYSTEM_PROMPT][/SYSTEM_PROMPT][MODEL_SETTINGS]{"reasoning_effort": "none"}[/MODEL_SETTINGS][INST]',
        tail="[/INST]", think_on="", think_off="", supports_thinking=False, think_open=None, think_close=None,
        stop=("</s>",), merge_trailing_space=True, reasoning_open=None, reasoning_close=None, reasoning_strip=False),
    ChatFormat(
        name="ernie4_5", start=("<|begin_of_sentence|>",), head="<|begin_of_sentence|>User: ", tail="\nAssistant: ",
        think_on="", think_off="", supports_thinking=False, think_open=None, think_close=None,
        stop=("<|end_of_sentence|>", "</s>"), merge_trailing_space=True, reasoning_open=None, reasoning_close=None,
        reasoning_strip=False),
    ChatFormat(
        name="glm4_flash", start=_GLM_START, head="[gMASK]<sop><|user|>", tail="<|assistant|>", think_on="<think>",
        think_off="</think>", supports_thinking=True, think_open="<think>", think_close="</think>", stop=_GLM_STOP,
        merge_trailing_space=True, reasoning_open="", reasoning_close="</think>", reasoning_strip=False),
    ChatFormat(
        name="glm5", start=_GLM_START, head="[gMASK]<sop><|system|>Reasoning Effort: {effort}<|user|>",
        tail="<|assistant|>", think_on="<think>", think_off="<think></think>", supports_thinking=True,
        think_open="<think>", think_close="</think>", stop=_GLM_STOP, merge_trailing_space=True,
        reasoning_open="", reasoning_close="</think>", reasoning_strip=False,
        options={"effort": {"max": "Max", "high": "High", "low": "Low"}}),
    ChatFormat(
        name="gemma4", start=("<bos>",), head="<bos><|turn>user\n", head_think=_GEMMA4_HEAD_THINK,
        tail="<turn|>\n<|turn>model\n", think_on="", think_off="<|channel>thought\n<channel|>",
        supports_thinking=True, think_open="<|channel>", think_close="<channel|>", stop=_GEMMA4_STOP,
        merge_trailing_space=True, reasoning_open="<|channel>thought\n", reasoning_close="<channel|>",
        reasoning_strip=False),
    ChatFormat(
        name="gemma4_e2b", start=("<bos>",), head="<bos><|turn>user\n", head_think=_GEMMA4_HEAD_THINK,
        tail="<turn|>\n<|turn>model\n", think_on="", think_off="", supports_thinking=True, think_open="<|channel>",
        think_close="<channel|>", stop=_GEMMA4_STOP, merge_trailing_space=True,
        reasoning_open="<|channel>thought\n", reasoning_close="<channel|>", reasoning_strip=False),
)}


def chat_format(name: str, options: Mapping[str, str], tok: PreTrainedTokenizerBase | None = None) -> ChatFormat:
    """The resolved format ``name`` with ``options`` (every declared option required, nothing else allowed); bound to
    ``tok`` when given (:meth:`ChatFormat.bind`)."""
    if name not in FORMATS:
        raise KeyError(f"unknown chat format {name!r} (known: {sorted(FORMATS)})")
    fmt = FORMATS[name]
    if set(options) != set(fmt.options):
        raise ValueError(f"chat format {name!r} takes options {sorted(fmt.options)}, got {sorted(options)}")
    head, head_think = fmt.head, fmt.head_think
    for key, value in options.items():
        allowed = fmt.options[key]
        if value not in allowed:
            raise ValueError(f"chat format {name!r}: {key} must be one of {sorted(allowed)}, got {value!r}")
        head = head.replace("{" + key + "}", allowed[value])
        head_think = None if head_think is None else head_think.replace("{" + key + "}", allowed[value])
    out = replace(fmt, head=head, head_think=head_think, chosen=dict(options))
    return out if tok is None else out.bind(tok)


def for_spec(spec: ModelSpec, tok: PreTrainedTokenizerBase | None = None) -> ChatFormat:
    """The chat format of a model (``spec.chat`` + ``spec.chat_options``), bound to ``tok`` when given (the model's
    pinned tokenizer: needed by :meth:`ChatFormat.split_turn`)."""
    return chat_format(spec.chat, spec.chat_options, tok)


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


def user_ids(fmt: ChatFormat, tok: PreTrainedTokenizerBase, content: str, *, thinking: bool | None = None
             ) -> list[int]:
    """``head + content`` encoded in ONE piece (stage-2 self-study prompts), start tokens checked. ``thinking`` picks
    the head of a format whose head depends on the flag (:meth:`ChatFormat.head_for`; required there, ignored
    elsewhere)."""
    ids = encode(tok, fmt.head_for(thinking) + content)
    exactly_one_start(ids, start_ids(fmt, tok))
    return ids


def tail_ids(fmt: ChatFormat, tok: PreTrainedTokenizerBase, thinking: bool) -> list[int]:
    """``encode(fmt.assistant_open(thinking))``: the assistant opening a policy turn is sampled after."""
    return encode(tok, fmt.assistant_open(thinking))


def prompt_ids(fmt: ChatFormat, tok: PreTrainedTokenizerBase, *, first: str, rest: str,
               thinking: bool) -> tuple[list[int], int]:
    """(ids, split) of one eval prompt, tokenised piecewise exactly as the old ``kvt.reason.build_ids``:
    ``[head + first]`` + ``[rest + assistant_open(thinking)]``; ``split`` = tokens of the first piece (the span the
    source prefills). The user text is joined by the caller, the one home of that rule (``kvt/evals/protocol.py`` with
    ``PromptTemplate.chat_joiner``): ``first`` = the context piece with its joiner (``""`` = question only), ``rest`` =
    the question. With ``merge_trailing_space``, a first piece ending in a space is tokenised with the rest and
    ``split`` = the tokens of its space-stripped text (asserted to be a token boundary). The head is the flag's
    (:meth:`ChatFormat.head_for`: Gemma 4's thinking-on head opens a system turn, inside the source's prefill span)."""
    first = fmt.head_for(thinking) + first
    rest = rest + fmt.assistant_open(thinking)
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
