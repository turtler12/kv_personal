"""Chat formats as data: the one-user-turn markup of every model family, selected by ``ModelSpec.chat`` (+
``chat_options``). There is no tokenizer sniffing and no model-name lookup: the format is named in the model TOML, and
the chat format always follows the DECODING model (a mapped arm's source prefills in the receiver's format).

A one-user-turn prompt is laid out as ::

    head + <user content> + tail + (think_on | think_off)        (the model then generates its assistant turn)

``head`` opens the conversation and the user turn (it owns the format's start tokens: Mistral ``<s>``, GLM
``[gMASK]<sop>``); ``tail`` closes the user turn and opens the assistant turn;
``think_on`` / ``think_off`` follow ``tail`` for a thinking-on / -off turn (Qwen3 off = the empty think block of
``enable_thinking=False``; GLM-4.7 on = the template's own ``<think>``). A format whose thinking switch sits BEFORE the
user turn (Qwen3.8: the reasoning-effort system message; Gemma 4: a ``<|think|>`` system turn) has a second head,
``head_think``, for thinking-on turns: :meth:`ChatFormat.head_for` is the head of a turn with a given flag, and every
builder of a user turn takes the flag (``head`` alone = the thinking-off head). A format without a thinking toggle
serves every request as the plain turn (``tail`` alone). Every string is byte-equal to the pinned ``chat_template``
output (``tests/models/test_chat.py``):

=============  =========================================================================================================
qwen3          ``<|im_start|>user\\n`` .. ``<|im_end|>\\n<|im_start|>assistant\\n``; off: + ``<think>\\n\\n</think>\\n\\n``
qwen3_5        Qwen3.5 (both sizes): qwen3's turn, but the TAIL opens the reasoning block: on: + ``<think>\\n``, off: +
               ``<think>\\n\\n</think>\\n\\n`` (rendered from the flag, never the template default: 0.8B off, 4B on)
qwen3_8        Qwen3.8: qwen3_5's turn, and a thinking-ON turn opens with the template's reasoning-effort system
               message (``head_think``, option ``reasoning_effort`` = the template kwarg: xhigh (its default) | medium
               | low): ``<|im_start|>system\\nReasoning effort is set to xhigh. ...<|im_end|>\\n`` + the head
               (``medium``: no system message, as the template); thinking off: exactly qwen3_5's turn
mistral3       Mistral-Medium-3.5-128B's template (used by BOTH Mistral models, so every arm sees identical ids) with
               an empty system prompt and ``reasoning_effort="none"``: ``<s>[SYSTEM_PROMPT][/SYSTEM_PROMPT]
               [MODEL_SETTINGS]{"reasoning_effort": "none"}[/MODEL_SETTINGS][INST]`` .. ``[/INST]``; no toggle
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

**Which format renders a pair's shared ids.** A mapped arm, stage-2 example or answer row is rendered ONCE in the
RECEIVER's format with the receiver's tokenizer (``kvt.evals.run``: the decoder's ``tok``; ``kvt.fit``:
``ctx.tokenizer(receiver)``); the source prefills the first ``split`` ids of exactly that sequence (``head_for(flag)``
+ the context), so it never re-tokenises. A native source arm renders its own format (``native:source`` keys do not
depend on the pair).

**Conversations** (lily-merge 2026-10-23, decision 6: chats are ALWAYS real turns in the model's own template, never
plain "User: / Assistant:" text). :class:`Message` = (role, content, reasoning). :meth:`ChatFormat.render` lays out a
whole conversation exactly as the pinned ``chat_template`` does (no tools, no system message: the opener is the head
without its ``user_open``), from these per-format fields (``tests/models/test_chat_multiturn.py`` pins every format
against its vendored template and tokenizer):

* a user turn = ``user_open`` + content (``user_strip``) + ``user_close``; consecutive user messages are joined with
  ``merge_users`` into one turn when the template merges them (Mistral: "\\n\\n"), else rendered as separate turns;
* an assistant turn = ``assistant_head`` (= ``tail`` after ``user_close``) + its text + ``assistant_end``; its text =
  ``turn_think[0]`` + reasoning (``think_strip``) + ``turn_think[1]`` + content (``content_strip``, then
  ``after_think_strip``) when its reasoning block is SHOWN and ``block_when`` asks for one (``always`` | ``reasoning``:
  non-empty reasoning | ``reasoning_or_last``: non-empty or the conversation's last message), else ``no_think`` +
  content. A turn's block is shown when ``past_reasoning = "keep"`` or the turn comes after the last user message;
  ``"drop"`` = earlier turns lose their reasoning (each template's own rule, its default kwargs):

=============  ============  =========================================================================================
format         past          assistant text (shown block; else)
=============  ============  =========================================================================================
qwen3          drop          ``<think>\\n`` r.strip("\\n") ``\\n</think>\\n\\n`` c.lstrip("\\n") when r or last; else c
qwen3_5        drop          ``<think>\\n`` r.strip() ``\\n</think>\\n\\n`` c.strip() always; else c.strip() (users stripped)
qwen3_8        keep          as qwen3_5 (``preserve_thinking`` defaults to true)
mistral3       keep          ``[THINK]`` r ``[/THINK]`` c when r; else c; consecutive users merged with "\\n\\n"
glm4_flash     drop          ``<think>`` r.strip() ``</think>`` c.strip() when r; else ``</think>`` c.strip()
glm5           keep          ``<think>`` r ``</think>`` c.strip() always (``clear_thinking`` defaults to false)
gemma4,        drop          ``<|channel>thought\\n`` r ``\\n<channel|>`` c.strip() when r; else c.strip() (users stripped;
gemma4_e2b                   ``preserve_thinking`` applies to tool calls only; consecutive users stay separate turns)
=============  ============  =========================================================================================

:func:`conversation_ids` = a history (real prior turns, ending with an assistant turn) + a NEW final user turn and the
assistant opening, split after the history (the history is the mapped prefix; the final turn is native; asserted to be
a token boundary). :func:`unit_text` = a whole conversation as stage-1 document text (the thinking-off opener, no
generation prompt, start tokens removed). Message text never carries special tokens (:func:`check_plain`): the turn
markers come from the format only.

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
qwen3_5,       reasoning.strip() + ``\n</think>\n\n`` + content.strip() (the tail opened the block; == the template's
qwen3_8        rendering of a reasoning turn after its ``<think>\n``)
glm4_flash,    reasoning + ``</think>`` + content, verbatim (the tail opened the block; old ``or_native.reply_text``)
glm5
gemma4,        ``<|channel>thought\n`` + reasoning + ``<channel|>`` + content, verbatim (the model card's generation
gemma4_e2b     layout ``<|channel>thought\n[reasoning]<channel|>[answer]``; the model opens the block itself)
mistral3       no reasoning block: content only (thinking on is refused)
=============  =========================================================================================================
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any

__all__ = ["FORMATS", "ChatFormat", "Message", "ThinkIds", "TurnSpans", "chat_format", "check_plain",
           "conversation_ids", "encode", "for_spec", "has_think_marker", "message_texts", "parse_unit",
           "plain_problems", "prompt_ids", "raw_ids", "seq_prefix_ids", "special_ids", "start_ids", "stop_ids",
           "tail_ids", "token_ids", "unit_text", "user_ids"]


class StartTokenError(ValueError):
    """A sequence does not start with exactly one copy of its start sequence."""


def exactly_one_start(ids: Sequence[int], start: Sequence[int]) -> None:
    """The one start-token guard of stage 1, stage 2 and eval: ``ids`` must begin with ``start`` exactly once
    (raw sequences: ``seq_prefix`` ids; chat sequences: the chat head's start ids). Empty ``start`` passes."""
    n = len(start)
    if n == 0:
        return
    if list(ids[:n]) != list(start):
        raise StartTokenError(f"sequence does not start with {list(start)}: {list(ids[:n])}")
    if list(ids[n:2 * n]) == list(start):
        raise StartTokenError(f"start sequence {list(start)} appears twice")


STRIPS = ("none", "space", "newlines", "lead_newlines")
"""Text cuts of :meth:`ChatFormat.render`: verbatim | ``str.strip()`` (jinja ``trim``) | ``strip("\\n")`` |
``lstrip("\\n")``."""
BLOCK_WHEN = ("always", "reasoning", "reasoning_or_last")


def _strip(text: str, how: str) -> str:
    if how == "space":
        return text.strip()
    if how == "newlines":
        return text.strip("\n")
    if how == "lead_newlines":
        return text.lstrip("\n")
    return text


@dataclass(frozen=True)
class Message:
    """One chat message: ``role`` user | assistant, ``content``, and an assistant turn's ``reasoning`` ("" = none;
    rendered or dropped by the format's ``past_reasoning`` rule)."""

    role: str
    content: str
    reasoning: str = ""

    def __post_init__(self) -> None:
        if self.role not in ("user", "assistant"):
            raise ValueError(f"chat message role must be user or assistant, got {self.role!r}")
        if self.role == "user" and self.reasoning:
            raise ValueError("a user message has no reasoning")

    def as_api(self) -> dict[str, str]:
        """The OpenAI-style message (``reasoning`` only when non-empty)."""
        return {"role": self.role, "content": self.content, **({"reasoning": self.reasoning} if self.reasoning else {})}

    @classmethod
    def of(cls, d: Mapping[str, object]) -> Message:
        """From a ``{"role", "content"[, "reasoning"]}`` mapping (stored rows, API messages); other keys refused."""
        extra = set(d) - {"role", "content", "reasoning"}
        if extra or not isinstance(d.get("content"), str):
            raise ValueError(f"chat message {dict(d)!r}: needs role / content (+ reasoning) strings only")
        return cls(role=str(d["role"]), content=str(d["content"]), reasoning=str(d.get("reasoning") or ""))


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
    together with the rest (SentencePiece glues the space to the next word: mistral3, GLM);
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
    # conversations (module doc "Conversations"): the template's layout of whole conversations
    user_open: str                    # opens a user turn; ``head`` == opener + user_open
    user_close: str                   # closes a user turn; ``tail`` == user_close + the assistant head
    assistant_end: str                # closes an assistant turn
    turn_think: tuple[str, str]       # the reasoning block of a rendered assistant turn: (open, close)
    think_strip: str                  # STRIPS: the reasoning inside the block
    content_strip: str                # STRIPS: an assistant turn's content
    after_think_strip: str            # STRIPS: the content after a rendered block (on top of content_strip)
    user_strip: str                   # STRIPS: a user turn's content
    block_when: str                   # BLOCK_WHEN: when a shown turn renders its block
    no_think: str                     # an assistant turn without a block opens with this
    past_reasoning: str               # "drop" | "keep": turns before the last user message keep their reasoning?
    merge_users: str | None           # consecutive user messages joined into one turn with this (None: separate turns)
    head_think: str | None = None     # the head of a thinking-ON turn when it differs from ``head`` (Qwen3.8's
    #                                   reasoning-effort system message, Gemma 4's ``<|think|>`` turn); None = ``head``
    options: Mapping[str, Mapping[str, str]] = field(default_factory=dict)
    chosen: Mapping[str, str] = field(default_factory=dict)
    think_ids: ThinkIds | None = None  # set by bind(): the markers' ids in the bound tokenizer
    def __post_init__(self) -> None:
        heads = (self.head,) + (() if self.head_think is None else (self.head_think,))
        if not self.user_open or not all(h.endswith(self.user_open) for h in heads):
            raise ValueError(f"chat {self.name}: every head must end with user_open {self.user_open!r}")
        if not self.tail.startswith(self.user_close):
            raise ValueError(f"chat {self.name}: tail must start with user_close {self.user_close!r}")
        bad = [x for x in (self.think_strip, self.content_strip, self.after_think_strip, self.user_strip)
               if x not in STRIPS]
        if bad or self.block_when not in BLOCK_WHEN or self.past_reasoning not in ("drop", "keep"):
            raise ValueError(f"chat {self.name}: bad conversation fields {bad or (self.block_when, self.past_reasoning)}")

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

    def head_for(self, thinking: bool | None) -> str:
        """The head of a turn with this thinking flag: ``head_think`` for a thinking-on turn of a format that has one,
        else ``head``. ``thinking`` None (a caller that does not know the flag) is refused for such a format."""
        if self.head_think is None or not self.supports_thinking:
            return self.head
        if thinking is None:
            raise ValueError(f"chat {self.name}: the head depends on the thinking flag; pass thinking=")
        return self.head_think if thinking else self.head

    # -- conversations (module doc) ---------------------------------------------------------------------------------
    @property
    def assistant_head(self) -> str:
        """What opens an assistant turn (``tail`` after ``user_close``)."""
        return self.tail[len(self.user_close):]

    def opener(self, thinking: bool | None) -> str:
        """The conversation's opening before its first user turn: the flag's head without ``user_open``."""
        return self.head_for(thinking)[: -len(self.user_open)]

    def _messages(self, history: Sequence[Message]) -> list[Message]:
        """``history`` checked (opens with a user message, no two assistant messages in a row) with consecutive user
        messages merged when the template merges them."""
        if not history or history[0].role != "user":
            raise ValueError(f"chat {self.name}: a conversation opens with a user message")
        out: list[Message] = []
        for m in history:
            if out and m.role == out[-1].role:
                if m.role == "assistant":
                    raise ValueError(f"chat {self.name}: two assistant messages in a row")
                if self.merge_users is not None:
                    out[-1] = Message("user", out[-1].content + self.merge_users + m.content)
                    continue
            out.append(m)
        return out

    def _assistant_text(self, m: Message, *, shown: bool, last: bool) -> str:
        c = _strip(m.content, self.content_strip)
        block = shown and (self.block_when == "always" or bool(m.reasoning)
                           or (self.block_when == "reasoning_or_last" and last))
        if not block:
            return self.no_think + c
        return self.turn_think[0] + _strip(m.reasoning, self.think_strip) + self.turn_think[1] \
            + _strip(c, self.after_think_strip)

    def render(self, history: Sequence[Message], *, thinking: bool | None, then_user: bool = False) -> str:
        """The conversation as the template renders it, without a generation prompt: ``opener(thinking)`` + every turn
        (module doc). ``then_user``: a new user message follows (every assistant turn is then before the last user
        message: :func:`conversation_ids`)."""
        msgs = self._messages(history)
        last_user = len(msgs) if then_user else max(i for i, m in enumerate(msgs) if m.role == "user")
        out = [self.opener(thinking)]
        for i, m in enumerate(msgs):
            if m.role == "user":
                out.append(self.user_open + _strip(m.content, self.user_strip) + self.user_close)
                continue
            shown = self.past_reasoning == "keep" or i > last_user
            out.append(self.assistant_head + self._assistant_text(m, shown=shown, last=not then_user
                                                                  and i == len(msgs) - 1) + self.assistant_end)
        return "".join(out)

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
_QWEN38_EFFORT = {   # Qwen3.8-27B chat_template.jinja (pin 1d4bf0f2): reasoning_instructions per reasoning_effort
    "xhigh": "Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, "
             "consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final "
             "answer.",
    "medium": "",
    "low": "Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the conclusion "
           "without unnecessary elaboration.",
}
_GLM_STOP = ("<|user|>", "<|observation|>", "<|endoftext|>")
_QWEN_TURNS: dict[str, Any] = dict(
    user_open="<|im_start|>user\n", user_close="<|im_end|>\n", assistant_end="<|im_end|>\n",
    turn_think=("<think>\n", "\n</think>\n\n"), no_think="", merge_users=None)
_QWEN35_TURNS: dict[str, Any] = dict(
    _QWEN_TURNS, think_strip="space", content_strip="space", after_think_strip="none", user_strip="space",
    block_when="always")
_GLM_TURNS: dict[str, Any] = dict(
    user_open="<|user|>", user_close="", assistant_end="", turn_think=("<think>", "</think>"), content_strip="space",
    after_think_strip="none", user_strip="none", merge_users=None)
# Gemma 4 (pinned chat_template.jinja of google/gemma-4-31B-it / -E2B-it): enable_thinking puts ``<|think|>`` at the top
# of a system turn BEFORE the user turn; stop = generation_config.json eos_token_id [1, 106, 50] = <eos>, <turn|>,
# <|tool_response>.
_GEMMA4_HEAD_THINK = "<bos><|turn>system\n<|think|>\n<turn|>\n<|turn>user\n"
_GEMMA4_STOP = ("<turn|>", "<eos>", "<|tool_response>")
# A rendered history turn's reasoning block closes with "\n<channel|>" (the template), unlike join_turn's generation
# layout (reasoning_close "<channel|>"); past reasoning is dropped before the last user message (its thinking gate).
_GEMMA4_TURNS: dict[str, Any] = dict(
    user_open="<|turn>user\n", user_close="<turn|>\n", assistant_end="<turn|>\n",
    turn_think=("<|channel>thought\n", "\n<channel|>"), think_strip="none", content_strip="space",
    after_think_strip="none", user_strip="space", block_when="reasoning", no_think="", past_reasoning="drop",
    merge_users=None)

FORMATS: dict[str, ChatFormat] = {f.name: f for f in (
    ChatFormat(
        name="qwen3", start=(), head="<|im_start|>user\n", tail="<|im_end|>\n<|im_start|>assistant\n",
        think_on="", think_off="<think>\n\n</think>\n\n", supports_thinking=True, think_open="<think>",
        think_close="</think>", stop=("<|im_end|>", "<|endoftext|>"), merge_trailing_space=False,
        reasoning_open="<think>\n", reasoning_close="\n</think>\n\n", reasoning_strip=True,
        **_QWEN_TURNS, think_strip="newlines", content_strip="none", after_think_strip="lead_newlines",
        user_strip="none", block_when="reasoning_or_last", past_reasoning="drop"),
    ChatFormat(
        name="qwen3_5", start=(), head="<|im_start|>user\n", tail="<|im_end|>\n<|im_start|>assistant\n",
        think_on="<think>\n", think_off="<think>\n\n</think>\n\n", supports_thinking=True, think_open="<think>",
        think_close="</think>", stop=("<|im_end|>", "<|endoftext|>"), merge_trailing_space=False,
        reasoning_open="", reasoning_close="\n</think>\n\n", reasoning_strip=True,
        **_QWEN35_TURNS, past_reasoning="drop"),
    ChatFormat(
        name="qwen3_8", start=(), head="<|im_start|>user\n", tail="<|im_end|>\n<|im_start|>assistant\n",
        think_on="<think>\n", think_off="<think>\n\n</think>\n\n", supports_thinking=True, think_open="<think>",
        think_close="</think>", stop=("<|im_end|>", "<|endoftext|>"), merge_trailing_space=False,
        reasoning_open="", reasoning_close="\n</think>\n\n", reasoning_strip=True,
        **_QWEN35_TURNS, past_reasoning="keep",
        head_think="{reasoning_effort}<|im_start|>user\n",
        options={"reasoning_effort": {k: f"<|im_start|>system\n{v}<|im_end|>\n" if v else ""
                                      for k, v in _QWEN38_EFFORT.items()}}),
    ChatFormat(
        name="mistral3", start=("<s>",),
        head='<s>[SYSTEM_PROMPT][/SYSTEM_PROMPT][MODEL_SETTINGS]{"reasoning_effort": "none"}[/MODEL_SETTINGS][INST]',
        tail="[/INST]", think_on="", think_off="", supports_thinking=False, think_open=None, think_close=None,
        stop=("</s>",), merge_trailing_space=True, reasoning_open=None, reasoning_close=None, reasoning_strip=False,
        user_open="[INST]", user_close="[/INST]", assistant_end="</s>", turn_think=("[THINK]", "[/THINK]"),
        think_strip="none", content_strip="none", after_think_strip="none", user_strip="none", block_when="reasoning",
        no_think="", past_reasoning="keep", merge_users="\n\n"),
    ChatFormat(
        name="glm4_flash", start=_GLM_START, head="[gMASK]<sop><|user|>", tail="<|assistant|>", think_on="<think>",
        think_off="</think>", supports_thinking=True, think_open="<think>", think_close="</think>", stop=_GLM_STOP,
        merge_trailing_space=True, reasoning_open="", reasoning_close="</think>", reasoning_strip=False,
        **_GLM_TURNS, think_strip="space", block_when="reasoning", no_think="</think>", past_reasoning="drop"),
    ChatFormat(
        name="glm5", start=_GLM_START, head="[gMASK]<sop><|system|>Reasoning Effort: {effort}<|user|>",
        tail="<|assistant|>", think_on="<think>", think_off="<think></think>", supports_thinking=True,
        think_open="<think>", think_close="</think>", stop=_GLM_STOP, merge_trailing_space=True,
        reasoning_open="", reasoning_close="</think>", reasoning_strip=False,
        **_GLM_TURNS, think_strip="none", block_when="always", no_think="<think></think>", past_reasoning="keep",
        options={"effort": {"max": "Max", "high": "High", "low": "Low"}}),
    ChatFormat(
        name="gemma4", start=("<bos>",), head="<bos><|turn>user\n", head_think=_GEMMA4_HEAD_THINK,
        tail="<turn|>\n<|turn>model\n", think_on="", think_off="<|channel>thought\n<channel|>",
        supports_thinking=True, think_open="<|channel>", think_close="<channel|>", stop=_GEMMA4_STOP,
        merge_trailing_space=True, reasoning_open="<|channel>thought\n", reasoning_close="<channel|>",
        reasoning_strip=False, **_GEMMA4_TURNS),
    ChatFormat(
        name="gemma4_e2b", start=("<bos>",), head="<bos><|turn>user\n", head_think=_GEMMA4_HEAD_THINK,
        tail="<turn|>\n<|turn>model\n", think_on="", think_off="", supports_thinking=True, think_open="<|channel>",
        think_close="<channel|>", stop=_GEMMA4_STOP, merge_trailing_space=True,
        reasoning_open="<|channel>thought\n", reasoning_close="<channel|>", reasoning_strip=False, **_GEMMA4_TURNS),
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


def user_ids(fmt: ChatFormat, tok: PreTrainedTokenizerBase, content: str, *, thinking: bool) -> list[int]:
    """``head_for(thinking) + content`` encoded in ONE piece (stage-2 self-study prompts), start tokens checked."""
    ids = encode(tok, fmt.head_for(thinking) + content)
    exactly_one_start(ids, start_ids(fmt, tok))
    return ids


def tail_ids(fmt: ChatFormat, tok: PreTrainedTokenizerBase, thinking: bool) -> list[int]:
    """``encode(fmt.assistant_open(thinking))``: the assistant opening a policy turn is sampled after."""
    return encode(tok, fmt.assistant_open(thinking))


def prompt_ids(fmt: ChatFormat, tok: PreTrainedTokenizerBase, *, first: str, rest: str,
               thinking: bool) -> tuple[list[int], int]:
    """(ids, split) of one eval prompt, tokenised piecewise exactly as the old ``kvt.reason.build_ids``:
    ``[head_for(thinking) + first]`` + ``[rest + assistant_open(thinking)]``; ``split`` = tokens of the first piece (the span the
    source prefills). The user text is joined by the caller, the one home of that rule (``kvt/evals/protocol.py`` with
    ``PromptTemplate.chat_joiner``): ``first`` = the context piece with its joiner (``""`` = question only), ``rest`` =
    the question. With ``merge_trailing_space``, a first piece ending in a space is tokenised with the rest and
    ``split`` = the tokens of its space-stripped text (asserted to be a token boundary)."""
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


# ------------------------------------------------------------------------------------------------- conversations
def special_ids(tok: PreTrainedTokenizerBase) -> frozenset[int]:
    """The tokenizer's special ids: ``all_special_ids`` + every added token flagged special (turn markers, BOS / EOS,
    Mistral's control tokens). Qwen3's ``<think>`` / ``</think>`` are added but NOT special: text may hold them."""
    out = {int(i) for i in getattr(tok, "all_special_ids", ()) or ()}
    for i, t in (getattr(tok, "added_tokens_decoder", {}) or {}).items():
        if getattr(t, "special", False):
            out.add(int(i))
    return frozenset(out)


def plain_problems(tok: PreTrainedTokenizerBase, texts: Sequence[str]) -> list[int]:
    """The special ids (:func:`special_ids`) that ``texts`` encode to, each text on its own ([] = plain text)."""
    sp = special_ids(tok)
    return [i for t in texts if t for i in encode(tok, t) if i in sp]


def check_plain(tok: PreTrainedTokenizerBase, texts: Sequence[str], what: str) -> None:
    """Refuse message / context text that encodes to special tokens: turn markers come from the chat format only,
    never from content (the stage-2 loader guard, applied to message text)."""
    hit = plain_problems(tok, texts)
    if hit:
        raise ValueError(f"{what}: its text encodes to special tokens of the tokenizer "
                         f"({tok.convert_ids_to_tokens(sorted(set(hit)))[:5]})")


def has_think_marker(fmt: ChatFormat, text: str) -> bool:
    """``text`` holds one of ``fmt``'s reasoning markers (``think_open`` / ``think_close``)."""
    return any(m and m in text for m in (fmt.think_open, fmt.think_close))


def message_texts(history: Sequence[Message]) -> list[str]:
    """Every content and reasoning text of ``history`` (what :func:`check_plain` checks)."""
    return [t for m in history for t in (m.content, m.reasoning)]


def conversation_ids(fmt: ChatFormat, tok: PreTrainedTokenizerBase, history: Sequence[Message], final_user: str, *,
                     thinking: bool) -> tuple[list[int], int]:
    """(ids, split) of real prior turns + a NEW final user turn + the assistant opening of ``thinking``: ``ids[:split]``
    = ``render(history, then_user=True)`` (the opener and every prior turn with its markers: the mapped prefix),
    ``ids[split:]`` = ``user_open + final_user + assistant_open(thinking)`` (native). The history ends with an assistant
    turn; the two pieces must encode exactly as the whole text (asserted). No history = :func:`prompt_ids` with
    ``first=""`` (one user turn; split = the head)."""
    if not history:
        return prompt_ids(fmt, tok, first="", rest=final_user, thinking=thinking)
    if history[-1].role != "assistant":
        raise ValueError(f"chat {fmt.name}: a history before a new user turn must end with an assistant turn")
    first = fmt.render(history, thinking=thinking, then_user=True)
    rest = fmt.user_open + _strip(final_user, fmt.user_strip) + fmt.assistant_open(thinking)
    a, b = encode(tok, first), encode(tok, rest)
    if encode(tok, first + rest) != a + b:
        raise ValueError(f"chat {fmt.name}: the history / final user turn boundary is not a token boundary")
    exactly_one_start(a + b, start_ids(fmt, tok))
    return a + b, len(a)


def unit_text(fmt: ChatFormat, messages: Sequence[Message]) -> str:
    """A whole conversation as stage-1 document text: the thinking-off opener + every turn as the template renders it
    (the last assistant turn's reasoning block included where the template shows it), no generation prompt; the
    format's start tokens removed (a document carries the model's own sequence prefix) and the final newline of the
    end marker dropped (units are joined by the pool's joiner)."""
    if not messages or messages[-1].role != "assistant":
        raise ValueError(f"chat {fmt.name}: a chat unit ends with an assistant turn")
    text = fmt.render(messages, thinking=False)
    start = "".join(fmt.start)
    if not text.startswith(start):
        raise ValueError(f"chat {fmt.name}: the rendered conversation does not open with {start!r}")
    text = text[len(start):]
    return text.removesuffix("\n") if fmt.assistant_end.endswith("\n") else text


def parse_unit(fmt: ChatFormat, text: str) -> tuple[Message, Message]:
    """(user, assistant with its reasoning) of ONE exchange stored as ``fmt``'s :func:`unit_text` (the thinking-off
    opener, the user turn, the assistant turn with a reasoning block): read with the format's own fields, and refused
    unless lossless (``unit_text(fmt, parsed) == text``)."""
    import re

    start = "".join(fmt.start)
    end = fmt.assistant_end.removesuffix("\n") if fmt.assistant_end.endswith("\n") else fmt.assistant_end
    pattern = (re.escape(fmt.opener(False)[len(start):] + fmt.user_open) + "(.*?)"
               + re.escape(fmt.user_close + fmt.assistant_head + fmt.turn_think[0]) + "(.*?)"
               + re.escape(fmt.turn_think[1]) + "(.*)" + re.escape(end))
    m = re.fullmatch(pattern, text, re.S)
    if m is None:
        raise ValueError(f"chat unit is not one {fmt.name} exchange with a reasoning block: {text[:80]!r}")
    msgs = (Message("user", m[1]), Message("assistant", m[3], reasoning=m[2]))
    if unit_text(fmt, msgs) != text:
        raise ValueError(f"chat unit does not round-trip through the {fmt.name} render: {text[:80]!r}")
    return msgs
