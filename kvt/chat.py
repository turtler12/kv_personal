"""Chat markup per model family (1018 non-Qwen generic map).

kvt was Qwen3-only: the one-user-turn chat layout was hard-coded as Qwen3 strings in several modules (kvt.reason HEAD /
TAIL / NO_THINK, kvt.benchmarks.spec CHAT_OPEN / CLOSE, kvt.reasoning_corpus, kvt.distill stop ids, ...). This module is
the single place that knows each family's markup; every call site asks for the format of ITS tokenizer (or registry
name) instead of using a literal. The Qwen3 format reproduces the former literals byte for byte, so every Qwen3 token
sequence (and every Qwen3 result key) is unchanged.

A one-user-turn prompt is always laid out as

    head + <user content> + tail [+ no_think]          (the model then generates its assistant turn)

and is tokenised piecewise exactly as before (kvt.reason: [head + context + blank line] and [question + tail ...]).

Families:
  qwen3     ``<|im_start|>user\\n`` ... ``<|im_end|>\\n<|im_start|>assistant\\n``; thinking toggle: the thinking-off
            turn starts after the empty think block ``<think>\\n\\n</think>\\n\\n`` (enable_thinking=False); stop at
            <|im_end|> / <|endoftext|> (+ the tokenizer's eos).
  ernie4_5  (baidu/ERNIE-4.5-*-PT chat_template.jinja) ``<|begin_of_sentence|>User: `` ... ``\\nAssistant: ``; NO
            thinking toggle (``supports_thinking`` False: a thinking-on request is served as the plain turn, the
            "no-think equivalent"); stop at <|end_of_sentence|> (the template's sep) / </s> (eos).
  mistral3  (mistralai/Mistral-Medium-3.5-128B chat_template.jinja, the RECEIVER's, used by every arm incl. the
            Ministral-3-3B source) ``<s>[SYSTEM_PROMPT][/SYSTEM_PROMPT][MODEL_SETTINGS]{"reasoning_effort": "none"}
            [/MODEL_SETTINGS][INST]`` (one line) ... ``[/INST]``; reasoning off, no toggle; stop at </s>. The head
            carries the bos ``<s>`` as text: encode with add_special_tokens=False (as every kvt call site does).
            ``requires_bos``: every eval prompt must start with that BOS exactly once (check_bos; raw letters /
            text rows only with ``evaluate-benchmark --bos``).
  glm4      (zai-org/GLM-4.7 chat_template.jinja, the RECEIVER's, used by every arm of the GLM pair incl. the
            GLM-4-9B-0414 source, all tokenised with the 4.7 tokenizer: kvt.glm) ``[gMASK]<sop><|user|>`` ... (no
            newline) ``<|assistant|>`` + ``<think>`` (thinking on: the template opens the reasoning block in the prompt)
            or ``</think>`` (enable_thinking=False); stop at <|user|> / <|observation|> / <|endoftext|> (eos).
            ``requires_bos`` with the two-token sequence start ``start_tokens`` = ``[gMASK]<sop>`` (no tokenizer BOS):
            every prompt AND every stage-1 / calibration document opens with it exactly once (check_bos,
            seq_prefix_ids, kvt.calibration), so position 0 is never a raw content token (attention sink).
  glm4_0414 (zai-org/GLM-4-9B-0414 chat_template.jinja) ``[gMASK]<sop><|user|>\n`` ... ``<|assistant|>``, no thinking
            toggle (the 9B never saw <think>): ONLY the 9B's own native arms (kvt.reason --native-chat glm4_0414); never
            a transfer arm (the source prefills the receiver's glm4 markup).

Call sites (1018): stage-2 prompts (kvt.reasoning_corpus.selfstudy_prompt_ids: the generic-selfstudy rows' stored
Qwen3 prefix re-wrapped, rewrap_qwen_prompt), policy turns (kvt.distill.mixed_thinking_requests: tails, stop ids; a
family without a thinking toggle samples every row with kvt.reason.SAMPLING_NOTHINK), the context-weighted KL header
(kvt.distill, head_ids) and the chat option format of kvt.evaluate_benchmark (rewrap_qwen_chat; the canonical
``--option-format letters`` prompts carry no chat markup). Qwen3 always takes the historical code path.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ChatFormat:
    family: str
    head: str  # opens the user turn (includes the conversation-start token, if the family has one)
    tail: str  # closes the user turn and opens the assistant turn
    no_think: str  # appended after ``tail`` for a thinking-off turn ("" = the family has no toggle)
    stop_tokens: tuple[str, ...]  # tokens that end an assistant turn (the tokenizer's eos is always added)
    supports_thinking: bool
    think_open: str | None = None  # opening / closing reasoning markers (None = no reasoning block)
    think_close: str | None = None
    user_marker: str = ""  # a token unique to the head, used to locate turn boundaries (kvt.evaluate_benchmark)
    end_of_user: str = ""  # first token of ``tail``'s end-of-user marker when it is a single special token, else ""
    # every prompt must start with the tokenizer's BOS id, exactly once (check_bos): Mistral 3 models use position 0
    # (<s>) as the attention sink, so a prompt without it (raw letters / text) is refused. Qwen3 / ERNIE: False.
    requires_bos: bool = False
    # appended after ``tail`` for a thinking-ON turn when the template opens the reasoning block itself (GLM-4.7:
    # "<think>"); "" = the model opens it (Qwen3)
    think_on: str = ""
    # the sequence start every prompt / training document opens with (GLM: "[gMASK]", "<sop>"); () = the tokenizer's
    # BOS id (Mistral 3, with requires_bos) or nothing
    start_tokens: tuple[str, ...] = ()

    def assistant_open(self, thinking: bool) -> str:
        """The text after the user content: tail, plus the empty think block for a thinking-off turn (if any), or the
        template's own think opening for a thinking-on turn (GLM-4.7)."""
        return self.tail + (self.think_on if (thinking and self.supports_thinking) else self.no_think)

    def stop_ids(self, tokenizer: Any) -> set[int]:
        """Token ids that end an assistant turn (+ the tokenizer's eos), as kvt.reason / kvt.distill used them."""
        ids = {tokenizer.convert_tokens_to_ids(t) for t in self.stop_tokens} | {getattr(tokenizer, "eos_token_id", None)}
        unk = getattr(tokenizer, "unk_token_id", None)
        out = {int(i) for i in ids if isinstance(i, int) and i >= 0 and i != unk}
        if not out:
            raise ValueError(f"stop_ids: the tokenizer has none of {self.stop_tokens} / an eos token")
        return out

    def strip_stops(self, text: str) -> str:
        """``text`` without the stop-token strings (stored generations keep the token that ended them)."""
        for special in self.stop_tokens:
            text = text.replace(special, "")
        return text


QWEN3 = ChatFormat(
    family="qwen3",
    head="<|im_start|>user\n",
    tail="<|im_end|>\n<|im_start|>assistant\n",
    no_think="<think>\n\n</think>\n\n",
    stop_tokens=("<|im_end|>", "<|endoftext|>"),
    supports_thinking=True,
    think_open="<think>",
    think_close="</think>",
    user_marker="<|im_start|>",
    end_of_user="<|im_end|>",
)

ERNIE4_5 = ChatFormat(
    family="ernie4_5",
    head="<|begin_of_sentence|>User: ",
    tail="\nAssistant: ",
    no_think="",
    stop_tokens=("<|end_of_sentence|>", "</s>"),
    supports_thinking=False,
    user_marker="<|begin_of_sentence|>",
    end_of_user="",
)

# Mistral 3 (1018 primary pair ministral-3B -> mistral-128B): EVERY arm uses the RECEIVER's (Mistral-Medium-3.5-128B)
# chat_template.jinja for [system "", user content] with add_generation_prompt and reasoning_effort "none" -- identical
# token sequences for every arm. The 3B source's own template differs (no [MODEL_SETTINGS] block; its vocabulary names
# ids 36/37 <SPECIAL_36>/<SPECIAL_37>): it sees two special tokens its own template never uses (declared). Reasoning
# off: no thinking toggle is used ([THINK] blocks only with reasoning_effort "high"). Stop at </s> (eos).
MISTRAL3 = ChatFormat(
    family="mistral3",
    head='<s>[SYSTEM_PROMPT][/SYSTEM_PROMPT][MODEL_SETTINGS]{"reasoning_effort": "none"}[/MODEL_SETTINGS][INST]',
    tail="[/INST]",
    no_think="",
    stop_tokens=("</s>",),
    supports_thinking=False,
    user_marker="[INST]",
    end_of_user="[/INST]",
    requires_bos=True,
)

# GLM (1018 GLM pair glm4-9B -> glm4.7-355B): EVERY arm uses the RECEIVER's (GLM-4.7) chat_template.jinja for one user
# turn with add_generation_prompt -- byte-identical to apply_chat_template (tests/kvt/test_chat_glm.py):
#   thinking on  (default / enable_thinking=True):  "[gMASK]<sop><|user|>{content}<|assistant|><think>"
#   thinking off (enable_thinking=False):           "[gMASK]<sop><|user|>{content}<|assistant|></think>"
# The template puts no newline after <|user|> and closes nothing after the answer: the model ends its turn with the next
# role token (<|user|> / <|observation|>) or <|endoftext|> (eos).
_GLM_START = ("[gMASK]", "<sop>")
GLM4 = ChatFormat(
    family="glm4",
    head="[gMASK]<sop><|user|>",
    tail="<|assistant|>",
    no_think="</think>",
    stop_tokens=("<|user|>", "<|observation|>", "<|endoftext|>"),
    supports_thinking=True,
    think_open="<think>",
    think_close="</think>",
    user_marker="<|user|>",
    end_of_user="<|assistant|>",
    requires_bos=True,
    think_on="<think>",
    start_tokens=_GLM_START,
)
# the 9B's OWN template (GLM-4-9B-0414 chat_template.jinja): "[gMASK]<sop><|user|>\n{content}<|assistant|>" (the model
# writes the "\n" that opens its answer); no thinking toggle. Only for the 9B's own native arms (kvt.reason
# --native-chat glm4_0414), tokenised with the shared 4.7 tokenizer (identical ids: none of the 4.7-only specials).
GLM4_0414 = ChatFormat(
    family="glm4_0414",
    head="[gMASK]<sop><|user|>\n",
    tail="<|assistant|>",
    no_think="",
    stop_tokens=("<|user|>", "<|observation|>", "<|endoftext|>"),
    supports_thinking=False,
    user_marker="<|user|>",
    end_of_user="<|assistant|>",
    requires_bos=True,
    start_tokens=_GLM_START,
)

# GLM-5 pair (1018: glm4.7-flash -> glm5.3; one tokenizer, vocab 154,880): EVERY arm except the Flash natives uses the
# RECEIVER's (GLM-5.3) chat_template.jinja -- byte-identical to apply_chat_template (tests/kvt/test_chat_glm5.py):
#   thinking on  (the template's only generation prompt): "[gMASK]<sop><|system|>Reasoning Effort: High<|user|>{content}
#                                                          <|assistant|><think>"
#   thinking off (no template toggle; the empty block the template renders for a non-thinking assistant turn):
#                                                         "...<|assistant|><think></think>"
# The effort line is the template's ``reasoning_effort`` (its own default max / high / low): one format per effort
# (glm5_max, glm5_high, glm5_low). The pair's default is HIGH (user decision 2026-10-18, every arm); KVT_GLM5_EFFORT
# selects another for a GLM-5 tokenizer / model name.
def _glm5(effort: str) -> ChatFormat:
    return ChatFormat(
        family=f"glm5_{effort}",
        head=f"[gMASK]<sop><|system|>Reasoning Effort: {effort.capitalize()}<|user|>",
        tail="<|assistant|>",
        no_think="<think></think>",
        stop_tokens=("<|user|>", "<|observation|>", "<|endoftext|>"),
        supports_thinking=True,
        think_open="<think>",
        think_close="</think>",
        user_marker="<|user|>",
        end_of_user="<|assistant|>",
        requires_bos=True,
        think_on="<think>",
        start_tokens=_GLM_START,
    )


GLM5_EFFORTS = ("max", "high", "low")
GLM5_BY_EFFORT: dict[str, ChatFormat] = {e: _glm5(e) for e in GLM5_EFFORTS}
GLM5_DEFAULT_EFFORT = "high"
GLM5 = GLM5_BY_EFFORT[GLM5_DEFAULT_EFFORT]
# GLM-4.7-Flash's OWN template (its native arms only, kvt.reason --native-chat glm4_flash): the GLM-4.7 layout
# "[gMASK]<sop><|user|>{content}<|assistant|><think>" / "...<|assistant|></think>" on the GLM-5 vocabulary
GLM4_FLASH = ChatFormat(**{**GLM4.__dict__, "family": "glm4_flash"})


def glm5_format() -> ChatFormat:
    """The GLM-5 receiver format of this process: KVT_GLM5_EFFORT (max / high / low; default high)."""
    effort = os.environ.get("KVT_GLM5_EFFORT", GLM5_DEFAULT_EFFORT).strip().lower() or GLM5_DEFAULT_EFFORT
    if effort not in GLM5_BY_EFFORT:
        raise ValueError(f"KVT_GLM5_EFFORT must be one of {GLM5_EFFORTS}, got {effort!r}")
    return GLM5_BY_EFFORT[effort]


FORMATS: dict[str, ChatFormat] = {f.family: f for f in (QWEN3, ERNIE4_5, MISTRAL3, GLM4, GLM4_0414, GLM4_FLASH,
                                                        *GLM5_BY_EFFORT.values())}
# native-arm overrides a run may request (kvt.reason --native-chat): run family -> formats allowed for natives
NATIVE_OVERRIDES: dict[str, tuple[str, ...]] = {"glm4": ("glm4_0414",),
                                                **{f.family: ("glm4_flash",) for f in GLM5_BY_EFFORT.values()}}

# model_type (config.json) -> family
_MODEL_TYPES = {"qwen3": "qwen3", "qwen3_moe": "qwen3", "ernie4_5": "ernie4_5", "ernie4_5_moe": "ernie4_5",
                "mistral3": "mistral3", "ministral3": "mistral3", "mistral": "mistral3", "glm4": "glm4",
                "glm4_moe": "glm4", "glm_moe_dsa": "glm5", "glm4_moe_lite": "glm5"}
# Hub org/name prefix -> family (registry pins; no config load needed)
_MODEL_ID_PREFIXES = (("Qwen/Qwen3", "qwen3"), ("baidu/ERNIE-4.5", "ernie4_5"), ("mistralai/Ministral-3", "mistral3"),
                      ("mistralai/Mistral-Medium-3.5", "mistral3"), ("zai-org/GLM-5", "glm5"),
                      ("zai-org/GLM-4.7-Flash", "glm5"), ("zai-org/GLM-4", "glm4"))


def start_ids(fmt: ChatFormat, tokenizer: Any) -> list[int]:
    """The ids every sequence of ``fmt`` opens with: its ``start_tokens`` (GLM: [gMASK] <sop>), else the tokenizer's
    BOS id (Mistral 3)."""
    tok = getattr(tokenizer, "tokenizer", tokenizer)
    if fmt.start_tokens:
        unk = getattr(tok, "unk_token_id", None)
        ids = [tok.convert_tokens_to_ids(t) for t in fmt.start_tokens]
        if any(not isinstance(i, int) or i < 0 or i == unk for i in ids):
            raise ValueError(f"{fmt.family}: the tokenizer lacks the sequence start {fmt.start_tokens} ({ids})")
        return [int(i) for i in ids]
    bos = getattr(tok, "bos_token_id", None)
    if bos is None:
        raise ValueError(f"{fmt.family}: the tokenizer has no bos_token_id")
    return [int(bos)]


def seq_prefix_ids(tokenizer: Any) -> list[int]:
    """Ids prepended to every TRAINING document (stage 1 / calibration, kvt.calibration) of the tokenizer's family:
    the ``start_tokens`` of a family that has them (GLM), else [] (Qwen3 / ERNIE / Mistral 3: documents unchanged).
    Test doubles without a vocabulary and tokenizers of no known family: []."""
    tok = getattr(tokenizer, "tokenizer", tokenizer)
    if not hasattr(tok, "get_vocab"):
        return []
    try:
        fmt = for_tokenizer(tok)
    except KeyError:
        return []
    return start_ids(fmt, tok) if fmt.start_tokens else []


def check_bos(fmt: ChatFormat | None, tokenizer: Any, ids: list[int], what: str = "prompt") -> list[int]:
    """``ids`` unchanged; for a family with ``requires_bos`` (Mistral 3) raises unless ids[0] is the tokenizer's BOS
    id and ids[1] is not (BOS exactly once). A prompt that does not open with the family's chat head (e.g. the raw
    ``--option-format letters`` / text prompts) is refused: evaluate the Mistral pair with ``--option-format chat``."""
    if fmt is None or not fmt.requires_bos:
        return ids
    tok = getattr(tokenizer, "tokenizer", tokenizer)
    if fmt.start_tokens:  # GLM: a multi-token sequence start ([gMASK] <sop>), exactly once
        pre = start_ids(fmt, tok)
        n = len(pre)
        if [int(i) for i in ids[:n]] != pre:
            raise ValueError(f"{fmt.family} {what}: the ids must start with {''.join(fmt.start_tokens)} {pre} (the "
                             f"family's sequence start); got {list(ids[:4])}... -- raw letters / text prompts need "
                             "--bos (evaluate-benchmark) or the family chat template")
        if [int(i) for i in ids[n:2 * n]] == pre:
            raise ValueError(f"{fmt.family} {what}: the sequence start {pre} is doubled at the start of the ids")
        return ids
    bos = getattr(tok, "bos_token_id", None)
    if bos is None:
        raise ValueError(f"{fmt.family} {what}: the tokenizer has no bos_token_id")
    if not ids or ids[0] != bos:
        raise ValueError(f"{fmt.family} {what}: the ids must start with BOS {bos} (the family's chat head); got "
                         f"{list(ids[:4])}... -- raw letters / text prompts are not supported for {fmt.family}: use "
                         "--option-format chat (kvt.reason: the family chat template)")
    if len(ids) > 1 and ids[1] == bos:
        raise ValueError(f"{fmt.family} {what}: BOS {bos} is doubled at the start of the ids")
    return ids


def family_of_model_id(model_id: str) -> str:
    for prefix, fam in _MODEL_ID_PREFIXES:
        if model_id.startswith(prefix):
            return fam
    raise KeyError(f"no chat family known for {model_id!r}")


def for_name(name: str) -> ChatFormat:
    """Chat format of a registry model name (``kvt.registry``)."""
    from .registry import resolve

    return _resolve_family(family_of_model_id(resolve(name).model_id))


def for_model_type(model_type: str) -> ChatFormat:
    return _resolve_family(_MODEL_TYPES[model_type])


def _resolve_family(family: str) -> ChatFormat:
    """FORMATS[family]; "glm5" = the effort-selected GLM-5 format (:func:`glm5_format`)."""
    return glm5_format() if family == "glm5" else FORMATS[family]


def _known_token(tok: Any, token: str) -> bool | None:
    """True / False: the tokenizer has / lacks ``token`` as one id; None: it cannot be asked (a test double)."""
    convert = getattr(tok, "convert_tokens_to_ids", None)
    if convert is None:
        return None
    try:
        i = convert(token)
    except (KeyError, ValueError, TypeError):
        return None
    return isinstance(i, int) and i >= 0 and i != getattr(tok, "unk_token_id", None)


def for_tokenizer(tokenizer: Any) -> ChatFormat:
    """Chat format of a loaded tokenizer, read off its special tokens (no name plumbing needed at call sites).

    A Qwen3 tokenizer has ``<|im_start|>``, an ERNIE-4.5 one ``<|begin_of_sentence|>``, a Mistral-3 one ``[INST]`` +
    ``[SYSTEM_PROMPT]``, a GLM one ``[gMASK]`` + ``<sop>`` (always :data:`GLM4`, the receiver's markup); a real tokenizer (one with a
    vocabulary) with neither raises KeyError. Test doubles that expose no vocabulary (the CPU tests' character / tail
    tokenizers) get the historical Qwen3 layout, which is what every such test was written against."""
    tok = getattr(tokenizer, "tokenizer", tokenizer)  # kvt wrappers keep the HF tokenizer in .tokenizer
    if _known_token(tok, "<|im_start|>"):
        return QWEN3
    if _known_token(tok, "<|begin_of_sentence|>"):
        return ERNIE4_5
    if _known_token(tok, "[INST]") and _known_token(tok, "[SYSTEM_PROMPT]"):
        return MISTRAL3
    if _known_token(tok, "[gMASK]") and _known_token(tok, "<sop>"):
        # GLM-4 / 4.5 / 4.7 vocabulary ([gMASK] = 151331) -> GLM4; the GLM-5 vocabulary (GLM-5.x, GLM-4.7-Flash:
        # [gMASK] = 154822) -> the effort-selected GLM-5 receiver format
        return GLM4 if tok.convert_tokens_to_ids("[gMASK]") == 151331 else glm5_format()
    if hasattr(tok, "get_vocab"):
        raise KeyError(f"no chat family recognised for tokenizer {type(tok).__name__}")
    return QWEN3


# Qwen3 markup that must never reach a non-Qwen model (rewrap_qwen_prompt / rewrap_qwen_chat check for it)
_QWEN_MARKUP = ("<|im_start|>", "<|im_end|>", "<|endoftext|>", "<think>", "</think>")


def _plain_body(body: str, what: str) -> str:
    bad = [m for m in _QWEN_MARKUP if m in body]
    if bad:
        raise ValueError(f"{what}: the user content carries Qwen3 markup {bad}; it cannot be re-wrapped")
    return body


def rewrap_qwen_prompt(prefix: str, fmt: ChatFormat) -> str:
    """A one-user-turn prompt stored in Qwen3 markup (``QWEN3.head + content``, no tail; e.g. the generic-selfstudy
    rows' ``prefix``) in ``fmt``'s markup: ``fmt.head + content``. Qwen3: the text itself (the historical path)."""
    if fmt is QWEN3:
        return prefix
    if not prefix.startswith(QWEN3.head):
        raise ValueError(f"prompt does not start with the Qwen3 user header {QWEN3.head!r}: {prefix[:60]!r}")
    return fmt.head + _plain_body(prefix[len(QWEN3.head):], "rewrap_qwen_prompt")


def head_ids(fmt: ChatFormat, tokenizer: Any) -> list[int]:
    """The ids of ``fmt.head`` that open EVERY ``head + content`` encoding (the content is tokenised together with
    the head). Qwen3: encode(head) (its last token, ``\\n``, never merges). ERNIE: ``User: `` ends in a bare ``▁``,
    which merges with the content's first word, so the stable header is ``<|begin_of_sentence|>User:``."""
    enc = lambda t: tokenizer.encode(t, add_special_tokens=False)  # noqa: E731
    ids = enc(fmt.head)
    if fmt is QWEN3:
        return ids
    for probe in ("The", "a", "1", "\n", "Hello world", "(", "Ab"):
        other = enc(fmt.head + probe)
        n = 0
        while n < min(len(ids), len(other)) and ids[n] == other[n]:
            n += 1
        ids = ids[:n]
    return ids


def rewrap_qwen_chat(text: str, fmt: ChatFormat, *, close: str) -> tuple[str, str]:
    """(user part, assistant opening) of a chat text written with the Qwen3 literals (kvt.benchmarks.spec CHAT_OPEN
    at the start when present, ``close`` = CHAT_CLOSE at the end) in ``fmt``'s markup. The assistant opening is
    ``fmt.assistant_open(False)`` (thinking off, as CHAT_CLOSE is); a Qwen3 tokenizer never gets here."""
    if fmt is QWEN3:
        raise ValueError("rewrap_qwen_chat: Qwen3 keeps the text as it is")
    if not text.endswith(close):
        raise ValueError(f"chat text does not end with the Qwen3 assistant header {close!r}")
    body = text[: -len(close)]
    if body.startswith(QWEN3.head):
        body = fmt.head + _plain_body(body[len(QWEN3.head):], "rewrap_qwen_chat")
    else:
        _plain_body(body, "rewrap_qwen_chat")
    return body, fmt.assistant_open(False)
