"""Tokenizer-derived chat framing for the text-only transfer experiment.

Raw document/question content is intentionally tokenized outside this module so
it can use the character-offset adapter.  This module owns only the stable
control-token prefix and suffix around one user message.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence


class ChatProtocolError(ValueError):
    """Raised when a chat template cannot prove a separable plain-content span."""


_SENTINEL = "KV_TRANSFER_SENTINEL_91f4f1d3_6aa7_47d9_8c12_8b41c4ea0f59"


@dataclass(frozen=True)
class ChatProtocol:
    """Control IDs surrounding a single, open user turn.

    ``prefix`` and ``suffix`` accept already-tokenized plain content.  They do
    not call a tokenizer: cross-model offset alignment must operate on those
    plain IDs before this chat framing is attached.
    """

    front: tuple[int, ...]
    back: tuple[int, ...]
    thinking_disabled: bool

    @classmethod
    def build(cls, tokenizer: Any, *, sentinel: str = _SENTINEL) -> "ChatProtocol":
        """Derive framing from the tokenizer's actual single-user template.

        Qwen3 receives ``enable_thinking=False`` so the assistant generation
        wrapper explicitly closes the thinking block.  Transformers 5's
        ``MistralCommonBackend`` rejects that unsupported kwarg; for it we use
        the identical user-only request without the kwarg.  No system message
        is supplied.
        """
        if not isinstance(sentinel, str) or not sentinel:
            raise ValueError("sentinel must be a non-empty string")

        messages = [{"role": "user", "content": sentinel}]
        template_kwargs = {
            "tokenize": True,
            "add_generation_prompt": True,
            "return_dict": False,
        }
        try:
            framed = tokenizer.apply_chat_template(messages, enable_thinking=False, **template_kwargs)
            thinking_disabled = True
        except (TypeError, ValueError) as exc:
            # MistralCommonBackend documents that arbitrary kwargs are rejected;
            # retry only for that known incompatibility, not for a template error.
            if "enable_thinking" not in str(exc) and "Kwargs" not in str(exc) and "keyword" not in str(exc):
                raise
            framed = tokenizer.apply_chat_template(messages, **template_kwargs)
            thinking_disabled = False

        full_ids = _unbatched_ids(framed, "chat-template result")
        plain_ids = _plain_ids(tokenizer, sentinel)
        starts = _subsequence_starts(full_ids, plain_ids)
        if len(starts) != 1:
            raise ChatProtocolError(
                "could not locate one un-specialized sentinel token sequence in the chat template"
            )
        start = starts[0]
        end = start + len(plain_ids)
        protocol = cls(tuple(full_ids[:start]), tuple(full_ids[end:]), thinking_disabled)
        if protocol.prefix(plain_ids) + list(protocol.back) != full_ids:
            raise ChatProtocolError("derived chat framing does not reconstruct the template token IDs")
        return protocol

    def prefix(self, plain_ids: Sequence[int]) -> list[int]:
        """Return ``front + plain_ids`` without changing the supplied content IDs."""
        return [*self.front, *_ids(plain_ids, "plain_ids")]

    def suffix(self, plain_ids: Sequence[int]) -> list[int]:
        """Return ``plain_ids + back`` without changing the supplied content IDs."""
        return [*_ids(plain_ids, "plain_ids"), *self.back]

    def assemble(self, document_ids: Sequence[int], question_ids: Sequence[int]) -> list[int]:
        """Join separately aligned document and question IDs with chat framing.

        The caller must validate that the document/question textual boundary does
        not retokenize (or insert a deliberate separator) before using this
        method.  Qwen's user header ends in a newline, so leading-newline
        document text is one known boundary that can merge.
        """
        return self.prefix(document_ids) + self.suffix(question_ids)


def _plain_ids(tokenizer: Any, text: str) -> list[int]:
    try:
        encoded = tokenizer(text, add_special_tokens=False)
    except (TypeError, ValueError, AttributeError) as exc:
        raise ChatProtocolError("tokenizer cannot encode plain content without special tokens") from exc
    return _unbatched_ids(encoded, "plain-tokenizer result")


def _unbatched_ids(value: Any, name: str) -> list[int]:
    if isinstance(value, dict) or hasattr(value, "__getitem__"):
        try:
            candidate = value["input_ids"]
        except (KeyError, TypeError, IndexError):
            candidate = value
    else:
        candidate = value
    if hasattr(candidate, "tolist"):
        candidate = candidate.tolist()
    if candidate and isinstance(candidate[0], (list, tuple)):
        raise ChatProtocolError(f"{name} must be one unbatched sequence")
    return _ids(candidate, name)


def _ids(values: Sequence[int], name: str) -> list[int]:
    try:
        return [int(value) for value in values]
    except (TypeError, ValueError) as exc:
        raise ChatProtocolError(f"{name} must be token IDs") from exc


def _subsequence_starts(haystack: Sequence[int], needle: Sequence[int]) -> list[int]:
    if not needle:
        raise ChatProtocolError("plain sentinel unexpectedly encoded to no tokens")
    width = len(needle)
    return [index for index in range(len(haystack) - width + 1) if list(haystack[index : index + width]) == list(needle)]
