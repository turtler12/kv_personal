"""The AM-Qwen3 chat units (stage-1 pool ``chat`` units of ``generic-mix-units-v1``, the tasks family's
``generic-selfstudy-chat-units-v1``) parsed back into messages, so every build renders them in ITS receiver's chat
format (lily-merge 2026-10-23, decision 6a) instead of the Qwen3 markup they were stored with.

Every unit is ONE exchange in the old ``reasoning_corpus`` render (a-m-team/AM-Qwen3-Distilled @ 498448170567; uid
``am:<file>:<start>``)::

    <|im_start|>user\\n{prompt}<|im_end|>\\n<|im_start|>assistant\\n<think>\\n{think}\\n</think>\\n\\n{answer}<|im_end|>

:func:`parse_qwen_unit` reads it with one regex into ``[user(prompt), assistant(answer, reasoning=think)]`` and asserts
the parse is lossless: Qwen3's own :func:`kvt.models.chat.unit_text` of the messages is the unit text byte for byte (so
a Qwen3 build of a ``chat_render = "receiver"`` rule reproduces the stored units).
"""

from __future__ import annotations

import re

from kvt.models.chat import FORMATS, Message, unit_text

__all__ = ["QWEN_UNIT", "parse_qwen_unit"]

QWEN_UNIT = re.compile(r"<\|im_start\|>user\n(.*?)<\|im_end\|>\n<\|im_start\|>assistant\n<think>\n(.*?)\n</think>\n\n"
                       r"(.*)<\|im_end\|>", re.S)


def parse_qwen_unit(text: str) -> tuple[Message, Message]:
    """(user, assistant) of one stored chat unit (module doc); raises when the text is not exactly one exchange in the
    stored render or does not round-trip."""
    m = QWEN_UNIT.fullmatch(text)
    if m is None:
        raise ValueError(f"chat unit is not one Qwen3-rendered exchange: {text[:80]!r}")
    msgs = (Message("user", m[1]), Message("assistant", m[3], reasoning=m[2]))
    if unit_text(FORMATS["qwen3"], msgs) != text:
        raise ValueError(f"chat unit does not round-trip through the Qwen3 render: {text[:80]!r}")
    return msgs
