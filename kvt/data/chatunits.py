"""Stored chat units (the stage-1 pool's ``chat`` units of ``generic-mix-units-v1``, the tasks family's
``generic-selfstudy-chat-units-v1``) read back into messages, so every build renders them in ITS receiver's chat format
(lily-merge 2026-10-23, decision 6a) instead of the format they were stored in.

Every unit is ONE AM exchange (a-m-team reasoning distillation draw; uid ``am:<file>:<start>``) that the old builder
rendered with one chat format; ``configs/data_tokenizers.toml [chat_units]`` names that format per units pin (config,
not code: no model name outside ``kvt/models``). :func:`parse_stored` reads a unit with that format's own fields
(:func:`kvt.models.chat.parse_unit`: the user turn, the assistant turn's reasoning block and answer) and asserts the
parse is lossless (the format's :func:`kvt.models.chat.unit_text` of the messages is the unit text byte for byte, so a
build in the stored format reproduces the stored units).
"""

from __future__ import annotations

from collections.abc import Mapping
from functools import cache

from kvt.models.chat import ChatFormat, Message, chat_format, parse_unit

__all__ = ["parse_stored", "stored_format"]


@cache
def stored_format(units_pin: str) -> ChatFormat:
    """The chat format ``units_pin`` stores its chat units in (``configs/data_tokenizers.toml [chat_units]``)."""
    from kvt.config.validate import data_tokenizers

    table = data_tokenizers().get("chat_units", {})
    name = table.get(units_pin) if isinstance(table, Mapping) else None
    if not isinstance(name, str):
        raise KeyError(f"units pin {units_pin!r}: no stored chat format in configs/data_tokenizers.toml [chat_units]")
    return chat_format(name, {})


def parse_stored(units_pin: str, text: str) -> tuple[Message, Message]:
    """(user, assistant with its reasoning) of one chat unit of ``units_pin`` (module doc)."""
    return parse_unit(stored_format(units_pin), text)
