"""Stored chat units read back into messages, so every build renders them in its own receiver's chat format.

:func:`parse_stored` parses a unit with its stored format (``configs/data_tokenizers.toml [chat_units]``) and asserts
the parse is lossless (re-rendering reproduces the unit text byte for byte).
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
    """(user, assistant with its reasoning) of one chat unit of ``units_pin``."""
    return parse_unit(stored_format(units_pin), text)
