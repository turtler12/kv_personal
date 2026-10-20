"""Answer extraction of generated texts (old ``kvt/reason.py`` helpers and ``reason_benches._letter``): the visible
answer after the think block, and the option letter it names."""

from __future__ import annotations

import re
from collections.abc import Callable

from kvt.models.chat import ChatFormat

__all__ = ["LETTER_PATTERN", "boxed", "final_part", "letter_extractor", "unwrap_tex"]

LETTER_PATTERN = r"Answer:\s*\**\s*\(?([A-J])\b"   # old reason_benches: every letter bench (ZebraLogic, long QA)


def final_part(text: str, fmt: ChatFormat) -> str:
    """The text after the LAST think-close marker of ``fmt`` (the whole text when thinking never closed or the format
    has no reasoning block), stop-token strings removed (old ``reason.final_part``)."""
    close = fmt.think_close
    i = text.rfind(close) if close else -1
    return fmt.strip_stops(text[i + len(close):] if close and i >= 0 else text)


def boxed(text: str) -> str | None:
    """Content of the last ``\\boxed{...}`` (balanced braces)."""
    i = text.rfind("\\boxed{")
    if i < 0:
        return None
    j, depth = i + len("\\boxed{"), 1
    for k in range(j, len(text)):
        depth += {"{": 1, "}": -1}.get(text[k], 0)
        if depth == 0:
            return text[j:k].strip()
    return None


def unwrap_tex(s: str) -> str:
    """Strip the LaTeX text wrappers models put inside ``\\boxed{}`` (``\\text{C}``, ``\\mathrm{C}``, ``$...$``)."""
    for _ in range(3):
        s = re.sub(r"\\(?:text|mathrm|textbf|mathbf|mbox)\s*\{([^{}]*)\}", r"\1", s)
    return s.replace("$", "").strip()


def letter_extractor(pattern: str = LETTER_PATTERN) -> Callable[[str], str | None]:
    """The last ``pattern`` match (case-insensitive, upper-cased), else a leading letter inside the last box."""

    def extract(text: str) -> str | None:
        m = re.findall(pattern, text, flags=re.I)
        if m:
            return m[-1].upper()
        b = boxed(text)
        if b is None:
            return None
        m2 = re.match(r"\(?\s*([A-J])\b", unwrap_tex(b), flags=re.I)
        return m2.group(1).upper() if m2 else None

    return extract
