"""Letter extraction of an answer text (old ``reason_benches._letter``). The caller passes the ANSWER part of a turn,
already cut with ``ChatFormat.strip_think`` / ``strip_stops`` (``kvt.scoring.common.Reply``); the pattern is the eval's
``PromptTemplate.answer_pattern``."""

from __future__ import annotations

import re
from collections.abc import Callable

__all__ = ["boxed", "letter_extractor", "unwrap_tex"]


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


def letter_extractor(pattern: str) -> Callable[[str], str | None]:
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
