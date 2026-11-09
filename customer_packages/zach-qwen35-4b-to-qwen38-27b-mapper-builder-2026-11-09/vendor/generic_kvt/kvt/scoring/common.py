"""Machinery every scorer shares: the scored text of a stored generation (:class:`Reply`), the generation outcome,
the text sha that keys score rows, and :func:`score_row`.

The scored text: thinking off = the whole text; a closed think block = the text after the FIRST close marker; an
unclosed block = None under ``score_after_think``, else the whole text; then stop strings removed. The chat format is
the decoding model's; no scorer searches for marker strings itself."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

from kvt.config.schema import EvalSpec
from kvt.evals.base import ResultRow, ScoreRow
from kvt.evals.benches.extract import letter_extractor
from kvt.models.chat import ChatFormat, chat_format

__all__ = ["Outcome", "Reply", "gen_outcome", "score_row", "text_sha"]

Outcome = Literal["looped", "out_of_budget"]


def text_sha(text: str) -> str:
    """sha256 (16 hex) of a generated text's UTF-8 bytes: the score-row join key with (id, pass)."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def gen_outcome(row: ResultRow) -> Outcome | None:
    """``looped`` (wins), ``out_of_budget`` (no stop token within ``max_new``), else None (finished)."""
    if row.looped:
        return "looped"
    if row.finish != "stop":
        return "out_of_budget"
    return None


@dataclass(frozen=True)
class Reply:
    """How the scored text is cut out of a stored generation and how a letter is read from it."""

    fmt: ChatFormat
    thinking: bool
    after_think: bool
    answer_pattern: str | None
    boxed_fallback: bool

    def cut(self, text: str, *, closed: bool) -> str | None:
        """The scored text of a decoded turn whose think block closed (``closed``) or not."""
        if not self.thinking:
            return self.fmt.strip_stops(text)
        if not closed:
            return None if self.after_think else self.fmt.strip_stops(text)
        return self.fmt.strip_stops(self.fmt.strip_think(text, thinking=True))

    def text(self, row: ResultRow) -> str | None:
        """:meth:`cut` of a result row (its ``text`` and ``think_closed``)."""
        if row.text is None:
            raise ValueError(f"{row.id}: a row without text has no reply")
        return self.cut(row.text, closed=row.think_closed)

    def letter(self, text: str) -> str | None:
        r"""The option letter in ``text``: the last case-insensitive ``answer_pattern`` match (upper-cased), else
        with ``boxed_fallback`` a leading letter in the last ``\boxed{}``; else None."""
        if self.answer_pattern is None:
            raise ValueError("this eval has no answer pattern (free text): it is not letter-scored")
        if self.boxed_fallback:
            return letter_extractor(self.answer_pattern)(text)
        m = re.findall(self.answer_pattern, text, flags=re.I)
        return m[-1].upper() if m else None

    @classmethod
    def of(cls, header: Mapping[str, object], spec: EvalSpec) -> Reply:
        """The reply rule of eval ``spec``'s result file: decoding model's chat format (from the header's arm),
        thinking mode, ``score_after_think``, answer rule."""
        arm = header.get("arm")
        if not isinstance(arm, Mapping):
            raise ValueError("result header has no arm fields")
        ident = arm.get("receiver") if arm.get("kind") == "mapped" else arm.get("model")
        if not isinstance(ident, Mapping) or "chat" not in ident:
            raise ValueError(f"result header arm {arm.get('kind')!r} has no model identity with a chat format")
        return cls(fmt=chat_format(str(ident["chat"]), dict(ident.get("chat_options") or {})),  # type: ignore[arg-type]
                   thinking=spec.thinking, after_think=spec.score_after_think,
                   answer_pattern=spec.prompt.answer_pattern, boxed_fallback=spec.prompt.boxed_fallback)


def score_row(row: ResultRow, scorer: str, *, correct: bool | None, score: float | None, harness_lock: str | None,
              detail: Mapping[str, object]) -> ScoreRow:
    """The score row of ``row`` (keyed by its id, pass and :func:`text_sha` of its text)."""
    if row.text is None:
        raise ValueError(f"{row.id}: a row without text cannot be scored")
    return ScoreRow(id=row.id, pass_=row.pass_, text_sha=text_sha(row.text), scorer=scorer, harness_lock=harness_lock,
                    correct=correct, score=score, detail=dict(detail))
