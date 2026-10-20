"""Machinery every scorer shares: the scored text of a stored generation (:class:`Reply`), the generation outcome, the
text sha that keys score rows, and :func:`score_row`.

**The scored text.** A result row stores the generated text exactly as decoded (think block and stop token included).
:meth:`Reply.final` = the text after the LAST think-close marker of the generating model's chat format (the whole text
when the block never closed or the format has none), stop-token strings removed (old ``kvt.reason.final_part``).
:meth:`Reply.answer` = the same, except that under ``score_after_think`` a thinking turn whose block never closed has
NO answer (None; old ``kvt.reason.think_answer``). Which one a scorer reads is part of its numerics and follows the old
scorers: DevEval and BCB read :meth:`Reply.answer` (an unclosed block scores as unparseable / no code), MATH-500,
QMSum and the letter parse read :meth:`Reply.final`. The chat format is the DECODING model's (the result header's arm
identity: ``model`` for native / qonly / control arms, ``receiver`` for mapped arms).
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

from kvt.evals.base import ResultRow, ScoreRow
from kvt.evals.benches.extract import final_part
from kvt.models.chat import ChatFormat, chat_format

__all__ = ["Outcome", "Reply", "gen_outcome", "score_row", "text_sha"]

Outcome = Literal["looped", "out_of_budget"]


def text_sha(text: str) -> str:
    """sha256 (16 hex) of a generated text's UTF-8 bytes: the score-row join key with (id, pass)."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def gen_outcome(row: ResultRow) -> Outcome | None:
    """``looped`` (the tail repeats; never an answer), ``out_of_budget`` (no stop token within ``max_new``), else None
    (finished: the answer is parsed and checked). Old ``kvt.reason.outcome`` order: looped wins."""
    if row.looped:
        return "looped"
    if row.finish != "stop":
        return "out_of_budget"
    return None


@dataclass(frozen=True)
class Reply:
    """How the scored text is cut out of a stored generation (module doc)."""

    fmt: ChatFormat
    after_think: bool

    def final(self, text: str) -> str:
        return final_part(text, self.fmt)

    def answer(self, text: str) -> str | None:
        close = self.fmt.think_close
        if self.after_think and close is not None and close not in text:
            return None
        return self.final(text)

    @classmethod
    def of(cls, header: Mapping[str, object], *, after_think: bool) -> Reply:
        """The reply rule of a result file: the decoding model's chat format from the header's arm identity."""
        arm = header.get("arm")
        if not isinstance(arm, Mapping):
            raise ValueError("result header has no arm fields")
        ident = arm.get("receiver") if arm.get("kind") == "mapped" else arm.get("model")
        if not isinstance(ident, Mapping) or "chat" not in ident:
            raise ValueError(f"result header arm {arm.get('kind')!r} has no model identity with a chat format")
        return cls(fmt=chat_format(str(ident["chat"]), dict(ident.get("chat_options") or {})),
                   after_think=after_think)


def score_row(row: ResultRow, scorer: str, *, correct: bool | None, score: float | None, harness_lock: str | None,
              detail: Mapping[str, object]) -> ScoreRow:
    """The score row of ``row`` (keyed by its id, pass and :func:`text_sha` of its text)."""
    if row.text is None:
        raise ValueError(f"{row.id}: a row without text cannot be scored")
    return ScoreRow(id=row.id, pass_=row.pass_, text_sha=text_sha(row.text), scorer=scorer, harness_lock=harness_lock,
                    correct=correct, score=score, detail=dict(detail))
