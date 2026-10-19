"""Answer sets ``policy/<receiver>/<answers_key>/{header.json, index_map.json, rows.jsonl, _raw/}``: create, resume
per row, extend with new rows (key unchanged), read for stage 2. Owner: agent F (phase 2). STUB."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

from kvt.config.schema import BackendId, ModelSpec, SpeedConfig
from kvt.data.base import Example
from kvt.gen.base import AnswerRow, AnswerSetHeader

_OWNER = "agent F: kvt/gen/answers.py"


def plan_header(receiver: ModelSpec, backend: BackendId, *, prompt_set: str, prompt_sha: str, cap: int,
                index_rule: str) -> AnswerSetHeader:
    """The header (and so the answers_key) of an answer set; deterministic."""
    raise NotImplementedError(_OWNER)


def answers_dir(header: AnswerSetHeader) -> Path:
    raise NotImplementedError(_OWNER)


def ensure_answers(header: AnswerSetHeader, prompts: Sequence[Example], seed_index: Mapping[str, int], *,
                   speed: SpeedConfig) -> None:
    """Generate the missing rows of ``prompts`` (prompt-only examples), one row at a time (resumable, extendable)."""
    raise NotImplementedError(_OWNER)


def read_answers(header: AnswerSetHeader) -> dict[str, AnswerRow]:
    raise NotImplementedError(_OWNER)
