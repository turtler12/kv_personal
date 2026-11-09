"""Sanitized MBPP pass@1 scorer."""

from __future__ import annotations

from pathlib import Path

from kvt.scoring.base import SCORERS, register_scorer
from kvt.scoring.codegen import score_code

NAME = "mbpp"
VERSION = SCORERS[NAME].version


def harness_lock(harness: Path | None) -> None:
    return None


@register_scorer(NAME)
def score(*args, **kwargs):  # noqa: ANN002, ANN003, ANN201
    return score_code(*args, scorer=NAME, **kwargs)
