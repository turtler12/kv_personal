"""Pinned prompt sets (generic-selfstudy-v1) with per-row thinking flags. Owner: agent G (phase 2). STUB."""

from __future__ import annotations

from kvt.data.base import PromptSet

_OWNER = "agent G: kvt/data/prompts.py"


def load_prompt_set(name: str) -> PromptSet:
    """The pinned prompt set ``name`` from ``data/<pin>/`` (sha checked)."""
    raise NotImplementedError(_OWNER)
