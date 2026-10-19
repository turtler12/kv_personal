"""Continuous batching on an adapter's static decode state for multi-device / MLA models (no per-step cache copies,
no rebuild on row end), eager decode, per-item uniform streams. Owner: agent F (phase 2). STUB."""

from __future__ import annotations

from collections.abc import Callable, Sequence

from kvt.gen.base import GenRequest, GenResult
from kvt.models.base import ModelAdapter

_OWNER = "agent F: kvt/engine/padded.py"


class PaddedEngine:
    def __init__(self, adapter: ModelAdapter, *, slots: int, capacity: int) -> None:
        raise NotImplementedError(_OWNER)

    def generate(self, reqs: Sequence[GenRequest], sink: Callable[[GenResult], None], *,
                 done: frozenset[str]) -> None:
        raise NotImplementedError(_OWNER)
