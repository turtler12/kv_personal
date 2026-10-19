"""GQA continuous batching on a StaticCache ring (``DecodeState`` from GqaAdapter), CUDA graphs on by default for
dense single-GPU models, length-bucketed slots sized from this pass's items, async next prefill, per-item uniform
streams. Owner: agent F (phase 2). STUB."""

from __future__ import annotations

from collections.abc import Callable, Sequence

from kvt.gen.base import GenRequest, GenResult
from kvt.models.base import ModelAdapter

_OWNER = "agent F: kvt/engine/ring.py"


class RingEngine:
    def __init__(self, adapter: ModelAdapter, *, slots: int, capacity: int, cuda_graphs: bool) -> None:
        raise NotImplementedError(_OWNER)

    def generate(self, reqs: Sequence[GenRequest], sink: Callable[[GenResult], None], *,
                 done: frozenset[str]) -> None:
        raise NotImplementedError(_OWNER)
