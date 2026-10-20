"""The ring engine: continuous batching for single-device GQA models (``ModelAdapter.engine == "ring"``) on the
adapter's static decode state (``GqaDecodeState``: fixed shapes, no host sync inside ``step``), with the per-token
forward captured as a CUDA graph by default (``torch.compile(model.forward, mode="reduce-overhead", fullgraph=True,
dynamic=False)``): one static graph per (model, slots, capacity). Never dynamic: a dynamic-shape recompile is slow
(about 40-60 s on an idle node) and its decode kernels are slower (8B flex decoding: 16 x 36k slots 86 ms vs 19 ms
static). The planner rounds shapes so they repeat (``kvt/engine/padded.py``); a new static shape costs about 30 s
cold and about 8 s with the on-disk Inductor cache warm.

Everything else (length buckets sized from this pass's requests, auto slot counts from the memory budget, prefix
reuse, per-item uniform streams, stop ids, out-of-budget and loop ends) is the shared loop of
:class:`kvt.engine.padded.PaddedEngine`, so the two engines draw identical tokens from identical logits.

CUDA graphs (``SpeedConfig.cuda_graphs``): ``"auto"`` = on when the decode state says it is capturable
(``DecodeState.graphable``: one CUDA device, a model that compiles fullgraph; MoE expert loops do not), ``True`` = on
where capturable (a note otherwise), ``False`` = eager. Only ``step`` runs the compiled forward
(``DecodeState.compile_step``); prompt tails (``extend``) and prefills stay eager, so they never trigger a recompile per
tail length.
"""

from __future__ import annotations

import logging
import weakref
from collections.abc import Callable, Mapping
from typing import Any, Literal

from torch import Tensor, nn

from kvt.config.schema import LoopConfig
from kvt.engine.padded import Bucket, PaddedEngine
from kvt.models.base import DecodeState, ModelAdapter

__all__ = ["RingEngine"]

log = logging.getLogger(__name__)

RECOMPILE_LIMIT = 64   # several states / budgets in one process share forward's code object (old reason._step_fn)
_COMPILED: weakref.WeakKeyDictionary[nn.Module, Callable[..., Any]] = weakref.WeakKeyDictionary()


def _compiled_forward(model: nn.Module) -> Callable[..., Any]:
    """The CUDA-graph forward of ``model``, built once per model (dynamo then specialises statically per shape)."""
    if model not in _COMPILED:
        import torch
        import torch._dynamo

        torch._dynamo.config.recompile_limit = max(torch._dynamo.config.recompile_limit, RECOMPILE_LIMIT)
        _COMPILED[model] = torch.compile(model.forward, mode="reduce-overhead", fullgraph=True, dynamic=False)
    return _COMPILED[model]


class RingEngine(PaddedEngine):
    """Continuous batching with CUDA-graph decode steps (module doc). ``slots`` / ``cuda_graphs`` =
    ``SpeedConfig.ring_slots`` / ``.cuda_graphs``."""

    def __init__(self, adapter: ModelAdapter, *, loop: LoopConfig, slots: int | Literal["auto"] = "auto",
                 cuda_graphs: bool | Literal["auto"] = "auto", served: Mapping[str, str] | None = None) -> None:
        if adapter.engine != "ring":
            raise ValueError(f"{type(adapter).__name__} declares engine {adapter.engine!r}, not 'ring'")
        super().__init__(adapter, loop=loop, slots=slots, served=served)
        self.cuda_graphs = cuda_graphs
        self._graphed = False

    def _new_state(self, bucket: Bucket) -> DecodeState:
        state = super()._new_state(bucket)
        self._graphed = self.cuda_graphs is not False and state.graphable
        if self.cuda_graphs is True and not state.graphable:
            log.warning("%s: decode state is not CUDA-graph capturable (multi-device or MoE): eager decode",
                        self.adapter.spec.name)
        if self._graphed:
            state.compile_step(_compiled_forward(self.adapter.model))
        return state

    def _step(self, state: DecodeState, ids: Tensor, active: Tensor) -> Tensor:
        out = state.step(ids, active)
        return out.clone() if self._graphed else out   # a graph's output buffer is overwritten by its next replay
