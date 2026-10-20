"""The ring engine: continuous batching for single-device GQA models (``ModelAdapter.engine == "ring"``) on the
adapter's static decode state (``GqaDecodeState``: fixed shapes, no host sync inside ``step``), with the per-token
forward captured as a CUDA graph by default (old ``kvt/reason.py`` ``generate`` + ``_step_fn``: ``torch.compile(
model.forward, mode="reduce-overhead", fullgraph=True)``, one graph per (model, slots, capacity)).

Everything else (length buckets sized from this pass's requests, auto slot counts from the memory budget, prefix
reuse, per-item uniform streams, stop ids, out-of-budget and loop ends) is the shared loop of
:class:`kvt.engine.padded.PaddedEngine`, so the two engines draw identical tokens from identical logits.

CUDA graphs (``SpeedConfig.cuda_graphs``): ``"auto"`` = on when the decode state says it is capturable
(``DecodeState.graphable``: one CUDA device, a model that compiles fullgraph; MoE expert loops do not), ``True`` = on
where capturable (a note otherwise), ``False`` = eager. Only ``step`` runs the compiled forward; prompt tails
(``extend``) and prefills stay eager, so they never trigger a recompile per tail length.
"""

from __future__ import annotations

import logging
import weakref
from collections.abc import Callable, Mapping
from typing import Any, Literal

from torch import Tensor, nn

from kvt.engine.padded import Bucket, PaddedEngine
from kvt.models.base import DecodeState, ModelAdapter

__all__ = ["RingEngine"]

log = logging.getLogger(__name__)

RECOMPILE_LIMIT = 64   # several states / budgets in one process share forward's code object (old reason._step_fn)
_COMPILED: weakref.WeakKeyDictionary[nn.Module, Callable[..., Any]] = weakref.WeakKeyDictionary()


def _compiled_forward(model: nn.Module) -> Callable[..., Any]:
    """The CUDA-graph forward of ``model``, built once per model (dynamo then specialises per input shape)."""
    if model not in _COMPILED:
        import torch
        import torch._dynamo

        torch._dynamo.config.recompile_limit = max(torch._dynamo.config.recompile_limit, RECOMPILE_LIMIT)
        _COMPILED[model] = torch.compile(model.forward, mode="reduce-overhead", fullgraph=True)
    return _COMPILED[model]


class _GraphedModel:
    """Stands in for a decode state's ``model``: calls the compiled forward while ``graphed`` (inside ``step``) and the
    eager module otherwise (``extend``); every other attribute (``config``, modules) is the module's own."""

    def __init__(self, model: nn.Module) -> None:
        self._model = model
        self._compiled = _compiled_forward(model)
        self.graphed = False

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return (self._compiled if self.graphed else self._model)(*args, **kwargs)

    def __getattr__(self, name: str) -> Any:   # only called for names this object lacks
        if name in ("_model", "_compiled"):
            raise AttributeError(name)
        return getattr(self._model, name)


class RingEngine(PaddedEngine):
    """Continuous batching with CUDA-graph decode steps (module doc). ``slots`` / ``cuda_graphs`` =
    ``SpeedConfig.ring_slots`` / ``.cuda_graphs``."""

    def __init__(self, adapter: ModelAdapter, *, slots: int | Literal["auto"] = "auto",
                 cuda_graphs: bool | Literal["auto"] = "auto", served: Mapping[str, str] | None = None) -> None:
        if adapter.engine != "ring":
            raise ValueError(f"{type(adapter).__name__} declares engine {adapter.engine!r}, not 'ring'")
        super().__init__(adapter, slots=slots, served=served)
        self.cuda_graphs = cuda_graphs
        self._graphed: _GraphedModel | None = None

    def _graphs_for(self, state: DecodeState) -> bool:
        if self.cuda_graphs is False:
            return False
        if not state.graphable or not isinstance(getattr(state, "model", None), nn.Module):
            if self.cuda_graphs is True:
                log.warning("%s: decode state is not CUDA-graph capturable (multi-device or MoE): eager decode",
                            self.adapter.spec.name)
            return False
        return True

    def _new_state(self, bucket: Bucket) -> DecodeState:
        state = super()._new_state(bucket)
        self._graphed = None
        if self._graphs_for(state):
            # GqaDecodeState runs its forwards through ``state.model``; scratchpads/cleanup/ifc_F-gen.md #2 asks for a
            # public hook (and static buffer addresses) so this stand-in can go.
            self._graphed = _GraphedModel(state.model)    # type: ignore[attr-defined]
            state.model = self._graphed                   # type: ignore[attr-defined]
        return state

    def _step(self, state: DecodeState, ids: Tensor, active: Tensor) -> Tensor:
        if self._graphed is None:
            return state.step(ids, active)
        self._graphed.graphed = True
        try:
            return state.step(ids, active).clone()   # a graph's output buffer is overwritten by its next replay
        finally:
            self._graphed.graphed = False
