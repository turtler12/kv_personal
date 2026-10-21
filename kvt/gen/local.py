"""Local HF generator: a :class:`~kvt.gen.base.Generator` over one loaded adapter and its engine
(``kvt/engine/padded.py``).

Requests may carry a ``PrefixProvider`` (native / mapped / control document prefix, ``kvt/evals/arms.py``): the
engine builds it once per run of requests with the same ``prefix.key`` (a paged state keeps it while its pages
last), so callers order requests by document. ``SpeedConfig.ring_slots`` / ``cuda_graphs`` size the engine
(``"auto"``: from free memory / capturability); ``loop`` = the globals ``[loop]`` rule that ``stop_loops`` requests end
on. Every result carries ``served = {"revision", "gpu", "tf", "torch"}`` (recorded, never keyed). The sink of
:meth:`LocalGenerator.run` may return follow-up requests (out-of-budget retries): they join the same stream.
"""

from __future__ import annotations

from collections.abc import Iterable

import torch

from kvt.config.schema import BackendId, LoopConfig, ModelSpec, SpeedConfig
from kvt.engine.padded import PaddedEngine, Sink
from kvt.gen.base import GenRequest
from kvt.models.base import ModelAdapter, Placement

__all__ = ["LocalGenerator", "served_hf"]


def served_hf(adapter: ModelAdapter) -> dict[str, str]:
    """Provenance of a local generation: pinned revision, the first layer device's GPU name ("cpu" on CPU), versions."""
    import transformers

    dev = adapter.input_device
    gpu = torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu"
    return {"revision": adapter.spec.revision, "gpu": gpu, "tf": transformers.__version__, "torch": torch.__version__}


class LocalGenerator:
    """Generator on a local model (module doc)."""

    backend: BackendId

    def __init__(self, spec: ModelSpec, *, placement: Placement, speed: SpeedConfig, loop: LoopConfig) -> None:
        """Load ``spec`` over ``placement`` and own it (``close`` frees it)."""
        from kvt.models import registry

        self._setup(registry.load(spec, placement, speed=speed), speed, loop)

    @classmethod
    def from_adapter(cls, adapter: ModelAdapter, *, speed: SpeedConfig, loop: LoopConfig) -> LocalGenerator:
        """A generator on an ALREADY loaded model (mapped / control arms, stage-2 student rollouts): no second load;
        ``close`` releases the engine state but never the adapter, which stays the caller's."""
        self = cls.__new__(cls)
        self._setup(adapter, speed, loop)
        return self

    def _setup(self, adapter: ModelAdapter, speed: SpeedConfig, loop: LoopConfig) -> None:
        self.backend = BackendId(kind="hf")
        self.adapter: ModelAdapter | None = adapter
        served = served_hf(adapter)
        self.engine: PaddedEngine | None = PaddedEngine(adapter, loop=loop, slots=speed.ring_slots,
                                                        cuda_graphs=speed.cuda_graphs, served=served)

    def run(self, reqs: Iterable[GenRequest], sink: Sink, *, done: frozenset[str]) -> None:
        """Generate every request (and every follow-up ``sink`` returns) in one engine stream."""
        if self.engine is None:
            raise RuntimeError("generator is closed")
        self.engine.generate(list(reqs), sink, done=done)

    def close(self) -> None:
        """Drop the engine and this generator's reference to the adapter, and return the cached KV pool to the device
        (another process on the GPU can then use it)."""
        live = self.engine is not None
        self.engine = self.adapter = None
        if live:
            import gc

            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
