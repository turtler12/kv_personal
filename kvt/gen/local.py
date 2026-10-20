"""Local HF generator: a :class:`~kvt.gen.base.Generator` over one loaded adapter and its engine
(``kvt/engine/ring.py`` when ``adapter.engine == "ring"``, ``kvt/engine/padded.py`` otherwise).

Requests may carry a ``PrefixProvider`` (native / mapped / control document prefix, ``kvt/evals/arms.py``): the
engine builds it once per consecutive run of requests with the same ``prefix.key``, so callers order requests by
document. ``SpeedConfig.ring_slots`` / ``cuda_graphs`` size the engine (``"auto"``: from free memory / capturability);
``loop`` = the globals ``[loop]`` rule that ``stop_loops`` requests end on. Every result carries ``served = {"revision", "gpu", "tf", "torch"}`` (recorded, never keyed).
"""

from __future__ import annotations

from collections.abc import Callable, Iterable

import torch

from kvt.config.schema import BackendId, LoopConfig, ModelSpec, SpeedConfig
from kvt.engine.padded import PaddedEngine
from kvt.engine.ring import RingEngine
from kvt.gen.base import GenRequest, GenResult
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

        self._setup(registry.load(spec, placement, speed=speed), speed, loop, owns=True)

    @classmethod
    def from_adapter(cls, adapter: ModelAdapter, *, speed: SpeedConfig, loop: LoopConfig) -> LocalGenerator:
        """A generator on an ALREADY loaded model (mapped / control arms, stage-2 student rollouts): no second load;
        ``close`` releases the engine state but never the adapter, which stays the caller's."""
        self = cls.__new__(cls)
        self._setup(adapter, speed, loop, owns=False)
        return self

    def _setup(self, adapter: ModelAdapter, speed: SpeedConfig, loop: LoopConfig, *, owns: bool) -> None:
        self.backend = BackendId(kind="hf")
        self.adapter: ModelAdapter | None = adapter
        self._owns = owns
        served = served_hf(adapter)
        if adapter.engine == "ring":
            self.engine: PaddedEngine | None = RingEngine(adapter, loop=loop, slots=speed.ring_slots,
                                                          cuda_graphs=speed.cuda_graphs, served=served)
        else:
            self.engine = PaddedEngine(adapter, loop=loop, slots=speed.ring_slots, served=served)

    def run(self, reqs: Iterable[GenRequest], sink: Callable[[GenResult], None], *, done: frozenset[str]) -> None:
        if self.engine is None:
            raise RuntimeError("generator is closed")
        self.engine.generate(list(reqs), sink, done=done)

    def close(self) -> None:
        owned = self._owns and self.adapter is not None
        self.engine = self.adapter = None
        if owned:
            import gc

            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
