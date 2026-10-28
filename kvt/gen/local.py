"""Local HF generator: a :class:`~kvt.gen.base.Generator` over one loaded adapter and its engine.

Requests sharing a ``prefix.key`` reuse one built prefix, so callers should order requests by document. Every result
carries ``served`` provenance (recorded, never keyed); the ``run`` sink may return follow-up requests.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping

import torch

from kvt.config.schema import BackendId, LoopConfig, ModelSpec, SpeedConfig
from kvt.engine.padded import PaddedEngine, Sink
from kvt.gen.base import GenRequest
from kvt.models.base import ModelAdapter, Placement

__all__ = ["LocalGenerator", "served_hf"]


def served_hf(adapter: ModelAdapter) -> dict[str, str]:
    """Provenance of a local generation: pinned revision, GPU name ("cpu" on CPU), library versions."""
    import transformers

    dev = adapter.input_device
    gpu = torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu"
    return {"revision": adapter.spec.revision, "gpu": gpu, "tf": transformers.__version__, "torch": torch.__version__}


class LocalGenerator:
    """Generator on a local model."""

    backend: BackendId

    def __init__(self, spec: ModelSpec, *, placement: Placement, speed: SpeedConfig, loop: LoopConfig) -> None:
        """Load ``spec`` over ``placement`` and own it (``close`` frees it)."""
        from kvt.models import registry

        self._setup(registry.load(spec, placement, speed=speed), speed, loop)

    @classmethod
    def from_adapter(cls, adapter: ModelAdapter, *, speed: SpeedConfig, loop: LoopConfig,
                     served: Mapping[str, str] | None = None) -> LocalGenerator:
        """A generator on an already loaded model (``served`` = extra row provenance); ``close`` releases the engine
        state but never the caller's adapter."""
        self = cls.__new__(cls)
        self._setup(adapter, speed, loop, served)
        return self

    def _setup(self, adapter: ModelAdapter, speed: SpeedConfig, loop: LoopConfig,
               extra: Mapping[str, str] | None = None) -> None:
        self.backend = BackendId(kind="hf")
        self.adapter: ModelAdapter | None = adapter
        served = {**served_hf(adapter), **(extra or {})}
        self.engine: PaddedEngine | None = PaddedEngine(adapter, loop=loop, slots=speed.ring_slots,
                                                        cuda_graphs=speed.cuda_graphs, served=served)

    def run(self, reqs: Iterable[GenRequest], sink: Sink, *, done: frozenset[str]) -> None:
        """Generate every request (and every follow-up ``sink`` returns) in one engine stream."""
        if self.engine is None:
            raise RuntimeError("generator is closed")
        self.engine.generate(list(reqs), sink, done=done)

    def close(self) -> None:
        """Drop the engine and adapter reference and return the cached KV pool to the device."""
        live = self.engine is not None
        self.engine = self.adapter = None
        if live:
            import gc

            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
