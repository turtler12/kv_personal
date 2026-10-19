"""Local HF generator over ``kvt/engine`` (ring for GQA single device, padded otherwise), with optional
PrefixProvider prefixes (native / mapped / control document prefix). Owner: agent F (phase 2). STUB."""

from __future__ import annotations

from collections.abc import Callable, Iterable

from kvt.config.schema import BackendId, ModelSpec, SpeedConfig
from kvt.gen.base import GenRequest, GenResult
from kvt.models.base import Placement

_OWNER = "agent F: kvt/gen/local.py"


class LocalGenerator:
    backend: BackendId

    def __init__(self, spec: ModelSpec, *, placement: Placement, speed: SpeedConfig) -> None:
        raise NotImplementedError(_OWNER)

    def run(self, reqs: Iterable[GenRequest], sink: Callable[[GenResult], None], *, done: frozenset[str]) -> None:
        raise NotImplementedError(_OWNER)

    def close(self) -> None:
        raise NotImplementedError(_OWNER)
