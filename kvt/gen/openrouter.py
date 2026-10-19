"""Pinned OpenRouter generator: provider order = [provider], ``allow_fallbacks=false``, quantization checked against
``/endpoints`` before a run, served dated slug pinned from the first row (``ServedDrift`` otherwise), text re-tokenised
with the receiver tokenizer, prompt-token counts recorded (critic #23), raw replies kept under ``_raw/``.
Owner: agent F (phase 2). STUB."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping

from kvt.config.schema import BackendId, ModelSpec, OpenRouterEndpoint, SpeedConfig
from kvt.gen.base import GenRequest, GenResult

_OWNER = "agent F: kvt/gen/openrouter.py"


class ServedDrift(RuntimeError):
    """A row was served by a different dated slug / provider / quantization than the pinned one."""


def probe_endpoint(endpoint: OpenRouterEndpoint) -> Mapping[str, str]:
    """The live endpoint record (provider, quantization, context) for the pin check."""
    raise NotImplementedError(_OWNER)


class OpenRouterGenerator:
    backend: BackendId

    def __init__(self, spec: ModelSpec, endpoint: OpenRouterEndpoint, *, speed: SpeedConfig) -> None:
        raise NotImplementedError(_OWNER)

    def run(self, reqs: Iterable[GenRequest], sink: Callable[[GenResult], None], *, done: frozenset[str]) -> None:
        raise NotImplementedError(_OWNER)

    def close(self) -> None:
        raise NotImplementedError(_OWNER)
