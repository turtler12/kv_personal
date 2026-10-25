"""Thinking modes: the one resolver of whether a turn runs with thinking on or off.

A mode must be supported by both the model (``ModelSpec.thinking``: ``toggle`` / ``always`` / ``never``) and the
backend (local HF: whatever the model supports; OpenRouter: ``thinking_modes`` and ``reasoning_returned``); checked at
``kvt run --plan``, never assumed. All consumers resolve through this module.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from kvt.config.schema import BackendId, ModelSpec, OpenRouterEndpoint

__all__ = ["ThinkingUnsupported", "check_supervise", "prompt_row_thinking", "resolve_thinking"]

_MODEL_MODES: dict[str, frozenset[bool]] = {"toggle": frozenset({True, False}), "always": frozenset({True}),
                                            "never": frozenset({False})}


class ThinkingUnsupported(ValueError):
    """A requested thinking mode (or a supervision mode that needs reasoning) the model or backend cannot serve."""


def _endpoints(backend: BackendId | None, endpoint: OpenRouterEndpoint | None) -> tuple[OpenRouterEndpoint, ...]:
    """The OpenRouter endpoints in play (() = local HF); a legacy multi-provider backend contributes all it mixes."""
    if backend is not None and backend.kind == "hf":
        if endpoint is not None:
            raise ValueError(f"local backend with an OpenRouter endpoint {endpoint.name!r}")
        return ()
    if backend is not None and backend.kind == "legacy":
        if endpoint is not None and endpoint not in backend.endpoints:
            raise ValueError(f"endpoint {endpoint.name!r} is not in legacy backend {backend.spec_str()!r}")
        return tuple(backend.endpoints)
    via_backend = None if backend is None else backend.endpoint
    if endpoint is not None and via_backend is not None and endpoint != via_backend:
        raise ValueError(f"backend endpoint {via_backend.name!r} != endpoint {endpoint.name!r}")
    ep = endpoint if endpoint is not None else via_backend
    return () if ep is None else (ep,)


def _mode(on: bool) -> Literal["on", "off"]:
    return "on" if on else "off"


def resolve_thinking(requested: bool | None, model: ModelSpec, backend: BackendId | None,
                     endpoint: OpenRouterEndpoint | None) -> bool:
    """The thinking mode that will run, or :class:`ThinkingUnsupported`. ``requested`` True/False is required;
    None = the model's only mode (a ``toggle`` model refuses None)."""
    rule = model.thinking
    if rule not in _MODEL_MODES:
        raise ValueError(f"{model.name}: unknown thinking rule {rule!r}")
    if requested is None:
        if rule == "toggle":
            raise ThinkingUnsupported(f"{model.name} toggles thinking: the caller must request on or off")
        want = rule == "always"
    else:
        want = bool(requested)
    if want not in _MODEL_MODES[rule]:
        raise ThinkingUnsupported(f"thinking {_mode(want)} requested, but {model.name} is thinking={rule!r}")
    for ep in _endpoints(backend, endpoint):
        if ep.model is not None and ep.model != model.name:
            raise ValueError(f"endpoint {ep.name!r} stands for {ep.model!r}, not {model.name!r}")
        if _mode(want) not in ep.thinking_modes:
            raise ThinkingUnsupported(f"thinking {_mode(want)} requested, but endpoint {ep.name!r} honours only "
                                      f"{tuple(ep.thinking_modes)}")
    return want


def prompt_row_thinking(row_thinking: bool, model: ModelSpec, backend: BackendId | None,
                        endpoint: OpenRouterEndpoint | None) -> bool:
    """A prompt-set row's flag mapped through the receiver's rule (``toggle`` keeps it, ``always`` on, ``never``
    off), then checked by :func:`resolve_thinking`."""
    requested = bool(row_thinking) if model.thinking == "toggle" else None
    return resolve_thinking(requested, model, backend, endpoint)


def check_supervise(supervise: Literal["think", "answer", "both"], model: ModelSpec, backend: BackendId | None,
                    endpoint: OpenRouterEndpoint | None) -> None:
    """Refuse a stage-2 ``supervise`` mode the data cannot carry: ``think`` / ``both`` need the full reasoning text
    from the endpoint; ``think`` is refused on a ``never`` model (where ``both`` == ``answer``)."""
    if supervise not in ("think", "answer", "both"):
        raise ValueError(f"unknown supervise mode {supervise!r}")
    if supervise == "answer":
        return
    if supervise == "think" and model.thinking == "never":
        raise ThinkingUnsupported(f"supervise='think' on {model.name}, which never thinks")
    if model.thinking == "never":
        return
    for ep in _endpoints(backend, endpoint):
        if ep.reasoning_returned != "full":
            raise ThinkingUnsupported(f"supervise={supervise!r} needs the full reasoning text, but endpoint "
                                      f"{ep.name!r} returns {ep.reasoning_returned!r}")
