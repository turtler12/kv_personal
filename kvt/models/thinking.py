"""Thinking modes: the ONE resolver of whether a turn runs with thinking on or off (DECISIONS #23).

A mode must be supported by BOTH the model and the backend, and is checked at ``kvt run --plan``, never assumed:

* model: ``ModelSpec.thinking`` -- ``toggle`` (Qwen3: on and off), ``always`` (GLM: no real off mode; the old
  ``<think></think>`` off form was a declared deviation and is not used silently), ``never`` (ERNIE, Ministral-3B,
  Mistral-Medium in its ``reasoning_effort = "none"`` markup);
* backend: local HF runs whatever the model supports; an OpenRouter endpoint honours only its
  ``OpenRouterEndpoint.thinking_modes`` (subset of ``on`` / ``off``) and returns the reasoning text per
  ``reasoning_returned`` (``full`` / ``summary`` / ``none``); a migrated legacy multi-provider set
  (``BackendId(kind="legacy")``) is checked against EVERY endpoint its rows mix.

Every consumer resolves through this module: eval protocols (:func:`resolve_thinking`: a required mode, refused when
unsupported, so the pair config must substitute or drop the eval), answer sets / prompt sets
(:func:`prompt_row_thinking`: a row's flag mapped through the receiver's rule, so GLM's "every row on" is a recorded
consequence, not a hidden override), traces and controls, and the supervision check (:func:`check_supervise`).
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
    """The OpenRouter endpoints in play (() = local HF): ``endpoint`` or ``backend.endpoint``, both given must agree;
    a legacy multi-provider backend contributes every endpoint it mixes."""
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
    """The thinking mode that will run, or :class:`ThinkingUnsupported`.

    ``requested`` True / False = a REQUIRED mode (an eval's thinking flag): refused when the model's rule
    (``thinking``) or the endpoint's ``thinking_modes`` lack it. None = no requirement: the model's only mode
    (``always`` -> on, ``never`` -> off); a ``toggle`` model has no default and refuses None. ``backend`` None or
    ``hf`` = local generation; otherwise the endpoint (``endpoint``, or ``backend.endpoint``) must also stand for
    ``model``."""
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
    """A prompt-set row's thinking flag mapped through the receiver's rule (answer sets): ``toggle`` keeps the row's
    own flag, ``always`` turns every row on, ``never`` every row off; the backend must serve the result
    (:func:`resolve_thinking`). Answer-set headers record the resolved per-row flags."""
    requested = bool(row_thinking) if model.thinking == "toggle" else None
    return resolve_thinking(requested, model, backend, endpoint)


def check_supervise(supervise: Literal["think", "answer", "both"], model: ModelSpec, backend: BackendId | None,
                    endpoint: OpenRouterEndpoint | None) -> None:
    """Refuse a stage-2 supervision mode (``ContinuationConfig.supervise``) the data cannot carry:

    * ``answer``: always allowed;
    * ``think``: refused on a ``never`` model (no reasoning block) and on an endpoint whose ``reasoning_returned`` is
      not ``full`` (the reasoning tokens are missing or a summary);
    * ``both``: refused on an endpoint that does not return the full reasoning of a thinking model (its turns would
      lack their reasoning block). On a ``never`` model ``both`` is the whole turn, identical to ``answer``, and is
      allowed (the legacy presets' mode for the Mistral / ERNIE pairs)."""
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
