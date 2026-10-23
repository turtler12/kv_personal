"""kvt.models.thinking: the one thinking resolver (DECISIONS #23) per model rule x backend, the prompt-row mapping of
answer sets, and the supervision check. Models / endpoints are stand-ins with exactly the fields the resolver reads;
the last test runs on the real configs when they load."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from kvt.models.thinking import ThinkingUnsupported, check_supervise, prompt_row_thinking, resolve_thinking

QWEN = SimpleNamespace(name="qwen3-8b", thinking="toggle")
GLM = SimpleNamespace(name="glm5.3", thinking="always")
NEVER = SimpleNamespace(name="mistral-128b", thinking="never")
HF = SimpleNamespace(kind="hf", endpoint=None)


def endpoint(model: str, modes: tuple[str, ...], returned: str = "full", name: str = "ep") -> SimpleNamespace:
    return SimpleNamespace(name=name, model=model, thinking_modes=modes, reasoning_returned=returned)


def openrouter(ep: SimpleNamespace) -> SimpleNamespace:
    return SimpleNamespace(kind="openrouter", endpoint=ep)


@pytest.mark.parametrize("backend", [None, HF], ids=["none", "hf"])
def test_local_model_rules(backend: object) -> None:
    for req in (True, False):
        assert resolve_thinking(req, QWEN, backend, None) is req
    assert resolve_thinking(True, GLM, backend, None) is True
    assert resolve_thinking(False, NEVER, backend, None) is False
    assert resolve_thinking(None, GLM, backend, None) is True and resolve_thinking(None, NEVER, backend, None) is False
    with pytest.raises(ThinkingUnsupported, match="always"):   # GLM has no real off mode: refused, never mapped
        resolve_thinking(False, GLM, backend, None)
    with pytest.raises(ThinkingUnsupported, match="never"):
        resolve_thinking(True, NEVER, backend, None)
    with pytest.raises(ThinkingUnsupported, match="toggles"):  # a toggle model has no default
        resolve_thinking(None, QWEN, backend, None)


def test_endpoint_modes() -> None:
    on_only = endpoint("glm5.3", ("on",))
    assert resolve_thinking(True, GLM, openrouter(on_only), None) is True
    assert resolve_thinking(True, GLM, None, on_only) is True          # the endpoint alone
    assert resolve_thinking(True, GLM, openrouter(on_only), on_only) is True
    qwen_on = endpoint("qwen3-8b", ("on",))
    assert resolve_thinking(True, QWEN, openrouter(qwen_on), None) is True
    with pytest.raises(ThinkingUnsupported, match="honours only"):    # the model could, the provider cannot
        resolve_thinking(False, QWEN, openrouter(qwen_on), None)
    with pytest.raises(ValueError, match="stands for"):
        resolve_thinking(True, QWEN, openrouter(on_only), None)
    with pytest.raises(ValueError, match="!="):
        resolve_thinking(True, GLM, openrouter(on_only), endpoint("glm5.3", ("on",), name="other"))
    with pytest.raises(ValueError, match="local backend"):
        resolve_thinking(True, GLM, HF, on_only)


def test_prompt_rows_follow_the_receiver_rule() -> None:
    """Answer sets: toggle keeps per-row flags, always -> every row on (the GLM legacy set), never -> every row off."""
    flags = [True, False, True, False, False]
    assert [prompt_row_thinking(f, QWEN, None, None) for f in flags] == flags
    assert [prompt_row_thinking(f, GLM, openrouter(endpoint("glm5.3", ("on",))), None) for f in flags] == [True] * 5
    assert [prompt_row_thinking(f, NEVER, None, None) for f in flags] == [False] * 5
    with pytest.raises(ThinkingUnsupported):   # a toggle row the endpoint cannot serve
        prompt_row_thinking(False, QWEN, openrouter(endpoint("qwen3-8b", ("on",))), None)


def test_supervise() -> None:
    hides = openrouter(endpoint("glm5.3", ("on",), returned="none"))
    summary = openrouter(endpoint("qwen3-8b", ("on", "off"), returned="summary"))
    full = openrouter(endpoint("glm5.3", ("on",)))
    for model, backend in ((GLM, hides), (QWEN, summary), (NEVER, None), (QWEN, None)):
        check_supervise("answer", model, backend, None)                       # always allowed
    check_supervise("think", GLM, full, None)
    check_supervise("both", QWEN, None, None)
    check_supervise("both", NEVER, None, None)                                # == answer on a never model
    with pytest.raises(ThinkingUnsupported, match="returns 'none'"):         # an endpoint that hides reasoning
        check_supervise("think", GLM, hides, None)
    with pytest.raises(ThinkingUnsupported, match="returns 'summary'"):
        check_supervise("both", QWEN, summary, None)
    with pytest.raises(ThinkingUnsupported, match="never thinks"):
        check_supervise("think", NEVER, None, None)
    with pytest.raises(ValueError):
        check_supervise("all", QWEN, None, None)  # type: ignore[arg-type]


def test_real_configs() -> None:
    """The pinned model TOMLs and OpenRouter endpoints (skips while they do not load / lack the DECISIONS #23
    endpoint fields)."""
    from kvt.config.schema import BackendId

    try:
        from kvt.config.load import load_endpoints
        from kvt.models import registry

        models = registry.model_specs()
        endpoints = load_endpoints()
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"configs do not load: {type(exc).__name__}: {exc}")
    eps = [e for e in endpoints.values() if e.model in models and not e.legacy]
    if not eps or not hasattr(eps[0], "thinking_modes"):
        pytest.skip("no generating endpoint with thinking_modes")
    assert resolve_thinking(True, models["qwen3-8b"], None, None) is True
    for ep in eps:
        model = models[ep.model]
        for mode in ep.thinking_modes:
            want = mode == "on"
            if want in {"toggle": {True, False}, "always": {True}, "never": {False}}[model.thinking]:
                assert resolve_thinking(want, model, BackendId(kind="openrouter", endpoint=ep), None) is want
