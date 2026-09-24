from types import SimpleNamespace

import pytest

from subprompt_routing.__main__ import load_router


@pytest.mark.parametrize("same_checkpoint", [False, True])
def test_selected_attention_backend_reaches_all_models(monkeypatch, same_checkpoint):
    from subprompt_routing import runtime

    loaded = []

    class FakeBackend:
        def __init__(self, spec, *, attention_implementation, **kwargs):
            self.spec = spec
            self.device = kwargs["device"]
            loaded.append(attention_implementation)

    monkeypatch.setattr(runtime, "Backend", FakeBackend)
    monkeypatch.setattr(runtime, "Transfer", lambda *args: None)
    monkeypatch.setattr(runtime, "synchronize", lambda *args: None)
    source = {"model_id": "source", "revision": "a" * 40}
    target = source if same_checkpoint else {"model_id": "target", "revision": "b" * 40}
    router, _ = load_router(SimpleNamespace(device="cpu"), {
        "source": source, "target": target, "dtype": "float32",
        "transfer": "direct_approximate", "attention_implementation": "eager",
    })

    assert loaded == ["eager"] * (1 if same_checkpoint else 2)
    assert (router.source is router.target) == same_checkpoint
