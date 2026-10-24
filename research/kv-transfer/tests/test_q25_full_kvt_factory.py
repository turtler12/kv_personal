import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace


SCRIPT = Path(__file__).parents[3] / "campaign/q25-full-benchmark/kvt_factory.py"
SPEC = importlib.util.spec_from_file_location("q25_full_kvt_factory", SCRIPT)
assert SPEC and SPEC.loader
factory = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = factory
SPEC.loader.exec_module(factory)


class FakeModel:
    pass


class FakeTokenizer:
    pass


def test_kvt_factory_delegates_native_and_transfer_without_gpu(monkeypatch):
    calls = []
    resources = {
        "models": {"q25-3B": FakeModel(), "q25-72B": FakeModel()},
        "tokenizers": {"q25-3B": FakeTokenizer(), "q25-72B": FakeTokenizer()},
        "mapper": object(), "source_rope": object(), "target_rope": object(),
    }
    monkeypatch.setattr(factory, "_resource_factory", lambda: lambda **_: resources)

    def fake_native(model, tokenizer, row, prefixes, role):
        calls.append(("native", model, tokenizer, row.context, row.tail, role))
        return {"correct": True}

    def fake_transfer(source, target, tokenizer, mapper, row, prefixes, **kwargs):
        calls.append(("transfer", source, target, tokenizer, row.context, row.tail, kwargs))
        return {"correct": False}

    monkeypatch.setattr(factory, "_native_result", fake_native)
    monkeypatch.setattr(factory, "_transfer_split_result", fake_transfer)
    arms = [
        SimpleNamespace(name="native-3b", kind="native", model="q25-3B"),
        SimpleNamespace(name="transfer-3b-72b", kind="transfer", model="q25-72B",
                        source_model="q25-3B", transfer_split="ctx", native_sink=1, native_window=128),
    ]
    runners = factory.build_runners(arms=arms, sweep_path="frozen.json", provenance={})
    case = {"id": "x", "prefix": "context", "probe": "question", "source": {"choices": [" A", " B"], "label": 1}}
    assert runners["native-3b"](case) == {"correct": True}
    assert runners["transfer-3b-72b"](case) == {"correct": False}
    assert calls[0][0] == "native"
    assert calls[1][0] == "transfer"
    assert calls[1][-1]["split"] == "ctx"
    assert calls[1][-1]["sink"] == 1
    assert calls[1][-1]["window"] == 128


def test_short_mc_transfer_uses_non_split_bridge(monkeypatch):
    calls = []
    resources = {
        "models": {"q25-3B": FakeModel(), "q25-72B": FakeModel()},
        "tokenizers": {"q25-3B": FakeTokenizer(), "q25-72B": FakeTokenizer()},
        "mapper": object(), "source_rope": object(), "target_rope": object(),
    }
    monkeypatch.setattr(factory, "_resource_factory", lambda: lambda **_: resources)
    monkeypatch.setattr(factory, "_short_transfer", lambda res, arm, row: calls.append(row) or {"correct": True})
    monkeypatch.setattr(factory, "_transfer_split_result", lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError()))
    arm = SimpleNamespace(name="transfer-3b-72b", kind="transfer", model="q25-72B",
                          source_model="q25-3B", transfer_split="ctx", native_sink=1, native_window=128)
    run = factory.build_runners(arms=[arm], sweep_path="frozen.json", provenance={})[arm.name]
    case = {"id": "short", "prefix": "", "probe": "Question", "source": {
        "choices": [" A", " B"], "label": 0, "split": False,
    }}
    assert run(case) == {"correct": True}
    assert calls[0].context is None and calls[0].tail is None and calls[0].prompt == "Question"
