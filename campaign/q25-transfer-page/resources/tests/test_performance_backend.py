from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace

MODULE = Path(__file__).resolve().parents[1] / "performance_backend.py"
SPEC = importlib.util.spec_from_file_location("q25_transfer_performance_backend", MODULE)
assert SPEC and SPEC.loader
backend = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(backend)


class Tokenizer:
    vocab_size = 64
    all_special_ids = [0, 1, 63]


class Model:
    def __init__(self, limit=4096):
        self.config = SimpleNamespace(
            max_position_embeddings=limit,
            num_hidden_layers=4,
            num_key_value_heads=2,
            num_attention_heads=4,
            hidden_size=32,
            head_dim=8,
        )


def test_deterministic_tokens_are_exact_and_non_special():
    first = backend.deterministic_token_ids(Tokenizer(), 131072, 17)
    second = backend.deterministic_token_ids(Tokenizer(), 131072, 17)
    assert first == second
    assert len(first) == 131072
    assert not ({0, 1, 63} & set(first))
    assert first != backend.deterministic_token_ids(Tokenizer(), 131072, 18)


def fake_backend(limit=4096):
    models = {name: Model(limit) for name in backend.MODEL_NAMES}
    resources = {
        "models": models,
        "tokenizers": {name: Tokenizer() for name in backend.MODEL_NAMES},
        "mapper": object(), "source_rope": object(), "target_rope": object(),
        "mapper_path": "/mapper.pt", "mapper_digest": "abc",
    }
    value = backend.PerformanceBackend(resources)
    value._free_cuda_bytes = lambda arm: {}
    return value


def test_feasibility_checks_anchor_and_model_limit():
    value = fake_backend(limit=2048)
    config = SimpleNamespace(decode_tokens=32)
    transfer = SimpleNamespace(name="transfer", kind="transfer", model="q25-72B", source_model="q25-3B")
    native = SimpleNamespace(name="native", kind="native", model="q25-7B", source_model=None)
    assert value.feasibility(transfer, 128, config)[0] is False
    feasible, reason = value.feasibility(native, 2048, config)
    assert feasible is False
    assert "context limit" in reason
    assert value.feasibility(native, 1024, config) == (True, None)


def test_feasibility_reports_estimated_oom():
    value = fake_backend(limit=100000)
    value._free_cuda_bytes = lambda arm: {"cuda:0": 100}
    arm = SimpleNamespace(name="native", kind="native", model="q25-7B", source_model=None)
    feasible, reason = value.feasibility(arm, 1024, SimpleNamespace(decode_tokens=32))
    assert feasible is False
    assert "exceeds CUDA headroom" in reason


def test_measure_is_one_run_and_prepare_is_reused(monkeypatch):
    value = fake_backend()
    arm = SimpleNamespace(name="native", kind="native", model="q25-7B", source_model=None)
    config = SimpleNamespace(seed=17, decode_tokens=32)
    calls = []
    monkeypatch.setattr(value, "prepare", lambda a, c, cfg: setattr(value, "_prepared", (a.name, c, cfg.seed, cfg.decode_tokens)))
    monkeypatch.setattr(value, "_run", lambda a, cfg, record: calls.append(record) or {"decode_tokens": 32})
    assert value.measure(arm, 1024, config) == {"decode_tokens": 32}
    assert value.measure(arm, 1024, config) == {"decode_tokens": 32}
    assert calls == [True, True]


def test_prepare_runs_configured_warmups(monkeypatch):
    class FakeCuda:
        @staticmethod
        def empty_cache(): pass

    class FakeTorch:
        long = "long"
        cuda = FakeCuda()

        @staticmethod
        def tensor(value, **kwargs): return value

    import sys
    value = fake_backend()
    arm = SimpleNamespace(name="native", kind="native", model="q25-7B", source_model=None)
    config = SimpleNamespace(seed=17, decode_tokens=32, warmups=3)
    calls = []
    monkeypatch.setitem(sys.modules, "torch", FakeTorch())
    monkeypatch.setattr(backend.gc, "collect", lambda: None)
    monkeypatch.setattr(value, "_run", lambda a, cfg, record: calls.append(record) or {})
    value.prepare(arm, 256, config)
    assert calls == [False, False, False]


def test_device_defaults_and_shard_are_loader_owned(monkeypatch):
    monkeypatch.delenv("Q25_TRANSFER_DEVICE", raising=False)
    monkeypatch.delenv("Q25_TRANSFER_SOURCE_DEVICE", raising=False)
    monkeypatch.delenv("Q25_TRANSFER_TARGET_DEVICE", raising=False)
    monkeypatch.setenv("KVT_SHARD", "q25-72B=cuda:1,2,3")
    assert backend._device("source") == "cuda:0"
    assert backend._device("target") == "cuda:1"
    assert backend.os.environ["KVT_SHARD"] == "q25-72B=cuda:1,2,3"
