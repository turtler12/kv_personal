from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType, SimpleNamespace
import sys
from typing import Any

import pytest
import torch


class Cache:
    def __init__(self, length: int) -> None:
        self.length = length

    def get_seq_length(self) -> int:
        return self.length


class Model(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(1, dtype=torch.float16))
        self.register_buffer("rotary", torch.ones(1, dtype=torch.float32))
        self.config = SimpleNamespace(model_type="fake")
        self.generation_config = SimpleNamespace(eos_token_id=9)
        self.use_cache_calls: list[bool] = []

    def forward(self, *, input_ids: torch.Tensor, past_key_values: Cache | None = None,
                use_cache: bool, logits_to_keep: int) -> SimpleNamespace:
        self.use_cache_calls.append(use_cache)
        length = input_ids.shape[-1]
        cache_length = 0 if past_key_values is None else past_key_values.get_seq_length()
        logits = torch.arange(length * 11, dtype=torch.float16).reshape(1, length, 11)
        return SimpleNamespace(logits=logits[:, -logits_to_keep:],
                               past_key_values=Cache(cache_length + length))


class Factory:
    model: Model | None = None

    @classmethod
    def from_pretrained(cls, _path: str, **kwargs: object) -> Model:
        assert kwargs["dtype"] == torch.float16
        assert kwargs["attn_implementation"] == "eager"
        assert kwargs["local_files_only"] is True
        cls.model = Model()
        return cls.model


class BadBufferFactory:
    @staticmethod
    def from_pretrained(_path: str, **_kwargs: object) -> Model:
        model = Model()
        original = model.to

        def corrupt_to(*args: Any, **kwargs: Any) -> Model:
            original(*args, **kwargs)
            model.rotary = model.rotary.half()
            return model

        model.to = corrupt_to  # type: ignore[method-assign]
        return model


def _load() -> ModuleType:
    roster = ModuleType("roster_runtime")
    setattr(roster, "NativeRuntime", object)
    setattr(roster, "RosterRuntimeError", RuntimeError)
    setattr(roster, "_verify_model_spec", lambda _spec: None)
    setattr(roster, "canonical_sha256", lambda value: __import__("hashlib").sha256(
        __import__("json").dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest())
    arch = ModuleType("mesh_architectures")
    setattr(arch, "geometry", lambda _model: SimpleNamespace(layers=1, kv_heads=1, head_dim=1))
    setattr(arch, "cache_to_content", lambda cache, _model: torch.ones(1, cache.get_seq_length(), 2))
    rendering = ModuleType("mesh_rendering")
    setattr(rendering, "render_natural", lambda _tokenizer, case, scored_tokens: case["rendered"])
    sys.modules.update({"roster_runtime": roster, "mesh_architectures": arch,
                        "mesh_rendering": rendering})
    path = Path(__file__).with_name("transfer_runtime.py")
    spec = importlib.util.spec_from_file_location("transfer_runtime_tested", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


runtime_module = _load()


def _rendered() -> dict:
    continuation = list(range(65))
    return {"prefix_ids": [7, 8, 9], "continuation_ids": continuation,
            "decoder_seed_id": 0, "target_ids": continuation[1:]}


def _runtime() -> Any:
    model = Model()
    trace = []
    state = SimpleNamespace(torch=torch, model=model, device=torch.device("cpu"), trace=trace,
                            geometry=SimpleNamespace(layers=1, kv_heads=1, head_dim=1),
                            _native_prefix_length=0, _forward_purpose=None)

    def hook(_module: object, _args: tuple[object, ...], kwargs: dict) -> None:
        ids, cache = kwargs["input_ids"], kwargs.get("past_key_values")
        trace.append({"purpose": state._forward_purpose, "input_tokens": ids.shape[-1],
                      "cache_present": cache is not None,
                      "cache_seq_length": 0 if cache is None else cache.get_seq_length(),
                      "prefix_tokens_forwarded": state._native_prefix_length,
                      "used_native_prefix": bool(state._native_prefix_length),
                      "generated_native_prefix": bool(state._native_prefix_length)})
    model.register_forward_pre_hook(hook, with_kwargs=True)
    return state


def test_source_runtime_preserves_fp32_buffer_and_fp16_parameters() -> None:
    transformers = SimpleNamespace(AutoTokenizer=SimpleNamespace(
        from_pretrained=lambda *_args, **_kwargs: object()), AutoModelForCausalLM=Factory)
    manifest = {"models": {"source": {"path": "/bound", "identity": "source@x",
        "model_type": "fake", "artifact_manifest": {"manifest_sha256": "a" * 64}}}}
    runtime = runtime_module.SourceRuntime(torch, transformers, sys.modules["mesh_rendering"],
                                           manifest, "source", "cpu")
    assert runtime.model.weight.dtype == torch.float16
    assert runtime.model.rotary.dtype == torch.float32
    assert runtime.model.training is False
    assert runtime.model.weight.requires_grad is False


def test_source_runtime_rejects_buffer_dtype_conversion() -> None:
    transformers = SimpleNamespace(AutoTokenizer=SimpleNamespace(
        from_pretrained=lambda *_args, **_kwargs: object()), AutoModelForCausalLM=BadBufferFactory)
    manifest = {"models": {"source": {"path": "/bound", "identity": "source@x",
        "model_type": "fake", "artifact_manifest": {"manifest_sha256": "a" * 64}}}}
    with pytest.raises(runtime_module.TransferRuntimeError, match="floating-buffer"):
        runtime_module.SourceRuntime(torch, transformers, sys.modules["mesh_rendering"],
                                     manifest, "source", "cpu")


def test_native_and_cached_continuations_are_exact64_fp32() -> None:
    runtime = _runtime()
    native = runtime_module.continuation_logits(runtime, _rendered(), purpose="native")
    assert native.shape == (1, 64, 11) and native.dtype == torch.float32
    assert runtime.model.use_cache_calls == [False]
    assert runtime.trace[0]["input_tokens"] == 67
    cache = runtime_module.prefix_cache(runtime, _rendered(), "prefix")
    cached = runtime_module.continuation_logits(runtime, _rendered(), cache, "cached")
    assert cached.shape == (1, 64, 11)
    assert runtime.model.use_cache_calls == [False, True, False]
    assert runtime.trace == [{"purpose": "cached", "input_tokens": 64,
        "cache_present": True, "cache_seq_length": 3, "prefix_tokens_forwarded": 0,
        "used_native_prefix": False, "generated_native_prefix": False}]


def test_capture_source_is_detached_and_matches_prefix() -> None:
    runtime = _runtime()
    content = runtime_module.capture_source(runtime, _rendered())
    assert content.shape == (1, 3, 2)
    assert content.requires_grad is False
    assert runtime.trace[0]["purpose"] == "source-prefix-capture"


def test_capture_source_rejects_wrong_content_domain(monkeypatch: pytest.MonkeyPatch) -> None:
    runtime = _runtime()
    monkeypatch.setattr(sys.modules["mesh_architectures"], "cache_to_content",
                        lambda _cache, _model: torch.ones(1, 3, 2, dtype=torch.float16))
    with pytest.raises(runtime_module.TransferRuntimeError, match="content geometry"):
        runtime_module.capture_source(runtime, _rendered())


def test_failure_resets_runtime_flags() -> None:
    runtime = _runtime()
    def fail(**_kwargs: object) -> object:
        raise ValueError("boom")
    runtime.model.forward = fail
    with pytest.raises(ValueError, match="boom"):
        runtime_module.prefix_cache(runtime, _rendered(), "failure")
    assert runtime._native_prefix_length == 0
    assert runtime._forward_purpose is None


@pytest.mark.parametrize("mutation", ["targets", "seed", "cache"])
def test_invalid_geometry_and_cache_rejected(mutation: str) -> None:
    runtime = _runtime()
    rendered = _rendered()
    cache = None
    if mutation == "targets":
        rendered["target_ids"] = rendered["target_ids"][:-1]
    elif mutation == "seed":
        rendered["decoder_seed_id"] = 99
    else:
        cache = Cache(2)
    with pytest.raises(runtime_module.TransferRuntimeError):
        runtime_module.continuation_logits(runtime, rendered, cache)
