from __future__ import annotations

import types
import json
from dataclasses import FrozenInstanceError

import pytest
import torch

from router.research.real_kv_transfer import ultravox_transfer as subject


class FakeTokenizer:
    bos_token_id = 1
    eos_token_id = 2
    pad_token_id = 0
    unk_token_id = 3

    def __init__(self, vocab: dict[str, int] | None = None) -> None:
        self.vocab = vocab or {"a": 4}

    def get_vocab(self) -> dict[str, int]:
        return self.vocab


class FakeModel:
    def __init__(self, layers: int, *, nested: bool = False) -> None:
        decoder = types.SimpleNamespace(
            num_hidden_layers=layers, num_key_value_heads=8, head_dim=128
        )
        self.config = types.SimpleNamespace(text_config=decoder) if nested else decoder
        self.device = "cpu"
        self.calls: list[dict[str, object]] = []
        self.destinations: list[str] = []

    def to(self, device: str) -> FakeModel:
        self.destinations.append(device)
        return self

    def eval(self) -> FakeModel:
        return self

    def __call__(self, **kwargs: object) -> object:
        self.calls.append(kwargs)
        return types.SimpleNamespace(
            logits=torch.tensor([[[0.0, 1.0, 3.0]]]),
            past_key_values=kwargs.get("past_key_values", FakeDynamicCache(((torch.zeros(1, 8, 3, 128), torch.zeros(1, 8, 3, 128)),))),
        )


class FakeDynamicCache:
    def __init__(self, layers: tuple[tuple[object, object], ...]) -> None:
        self.layers = layers

    @classmethod
    def from_legacy_cache(cls, layers: tuple[tuple[object, object], ...]) -> FakeDynamicCache:
        return cls(layers)

    def to_legacy_cache(self) -> tuple[tuple[object, object], ...]:
        return self.layers


class FakeBatch(dict[str, object]):
    def __init__(self) -> None:
        super().__init__(input_ids=torch.tensor([[5, 6, 7]]), audio_values=torch.tensor([1.0]))
        self.moved_to: object | None = None

    def to(self, device: object) -> FakeBatch:
        self.moved_to = device
        return self


class FakeProcessor:
    def __init__(self, tokenizer: FakeTokenizer | None = None) -> None:
        self.tokenizer = tokenizer or FakeTokenizer()
        self.calls: list[dict[str, object]] = []

    def __call__(self, **kwargs: object) -> FakeBatch:
        self.calls.append(kwargs)
        return FakeBatch()


def test_checkpoint_constants_are_frozen_and_architecture_is_explicit() -> None:
    assert subject.SOURCE_CHECKPOINT.model_id == "fixie-ai/ultravox-v0_5-llama-3_3-70b"
    assert subject.SOURCE_CHECKPOINT.revision == "adbc4202680235e7d9b7666a5a6de3e666c36eec"
    assert subject.TARGET_CHECKPOINT == subject.Checkpoint(
        "fixie-ai/ultravox-v0_5-llama-3_1-8b",
        "94aa77f70ca548e669ea61f737e159b2fddbb7f7",
    )
    assert (subject.SOURCE_LAYERS, subject.TARGET_LAYERS, subject.KV_HEADS, subject.HEAD_DIM) == (80, 32, 8, 128)
    with pytest.raises(FrozenInstanceError):
        subject.SOURCE_CHECKPOINT.revision = "moving"  # type: ignore[misc]


def test_materialize_patched_wrapper_does_not_mutate_snapshot(tmp_path: object) -> None:
    root = tmp_path  # pytest's fake filesystem fixture is sufficient; no model is loaded.
    wrapper = root / "wrapper"  # type: ignore[operator]
    wrapper.mkdir()
    original = {"text_model_id": "remote/backbone", "auto_map": {"AutoModel": "model.X"}}
    (wrapper / "config.json").write_text(json.dumps(original))
    (wrapper / "model.py").write_text("# fake remote code\n")
    backbone = root / "backbone"  # type: ignore[operator]
    backbone.mkdir()

    patched = subject.materialize_patched_wrapper_config(wrapper, backbone, output_dir=root / "patched")  # type: ignore[operator]

    assert json.loads((wrapper / "config.json").read_text()) == original
    patched_config = json.loads((patched / "config.json").read_text())
    assert patched_config["text_model_id"] == str(backbone.resolve())
    assert (patched / "model.py").is_file()


def test_materialize_can_patch_nested_device_map_fail_closed(tmp_path: object) -> None:
    wrapper = tmp_path / "wrapper"  # type: ignore[operator]
    wrapper.mkdir()
    (wrapper / "config.json").write_text('{"text_model_id": "remote"}')
    original_remote_code = "header\n" + subject._ORIGINAL_FROM_PRETRAINED + "footer\n"
    (wrapper / "ultravox_model.py").write_text(original_remote_code)
    backbone = tmp_path / "backbone"  # type: ignore[operator]
    backbone.mkdir()

    patched = subject.materialize_patched_wrapper_config(
        wrapper,
        backbone,
        output_dir=tmp_path / "patched",  # type: ignore[operator]
        patch_nested_device_map=True,
    )

    assert (wrapper / "ultravox_model.py").read_text() == original_remote_code
    patched_source = (patched / "ultravox_model.py").read_text()
    assert "nested_device_map = outer_kwargs.pop" in patched_source
    assert "model.audio_tower.to(first_device)" in patched_source
    assert subject.patch_ultravox_nested_device_map(patched) == patched / "ultravox_model.py"

    invalid = tmp_path / "invalid"  # type: ignore[operator]
    invalid.mkdir()
    (invalid / "ultravox_model.py").write_text("changed upstream")
    with pytest.raises(ValueError, match="did not match exactly"):
        subject.patch_ultravox_nested_device_map(invalid)


def test_materialize_can_patch_nested_quantization_fail_closed(tmp_path: object) -> None:
    wrapper = tmp_path / "wrapper"  # type: ignore[operator]
    wrapper.mkdir()
    (wrapper / "config.json").write_text('{"text_model_id": "remote"}')
    original_remote_code = "header\n" + subject._ORIGINAL_FROM_PRETRAINED + "footer\n"
    (wrapper / "ultravox_model.py").write_text(original_remote_code)
    backbone = tmp_path / "backbone"  # type: ignore[operator]
    backbone.mkdir()

    patched = subject.materialize_patched_wrapper_config(
        wrapper,
        backbone,
        output_dir=tmp_path / "patched",  # type: ignore[operator]
        patch_nested_quantization=True,
    )

    assert (wrapper / "ultravox_model.py").read_text() == original_remote_code
    patched_source = (patched / "ultravox_model.py").read_text()
    assert 'outer_kwargs.pop("quantization_config", None)' in patched_source
    assert 'FROM_PRETRAINED_KWARGS["quantization_config"]' in patched_source
    assert subject.patch_ultravox_nested_quantization(patched) == patched / "ultravox_model.py"

    invalid = tmp_path / "invalid-quantization"  # type: ignore[operator]
    invalid.mkdir()
    (invalid / "ultravox_model.py").write_text("changed upstream")
    with pytest.raises(ValueError, match="did not match exactly"):
        subject.patch_ultravox_nested_quantization(invalid)


def test_load_ultravox_checkpoint_is_single_pinned_fake_load(tmp_path: object) -> None:
    root = tmp_path
    wrapper = root / "downloaded"  # type: ignore[operator]
    wrapper.mkdir()
    (wrapper / "config.json").write_text('{"text_model_id": "remote"}')
    backbone = root / "backbone"  # type: ignore[operator]
    backbone.mkdir()
    download_calls: list[dict[str, object]] = []
    model_calls: list[tuple[str, dict[str, object]]] = []
    processor_calls: list[tuple[str, dict[str, object]]] = []

    class AutoModel:
        @staticmethod
        def from_pretrained(path: str, **kwargs: object) -> FakeModel:
            model_calls.append((path, kwargs))
            return FakeModel(80, nested=True)

    class AutoProcessor:
        @staticmethod
        def from_pretrained(path: str, **kwargs: object) -> FakeProcessor:
            processor_calls.append((path, kwargs))
            return FakeProcessor()

    loaded = subject.load_ultravox_checkpoint(
        "source",
        subject.SOURCE_CHECKPOINT,
        subject.SOURCE_CHECKPOINT.model_id,
        backbone_path=backbone,
        device_map="auto",
        max_memory={0: "40GiB"},
        attn_implementation="sdpa",
        local_files_only=True,
        low_cpu_mem_usage=True,
        model_auto_class=AutoModel,
        processor_auto_class=AutoProcessor,
        snapshot_download=lambda **kwargs: download_calls.append(kwargs) or str(wrapper),
    )

    assert loaded.role == "source"
    assert download_calls == [{"repo_id": subject.SOURCE_CHECKPOINT.model_id, "revision": subject.SOURCE_CHECKPOINT.revision}]
    assert len(model_calls) == len(processor_calls) == 1
    assert model_calls[0][1]["device_map"] == "auto"
    assert model_calls[0][1]["max_memory"] == {0: "40GiB"}
    assert model_calls[0][1]["attn_implementation"] == "sdpa"
    assert model_calls[0][1]["local_files_only"] is True
    assert model_calls[0][1]["low_cpu_mem_usage"] is True
    assert processor_calls[0][1]["local_files_only"] is True
    assert json.loads((loaded.patched_wrapper_path / "config.json").read_text())["text_model_id"] == str(backbone.resolve())


def test_load_ultravox_checkpoint_accepts_already_patched_local_wrapper(tmp_path: object) -> None:
    patched = tmp_path / "patched"  # type: ignore[operator]
    patched.mkdir()
    (patched / "config.json").write_text('{"text_model_id": "/pinned/backbone"}')
    calls: list[str] = []

    class Auto:
        @staticmethod
        def from_pretrained(path: str, **kwargs: object) -> object:
            calls.append(path)
            return FakeModel(32) if "torch_dtype" in kwargs else FakeProcessor()

    loaded = subject.load_ultravox_checkpoint(
        "target", subject.TARGET_CHECKPOINT, patched,
        local_patched_wrapper=patched, backbone_path="/unused",
        model_auto_class=Auto, processor_auto_class=Auto,
    )
    assert loaded.patched_wrapper_path == patched.resolve()
    assert calls == [str(patched.resolve()), str(patched.resolve())]


def test_load_runtime_uses_auto_classes_remote_code_and_nested_config() -> None:
    models = [FakeModel(80, nested=True), FakeModel(32)]
    model_calls: list[tuple[str, dict[str, object]]] = []
    processor_calls: list[tuple[str, dict[str, object]]] = []

    class AutoModel:
        @staticmethod
        def from_pretrained(model_id: str, **kwargs: object) -> FakeModel:
            model_calls.append((model_id, kwargs))
            return models[len(model_calls) - 1]

    class AutoProcessor:
        @staticmethod
        def from_pretrained(model_id: str, **kwargs: object) -> FakeProcessor:
            processor_calls.append((model_id, kwargs))
            return FakeProcessor()

    runtime = subject.load_runtime(
        model_auto_class=AutoModel,
        processor_auto_class=AutoProcessor,
        source_device="cuda:4",
        target_device="cuda:5",
    )

    assert runtime.source_model is models[0]
    assert all(call[1]["trust_remote_code"] is True for call in model_calls + processor_calls)
    assert models[0].destinations == ["cuda:4"]
    assert models[1].destinations == ["cuda:5"]
    assert len(processor_calls) == 2


def test_architecture_and_tokenizer_mismatches_fail_closed() -> None:
    bad = FakeModel(79, nested=True)
    with pytest.raises(ValueError, match="source num_hidden_layers"):
        subject.validate_architectures(bad, FakeModel(32))
    with pytest.raises(ValueError, match="vocabularies differ"):
        subject.assert_tokenizer_identity(FakeTokenizer(), FakeTokenizer({"b": 5}))


def test_processor_driven_audio_prefill_captures_cache() -> None:
    source = FakeModel(80, nested=True)
    processor = FakeProcessor()
    runtime = subject.LoadedRuntime(source, FakeModel(32), processor)

    result = subject.audio_prefill(runtime, audio=[0.1], text="<audio> describe", sampling_rate=16_000)

    assert isinstance(result.cache, FakeDynamicCache)
    assert result.prefix_length == 2
    assert result.cache.to_legacy_cache()[0][0].shape[-2] == 2
    assert result.boundary_token_id.tolist() == [[7]]
    assert processor.calls == [{"audio": [0.1], "text": "<audio> describe", "return_tensors": "pt", "sampling_rate": 16_000}]
    assert source.calls[0]["audio_values"] is not None
    assert source.calls[0]["use_cache"] is True


def test_conversion_reuses_adapter_and_requires_32_layers(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: list[object] = []
    monkeypatch.setattr(subject, "create_dynamic_cache", lambda pairs: captured.append(pairs) or FakeDynamicCache(pairs))
    source_cache = FakeDynamicCache((("source-k", "source-v"),))
    mapped = tuple((f"k{i}", f"v{i}") for i in range(32))

    converted = subject.convert_to_target_cache(source_cache, lambda cache: mapped)

    assert isinstance(converted, FakeDynamicCache)
    assert captured == [mapped]
    with pytest.raises(ValueError, match="32 target layers"):
        subject.convert_to_target_cache(source_cache, lambda cache: mapped[:-1])


def test_conversion_forwards_nested_rotary_adapters(monkeypatch: pytest.MonkeyPatch) -> None:
    from router.research.real_kv_transfer import mapper as mapper_module

    def rotary(*_args: object, **_kwargs: object) -> None:
        return None

    language_model = types.SimpleNamespace(
        model=types.SimpleNamespace(rotary_emb=rotary)
    )
    nested = types.SimpleNamespace(
        language_model=language_model
    )
    adapter = subject.language_model_rotary_adapter(nested)
    assert adapter.model is language_model
    assert callable(adapter.strip_keys)
    assert callable(adapter.apply_keys)

    captured: dict[str, object] = {}
    mapped = tuple((f"k{i}", f"v{i}") for i in range(32))

    def fake_map(cache: object, artifact: object, **kwargs: object) -> object:
        captured.update(kwargs)
        return mapped

    monkeypatch.setattr(mapper_module, "map_source_cache_to_target_cache", fake_map)
    monkeypatch.setattr(subject, "create_dynamic_cache", FakeDynamicCache.from_legacy_cache)
    artifact = object()
    subject.convert_to_target_cache(
        FakeDynamicCache((("k", "v"),)), artifact,
        positions="positions", source_rotary_adapter="source-rope",
        target_rotary_adapter="target-rope",
    )
    assert captured == {
        "positions": "positions", "source_rope": "source-rope", "target_rope": "target-rope"
    }


def test_target_boundary_decode_passes_no_audio_inputs() -> None:
    target = FakeModel(32)
    cache = FakeDynamicCache((("k", "v"),))
    token = torch.tensor([[9]])

    output = subject.target_boundary_decode(target, token, cache, 12)

    assert output.past_key_values is cache
    call = target.calls[0]
    assert set(call) == {"input_ids", "past_key_values", "use_cache", "return_dict", "cache_position", "position_ids"}
    assert call["cache_position"].tolist() == [12]  # type: ignore[union-attr]


def test_greedy_rollout_measures_decode_only_with_synchronization() -> None:
    target = FakeModel(32)
    syncs: list[str] = []
    ticks = iter((10.0, 10.5))

    result = subject.greedy_rollout(
        target,
        torch.tensor([[7]]),
        FakeDynamicCache((("k", "v"),)),
        3,
        max_new_tokens=2,
        clock=lambda: next(ticks),
        synchronize=lambda: syncs.append("sync"),
    )

    assert result.token_ids == (2, 2)
    assert result.decode_seconds == pytest.approx(0.5)
    assert result.decode_tokens_per_second == pytest.approx(4.0)
    assert syncs == ["sync", "sync"]
    assert [call["cache_position"].item() for call in target.calls] == [3, 4]  # type: ignore[union-attr]
