from __future__ import annotations

import types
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
    assert (subject.SOURCE_LAYERS, subject.TARGET_LAYERS, subject.KV_HEADS, subject.HEAD_DIM) == (80, 32, 8, 128)
    with pytest.raises(FrozenInstanceError):
        subject.SOURCE_CHECKPOINT.revision = "moving"  # type: ignore[misc]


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
