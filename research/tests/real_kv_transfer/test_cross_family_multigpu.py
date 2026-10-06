# pyright: reportMissingImports=false
"""CPU integration coverage for the cross-family multi-GPU runtime."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from transformers import (  # noqa: E402
    LlamaConfig,
    LlamaForCausalLM,
    Qwen2Config,
    Qwen2ForCausalLM,
    Qwen3Config,
    Qwen3ForCausalLM,
)

from research.router.research.real_kv_transfer.cross_family_multigpu import (  # noqa: E402
    CrossFamilyMultiGpuRuntime,
    _capture_content_to_device,
    _content_layer,
    _reject_offload,
    _validate_target_cache_layout,
    build_cache_from_content,
)
from research.router.research.real_kv_transfer import (  # noqa: E402
    cross_family_multigpu,
)
from research.router.research.real_kv_transfer.cross_family_prefill import (  # noqa: E402
    pairs,
)
from research.router.research.real_kv_transfer.cross_family_alignment import (  # noqa: E402
    token_overlap_weights,
)
from research.router.research.real_kv_transfer.cross_family_alignment_fast import (  # noqa: E402
    token_overlap_plan,
)


class _SpanTokenizer:
    def __init__(self, width: int) -> None:
        self.width = width

    def __call__(
        self,
        text: str,
        *,
        add_special_tokens: bool,
        return_offsets_mapping: bool,
    ) -> dict[str, object]:
        assert not add_special_tokens
        assert return_offsets_mapping
        offsets = [
            (start, min(len(text), start + self.width))
            for start in range(0, len(text), self.width)
        ]
        return {
            "input_ids": [3 + index for index in range(len(offsets))],
            "offset_mapping": offsets,
        }

    def encode(self, text: str, *, add_special_tokens: bool) -> list[int]:
        assert not add_special_tokens
        return [
            3 + index
            for index, _ in enumerate(range(0, len(text), self.width))
        ]


def _tiny_llama() -> LlamaForCausalLM:
    return LlamaForCausalLM(
        LlamaConfig(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=1,
            head_dim=8,
            max_position_embeddings=64,
            bos_token_id=1,
            eos_token_id=2,
            pad_token_id=0,
        )
    ).eval()


def _tiny_qwen() -> Qwen3ForCausalLM:
    return Qwen3ForCausalLM(
        Qwen3Config(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=3,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            max_position_embeddings=64,
            rope_theta=1_000_000.0,
            bos_token_id=1,
            eos_token_id=2,
            pad_token_id=0,
        )
    ).eval()


def _tiny_qwen2(**overrides: object) -> Qwen2ForCausalLM:
    config = {
        "vocab_size": 64,
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_hidden_layers": 3,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "max_position_embeddings": 64,
        "rope_theta": 1_000_000.0,
        "bos_token_id": 1,
        "eos_token_id": 2,
        "pad_token_id": 0,
    }
    config.update(overrides)
    return Qwen2ForCausalLM(Qwen2Config(**config)).eval()


def _runtime() -> CrossFamilyMultiGpuRuntime:
    return CrossFamilyMultiGpuRuntime(
        _tiny_llama(),
        _tiny_qwen(),
        _SpanTokenizer(2),
        _SpanTokenizer(3),
        source_device="cpu",
        mapper_device="cpu",
        rank=4,
    )


def test_source_alignment_target_capture_and_optional_stage_timing() -> None:
    torch.manual_seed(101)
    runtime = _runtime()

    capture = runtime.capture_source("abcdef", instrument=False)
    assert capture.features.shape == (2, 2, 16)
    assert capture.source_tokens == 3
    assert capture.target_tokens == 2
    assert capture.stage_ms is None

    instrumented = runtime.capture_source("abcdef", instrument=True)
    assert set(instrumented.stage_ms or {}) == {
        "tokenize_alignment",
        "source_prefill",
        "inverse_rope_pool",
        "source_to_mapper",
    }
    assert all(value >= 0 for value in (instrumented.stage_ms or {}).values())

    target_content = runtime.capture_target("abcdef")
    assert target_content.shape == (3, 2, 32)
    assert runtime.target_input_device == torch.device("cpu")
    assert all(not parameter.requires_grad for parameter in runtime.source.parameters())
    assert all(not parameter.requires_grad for parameter in runtime.target.parameters())


def test_sparse_interval_construction_materializes_exact_dense_overlap_weights() -> None:
    source = [(0, 2), (2, 4), (4, 6)]
    target = [(0, 3), (3, 6)]
    expected = torch.tensor(
        token_overlap_weights(source, target, text_length=6), dtype=torch.float32
    )
    actual = token_overlap_plan(source, target, text_length=6).to_dense()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_sharded_cache_constructor_round_trips_each_models_rotary_content() -> None:
    torch.manual_seed(103)
    runtime = _runtime()
    expected = runtime.capture_target("abcdef")
    cache = build_cache_from_content(expected, runtime.target)
    recovered = torch.stack(
        [
            _content_layer(key, value, runtime.target)
            for key, value in pairs(cache)
        ]
    )
    torch.testing.assert_close(recovered, expected, rtol=1e-5, atol=3e-7)


def test_qwen2_full_attention_cache_is_supported_and_round_trips() -> None:
    torch.manual_seed(104)
    target = _tiny_qwen2()
    runtime = CrossFamilyMultiGpuRuntime(
        _tiny_llama(),
        target,
        _SpanTokenizer(2),
        _SpanTokenizer(3),
        source_device="cpu",
        mapper_device="cpu",
        rank=4,
    )
    expected = runtime.capture_target("abcdef")
    recovered = _capture_content_to_device(
        build_cache_from_content(expected, target), target, torch.device("cpu")
    )
    torch.testing.assert_close(recovered, expected, rtol=1e-5, atol=3e-7)


def test_qwen2_sliding_window_cache_layout_is_rejected() -> None:
    target = _tiny_qwen2(use_sliding_window=True, max_window_layers=1)
    with pytest.raises(ValueError, match="sliding-window"):
        _validate_target_cache_layout(target)


def test_qwen2_hybrid_cache_layout_is_rejected() -> None:
    target = _tiny_qwen2(
        layer_types=["full_attention", "sliding_attention", "full_attention"]
    )
    with pytest.raises(ValueError, match="hybrid attention"):
        _validate_target_cache_layout(target)


def test_qwen2_partial_rotary_cache_layout_is_rejected() -> None:
    target = _tiny_qwen2()
    target.config.partial_rotary_factor = 0.5
    with pytest.raises(ValueError, match="partial rotary"):
        _validate_target_cache_layout(target)


def test_rotary_is_evaluated_once_per_device_and_length_within_each_operation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch.manual_seed(105)
    target = _tiny_qwen()
    prediction = torch.randn(3, 4, 32)
    original = cross_family_multigpu._rotary_cos_sin
    calls: list[tuple[Any, int]] = []

    def counted(model, length, *, output_device):
        calls.append((output_device, length))
        return original(model, length, output_device=output_device)

    monkeypatch.setattr(cross_family_multigpu, "_rotary_cos_sin", counted)
    cache = build_cache_from_content(prediction, target)
    assert calls == [(torch.device("cpu"), 4)]

    calls.clear()
    recovered = _capture_content_to_device(cache, target, torch.device("cpu"))
    assert calls == [(torch.device("cpu"), 4)]
    torch.testing.assert_close(recovered, prediction, rtol=1e-5, atol=3e-7)


def test_mapper_gradient_crosses_cache_devices_and_models_remain_frozen() -> None:
    torch.manual_seed(107)
    runtime = _runtime()
    capture = runtime.capture_source("abcdef")
    cache = runtime.build_cache(capture.features)
    output = runtime.target(
        input_ids=runtime.target_ids("x"), past_key_values=cache, use_cache=True
    )
    output.logits.square().mean().backward()

    assert runtime.mapper.weight.grad is not None
    assert runtime.mapper.weight.grad.abs().max().item() > 0
    assert runtime.mapper.up.grad is not None
    assert runtime.mapper.up.grad.abs().max().item() > 0
    assert all(parameter.grad is None for parameter in runtime.source.parameters())
    assert all(parameter.grad is None for parameter in runtime.target.parameters())


def test_zero_control_is_applied_before_mapper_and_preserves_mapper_bias() -> None:
    torch.manual_seed(109)
    runtime = _runtime()
    capture = runtime.capture_source("abcdef")
    with torch.no_grad():
        runtime.mapper.weight.fill_(0.25)
        runtime.mapper.bias.fill_(2.0)

    zero_prediction = runtime.predict_content(capture.features, source_zero=True)
    direct_zero_prediction = runtime.mapper(torch.zeros_like(capture.features))
    nonzero_prediction = runtime.predict_content(capture.features)

    torch.testing.assert_close(zero_prediction, direct_zero_prediction)
    assert zero_prediction.abs().min().item() > 0
    assert not torch.equal(zero_prediction, nonzero_prediction)


def test_offloaded_receiver_is_rejected_for_timing() -> None:
    with pytest.raises(ValueError, match="CPU/disk offload"):
        _reject_offload(
            SimpleNamespace(
                hf_device_map={"model.layers.0": 0, "model.layers.1": "cpu"}
            ),
            "receiver",
        )
    with pytest.raises(ValueError, match="CPU/disk offload"):
        _reject_offload(
            SimpleNamespace(hf_device_map={"model.layers.0": "disk"}),
            "receiver",
        )


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.device_count() < 2,
    reason="requires two CUDA devices",
)
def test_cache_layers_follow_receiver_layer_sharding_on_two_gpus() -> None:
    torch.manual_seed(113)
    target = _tiny_qwen()
    target.model.layers[0].to("cuda:0")
    target.model.layers[1].to("cuda:1")
    target.model.layers[2].to("cuda:1")
    target.model.rotary_emb.to("cuda:0")
    target.hf_device_map = {
        "model.embed_tokens": 0,
        "model.layers.0": 0,
        "model.layers.1": 1,
        "model.layers.2": 1,
    }
    prediction = torch.randn(3, 4, 32, device="cuda:0", requires_grad=True)
    cache = build_cache_from_content(prediction, target)
    devices = [key.device for key, _ in pairs(cache)]
    assert devices == [torch.device("cuda:0"), torch.device("cuda:1"), torch.device("cuda:1")]
    total = torch.stack(
        [
            (key.float().sum() + value.float().sum()).to("cuda:0")
            for key, value in pairs(cache)
        ]
    ).sum()
    total.backward()
    assert prediction.grad is not None
    assert torch.isfinite(prediction.grad).all()

    # Target capture must strip RoPE on each layer's cache device before the
    # heterogeneous tensors can be stacked on the mapper device.
    content = _capture_content_to_device(cache, target, torch.device("cuda:0"))
    assert content.device == torch.device("cuda:0")
    assert content.shape == prediction.shape
