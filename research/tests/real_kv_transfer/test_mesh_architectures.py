# pyright: reportMissingImports=false
"""CPU tests for four-architecture cache/content conversion."""

from __future__ import annotations

from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from transformers import (
    GraniteConfig,
    GraniteForCausalLM,
    LlamaConfig,
    LlamaForCausalLM,
    Olmo2Config,
    Olmo2ForCausalLM,
    Phi3Config,
    Phi3ForCausalLM,
    Qwen3Config,
    Qwen3ForCausalLM,
    StableLmConfig,
    StableLmForCausalLM,
)

from router.research.real_kv_transfer.mesh_architectures import (
    ArchitectureGeometry,
    cache_pairs,
    cache_to_content,
    content_layers_to_cache,
    content_to_cache,
    geometry,
)


def _llama() -> LlamaForCausalLM:
    return LlamaForCausalLM(
        LlamaConfig(
            vocab_size=41,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            max_position_embeddings=64,
            bos_token_id=1,
            eos_token_id=2,
            pad_token_id=0,
        )
    ).eval()


def _granite() -> GraniteForCausalLM:
    return GraniteForCausalLM(
        GraniteConfig(
            vocab_size=41,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=64,
            rope_theta=10_000_000.0,
            bos_token_id=1,
            eos_token_id=2,
            pad_token_id=0,
        )
    ).eval()


def _qwen3() -> Qwen3ForCausalLM:
    return Qwen3ForCausalLM(
        Qwen3Config(
            vocab_size=41,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=3,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            max_position_embeddings=64,
            bos_token_id=1,
            eos_token_id=2,
            pad_token_id=0,
        )
    ).eval()


def _olmo2() -> Olmo2ForCausalLM:
    return Olmo2ForCausalLM(
        Olmo2Config(
            vocab_size=41,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=64,
            rope_theta=500_000.0,
            bos_token_id=1,
            eos_token_id=2,
            pad_token_id=0,
        )
    ).eval()


def _phi3() -> Phi3ForCausalLM:
    return Phi3ForCausalLM(
        Phi3Config(
            vocab_size=41,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=4,
            max_position_embeddings=64,
            original_max_position_embeddings=32,
            rope_scaling={
                "type": "longrope",
                "short_factor": [1.0] * 4,
                "long_factor": [2.0] * 4,
            },
            bos_token_id=1,
            eos_token_id=2,
            pad_token_id=0,
        )
    ).eval()


def _stablelm() -> StableLmForCausalLM:
    return StableLmForCausalLM(
        StableLmConfig(
            vocab_size=41,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=4,
            max_position_embeddings=64,
            partial_rotary_factor=0.25,
            bos_token_id=1,
            eos_token_id=2,
        )
    ).eval()


FACTORIES: tuple[Callable[[], Any], ...] = (
    _granite,
    _llama,
    _olmo2,
    _qwen3,
    _phi3,
    _stablelm,
)


@pytest.mark.parametrize(
    "factory,expected_type,expected_rotary",
    [
        (_granite, "granite", 8),
        (_llama, "llama", 8),
        (_olmo2, "olmo2", 8),
        (_qwen3, "qwen3", 8),
        (_phi3, "phi3", 8),
        (_stablelm, "stablelm", 2),
    ],
)
def test_geometry_covers_supported_architectures(
    factory: Callable[[], Any], expected_type: str, expected_rotary: int
) -> None:
    spec = geometry(factory())
    assert spec.model_type == expected_type
    assert spec.layers in {2, 3}
    assert spec.kv_heads in {2, 4}
    assert spec.head_dim == 8
    assert spec.rotary_dim == expected_rotary


def test_olmo2_production_geometry_is_derived_from_native_config() -> None:
    config = Olmo2Config(
        hidden_size=4_096,
        intermediate_size=11_008,
        num_hidden_layers=32,
        num_attention_heads=32,
        num_key_value_heads=32,
        max_position_embeddings=4_096,
        rope_theta=500_000.0,
    )
    assert geometry(SimpleNamespace(config=config)) == ArchitectureGeometry(
        "olmo2", 32, 32, 128, 128
    )


def test_granite_production_geometry_is_derived_from_native_config() -> None:
    config = GraniteConfig(
        hidden_size=2_048,
        intermediate_size=8_192,
        num_hidden_layers=40,
        num_attention_heads=32,
        num_key_value_heads=8,
        max_position_embeddings=131_072,
        rope_theta=10_000_000.0,
    )
    assert geometry(SimpleNamespace(config=config)) == ArchitectureGeometry(
        "granite", 40, 8, 64, 64
    )


@pytest.mark.parametrize("factory", FACTORIES)
def test_real_tiny_model_cache_content_round_trip(factory: Callable[[], Any]) -> None:
    torch.manual_seed(101)
    model = factory()
    ids = torch.tensor([[1, 5, 7, 9, 11]])
    with torch.no_grad():
        output = model(input_ids=ids, use_cache=True)
        content = cache_to_content(output.past_key_values, model)
        restored = content_to_cache(content, model)

    spec = geometry(model)
    assert content.shape == (spec.layers, ids.shape[1], 2 * spec.kv_heads * spec.head_dim)
    for (expected_key, expected_value), (key, value) in zip(
        cache_pairs(output.past_key_values), cache_pairs(restored), strict=True
    ):
        torch.testing.assert_close(key, expected_key, rtol=2e-5, atol=4e-7)
        torch.testing.assert_close(value, expected_value, rtol=0, atol=0)


def test_stablelm_unrotated_key_slice_is_bit_exact() -> None:
    torch.manual_seed(103)
    model = _stablelm()
    ids = torch.tensor([[1, 4, 8, 12, 16]])
    with torch.no_grad():
        native = model(input_ids=ids, use_cache=True).past_key_values
        restored = content_to_cache(cache_to_content(native, model), model)

    rotary_dim = geometry(model).rotary_dim
    for (native_key, _), (restored_key, _) in zip(
        cache_pairs(native), cache_pairs(restored), strict=True
    ):
        assert torch.equal(native_key[..., rotary_dim:], restored_key[..., rotary_dim:])


@pytest.mark.parametrize("length", [12, 40], ids=["shortrope", "longrope"])
def test_phi3_longrope_position_regimes_round_trip(length: int) -> None:
    torch.manual_seed(107)
    model = _phi3()
    ids = torch.randint(3, model.config.vocab_size, (1, length))
    with torch.no_grad():
        native = model(input_ids=ids, use_cache=True).past_key_values
        restored = content_to_cache(cache_to_content(native, model), model)
    for (native_key, native_value), (key, value) in zip(
        cache_pairs(native), cache_pairs(restored), strict=True
    ):
        torch.testing.assert_close(key, native_key, rtol=2e-5, atol=5e-7)
        torch.testing.assert_close(value, native_value, rtol=0, atol=0)


def test_phi3_rejects_positions_beyond_certified_context() -> None:
    model = _phi3()
    spec = geometry(model)
    content = torch.randn(spec.layers, 65, 2 * spec.kv_heads * spec.head_dim)
    with pytest.raises(ValueError, match="exceeds certified context"):
        content_to_cache(content, model)


@pytest.mark.parametrize("factory", FACTORIES)
def test_cache_construction_preserves_suffix_gradients(factory: Callable[[], Any]) -> None:
    torch.manual_seed(109)
    model = factory().requires_grad_(False)
    spec = geometry(model)
    content = torch.randn(
        spec.layers,
        5,
        2 * spec.kv_heads * spec.head_dim,
        requires_grad=True,
    )
    cache = content_to_cache(content, model)
    suffix = torch.tensor([[13, 15]])
    logits = model(input_ids=suffix, past_key_values=cache, use_cache=True).logits
    logits.float().square().mean().backward()
    assert content.grad is not None
    assert torch.isfinite(content.grad).all()
    assert content.grad.abs().max().item() > 0
    assert all(parameter.grad is None for parameter in model.parameters())


def test_independent_layer_cache_construction_does_not_stack(monkeypatch) -> None:
    model = _llama().requires_grad_(False)
    spec = geometry(model)
    layers = tuple(
        torch.randn(5, 2 * spec.kv_heads * spec.head_dim, requires_grad=True)
        for _ in range(spec.layers)
    )

    def reject_stack(*_args, **_kwargs):
        raise AssertionError("independent cache construction stacked layers")

    monkeypatch.setattr(torch, "stack", reject_stack)
    cache = content_layers_to_cache(layers, model)
    logits = model(input_ids=torch.tensor([[13, 15]]), past_key_values=cache).logits
    logits.float().square().mean().backward()
    assert all(layer.grad is not None for layer in layers)
