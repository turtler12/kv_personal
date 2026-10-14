from __future__ import annotations

import math

import pytest
import torch

from dense_latent_replication import (
    DenseLatentAdapter,
    DenseLatentGeometry,
    apply_rope,
    cache_to_legacy,
    layer_map,
    legacy_to_dynamic_cache,
    remove_rope,
)


def _single_path_weights(adapter: DenseLatentAdapter) -> None:
    """Make every MLP expose its first input through its first output."""
    with torch.no_grad():
        for parameter in adapter.parameters():
            parameter.zero_()
        for w1, w2 in (
            (adapter.key_w1, adapter.key_w2),
            (adapter.value_w1, adapter.value_w2),
        ):
            w1[..., 0, 0] = 1.0
            w2[..., 0, 0] = 1.0


def test_layer_map_uses_exact_python_ties_to_even() -> None:
    assert layer_map(3, 6) == (0, 0, 1, 2, 2, 2)
    assert layer_map(4, 3) == (0, 1, 3)


def test_manual_slot_weights_follow_layer_and_wrapped_group_routes() -> None:
    geometry = DenseLatentGeometry(
        source_layers=3,
        target_layers=6,
        source_kv_groups=2,
        target_kv_groups=3,
        source_head_dim=1,
        target_head_dim=1,
    )
    adapter = DenseLatentAdapter(
        geometry, layer_chunk_size=2, group_chunk_size=2, gate_init=0.0
    )
    _single_path_weights(adapter)
    source = []
    for layer in range(geometry.source_layers):
        values = torch.tensor([[[[10.0 * layer + 1.0]], [[10.0 * layer + 2.0]]]])
        source.append((values, values + 100.0))

    result = adapter(source)
    mapped = layer_map(geometry.source_layers, geometry.target_layers)
    gate = 0.5
    for target_layer, (keys, values) in enumerate(result):
        for target_group in range(geometry.target_kv_groups):
            source_group = target_group % geometry.source_kv_groups
            source_key = source[mapped[target_layer]][0][0, source_group, 0, 0]
            source_value = source[mapped[target_layer]][1][0, source_group, 0, 0]
            assert keys[0, target_group, 0, 0].item() == pytest.approx(
                gate * torch.nn.functional.gelu(source_key).item()
            )
            assert values[0, target_group, 0, 0].item() == pytest.approx(
                gate * torch.nn.functional.gelu(source_value).item()
            )


def test_one_gate_is_shared_by_key_and_value_without_residual() -> None:
    geometry = DenseLatentGeometry(1, 1, 1, 1, 1, 1)
    adapter = DenseLatentAdapter(geometry, gate_init=math.log(0.25 / 0.75))
    _single_path_weights(adapter)
    # Restore the requested gate after the helper zeros every parameter.
    with torch.no_grad():
        adapter.gate_logits.fill_(math.log(0.25 / 0.75))
    inputs = torch.tensor([[[[2.0]]]])
    key, value = adapter(((inputs, inputs),))[0]
    expected = 0.25 * torch.nn.functional.gelu(torch.tensor(2.0))
    assert key.item() == pytest.approx(expected.item())
    assert value.item() == pytest.approx(expected.item())
    assert key.item() != pytest.approx((inputs + expected).item())


def test_gradients_reach_every_adapter_component_with_chunks() -> None:
    torch.manual_seed(3)
    geometry = DenseLatentGeometry(2, 3, 2, 3, 2, 3)
    adapter = DenseLatentAdapter(geometry, layer_chunk_size=1, group_chunk_size=2)
    source = tuple(
        (
            torch.randn(2, 2, 4, 2, requires_grad=True),
            torch.randn(2, 2, 4, 2, requires_grad=True),
        )
        for _ in range(2)
    )
    result = adapter(source)
    loss = torch.stack(
        [key.square().mean() + value.square().mean() for key, value in result]
    ).sum()
    loss.backward()

    for name, parameter in adapter.named_parameters():
        assert parameter.dtype == torch.float32
        assert parameter.grad is not None, name
        assert torch.isfinite(parameter.grad).all(), name
        assert parameter.grad.abs().sum() > 0, name
    for key, value in source:
        assert key.grad is not None and key.grad.abs().sum() > 0
        assert value.grad is not None and value.grad.abs().sum() > 0


def test_bfloat16_autocast_keeps_float32_master_parameters() -> None:
    geometry = DenseLatentGeometry(1, 1, 1, 1, 2, 2)
    adapter = DenseLatentAdapter(geometry)
    source = ((torch.randn(1, 1, 3, 2), torch.randn(1, 1, 3, 2)),)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        key, value = adapter(source)[0]
        loss = key.float().square().mean() + value.float().square().mean()
    loss.backward()
    assert key.dtype == torch.float32  # output follows the float32 source cache
    assert all(parameter.dtype == torch.float32 for parameter in adapter.parameters())
    assert all(parameter.grad is not None for parameter in adapter.parameters())


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="CUDA is unavailable"
            ),
        ),
    ],
)
def test_mixed_fp32_keys_bfloat16_values_autocast_to_fp32_content(
    device: str,
) -> None:
    geometry = DenseLatentGeometry(2, 3, 2, 3, 2, 3)
    adapter = DenseLatentAdapter(
        geometry, layer_chunk_size=1, group_chunk_size=2
    ).to(device)
    source = tuple(
        (
            torch.randn(1, 2, 4, 2, device=device, dtype=torch.float32),
            torch.randn(1, 2, 4, 2, device=device, dtype=torch.bfloat16),
        )
        for _ in range(2)
    )
    with torch.autocast(device, dtype=torch.bfloat16):
        result = adapter(source)
        loss = torch.stack(
            [key.square().mean() + value.square().mean() for key, value in result]
        ).sum()
    assert all(
        key.dtype == torch.float32 and value.dtype == torch.float32
        for key, value in result
    )
    loss.backward()
    for name, parameter in adapter.named_parameters():
        assert parameter.grad is not None, name
        assert torch.isfinite(parameter.grad).all(), name


def test_rope_roundtrip_handles_nonzero_offsets_and_scaling() -> None:
    torch.manual_seed(5)
    values = torch.randn(2, 3, 5, 8, dtype=torch.float64)
    positions = torch.arange(11, 16, dtype=torch.float64)
    frequencies = torch.tensor([0.2, 0.07, 0.013, 0.003], dtype=torch.float64)
    angles = positions[:, None] * frequencies[None]
    scale = torch.linspace(0.7, 1.4, 5, dtype=torch.float64)[:, None]
    cos = torch.cat((angles.cos(), angles.cos()), dim=-1) * scale
    sin = torch.cat((angles.sin(), angles.sin()), dim=-1) * scale

    rotated = apply_rope(values, cos, sin)
    restored = remove_rope(rotated, cos, sin)
    torch.testing.assert_close(restored, values, rtol=1e-12, atol=1e-12)


def test_dynamic_cache_roundtrip_reinjects_native_tiny_qwen_cache() -> None:
    transformers = pytest.importorskip("transformers")
    config = transformers.Qwen3Config(
        vocab_size=41,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=4,
        max_position_embeddings=64,
        rope_theta=1_000_000.0,
    )
    torch.manual_seed(7)
    model = transformers.Qwen3ForCausalLM(config).eval()
    prefix = torch.tensor([[1, 4, 9, 3]])
    suffix = torch.tensor([[6]])
    with torch.no_grad():
        native = model(input_ids=prefix, use_cache=True).past_key_values
        first = model(
            input_ids=suffix,
            past_key_values=native,
            use_cache=True,
        ).logits
        second_native = model(input_ids=prefix, use_cache=True).past_key_values
        legacy = cache_to_legacy(second_native)
        positions = torch.arange(prefix.shape[1])[None]
        cos, sin = model.model.rotary_emb(
            torch.zeros(1, prefix.shape[1], config.hidden_size), positions
        )
        restored_legacy = tuple(
            (apply_rope(remove_rope(key, cos, sin), cos, sin), value)
            for key, value in legacy
        )
        second = model(
            input_ids=suffix,
            past_key_values=legacy_to_dynamic_cache(restored_legacy, config=config),
            use_cache=True,
        ).logits
    torch.testing.assert_close(first, second, rtol=1e-6, atol=1e-7)
