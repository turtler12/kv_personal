from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path

import pytest
import torch

from research.router.research.real_kv_transfer.mesh_adapter import (
    PositionAwareAdapter,
    map_content,
)
from research.router.research.real_kv_transfer.mesh_rendering import AlignmentPlan


HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location(
    "primary_capacity_adapter", HERE / "primary_capacity_adapter.py"
)
assert SPEC is not None and SPEC.loader is not None
capacity = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(capacity)


def alignment() -> AlignmentPlan:
    return AlignmentPlan(
        target_index=torch.tensor([0, 0, 1, 1, 2, 2], dtype=torch.long),
        source_index=torch.tensor([0, 2, 1, 3, 0, 3], dtype=torch.long),
        weight=torch.tensor([0.25, 0.75, 0.4, 0.6, 0.8, 0.2]),
        edge_geometry=torch.tensor(
            [
                [float((edge + feature) % 3) / 2 for feature in range(8)]
                for edge in range(6)
            ],
            dtype=torch.float32,
        ),
        target_tokens=3,
        source_tokens=4,
    )


def base_adapter() -> PositionAwareAdapter:
    adapter = PositionAwareAdapter(32, 4, 40, 5, rank=6, residual_rank=3)
    with torch.no_grad():
        adapter.selected.copy_(torch.tensor(capacity.PRIMARY_MONOTONE))
    generator = torch.Generator(device="cpu")
    generator.manual_seed(701)
    with torch.no_grad():
        for parameter in adapter.parameters():
            parameter.copy_(torch.randn(parameter.shape, generator=generator) * 0.1)
        adapter.x_mean.copy_(
            torch.randn(adapter.x_mean.shape, generator=generator) * 0.2
        )
        adapter.x_scale.copy_(
            torch.rand(adapter.x_scale.shape, generator=generator) + 0.5
        )
        adapter.y_mean.copy_(
            torch.randn(adapter.y_mean.shape, generator=generator) * 0.2
        )
        adapter.y_scale.copy_(
            torch.rand(adapter.y_scale.shape, generator=generator) + 0.5
        )
    return adapter


def source() -> torch.Tensor:
    generator = torch.Generator(device="cpu")
    generator.manual_seed(702)
    return torch.randn((32, 4, 4), generator=generator)


def raw_bits(value: torch.Tensor) -> torch.Tensor:
    assert value.dtype == torch.float32
    return value.detach().contiguous().view(torch.int32)


def digest(value: torch.Tensor) -> str:
    return hashlib.sha256(value.detach().contiguous().numpy().tobytes()).hexdigest()


def test_upgrade_preserves_exact_base_inventory_map_rng_and_initializer() -> None:
    base = base_adapter()
    base_state = {
        name: value.detach().clone() for name, value in base.state_dict().items()
    }
    rng_before = torch.random.get_rng_state().clone()
    actual = capacity.upgrade_primary_capacity_adapter(base)
    assert torch.equal(torch.random.get_rng_state(), rng_before)
    assert tuple(dict(base.named_parameters())) == capacity.BASE_PARAMETER_NAMES
    assert tuple(dict(base.named_buffers())) == capacity.BASE_BUFFER_NAMES
    assert tuple(dict(actual.named_parameters())) == (
        *capacity.BASE_PARAMETER_NAMES,
        "capacity_encoder",
        "capacity_decoder",
    )
    assert tuple(dict(actual.named_buffers())) == capacity.BASE_BUFFER_NAMES
    assert actual.selected.tolist() == list(capacity.PRIMARY_MONOTONE)
    for name, expected in base_state.items():
        assert torch.equal(actual.state_dict()[name], expected)
        assert torch.equal(base.state_dict()[name], expected)

    generator = torch.Generator(device="cpu")
    generator.manual_seed(capacity.CAPACITY_SEED)
    expected_encoder = torch.randn(
        actual.capacity_encoder.shape,
        dtype=torch.float32,
        device="cpu",
        generator=generator,
    )
    expected_encoder.mul_(0.0078125)
    assert torch.equal(actual.capacity_encoder, expected_encoder)
    assert torch.count_nonzero(actual.capacity_decoder) == 0
    assert torch.count_nonzero(raw_bits(actual.capacity_decoder)) == 0
    assert not torch.signbit(actual.capacity_decoder).any()
    second = capacity.upgrade_primary_capacity_adapter(base)
    assert digest(second.capacity_encoder) == digest(actual.capacity_encoder)
    assert digest(second.capacity_decoder) == digest(actual.capacity_decoder)
    assert torch.equal(torch.random.get_rng_state(), rng_before)


def test_production_parameter_arithmetic_is_exact() -> None:
    base = (
        40 * 16384 * 256
        + 40 * 256 * 2048
        + 40 * 2048
        + 40 * 256 * 64
        + 40 * 64 * 2048
        + 2 * (40 * 8 * 256 + 40 * 256)
    )
    added = 40 * 16384 * 64 + 40 * 64 * 2048
    assert base == 194_908_160
    assert added == 47_185_920
    assert base + added == 242_094_080
    assert added * 4 == 188_743_680


def test_initialized_batch_and_layer_outputs_are_raw_bit_identical() -> None:
    base = base_adapter()
    actual = capacity.upgrade_primary_capacity_adapter(base)
    raw = source()
    plan = alignment()
    expected = map_content(base, raw, plan)
    observed = capacity.map_primary_capacity_content(actual, raw, plan)
    assert torch.equal(raw_bits(observed), raw_bits(expected))
    expected_layers = capacity.map_primary_capacity_content_layers(base, raw, plan)
    observed_layers = capacity.map_primary_capacity_content_layers(actual, raw, plan)
    assert len(expected_layers) == len(observed_layers) == 40
    for base_layer, capacity_layer in zip(
        expected_layers, observed_layers, strict=True
    ):
        assert torch.equal(raw_bits(capacity_layer), raw_bits(base_layer))


def test_branch_uses_exact_normalized_primary_anchor_features_without_film() -> None:
    actual = capacity.upgrade_primary_capacity_adapter(base_adapter())
    raw = source()
    plan = alignment()
    features = torch.cat(
        (
            raw[actual.selected],
            raw[:1].expand(len(actual.selected), -1, -1),
        ),
        dim=-1,
    )
    normalized = (features.float() - actual.x_mean) / actual.x_scale
    base_latent, capacity_latent = actual.encode_paths(raw)
    assert torch.equal(base_latent, torch.bmm(normalized, actual.encoder))
    assert torch.equal(capacity_latent, torch.bmm(normalized, actual.capacity_encoder))
    before = actual.align_capacity(capacity_latent, plan)
    with torch.no_grad():
        actual.film_scale_weight.fill_(17.0)
        actual.film_scale_bias.fill_(-3.0)
        actual.film_shift_weight.fill_(11.0)
        actual.film_shift_bias.fill_(5.0)
    after = actual.align_capacity(capacity_latent, plan)
    assert torch.equal(after, before)
    dense = torch.einsum("ts,lsr->ltr", plan.to_dense(), capacity_latent)
    torch.testing.assert_close(after, dense, rtol=1e-6, atol=2e-7)


def test_nonzero_branch_is_added_before_frozen_output_scale_and_mean() -> None:
    actual = capacity.upgrade_primary_capacity_adapter(base_adapter())
    raw = source()
    plan = alignment()
    with torch.no_grad():
        actual.capacity_decoder.fill_(0.02)
    latent, branch_latent = actual.encode_paths(raw)
    normalized_base = actual._decode_normalized(actual.align_latent(latent, plan))
    branch = torch.bmm(
        actual.align_capacity(branch_latent, plan), actual.capacity_decoder
    )
    expected = (normalized_base + branch) * actual.y_scale + actual.y_mean
    observed = capacity.map_primary_capacity_content(actual, raw, plan)
    torch.testing.assert_close(observed, expected, rtol=0, atol=0)


def test_first_backward_preserves_base_gradient_and_stages_branch_gradient() -> None:
    base = base_adapter()
    actual = capacity.upgrade_primary_capacity_adapter(base)
    base_source = source().requires_grad_()
    actual_source = base_source.detach().clone().requires_grad_()
    upstream = torch.linspace(-1.0, 1.0, 40 * 3 * 5).reshape(40, 3, 5)
    (map_content(base, base_source, alignment()) * upstream).sum().backward()
    (
        capacity.map_primary_capacity_content(actual, actual_source, alignment())
        * upstream
    ).sum().backward()
    for name, parameter in base.named_parameters():
        observed = dict(actual.named_parameters())[name]
        assert parameter.grad is not None and observed.grad is not None
        assert torch.equal(raw_bits(observed.grad), raw_bits(parameter.grad))
    assert base_source.grad is not None and actual_source.grad is not None
    assert torch.equal(raw_bits(actual_source.grad), raw_bits(base_source.grad))
    assert actual.capacity_encoder.grad is not None
    assert torch.count_nonzero(actual.capacity_encoder.grad) == 0
    assert actual.capacity_decoder.grad is not None
    assert torch.isfinite(actual.capacity_decoder.grad).all()
    assert actual.capacity_decoder.grad.norm() > 0


def test_real_adamw_step_enables_both_branch_gradients_on_second_backward() -> None:
    actual = capacity.upgrade_primary_capacity_adapter(base_adapter())
    optimizer = torch.optim.AdamW(
        actual.parameters(),
        lr=1e-2,
        eps=1e-6,
        betas=(0.9, 0.999),
        weight_decay=0.01,
        foreach=False,
    )
    raw = source()
    capacity.map_primary_capacity_content(
        actual, raw, alignment()
    ).square().mean().backward()
    assert actual.capacity_encoder.grad is not None
    assert torch.count_nonzero(actual.capacity_encoder.grad) == 0
    optimizer.step()
    assert torch.count_nonzero(actual.capacity_decoder) > 0
    optimizer.zero_grad(set_to_none=True)
    capacity.map_primary_capacity_content(
        actual, raw, alignment()
    ).square().mean().backward()
    for parameter in (actual.capacity_encoder, actual.capacity_decoder):
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()
        assert parameter.grad.norm() > 0


@pytest.mark.parametrize("failure", ["indices", "weights", "nonfinite", "map"])
def test_malformed_primary_or_alignment_contracts_fail_closed(failure: str) -> None:
    base = base_adapter()
    if failure == "map":
        with torch.no_grad():
            base.selected[0] = 0
        with pytest.raises(ValueError, match="primary-monotone"):
            capacity.upgrade_primary_capacity_adapter(base)
        return
    actual = capacity.upgrade_primary_capacity_adapter(base)
    original = alignment()
    if failure == "indices":
        plan = AlignmentPlan(
            original.target_index,
            torch.tensor([0, 2, 1, 3, 0, 4]),
            original.weight,
            original.edge_geometry,
            original.target_tokens,
            original.source_tokens,
        )
    elif failure == "weights":
        plan = AlignmentPlan(
            original.target_index,
            original.source_index,
            original.weight * 0.5,
            original.edge_geometry,
            original.target_tokens,
            original.source_tokens,
        )
    else:
        weights = original.weight.clone()
        weights[0] = float("nan")
        plan = AlignmentPlan(
            original.target_index,
            original.source_index,
            weights,
            original.edge_geometry,
            original.target_tokens,
            original.source_tokens,
        )
    with pytest.raises(ValueError):
        capacity.map_primary_capacity_content(actual, source(), plan)


def test_exact_zero_residual_rejects_shape_and_nonfinite_values() -> None:
    decoder = torch.zeros(1)
    with pytest.raises(ValueError, match="shapes differ"):
        capacity.exact_zero_residual(torch.zeros(2), torch.zeros(3), decoder)
    with pytest.raises(FloatingPointError, match="finite"):
        capacity.exact_zero_residual(
            torch.zeros(2), torch.tensor([0.0, float("nan")]), decoder
        )
