from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path

import pytest
import torch

from research.router.research.real_kv_transfer.mesh_adapter import (
    PositionAwareAdapter,
    map_content,
    map_content_layers,
)
from research.router.research.real_kv_transfer.mesh_rendering import AlignmentPlan


HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location(
    "latent_capacity_adapter", HERE / "capacity_adapter.py"
)
assert SPEC is not None and SPEC.loader is not None
capacity = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(capacity)


def plan() -> AlignmentPlan:
    return AlignmentPlan(
        target_index=torch.tensor([0, 0, 1, 1, 2, 2], dtype=torch.long),
        source_index=torch.tensor([0, 2, 1, 3, 0, 3], dtype=torch.long),
        weight=torch.tensor([0.25, 0.75, 0.4, 0.6, 0.8, 0.2], dtype=torch.float32),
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
    adapter = PositionAwareAdapter(3, 4, 2, 5, rank=6, residual_rank=3)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(701)
    with torch.no_grad():
        for name, parameter in adapter.named_parameters():
            if name not in {"decoder", "residual_up"}:
                parameter.copy_(torch.randn(parameter.shape, generator=generator) * 0.1)
        adapter.decoder.copy_(
            torch.randn(adapter.decoder.shape, generator=generator) * 0.1
        )
        adapter.residual_up.copy_(
            torch.randn(adapter.residual_up.shape, generator=generator) * 0.1
        )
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
    return torch.randn((3, 4, 4), generator=generator)


def raw_bits(value: torch.Tensor) -> torch.Tensor:
    assert value.dtype == torch.float32
    return value.detach().contiguous().view(torch.int32)


def digest(value: torch.Tensor) -> str:
    return hashlib.sha256(value.detach().contiguous().numpy().tobytes()).hexdigest()


def test_upgrade_preserves_base_inventory_state_rng_and_exact_branch_initialization() -> (
    None
):
    base = base_adapter()
    base_state = {
        name: value.detach().clone() for name, value in base.state_dict().items()
    }
    rng_before = torch.random.get_rng_state().clone()
    actual = capacity.upgrade_capacity_adapter(base)
    assert torch.equal(torch.random.get_rng_state(), rng_before)
    assert list(dict(base.named_parameters())) == [
        "encoder",
        "decoder",
        "bias",
        "residual_down",
        "residual_up",
        "film_scale_weight",
        "film_scale_bias",
        "film_shift_weight",
        "film_shift_bias",
    ]
    assert list(dict(actual.named_parameters())) == [
        *dict(base.named_parameters()),
        "capacity_encoder",
        "capacity_decoder",
    ]
    assert list(dict(actual.named_buffers())) == list(dict(base.named_buffers()))
    for name, expected in base_state.items():
        assert torch.equal(actual.state_dict()[name], expected)
        assert torch.equal(base.state_dict()[name], expected)

    generator = torch.Generator(device="cpu")
    generator.manual_seed(capacity.CAPACITY_SEED)
    expected_encoder = torch.randn(
        actual.capacity_encoder.shape,
        dtype=torch.float32,
        generator=generator,
    ) * (1.0 / (2 * base.dimensions["source_width"]) ** 0.5)
    assert torch.equal(actual.capacity_encoder, expected_encoder)
    assert torch.count_nonzero(actual.capacity_decoder) == 0
    assert torch.count_nonzero(raw_bits(actual.capacity_decoder)) == 0
    assert not torch.signbit(actual.capacity_decoder).any()

    second = capacity.upgrade_capacity_adapter(base)
    assert digest(second.capacity_encoder) == digest(actual.capacity_encoder)
    assert torch.equal(torch.random.get_rng_state(), rng_before)


def test_initialized_batch_and_layerwise_outputs_are_raw_bit_equal_to_base() -> None:
    base = base_adapter()
    actual = capacity.upgrade_capacity_adapter(base)
    raw = source()
    alignment = plan()
    expected_batch = map_content(base, raw, alignment)
    actual_batch = capacity.map_capacity_content(actual, raw, alignment)
    assert torch.equal(raw_bits(actual_batch), raw_bits(expected_batch))

    expected_layers = map_content_layers(base, raw, alignment)
    actual_layers = capacity.map_capacity_content_layers(actual, raw, alignment)
    assert len(actual_layers) == len(expected_layers)
    for expected, observed in zip(expected_layers, actual_layers, strict=True):
        assert torch.equal(raw_bits(observed), raw_bits(expected))


def test_helper_dispatches_only_exact_base_or_capacity_types() -> None:
    base = base_adapter()
    actual = capacity.upgrade_capacity_adapter(base)
    raw = source()
    alignment = plan()
    assert torch.equal(
        capacity.map_capacity_content(base, raw, alignment),
        map_content(base, raw, alignment),
    )
    assert len(capacity.map_capacity_content_layers(actual, raw, alignment)) == 2

    class Unsupported(PositionAwareAdapter):
        pass

    unsupported = Unsupported(3, 4, 2, 5, rank=6, residual_rank=3)
    with pytest.raises(TypeError, match="exact position or capacity"):
        capacity.map_capacity_content(unsupported, raw, alignment)


def test_capacity_uses_exact_normalized_features_and_no_film() -> None:
    actual = capacity.upgrade_capacity_adapter(base_adapter())
    raw = source()
    alignment = plan()
    features = (actual.features(raw).float() - actual.x_mean) / actual.x_scale
    base_latent, capacity_latent = actual.encode_paths(raw)
    assert torch.equal(base_latent, torch.bmm(features, actual.encoder))
    assert torch.equal(capacity_latent, torch.bmm(features, actual.capacity_encoder))
    before = actual.align_capacity(capacity_latent, alignment)
    with torch.no_grad():
        actual.film_scale_weight.fill_(17.0)
        actual.film_scale_bias.fill_(-3.0)
        actual.film_shift_weight.fill_(11.0)
        actual.film_shift_bias.fill_(5.0)
    after = actual.align_capacity(capacity_latent, alignment)
    assert torch.equal(after, before)


def test_sparse_capacity_alignment_matches_dense_row_stochastic_math() -> None:
    actual = capacity.upgrade_capacity_adapter(base_adapter())
    latent = torch.randn(2, 4, capacity.CAPACITY_RANK)
    alignment = plan()
    sparse = actual.align_capacity(latent, alignment)
    dense = torch.einsum("ts,lsr->ltr", alignment.to_dense(), latent)
    torch.testing.assert_close(sparse, dense, rtol=1e-6, atol=2e-7)


def test_capacity_branch_is_added_before_frozen_output_scale_and_mean() -> None:
    actual = capacity.upgrade_capacity_adapter(base_adapter())
    alignment = plan()
    raw = source()
    with torch.no_grad():
        actual.capacity_decoder.fill_(0.02)
    latent, capacity_source = actual.encode_paths(raw)
    aligned = actual.align_latent(latent, alignment)
    normalized_base = actual._decode_normalized(aligned)
    capacity_aligned = actual.align_capacity(capacity_source, alignment)
    branch = torch.bmm(capacity_aligned, actual.capacity_decoder)
    expected = (normalized_base + branch) * actual.y_scale + actual.y_mean
    observed = capacity.map_capacity_content(actual, raw, alignment)
    torch.testing.assert_close(observed, expected, rtol=0, atol=0)


def test_first_backward_preserves_base_gradients_and_stages_branch_gradients() -> None:
    base = base_adapter()
    actual = capacity.upgrade_capacity_adapter(base)
    alignment = plan()
    base_source = source().requires_grad_()
    actual_source = base_source.detach().clone().requires_grad_()
    upstream = torch.linspace(-1.0, 1.0, 2 * 3 * 5).reshape(2, 3, 5)
    (map_content(base, base_source, alignment) * upstream).sum().backward()
    (
        capacity.map_capacity_content(actual, actual_source, alignment) * upstream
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


def test_actual_adamw_step_enables_nonzero_gradients_for_both_branch_tensors() -> None:
    actual = capacity.upgrade_capacity_adapter(base_adapter())
    alignment = plan()
    optimizer = torch.optim.AdamW(
        actual.parameters(),
        lr=1e-2,
        eps=1e-6,
        betas=(0.9, 0.999),
        weight_decay=0.01,
        foreach=False,
    )
    raw = source()
    capacity.map_capacity_content(actual, raw, alignment).square().mean().backward()
    assert actual.capacity_encoder.grad is not None
    assert torch.count_nonzero(actual.capacity_encoder.grad) == 0
    optimizer.step()
    assert torch.count_nonzero(actual.capacity_decoder) > 0
    optimizer.zero_grad(set_to_none=True)
    capacity.map_capacity_content(actual, raw, alignment).square().mean().backward()
    for parameter in (actual.capacity_encoder, actual.capacity_decoder):
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()
        assert parameter.grad.norm() > 0


@pytest.mark.parametrize(
    "failure", ["source_tokens", "indices", "weights", "nonfinite"]
)
def test_malformed_alignment_plans_fail_closed(failure: str) -> None:
    actual = capacity.upgrade_capacity_adapter(base_adapter())
    original = plan()
    if failure == "source_tokens":
        malformed = AlignmentPlan(
            original.target_index,
            original.source_index,
            original.weight,
            original.edge_geometry,
            original.target_tokens,
            original.source_tokens + 1,
        )
    elif failure == "indices":
        malformed = AlignmentPlan(
            original.target_index,
            torch.tensor([0, 2, 1, 3, 0, 4], dtype=torch.long),
            original.weight,
            original.edge_geometry,
            original.target_tokens,
            original.source_tokens,
        )
    elif failure == "weights":
        malformed = AlignmentPlan(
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
        malformed = AlignmentPlan(
            original.target_index,
            original.source_index,
            weights,
            original.edge_geometry,
            original.target_tokens,
            original.source_tokens,
        )
    with pytest.raises(ValueError):
        capacity.map_capacity_content(actual, source(), malformed)


def test_exact_zero_residual_rejects_shape_or_nonfinite_inputs() -> None:
    decoder = torch.zeros(1)
    with pytest.raises(ValueError, match="shapes differ"):
        capacity.exact_zero_residual(torch.zeros(2), torch.zeros(3), decoder)
    with pytest.raises(FloatingPointError, match="finite"):
        capacity.exact_zero_residual(
            torch.zeros(2), torch.tensor([0.0, float("nan")]), decoder
        )
