from __future__ import annotations

import json

import pytest
import torch

from router.research.real_kv_transfer.mesh_adapter import PositionAwareAdapter
from router.research.real_kv_transfer.mesh_mixer import (
    MIXER_CONFIG,
    CausalMixerAdapter,
    mixer_parameters,
    upgrade_mixer,
)
from router.research.real_kv_transfer.mesh_rendering import AlignmentPlan


def _identity_plan(tokens: int, geometry: torch.Tensor | None = None) -> AlignmentPlan:
    indices = torch.arange(tokens, dtype=torch.long)
    if geometry is None:
        geometry = torch.zeros(tokens, 8, dtype=torch.float32)
    return AlignmentPlan(
        target_index=indices,
        source_index=indices,
        weight=torch.ones(tokens, dtype=torch.float32),
        edge_geometry=geometry,
        target_tokens=tokens,
        source_tokens=tokens,
    )


def _randomized_v2() -> PositionAwareAdapter:
    torch.manual_seed(201)
    adapter = PositionAwareAdapter(2, 3, 2, 4, rank=6, residual_rank=3)
    with torch.no_grad():
        adapter.decoder.normal_()
        adapter.residual_up.normal_()
        adapter.bias.normal_()
        adapter.film_scale_weight.normal_(std=0.2)
        adapter.film_shift_weight.normal_(std=0.2)
    return adapter


def test_zero_residual_upgrade_is_exactly_v2_equivalent_and_copies_state() -> None:
    v2 = _randomized_v2()
    source = torch.randn(2, 17, 3)
    plan = _identity_plan(17, torch.rand(17, 8))
    expected = v2(source, plan)
    v3 = upgrade_mixer(v2)
    actual = v3(source, plan)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    for name, value in v2.state_dict().items():
        assert torch.equal(value, v3.state_dict()[name])
    zero_gates = [
        parameter
        for name, parameter in v3.named_parameters()
        if name.endswith("output_projection") or name.endswith("output_bias")
    ]
    assert zero_gates and all(torch.count_nonzero(parameter) == 0 for parameter in zero_gates)
    with pytest.raises(TypeError, match="already"):
        upgrade_mixer(v3)


def test_mixer_is_strictly_causal_under_suffix_changes() -> None:
    torch.manual_seed(202)
    adapter = CausalMixerAdapter(1, 2, 1, 3, rank=8, residual_rank=3)
    with torch.no_grad():
        adapter.decoder.normal_()
        for name, parameter in adapter.named_parameters():
            if name.endswith("output_projection"):
                parameter.normal_(std=0.2)
    left = torch.randn(1, 31, 2)
    right = left.clone()
    right[:, 15:] = torch.randn_like(right[:, 15:]) * 5
    plan = _identity_plan(31, torch.rand(31, 8))
    left_output = adapter(left, plan)
    right_output = adapter(right, plan)
    torch.testing.assert_close(left_output[:, :15], right_output[:, :15], rtol=0, atol=0)
    assert not torch.equal(left_output[:, 15:], right_output[:, 15:])


def test_mixer_has_finite_gradients_and_separable_parameter_group() -> None:
    torch.manual_seed(203)
    adapter = CausalMixerAdapter(2, 3, 2, 4, rank=7, residual_rank=3)
    with torch.no_grad():
        adapter.decoder.normal_()
        adapter.residual_up.normal_()
    source = torch.randn(2, 13, 3, requires_grad=True)
    adapter(source, _identity_plan(13, torch.rand(13, 8))).square().mean().backward()
    selected = list(mixer_parameters(adapter))
    assert selected
    assert {id(parameter) for parameter in selected} == {
        id(parameter)
        for name, parameter in adapter.named_parameters()
        if name.startswith("mixer_blocks.")
    }
    assert source.grad is not None and torch.isfinite(source.grad).all()
    gradients = []
    for parameter in selected:
        assert parameter.grad is not None
        gradients.append(parameter.grad)
    assert all(torch.isfinite(gradient).all() for gradient in gradients)
    assert any(gradient.abs().sum() > 0 for gradient in gradients)


def test_mixer_learns_causal_dependency_pointwise_adapter_cannot_represent() -> None:
    torch.manual_seed(204)
    v2 = PositionAwareAdapter(1, 1, 1, 1, rank=4, residual_rank=2)
    with torch.no_grad():
        v2.encoder.zero_()
        v2.encoder[0, 0, 0] = 0.5
        v2.encoder[0, 1, 0] = 0.5
        v2.decoder.zero_()
        v2.decoder[0, 0, 0] = 1.0
        v2.residual_down.zero_()
        v2.residual_up.zero_()
    mixer = upgrade_mixer(v2)
    pattern = torch.tensor([1.0, 0.0, -1.0, 0.0]).repeat(16)
    source = pattern.reshape(1, -1, 1)
    target = torch.cat((torch.zeros(1), pattern[:-1])).reshape(1, -1, 1)
    plan = _identity_plan(len(pattern))
    pointwise_error = (v2(source, plan) - target).square().mean()
    optimizer = torch.optim.Adam(mixer_parameters(mixer), lr=0.03)
    for _ in range(320):
        optimizer.zero_grad(set_to_none=True)
        loss = (mixer(source, plan) - target).square().mean()
        loss.backward()
        optimizer.step()
    mixer_error = (mixer(source, plan) - target).square().mean()
    assert pointwise_error > 0.9
    assert mixer_error < 0.02


def test_mixer_schema_config_and_base_dimensions_are_frozen() -> None:
    adapter = CausalMixerAdapter(3, 5, 2, 7, rank=9, residual_rank=4)
    assert adapter.dimensions == {
        "source_layers": 3,
        "source_width": 5,
        "target_layers": 2,
        "target_width": 7,
        "rank": 9,
        "residual_rank": 4,
    }
    assert adapter.mixer_config == MIXER_CONFIG
    assert adapter.mixer_config is not MIXER_CONFIG
    assert adapter.mixer_config["dilations"] is not MIXER_CONFIG["dilations"]
    assert MIXER_CONFIG["receptive_field"] == 21
    assert MIXER_CONFIG["migration"] == "v2-to-v3-zero-mixer"
    assert json.loads(json.dumps(adapter.mixer_config)) == MIXER_CONFIG
