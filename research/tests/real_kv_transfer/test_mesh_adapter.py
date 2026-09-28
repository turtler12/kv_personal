from pathlib import Path

import pytest
import torch
from torch.nn import functional as F

from router.research.real_kv_transfer.mesh_adapter import (
    DirectedAdapter,
    PositionAwareAdapter,
    map_content,
    map_content_layers,
    parameter_count,
    upgrade_position_aware,
)
from router.research.real_kv_transfer.mesh_campaign import checkpoint, load_adapter
from router.research.real_kv_transfer.mesh_rendering import AlignmentPlan


def _plan(
    target_index: list[int],
    source_index: list[int],
    weight: list[float],
    geometry: list[list[float]],
    *,
    target_tokens: int,
    source_tokens: int,
) -> AlignmentPlan:
    return AlignmentPlan(
        target_index=torch.tensor(target_index, dtype=torch.long),
        source_index=torch.tensor(source_index, dtype=torch.long),
        weight=torch.tensor(weight, dtype=torch.float32),
        edge_geometry=torch.tensor(geometry, dtype=torch.float32),
        target_tokens=target_tokens,
        source_tokens=source_tokens,
    )


def test_factorized_adapter_has_finite_receiver_gradients():
    torch.manual_seed(42)
    adapter = DirectedAdapter(4, 8, 3, 12, rank=6, residual_rank=3)
    with torch.no_grad():
        adapter.decoder.normal_()
    source = torch.randn(4, 11, 8, requires_grad=True)
    predicted = adapter(source)
    assert predicted.shape == (3, 11, 12)
    predicted.square().mean().backward()
    assert source.grad is not None and torch.isfinite(source.grad).all()
    assert source.grad.abs().sum() > 0
    assert parameter_count(adapter) < 3 * 16 * 12 * 2


@pytest.mark.parametrize("residual_nonzero", [False, True])
@pytest.mark.parametrize("normalized", [False, True])
def test_memory_reduced_decode_matches_old_output_and_all_gradients(
    residual_nonzero: bool, normalized: bool
):
    torch.manual_seed(204)
    actual = DirectedAdapter(2, 3, 3, 5, rank=4, residual_rank=2)
    with torch.no_grad():
        actual.decoder.normal_()
        actual.bias.normal_()
        actual.residual_down.normal_()
        if residual_nonzero:
            actual.residual_up.normal_()
        else:
            actual.residual_up.zero_()
        if normalized:
            actual.y_scale.uniform_(0.2, 1.8)
            actual.y_mean.normal_()
    reference = DirectedAdapter(**actual.dimensions)
    reference.load_state_dict(actual.state_dict())
    actual_source = torch.randn(2, 7, 3, requires_grad=True)
    reference_source = actual_source.detach().clone().requires_grad_()
    upstream = torch.randn(3, 7, 5)

    def old_forward(adapter, source):
        features = (adapter.features(source).float() - adapter.x_mean) / adapter.x_scale
        latent = torch.bmm(features, adapter.encoder)
        output = torch.bmm(latent, adapter.decoder) + adapter.bias
        output = output + torch.bmm(
            F.silu(torch.bmm(latent, adapter.residual_down)), adapter.residual_up
        )
        return output * adapter.y_scale + adapter.y_mean

    actual_output = actual(actual_source)
    reference_output = old_forward(reference, reference_source)
    torch.testing.assert_close(actual_output, reference_output, rtol=2e-6, atol=2e-7)
    (actual_output * upstream).sum().backward()
    (reference_output * upstream).sum().backward()
    torch.testing.assert_close(actual_source.grad, reference_source.grad, rtol=2e-5, atol=2e-6)
    for (actual_name, actual_parameter), (reference_name, reference_parameter) in zip(
        actual.named_parameters(), reference.named_parameters(), strict=True
    ):
        assert actual_name == reference_name
        assert actual_parameter.grad is not None and reference_parameter.grad is not None
        torch.testing.assert_close(
            actual_parameter.grad, reference_parameter.grad, rtol=2e-5, atol=2e-6
        )


def test_latent_ridge_learns_signal_instead_of_constant_mean():
    torch.manual_seed(3)
    adapter = DirectedAdapter(2, 2, 2, 3, rank=8, residual_rank=3)
    captures = []
    for _ in range(6):
        source = torch.randn(2, 16, 2)
        target = torch.stack((source[0, :, 0], source[1, :, 0], source[0, :, 1]), -1)
        captures.append({"source": source, "target": target[None].expand(2, -1, -1).clone()})
    report = adapter.initialize(captures, ridge=1e-6, maximum_tokens=96)
    assert all(torch.isfinite(torch.tensor(row["normalized_mse"])) for row in report)
    # Layer one sees both original source layers and can reconstruct all labels.
    error = (adapter(captures[0]["source"])[1] - captures[0]["target"][1]).square().mean()
    assert error < 1e-5


def test_checkpoint_roundtrip_and_direction_binding(tmp_path: Path):
    adapter = DirectedAdapter(2, 4, 3, 6, rank=5, residual_rank=2)
    provenance = {"source_identity": "source@revision", "target_identity": "target@revision"}
    checkpoint(adapter, tmp_path / "adapter.pt", step=7, provenance=provenance)
    restored, saved = load_adapter(tmp_path / "adapter.pt", "cpu", **provenance)
    assert saved["step"] == 7 and saved["quality_certified"] is False
    for name, value in adapter.state_dict().items():
        assert torch.equal(value, restored.state_dict()[name])
    with pytest.raises(ValueError, match="identities"):
        load_adapter(tmp_path / "adapter.pt", "cpu", source_identity="other", target_identity="target@revision")


def test_rejects_bad_input_and_nonfinite_checkpoint(tmp_path: Path):
    adapter = DirectedAdapter(2, 4, 3, 6, rank=5, residual_rank=2)
    with pytest.raises(ValueError, match="width"):
        adapter(torch.randn(2, 5, 7))
    with torch.no_grad():
        adapter.encoder[0, 0, 0] = float("nan")
    provenance = {"source_identity": "source", "target_identity": "target"}
    checkpoint(adapter, tmp_path / "bad.pt", step=0, provenance=provenance)
    with pytest.raises(ValueError, match="nonfinite"):
        load_adapter(tmp_path / "bad.pt", "cpu", **provenance)


@pytest.mark.parametrize("bad_scale", [float("nan"), 0.0, -1.0])
def test_checkpoint_rejects_invalid_normalization_buffers(tmp_path: Path, bad_scale: float):
    adapter = DirectedAdapter(2, 4, 3, 6, rank=5, residual_rank=2)
    adapter.x_scale[0, 0, 0] = bad_scale
    provenance = {"source_identity": "source", "target_identity": "target"}
    checkpoint(adapter, tmp_path / "invalid-scale.pt", step=0, provenance=provenance)
    with pytest.raises(ValueError, match="nonfinite|positive"):
        load_adapter(tmp_path / "invalid-scale.pt", "cpu", **provenance)


def test_position_v2_zero_geometry_upgrade_equals_v1_dense_alignment():
    torch.manual_seed(101)
    v1 = DirectedAdapter(2, 3, 3, 4, rank=5, residual_rank=2)
    with torch.no_grad():
        v1.decoder.normal_()
        v1.residual_up.normal_()
        v1.bias.normal_()
        v1.x_mean.normal_()
        v1.x_scale.uniform_(0.5, 1.5)
        v1.y_mean.normal_()
        v1.y_scale.uniform_(0.5, 1.5)
    raw = torch.randn(2, 5, 3)
    geometry = [[float((edge + feature) % 3) / 2 for feature in range(8)] for edge in range(8)]
    plan = _plan(
        [0, 0, 1, 1, 2, 2, 3, 3],
        [0, 1, 1, 3, 2, 4, 0, 4],
        [0.25, 0.75, 0.4, 0.6, 0.5, 0.5, 0.8, 0.2],
        geometry,
        target_tokens=4,
        source_tokens=5,
    )
    expected = map_content(v1, raw, plan)
    v2 = upgrade_position_aware(v1)
    actual = map_content(v2, raw, plan)
    torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-6)
    assert all(
        torch.count_nonzero(parameter) == 0
        for name, parameter in v2.named_parameters()
        if name.startswith("film_")
    )
    for name, value in v1.state_dict().items():
        assert torch.equal(value, v2.state_dict()[name])


def test_position_v2_has_finite_source_and_geometry_gradients():
    torch.manual_seed(102)
    adapter = PositionAwareAdapter(2, 3, 2, 4, rank=5, residual_rank=2)
    with torch.no_grad():
        adapter.decoder.normal_()
        adapter.residual_up.normal_()
        adapter.film_scale_weight.normal_(std=0.1)
        adapter.film_shift_weight.normal_(std=0.1)
    source = torch.randn(2, 3, 3, requires_grad=True)
    plan = _plan(
        [0, 1, 1],
        [0, 1, 2],
        [1.0, 0.25, 0.75],
        [[0.1] * 8, [0.4] * 8, [0.9] * 8],
        target_tokens=2,
        source_tokens=3,
    )
    adapter(source, plan).square().mean().backward()
    assert source.grad is not None and torch.isfinite(source.grad).all()
    for parameter in adapter.parameters():
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all()
    assert adapter.film_scale_weight.grad is not None
    assert adapter.film_scale_weight.grad.abs().sum() > 0
    assert adapter.film_shift_weight.grad is not None
    assert adapter.film_shift_weight.grad.abs().sum() > 0


def test_layerwise_position_mapping_never_stacks_full_decoded_content(monkeypatch):
    adapter = PositionAwareAdapter(2, 3, 2, 4, rank=5, residual_rank=2)
    with torch.no_grad():
        for parameter in adapter.parameters():
            parameter.normal_(std=0.1)
        adapter.x_scale.uniform_(0.4, 1.6)
        adapter.y_scale.uniform_(0.4, 1.6)
    source = torch.randn(2, 3, 3)
    plan = _plan(
        [0, 1, 2], [0, 1, 2], [1.0, 1.0, 1.0], [[0.0] * 8] * 3,
        target_tokens=3, source_tokens=3,
    )
    expected = map_content(adapter, source, plan)
    actual = map_content_layers(adapter, source, plan)
    for expected_layer, actual_layer in zip(expected.unbind(0), actual, strict=True):
        torch.testing.assert_close(actual_layer, expected_layer, rtol=2e-6, atol=2e-7)

    def reject_stack(*_args, **_kwargs):
        raise AssertionError("layerwise mapping stacked decoded layers")

    monkeypatch.setattr(torch, "stack", reject_stack)
    layers = map_content_layers(adapter, source, plan)
    assert len(layers) == 2
    assert all(layer.shape == (3, 4) for layer in layers)


def test_position_v2_distinguishes_equal_dense_alignment_by_edge_geometry():
    adapter = PositionAwareAdapter(1, 1, 1, 1, rank=2, residual_rank=1)
    with torch.no_grad():
        adapter.encoder.zero_()
        adapter.decoder.zero_()
        adapter.decoder[0, 0, 0] = 1.0
        adapter.residual_down.zero_()
        adapter.residual_up.zero_()
        adapter.film_shift_weight.zero_()
        adapter.film_shift_weight[0, 0, 0] = 1.0
    source = torch.zeros(1, 1, 1)
    base = _plan(
        [0, 1], [0, 0], [1.0, 1.0], [[0.0] * 8, [0.0] * 8],
        target_tokens=2, source_tokens=1,
    )
    distinct_geometry = _plan(
        [0, 1], [0, 0], [1.0, 1.0], [[0.0] * 8, [1.0] + [0.0] * 7],
        target_tokens=2, source_tokens=1,
    )
    assert torch.equal(base.to_dense(), distinct_geometry.to_dense())
    base_output = adapter(source, base)
    geometry_output = adapter(source, distinct_geometry)
    assert torch.equal(base_output, torch.zeros_like(base_output))
    assert geometry_output[0, 0, 0] == 0
    assert geometry_output[0, 1, 0] == 1


def test_position_v2_learns_synthetic_split_unavailable_to_dense_alignment():
    torch.manual_seed(103)
    adapter = PositionAwareAdapter(1, 1, 1, 1, rank=2, residual_rank=1)
    with torch.no_grad():
        adapter.encoder.zero_()
        adapter.decoder.zero_()
        adapter.decoder[0, 0, 0] = 1.0
        adapter.residual_down.zero_()
        adapter.residual_up.zero_()
    source = torch.zeros(1, 1, 1)
    plan = _plan(
        [0, 1], [0, 0], [1.0, 1.0], [[0.0] * 8, [1.0] + [0.0] * 7],
        target_tokens=2, source_tokens=1,
    )
    target = torch.tensor([[[-1.0], [1.0]]])
    optimizer = torch.optim.Adam(
        [adapter.film_shift_weight, adapter.film_shift_bias], lr=0.08
    )
    for _ in range(160):
        optimizer.zero_grad(set_to_none=True)
        loss = (adapter(source, plan) - target).square().mean()
        loss.backward()
        optimizer.step()
    assert (adapter(source, plan) - target).square().mean() < 1e-5
