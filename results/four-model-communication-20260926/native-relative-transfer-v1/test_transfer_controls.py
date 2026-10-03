from __future__ import annotations

import importlib
import importlib.util
import sys
from pathlib import Path
from typing import Any

import pytest
import torch


HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location(
    "transfer_controls", HERE / "transfer_controls.py"
)
assert SPEC is not None and SPEC.loader is not None
controls = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(controls)

CORE = HERE.parents[2] / "research" / "router" / "research" / "real_kv_transfer"
sys.path.insert(0, str(CORE))
mesh_adapter = importlib.import_module("mesh_adapter")


def adapter() -> Any:
    return mesh_adapter.PositionAwareAdapter(
        source_layers=3,
        source_width=4,
        target_layers=2,
        target_width=5,
        rank=3,
        residual_rank=2,
    )


def test_resample_wrong_source_matches_linear_reference_without_mutation() -> None:
    source = torch.arange(2 * 3 * 4, dtype=torch.float64).reshape(2, 3, 4)
    before = source.clone()
    result, metadata = controls.resample_wrong_source(source, 5, torch)
    expected = torch.nn.functional.interpolate(
        source.float().permute(0, 2, 1),
        size=5,
        mode="linear",
        align_corners=False,
    ).permute(0, 2, 1)

    assert result.dtype == torch.float32
    assert result.shape == (2, 5, 4)
    assert torch.equal(result, expected)
    assert torch.equal(source, before)
    assert result.data_ptr() != source.data_ptr()
    assert metadata["method"] == "linear_interpolate_align_corners_false"
    assert metadata["source_tokens"] == 3
    assert metadata["target_source_tokens"] == 5


def test_same_length_wrong_source_is_identity_clone() -> None:
    source = torch.randn(2, 3, 4)
    result, metadata = controls.resample_wrong_source(source, 3, torch)
    assert torch.equal(result, source)
    assert result.data_ptr() != source.data_ptr()
    result[0, 0, 0] = 100
    assert source[0, 0, 0] != 100
    assert metadata["method"] == "identity_clone"


def test_physical_zero_is_float32_nonaliased_and_does_not_mutate() -> None:
    source = torch.randn(2, 3, 4, dtype=torch.float64)
    before = source.clone()
    zero, metadata = controls.physical_zero(source, torch)
    assert zero.dtype == torch.float32
    assert zero.shape == source.shape
    assert torch.count_nonzero(zero).item() == 0
    assert zero.data_ptr() != source.data_ptr()
    assert torch.equal(source, before)
    assert metadata["applied_before_adapter"] is True
    assert metadata["nonzero_values"] == 0


@pytest.mark.parametrize(
    "source,target,message",
    [
        (torch.ones(2, 3), 4, "shape"),
        (torch.ones(2, 3, 4, dtype=torch.long), 4, "floating"),
        (torch.full((2, 3, 4), float("nan")), 4, "finite"),
        (torch.ones(2, 3, 4), 0, "positive"),
    ],
)
def test_content_controls_reject_invalid_inputs(source, target: int, message: str) -> None:
    with pytest.raises(controls.TransferControlError, match=message):
        controls.resample_wrong_source(source, target, torch)


def test_untrained_control_copies_only_buffers_and_freezes_default_parameters() -> None:
    parent = adapter()
    with torch.no_grad():
        for index, (_name, parameter) in enumerate(parent.named_parameters(), 1):
            parameter.fill_(index + 0.25)
        parent.selected.copy_(torch.tensor([2, 1]))
        parent.x_mean.fill_(1.5)
        parent.x_scale.fill_(2.5)
        parent.y_mean.fill_(3.5)
        parent.y_scale.fill_(4.5)

    control, metadata = controls.build_untrained_control(
        parent, mesh_adapter.PositionAwareAdapter, torch
    )
    parent_buffers = dict(parent.named_buffers())
    control_buffers = dict(control.named_buffers())
    parent_parameters = dict(parent.named_parameters())
    control_parameters = dict(control.named_parameters())

    assert metadata["endpoint_parameters_copied"] is False
    assert metadata["normalization_sha256"]
    assert metadata["position_feature_schema"] == parent.position_feature_schema
    assert metadata["position_feature_width"] == parent.position_feature_width
    assert control.training is False
    assert all(not parameter.requires_grad for parameter in control.parameters())
    for name in controls.COPIED_BUFFERS:
        assert torch.equal(control_buffers[name], parent_buffers[name])
        assert control_buffers[name].data_ptr() != parent_buffers[name].data_ptr()
    for name in parent_parameters:
        assert control_parameters[name].data_ptr() != parent_parameters[name].data_ptr()
        assert control_parameters[name].dtype == torch.float32
        assert not torch.equal(control_parameters[name], parent_parameters[name])

    control.x_mean[0, 0, 0] = 77
    assert parent.x_mean[0, 0, 0] == 1.5


def test_untrained_control_is_seed_deterministic_without_changing_global_rng() -> None:
    parent = adapter()
    torch.manual_seed(123)
    before = torch.random.get_rng_state().clone()
    first, first_metadata = controls.build_untrained_control(
        parent, mesh_adapter.PositionAwareAdapter, torch, seed=44
    )
    after = torch.random.get_rng_state()
    second, second_metadata = controls.build_untrained_control(
        parent, mesh_adapter.PositionAwareAdapter, torch, seed=44
    )
    assert torch.equal(before, after)
    assert first_metadata["normalization_sha256"] == second_metadata["normalization_sha256"]
    for first_parameter, second_parameter in zip(
        first.parameters(), second.parameters(), strict=True
    ):
        assert torch.equal(first_parameter, second_parameter)


def test_untrained_control_rejects_unexpected_buffer_inventory() -> None:
    parent = adapter()
    parent.register_buffer("unexpected", torch.ones(1))
    with pytest.raises(controls.TransferControlError, match="buffer"):
        controls.build_untrained_control(
            parent, mesh_adapter.PositionAwareAdapter, torch
        )
