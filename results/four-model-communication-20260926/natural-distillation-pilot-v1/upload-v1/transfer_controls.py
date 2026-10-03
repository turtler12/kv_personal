"""Outcome-blind cache controls for native-relative transfer diagnostics."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from typing import Any


NORMALIZATION_BUFFERS = ("x_mean", "x_scale", "y_mean", "y_scale")
STRUCTURAL_BUFFERS = ("selected",)
COPIED_BUFFERS = STRUCTURAL_BUFFERS + NORMALIZATION_BUFFERS


class TransferControlError(ValueError):
    """Raised when a control cannot preserve the frozen cache geometry."""


def _validate_content(source: Any, torch: Any, *, name: str) -> tuple[int, int, int]:
    if getattr(source, "ndim", None) != 3:
        raise TransferControlError(f"{name} must have [layers,tokens,width] shape")
    shape = (int(source.shape[0]), int(source.shape[1]), int(source.shape[2]))
    if any(value <= 0 for value in shape):
        raise TransferControlError(f"{name} dimensions must be positive")
    if not source.is_floating_point():
        raise TransferControlError(f"{name} must use a floating dtype")
    if not bool(torch.isfinite(source).all()):
        raise TransferControlError(f"{name} must be finite")
    return shape


def resample_wrong_source(
    wrong_content: Any, target_source_tokens: int, torch: Any
) -> tuple[Any, dict[str, Any]]:
    """Resample mismatched source content to the receiver's source-token count."""

    layers, source_tokens, width = _validate_content(
        wrong_content, torch, name="wrong_content"
    )
    if (
        isinstance(target_source_tokens, bool)
        or not isinstance(target_source_tokens, int)
        or target_source_tokens <= 0
    ):
        raise TransferControlError("target_source_tokens must be a positive integer")
    content = wrong_content.detach().to(dtype=torch.float32)
    if source_tokens == target_source_tokens:
        result = content.clone()
        method = "identity_clone"
    else:
        result = torch.nn.functional.interpolate(
            content.permute(0, 2, 1),
            size=target_source_tokens,
            mode="linear",
            align_corners=False,
        ).permute(0, 2, 1).contiguous()
        method = "linear_interpolate_align_corners_false"
    if (
        tuple(result.shape) != (layers, target_source_tokens, width)
        or result.dtype != torch.float32
        or not bool(torch.isfinite(result).all())
        or result.data_ptr() == wrong_content.data_ptr()
    ):
        raise RuntimeError("wrong-source resampling violated its output invariant")
    return result, {
        "control": "mismatched_shuffled_source",
        "method": method,
        "source_shape": [layers, source_tokens, width],
        "result_shape": [layers, target_source_tokens, width],
        "source_tokens": source_tokens,
        "target_source_tokens": target_source_tokens,
        "dtype": "float32",
        "align_corners": False if method.startswith("linear_") else None,
        "input_mutated": False,
    }


def physical_zero(source: Any, torch: Any) -> tuple[Any, dict[str, Any]]:
    """Create a non-aliased, physically all-zero float32 source tensor."""

    shape = _validate_content(source, torch, name="source")
    result = torch.zeros_like(source, dtype=torch.float32, memory_format=torch.preserve_format)
    zero_count = int(torch.count_nonzero(result).item())
    if (
        tuple(result.shape) != shape
        or result.dtype != torch.float32
        or zero_count != 0
        or not bool(torch.isfinite(result).all())
        or result.data_ptr() == source.data_ptr()
    ):
        raise RuntimeError("physical-zero control violated its output invariant")
    return result, {
        "control": "physical_pre_adapter_source_zero",
        "method": "zeros_like_float32",
        "shape": list(shape),
        "dtype": "float32",
        "nonzero_values": zero_count,
        "applied_before_adapter": True,
        "input_mutated": False,
    }


def _tensor_digest(named_tensors: Mapping[str, Any]) -> str:
    digest = hashlib.sha256()
    for name in sorted(named_tensors):
        tensor = named_tensors[name].detach().cpu().contiguous()
        header = {
            "name": name,
            "shape": list(tensor.shape),
            "dtype": str(tensor.dtype),
        }
        digest.update(json.dumps(header, sort_keys=True, separators=(",", ":")).encode())
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def _dimensions(parent: Any) -> dict[str, int]:
    dimensions = getattr(parent, "dimensions", None)
    required = {
        "source_layers",
        "source_width",
        "target_layers",
        "target_width",
        "rank",
        "residual_rank",
    }
    if not isinstance(dimensions, Mapping) or set(dimensions) != required:
        raise TransferControlError("parent adapter dimensions are incomplete")
    result: dict[str, int] = {}
    for key in sorted(required):
        value = dimensions[key]
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise TransferControlError("parent adapter dimensions must be positive integers")
        result[key] = value
    return result


def build_untrained_control(
    parent: Any,
    adapter_class: Any,
    torch: Any,
    seed: int = 2026093004,
) -> tuple[Any, dict[str, Any]]:
    """Build a frozen default-init adapter with only endpoint normalization copied."""

    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise TransferControlError("seed must be a nonnegative integer")
    if not isinstance(parent, adapter_class):
        raise TransferControlError("parent must be an instance of adapter_class")
    dimensions = _dimensions(parent)
    parent_buffers = dict(parent.named_buffers())
    if set(parent_buffers) != set(COPIED_BUFFERS):
        raise TransferControlError(
            "adapter buffers differ from the explicit normalization/selection inventory"
        )
    parent_parameters = dict(parent.named_parameters())
    if not parent_parameters:
        raise TransferControlError("parent adapter has no parameters")
    if any(
        not parameter.is_floating_point()
        or not bool(torch.isfinite(parameter).all())
        for parameter in parent_parameters.values()
    ):
        raise TransferControlError("parent adapter parameters must be finite floating tensors")
    device = next(iter(parent_parameters.values())).device

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        control = adapter_class(**dimensions)
    control = control.to(device=device, dtype=torch.float32)
    control_buffers = dict(control.named_buffers())
    control_parameters = dict(control.named_parameters())
    if set(control_buffers) != set(COPIED_BUFFERS):
        raise TransferControlError("new adapter buffer inventory changed")
    if set(control_parameters) != set(parent_parameters) or any(
        tuple(control_parameters[name].shape) != tuple(parent_parameters[name].shape)
        for name in parent_parameters
    ):
        raise TransferControlError("new adapter parameter inventory differs from parent")

    parent_schema = getattr(parent, "position_feature_schema", None)
    control_schema = getattr(control, "position_feature_schema", None)
    parent_width = getattr(parent, "position_feature_width", None)
    control_width = getattr(control, "position_feature_width", None)
    if parent_schema is None or parent_schema != control_schema or parent_width != control_width:
        raise TransferControlError("position-feature class contract changed")

    with torch.no_grad():
        for name in COPIED_BUFFERS:
            source = parent_buffers[name]
            destination = control_buffers[name]
            if tuple(source.shape) != tuple(destination.shape):
                raise TransferControlError(f"buffer shape changed for {name}")
            destination.copy_(source.to(device=device, dtype=destination.dtype))

    buffer_no_alias = all(
        parent_buffers[name].data_ptr() != control_buffers[name].data_ptr()
        for name in COPIED_BUFFERS
    )
    parameter_no_alias = all(
        parent_parameters[name].data_ptr() != control_parameters[name].data_ptr()
        for name in parent_parameters
    )
    copied_equal = all(
        bool(
            torch.equal(
                control_buffers[name].detach().cpu(),
                parent_buffers[name]
                .detach()
                .cpu()
                .to(dtype=control_buffers[name].dtype),
            )
        )
        for name in COPIED_BUFFERS
    )
    if not buffer_no_alias or not parameter_no_alias or not copied_equal:
        raise RuntimeError("untrained control aliases or differs from copied buffer state")
    if any(
        parameter.dtype != torch.float32 or not bool(torch.isfinite(parameter).all())
        for parameter in control_parameters.values()
    ):
        raise RuntimeError("untrained control parameters must be finite float32 tensors")

    control.requires_grad_(False)
    control.eval()
    if control.training or any(parameter.requires_grad for parameter in control.parameters()):
        raise RuntimeError("untrained control must be frozen in evaluation mode")

    normalization = {name: control_buffers[name] for name in NORMALIZATION_BUFFERS}
    normalization_hash = _tensor_digest(normalization)
    if len(normalization_hash) != 64 or not all(
        character in "0123456789abcdef" for character in normalization_hash
    ):
        raise RuntimeError("normalization hash is invalid")
    return control, {
        "control": "frozen_untrained_mapper",
        "adapter_class": adapter_class.__name__,
        "dimensions": dimensions,
        "seed": seed,
        "dtype": "float32",
        "copied_buffers": list(COPIED_BUFFERS),
        "normalization_buffers": list(NORMALIZATION_BUFFERS),
        "normalization_sha256": normalization_hash,
        "buffer_values_equal": copied_equal,
        "buffer_storage_aliased": not buffer_no_alias,
        "parameter_storage_aliased": not parameter_no_alias,
        "endpoint_parameters_copied": False,
        "parameter_initialization": "adapter_class_default_initialization",
        "parameter_names": sorted(parent_parameters),
        "position_feature_schema": parent_schema,
        "position_feature_width": parent_width,
        "training": False,
        "all_parameters_frozen": True,
    }
