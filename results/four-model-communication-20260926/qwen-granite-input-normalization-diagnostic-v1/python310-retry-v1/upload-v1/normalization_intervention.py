"""Outcome-blind input-normalization intervention helpers.

The caller supplies exactly 32 aligned source-content captures and a factory for
fresh adapters.  This module never accepts target values, constructs an
optimizer, or reads a checkpoint file.  It strict-loads the caller-provided
common state independently into all three arms.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping, Sequence
from typing import Any

CALIBRATION_CASES = 32
MAXIMUM_TOKENS = 16_384
PER_DOCUMENT = 512
SCALE_FLOOR = 0.01
STATISTICS_DEVICE = "cpu"
SOURCE_LAYERS = 36
SOURCE_WIDTH = 2048
TARGET_LAYERS = 40
FEATURE_WIDTH = 4096
NORMALIZED_DEPTH_MAP = (
    0,
    1,
    2,
    3,
    4,
    4,
    5,
    6,
    7,
    8,
    9,
    10,
    11,
    12,
    13,
    13,
    14,
    15,
    16,
    17,
    18,
    19,
    20,
    21,
    22,
    22,
    23,
    24,
    25,
    26,
    27,
    28,
    29,
    30,
    31,
    31,
    32,
    33,
    34,
    35,
)
DIRECT_MAP = (
    0,
    4,
    7,
    7,
    8,
    9,
    9,
    9,
    9,
    9,
    12,
    22,
    22,
    22,
    22,
    22,
    22,
    22,
    22,
    22,
    22,
    22,
    22,
    22,
    22,
    27,
    27,
    27,
    27,
    27,
    27,
    27,
    27,
    27,
    27,
    27,
    27,
    27,
    30,
    35,
)
DIRECT_MAP_SHA256 = "2ff7d727acc096f666afd5fcad4b956732b4eced9d6d04860ab9cc95894369b9"
ARM_A = "original_map_original_stats"
ARM_B = "direct_map_original_stats"
ARM_C = "direct_map_recalibrated_x_stats"
CAPTURE_KEYS = {"case_id", "input_ids", "source"}


class NormalizationInterventionError(RuntimeError):
    """The frozen normalization-intervention contract was not satisfied."""


def _canonical_sha256(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _tensor_sha256(value: Any, torch: Any) -> str:
    detached = value.detach().contiguous().cpu()
    return hashlib.sha256(detached.view(torch.uint8).numpy().tobytes()).hexdigest()


def _tensor_record(value: Any, torch: Any) -> dict[str, Any]:
    return {
        "shape": list(value.shape),
        "dtype": str(value.dtype),
        "sha256": _tensor_sha256(value, torch),
    }


def _state_manifest(adapter: Any, torch: Any) -> dict[str, dict[str, Any]]:
    parameters = {name for name, _ in adapter.named_parameters()}
    buffers = {name for name, _ in adapter.named_buffers()}
    if parameters & buffers:
        raise NormalizationInterventionError("parameter and buffer names overlap")
    manifest = {}
    for name, value in adapter.state_dict().items():
        if name in parameters:
            kind = "parameter"
        elif name in buffers:
            kind = "buffer"
        else:
            raise NormalizationInterventionError(f"unclassified state entry: {name}")
        manifest[name] = {"kind": kind, **_tensor_record(value, torch)}
    return manifest


def _mapping_manifest(state: Mapping[str, Any], torch: Any) -> dict[str, Any]:
    return {name: _tensor_record(value, torch) for name, value in state.items()}


def _changed(
    before: Mapping[str, Mapping[str, Any]], after: Mapping[str, Mapping[str, Any]]
) -> list[str]:
    if before.keys() != after.keys():
        raise NormalizationInterventionError("state inventory changed")
    return [name for name in before if before[name] != after[name]]


def _validate_common_state(common_state: Mapping[str, Any], torch: Any) -> None:
    selected = common_state.get("selected")
    if (
        selected is None
        or selected.dtype != torch.int64
        or list(selected.shape) != [40]
        or tuple(int(item) for item in selected.detach().cpu().tolist())
        != NORMALIZED_DEPTH_MAP
    ):
        raise NormalizationInterventionError(
            "common selected state must be the normalized-depth int64 map"
        )
    if _canonical_sha256(list(DIRECT_MAP)) != DIRECT_MAP_SHA256:
        raise NormalizationInterventionError("frozen direct-map digest changed")


def _validate_captures(
    captures: Sequence[Mapping[str, Any]], torch: Any
) -> tuple[list[Mapping[str, Any]], list[str], list[str]]:
    if isinstance(captures, (str, bytes)) or len(captures) != CALIBRATION_CASES:
        raise NormalizationInterventionError("exactly 32 calibration captures required")
    ordered = list(captures)
    case_ids: list[str] = []
    input_digests: list[str] = []
    expected_device = torch.device(STATISTICS_DEVICE)
    for capture in ordered:
        if not isinstance(capture, Mapping) or set(capture) != CAPTURE_KEYS:
            raise NormalizationInterventionError(
                "calibration captures must contain only case_id, input_ids, and source"
            )
        case_id = capture["case_id"]
        input_ids = capture["input_ids"]
        source = capture["source"]
        if not isinstance(case_id, str) or not case_id:
            raise NormalizationInterventionError("calibration case ID changed")
        if (
            isinstance(input_ids, (str, bytes))
            or not isinstance(input_ids, Sequence)
            or not input_ids
            or any(type(token) is not int or token < 0 for token in input_ids)
        ):
            raise NormalizationInterventionError("calibration input IDs changed")
        if (
            not isinstance(source, torch.Tensor)
            or source.ndim != 3
            or source.shape[0] != SOURCE_LAYERS
            or source.shape[1] != len(input_ids)
            or source.shape[1] == 0
            or source.shape[2] != SOURCE_WIDTH
            or not source.is_floating_point()
            or source.device != expected_device
            or source.requires_grad
        ):
            raise NormalizationInterventionError("calibration source content changed")
        if not bool(torch.isfinite(source).all()):
            raise NormalizationInterventionError(
                "calibration source content is nonfinite"
            )
        case_ids.append(case_id)
        input_digests.append(_canonical_sha256(list(input_ids)))
    if len(set(case_ids)) != CALIBRATION_CASES:
        raise NormalizationInterventionError("calibration case IDs must be unique")
    if len(set(input_digests)) != CALIBRATION_CASES:
        raise NormalizationInterventionError(
            "calibration input ID sequences must be unique"
        )
    return ordered, case_ids, input_digests


def _sample_indices(token_count: int, *, torch: Any) -> Any:
    if type(token_count) is not int or token_count <= 0:
        raise NormalizationInterventionError("calibration token count changed")
    count = min(PER_DOCUMENT, token_count)
    return torch.linspace(
        0,
        token_count - 1,
        count,
        device=torch.device(STATISTICS_DEVICE),
    ).long()


def estimate_x_statistics(
    captures: Sequence[Mapping[str, Any]], *, torch: Any
) -> tuple[Any, Any, dict[str, Any]]:
    """Estimate direct-map input statistics from source content only.

    Sampling matches the historical initializer: each case contributes at most
    512 positions chosen by ``torch.linspace``.  Means and corrected standard
    deviations are computed in FP32 on the capture device.
    """

    ordered, case_ids, input_digests = _validate_captures(captures, torch)
    means = []
    scales = []
    sampled_rows: list[int] | None = None
    for source_layer in DIRECT_MAP:
        feature_rows = []
        current_rows = []
        for capture in ordered:
            source = capture["source"].detach()
            indices = _sample_indices(int(source.shape[1]), torch=torch)
            count = int(indices.numel())
            feature_rows.append(
                torch.cat(
                    (source[source_layer, indices], source[0, indices]), dim=-1
                ).float()
            )
            current_rows.append(count)
        if sampled_rows is None:
            sampled_rows = current_rows
        elif current_rows != sampled_rows:
            raise NormalizationInterventionError(
                "calibration sampling changed by layer"
            )
        features = torch.cat(feature_rows, dim=0)
        if not 2 <= features.shape[0] <= MAXIMUM_TOKENS:
            raise NormalizationInterventionError("calibration token bound changed")
        mean = features.mean(dim=0, keepdim=True)
        scale = features.std(dim=0, correction=1, keepdim=True).clamp_min(SCALE_FLOOR)
        if not bool(torch.isfinite(mean).all()) or not bool(
            torch.isfinite(scale).all()
        ):
            raise NormalizationInterventionError("calibration statistics are nonfinite")
        means.append(mean)
        scales.append(scale)
    x_mean = torch.stack(means, dim=0)
    x_scale = torch.stack(scales, dim=0)
    if x_mean.dtype != torch.float32 or x_scale.dtype != torch.float32:
        raise NormalizationInterventionError("calibration statistics must be FP32")
    assert sampled_rows is not None
    proof = {
        "schema": "qwen-granite-input-normalization-calibration-proof/v1",
        "outcome_blind_source_only": True,
        "case_count": CALIBRATION_CASES,
        "case_ids_in_order": case_ids,
        "input_ids_sha256_in_order": input_digests,
        "calibration_order_sha256": _canonical_sha256(
            list(zip(case_ids, input_digests, strict=True))
        ),
        "maximum_tokens": MAXIMUM_TOKENS,
        "per_document": PER_DOCUMENT,
        "sampled_rows_per_case": sampled_rows,
        "sampled_rows": sum(sampled_rows),
        "sampling": "torch.linspace-inclusive-fixed-order",
        "features": "cat(selected_source_layer,source_layer_0)",
        "selected_map_sha256": DIRECT_MAP_SHA256,
        "source_geometry": [SOURCE_LAYERS, "tokens", SOURCE_WIDTH],
        "source_width": SOURCE_WIDTH,
        "feature_width": FEATURE_WIDTH,
        "statistics_shape": [TARGET_LAYERS, 1, FEATURE_WIDTH],
        "statistics_device": STATISTICS_DEVICE,
        "statistics_dtype": "torch.float32",
        "std_correction": 1,
        "scale_floor": SCALE_FLOOR,
        "x_mean": _tensor_record(x_mean, torch),
        "x_scale": _tensor_record(x_scale, torch),
        "target_values_consumed": False,
    }
    return x_mean, x_scale, proof


def build_intervention_arms(
    adapter_factory: Callable[[], Any],
    common_state: Mapping[str, Any],
    captures: Sequence[Mapping[str, Any]],
    *,
    torch: Any,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build three independently strict-loaded, optimizer-free intervention arms."""

    _validate_common_state(common_state, torch)
    common_before = _mapping_manifest(common_state, torch)
    adapters = {
        ARM_A: adapter_factory(),
        ARM_B: adapter_factory(),
        ARM_C: adapter_factory(),
    }
    if len({id(adapter) for adapter in adapters.values()}) != 3:
        raise NormalizationInterventionError("adapter factory reused an arm instance")
    loaded = {}
    for arm, adapter in adapters.items():
        adapter.load_state_dict(common_state, strict=True)
        adapter.eval()
        for parameter in adapter.parameters():
            parameter.requires_grad_(False)
        if adapter.training or any(
            parameter.requires_grad for parameter in adapter.parameters()
        ):
            raise NormalizationInterventionError(
                "intervention arms must be frozen in evaluation mode"
            )
        if any(
            str(value.device) != STATISTICS_DEVICE
            for value in adapter.state_dict().values()
        ):
            raise NormalizationInterventionError("intervention arm device changed")
        buffers = dict(adapter.named_buffers())
        if (
            buffers.get("selected") is None
            or buffers["selected"].dtype != torch.int64
            or list(buffers["selected"].shape) != [TARGET_LAYERS]
            or buffers.get("x_mean") is None
            or buffers.get("x_scale") is None
            or buffers["x_mean"].dtype != torch.float32
            or buffers["x_scale"].dtype != torch.float32
            or list(buffers["x_mean"].shape) != [TARGET_LAYERS, 1, FEATURE_WIDTH]
            or list(buffers["x_scale"].shape) != [TARGET_LAYERS, 1, FEATURE_WIDTH]
        ):
            raise NormalizationInterventionError(
                "adapter normalization geometry changed"
            )
        loaded[arm] = _state_manifest(adapter, torch)
    if loaded[ARM_A] != loaded[ARM_B] or loaded[ARM_A] != loaded[ARM_C]:
        raise NormalizationInterventionError("strict-loaded arm states differ")

    for arm in (ARM_B, ARM_C):
        selected = dict(adapters[arm].named_buffers()).get("selected")
        if (
            selected is None
            or selected.dtype != torch.int64
            or list(selected.shape) != [40]
        ):
            raise NormalizationInterventionError("selected must be a [40] int64 buffer")
        with torch.no_grad():
            selected.copy_(
                torch.tensor(DIRECT_MAP, dtype=torch.int64, device=selected.device)
            )

    x_mean, x_scale, calibration = estimate_x_statistics(captures, torch=torch)
    treatment_buffers = dict(adapters[ARM_C].named_buffers())
    if set(("x_mean", "x_scale")) - treatment_buffers.keys():
        raise NormalizationInterventionError(
            "adapter input-normalization buffers changed"
        )
    if (
        treatment_buffers["x_mean"].dtype != torch.float32
        or treatment_buffers["x_scale"].dtype != torch.float32
        or str(treatment_buffers["x_mean"].device) != STATISTICS_DEVICE
        or str(treatment_buffers["x_scale"].device) != STATISTICS_DEVICE
        or list(treatment_buffers["x_mean"].shape) != [TARGET_LAYERS, 1, FEATURE_WIDTH]
        or list(treatment_buffers["x_scale"].shape) != [TARGET_LAYERS, 1, FEATURE_WIDTH]
        or treatment_buffers["x_mean"].shape != x_mean.shape
        or treatment_buffers["x_scale"].shape != x_scale.shape
    ):
        raise NormalizationInterventionError(
            "adapter input-normalization buffer contract changed"
        )
    with torch.no_grad():
        treatment_buffers["x_mean"].copy_(x_mean)
        treatment_buffers["x_scale"].copy_(x_scale)

    final = {arm: _state_manifest(adapter, torch) for arm, adapter in adapters.items()}
    changes = {
        ARM_A: _changed(loaded[ARM_A], final[ARM_A]),
        ARM_B: _changed(loaded[ARM_B], final[ARM_B]),
        ARM_C: _changed(loaded[ARM_C], final[ARM_C]),
        "direct_map_to_recalibrated": _changed(final[ARM_B], final[ARM_C]),
    }
    if changes != {
        ARM_A: [],
        ARM_B: ["selected"],
        ARM_C: ["selected", "x_mean", "x_scale"],
        "direct_map_to_recalibrated": ["x_mean", "x_scale"],
    }:
        raise NormalizationInterventionError(
            f"arm state change allowlist failed: {changes}"
        )
    if _mapping_manifest(common_state, torch) != common_before:
        raise NormalizationInterventionError("caller common state was mutated")
    parameter_names = [
        name for name, row in final[ARM_A].items() if row["kind"] == "parameter"
    ]
    if any(
        final[arm][name] != final[ARM_A][name]
        for arm in (ARM_B, ARM_C)
        for name in parameter_names
    ):
        raise NormalizationInterventionError("arm parameter weights changed")
    selected_entry_unchanged_layers = [
        layer
        for layer, (original, direct) in enumerate(
            zip(NORMALIZED_DEPTH_MAP, DIRECT_MAP, strict=True)
        )
        if original == direct
    ]
    x_mean_changed_layers = [
        layer
        for layer in range(40)
        if _tensor_sha256(adapters[ARM_A].x_mean[layer], torch)
        != _tensor_sha256(adapters[ARM_C].x_mean[layer], torch)
    ]
    x_scale_changed_layers = [
        layer
        for layer in range(40)
        if _tensor_sha256(adapters[ARM_A].x_scale[layer], torch)
        != _tensor_sha256(adapters[ARM_C].x_scale[layer], torch)
    ]

    proof = {
        "schema": "qwen-granite-input-normalization-intervention-proof/v1",
        "strict_common_state_loaded_independently": True,
        "common_state_unchanged": True,
        "optimizer_constructed": False,
        "statistics_device": STATISTICS_DEVICE,
        "arms_evaluation_mode": all(
            not adapter.training for adapter in adapters.values()
        ),
        "all_parameters_frozen": all(
            not parameter.requires_grad
            for adapter in adapters.values()
            for parameter in adapter.parameters()
        ),
        "arm_order": [ARM_A, ARM_B, ARM_C],
        "changed_state_entries": changes,
        "allowed_changed_state_entries": {
            ARM_A: [],
            ARM_B: ["selected"],
            ARM_C: ["selected", "x_mean", "x_scale"],
        },
        "all_parameter_weights_unchanged": True,
        "direct_map_shared_by_arms_b_and_c": final[ARM_B]["selected"]
        == final[ARM_C]["selected"],
        "selected_entry_unchanged_layers": selected_entry_unchanged_layers,
        "selected_entry_changed_layers": [
            layer for layer in range(40) if layer not in selected_entry_unchanged_layers
        ],
        "recalibrated_x_mean_changed_layers": x_mean_changed_layers,
        "recalibrated_x_scale_changed_layers": x_scale_changed_layers,
        "normalization_changes_extend_beyond_map_changed_layers": bool(
            set(x_mean_changed_layers + x_scale_changed_layers)
            & set(selected_entry_unchanged_layers)
        ),
        "arm_a_to_c_jointly_changes_map_and_input_statistics": True,
        "calibration": calibration,
        "arm_state_manifests": final,
    }
    return adapters, proof
