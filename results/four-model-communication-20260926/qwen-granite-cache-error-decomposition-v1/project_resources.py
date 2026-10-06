"""Metadata-only resource projection for the fixed cache-error diagnostic."""

from __future__ import annotations

import math
import json
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any

CONFIG_SHA256 = "a13b1feeefe404136c70011f5438624a05c29ce1fa66831f3e9cd9c37a631393"
DATA_SHA256 = "27e09c16c59ebe45b5c342fe08df9ee90cbbfc8a40dfde15a815f2bc818e7012"
ACCEPTANCE_SHA256 = "cf15aafed5e8600c45c33c490f2cfcbe51ab87517590956d9b16f19f763c83c4"
COMPARISON_SHA256 = "84e3097f87afee12425726c0d0d367fb4b81697bcacd0ddb626211cebd5baa4e"
RESULT_SHA256 = "f264b85d2234128e358f48d816a981016b0045b4b4a39499d2075a7f81480d83"
ENDPOINTS = (
    "pure_kl_control_endpoint_03456",
    "direct_map_endpoint_03456",
)
FLAGS = {
    "quality_certified": False,
    "qualification_allowed": False,
    "route_qualified": False,
    "winner_selected": False,
    "promotion_allowed": False,
}
LAYERS = 40
CONTENT_WIDTH = 2048
COMPONENT_WIDTH = 1024
EXPECTED_CASES = 64
EXPECTED_RESOURCE_ROWS = 199
EXPECTED_METRIC_ROWS = 2 * 64 * 40 * 2
FP32_BYTES = 4
FP64_BYTES = 8
METADATA_BYTES_PER_METRIC_ROW = 1024
NUMPY_ARRAY_HEADER_BYTES_MAXIMUM = 256
NUMPY_ARRAYS_LIVE_MAXIMUM = 8


class ResourceProjectionError(ValueError):
    """Raised when accepted metadata or the fixed projection changes."""


def _metric_row_serialized_maximum() -> int:
    representative = {
        "layer": LAYERS - 1,
        "component": "value",
        "sse": -sys.float_info.max,
        "sst": sys.float_info.max,
        "normalized_error": -sys.float_info.max,
    }
    return len(
        json.dumps(representative, sort_keys=True, separators=(",", ":")).encode()
    )


def _flags(value: Mapping[str, Any], label: str) -> None:
    if any(value.get(key) is not expected for key, expected in FLAGS.items()):
        raise ResourceProjectionError(f"{label} flags changed")


def _binding(value: Any, *, sha256: str, label: str) -> Mapping[str, Any]:
    if (
        not isinstance(value, Mapping)
        or set(value) != {"path", "bytes", "sha256"}
        or value.get("sha256") != sha256
        or type(value.get("bytes")) is not int
        or value["bytes"] <= 0
        or not isinstance(value.get("path"), str)
        or not value["path"]
    ):
        raise ResourceProjectionError(f"{label} binding changed")
    return value


def _same_payload(left: Any, right: Any) -> bool:
    return (
        isinstance(left, Mapping)
        and isinstance(right, Mapping)
        and left.get("bytes") == right.get("bytes")
        and left.get("sha256") == right.get("sha256")
    )


def _positive_int(value: Any, label: str) -> int:
    if type(value) is not int or value <= 0:
        raise ResourceProjectionError(f"{label} must be a positive integer")
    return value


def _finite(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ResourceProjectionError(f"{label} must be finite")
    result = float(value)
    if not math.isfinite(result):
        raise ResourceProjectionError(f"{label} must be finite")
    return result


def project_resources(
    *,
    config: Mapping[str, Any],
    config_binding: Mapping[str, Any],
    data: Mapping[str, Any],
    data_binding: Mapping[str, Any],
    acceptance: Mapping[str, Any],
    acceptance_binding: Mapping[str, Any],
    comparison: Mapping[str, Any],
    comparison_binding: Mapping[str, Any],
    comparison_review: Mapping[str, Any],
    result: Mapping[str, Any],
    result_binding: Mapping[str, Any],
    native_manifest: Mapping[str, Any],
    native_manifest_binding: Mapping[str, Any],
    resources: Sequence[Mapping[str, Any]],
    resources_binding: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate accepted E metadata and project one-case-live diagnostic bounds.

    Every input is decoded metadata or an already established metadata binding.
    This function performs no file access, hashing, tensor load, network call, or GPU
    operation.
    """

    config_bound = _binding(config_binding, sha256=CONFIG_SHA256, label="config")
    data_bound = _binding(data_binding, sha256=DATA_SHA256, label="data")
    acceptance_bound = _binding(
        acceptance_binding, sha256=ACCEPTANCE_SHA256, label="acceptance"
    )
    comparison_bound = _binding(
        comparison_binding, sha256=COMPARISON_SHA256, label="comparison"
    )
    result_bound = _binding(result_binding, sha256=RESULT_SHA256, label="result")
    if (
        config.get("schema") != "qwen-granite-direct-map-quality-evaluation-config/v1"
        or config.get("data") != data_bound
        or config.get("timeout_seconds") != 600
        or config.get("inner_timeout_seconds") != 480
        or config.get("flags") != FLAGS
        or config_bound.get("sha256") != CONFIG_SHA256
    ):
        raise ResourceProjectionError("accepted evaluation config changed")

    if (
        acceptance.get("schema")
        != "qwen-granite-direct-map-quality-evaluation-independent-acceptance/v1"
        or acceptance.get("approved") is not True
        or acceptance.get("verdict")
        != "ACCEPT_VALID_DIRECT_MAP_QUALITY_EVALUATION_PHASE"
        or acceptance.get("config") != config_bound
        or acceptance.get("config_sha256") != CONFIG_SHA256
        or acceptance.get("result") != result_bound
        or acceptance.get("evaluation_rows") != 128
        or acceptance.get("resource_rows") != EXPECTED_RESOURCE_ROWS
        or acceptance.get("candidate_order") != list(ENDPOINTS)
        or acceptance.get("historical_tensor_files_rehashed") != 0
        or acceptance.get("all_native_parity_passed") is not True
        or acceptance.get("strict_zero_cleanup") is not True
    ):
        raise ResourceProjectionError("accepted evaluation prerequisite changed")
    _flags(acceptance, "acceptance")

    if (
        comparison.get("schema") != "qwen-granite-direct-map-quality-comparison/v1"
        or comparison.get("classification") != "DIRECT_MAP_NOT_SUPPORTED"
        or comparison.get("baseline") != ENDPOINTS[0]
        or comparison.get("candidate") != ENDPOINTS[1]
        or comparison.get("evaluation_rows") != 128
        or comparison.get("baseline_cumulative_updates") != 3456
        or comparison.get("candidate_cumulative_updates") != 3456
        or comparison.get("mechanism_identified") is not False
        or comparison.get("globally_optimal_layer_correspondence_demonstrated")
        is not False
    ):
        raise ResourceProjectionError("accepted negative comparison changed")
    _flags(comparison, "comparison")
    if (
        comparison_review.get("schema")
        != "qwen-granite-direct-map-quality-comparison-independent-review/v1"
        or comparison_review.get("approved") is not True
        or comparison_review.get("classification") != "DIRECT_MAP_NOT_SUPPORTED"
        or comparison_review.get("comparison") != comparison_bound
        or comparison_review.get("evaluation_acceptance") != acceptance_bound
        or not _same_payload(comparison_review.get("dev_data"), data_bound)
        or comparison_review.get("absolute_references_passed") is not False
        or comparison_review.get("exact_recomputation_matched") is not True
    ):
        raise ResourceProjectionError("comparison acceptance changed")
    _flags(comparison_review, "comparison review")

    if (
        result.get("schema") != "qwen-granite-direct-map-quality-evaluation-result/v1"
        or result.get("config_sha256") != CONFIG_SHA256
        or result.get("candidate_order") != list(ENDPOINTS)
        or result.get("evaluation_rows") != 128
        or result.get("native_references") != native_manifest_binding
        or result.get("resources") != resources_binding
        or result.get("strict_zero") is not True
        or result.get("training_performed") is not False
        or result.get("dev_evaluation_performed") is not True
    ):
        raise ResourceProjectionError("accepted evaluation result changed")
    _flags(result, "result")

    if (
        data.get("schema") != "qwen-granite-direct-map-quality-cases/v1"
        or data.get("validation_ids")
        != [case.get("id") for case in data.get("validation_cases", [])]
        or len(data.get("validation_cases", [])) != EXPECTED_CASES
        or data.get("selection_outcome_blind") is not True
        or data.get("tensor_values_read") is not False
        or data.get("model_forward_performed") is not False
        or data.get("network_used") is not False
        or data.get("gpu_used") is not False
    ):
        raise ResourceProjectionError("accepted E64 metadata changed")
    _flags(data, "data")

    cases = data["validation_cases"]
    case_ids = [case["id"] for case in cases]
    if len(set(case_ids)) != EXPECTED_CASES:
        raise ResourceProjectionError("E64 case identities changed")
    buckets = Counter(case.get("prefix_bucket") for case in cases)
    if buckets != {"approximately-256": 32, "approximately-512": 32}:
        raise ResourceProjectionError("E64 bucket counts changed")
    granite_tokens: list[int] = []
    qwen_tokens: list[int] = []
    target_hashes: dict[str, str] = {}
    for case in cases:
        render = case.get("render_checks")
        if not isinstance(render, Mapping):
            raise ResourceProjectionError("render metadata changed")
        granite = render.get("granite")
        qwen = render.get("qwen3")
        if not isinstance(granite, Mapping) or not isinstance(qwen, Mapping):
            raise ResourceProjectionError("model render metadata changed")
        granite_count = _positive_int(granite.get("prefix_tokens"), "Granite prefix")
        qwen_count = _positive_int(qwen.get("prefix_tokens"), "Qwen prefix")
        if (
            granite.get("prefix_ids", {}).get("count") != granite_count
            or qwen.get("prefix_ids", {}).get("count") != qwen_count
            or granite.get("target_ids", {}).get("count") != 64
        ):
            raise ResourceProjectionError("render token counts changed")
        granite_tokens.append(granite_count)
        qwen_tokens.append(qwen_count)
        target_hash = granite.get("target_ids", {}).get("sha256")
        if not isinstance(target_hash, str) or len(target_hash) != 64:
            raise ResourceProjectionError("target ID binding changed")
        target_hashes[case["id"]] = target_hash

    if (
        len(resources) != EXPECTED_RESOURCE_ROWS
        or acceptance.get("elapsed_seconds") != 279.2838089466095
    ):
        raise ResourceProjectionError("accepted resource evidence changed")
    numeric_resource_keys = (
        "allocated_bytes",
        "reserved_bytes",
        "peak_allocated_bytes",
        "peak_reserved_bytes",
        "own_bytes",
    )
    observed_maxima: dict[str, int] = {}
    for key in numeric_resource_keys:
        values = [_positive_int(row.get(key), f"resource {key}") for row in resources]
        observed_maxima[key] = max(values)
    rss_values = [
        _positive_int(row.get("host_memory", {}).get("process_rss_bytes"), "RSS")
        for row in resources
    ]
    observed_maxima["process_rss_bytes"] = max(rss_values)
    expected_observed = {
        "peak_allocated_bytes": 34_589_432_832,
        "peak_reserved_bytes": 35_525_754_880,
        "own_bytes": 36_236_689_408,
        "process_rss_bytes": 4_291_887_104,
    }
    if any(observed_maxima[key] != value for key, value in expected_observed.items()):
        raise ResourceProjectionError("accepted observed resource maxima changed")

    records = native_manifest.get("records")
    if (
        native_manifest.get("schema")
        != "qwen-granite-direct-map-quality-native-reference-manifest/v1"
        or not isinstance(records, list)
        or len(records) != EXPECTED_CASES
        or native_manifest.get("files") != EXPECTED_CASES
        or [record.get("case_id") for record in records] != case_ids
    ):
        raise ResourceProjectionError("native-logit reference inventory changed")
    _flags(native_manifest, "native manifest")
    for record in records:
        if (
            record.get("dtype") != "torch.float32"
            or record.get("shape") != [1, 64, 49159]
            or record.get("target_ids_sha256") != target_hashes[record["case_id"]]
            or not isinstance(record.get("file"), Mapping)
            or set(record["file"]) != {"path", "bytes", "sha256"}
        ):
            raise ResourceProjectionError(
                "native reference is not the accepted logit file"
            )

    maximum_granite_tokens = max(granite_tokens)
    maximum_qwen_tokens = max(qwen_tokens)
    if (
        maximum_granite_tokens != 711
        or sum(granite_tokens) != 31_242
        or maximum_qwen_tokens != 643
        or sum(qwen_tokens) != 26_127
    ):
        raise ResourceProjectionError("accepted E64 token projection changed")

    granite_content_bytes = LAYERS * maximum_granite_tokens * CONTENT_WIDTH * FP32_BYTES
    source_content_bytes = 36 * maximum_qwen_tokens * CONTENT_WIDTH * FP32_BYTES
    incremental_native_cache_and_content_bytes = 2 * granite_content_bytes
    fp64_accumulator_bytes = (
        maximum_granite_tokens * COMPONENT_WIDTH * 3 * FP64_BYTES
        + COMPONENT_WIDTH * FP64_BYTES
        + LAYERS * 2 * 3 * FP64_BYTES
        + NUMPY_ARRAYS_LIVE_MAXIMUM * NUMPY_ARRAY_HEADER_BYTES_MAXIMUM
    )
    fp32_cpu_transfer_bytes = maximum_granite_tokens * COMPONENT_WIDTH * FP32_BYTES
    metric_row_serialized_maximum = _metric_row_serialized_maximum()
    if metric_row_serialized_maximum > METADATA_BYTES_PER_METRIC_ROW:
        raise ResourceProjectionError("metric metadata row exceeds projected bound")
    metadata_bytes_maximum = EXPECTED_METRIC_ROWS * METADATA_BYTES_PER_METRIC_ROW
    incremental_live_bytes = incremental_native_cache_and_content_bytes
    cuda = config.get("cuda", {})
    projected_peak_allocated = (
        observed_maxima["peak_allocated_bytes"] + incremental_live_bytes
    )
    projected_peak_reserved = (
        observed_maxima["peak_reserved_bytes"] + incremental_live_bytes
    )
    projected_process_gpu = observed_maxima["own_bytes"] + incremental_live_bytes
    projected_rss = (
        observed_maxima["process_rss_bytes"]
        + source_content_bytes
        + granite_content_bytes
        + fp32_cpu_transfer_bytes
        + fp64_accumulator_bytes
        + metadata_bytes_maximum
    )
    if (
        projected_peak_allocated > cuda.get("allocator_limit_bytes", -1)
        or projected_peak_reserved > cuda.get("allocator_limit_bytes", -1)
        or projected_process_gpu > cuda.get("process_ceiling_bytes", -1)
        or projected_rss > cuda.get("process_rss_ceiling_bytes", -1)
    ):
        raise ResourceProjectionError(
            "fixed diagnostic projection exceeds accepted caps"
        )

    return {
        "schema": "qwen-granite-cache-error-decomposition-resource-projection/v1",
        "accepted_bindings": {
            "config": dict(config_bound),
            "data": dict(data_bound),
            "acceptance": dict(acceptance_bound),
            "comparison": dict(comparison_bound),
            "result": dict(result_bound),
            "native_references": dict(native_manifest_binding),
            "resources": dict(resources_binding),
        },
        "cases": EXPECTED_CASES,
        "candidate_order": list(ENDPOINTS),
        "metric_rows": EXPECTED_METRIC_ROWS,
        "maximum_granite_prefix_tokens": maximum_granite_tokens,
        "granite_prefix_tokens_total": sum(granite_tokens),
        "maximum_qwen_prefix_tokens": maximum_qwen_tokens,
        "qwen_prefix_tokens_total": sum(qwen_tokens),
        "granite_content_bytes_per_tensor_maximum": granite_content_bytes,
        "source_content_bytes_maximum": source_content_bytes,
        "incremental_native_cache_and_content_bytes": incremental_native_cache_and_content_bytes,
        "fp64_accumulator_bytes_maximum": fp64_accumulator_bytes,
        "numpy_arrays_live_maximum": NUMPY_ARRAYS_LIVE_MAXIMUM,
        "numpy_array_header_bytes_maximum": NUMPY_ARRAY_HEADER_BYTES_MAXIMUM,
        "fp32_cpu_transfer_bytes_maximum": fp32_cpu_transfer_bytes,
        "metadata_bytes_maximum": metadata_bytes_maximum,
        "metric_row_serialized_bytes_maximum": metric_row_serialized_maximum,
        "metric_row_projected_bytes_maximum": METADATA_BYTES_PER_METRIC_ROW,
        "observed_maxima": observed_maxima,
        "projected_maxima": {
            "peak_allocated_bytes": projected_peak_allocated,
            "peak_reserved_bytes": projected_peak_reserved,
            "process_gpu_bytes": projected_process_gpu,
            "process_rss_bytes": projected_rss,
        },
        "caps": {
            "allocator_limit_bytes": cuda["allocator_limit_bytes"],
            "process_ceiling_bytes": cuda["process_ceiling_bytes"],
            "process_rss_ceiling_bytes": cuda["process_rss_ceiling_bytes"],
            "disk_reserve_bytes": cuda["disk_reserve_bytes"],
            "outer_timeout_seconds": 600,
            "inner_timeout_seconds": 480,
        },
        "historical_tensor_files_hashed": 0,
        "tensor_files_created": 0,
        "network_used": False,
        "gpu_used": False,
    }


__all__ = ["ResourceProjectionError", "project_resources"]
