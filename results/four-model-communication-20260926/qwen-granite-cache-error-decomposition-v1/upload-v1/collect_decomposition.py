"""Metadata-only collector and replay validator for cache-error decomposition."""

from __future__ import annotations

import argparse
import base64
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import stat
import subprocess
from typing import Any, Mapping, Sequence, cast

FLAGS = {
    "quality_certified": False,
    "qualification_allowed": False,
    "route_qualified": False,
    "promotion_allowed": False,
    "winner_selected": False,
}
RUNTIME_PYTHON = "/home/ubuntu/model-mesh-20260926/runtime/bin/python"
REMOTE_ROOT = (
    "/home/ubuntu/model-mesh-20260926/qwen-granite-cache-error-decomposition-v1"
)
REMOTE_LAUNCHER = REMOTE_ROOT + "/code-v1/launch_evaluation.py"
ACCEPTED_CONFIG_SHA256 = (
    "a13b1feeefe404136c70011f5438624a05c29ce1fa66831f3e9cd9c37a631393"
)
ACCEPTED_DATA_SHA256 = (
    "27e09c16c59ebe45b5c342fe08df9ee90cbbfc8a40dfde15a815f2bc818e7012"
)
ACCEPTED_PHYSICAL_SHA256 = (
    "43de5c37bf03ef8bfd9eb81734603492cfcd21de78f59863b3c0a5cb572f6808"
)
TARGET_MODEL_ARTIFACTS_SHA256 = (
    "696ec44a0e05f3f599c9157a9daa70e5d08fa2a5723a5bf69e08020f9b121e0a"
)
ENDPOINT_MANIFESTS = {
    "pure_kl_control_endpoint_03456": "a4c84d92210a2b8f1f651e0dd103d185cbad06894b5a661d171a4916445c468d",
    "direct_map_endpoint_03456": "9afd9c55ef95f21e707526498e5fbf35d05aef0fa29d91224c3c80b557f7c0ec",
}
PARITY_KL_MAXIMUM = 1e-5
PARITY_NLL_DELTA_MAXIMUM = 1e-4
ENDPOINTS = (
    "pure_kl_control_endpoint_03456",
    "direct_map_endpoint_03456",
)
PRODUCER_FILES = (
    "RUN.json",
    "admission.json",
    "runtime-controls.json",
    "resources.jsonl",
    "model-before.json",
    "model-after.json",
    "decomposition/pure_kl_control_endpoint_03456-cases.jsonl",
    "decomposition/direct_map_endpoint_03456-cases.jsonl",
    "decomposition/summary.json",
    "decomposition/pure_kl_control_endpoint_03456-adapter-frozen.json",
    "decomposition/direct_map_endpoint_03456-adapter-frozen.json",
    "source-identities.json",
    "checkpoint-identities.json",
    "native_reference-identities.json",
    "cleanup.json",
    "result.json",
    "WORK-COMPLETE.json",
)
TRANSPORT_FILES = (
    "dispatch.json",
    "monitor-launch.json",
    "monitor.log",
    "launch.json",
    "run.log",
    "exit.json",
)
JSONL_FILES = {
    "run-v1/resources.jsonl",
    *(f"run-v1/decomposition/{endpoint}-cases.jsonl" for endpoint in ENDPOINTS),
}
EXPECTED_RESOURCE_STAGES = (
    "target-model-loaded",
    f"endpoint-{ENDPOINTS[0]}-loaded",
    *(f"case-{index:03d}-complete" for index in range(1, 65)),
    f"endpoint-{ENDPOINTS[0]}-complete",
    f"endpoint-{ENDPOINTS[1]}-loaded",
    *(f"case-{index:03d}-complete" for index in range(65, 129)),
    f"endpoint-{ENDPOINTS[1]}-complete",
    "completed",
)


class DecompositionCollectionError(ValueError):
    """Raised when decomposition evidence or physical closure changes."""


def _validate_config(config: Mapping[str, Any], root: Path) -> None:
    top = {
        "schema",
        "worker_id",
        "seed",
        "reference_evaluation_driver",
        "accepted_evaluation",
        "proposal",
        "proposal_review",
        "resource_projection",
        "resource_projection_review",
        "code",
        "cuda",
        "lock",
        "output_root",
        "timeout_seconds",
        "inner_timeout_seconds",
        "flags",
    }
    if (
        set(config) != top
        or config.get("schema") != "qwen-granite-cache-error-decomposition-config/v1"
        or config.get("worker_id") != "gh200"
        or config.get("seed") != 2026100222
        or config.get("timeout_seconds") != 600
        or config.get("inner_timeout_seconds") != 480
        or config.get("flags") != FLAGS
        or Path(config.get("output_root", "")) != root
        or set(config.get("accepted_evaluation", {}))
        != {
            "config",
            "acceptance",
            "physical_closure",
            "comparison",
            "comparison_review",
        }
        or set(config.get("code", {})) != {"driver", "launcher", "collector", "metrics"}
        or config.get("code", {}).get("launcher", {}).get("path") != REMOTE_LAUNCHER
    ):
        raise DecompositionCollectionError("config collection contract changed")
    records = [
        config["reference_evaluation_driver"],
        config["proposal"],
        config["proposal_review"],
        config["resource_projection"],
        config["resource_projection_review"],
        *config["accepted_evaluation"].values(),
        *config["code"].values(),
    ]
    if any(
        not isinstance(record, Mapping)
        or set(record) != {"path", "bytes", "sha256"}
        or type(record.get("bytes")) is not int
        or record["bytes"] <= 0
        or not isinstance(record.get("path"), str)
        or not isinstance(record.get("sha256"), str)
        or len(record["sha256"]) != 64
        for record in records
    ):
        raise DecompositionCollectionError("config binding shape changed")


def _finite(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise DecompositionCollectionError(f"{label} is not numeric")
    result = float(value)
    if not math.isfinite(result):
        raise DecompositionCollectionError(f"{label} is not finite")
    return result


def _false(value: Mapping[str, Any], label: str) -> None:
    if any(value.get(key) is not expected for key, expected in FLAGS.items()):
        raise DecompositionCollectionError(f"{label} flags changed")


def _binding(raw: bytes, path: str) -> dict[str, Any]:
    return {
        "path": path,
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def _read_regular(path: Path) -> bytes:
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode):
            raise DecompositionCollectionError(f"not a regular file: {path}")
        with os.fdopen(descriptor, "rb", closefd=False) as stream:
            raw = stream.read()
        after = os.fstat(descriptor)
        current = path.lstat()

        def identity(item: os.stat_result) -> tuple[int, int, int, int]:
            return item.st_dev, item.st_ino, item.st_size, item.st_mtime_ns

        if identity(before) != identity(after) or identity(after) != identity(current):
            raise DecompositionCollectionError(f"file identity changed: {path}")
        return raw
    finally:
        os.close(descriptor)


def _decode_json(raw: bytes, label: str) -> Mapping[str, Any]:
    try:
        value = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise DecompositionCollectionError(f"{label} is not JSON") from error
    if not isinstance(value, Mapping):
        raise DecompositionCollectionError(f"{label} is not an object")
    return value


def _decode_jsonl(raw: bytes, label: str) -> list[Mapping[str, Any]]:
    rows = []
    for index, line in enumerate(raw.splitlines()):
        rows.append(_decode_json(line, f"{label}[{index}]"))
    return rows


def _snapshot(relative: str, raw: bytes) -> dict[str, Any]:
    return {
        "name": relative,
        "binding": _binding(raw, relative),
        "raw_base64": base64.b64encode(raw).decode("ascii"),
    }


def _context_snapshot(
    name: str, raw: bytes, binding: Mapping[str, Any]
) -> dict[str, Any]:
    if binding != _binding(raw, str(binding.get("path", ""))):
        raise DecompositionCollectionError("accepted context binding changed")
    return {
        "name": name,
        "binding": dict(binding),
        "raw_base64": base64.b64encode(raw).decode("ascii"),
    }


def _unpack_context(
    records: Any, config: Mapping[str, Any]
) -> tuple[
    list[Mapping[str, Any]],
    Mapping[str, Any],
    dict[str, Mapping[str, Any]],
]:
    if not isinstance(records, list) or len(records) != 5:
        raise DecompositionCollectionError("accepted context inventory changed")
    values: dict[str, tuple[Mapping[str, Any], Mapping[str, Any]]] = {}
    for record in records:
        if not isinstance(record, Mapping) or set(record) != {
            "name",
            "binding",
            "raw_base64",
        }:
            raise DecompositionCollectionError("accepted context record changed")
        try:
            raw = base64.b64decode(record["raw_base64"], validate=True)
        except (TypeError, ValueError) as error:
            raise DecompositionCollectionError(
                "accepted context base64 changed"
            ) from error
        binding = record["binding"]
        if not isinstance(binding, Mapping) or binding != _binding(
            raw, str(binding.get("path", ""))
        ):
            raise DecompositionCollectionError("accepted context binding changed")
        values[str(record["name"])] = (_decode_json(raw, str(record["name"])), binding)
    if set(values) != {
        "accepted_evaluation_config",
        "accepted_data",
        "accepted_physical_closure",
        "pure_kl_control_endpoint_03456_metadata",
        "direct_map_endpoint_03456_metadata",
    }:
        raise DecompositionCollectionError("accepted context names changed")
    accepted_config, accepted_config_binding = values["accepted_evaluation_config"]
    data, data_binding = values["accepted_data"]
    accepted_physical, accepted_physical_binding = values["accepted_physical_closure"]
    endpoint_metadata = {
        endpoint: values[f"{endpoint}_metadata"] for endpoint in ENDPOINTS
    }
    if (
        accepted_config_binding != config["accepted_evaluation"]["config"]
        or accepted_config_binding.get("sha256") != ACCEPTED_CONFIG_SHA256
        or data_binding != accepted_config.get("data")
        or data_binding.get("sha256") != ACCEPTED_DATA_SHA256
        or accepted_physical_binding
        != config["accepted_evaluation"]["physical_closure"]
        or accepted_physical_binding.get("sha256") != ACCEPTED_PHYSICAL_SHA256
        or accepted_physical.get("schema")
        != "qwen-granite-direct-map-quality-evaluation-physical-closure/v1"
        or accepted_physical.get("verdict")
        != "PASS_DIRECT_MAP_QUALITY_EVALUATION_PHYSICAL_CLOSURE"
        or accepted_physical.get("config", {}).get("sha256")
        != accepted_config_binding.get("sha256")
        or accepted_physical.get("config", {}).get("bytes")
        != accepted_config_binding.get("bytes")
        or accepted_physical.get("contains_tensors") is not False
        or accepted_physical.get("historical_source_files_rehashed") != 0
        or accepted_physical.get("historical_checkpoint_files_rehashed") != 0
        or accepted_physical.get("new_native_reference_files_rehashed") != 64
        or accepted_config.get("parity")
        != {
            "kl_maximum": PARITY_KL_MAXIMUM,
            "nll_delta_maximum": PARITY_NLL_DELTA_MAXIMUM,
            "argmax_matches": 64,
        }
        or data.get("schema") != "qwen-granite-direct-map-quality-cases/v1"
        or data.get("validation_ids")
        != [case.get("id") for case in data.get("validation_cases", [])]
        or len(data.get("validation_cases", [])) != 64
    ):
        raise DecompositionCollectionError("accepted E64 context changed")
    endpoint_manifests: dict[str, Mapping[str, Any]] = {}
    for endpoint, (metadata, binding) in endpoint_metadata.items():
        accepted_key = f"{endpoint}_metadata"
        manifest = metadata.get("adapter_manifest")
        if (
            binding != accepted_config.get(accepted_key)
            or not isinstance(manifest, Mapping)
            or manifest.get("manifest_sha256") != ENDPOINT_MANIFESTS[endpoint]
        ):
            raise DecompositionCollectionError("accepted endpoint metadata changed")
        endpoint_manifests[endpoint] = manifest
    _false(accepted_physical, "accepted physical closure")
    return data["validation_cases"], accepted_physical, endpoint_manifests


def _unpack(metadata: Mapping[str, Any]) -> dict[str, bytes]:
    records = metadata.get("files")
    if not isinstance(records, list):
        raise DecompositionCollectionError("collection file records changed")
    payloads: dict[str, bytes] = {}
    for record in records:
        if not isinstance(record, Mapping) or set(record) != {
            "name",
            "binding",
            "raw_base64",
        }:
            raise DecompositionCollectionError("collection file record changed")
        name = record["name"]
        if not isinstance(name, str) or name in payloads:
            raise DecompositionCollectionError("collection file name changed")
        try:
            raw = base64.b64decode(record["raw_base64"], validate=True)
        except (TypeError, ValueError) as error:
            raise DecompositionCollectionError("collection base64 changed") from error
        if record["binding"] != _binding(raw, name):
            raise DecompositionCollectionError("collection binding changed")
        payloads[name] = raw
    return payloads


def _validate_metric_rows(
    rows: Any,
) -> dict[tuple[int, str], tuple[float, float, float]]:
    if not isinstance(rows, list) or len(rows) != 80:
        raise DecompositionCollectionError("case metric inventory changed")
    keys: set[tuple[int, str]] = set()
    indexed: dict[tuple[int, str], tuple[float, float, float]] = {}
    for row in rows:
        if not isinstance(row, Mapping) or set(row) != {
            "layer",
            "component",
            "sse",
            "sst",
            "normalized_error",
        }:
            raise DecompositionCollectionError("metric row shape changed")
        layer, component = row["layer"], row["component"]
        if (
            type(layer) is not int
            or not 0 <= layer < 40
            or component not in {"key", "value"}
        ):
            raise DecompositionCollectionError("metric coordinate changed")
        sse = _finite(row["sse"], "metric sse")
        sst = _finite(row["sst"], "metric sst")
        normalized = _finite(row["normalized_error"], "normalized error")
        if sse < 0 or sst <= 0 or normalized != sse / sst:
            raise DecompositionCollectionError("metric arithmetic changed")
        keys.add((layer, component))
        indexed[(layer, component)] = (sse, sst, normalized)
    if keys != {
        (layer, component) for layer in range(40) for component in ("key", "value")
    }:
        raise DecompositionCollectionError("metric coordinate inventory changed")
    return indexed


def _validate_summary_buckets(value: Any) -> None:
    if not isinstance(value, Mapping) or set(value) != {
        "approximately-256",
        "approximately-512",
    }:
        raise DecompositionCollectionError("summary buckets changed")
    expected_coordinates = [
        (layer, component) for layer in range(40) for component in ("key", "value")
    ]
    for bucket in ("approximately-256", "approximately-512"):
        rows = value[bucket]
        if not isinstance(rows, list) or len(rows) != 80:
            raise DecompositionCollectionError("summary bucket rows changed")
        coordinates = []
        for row in rows:
            if not isinstance(row, Mapping) or set(row) != {
                "layer",
                "component",
                "endpoints",
                "mean_direct_minus_control",
                "strict_direct_improvements",
                "paired_cases",
            }:
                raise DecompositionCollectionError("summary row shape changed")
            coordinates.append((row["layer"], row["component"]))
            endpoints = row["endpoints"]
            if not isinstance(endpoints, Mapping) or set(endpoints) != set(ENDPOINTS):
                raise DecompositionCollectionError("summary endpoints changed")
            for endpoint in ENDPOINTS:
                aggregate = endpoints[endpoint]
                if not isinstance(aggregate, Mapping) or set(aggregate) != {
                    "mean_normalized_error",
                    "pooled_sse_over_sst",
                    "sum_sse",
                    "sum_sst",
                }:
                    raise DecompositionCollectionError("summary aggregate changed")
                mean = _finite(aggregate["mean_normalized_error"], "summary mean error")
                pooled = _finite(
                    aggregate["pooled_sse_over_sst"], "summary pooled error"
                )
                sum_sse = _finite(aggregate["sum_sse"], "summary sum sse")
                sum_sst = _finite(aggregate["sum_sst"], "summary sum sst")
                if (
                    mean < 0
                    or sum_sse < 0
                    or sum_sst <= 0
                    or pooled != sum_sse / sum_sst
                ):
                    raise DecompositionCollectionError("summary arithmetic changed")
            if (
                not math.isfinite(
                    _finite(row["mean_direct_minus_control"], "summary paired delta")
                )
                or type(row["strict_direct_improvements"]) is not int
                or not 0 <= row["strict_direct_improvements"] <= 32
                or row["paired_cases"] != 32
            ):
                raise DecompositionCollectionError("summary paired evidence changed")
        if coordinates != expected_coordinates:
            raise DecompositionCollectionError("summary coordinate order changed")


def _id_digest(value: Any) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


def _token_ids(value: Any, count: int, label: str) -> list[int]:
    if (
        not isinstance(value, list)
        or len(value) != count
        or any(type(item) is not int or item < 0 for item in value)
    ):
        raise DecompositionCollectionError(f"{label} token IDs changed")
    return value


def _validate_trace(
    value: Any,
    *,
    purpose: str,
    prefix_tokens: int,
    input_ids_sha256: str,
    launch_pid: int,
    native_prefix: bool,
) -> None:
    keys = {
        "cache_present",
        "cache_seq_length",
        "generated_native_prefix",
        "input_ids_sha256",
        "input_tokens",
        "model_artifacts_sha256",
        "model_id",
        "prefix_tokens_forwarded",
        "process_id",
        "purpose",
        "used_native_prefix",
    }
    if (
        not isinstance(value, list)
        or len(value) != 1
        or not isinstance(value[0], Mapping)
    ):
        raise DecompositionCollectionError("forward trace inventory changed")
    row = value[0]
    expected_input_tokens = prefix_tokens if native_prefix else 64
    if (
        set(row) != keys
        or row.get("purpose") != purpose
        or row.get("model_id") != "granite"
        or row.get("process_id") != launch_pid
        or row.get("input_tokens") != expected_input_tokens
        or row.get("input_ids_sha256") != input_ids_sha256
        or row.get("model_artifacts_sha256") != TARGET_MODEL_ARTIFACTS_SHA256
        or row.get("cache_present") is not (not native_prefix)
        or row.get("cache_seq_length") != (0 if native_prefix else prefix_tokens)
        or row.get("prefix_tokens_forwarded") != (prefix_tokens if native_prefix else 0)
        or row.get("used_native_prefix") is not native_prefix
        or row.get("generated_native_prefix") is not native_prefix
    ):
        raise DecompositionCollectionError("forward trace changed")


def _validate_case(
    row: Mapping[str, Any],
    endpoint: str,
    expected_case: Mapping[str, Any],
    launch_pid: int,
) -> tuple[
    str,
    int,
    Mapping[str, Any],
    dict[tuple[int, str], tuple[float, float, float]],
]:
    expected = {
        "case_id",
        "article_sha256",
        "endpoint",
        "prefix_tokens",
        "metric_rows",
        "native",
        "mapped_correct_source",
        "physical_source_zero",
        "wrong_source_rerun",
        "seeded_control_rerun",
        "efficacy_metrics_computed",
        *FLAGS,
    }
    render = expected_case.get("render_checks", {}).get("granite", {})
    qwen = expected_case.get("render_checks", {}).get("qwen3", {})
    if set(row) != expected or row.get("endpoint") != endpoint:
        raise DecompositionCollectionError("case row shape changed")
    _false(row, "case")
    case_id = row.get("case_id")
    article = row.get("article_sha256")
    prefix = row.get("prefix_tokens")
    if (
        case_id != expected_case.get("id")
        or article != expected_case.get("article_sha256")
        or prefix != render.get("prefix_tokens")
        or render.get("prefix_ids", {}).get("count") != prefix
        or render.get("continuation_ids", {}).get("count") != 65
        or render.get("target_ids", {}).get("count") != 64
        or row.get("wrong_source_rerun") is not False
        or row.get("seeded_control_rerun") is not False
        or row.get("efficacy_metrics_computed") is not False
    ):
        raise DecompositionCollectionError("case identity/control changed")
    case_id = cast(str, case_id)
    prefix = cast(int, prefix)
    metric_index = _validate_metric_rows(row["metric_rows"])
    native = row.get("native")
    mapped = row.get("mapped_correct_source")
    zero = row.get("physical_source_zero")
    if not all(isinstance(value, Mapping) for value in (native, mapped, zero)):
        raise DecompositionCollectionError("case trace evidence changed")
    native = cast(Mapping[str, Any], native)
    mapped = cast(Mapping[str, Any], mapped)
    zero = cast(Mapping[str, Any], zero)
    if (
        set(native)
        != {
            "prefix_trace",
            "prefix_proof",
            "suffix_trace",
            "suffix_proof",
            "parity",
            "frozen_reference",
        }
        or set(mapped) != {"source_case_id", "suffix_trace", "suffix_proof"}
        or set(zero)
        != {"source_case_id", "control_proof", "suffix_trace", "suffix_proof"}
    ):
        raise DecompositionCollectionError("case evidence fields changed")
    parity = native.get("parity")
    prefix_proof = native.get("prefix_proof")
    native_suffix = native.get("suffix_proof")
    mapped_suffix = mapped.get("suffix_proof")
    zero_suffix = zero.get("suffix_proof")
    zero_proof = zero.get("control_proof")
    if (
        not isinstance(parity, Mapping)
        or set(parity) != {"kl", "nll_delta", "argmax_matches", "passed"}
        or parity.get("passed") is not True
        or abs(_finite(parity.get("kl"), "native parity KL")) > PARITY_KL_MAXIMUM
        or not isinstance(parity.get("argmax_matches"), int)
        or parity["argmax_matches"] != 64
        or not isinstance(prefix_proof, Mapping)
        or not isinstance(native_suffix, Mapping)
        or not isinstance(native.get("frozen_reference"), Mapping)
        or set(native["frozen_reference"]) != {"path", "bytes", "sha256"}
        or not isinstance(mapped_suffix, Mapping)
        or not isinstance(zero_proof, Mapping)
        or not isinstance(zero_suffix, Mapping)
    ):
        raise DecompositionCollectionError("native parity failed")
    if (
        abs(_finite(parity.get("nll_delta"), "native parity NLL delta"))
        > PARITY_NLL_DELTA_MAXIMUM
    ):
        raise DecompositionCollectionError("native parity failed")
    if set(prefix_proof) != {
        "input_tokens",
        "consumed_input_ids",
        "input_ids_sha256",
        "resulting_cache_tokens",
    }:
        raise DecompositionCollectionError("native prefix proof changed")
    prefix_ids = _token_ids(prefix_proof["consumed_input_ids"], prefix, "prefix")
    if (
        prefix_proof.get("input_tokens") != prefix
        or prefix_proof.get("resulting_cache_tokens") != prefix
        or prefix_proof.get("input_ids_sha256") != _id_digest([prefix_ids])
        or render.get("prefix_ids", {}).get("sha256") != _id_digest(prefix_ids)
    ):
        raise DecompositionCollectionError("native prefix proof changed")
    suffix_proofs = (native_suffix, mapped_suffix, zero_suffix)
    first_suffix = dict(native_suffix)
    if any(dict(proof) != first_suffix for proof in suffix_proofs):
        raise DecompositionCollectionError("cached suffix proofs diverged")
    if set(native_suffix) != {
        "execution_kind",
        "prefix_tokens",
        "cache_tokens_consumed",
        "input_tokens",
        "consumed_input_ids",
        "input_ids_sha256",
        "target_ids",
        "target_ids_sha256",
        "scored_tokens",
    }:
        raise DecompositionCollectionError("cached suffix proof changed")
    consumed = _token_ids(native_suffix["consumed_input_ids"], 64, "suffix input")
    targets = _token_ids(native_suffix["target_ids"], 64, "target")
    continuation = [consumed[0], *targets]
    if (
        consumed[1:] != targets[:-1]
        or native_suffix.get("execution_kind") != "cached_suffix"
        or native_suffix.get("prefix_tokens") != prefix
        or native_suffix.get("cache_tokens_consumed") != prefix
        or native_suffix.get("input_tokens") != 64
        or native_suffix.get("scored_tokens") != 64
        or native_suffix.get("input_ids_sha256") != _id_digest([consumed])
        or native_suffix.get("target_ids_sha256") != _id_digest([targets])
        or render.get("continuation_ids", {}).get("sha256") != _id_digest(continuation)
        or render.get("target_ids", {}).get("sha256") != _id_digest(targets)
    ):
        raise DecompositionCollectionError("cached suffix proof changed")
    _validate_trace(
        native["prefix_trace"],
        purpose="native_prefix",
        prefix_tokens=prefix,
        input_ids_sha256=prefix_proof["input_ids_sha256"],
        launch_pid=launch_pid,
        native_prefix=True,
    )
    for evidence, purpose in (
        (native, "native_cached"),
        (mapped, "mapped_correct_source"),
        (zero, "physical_source_zero"),
    ):
        _validate_trace(
            evidence["suffix_trace"],
            purpose=purpose,
            prefix_tokens=prefix,
            input_ids_sha256=native_suffix["input_ids_sha256"],
            launch_pid=launch_pid,
            native_prefix=False,
        )
    if (
        set(zero_proof)
        != {
            "control",
            "method",
            "shape",
            "dtype",
            "nonzero_values",
            "applied_before_adapter",
            "input_mutated",
        }
        or zero_proof.get("control") != "physical_pre_adapter_source_zero"
        or zero_proof.get("method") != "zeros_like_float32"
        or zero_proof.get("shape") != [36, qwen.get("prefix_tokens"), 2048]
        or zero_proof.get("dtype") != "float32"
        or zero_proof.get("nonzero_values") != 0
        or zero_proof.get("applied_before_adapter") is not True
        or zero_proof.get("input_mutated") is not False
    ):
        raise DecompositionCollectionError("physical source-zero proof changed")
    frozen_reference = cast(Mapping[str, Any], native["frozen_reference"])
    if (
        not isinstance(frozen_reference.get("path"), str)
        or not frozen_reference["path"]
        or type(frozen_reference.get("bytes")) is not int
        or frozen_reference["bytes"] <= 0
        or not isinstance(frozen_reference.get("sha256"), str)
        or len(frozen_reference["sha256"]) != 64
    ):
        raise DecompositionCollectionError("native reference binding changed")
    if mapped.get("source_case_id") != case_id or zero.get("source_case_id") != case_id:
        raise DecompositionCollectionError("source case identity changed")
    return case_id, prefix, frozen_reference, metric_index


def _validate_identities(
    payload: Mapping[str, Any], kind: str, count: int
) -> list[Mapping[str, Any]]:
    expected_schema = (
        f"qwen-granite-cache-error-decomposition-{kind}-stat-identities/v1"
    )
    before, after = payload.get("before"), payload.get("after")
    if (
        payload.get("schema") != expected_schema
        or payload.get("unchanged") is not True
        or not isinstance(before, list)
        or len(before) != count
        or after != before
    ):
        raise DecompositionCollectionError(f"{kind} stat closure changed")
    _false(payload, f"{kind} identities")
    required = {"path", "bytes", "device", "inode", "mtime_ns"}
    paths = []
    for row in before:
        if (
            not isinstance(row, Mapping)
            or set(row) != required
            or not isinstance(row.get("path"), str)
            or not row["path"]
            or any(
                type(row.get(key)) is not int or row[key] < 0
                for key in ("bytes", "device", "inode", "mtime_ns")
            )
        ):
            raise DecompositionCollectionError(f"{kind} stat row changed")
        paths.append(row["path"])
    if len(set(paths)) != count:
        raise DecompositionCollectionError(f"{kind} stat paths changed")
    return before


def _validate_resource_rows(
    admission: Mapping[str, Any],
    resources: list[Mapping[str, Any]],
    config: Mapping[str, Any],
    launch_pid: int,
    started: float,
    completed: float,
) -> None:
    cuda = config["cuda"]
    admission_gpu = admission.get("gpu")
    admission_host = admission.get("host_memory")
    if (
        set(admission)
        != {
            "schema",
            "gpu",
            "host_memory",
            "processes",
            "own_bytes",
            "free_disk_bytes",
            "unix",
        }
        or admission.get("schema")
        != "qwen-granite-cache-error-decomposition-admission/v1"
        or not isinstance(admission_gpu, Mapping)
        or set(admission_gpu) != {"uuid", "free_bytes", "total_bytes"}
        or admission_gpu.get("uuid") != cuda["gpu_uuid"]
        or any(
            type(admission_gpu.get(key)) is not int
            for key in ("free_bytes", "total_bytes")
        )
        or not 0 <= admission_gpu["free_bytes"] <= admission_gpu["total_bytes"]
        or admission_gpu["free_bytes"] < cuda["minimum_free_bytes"]
        or not isinstance(admission_host, Mapping)
        or set(admission_host) != {"available_bytes", "process_rss_bytes"}
        or any(type(admission_host.get(key)) is not int for key in admission_host)
        or admission_host["available_bytes"] < cuda["minimum_host_available_bytes"]
        or not 0
        <= admission_host["process_rss_bytes"]
        <= cuda["process_rss_ceiling_bytes"]
        or admission.get("processes") != cuda["external_owner_baseline"]
        or admission.get("own_bytes") != 0
        or type(admission.get("free_disk_bytes")) is not int
        or admission["free_disk_bytes"] < cuda["disk_reserve_bytes"]
    ):
        raise DecompositionCollectionError("admission ownership changed")
    if [row.get("stage") for row in resources] != list(EXPECTED_RESOURCE_STAGES):
        raise DecompositionCollectionError("resource stages changed")
    previous = _finite(admission.get("unix"), "admission unix")
    if not started <= previous <= completed:
        raise DecompositionCollectionError("admission chronology changed")
    for row in resources:
        processes = row.get("processes")
        gpu = row.get("gpu")
        host = row.get("host_memory")
        unix = _finite(row.get("unix"), "resource unix")
        if (
            set(row)
            != {
                "stage",
                "gpu",
                "host_memory",
                "processes",
                "own_bytes",
                "free_disk_bytes",
                "unix",
                "allocated_bytes",
                "reserved_bytes",
                "peak_allocated_bytes",
                "peak_reserved_bytes",
            }
            or not isinstance(processes, list)
            or len(processes) != 1
            or not isinstance(processes[0], Mapping)
            or set(processes[0]) != {"pid", "used_bytes"}
            or processes[0].get("pid") != launch_pid
            or type(processes[0].get("used_bytes")) is not int
            or processes[0]["used_bytes"] < 0
            or row.get("own_bytes") != processes[0].get("used_bytes")
            or type(row.get("own_bytes")) is not int
            or not 0 <= row["own_bytes"] <= cuda["process_ceiling_bytes"]
            or not isinstance(gpu, Mapping)
            or set(gpu) != {"uuid", "free_bytes", "total_bytes"}
            or gpu.get("uuid") != cuda["gpu_uuid"]
            or type(gpu.get("free_bytes")) is not int
            or type(gpu.get("total_bytes")) is not int
            or not 0 <= gpu["free_bytes"] <= gpu["total_bytes"]
            or gpu["total_bytes"] != admission_gpu["total_bytes"]
            or not isinstance(host, Mapping)
            or set(host) != {"available_bytes", "process_rss_bytes"}
            or type(host.get("available_bytes")) is not int
            or type(host.get("process_rss_bytes")) is not int
            or host["available_bytes"] < cuda["minimum_host_available_bytes"]
            or not 0 <= host["process_rss_bytes"] <= cuda["process_rss_ceiling_bytes"]
            or unix < previous
            or not started <= unix <= completed
            or type(row.get("free_disk_bytes")) is not int
            or row["free_disk_bytes"] < cuda["disk_reserve_bytes"]
            or any(
                type(row.get(key)) is not int
                or not 0 <= row[key] <= cuda["allocator_limit_bytes"]
                for key in (
                    "allocated_bytes",
                    "reserved_bytes",
                    "peak_allocated_bytes",
                    "peak_reserved_bytes",
                )
            )
            or row["allocated_bytes"] > row["reserved_bytes"]
            or row["allocated_bytes"] > row["peak_allocated_bytes"]
            or row["reserved_bytes"] > row["peak_reserved_bytes"]
        ):
            raise DecompositionCollectionError("resource row changed")
        previous = unix


def _validate_payloads(
    payloads: Mapping[str, bytes],
    config: Mapping[str, Any],
    physical: Mapping[str, Any],
    expected_cases: Sequence[Mapping[str, Any]],
    accepted_physical: Mapping[str, Any],
    endpoint_manifests: Mapping[str, Mapping[str, Any]],
) -> None:
    expected_names = {*(f"run-v1/{name}" for name in PRODUCER_FILES), *TRANSPORT_FILES}
    if set(payloads) != expected_names:
        raise DecompositionCollectionError("metadata inventory changed")
    objects = {
        name: _decode_json(raw, name)
        for name, raw in payloads.items()
        if name.endswith(".json") and name not in JSONL_FILES
    }
    rows = {name: _decode_jsonl(payloads[name], name) for name in JSONL_FILES}
    run = objects["run-v1/RUN.json"]
    work = objects["run-v1/WORK-COMPLETE.json"]
    result = objects["run-v1/result.json"]
    dispatch = objects["dispatch.json"]
    monitor = objects["monitor-launch.json"]
    launch = objects["launch.json"]
    exit_row = objects["exit.json"]
    config_sha = physical.get("config", {}).get("sha256")
    if (
        set(run) != {"schema", "pid", "started_unix", "config_sha256", "worker_id"}
        or set(work)
        != {"schema", "pid", "completed_unix", "config_sha256", "result", "flags"}
        or set(dispatch)
        != {"schema", "monitor_pid", "unix", "config_sha256", "output", *FLAGS}
        or set(monitor)
        != {
            "schema",
            "monitor_pid",
            "unix",
            "config_sha256",
            "output",
            "arguments",
            *FLAGS,
        }
        or set(launch)
        != {
            "pid",
            "monitor_pid",
            "started_unix",
            "timeout_seconds",
            "config_sha256",
            "cublas_workspace_config",
            *FLAGS,
        }
        or set(exit_row)
        != {
            *launch,
            "finished_unix",
            "returncode",
            "timed_out",
            "signals_received",
            "signals_sent",
            "child_reaped",
        }
        or run.get("schema") != "qwen-granite-cache-error-decomposition-run/v1"
        or work.get("schema")
        != "qwen-granite-cache-error-decomposition-work-complete/v1"
        or result.get("schema") != "qwen-granite-cache-error-decomposition-result/v1"
        or dispatch.get("schema")
        != "qwen-granite-cache-error-decomposition-dispatch/v1"
        or monitor.get("schema")
        != "qwen-granite-cache-error-decomposition-monitor-launch/v1"
        or run.get("worker_id") != "gh200"
        or work.get("flags") != FLAGS
        or not dispatch.get("config_sha256")
        == monitor.get("config_sha256")
        == launch.get("config_sha256")
        == exit_row.get("config_sha256")
        == run.get("config_sha256")
        == work.get("config_sha256")
        == result.get("config_sha256")
        == config_sha
        or not dispatch.get("monitor_pid")
        == monitor.get("monitor_pid")
        == launch.get("monitor_pid")
        or not launch.get("pid")
        == exit_row.get("pid")
        == run.get("pid")
        == work.get("pid")
        or exit_row.get("returncode") != 0
        or exit_row.get("timed_out") is not False
        or exit_row.get("child_reaped") is not True
        or exit_row.get("signals_received") != []
        or exit_row.get("signals_sent") != []
        or launch.get("timeout_seconds") != 600
        or launch.get("cublas_workspace_config") != ":4096:8"
        or type(launch.get("pid")) is not int
        or launch["pid"] <= 0
        or type(launch.get("monitor_pid")) is not int
        or launch["monitor_pid"] <= 0
        or launch["pid"] == launch["monitor_pid"]
        or any(exit_row.get(key) != value for key, value in launch.items())
        or dispatch.get("output") != str(Path(config["output_root"]) / "run-v1")
        or monitor.get("output") != dispatch.get("output")
    ):
        raise DecompositionCollectionError("lifecycle closure changed")
    for value, label in (
        (dispatch, "dispatch"),
        (monitor, "monitor"),
        (launch, "launch"),
        (exit_row, "exit"),
        (result, "result"),
    ):
        _false(value, label)
    arguments = monitor.get("arguments")
    if (
        not isinstance(arguments, list)
        or len(arguments) != 7
        or arguments[:2] != [RUNTIME_PYTHON, REMOTE_LAUNCHER]
        or arguments[2:4] != ["--config", physical["config"]["path"]]
        or arguments[4:] != ["--config-sha256", config_sha, "--monitor"]
    ):
        raise DecompositionCollectionError("monitor arguments changed")
    started = _finite(run.get("started_unix"), "run start")
    completed = _finite(work.get("completed_unix"), "work completion")
    if (
        not _finite(dispatch.get("unix"), "dispatch unix")
        <= _finite(launch.get("started_unix"), "launch start")
        <= started
        <= completed
        <= _finite(exit_row.get("finished_unix"), "exit finish")
    ):
        raise DecompositionCollectionError("lifecycle chronology changed")
    controls = objects["run-v1/runtime-controls.json"]
    if (
        set(controls)
        != {
            "schema",
            "seed",
            "deterministic_algorithms",
            "cuda_visible_devices",
            "cublas_workspace_config",
            "matmul_allow_tf32",
            "cudnn_allow_tf32",
            *FLAGS,
        }
        or controls.get("schema")
        != "qwen-granite-cache-error-decomposition-runtime-controls/v1"
        or controls.get("seed") != 2026100222
        or controls.get("deterministic_algorithms") is not True
        or controls.get("cuda_visible_devices") != config["cuda"]["gpu_uuid"]
        or controls.get("cublas_workspace_config") != ":4096:8"
        or controls.get("matmul_allow_tf32") is not False
        or controls.get("cudnn_allow_tf32") is not False
    ):
        raise DecompositionCollectionError("runtime controls changed")
    _false(controls, "runtime controls")
    _validate_resource_rows(
        objects["run-v1/admission.json"],
        rows["run-v1/resources.jsonl"],
        config,
        launch["pid"],
        started,
        completed,
    )
    expected_case_by_id = {case["id"]: case for case in expected_cases}
    expected_case_order = [case["id"] for case in expected_cases]
    case_ids: list[str] | None = None
    prefix_by_case: dict[str, int] = {}
    native_by_case: dict[str, Mapping[str, Any]] = {}
    metrics_by_endpoint: dict[
        str, dict[str, dict[tuple[int, str], tuple[float, float, float]]]
    ] = {endpoint: {} for endpoint in ENDPOINTS}
    metric_bytes = []
    for endpoint in ENDPOINTS:
        name = f"run-v1/decomposition/{endpoint}-cases.jsonl"
        case_rows = rows[name]
        if len(case_rows) != 64:
            raise DecompositionCollectionError("endpoint case count changed")
        current_ids = []
        for row in case_rows:
            if len(current_ids) >= len(expected_case_order):
                raise DecompositionCollectionError("extra E64 case row")
            expected_case = expected_case_by_id.get(
                expected_case_order[len(current_ids)]
            )
            if expected_case is None:
                raise DecompositionCollectionError("expected E64 case changed")
            case_id, prefix, native_reference, metric_index = _validate_case(
                row, endpoint, expected_case, launch["pid"]
            )
            current_ids.append(case_id)
            metrics_by_endpoint[endpoint][case_id] = metric_index
            if endpoint == ENDPOINTS[0]:
                prefix_by_case[case_id] = prefix
                native_by_case[case_id] = native_reference
            elif prefix_by_case.get(case_id) != prefix:
                raise DecompositionCollectionError("paired prefix count changed")
            elif native_by_case.get(case_id) != native_reference:
                raise DecompositionCollectionError("paired native reference changed")
            metric_bytes.extend(
                len(
                    json.dumps(
                        metric, sort_keys=True, separators=(",", ":"), allow_nan=False
                    ).encode()
                )
                for metric in row["metric_rows"]
            )
        if current_ids != expected_case_order or (
            case_ids is not None and current_ids != case_ids
        ):
            raise DecompositionCollectionError("paired E64 identity changed")
        case_ids = current_ids
    native_stats = physical["native_reference_stat_identities"]
    if case_ids is None or any(
        native_by_case[case_id].get("path") != stat_row.get("path")
        or native_by_case[case_id].get("bytes") != stat_row.get("bytes")
        for case_id, stat_row in zip(case_ids, native_stats, strict=True)
    ):
        raise DecompositionCollectionError("native reference/stat crosslink changed")
    if (
        physical["source_stat_identities"]
        != accepted_physical.get("source_stat_identities")
        or physical["checkpoint_stat_identities"]
        != accepted_physical.get("checkpoint_stat_identities")
        or physical["native_reference_stat_identities"]
        != accepted_physical.get("native_reference_stat_identities")
    ):
        raise DecompositionCollectionError("accepted historical stat closure changed")
    accepted_native = accepted_physical.get("native_reference_bindings")
    if not isinstance(accepted_native, list) or len(accepted_native) != 64:
        raise DecompositionCollectionError("accepted native binding inventory changed")
    if any(
        native_by_case[case_id] != accepted_binding
        for case_id, accepted_binding in zip(
            expected_case_order, accepted_native, strict=True
        )
    ):
        raise DecompositionCollectionError("accepted native binding changed")
    summary = objects["run-v1/decomposition/summary.json"]
    proof = summary.get("serialization_proof", {})
    if (
        summary.get("schema") != "qwen-granite-cache-error-decomposition-summary/v1"
        or summary.get("candidate_order") != list(ENDPOINTS)
        or summary.get("cases") != 64
        or summary.get("metric_rows") != 10_240
        or summary.get("ranking_performed") is not False
        or summary.get("quality_claim_allowed") is not False
        or proof.get("metric_rows") != 10_240
        or proof.get("metric_row_bytes_maximum") != max(metric_bytes)
        or proof.get("metric_bytes_total") != sum(metric_bytes)
        or proof.get("metric_row_projected_bytes_maximum")
        != physical["projection_limits"]["metric_row_projected_bytes_maximum"]
        or proof.get("metadata_bytes_maximum")
        != physical["projection_limits"]["metadata_bytes_maximum"]
        or proof.get("within_projection") is not True
        or max(metric_bytes) > proof["metric_row_projected_bytes_maximum"]
        or sum(metric_bytes) > proof["metadata_bytes_maximum"]
    ):
        raise DecompositionCollectionError("summary/serialization proof changed")
    _validate_summary_buckets(summary.get("buckets"))
    recomputed_buckets: dict[str, list[dict[str, Any]]] = {}
    for bucket in ("approximately-256", "approximately-512"):
        bucket_cases = [
            case["id"] for case in expected_cases if case.get("prefix_bucket") == bucket
        ]
        if len(bucket_cases) != 32:
            raise DecompositionCollectionError("trusted bucket inventory changed")
        recomputed_buckets[bucket] = []
        for layer in range(40):
            for component in ("key", "value"):
                endpoint_summary = {}
                for endpoint in ENDPOINTS:
                    triples = [
                        metrics_by_endpoint[endpoint][case_id][(layer, component)]
                        for case_id in bucket_cases
                    ]
                    sum_sse = sum(item[0] for item in triples)
                    sum_sst = sum(item[1] for item in triples)
                    endpoint_summary[endpoint] = {
                        "mean_normalized_error": sum(item[2] for item in triples) / 32,
                        "pooled_sse_over_sst": sum_sse / sum_sst,
                        "sum_sse": sum_sse,
                        "sum_sst": sum_sst,
                    }
                deltas = [
                    metrics_by_endpoint[ENDPOINTS[1]][case_id][(layer, component)][2]
                    - metrics_by_endpoint[ENDPOINTS[0]][case_id][(layer, component)][2]
                    for case_id in bucket_cases
                ]
                recomputed_buckets[bucket].append(
                    {
                        "layer": layer,
                        "component": component,
                        "endpoints": endpoint_summary,
                        "mean_direct_minus_control": sum(deltas) / 32,
                        "strict_direct_improvements": sum(
                            delta < 0 for delta in deltas
                        ),
                        "paired_cases": 32,
                    }
                )
    if summary.get("buckets") != recomputed_buckets:
        raise DecompositionCollectionError("summary does not match raw metric rows")
    if objects["run-v1/model-before.json"] != objects["run-v1/model-after.json"]:
        raise DecompositionCollectionError("target model changed")
    cleanup = objects["run-v1/cleanup.json"]
    if (
        set(cleanup) != {"strict_zero", "allocated_bytes", "reserved_bytes"}
        or cleanup.get("strict_zero") is not True
        or cleanup.get("allocated_bytes") != 0
        or cleanup.get("reserved_bytes") != 0
    ):
        raise DecompositionCollectionError("strict-zero cleanup changed")
    for filename, kind, count in (
        ("source-identities.json", "source", 64),
        ("checkpoint-identities.json", "checkpoint", 3),
        ("native_reference-identities.json", "native-reference", 64),
    ):
        stats = _validate_identities(objects[f"run-v1/{filename}"], kind, count)
        physical_key = (
            "native_reference_stat_identities"
            if kind == "native-reference"
            else f"{kind}_stat_identities"
        )
        if stats != physical[physical_key]:
            raise DecompositionCollectionError("physical stat closure changed")
    for endpoint in ENDPOINTS:
        name = f"run-v1/decomposition/{endpoint}-adapter-frozen.json"
        proof_row = objects[name]
        if (
            set(proof_row)
            != {"schema", "endpoint", "before", "after", "unchanged", *FLAGS}
            or proof_row.get("schema")
            != "qwen-granite-cache-error-decomposition-adapter-frozen/v1"
            or proof_row.get("endpoint") != endpoint
            or proof_row.get("before") != endpoint_manifests.get(endpoint)
            or proof_row.get("after") != endpoint_manifests.get(endpoint)
            or proof_row.get("unchanged") is not True
            or not isinstance(proof_row.get("before"), Mapping)
        ):
            raise DecompositionCollectionError("adapter freeze proof changed")
        _false(proof_row, "adapter freeze proof")
    expected_result_keys = {
        "schema",
        "candidate_order",
        "cases",
        "case_executions",
        "wrong_source_controls_inherited",
        "seeded_controls_inherited",
        "new_efficacy_comparison_performed",
        "tensor_outputs_persisted",
        "strict_zero",
        "config_sha256",
        "summary",
        "case_files",
        "resources",
        "model_before",
        "model_after",
        "adapter_freeze_proofs",
        "adapters_frozen",
        "cleanup",
        "historical_tensor_files_hashed",
        "new_tensor_files_written",
        "elapsed_seconds",
        *FLAGS,
    }
    if (
        set(result) != expected_result_keys
        or result.get("candidate_order") != list(ENDPOINTS)
        or result.get("cases") != 64
        or result.get("case_executions") != 128
        or result.get("wrong_source_controls_inherited") is not True
        or result.get("seeded_controls_inherited") is not True
        or result.get("new_efficacy_comparison_performed") is not False
        or result.get("tensor_outputs_persisted") != 0
        or result.get("historical_tensor_files_hashed") != 0
        or result.get("new_tensor_files_written") != 0
        or result.get("strict_zero") is not True
        or result.get("adapters_frozen") is not True
        or not 0 < _finite(result.get("elapsed_seconds"), "elapsed seconds") <= 600
    ):
        raise DecompositionCollectionError("result contract changed")
    bindings = {
        "summary": "run-v1/decomposition/summary.json",
        "resources": "run-v1/resources.jsonl",
        "model_before": "run-v1/model-before.json",
        "model_after": "run-v1/model-after.json",
        "cleanup": "run-v1/cleanup.json",
    }
    for key, name in bindings.items():
        if result.get(key) != _binding(
            payloads[name], str(Path(config["output_root"]) / name)
        ):
            raise DecompositionCollectionError(f"result {key} binding changed")
    for endpoint in ENDPOINTS:
        name = f"run-v1/decomposition/{endpoint}-cases.jsonl"
        expected = _binding(payloads[name], str(Path(config["output_root"]) / name))
        if result.get("case_files", {}).get(endpoint) != expected:
            raise DecompositionCollectionError("case file binding changed")
        proof_name = f"run-v1/decomposition/{endpoint}-adapter-frozen.json"
        proof_binding = _binding(
            payloads[proof_name], str(Path(config["output_root"]) / proof_name)
        )
        if result.get("adapter_freeze_proofs", {}).get(endpoint) != proof_binding:
            raise DecompositionCollectionError("adapter freeze binding changed")
    expected_result = _binding(
        payloads["run-v1/result.json"],
        str(Path(config["output_root"]) / "run-v1/result.json"),
    )
    if work.get("result") != expected_result:
        raise DecompositionCollectionError("work result binding changed")


def _current_stat(row: Mapping[str, Any]) -> dict[str, Any]:
    path = Path(str(row.get("path", "")))
    current = path.lstat()
    if path.is_symlink() or not stat.S_ISREG(current.st_mode):
        raise DecompositionCollectionError("historical tensor stat path changed")
    return {
        "path": str(path),
        "bytes": current.st_size,
        "device": current.st_dev,
        "inode": current.st_ino,
        "mtime_ns": current.st_mtime_ns,
    }


def _remote_closure(
    config: Mapping[str, Any], payloads: Mapping[str, bytes]
) -> dict[str, Any]:
    pids = {
        _decode_json(payloads["dispatch.json"], "dispatch")["monitor_pid"],
        _decode_json(payloads["launch.json"], "launch")["pid"],
    }
    if any(Path(f"/proc/{pid}").exists() for pid in pids):
        raise DecompositionCollectionError("task process remains")
    lock = config["lock"]
    with Path(lock["path"]).open("a+b") as stream:
        identity = os.fstat(stream.fileno())
        if (identity.st_dev, identity.st_ino) != (lock["device"], lock["inode"]):
            raise DecompositionCollectionError("original lock identity changed")
        fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
    raw = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-compute-apps=gpu_uuid,pid",
            "--format=csv,noheader,nounits",
        ],
        text=True,
        timeout=15,
    )
    owners = {
        int(parts[1].strip())
        for line in raw.splitlines()
        if line.strip()
        for parts in [line.split(",")]
        if parts[0].strip() == config["cuda"]["gpu_uuid"]
    }
    if owners != set(config["cuda"]["external_owner_baseline"]):
        raise DecompositionCollectionError("GPU owner closure changed")
    return {
        "task_pids_absent": sorted(pids),
        "original_lock_released": True,
        "external_owner_baseline_preserved": True,
    }


def collect(
    root: Path, context: Mapping[str, Any]
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Collect one completed attempt without reading or hashing any tensor file."""
    config = context["config"]
    config_binding = context["config_binding"]
    projection = context["resource_projection"]
    if config_binding != _binding(context["config_raw"], str(context["config_path"])):
        raise DecompositionCollectionError("config binding changed")
    _validate_config(config, root)
    accepted_context = [
        _context_snapshot(
            "accepted_evaluation_config",
            context["accepted_evaluation_config_raw"],
            config["accepted_evaluation"]["config"],
        ),
        _context_snapshot(
            "accepted_data",
            context["accepted_data_raw"],
            context["accepted_data_binding"],
        ),
        _context_snapshot(
            "accepted_physical_closure",
            context["accepted_physical_raw"],
            config["accepted_evaluation"]["physical_closure"],
        ),
        *(
            _context_snapshot(
                f"{endpoint}_metadata",
                context[f"{endpoint}_metadata_raw"],
                context["accepted_evaluation_config"][f"{endpoint}_metadata"],
            )
            for endpoint in ENDPOINTS
        ),
    ]
    expected_cases, accepted_physical, endpoint_manifests = _unpack_context(
        accepted_context, config
    )
    if (
        projection.get("schema")
        != "qwen-granite-cache-error-decomposition-resource-projection/v1"
        or projection.get("metric_row_projected_bytes_maximum") != 1024
        or projection.get("metadata_bytes_maximum") != 10_485_760
    ):
        raise DecompositionCollectionError("resource projection changed")
    expected = {
        *(root / name for name in TRANSPORT_FILES),
        *(root / "run-v1" / name for name in PRODUCER_FILES),
    }
    actual = {path for path in root.rglob("*") if path.is_file()}
    if actual != expected:
        raise DecompositionCollectionError("attempt metadata inventory changed")
    payloads: dict[str, bytes] = {}
    for name in TRANSPORT_FILES:
        payloads[name] = _read_regular(root / name)
    for name in PRODUCER_FILES:
        payloads[f"run-v1/{name}"] = _read_regular(root / "run-v1" / name)
    identity_payloads = {
        "source": _decode_json(
            payloads["run-v1/source-identities.json"], "source identities"
        ),
        "checkpoint": _decode_json(
            payloads["run-v1/checkpoint-identities.json"], "checkpoint identities"
        ),
        "native-reference": _decode_json(
            payloads["run-v1/native_reference-identities.json"], "native identities"
        ),
    }
    physical = {
        "schema": "qwen-granite-cache-error-decomposition-physical-closure/v1",
        "verdict": "PASS_CACHE_ERROR_DECOMPOSITION_PHYSICAL_CLOSURE",
        "config": config_binding,
        "accepted_evaluation_config": config["accepted_evaluation"]["config"],
        "accepted_data": context["accepted_data_binding"],
        "accepted_physical_closure": config["accepted_evaluation"]["physical_closure"],
        "accepted_endpoint_metadata": {
            endpoint: context["accepted_evaluation_config"][f"{endpoint}_metadata"]
            for endpoint in ENDPOINTS
        },
        "projection_limits": {
            "metric_row_projected_bytes_maximum": projection[
                "metric_row_projected_bytes_maximum"
            ],
            "metadata_bytes_maximum": projection["metadata_bytes_maximum"],
        },
        "source_stat_identities": _validate_identities(
            identity_payloads["source"], "source", 64
        ),
        "checkpoint_stat_identities": _validate_identities(
            identity_payloads["checkpoint"], "checkpoint", 3
        ),
        "native_reference_stat_identities": _validate_identities(
            identity_payloads["native-reference"], "native-reference", 64
        ),
        "historical_tensor_files_statted": 131,
        "historical_tensor_files_hashed": 0,
        "new_tensor_files_written": 0,
        "contains_tensors": False,
        **FLAGS,
    }
    _validate_payloads(
        payloads,
        config,
        physical,
        expected_cases,
        accepted_physical,
        endpoint_manifests,
    )
    closure = _remote_closure(config, payloads)
    for key in ("source", "checkpoint", "native-reference"):
        physical_key = (
            "native_reference_stat_identities"
            if key == "native-reference"
            else f"{key}_stat_identities"
        )
        if any(_current_stat(row) != dict(row) for row in physical[physical_key]):
            raise DecompositionCollectionError("historical stat identity changed")
    if _remote_closure(config, payloads) != closure:
        raise DecompositionCollectionError("process/lock/GPU closure changed")
    physical.update(closure)
    metadata = {
        "schema": "qwen-granite-cache-error-decomposition-collected-metadata/v1",
        "config": config_binding,
        "accepted_context": accepted_context,
        "files": [_snapshot(name, payloads[name]) for name in sorted(payloads)],
        "metadata_files": len(payloads),
        "tensor_files": 0,
        **FLAGS,
    }
    validate_collected(metadata, physical, config=config)
    return metadata, physical


def validate_collected(
    metadata: Mapping[str, Any],
    physical: Mapping[str, Any],
    *,
    config: Mapping[str, Any],
) -> None:
    """Replay a cached collector response with no filesystem or tensor access."""
    if (
        set(metadata)
        != {
            "schema",
            "config",
            "accepted_context",
            "files",
            "metadata_files",
            "tensor_files",
            *FLAGS,
        }
        or set(physical)
        != {
            "schema",
            "verdict",
            "config",
            "accepted_evaluation_config",
            "accepted_data",
            "accepted_physical_closure",
            "accepted_endpoint_metadata",
            "projection_limits",
            "source_stat_identities",
            "checkpoint_stat_identities",
            "native_reference_stat_identities",
            "historical_tensor_files_statted",
            "historical_tensor_files_hashed",
            "new_tensor_files_written",
            "contains_tensors",
            "task_pids_absent",
            "original_lock_released",
            "external_owner_baseline_preserved",
            *FLAGS,
        }
        or metadata.get("schema")
        != "qwen-granite-cache-error-decomposition-collected-metadata/v1"
        or metadata.get("config") != physical.get("config")
        or metadata.get("metadata_files") != 23
        or metadata.get("tensor_files") != 0
        or physical.get("schema")
        != "qwen-granite-cache-error-decomposition-physical-closure/v1"
        or physical.get("verdict") != "PASS_CACHE_ERROR_DECOMPOSITION_PHYSICAL_CLOSURE"
        or physical.get("historical_tensor_files_statted") != 131
        or physical.get("historical_tensor_files_hashed") != 0
        or physical.get("new_tensor_files_written") != 0
        or physical.get("contains_tensors") is not False
        or physical.get("projection_limits")
        != {
            "metric_row_projected_bytes_maximum": 1024,
            "metadata_bytes_maximum": 10_485_760,
        }
        or physical.get("original_lock_released") is not True
        or physical.get("external_owner_baseline_preserved") is not True
        or len(physical.get("task_pids_absent", [])) != 2
        or any(
            type(pid) is not int or pid <= 0
            for pid in physical.get("task_pids_absent", [])
        )
        or len(set(physical.get("task_pids_absent", []))) != 2
    ):
        raise DecompositionCollectionError("collection closure changed")
    _false(metadata, "collected metadata")
    _false(physical, "physical closure")
    payloads = _unpack(metadata)
    expected_cases, accepted_physical, endpoint_manifests = _unpack_context(
        metadata["accepted_context"], config
    )
    context_bindings = {
        record["name"]: record["binding"] for record in metadata["accepted_context"]
    }
    if (
        physical["accepted_evaluation_config"]
        != context_bindings["accepted_evaluation_config"]
        or physical["accepted_data"] != context_bindings["accepted_data"]
        or physical["accepted_physical_closure"]
        != context_bindings["accepted_physical_closure"]
        or physical["accepted_endpoint_metadata"]
        != {
            endpoint: context_bindings[f"{endpoint}_metadata"] for endpoint in ENDPOINTS
        }
    ):
        raise DecompositionCollectionError("accepted context physical binding changed")
    _validate_payloads(
        payloads,
        config,
        physical,
        expected_cases,
        accepted_physical,
        endpoint_manifests,
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--config-sha256", required=True)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args(argv)
    config_raw = _read_regular(args.config)
    if hashlib.sha256(config_raw).hexdigest() != args.config_sha256:
        raise DecompositionCollectionError("config SHA changed")
    config = _decode_json(config_raw, "config")
    projection_path = Path(config["resource_projection"]["path"])
    projection_raw = _read_regular(projection_path)
    if config["resource_projection"] != _binding(projection_raw, str(projection_path)):
        raise DecompositionCollectionError("resource projection binding changed")
    projection = _decode_json(projection_raw, "resource projection")
    accepted_config_path = Path(config["accepted_evaluation"]["config"]["path"])
    accepted_config_raw = _read_regular(accepted_config_path)
    if config["accepted_evaluation"]["config"] != _binding(
        accepted_config_raw, str(accepted_config_path)
    ):
        raise DecompositionCollectionError("accepted evaluation config binding changed")
    accepted_config = _decode_json(accepted_config_raw, "accepted evaluation config")
    accepted_data_path = Path(accepted_config["data"]["path"])
    accepted_data_raw = _read_regular(accepted_data_path)
    if accepted_config["data"] != _binding(accepted_data_raw, str(accepted_data_path)):
        raise DecompositionCollectionError("accepted data binding changed")
    accepted_physical_path = Path(
        config["accepted_evaluation"]["physical_closure"]["path"]
    )
    accepted_physical_raw = _read_regular(accepted_physical_path)
    if config["accepted_evaluation"]["physical_closure"] != _binding(
        accepted_physical_raw, str(accepted_physical_path)
    ):
        raise DecompositionCollectionError("accepted physical binding changed")
    endpoint_metadata_raw = {}
    for endpoint in ENDPOINTS:
        binding = accepted_config[f"{endpoint}_metadata"]
        path = Path(binding["path"])
        raw = _read_regular(path)
        if binding != _binding(raw, str(path)):
            raise DecompositionCollectionError("accepted endpoint binding changed")
        endpoint_metadata_raw[endpoint] = raw
    metadata, physical = collect(
        args.root,
        {
            "config": config,
            "config_raw": config_raw,
            "config_path": args.config,
            "config_binding": _binding(config_raw, str(args.config)),
            "resource_projection": projection,
            "accepted_evaluation_config_raw": accepted_config_raw,
            "accepted_evaluation_config": accepted_config,
            "accepted_data_raw": accepted_data_raw,
            "accepted_data_binding": accepted_config["data"],
            "accepted_physical_raw": accepted_physical_raw,
            **{
                f"{endpoint}_metadata_raw": endpoint_metadata_raw[endpoint]
                for endpoint in ENDPOINTS
            },
        },
    )
    print(
        json.dumps(
            {"metadata": metadata, "physical": physical},
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
