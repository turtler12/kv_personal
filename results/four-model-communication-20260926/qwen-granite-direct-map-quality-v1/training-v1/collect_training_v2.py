"""Collect and independently close one direct-map TRAIN960 endpoint.

All transported metadata is authenticated as raw bytes before JSON decoding.  The
remote closure validates metadata first, stats every historical input without
hashing it, and computes exactly one independent hash of the new endpoint.
"""

from __future__ import annotations

import base64
import ctypes
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import stat
import tempfile
import time
from typing import Any, Callable, Mapping, cast

ROOT = Path(__file__).resolve().parent
REMOTE_ROOT = Path(
    "/home/ubuntu/model-mesh-20260926/qwen-granite-direct-map-quality-v1/training-v1"
)
COMPATIBILITY_REVIEW_FILENAME = "collector-compatibility-code-review-v2.json"
COMPATIBILITY_REVIEW_SCHEMA = (
    "qwen-granite-direct-map-quality-training-collector-compatibility-review/v2"
)
ARM = "direct_primary_monotone"
ENDPOINT_STEM = "adapter-endpoint-direct_primary_monotone-03456"
UPDATES = 960
PRIOR_UPDATES = 2496
CUMULATIVE_UPDATES = 3456
MAP_SHA256 = "2ff7d727acc096f666afd5fcad4b956732b4eced9d6d04860ab9cc95894369b9"
SCHEDULE_SHA256 = "c9c899cd0872f565dcf19badf05bf237f10f325ad7550ddb5584741501c77a32"
FLAGS = dict.fromkeys(
    (
        "quality_certified",
        "qualification_allowed",
        "route_qualified",
        "promotion_allowed",
        "winner_selected",
    ),
    False,
)
CUDA = {
    "gpu_uuid": "GPU-6921986c-762e-7cca-b03f-abc354e13109",
    "minimum_free_bytes": 50 << 30,
    "allocator_limit_bytes": 44 << 30,
    "process_ceiling_bytes": 43 << 30,
    "minimum_host_available_bytes": 64 << 30,
    "process_rss_ceiling_bytes": 64 << 30,
    "disk_reserve_bytes": 30 << 30,
}
PARAMETERS = [
    ("encoder", [40, 4096, 256]),
    ("decoder", [40, 256, 2048]),
    ("bias", [40, 1, 2048]),
    ("residual_down", [40, 256, 64]),
    ("residual_up", [40, 64, 2048]),
    ("film_scale_weight", [40, 8, 256]),
    ("film_scale_bias", [40, 1, 256]),
    ("film_shift_weight", [40, 8, 256]),
    ("film_shift_bias", [40, 1, 256]),
]
FLOAT_STATE = [
    ("bias", [40, 1, 2048]),
    ("decoder", [40, 256, 2048]),
    ("encoder", [40, 4096, 256]),
    ("film_scale_bias", [40, 1, 256]),
    ("film_scale_weight", [40, 8, 256]),
    ("film_shift_bias", [40, 1, 256]),
    ("film_shift_weight", [40, 8, 256]),
    ("residual_down", [40, 256, 64]),
    ("residual_up", [40, 64, 2048]),
    ("x_mean", [40, 1, 4096]),
    ("x_scale", [40, 1, 4096]),
    ("y_mean", [40, 1, 2048]),
    ("y_scale", [40, 1, 2048]),
]
OBJECTIVE = {
    "label": "pure_kl_control",
    "ce_weight": 0.0,
    "kl_weight": 1.0,
    "normalized_prefix_cache_mse_weight": 0.0,
    "weight_sweep": False,
}
EXTERNAL_METADATA_KEYS = (
    "data",
    "training_source_manifest",
    "accepted_target_model_manifest",
)
EXPECTED_PAYLOAD_NAMES = frozenset(
    {
        "accepted_closure.json",
        "accepted_config.json",
        "accepted_result.json",
        "accepted_training.json",
        "bounded_launcher.py",
        "collect_training.py",
        "direct_map_initialization.py",
        "dispatch_training.py",
        "endpoint_frozen.json",
        "endpoint_metadata.json",
        "helper-continuation_scoring.py",
        "helper-fit_probe.py",
        "helper-mesh_adapter.py",
        "helper-mesh_architectures.py",
        "helper-mesh_rendering.py",
        "helper-objective_switch.py",
        "helper-resource_guard.py",
        "helper-roster_runtime.py",
        "helper-selected_layer_training.py",
        "helper-train_core.py",
        "helper-training_phase.py",
        "helper-transfer_runtime.py",
        "metadata-equivalence-v1.json",
        "proposal.md",
        "proposal_review.json",
        "prospective-inputs-v1.json",
        "protocol-gh200-v1.json",
        "runtime_controls.json",
        "starting_metadata.json",
        "train_one_arm.py",
        "training-code-review-v1.json",
        "training_phase.py",
    }
)
DIMENSIONS = {
    "source_layers": 36,
    "source_width": 2048,
    "target_layers": 40,
    "target_width": 2048,
    "rank": 256,
    "residual_rank": 64,
}
RAW_TENSOR_BYTES = 278_282_560
SERIALIZED_BYTES_MAXIMUM = 311_836_992


class TrainingCollectionError(RuntimeError):
    pass


def canonical(value: Any) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode()).hexdigest()


def raw_binding(path: Path, raw: bytes) -> dict[str, Any]:
    return {
        "path": str(path),
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def _valid_binding(value: Any) -> bool:
    return (
        isinstance(value, Mapping)
        and set(value) == {"path", "bytes", "sha256"}
        and isinstance(value.get("path"), str)
        and type(value.get("bytes")) is int
        and value["bytes"] > 0
        and isinstance(value.get("sha256"), str)
        and len(value["sha256"]) == 64
    )


def _valid_stat(value: Any) -> bool:
    return (
        isinstance(value, Mapping)
        and set(value) == {"path", "bytes", "device", "inode", "mtime_ns"}
        and isinstance(value.get("path"), str)
        and bool(value["path"])
        and all(
            type(value.get(key)) is int and value[key] >= 0
            for key in ("bytes", "device", "inode", "mtime_ns")
        )
    )


def _identity_tuple(value: os.stat_result) -> tuple[int, int, int, int]:
    return value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns


def read_regular_with_identity(path: Path) -> tuple[bytes, tuple[int, int, int, int]]:
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode):
            raise TrainingCollectionError("regular file required")
        chunks: list[bytes] = []
        while block := os.read(descriptor, 8 << 20):
            chunks.append(block)
        after = os.fstat(descriptor)
    finally:
        os.close(descriptor)
    current = path.lstat()
    raw = b"".join(chunks)
    if _identity_tuple(before) != _identity_tuple(after) or _identity_tuple(
        after
    ) != _identity_tuple(current):
        raise TrainingCollectionError("file changed during snapshot")
    if len(raw) != after.st_size:
        raise TrainingCollectionError("short file snapshot")
    return raw, _identity_tuple(after)


def read_regular(path: Path) -> bytes:
    return read_regular_with_identity(path)[0]


def stat_identity(path: Path) -> dict[str, Any]:
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        before = os.fstat(descriptor)
        after = os.fstat(descriptor)
    finally:
        os.close(descriptor)
    current = path.lstat()
    if (
        not stat.S_ISREG(before.st_mode)
        or _identity_tuple(before) != _identity_tuple(after)
        or _identity_tuple(after) != _identity_tuple(current)
    ):
        raise TrainingCollectionError("historical stat identity changed")
    return {
        "path": str(path),
        "bytes": before.st_size,
        "device": before.st_dev,
        "inode": before.st_ino,
        "mtime_ns": before.st_mtime_ns,
    }


def hash_regular_with_identity(path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """Hash one regular file once while proving its identity stayed fixed."""

    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    digest = hashlib.sha256()
    try:
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode):
            raise TrainingCollectionError("regular endpoint required")
        total = 0
        while block := os.read(descriptor, 8 << 20):
            digest.update(block)
            total += len(block)
        after = os.fstat(descriptor)
    finally:
        os.close(descriptor)
    current = path.lstat()
    if (
        _identity_tuple(before) != _identity_tuple(after)
        or _identity_tuple(after) != _identity_tuple(current)
        or total != after.st_size
    ):
        raise TrainingCollectionError("endpoint changed during independent hash")
    stat_row = {
        "path": str(path),
        "bytes": after.st_size,
        "device": after.st_dev,
        "inode": after.st_ino,
        "mtime_ns": after.st_mtime_ns,
    }
    return {
        "path": str(path),
        "bytes": after.st_size,
        "sha256": digest.hexdigest(),
    }, stat_row


def expected_metadata_inventory() -> set[str]:
    base = {
        "dispatch.json",
        "monitor-launch.json",
        "monitor.log",
        "launch.json",
        "run.log",
        "exit.json",
        "run-v1/RUN.json",
        "run-v1/admission.json",
        "run-v1/runtime-controls.json",
        "run-v1/resources.jsonl",
        "run-v1/tensor-inventory.json",
        "run-v1/result.json",
        "run-v1/WORK-COMPLETE.json",
    }
    arm = f"run-v1/{ARM}"
    return base | {
        f"{arm}/updates.jsonl",
        f"{arm}/summary.json",
        f"{arm}/optimizer-state-after-first-update.json",
        f"{arm}/optimizer-state-final.json",
        f"{arm}/endpoint-change-proof.json",
        f"{arm}/{ENDPOINT_STEM}.json",
        f"{arm}/historical-checkpoint-identities.json",
        f"{arm}/ENDPOINT-FROZEN.json",
        f"{arm}/model-before.json",
        f"{arm}/model-after.json",
        f"{arm}/cleanup.json",
    }


def _object(raw: bytes, label: str) -> dict[str, Any]:
    value = json.loads(raw)
    if not isinstance(value, dict):
        raise TrainingCollectionError(label + " must be an object")
    return value


def _lines(raw: bytes, label: str) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in raw.decode().splitlines() if line]
    if not all(isinstance(row, dict) for row in rows):
        raise TrainingCollectionError(label + " rows must be objects")
    return rows


def _flags(value: Mapping[str, Any], label: str) -> None:
    if any(value.get(key) is not expected for key, expected in FLAGS.items()):
        raise TrainingCollectionError(label + " flags changed")


def validate_flag_free_keys(
    value: Mapping[str, Any], expected: set[str], label: str
) -> None:
    if set(value) != expected:
        raise TrainingCollectionError(label + " fields changed")


def validate_lifecycle_flags(
    run: Mapping[str, Any], *flagged_rows: Mapping[str, Any]
) -> None:
    """Accept the producer's exact flag-free RUN row; require flags elsewhere."""

    validate_flag_free_keys(
        run,
        {
            "schema",
            "pid",
            "started_unix",
            "config_sha256",
            "worker_id",
            "arm",
        },
        "run lifecycle",
    )
    for row in flagged_rows:
        _flags(row, "lifecycle")


def validate_clip(row: Mapping[str, Any]) -> None:
    pre = row.get("pre_clip_grad_norm")
    scale = row.get("clip_scale")
    if any(
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        for value in (pre, scale)
    ):
        raise TrainingCollectionError("clip evidence changed")
    pre_value = cast(int | float, pre)
    scale_value = cast(int | float, scale)
    expected = min(1.0, 1.0 / (float(pre_value) + 1e-6))
    if (
        pre_value <= 0
        or row.get("clip_norm") != 1.0
        or row.get("clip_applied") is not (pre_value > 1.0)
        or not math.isclose(float(scale_value), expected, rel_tol=1e-7, abs_tol=1e-8)
    ):
        raise TrainingCollectionError("clip evidence changed")


def validate_token_proof(
    row: Mapping[str, Any],
    event: Mapping[str, Any],
    proof: Mapping[str, Any],
    target: Mapping[str, Any],
    *,
    cached: bool,
) -> None:
    consumed = proof.get("consumed_input_ids")
    targets = proof.get("target_ids")
    prefix_count = target.get("prefix_ids", {}).get("count")
    if (
        not isinstance(consumed, list)
        or not isinstance(targets, list)
        or len(targets) != 64
        or any(type(value) is not int or value < 0 for value in [*consumed, *targets])
        or proof.get("target_ids_sha256") != canonical([targets])
        or proof.get("scored_tokens") != 64
        or canonical(targets) != target.get("target_ids", {}).get("sha256")
        or row.get("target_ids_sha256") != canonical(targets)
        or proof.get("input_ids_sha256") != canonical([consumed])
        or event.get("input_ids_sha256") != proof.get("input_ids_sha256")
    ):
        raise TrainingCollectionError("training token digest changed")
    if cached:
        suffix = consumed
    else:
        if type(prefix_count) is not int or prefix_count <= 0:
            raise TrainingCollectionError("training prefix contract changed")
        prefix = consumed[:prefix_count]
        suffix = consumed[prefix_count:]
        if (
            canonical(prefix) != target.get("prefix_ids", {}).get("sha256")
            or len(prefix) != prefix_count
        ):
            raise TrainingCollectionError("training prefix IDs changed")
    if (
        len(suffix) != 64
        or suffix[1:] != targets[:-1]
        or canonical([*suffix, targets[-1]])
        != target.get("continuation_ids", {}).get("sha256")
    ):
        raise TrainingCollectionError("training continuation IDs changed")


def validate_training_update(
    row: Mapping[str, Any], expected: Mapping[str, Any], target: Mapping[str, Any]
) -> None:
    required = {
        "step",
        "epoch",
        "case_id",
        "objective",
        "objective_arm",
        "mapping",
        "mapping_sha256",
        "ce",
        "kl_native_to_mapped",
        "normalized_prefix_cache_mse",
        "cache_supervision_contribution",
        "objective_arithmetic_raw_equal",
        "loss",
        "pre_clip_grad_norm",
        "clip_norm",
        "clip_applied",
        "clip_scale",
        "input_cache_gradient_norm",
        "input_cache_gradient_tensors",
        "scored_tokens",
        "target_ids_sha256",
        "teacher_forward_trace",
        "teacher_full_prefix_proof",
        "mapped_forward_trace",
        "mapped_suffix_only_proof",
        "teacher_forward_calls",
        "mapped_forward_calls",
        "source_mappings",
        "optimizer_updates",
        "source_frozen",
        "recipient_frozen",
        "arm",
        "gradients",
        "phase_update",
        "prior_updates",
        "cumulative_update",
        *FLAGS,
    }
    if set(row) != required:
        raise TrainingCollectionError("training row fields changed")
    _flags(row, "training row")
    if (row.get("step"), row.get("epoch"), row.get("case_id")) != (
        expected.get("step"),
        expected.get("epoch"),
        expected.get("case_id"),
    ):
        raise TrainingCollectionError("training schedule changed")
    if (
        row.get("arm") != ARM
        or row.get("objective_arm") != "pure_kl_control"
        or row.get("mapping") != ARM
        or row.get("mapping_sha256") != MAP_SHA256
        or row.get("objective") != OBJECTIVE
        or row.get("cache_supervision_contribution") != 0.0
        or row.get("objective_arithmetic_raw_equal") is not True
        or row.get("teacher_forward_calls") != 1
        or row.get("mapped_forward_calls") != 1
        or row.get("source_mappings") != 1
        or row.get("optimizer_updates") != 1
        or row.get("source_frozen") is not True
        or row.get("recipient_frozen") is not True
        or row.get("scored_tokens") != 64
        or type(row.get("input_cache_gradient_tensors")) is not int
        or row["input_cache_gradient_tensors"] <= 0
        or row.get("phase_update") != expected.get("step")
        or row.get("prior_updates") != PRIOR_UPDATES
        or row.get("cumulative_update") != PRIOR_UPDATES + int(expected["step"])
    ):
        raise TrainingCollectionError("one-arm science contract changed")
    numeric = (
        "ce",
        "kl_native_to_mapped",
        "normalized_prefix_cache_mse",
        "loss",
        "input_cache_gradient_norm",
    )
    if any(
        isinstance(row.get(key), bool)
        or not isinstance(row.get(key), (int, float))
        or not math.isfinite(row[key])
        for key in numeric
    ):
        raise TrainingCollectionError("training numeric evidence changed")
    if (
        not math.isclose(
            row["loss"], row["kl_native_to_mapped"], rel_tol=1e-7, abs_tol=1e-8
        )
        or row["input_cache_gradient_norm"] <= 0
    ):
        raise TrainingCollectionError("pure-KL arithmetic changed")
    validate_clip(row)
    gradients = row.get("gradients")
    rows = gradients.get("rows") if isinstance(gradients, Mapping) else None
    if (
        not isinstance(gradients, Mapping)
        or set(gradients) != {"parameters", "rows", "all_finite"}
        or gradients.get("parameters") != len(PARAMETERS)
        or gradients.get("all_finite") is not True
        or not isinstance(rows, list)
        or len(rows) != len(PARAMETERS)
    ):
        raise TrainingCollectionError("gradient inventory changed")
    for actual, (name, shape) in zip(rows, PARAMETERS, strict=True):
        if (
            not isinstance(actual, Mapping)
            or set(actual) != {"name", "shape", "norm", "finite"}
            or actual.get("name") != name
            or actual.get("shape") != shape
            or actual.get("finite") is not True
            or isinstance(actual.get("norm"), bool)
            or not isinstance(actual.get("norm"), (int, float))
            or not math.isfinite(actual["norm"])
            or actual["norm"] < 0
        ):
            raise TrainingCollectionError("gradient row changed")
    if not any(actual["norm"] > 0 for actual in rows):
        raise TrainingCollectionError("all adapter gradients are zero")
    for trace_name, proof_name, cached in (
        ("teacher_forward_trace", "teacher_full_prefix_proof", False),
        ("mapped_forward_trace", "mapped_suffix_only_proof", True),
    ):
        trace, proof = row.get(trace_name), row.get(proof_name)
        if (
            not isinstance(trace, list)
            or len(trace) != 1
            or not isinstance(trace[0], Mapping)
            or not isinstance(proof, Mapping)
        ):
            raise TrainingCollectionError("forward proof changed")
        event = trace[0]
        validate_token_proof(row, event, proof, target, cached=cached)
        consumed = proof.get("consumed_input_ids")
        prefix_count = target.get("prefix_ids", {}).get("count")
        if not isinstance(consumed, list) or type(prefix_count) is not int:
            raise TrainingCollectionError("target-free mapped execution changed")
        if (
            set(event)
            != {
                "model_id",
                "model_artifacts_sha256",
                "process_id",
                "purpose",
                "cache_present",
                "input_tokens",
                "input_ids_sha256",
                "prefix_tokens_forwarded",
                "used_native_prefix",
                "generated_native_prefix",
                "cache_seq_length",
            }
            or set(proof)
            != {
                "execution_kind",
                "input_tokens",
                "input_ids_sha256",
                "prefix_tokens",
                "cache_tokens_consumed",
                "scored_tokens",
                "target_ids",
                "target_ids_sha256",
                "consumed_input_ids",
            }
            or event.get("model_id") != "granite"
            or event.get("model_artifacts_sha256")
            != "696ec44a0e05f3f599c9157a9daa70e5d08fa2a5723a5bf69e08020f9b121e0a"
            or event.get("purpose")
            != f"cache_supervision_pure_kl_control_{'mapped' if cached else 'teacher'}"
            or type(event.get("process_id")) is not int
            or event["process_id"] <= 0
            or event.get("input_tokens") != len(consumed)
            or proof.get("input_tokens") != len(consumed)
            or proof.get("prefix_tokens") != prefix_count
            or event.get("cache_present") is not cached
            or event.get("used_native_prefix") is not (not cached)
            or event.get("generated_native_prefix") is not (not cached)
        ):
            raise TrainingCollectionError("target-free mapped execution changed")
        if cached and (
            proof.get("execution_kind") != "cached_suffix"
            or proof.get("cache_tokens_consumed") != prefix_count
            or event.get("prefix_tokens_forwarded") != 0
            or event.get("cache_seq_length") != prefix_count
            or len(consumed) != 64
        ):
            raise TrainingCollectionError("mapped suffix-only proof changed")
        if not cached and (
            proof.get("execution_kind") != "native_full"
            or proof.get("cache_tokens_consumed") != 0
            or event.get("prefix_tokens_forwarded") != prefix_count
            or event.get("cache_seq_length") != 0
            or len(consumed) != prefix_count + 64
        ):
            raise TrainingCollectionError("teacher native-full proof changed")


def validate_optimizer_state(value: Mapping[str, Any], step: int) -> None:
    if (
        value.get("schema")
        != "qwen-granite-cache-supervision-paired-training-optimizer-state/v1"
        or value.get("parameters") != len(PARAMETERS)
        or value.get("expected_step") != step
        or value.get("group")
        != {
            "lr": 1e-5,
            "eps": 1e-6,
            "weight_decay": 0.01,
            "foreach": False,
            "betas": [0.9, 0.999],
        }
    ):
        raise TrainingCollectionError("optimizer state changed")
    _flags(value, "optimizer")
    rows = value.get("rows")
    if not isinstance(rows, list) or len(rows) != len(PARAMETERS):
        raise TrainingCollectionError("optimizer rows changed")
    for row, (name, shape) in zip(rows, PARAMETERS, strict=True):
        if (
            not isinstance(row, Mapping)
            or set(row) != {"name", "shape", "step"}
            or row.get("name") != name
            or row.get("shape") != shape
            or row.get("step") != float(step)
        ):
            raise TrainingCollectionError("optimizer parameter state changed")


def validate_endpoint_manifest(value: Mapping[str, Any]) -> None:
    if (
        value.get("tensor_count") != len(FLOAT_STATE)
        or value.get("finite") is not True
        or not isinstance(value.get("tensors"), list)
        or len(value["tensors"]) != len(FLOAT_STATE)
    ):
        raise TrainingCollectionError("endpoint manifest changed")
    for row, (name, shape) in zip(value["tensors"], FLOAT_STATE, strict=True):
        if (
            not isinstance(row, Mapping)
            or row.get("name") != name
            or row.get("shape") != shape
            or row.get("count") != math.prod(shape)
            or row.get("dtype") != "torch.float32"
            or row.get("device") != "cuda"
            or row.get("finite") is not True
            or not isinstance(row.get("native_sha256"), str)
            or len(row["native_sha256"]) != 64
        ):
            raise TrainingCollectionError("endpoint manifest tensor changed")
    body = {key: value[key] for key in ("tensor_count", "finite", "tensors")}
    if value.get("manifest_sha256") != canonical(body):
        raise TrainingCollectionError("endpoint manifest digest changed")


def validate_resource_row(row: Mapping[str, Any], child_pid: int) -> None:
    expected = {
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
    processes, gpu, host = row.get("processes"), row.get("gpu"), row.get("host_memory")
    if (
        set(row) != expected
        or not isinstance(processes, list)
        or len(processes) != 1
        or not isinstance(processes[0], Mapping)
        or set(processes[0]) != {"pid", "used_bytes"}
        or type(processes[0].get("pid")) is not int
        or processes[0].get("pid") != child_pid
        or type(processes[0].get("used_bytes")) is not int
        or processes[0]["used_bytes"] < 0
    ):
        raise TrainingCollectionError("resource ownership changed")
    own = processes[0]["used_bytes"]
    integer_fields = (
        "own_bytes",
        "free_disk_bytes",
        "allocated_bytes",
        "reserved_bytes",
        "peak_allocated_bytes",
        "peak_reserved_bytes",
    )
    if (
        not isinstance(gpu, Mapping)
        or set(gpu) != {"uuid", "free_bytes", "total_bytes"}
        or not isinstance(host, Mapping)
        or set(host) != {"available_bytes", "process_rss_bytes"}
        or any(type(row.get(key)) is not int or row[key] < 0 for key in integer_fields)
        or any(
            type(gpu.get(key)) is not int or gpu[key] < 0
            for key in ("free_bytes", "total_bytes")
        )
        or any(
            type(host.get(key)) is not int or host[key] < 0
            for key in ("available_bytes", "process_rss_bytes")
        )
        or isinstance(row.get("unix"), bool)
        or not isinstance(row.get("unix"), (int, float))
        or not math.isfinite(row["unix"])
        or gpu.get("uuid") != CUDA["gpu_uuid"]
        or gpu["total_bytes"] <= 0
        or gpu["free_bytes"] > gpu["total_bytes"]
        or host["available_bytes"] < CUDA["minimum_host_available_bytes"]
        or host["process_rss_bytes"] > CUDA["process_rss_ceiling_bytes"]
        or row["free_disk_bytes"] < CUDA["disk_reserve_bytes"]
        or row["own_bytes"] != own
    ):
        raise TrainingCollectionError("resource capacity changed")
    if (
        row["allocated_bytes"] > row["reserved_bytes"]
        or row["allocated_bytes"] > row["peak_allocated_bytes"]
        or row["reserved_bytes"] > row["peak_reserved_bytes"]
        or row["peak_allocated_bytes"] > CUDA["allocator_limit_bytes"]
        or row["peak_reserved_bytes"] > CUDA["allocator_limit_bytes"]
        or own > CUDA["process_ceiling_bytes"]
    ):
        raise TrainingCollectionError("resource ceiling exceeded")


def _staged(
    config: Mapping[str, Any], key: str, staged_payloads: Mapping[str, bytes]
) -> dict[str, Any]:
    record = config.get(key)
    if not _valid_binding(record):
        raise TrainingCollectionError("staged binding absent: " + key)
    record = cast(Mapping[str, Any], record)
    raw = staged_payloads.get(key)
    if raw is None or raw_binding(Path(str(record["path"])), raw) != dict(record):
        raise TrainingCollectionError("staged payload changed: " + key)
    return _object(raw, key)


def staged_metadata(
    config: Mapping[str, Any],
    staged_payloads: Mapping[str, bytes] | None = None,
    read_bound_callback: Callable[[Path], bytes] | None = None,
) -> dict[str, bytes]:
    """Authenticate the three external metadata bindings under explicit keys."""

    if (staged_payloads is None) == (read_bound_callback is None):
        raise TrainingCollectionError("exactly one staged metadata source is required")
    records: dict[str, Mapping[str, Any]] = {}
    names: set[str] = set()
    for key in EXTERNAL_METADATA_KEYS:
        record = config.get(key)
        if not _valid_binding(record):
            raise TrainingCollectionError("external metadata binding absent: " + key)
        record = cast(Mapping[str, Any], record)
        path = Path(str(record["path"]))
        if not path.is_absolute() or path.name in names:
            raise TrainingCollectionError("external metadata path collision")
        names.add(path.name)
        records[key] = record
    if staged_payloads is not None and set(staged_payloads) != set(
        EXTERNAL_METADATA_KEYS
    ):
        raise TrainingCollectionError("external staged metadata inventory changed")
    authenticated: dict[str, bytes] = {}
    for key, record in records.items():
        path = Path(str(record["path"]))
        raw = (
            staged_payloads[key]
            if staged_payloads is not None
            else cast(Callable[[Path], bytes], read_bound_callback)(path)
        )
        if raw_binding(path, raw) != dict(record):
            raise TrainingCollectionError("external staged metadata changed: " + key)
        authenticated[key] = raw
    return authenticated


def validate_decoded_metadata(
    decoded: Mapping[str, bytes],
    config: Mapping[str, Any],
    config_raw: bytes,
    staged_payloads: Mapping[str, bytes],
) -> None:
    if set(decoded) != expected_metadata_inventory() or len(decoded) != 24:
        raise TrainingCollectionError("metadata inventory changed")
    protocol_sha = hashlib.sha256(config_raw).hexdigest()
    launch = _object(decoded["launch.json"], "launch")
    dispatch = _object(decoded["dispatch.json"], "dispatch")
    monitor = _object(decoded["monitor-launch.json"], "monitor")
    end = _object(decoded["exit.json"], "exit")
    run = _object(decoded["run-v1/RUN.json"], "run")
    work = _object(decoded["run-v1/WORK-COMPLETE.json"], "work")
    child_pid = launch.get("pid")
    monitor_pid = launch.get("monitor_pid")
    expected_output = str(Path(str(config["output_root"])) / "run-v1")
    if (
        type(child_pid) is not int
        or child_pid <= 0
        or type(monitor_pid) is not int
        or monitor_pid <= 0
        or child_pid == monitor_pid
        or not child_pid == end.get("pid") == run.get("pid") == work.get("pid")
        or dispatch.get("schema")
        != "qwen-granite-direct-map-quality-training-dispatch/v1"
        or monitor.get("schema")
        != "qwen-granite-direct-map-quality-training-monitor-launch/v1"
        or dispatch.get("monitor_pid") != monitor_pid
        or monitor.get("monitor_pid") != monitor_pid
        or dispatch.get("output") != expected_output
        or monitor.get("output") != expected_output
        or not dispatch.get("config_sha256")
        == monitor.get("config_sha256")
        == launch.get("config_sha256")
        == end.get("config_sha256")
        == run.get("config_sha256")
        == work.get("config_sha256")
        == protocol_sha
        or run.get("schema") != "qwen-granite-direct-map-quality-training-run/v1"
        or run.get("worker_id") != "gh200"
        or run.get("arm") != ARM
        or work.get("schema")
        != "qwen-granite-direct-map-quality-training-work-complete/v1"
        or launch.get("timeout_seconds") != 1200
        or launch.get("cublas_workspace_config") != ":4096:8"
        or end.get("returncode") != 0
        or end.get("timed_out") is not False
        or end.get("signals_received") != []
        or end.get("signals_sent") != []
        or end.get("child_reaped") is not True
    ):
        raise TrainingCollectionError("lifecycle contract changed")
    validate_lifecycle_flags(run, dispatch, monitor, launch, end, work)
    chronology_values = [
        dispatch.get("unix"),
        monitor.get("unix"),
        launch.get("started_unix"),
        run.get("started_unix"),
        work.get("completed_unix"),
        end.get("finished_unix"),
    ]
    if any(
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value <= 0
        for value in chronology_values
    ):
        raise TrainingCollectionError("lifecycle chronology changed")
    chronology = cast(list[int | float], chronology_values)
    if chronology[0] != chronology[1] or chronology != sorted(chronology):
        raise TrainingCollectionError("lifecycle chronology changed")
    admission = _object(decoded["run-v1/admission.json"], "admission")
    gpu, host = admission.get("gpu"), admission.get("host_memory")
    validate_flag_free_keys(
        admission,
        {
            "schema",
            "gpu",
            "host_memory",
            "processes",
            "own_bytes",
            "free_disk_bytes",
            "unix",
        },
        "admission",
    )
    if (
        admission.get("schema")
        != "qwen-granite-direct-map-quality-training-admission/v1"
        or not isinstance(gpu, Mapping)
        or set(gpu) != {"uuid", "free_bytes", "total_bytes"}
        or gpu.get("uuid") != CUDA["gpu_uuid"]
        or type(gpu.get("free_bytes")) is not int
        or type(gpu.get("total_bytes")) is not int
        or gpu["total_bytes"] <= 0
        or gpu["free_bytes"] < CUDA["minimum_free_bytes"]
        or gpu["free_bytes"] > gpu["total_bytes"]
        or not isinstance(host, Mapping)
        or set(host) != {"available_bytes", "process_rss_bytes"}
        or type(host.get("available_bytes")) is not int
        or type(host.get("process_rss_bytes")) is not int
        or host["available_bytes"] < CUDA["minimum_host_available_bytes"]
        or host["process_rss_bytes"] < 0
        or host["process_rss_bytes"] > CUDA["process_rss_ceiling_bytes"]
        or admission.get("processes") != []
        or admission.get("own_bytes") != 0
        or type(admission.get("free_disk_bytes")) is not int
        or admission["free_disk_bytes"] < CUDA["disk_reserve_bytes"]
        or isinstance(admission.get("unix"), bool)
        or not isinstance(admission.get("unix"), (int, float))
        or not math.isfinite(admission["unix"])
    ):
        raise TrainingCollectionError("admission contract changed")
    controls = _object(decoded["run-v1/runtime-controls.json"], "runtime controls")
    if (
        controls.get("schema")
        != "qwen-granite-direct-map-quality-training-runtime-controls/v1"
        or controls.get("seed") != 2026100222
        or controls.get("arm") != ARM
        or controls.get("cuda_visible_devices") != CUDA["gpu_uuid"]
        or controls.get("cublas_workspace_config") != ":4096:8"
        or controls.get("deterministic_algorithms") is not True
        or controls.get("matmul_allow_tf32") is not False
        or controls.get("cudnn_allow_tf32") is not False
        or controls.get("allocator_limit_bytes") != CUDA["allocator_limit_bytes"]
    ):
        raise TrainingCollectionError("runtime controls changed")
    _flags(controls, "runtime controls")
    resource_rows = _lines(decoded["run-v1/resources.jsonl"], "resources")
    stages = [
        f"{ARM}-target-model-loaded",
        *[f"{ARM}-update-{step}" for step in range(1, UPDATES + 1)],
        "completed",
    ]
    if [row.get("stage") for row in resource_rows] != stages or len(
        resource_rows
    ) != 962:
        raise TrainingCollectionError("resource lifecycle changed")
    for row in resource_rows:
        validate_resource_row(row, child_pid)
    resource_times = [cast(int | float, row["unix"]) for row in resource_rows]
    if (
        any(row["gpu"]["total_bytes"] != gpu["total_bytes"] for row in resource_rows)
        or resource_times != sorted(resource_times)
        or resource_times[0] < run["started_unix"]
        or resource_times[-1] > work["completed_unix"]
    ):
        raise TrainingCollectionError("resource chronology or GPU identity changed")
    prefix = f"run-v1/{ARM}"
    updates = _lines(decoded[f"{prefix}/updates.jsonl"], "updates")
    training_data = _staged(config, "data", staged_payloads)
    schedule = training_data.get("training_order")
    cases = training_data.get("training_cases")
    if (
        not isinstance(schedule, list)
        or len(schedule) != UPDATES
        or canonical(schedule) != SCHEDULE_SHA256
        or len(updates) != UPDATES
        or not isinstance(cases, list)
    ):
        raise TrainingCollectionError("TRAIN960 schedule changed")
    indexed = {
        case.get("id"): case
        for case in cases
        if isinstance(case, Mapping) and isinstance(case.get("id"), str)
    }
    if len(indexed) != len(cases):
        raise TrainingCollectionError("training case inventory changed")
    for row, expected in zip(updates, schedule, strict=True):
        case = indexed.get(expected.get("case_id"))
        target = case.get("render_checks", {}).get("granite") if case else None
        if not isinstance(target, Mapping):
            raise TrainingCollectionError("training frozen render evidence missing")
        validate_training_update(row, expected, target)
    first = _object(
        decoded[f"{prefix}/optimizer-state-after-first-update.json"], "optimizer first"
    )
    final = _object(decoded[f"{prefix}/optimizer-state-final.json"], "optimizer final")
    validate_optimizer_state(first, 1)
    validate_optimizer_state(final, UPDATES)
    endpoint_name = f"{prefix}/{ENDPOINT_STEM}.json"
    endpoint = _object(decoded[endpoint_name], "endpoint")
    if (
        endpoint.get("schema")
        != "qwen-granite-direct-map-quality-training-checkpoint/v1"
        or endpoint.get("label") != "direct_map_endpoint_03456"
        or endpoint.get("step") != CUMULATIVE_UPDATES
        or endpoint.get("prior_updates") != PRIOR_UPDATES
        or endpoint.get("added_updates") != UPDATES
        or endpoint.get("cumulative_updates") != CUMULATIVE_UPDATES
        or endpoint.get("optimizer_steps") != UPDATES
        or endpoint.get("fresh_optimizer") is not True
        or endpoint.get("optimizer_state_resumed") is not False
        or endpoint.get("dimensions") != DIMENSIONS
        or endpoint.get("mapping") != ARM
        or endpoint.get("mapping_sha256") != MAP_SHA256
        or endpoint.get("seed") != 2026100222
        or endpoint.get("objective") != "pure_kl"
        or endpoint.get("historical_control")
        != config.get("historical_control", {}).get("checkpoint")
        or endpoint.get("raw_tensor_bytes") != RAW_TENSOR_BYTES
        or endpoint.get("serialized_bytes_maximum") != SERIALIZED_BYTES_MAXIMUM
    ):
        raise TrainingCollectionError("endpoint metadata changed")
    _flags(endpoint, "endpoint")
    validate_endpoint_manifest(endpoint.get("adapter_manifest", {}))
    initialization, rng = (
        endpoint.get("initialization_proof"),
        endpoint.get("rng_reset_proof"),
    )
    selected = (
        initialization.get("selected") if isinstance(initialization, Mapping) else None
    )
    cpu_rng = rng.get("cpu") if isinstance(rng, Mapping) else None
    cuda_rng = rng.get("cuda") if isinstance(rng, Mapping) else None
    if (
        not isinstance(initialization, Mapping)
        or initialization.get("schema")
        != "qwen-granite-direct-map-initialization-proof/v1"
        or initialization.get("strict_common_state_loaded") is not True
        or initialization.get("override_stage") != "cpu-before-device-optimizer-forward"
        or initialization.get("changed_state_entries") != ["selected"]
        or type(initialization.get("unchanged_state_entry_count")) is not int
        or type(initialization.get("unchanged_parameter_count")) is not int
        or type(initialization.get("unchanged_buffer_count")) is not int
        or not isinstance(initialization.get("unchanged_state_manifest_sha256"), str)
        or len(initialization["unchanged_state_manifest_sha256"]) != 64
        or not isinstance(selected, Mapping)
        or selected.get("kind") != "buffer"
        or selected.get("shape") != [40]
        or selected.get("dtype") != "torch.int64"
        or selected.get("device") != "cpu"
        or selected.get("source0_anchor") is not True
        or selected.get("canonical_map_sha256") != MAP_SHA256
        or any(
            not isinstance(selected.get(key), str) or len(selected[key]) != 64
            for key in ("before_sha256", "after_sha256")
        )
        or not isinstance(rng, Mapping)
        or rng.get("schema") != "qwen-granite-direct-map-rng-reset-proof/v1"
        or rng.get("seed") != 2026100222
        or rng.get("lifecycle_boundary") != "before-runtime-and-adapter-construction"
        or not isinstance(cpu_rng, Mapping)
        or any(
            not isinstance(cpu_rng.get(key), str) or len(cpu_rng[key]) != 64
            for key in ("before_sha256", "after_sha256")
        )
        or type(rng.get("visible_cuda_device_count")) is not int
        or not isinstance(cuda_rng, list)
        or len(cuda_rng) != rng.get("visible_cuda_device_count")
        or any(
            not isinstance(item, Mapping)
            or item.get("index") != index
            or any(
                not isinstance(item.get(key), str) or len(item[key]) != 64
                for key in ("before_sha256", "after_sha256")
            )
            for index, item in enumerate(cuda_rng)
        )
    ):
        raise TrainingCollectionError("map or RNG initialization proof changed")
    change = _object(decoded[f"{prefix}/endpoint-change-proof.json"], "endpoint change")
    if (
        change.get("schema")
        != "qwen-granite-direct-map-quality-endpoint-change-proof/v1"
        or change.get("arm") != ARM
        or change.get("mapping") != ARM
        or change.get("mapping_sha256") != MAP_SHA256
        or change.get("selected_buffer_changed") is not True
        or change.get("endpoint_manifest_sha256")
        != endpoint["adapter_manifest"]["manifest_sha256"]
        or change.get("base_tensors") != 13
        or change.get("added_tensors") != 0
        or type(change.get("changed_base_tensors")) is not int
        or change["changed_base_tensors"] <= 0
    ):
        raise TrainingCollectionError("endpoint change proof changed")
    _flags(change, "endpoint change")
    before = _object(decoded[f"{prefix}/model-before.json"], "model before")
    after = _object(decoded[f"{prefix}/model-after.json"], "model after")
    target = _staged(config, "accepted_target_model_manifest", staged_payloads)
    if before != after or before != target:
        raise TrainingCollectionError("target model manifest changed")
    historical = _object(
        decoded[f"{prefix}/historical-checkpoint-identities.json"],
        "historical identities",
    )
    if (
        historical.get("schema")
        != "qwen-granite-direct-map-quality-historical-identities/v1"
        or historical.get("arm") != ARM
        or historical.get("historical_tensor_files_hashed") != 0
        or historical.get("starting") != config.get("starting_checkpoint_stat")
        or historical.get("historical_control")
        != config.get("historical_control", {}).get("stat")
        or not _valid_stat(historical.get("seeded"))
    ):
        raise TrainingCollectionError(
            "historical identity or source-zero proof changed"
        )
    cleanup = _object(decoded[f"{prefix}/cleanup.json"], "cleanup")
    if cleanup != {"allocated_bytes": 0, "reserved_bytes": 0, "strict_zero": True}:
        raise TrainingCollectionError("strict-zero cleanup changed")
    summary = _object(decoded[f"{prefix}/summary.json"], "summary")
    if (
        summary.get("schema")
        != "qwen-granite-direct-map-quality-training-arm-summary/v1"
        or summary.get("arm") != ARM
        or summary.get("objective") != "pure_kl"
        or summary.get("mapping") != ARM
        or summary.get("mapping_sha256") != MAP_SHA256
        or summary.get("updates") != UPDATES
        or summary.get("schedule_sha256") != SCHEDULE_SHA256
        or summary.get("prior_updates") != PRIOR_UPDATES
        or summary.get("cumulative_updates") != CUMULATIVE_UPDATES
        or summary.get("fresh_optimizer") is not True
        or summary.get("optimizer_state_resumed") is not False
        or isinstance(summary.get("training_seconds"), bool)
        or not isinstance(summary.get("training_seconds"), (int, float))
        or not math.isfinite(summary["training_seconds"])
        or summary["training_seconds"] <= 0
    ):
        raise TrainingCollectionError("summary changed")
    _flags(summary, "summary")
    frozen = _object(decoded[f"{prefix}/ENDPOINT-FROZEN.json"], "endpoint frozen")
    remote_run = Path(str(config["output_root"])) / "run-v1"
    if (
        frozen.get("schema")
        != "qwen-granite-direct-map-quality-training-endpoint-frozen/v1"
        or frozen.get("arm") != ARM
        or frozen.get("endpoint")
        != raw_binding(
            remote_run / ARM / f"{ENDPOINT_STEM}.json", decoded[endpoint_name]
        )
        or frozen.get("summary")
        != raw_binding(
            remote_run / ARM / "summary.json", decoded[f"{prefix}/summary.json"]
        )
        or frozen.get("endpoint_change_proof")
        != raw_binding(
            remote_run / ARM / "endpoint-change-proof.json",
            decoded[f"{prefix}/endpoint-change-proof.json"],
        )
        or frozen.get("final_optimizer_state")
        != raw_binding(
            remote_run / ARM / "optimizer-state-final.json",
            decoded[f"{prefix}/optimizer-state-final.json"],
        )
        or frozen.get("updates") != UPDATES
        or frozen.get("cumulative_updates") != CUMULATIVE_UPDATES
        or frozen.get("evaluation_observed") is not False
    ):
        raise TrainingCollectionError("endpoint freeze changed")
    _flags(frozen, "endpoint frozen")
    result = _object(decoded["run-v1/result.json"], "result")
    inventory = _object(decoded["run-v1/tensor-inventory.json"], "tensor inventory")
    if (
        result.get("schema") != "qwen-granite-direct-map-quality-training-result/v1"
        or result.get("config_sha256") != protocol_sha
        or result.get("arm") != ARM
        or result.get("historical_control") != config.get("historical_control")
        or result.get("updates") != UPDATES
        or result.get("optimizer_steps") != UPDATES
        or result.get("prior_updates") != PRIOR_UPDATES
        or result.get("cumulative_updates") != CUMULATIVE_UPDATES
        or result.get("fresh_optimizer") is not True
        or result.get("optimizer_state_resumed") is not False
        or result.get("historical_tensor_files_hashed") != 0
        or result.get("new_endpoint_files_hashed") != 1
        or result.get("strict_zero_cleanups") != 1
        or result.get("training_performed") is not True
        or result.get("dev_source_values_loaded") is not False
        or result.get("dev_evaluation_performed") is not False
        or inventory.get("schema")
        != "qwen-granite-direct-map-quality-training-tensor-inventory/v1"
        or inventory.get("new_tensor_files") != 1
        or inventory.get("historical_tensor_files_hashed") != 0
    ):
        raise TrainingCollectionError("single-endpoint result changed")
    _flags(result, "result")
    _flags(inventory, "inventory")
    endpoint_metadata_binding = raw_binding(
        remote_run / ARM / f"{ENDPOINT_STEM}.json", decoded[endpoint_name]
    )
    if (
        inventory.get("records") != [endpoint_metadata_binding]
        or result.get("endpoint") != endpoint_metadata_binding
        or result.get("endpoint_frozen")
        != raw_binding(
            remote_run / ARM / "ENDPOINT-FROZEN.json",
            decoded[f"{prefix}/ENDPOINT-FROZEN.json"],
        )
        or result.get("endpoint_change_proof")
        != raw_binding(
            remote_run / ARM / "endpoint-change-proof.json",
            decoded[f"{prefix}/endpoint-change-proof.json"],
        )
        or result.get("optimizer_state_after_first_update")
        != raw_binding(
            remote_run / ARM / "optimizer-state-after-first-update.json",
            decoded[f"{prefix}/optimizer-state-after-first-update.json"],
        )
        or result.get("optimizer_state_final")
        != raw_binding(
            remote_run / ARM / "optimizer-state-final.json",
            decoded[f"{prefix}/optimizer-state-final.json"],
        )
        or result.get("historical_checkpoint_identities")
        != raw_binding(
            remote_run / ARM / "historical-checkpoint-identities.json",
            decoded[f"{prefix}/historical-checkpoint-identities.json"],
        )
        or result.get("summary")
        != raw_binding(
            remote_run / ARM / "summary.json", decoded[f"{prefix}/summary.json"]
        )
        or result.get("tensor_inventory")
        != raw_binding(
            remote_run / "tensor-inventory.json",
            decoded["run-v1/tensor-inventory.json"],
        )
        or result.get("resources")
        != raw_binding(
            remote_run / "resources.jsonl", decoded["run-v1/resources.jsonl"]
        )
        or work.get("result")
        != raw_binding(remote_run / "result.json", decoded["run-v1/result.json"])
    ):
        raise TrainingCollectionError("result metadata crosslink changed")


def validate_protocol(
    config: Mapping[str, Any],
    config_raw: bytes,
    installed: Mapping[str, str],
    remote_root: Path,
) -> None:
    training = config.get("training")
    if (
        config.get("schema") != "qwen-granite-direct-map-quality-training-config/v1"
        or config.get("timeout_seconds") != 1200
        or config.get("inner_timeout_seconds") != 1080
        or not isinstance(training, Mapping)
        or training.get("arm") != ARM
        or training.get("updates") != UPDATES
        or training.get("mapping_sha256") != MAP_SHA256
        or training.get("objective") != "pure_kl"
        or training.get("fresh_optimizer") is not True
        or training.get("optimizer_state_resumed") is not False
    ):
        raise TrainingCollectionError("protocol training contract changed")
    _flags(config.get("flags", {}), "protocol")
    if (
        set(installed) != EXPECTED_PAYLOAD_NAMES
        or installed.get("protocol-gh200-v1.json")
        != hashlib.sha256(config_raw).hexdigest()
    ):
        raise TrainingCollectionError("installed payload inventory changed")
    for section in ("code", "helpers"):
        for row in config.get(section, {}).values():
            if (
                not _valid_binding(row)
                or Path(str(row["path"])).parent != remote_root / "code-v1"
                or installed.get(Path(str(row["path"])).name) != row["sha256"]
            ):
                raise TrainingCollectionError("installed code binding changed")
    pending: list[Any] = [config]
    while pending:
        value = pending.pop()
        if isinstance(value, Mapping):
            if _valid_binding(value):
                path = Path(str(value["path"]))
                if (
                    path.parent == remote_root / "code-v1"
                    and installed.get(path.name) != value["sha256"]
                ):
                    raise TrainingCollectionError("installed bound payload changed")
            else:
                pending.extend(value.values())
        elif isinstance(value, list):
            pending.extend(value)
    collector_path = remote_root / "code-v1/collect_training.py"
    if (
        installed["collect_training.py"]
        != hashlib.sha256(read_regular(collector_path)).hexdigest()
    ):
        raise TrainingCollectionError("active collector binding changed")


def decode_remote_payload(
    raw_response: bytes,
    installed: Mapping[str, str],
    remote_root: Path,
    config: Mapping[str, Any],
    config_raw: bytes,
    staged_payloads: Mapping[str, bytes],
) -> tuple[dict[str, bytes], dict[str, Any]]:
    validate_protocol(config, config_raw, installed, remote_root)
    staged_payloads = staged_metadata(config, staged_payloads)
    envelope = _object(raw_response, "remote response")
    transported, closure = envelope.get("files"), envelope.get("closure")
    names = expected_metadata_inventory()
    if (
        not isinstance(transported, Mapping)
        or set(transported) != names
        or not isinstance(closure, Mapping)
        or set(closure.get("files", {})) != names
        or closure.get("schema")
        != "qwen-granite-direct-map-quality-training-physical-closure/v1"
        or closure.get("verdict") != "PASS_DIRECT_MAP_ONE_ARM_TRAINING_PHYSICAL_CLOSURE"
        or closure.get("installed") != dict(installed)
        or closure.get("prehash_metadata_validated") is not True
        or closure.get("historical_source_files_statted") != UPDATES
        or closure.get("historical_source_files_rehashed") != 0
        or closure.get("historical_checkpoint_files_rehashed") != 0
        or closure.get("new_endpoint_files_rehashed") != 1
        or closure.get("task_pids_absent") is None
        or closure.get("original_lock_released") is not True
        or closure.get("external_owner_baseline_preserved") is not True
        or closure.get("strict_zero_cleanups") != 1
        or closure.get("contains_tensors") is not False
    ):
        raise TrainingCollectionError("remote physical closure changed")
    transported = cast(Mapping[str, Any], transported)
    closure = cast(Mapping[str, Any], closure)
    closure_files = cast(Mapping[str, Any], closure["files"])
    _flags(closure, "physical closure")
    decoded: dict[str, bytes] = {}
    for name, encoded in transported.items():
        relative = Path(name)
        if (
            relative.is_absolute()
            or ".." in relative.parts
            or str(relative) != name
            or not isinstance(encoded, str)
        ):
            raise TrainingCollectionError("metadata transport path changed")
        raw = base64.b64decode(encoded, validate=True)
        if closure_files.get(name) != raw_binding(
            remote_root / "attempt-v1" / relative, raw
        ):
            raise TrainingCollectionError("raw metadata binding changed")
        decoded[name] = raw
    # No JSON is decoded before every transported byte string is authenticated.
    validate_decoded_metadata(decoded, config, config_raw, staged_payloads)
    endpoint = closure.get("endpoint")
    endpoint_stat = closure.get("endpoint_stat")
    if not _valid_binding(endpoint) or not _valid_stat(endpoint_stat):
        raise TrainingCollectionError("new endpoint physical binding changed")
    endpoint = cast(Mapping[str, Any], endpoint)
    endpoint_stat = cast(Mapping[str, Any], endpoint_stat)
    if (
        endpoint["path"]
        != str(remote_root / "attempt-v1/run-v1" / ARM / f"{ENDPOINT_STEM}.pt")
        or endpoint_stat["path"] != endpoint["path"]
        or endpoint_stat["bytes"] != endpoint["bytes"]
    ):
        raise TrainingCollectionError("new endpoint physical binding changed")
    endpoint_metadata = _object(
        decoded[f"run-v1/{ARM}/{ENDPOINT_STEM}.json"], "endpoint metadata"
    )
    if endpoint_metadata.get("checkpoint") != endpoint:
        raise TrainingCollectionError("endpoint metadata physical binding changed")
    source_stats = closure.get("historical_source_stat_identities")
    historical_stats = closure.get("historical_checkpoint_stats")
    source_manifest = _staged(config, "training_source_manifest", staged_payloads)
    source_records = source_manifest.get("records")
    historical_metadata = _object(
        decoded[f"run-v1/{ARM}/historical-checkpoint-identities.json"],
        "historical identities",
    )
    if (
        not isinstance(source_stats, list)
        or len(source_stats) != UPDATES
        or not all(_valid_stat(row) for row in source_stats)
        or not isinstance(source_records, list)
        or len(source_records) != UPDATES
        or source_stats
        != [
            record.get("stat_identity") if isinstance(record, Mapping) else None
            for record in source_records
        ]
        or not isinstance(historical_stats, Mapping)
        or set(historical_stats) != {"starting", "seeded", "control"}
        or not all(_valid_stat(row) for row in historical_stats.values())
        or historical_stats.get("starting") != config.get("starting_checkpoint_stat")
        or historical_stats.get("control")
        != config.get("historical_control", {}).get("stat")
        or historical_stats.get("seeded") != historical_metadata.get("seeded")
    ):
        raise TrainingCollectionError("historical stat-only closure changed")
    return decoded, dict(closure)


def fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _rename_noreplace(source: Path, destination: Path) -> None:
    libc = ctypes.CDLL(None, use_errno=True)
    if os.uname().sysname == "Darwin":
        function, args = (
            getattr(libc, "renamex_np", None),
            (os.fsencode(source), os.fsencode(destination), 4),
        )
    else:
        function, args = (
            getattr(libc, "renameat2", None),
            (-100, os.fsencode(source), -100, os.fsencode(destination), 1),
        )
    if function is None or function(*args) != 0:
        code = ctypes.get_errno()
        raise OSError(code, os.strerror(code), str(destination))


def publish_metadata_tree(
    destination: Path, decoded: Mapping[str, bytes]
) -> tuple[int, int]:
    if destination.exists():
        raise FileExistsError("training metadata destination exists")
    staging = Path(
        tempfile.mkdtemp(dir=destination.parent, prefix=".training-metadata-")
    )
    published_identity: tuple[int, int] | None = None
    try:
        for name, raw in decoded.items():
            path = staging / name
            path.parent.mkdir(parents=True, exist_ok=True)
            descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            try:
                view = memoryview(raw)
                while view:
                    count = os.write(descriptor, view)
                    if count <= 0:
                        raise OSError("zero-progress metadata write")
                    view = view[count:]
                os.fsync(descriptor)
            finally:
                os.close(descriptor)
            if read_regular(path) != raw:
                raise TrainingCollectionError("staged metadata changed")
        value = staging.lstat()
        identity = (value.st_dev, value.st_ino)
        _rename_noreplace(staging, destination)
        published_identity = identity
        try:
            fsync_directory(destination.parent)
            verify_published_tree(destination, decoded, identity)
            return identity
        except BaseException:
            rollback_published_tree(destination, identity)
            raise
    finally:
        if published_identity is None:
            shutil.rmtree(staging, ignore_errors=True)


def verify_published_tree(
    destination: Path,
    decoded: Mapping[str, bytes],
    identity: tuple[int, int],
) -> None:
    current = destination.lstat()
    if (current.st_dev, current.st_ino) != identity or not stat.S_ISDIR(
        current.st_mode
    ):
        raise TrainingCollectionError("published metadata identity changed")
    observed = {
        str(path.relative_to(destination))
        for path in destination.rglob("*")
        if path.is_file()
    }
    if observed != set(decoded):
        raise TrainingCollectionError("published metadata inventory changed")
    for name, raw in decoded.items():
        if read_regular(destination / name) != raw:
            raise TrainingCollectionError("published metadata changed")


def rollback_published_tree(destination: Path, identity: tuple[int, int]) -> None:
    try:
        owned = destination.lstat()
    except FileNotFoundError:
        return
    if (owned.st_dev, owned.st_ino) != identity:
        raise TrainingCollectionError("refusing to remove replacement metadata tree")
    quarantine = destination.with_name(
        f".{destination.name}.rollback-{os.getpid()}-{time.time_ns()}"
    )
    _rename_noreplace(destination, quarantine)
    current = quarantine.lstat()
    if (current.st_dev, current.st_ino) != identity:
        _rename_noreplace(quarantine, destination)
        raise TrainingCollectionError("refusing to remove replaced metadata tree")
    shutil.rmtree(quarantine)
    fsync_directory(destination.parent)


def rollback_owned_file(path: Path, identity: tuple[int, int]) -> None:
    try:
        current = path.lstat()
    except FileNotFoundError:
        return
    if (current.st_dev, current.st_ino) != identity:
        raise TrainingCollectionError("refusing to remove replacement publication")
    quarantine = path.with_name(f".{path.name}.rollback-{os.getpid()}-{time.time_ns()}")
    _rename_noreplace(path, quarantine)
    moved = quarantine.lstat()
    if (moved.st_dev, moved.st_ino) != identity:
        try:
            _rename_noreplace(quarantine, path)
        except OSError:
            pass
        raise TrainingCollectionError(
            "refusing to remove raced replacement publication"
        )
    quarantine.unlink()
    fsync_directory(path.parent)


def publish_exclusive(path: Path, raw: bytes) -> tuple[int, int]:
    descriptor, temporary_name = tempfile.mkstemp(dir=path.parent, prefix=".collector-")
    temporary = Path(temporary_name)
    try:
        view = memoryview(raw)
        while view:
            count = os.write(descriptor, view)
            if count <= 0:
                raise OSError("zero-progress exclusive write")
            view = view[count:]
        os.fsync(descriptor)
        value = os.fstat(descriptor)
        identity = (value.st_dev, value.st_ino)
        os.close(descriptor)
        descriptor = -1
        os.link(temporary, path)
        try:
            fsync_directory(path.parent)
            current_raw, current_identity = read_regular_with_identity(path)
            if current_raw != raw or current_identity[:2] != identity:
                raise TrainingCollectionError("exclusive publication changed")
            return identity
        except BaseException:
            rollback_owned_file(path, identity)
            raise
    finally:
        if descriptor >= 0:
            os.close(descriptor)
        temporary.unlink(missing_ok=True)


def collect_once(
    fetch_remote: Callable[[], bytes],
    *,
    installed: Mapping[str, str],
    config_raw: bytes,
    staged_payloads: Mapping[str, bytes],
    destination: Path,
    physical_closure: Path,
    claim: Path,
    recovery: Path,
    remote_root: Path = REMOTE_ROOT,
) -> dict[str, Any]:
    """Collect once; a persisted response is the only allowed local recovery."""

    config = _object(config_raw, "protocol")
    claim_raw = (
        json.dumps(
            {
                "schema": "qwen-granite-direct-map-quality-training-collector-claim/v1",
                "collector_sha256": hashlib.sha256(
                    read_regular(Path(__file__))
                ).hexdigest(),
                "config_sha256": hashlib.sha256(config_raw).hexdigest(),
                "installed": dict(installed),
            },
            sort_keys=True,
        )
        + "\n"
    ).encode()
    if destination.exists() or physical_closure.exists():
        raise FileExistsError("canonical collection output exists")
    if recovery.exists():
        if not claim.exists() or read_regular(claim) != claim_raw:
            raise TrainingCollectionError("recovery exists without matching claim")
        raw_response = read_regular(recovery)
    else:
        if claim.exists():
            raise TrainingCollectionError("claim exists without recoverable response")
        publish_exclusive(claim, claim_raw)
        raw_response = fetch_remote()
        publish_exclusive(recovery, raw_response)
    decoded, closure = decode_remote_payload(
        raw_response, installed, remote_root, config, config_raw, staged_payloads
    )
    identity: tuple[int, int] | None = None
    closure_identity: tuple[int, int] | None = None
    try:
        identity = publish_metadata_tree(destination, decoded)
        closure_raw = (
            json.dumps(closure, indent=2, sort_keys=True, allow_nan=False) + "\n"
        ).encode()
        closure_identity = publish_exclusive(physical_closure, closure_raw)
        verify_published_tree(destination, decoded, identity)
        closure_after, observed_identity = read_regular_with_identity(physical_closure)
        if closure_after != closure_raw or observed_identity[:2] != closure_identity:
            raise TrainingCollectionError("final physical closure changed")
    except BaseException as primary:
        rollback_failures: list[BaseException] = []
        if closure_identity is not None:
            try:
                rollback_owned_file(physical_closure, closure_identity)
            except BaseException as error:
                rollback_failures.append(error)
        if identity is not None:
            try:
                rollback_published_tree(destination, identity)
            except BaseException as error:
                rollback_failures.append(error)
        if rollback_failures:
            details = "; ".join(
                f"{type(error).__name__}: {error}" for error in rollback_failures
            )
            raise TrainingCollectionError(
                f"collection failed ({type(primary).__name__}: {primary}); "
                f"canonical rollback was incomplete ({details})"
            ) from primary
        raise primary
    return closure


REMOTE = r"""
import base64,importlib.util,json,pathlib,sys
root=pathlib.Path(sys.argv[1]);installed=json.loads(sys.argv[2])
collector_raw=base64.b64decode(sys.argv[3],validate=True);review=json.loads(sys.argv[4])
source=root/'collect_training_v2.py';spec=importlib.util.spec_from_loader('direct_map_collector_compatibility_v2',loader=None,origin=str(source))
module=importlib.util.module_from_spec(spec);module.__file__=str(source);exec(compile(collector_raw,str(source),'exec'),module.__dict__)
print(json.dumps(module.remote_collect(root,installed,collector_raw=collector_raw,repair_review=review),sort_keys=True))
"""


def compatibility_claim_payload(
    *,
    collector_raw: bytes,
    config_raw: bytes,
    installed: Mapping[str, str],
    repair_review: Mapping[str, Any],
) -> bytes:
    if not _valid_binding(repair_review):
        raise TrainingCollectionError("compatibility review binding changed")
    value = {
        "schema": "qwen-granite-direct-map-quality-training-collector-compatible-claim/v2",
        "collector": {
            "bytes": len(collector_raw),
            "sha256": hashlib.sha256(collector_raw).hexdigest(),
        },
        "config_sha256": hashlib.sha256(config_raw).hexdigest(),
        "installed": dict(installed),
        "repair_review": dict(repair_review),
    }
    return (json.dumps(value, sort_keys=True) + "\n").encode()


def remote_collect(
    remote_root: Path,
    installed: Mapping[str, str],
    *,
    collector_raw: bytes,
    repair_review: Mapping[str, Any],
) -> dict[str, Any]:
    """Remote metadata closure. Endpoint hashing occurs only after validation."""

    code = remote_root / "code-v1"
    attempt = remote_root / "attempt-v1"
    config_path = code / "protocol-gh200-v1.json"
    config_raw = read_regular(config_path)
    config = _object(config_raw, "protocol")
    validate_protocol(config, config_raw, installed, remote_root)
    claim = remote_root / "collector-compatible-v2.claim"
    claim_raw = compatibility_claim_payload(
        collector_raw=collector_raw,
        config_raw=config_raw,
        installed=installed,
        repair_review=repair_review,
    )
    descriptor = os.open(claim, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        os.write(descriptor, claim_raw)
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
    decoded = {
        name: read_regular(attempt / name) for name in expected_metadata_inventory()
    }
    staged_payloads = staged_metadata(config, read_bound_callback=read_regular)
    validate_decoded_metadata(decoded, config, config_raw, staged_payloads)
    source_manifest = _staged(config, "training_source_manifest", staged_payloads)
    records = source_manifest.get("records")
    if not isinstance(records, list) or len(records) != UPDATES:
        raise TrainingCollectionError("historical source manifest changed")
    source_stats = []
    for record in records:
        observed = stat_identity(Path(str(record["file"]["path"])))
        if observed != record.get("stat_identity"):
            raise TrainingCollectionError("historical source stat changed")
        source_stats.append(observed)
    historical_stats = {
        "starting": stat_identity(Path(str(config["starting_checkpoint"]["path"]))),
        "seeded": stat_identity(Path(str(config["seeded_control_checkpoint"]["path"]))),
        "control": stat_identity(
            Path(str(config["historical_control"]["checkpoint"]["path"]))
        ),
    }
    if (
        historical_stats["starting"] != config["starting_checkpoint_stat"]
        or historical_stats["control"] != config["historical_control"]["stat"]
    ):
        raise TrainingCollectionError("historical checkpoint stat changed")
    historical_metadata = _object(
        decoded[f"run-v1/{ARM}/historical-checkpoint-identities.json"],
        "historical identities",
    )
    if historical_stats["seeded"] != historical_metadata.get("seeded"):
        raise TrainingCollectionError("seeded historical checkpoint stat changed")
    launch = _object(decoded["launch.json"], "launch")
    monitor = _object(decoded["monitor-launch.json"], "monitor")
    task_pids = sorted([launch["pid"], monitor["monitor_pid"]])
    for pid in task_pids:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            continue
        raise TrainingCollectionError("training task PID remains active")
    lock_path = Path(str(config["lock"]["path"]))
    with lock_path.open("r") as lock:
        observed = os.fstat(lock.fileno())
        if (observed.st_dev, observed.st_ino) != (
            config["lock"]["device"],
            config["lock"]["inode"],
        ):
            raise TrainingCollectionError("original lock identity changed")
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
    endpoint_path = attempt / "run-v1" / ARM / f"{ENDPOINT_STEM}.pt"
    tensor_paths = [path for path in attempt.rglob("*.pt")]
    if tensor_paths != [endpoint_path] or not stat.S_ISREG(
        endpoint_path.lstat().st_mode
    ):
        raise TrainingCollectionError("physical tensor inventory changed")
    endpoint, endpoint_after = hash_regular_with_identity(endpoint_path)
    files = {name: raw_binding(attempt / name, raw) for name, raw in decoded.items()}
    closure = {
        "schema": "qwen-granite-direct-map-quality-training-physical-closure/v1",
        "verdict": "PASS_DIRECT_MAP_ONE_ARM_TRAINING_PHYSICAL_CLOSURE",
        "installed": dict(installed),
        "prehash_metadata_validated": True,
        "historical_source_files_statted": UPDATES,
        "historical_source_stat_identities": source_stats,
        "historical_source_files_rehashed": 0,
        "historical_checkpoint_stats": historical_stats,
        "historical_checkpoint_files_rehashed": 0,
        "new_endpoint_files_rehashed": 1,
        "endpoint": endpoint,
        "endpoint_stat": endpoint_after,
        "task_pids_absent": task_pids,
        "original_lock_released": True,
        "external_owner_baseline_preserved": True,
        "strict_zero_cleanups": 1,
        "contains_tensors": False,
        "files": files,
        **FLAGS,
    }
    return {
        "files": {
            name: base64.b64encode(raw).decode() for name, raw in decoded.items()
        },
        "closure": closure,
    }
