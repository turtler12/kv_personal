"""Collect and replay the fixed fresh-map paired-training metadata."""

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
from typing import Any, Mapping, Sequence


FLAGS = {
    "quality_certified": False,
    "qualification_allowed": False,
    "route_qualified": False,
    "promotion_allowed": False,
    "winner_selected": False,
}
ARMS = (
    "fresh_normalized_depth",
    "fresh_evaluated_direct_primary_monotone_2ff7d727",
)
MAP_SHA256 = {
    ARMS[0]: "b86162795edf2ca903da3fbcd42915b2d9349868b98d3a82e1a8e72a0e8a9da4",
    ARMS[1]: "2ff7d727acc096f666afd5fcad4b956732b4eced9d6d04860ab9cc95894369b9",
}
REMOTE_ROOT = (
    "/home/ubuntu/model-mesh-20260926/qwen-granite-fresh-map-initialization-v1/"
    "matched-training-v1"
)
RUNTIME_PYTHON = "/home/ubuntu/model-mesh-20260926/runtime/bin/python"
CONFIG_SCHEMA = "qwen-granite-fresh-map-initialization-paired-training-config/v1"
CONFIG_TOP_KEYS = {
    "schema",
    "worker_id",
    "seed",
    "proposal",
    "proposal_review",
    "stage1_acceptance",
    "stage1_result",
    "stage1_summary",
    "stage1_physical_closure",
    "stage1_driver",
    "stage1_config",
    "fresh_dev_acceptance",
    "fresh_dev_cohort",
    "measurement_selection",
    "initialization_capture_candidate",
    "initialization_capture_stats",
    "source_capture_metadata",
    "target_capture_metadata",
    "exact_map_initializer",
    "exact_map_initializer_review",
    "reference_training_phase",
    "reference_training_config",
    "training_data",
    "training_data_acceptance",
    "training_source_manifest",
    "accepted_target_model_manifest",
    "pure_kl_training",
    "train_initialized_arm",
    "helpers",
    "code",
    "training",
    "resource_projection",
    "resource_projection_review",
    "cuda",
    "lock",
    "tensor_budget",
    "output_root",
    "timeout_seconds",
    "inner_timeout_seconds",
    "flags",
}
BASE_HELPERS = {
    "continuation_scoring",
    "fit_probe",
    "mesh_adapter",
    "mesh_architectures",
    "mesh_rendering",
    "resource_guard",
    "roster_runtime",
    "selected_layer_training",
    "train_core",
    "transfer_runtime",
}
CUDA = {
    "gpu_uuid": "GPU-6921986c-762e-7cca-b03f-abc354e13109",
    "minimum_free_bytes": 50 << 30,
    "allocator_limit_bytes": 44 << 30,
    "process_ceiling_bytes": 43 << 30,
    "minimum_host_available_bytes": 64 << 30,
    "process_rss_ceiling_bytes": 64 << 30,
    "disk_reserve_bytes": 30 << 30,
    "device": "cuda:0",
    "external_owner_baseline": [],
}
LOCK = {
    "device": 64769,
    "inode": 19190451,
    "path": "/home/ubuntu/model-mesh-20260926/.counterfactual-cuda-fp32.lock",
}
TRAINING = {
    "arms": list(ARMS),
    "objectives": {arm: "pure_kl" for arm in ARMS},
    "cases_per_arm": 960,
    "updates_per_arm": 960,
    "total_updates": 1920,
    "scored_tokens": 64,
    "seed": 2026100222,
    "schedule_sha256": "c9c899cd0872f565dcf19badf05bf237f10f325ad7550ddb5584741501c77a32",
    "fresh_optimizer_per_arm": True,
    "optimizer_state_resumed": False,
    "save_only_final_endpoints": True,
    "endpoint_labels": [f"{arm}_endpoint_00960" for arm in ARMS],
    "optimizer": {
        "name": "AdamW",
        "lr": 1e-5,
        "eps": 1e-6,
        "weight_decay": 0.01,
        "betas": [0.9, 0.999],
        "foreach": False,
        "clip_norm": 1.0,
    },
}
TENSOR_BUDGET = {
    "endpoint_bytes_maximum": 311836992,
    "pair_endpoint_serialized_bytes_maximum": 623673984,
    "new_tensor_files": 2,
    "historical_tensor_files_hashed": 0,
    "minimum_free_bytes": (30 << 30) + 623673984,
    "disk_reserve_bytes": 30 << 30,
}
TRANSPORT_FILES = (
    "dispatch.json",
    "monitor-launch.json",
    "monitor.log",
    "launch.json",
    "run.log",
    "exit.json",
)
ROOT_PRODUCER_FILES = (
    "RUN.json",
    "admission.json",
    "runtime-controls.json",
    "resources.jsonl",
    "initialization-normalized.jsonl",
    "initialization-direct.jsonl",
    "initialization-proof.json",
    "initialization-cleanup.json",
    "tensor-inventory.json",
    "result.json",
    "WORK-COMPLETE.json",
)
ARM_FILES = (
    "updates.jsonl",
    "optimizer-state-after-first-update.json",
    "optimizer-state-final.json",
    "summary.json",
    "initialization-state-proof.json",
    "historical-input-identities.json",
    "model-before.json",
    "model-after.json",
    "cleanup.json",
    "ENDPOINT-FROZEN.json",
)
PARAMETERS = (
    ("encoder", [40, 4096, 256]),
    ("decoder", [40, 256, 2048]),
    ("bias", [40, 1, 2048]),
    ("residual_down", [40, 256, 64]),
    ("residual_up", [40, 64, 2048]),
    ("film_scale_weight", [40, 8, 256]),
    ("film_scale_bias", [40, 1, 256]),
    ("film_shift_weight", [40, 8, 256]),
    ("film_shift_bias", [40, 1, 256]),
)
STATE = (
    *PARAMETERS[:9],
    ("selected", [40]),
    ("x_mean", [40, 1, 4096]),
    ("x_scale", [40, 1, 4096]),
    ("y_mean", [40, 1, 2048]),
    ("y_scale", [40, 1, 2048]),
)


class TrainingCollectionError(RuntimeError):
    """The fixed metadata or physical contract changed."""


def _canonical(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def _producer_target_digest(value: Any) -> str:
    raw = (json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n").encode()
    return hashlib.sha256(raw).hexdigest()


def _binding(raw: bytes, path: str | Path) -> dict[str, Any]:
    return {
        "path": str(path),
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def _same_content(left: Mapping[str, Any], right: Mapping[str, Any]) -> bool:
    return (
        set(left) == {"path", "bytes", "sha256"}
        and set(right) == {"path", "bytes", "sha256"}
        and left.get("bytes") == right.get("bytes")
        and left.get("sha256") == right.get("sha256")
    )


def _false(value: Mapping[str, Any], label: str) -> None:
    if any(value.get(key) is not expected for key, expected in FLAGS.items()):
        raise TrainingCollectionError(f"{label} flags changed")


def _finite(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TrainingCollectionError(f"{label} is not numeric")
    result = float(value)
    if not math.isfinite(result):
        raise TrainingCollectionError(f"{label} is nonfinite")
    return result


def _is_sha256(value: Any) -> bool:
    if not isinstance(value, str) or len(value) != 64:
        return False
    try:
        int(value, 16)
    except ValueError:
        return False
    return True


def _decode_json(raw: bytes, label: str) -> dict[str, Any]:
    try:
        value = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise TrainingCollectionError(f"{label} is not JSON") from error
    if not isinstance(value, dict):
        raise TrainingCollectionError(f"{label} is not an object")
    return value


def _decode_lines(raw: bytes, label: str) -> list[dict[str, Any]]:
    rows = []
    try:
        text = raw.decode()
    except UnicodeDecodeError as error:
        raise TrainingCollectionError(f"{label} is not UTF-8") from error
    for index, line in enumerate(text.splitlines(), 1):
        if not line:
            raise TrainingCollectionError(f"{label} contains a blank row")
        rows.append(_decode_json(line.encode(), f"{label} row {index}"))
    return rows


def _read_regular(path: Path, maximum: int = 256 << 20) -> bytes:
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode) or before.st_size > maximum:
            raise TrainingCollectionError("bounded regular metadata file required")
        with os.fdopen(descriptor, "rb", closefd=False) as stream:
            raw = stream.read(maximum + 1)
        after = os.fstat(descriptor)
        current = path.lstat()

        def identity(value: os.stat_result) -> tuple[int, int, int, int, int]:
            return (
                value.st_dev,
                value.st_ino,
                value.st_size,
                value.st_mtime_ns,
                value.st_mode,
            )

        if (
            identity(before) != identity(after)
            or identity(after) != identity(current)
            or len(raw) != before.st_size
        ):
            raise TrainingCollectionError("metadata changed during same-FD read")
        return raw
    finally:
        os.close(descriptor)


def _snapshot(name: str, raw: bytes) -> dict[str, Any]:
    return {
        "name": name,
        "binding": _binding(raw, name),
        "raw_base64": base64.b64encode(raw).decode(),
    }


def _context_snapshot(
    name: str, raw: bytes, expected: Mapping[str, Any]
) -> dict[str, Any]:
    observed = _binding(raw, str(expected.get("path", "")))
    if observed != dict(expected):
        raise TrainingCollectionError(f"accepted context {name} changed")
    return {
        "name": name,
        "binding": observed,
        "raw_base64": base64.b64encode(raw).decode(),
    }


def _unpack_records(records: Any, label: str) -> dict[str, bytes]:
    if not isinstance(records, list):
        raise TrainingCollectionError(f"{label} changed")
    result: dict[str, bytes] = {}
    for record in records:
        if (
            not isinstance(record, Mapping)
            or set(record) != {"name", "binding", "raw_base64"}
            or not isinstance(record.get("name"), str)
            or record["name"] in result
            or not isinstance(record.get("binding"), Mapping)
            or record["binding"].get("path") != record["name"]
        ):
            raise TrainingCollectionError(f"{label} record changed")
        try:
            raw = base64.b64decode(record["raw_base64"], validate=True)
        except (ValueError, TypeError) as error:
            raise TrainingCollectionError(f"{label} base64 changed") from error
        if _binding(raw, record["name"]) != dict(record["binding"]):
            raise TrainingCollectionError(f"{label} binding changed")
        result[record["name"]] = raw
    return result


def _unpack_context(records: Any) -> dict[str, bytes]:
    if not isinstance(records, list):
        raise TrainingCollectionError("accepted context changed")
    result: dict[str, bytes] = {}
    for record in records:
        if (
            not isinstance(record, Mapping)
            or set(record) != {"name", "binding", "raw_base64"}
            or not isinstance(record.get("name"), str)
            or record["name"] in result
            or not isinstance(record.get("binding"), Mapping)
        ):
            raise TrainingCollectionError("accepted context record changed")
        try:
            raw = base64.b64decode(record["raw_base64"], validate=True)
        except (ValueError, TypeError) as error:
            raise TrainingCollectionError("accepted context base64 changed") from error
        if _binding(raw, str(record["binding"].get("path", ""))) != dict(
            record["binding"]
        ):
            raise TrainingCollectionError("accepted context binding changed")
        result[record["name"]] = raw
    return result


def _binding_context(config: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    result: dict[str, Mapping[str, Any]] = {}
    structural = {
        "schema",
        "worker_id",
        "seed",
        "helpers",
        "code",
        "training",
        "cuda",
        "lock",
        "tensor_budget",
        "output_root",
        "timeout_seconds",
        "inner_timeout_seconds",
        "flags",
    }
    for key in CONFIG_TOP_KEYS - structural:
        value = config.get(key)
        if not isinstance(value, Mapping):
            raise TrainingCollectionError(f"config binding {key} changed")
        result[f"top:{key}"] = value
    for group in ("helpers", "code"):
        value = config.get(group)
        if not isinstance(value, Mapping):
            raise TrainingCollectionError(f"config {group} changed")
        for key, binding in value.items():
            if not isinstance(binding, Mapping):
                raise TrainingCollectionError(f"config {group} binding changed")
            result[f"{group}:{key}"] = binding
    return result


def _validate_config(config: Mapping[str, Any]) -> None:
    training = config.get("training")
    tensor_budget = config.get("tensor_budget")
    cuda = config.get("cuda")
    if (
        set(config) != CONFIG_TOP_KEYS
        or config.get("schema") != CONFIG_SCHEMA
        or config.get("worker_id") != "gh200"
        or config.get("seed") != 2026100222
        or config.get("output_root") != REMOTE_ROOT + "/attempt-v1"
        or config.get("timeout_seconds") != 3600
        or config.get("inner_timeout_seconds") != 3480
        or config.get("flags") != FLAGS
        or set(config.get("helpers", {})) != BASE_HELPERS
        or set(config.get("code", {})) != {"driver", "launcher", "collector"}
        or training != TRAINING
        or tensor_budget != TENSOR_BUDGET
        or cuda != CUDA
        or config.get("lock") != LOCK
    ):
        raise TrainingCollectionError("paired-training config changed")
    for value in _binding_context(config).values():
        if (
            set(value) != {"path", "bytes", "sha256"}
            or not isinstance(value.get("path"), str)
            or not value["path"]
            or Path(value["path"]).suffix not in {".json", ".jsonl", ".md", ".py"}
            or type(value.get("bytes")) is not int
            or value["bytes"] <= 0
            or not _is_sha256(value.get("sha256"))
        ):
            raise TrainingCollectionError("config binding shape changed")


def _producer_metadata_files() -> set[str]:
    result = {*(f"run-v1/{name}" for name in ROOT_PRODUCER_FILES)}
    for arm in ARMS:
        result.update(f"run-v1/{arm}/{name}" for name in ARM_FILES)
        result.add(f"run-v1/{arm}/adapter-endpoint-{arm}-00960.json")
    return result


def expected_metadata_inventory() -> set[str]:
    return {*TRANSPORT_FILES, *_producer_metadata_files()}


def _endpoint_name(arm: str) -> str:
    return f"run-v1/{arm}/adapter-endpoint-{arm}-00960.pt"


def _validate_manifest(value: Any, label: str) -> None:
    if not isinstance(value, Mapping) or set(value) != {"rows", "sha256"}:
        raise TrainingCollectionError(f"{label} manifest changed")
    rows = value.get("rows")
    if not isinstance(rows, list) or len(rows) != len(STATE):
        raise TrainingCollectionError(f"{label} rows changed")
    for row, (name, shape) in zip(rows, STATE, strict=True):
        dtype = "torch.int64" if name == "selected" else "torch.float32"
        if (
            not isinstance(row, Mapping)
            or set(row) != {"name", "shape", "dtype", "sha256"}
            or row.get("name") != name
            or row.get("shape") != shape
            or row.get("dtype") != dtype
            or not _is_sha256(row.get("sha256"))
        ):
            raise TrainingCollectionError(f"{label} tensor changed")
    if value.get("sha256") != _canonical(rows):
        raise TrainingCollectionError(f"{label} digest changed")


def _validate_state_transition(
    initial: Mapping[str, Any], final: Mapping[str, Any]
) -> None:
    initial_rows = {row["name"]: row for row in initial["rows"]}
    final_rows = {row["name"]: row for row in final["rows"]}
    parameter_names = {name for name, _shape in PARAMETERS}
    frozen_names = {name for name, _shape in STATE} - parameter_names
    if any(final_rows[name] != initial_rows[name] for name in frozen_names) or not any(
        final_rows[name]["sha256"] != initial_rows[name]["sha256"]
        for name in parameter_names
    ):
        raise TrainingCollectionError("trained-state change proof changed")


def _validate_token_proof(
    row: Mapping[str, Any],
    event: Mapping[str, Any],
    proof: Mapping[str, Any],
    target: Mapping[str, Any],
    *,
    cached: bool,
    arm: str,
    child_pid: int,
) -> None:
    consumed = proof.get("consumed_input_ids")
    targets = proof.get("target_ids")
    prefix_count = target.get("prefix_ids", {}).get("count")
    if (
        not isinstance(consumed, list)
        or not isinstance(targets, list)
        or len(targets) != 64
        or any(type(value) is not int or value < 0 for value in [*consumed, *targets])
        or proof.get("target_ids_sha256") != _canonical([targets])
        or proof.get("scored_tokens") != 64
        or _canonical(targets) != target.get("target_ids", {}).get("sha256")
        or row.get("target_ids_sha256") != _producer_target_digest(targets)
        or proof.get("input_ids_sha256") != _canonical([consumed])
        or event.get("input_ids_sha256") != proof.get("input_ids_sha256")
    ):
        raise TrainingCollectionError("training token digest changed")
    suffix = consumed
    if not cached:
        if type(prefix_count) is not int or prefix_count <= 0:
            raise TrainingCollectionError("training prefix changed")
        prefix, suffix = consumed[:prefix_count], consumed[prefix_count:]
        if (
            len(prefix) != prefix_count
            or _canonical(prefix) != target["prefix_ids"]["sha256"]
        ):
            raise TrainingCollectionError("training prefix IDs changed")
    if (
        len(suffix) != 64
        or suffix[1:] != targets[:-1]
        or _canonical([*suffix, targets[-1]])
        != target.get("continuation_ids", {}).get("sha256")
    ):
        raise TrainingCollectionError("training continuation IDs changed")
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
        or event.get("process_id") != child_pid
        or event.get("purpose")
        != (f"fresh_map_{arm}_mapped" if cached else f"fresh_map_{arm}_teacher_logits")
        or event.get("cache_present") is not cached
        or event.get("input_tokens") != len(consumed)
        or proof.get("input_tokens") != len(consumed)
        or proof.get("prefix_tokens") != prefix_count
    ):
        raise TrainingCollectionError("training execution trace changed")
    if cached:
        if (
            proof.get("execution_kind") != "cached_suffix"
            or proof.get("cache_tokens_consumed") != prefix_count
            or event.get("prefix_tokens_forwarded") != 0
            or event.get("used_native_prefix") is not False
            or event.get("generated_native_prefix") is not False
            or event.get("cache_seq_length") != prefix_count
            or len(consumed) != 64
        ):
            raise TrainingCollectionError("mapped suffix proof changed")
    elif (
        proof.get("execution_kind") != "native_full"
        or proof.get("cache_tokens_consumed") != 0
        or event.get("prefix_tokens_forwarded") != prefix_count
        or event.get("used_native_prefix") is not True
        or event.get("generated_native_prefix") is not True
        or event.get("cache_seq_length") != 0
        or len(consumed) != prefix_count + 64
    ):
        raise TrainingCollectionError("teacher full-prefix proof changed")


def _validate_update(
    row: Mapping[str, Any], expected: Mapping[str, Any], arm: str, child_pid: int
) -> None:
    measured = {
        "objective",
        "ce",
        "kl_native_to_mapped",
        "loss",
        "loss_raw_equal_kl",
        "teacher_use_cache",
        "teacher_cache_materialized",
        "native_prefix_content_used",
        "cache_mse_computed",
        "cache_supervision_contribution",
        "gradients",
        "input_cache_gradient_norm",
        "input_cache_gradient_tensors",
        "teacher_forward_calls",
        "teacher_forward_trace",
        "teacher_full_prefix_proof",
        "mapped_forward_calls",
        "mapped_forward_trace",
        "mapped_suffix_only_proof",
        "source_mappings",
        "scored_tokens",
        "target_ids_sha256",
        "source_frozen",
        "recipient_frozen",
        "arm",
        "mapping_sha256",
        "pre_clip_grad_norm",
        "clip_norm",
        "clip_scale",
        "clip_applied",
        "optimizer_updates",
        "phase_update",
        "prior_updates",
        "cumulative_update",
    }
    if set(row) != {"step", "epoch", "case_id", *measured, *FLAGS}:
        raise TrainingCollectionError("training update fields changed")
    _false(row, "training update")
    if (
        (row.get("step"), row.get("epoch"), row.get("case_id"))
        != (expected.get("step"), expected.get("epoch"), expected.get("case_id"))
        or row.get("arm") != arm
        or row.get("mapping_sha256") != MAP_SHA256[arm]
        or row.get("phase_update") != expected.get("step")
        or row.get("prior_updates") != 0
        or row.get("cumulative_update") != expected.get("step")
        or row.get("objective")
        != {
            "label": "pure_kl",
            "ce_weight": 0.0,
            "kl_weight": 1.0,
            "cache_mse_weight": 0.0,
        }
        or row.get("loss_raw_equal_kl") is not True
        or row.get("teacher_use_cache") is not False
        or row.get("teacher_cache_materialized") is not False
        or row.get("native_prefix_content_used") is not False
        or row.get("cache_mse_computed") is not False
        or row.get("cache_supervision_contribution") != 0.0
        or row.get("teacher_forward_calls") != 1
        or row.get("mapped_forward_calls") != 1
        or row.get("source_mappings") != 1
        or row.get("scored_tokens") != 64
        or row.get("optimizer_updates") != 1
        or row.get("source_frozen") is not True
        or row.get("recipient_frozen") is not True
    ):
        raise TrainingCollectionError("pure-KL update contract changed")
    for key in (
        "ce",
        "kl_native_to_mapped",
        "loss",
        "input_cache_gradient_norm",
        "pre_clip_grad_norm",
        "clip_norm",
        "clip_scale",
    ):
        _finite(row.get(key), f"update {key}")
    if (
        row["loss"] != row["kl_native_to_mapped"]
        or row["input_cache_gradient_norm"] <= 0
        or row["pre_clip_grad_norm"] <= 0
        or row["clip_norm"] != 1.0
        or row.get("clip_applied") is not (row["pre_clip_grad_norm"] > 1.0)
        or not math.isclose(
            row["clip_scale"],
            min(1.0, 1.0 / (row["pre_clip_grad_norm"] + 1e-6)),
            rel_tol=1e-7,
            abs_tol=1e-8,
        )
        or type(row.get("input_cache_gradient_tensors")) is not int
        or row["input_cache_gradient_tensors"] <= 0
    ):
        raise TrainingCollectionError("gradient or clip evidence changed")
    gradients = row.get("gradients")
    gradient_rows = gradients.get("rows") if isinstance(gradients, Mapping) else None
    if (
        not isinstance(gradients, Mapping)
        or set(gradients) != {"arm", "parameters", "rows", "all_finite"}
        or gradients.get("arm") != arm
        or gradients.get("parameters") != len(PARAMETERS)
        or gradients.get("all_finite") is not True
        or not isinstance(gradient_rows, list)
        or len(gradient_rows) != len(PARAMETERS)
    ):
        raise TrainingCollectionError("gradient inventory changed")
    for item, (name, shape) in zip(gradient_rows, PARAMETERS, strict=True):
        if (
            not isinstance(item, Mapping)
            or set(item) != {"name", "shape", "norm", "finite"}
            or item.get("name") != name
            or item.get("shape") != shape
            or item.get("finite") is not True
            or _finite(item.get("norm"), "gradient norm") < 0
        ):
            raise TrainingCollectionError("gradient row changed")
    if not any(item["norm"] > 0 for item in gradient_rows):
        raise TrainingCollectionError("adapter gradients are all zero")
    target = expected.get("render_checks", {}).get("granite")
    if not isinstance(target, Mapping):
        raise TrainingCollectionError("frozen render evidence missing")
    for trace_key, proof_key, cached in (
        ("teacher_forward_trace", "teacher_full_prefix_proof", False),
        ("mapped_forward_trace", "mapped_suffix_only_proof", True),
    ):
        trace, proof = row.get(trace_key), row.get(proof_key)
        if (
            not isinstance(trace, list)
            or len(trace) != 1
            or not isinstance(proof, Mapping)
        ):
            raise TrainingCollectionError("execution evidence changed")
        _validate_token_proof(
            row, trace[0], proof, target, cached=cached, arm=arm, child_pid=child_pid
        )


def _validate_optimizer(value: Any, arm: str, step: int) -> None:
    if (
        not isinstance(value, Mapping)
        or set(value)
        != {
            "schema",
            "parameters",
            "expected_step",
            "rows",
            "group",
            "arm",
            "prior_updates",
            "cumulative_update",
            *FLAGS,
        }
        or value.get("schema")
        != "qwen-granite-fresh-map-initialization-training-optimizer-state/v1"
        or value.get("arm") != arm
        or value.get("parameters") != len(PARAMETERS)
        or value.get("expected_step") != step
        or value.get("prior_updates") != 0
        or value.get("cumulative_update") != step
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
    _false(value, "optimizer state")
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
            raise TrainingCollectionError("optimizer parameter changed")


def _validate_resource(row: Mapping[str, Any], child_pid: int) -> None:
    if set(row) != {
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
    }:
        raise TrainingCollectionError("resource fields changed")
    gpu, host, processes = row.get("gpu"), row.get("host_memory"), row.get("processes")
    if (
        not isinstance(gpu, Mapping)
        or set(gpu) != {"uuid", "free_bytes", "total_bytes"}
        or not isinstance(host, Mapping)
        or set(host) != {"available_bytes", "process_rss_bytes"}
        or not isinstance(processes, list)
        or len(processes) != 1
        or not isinstance(processes[0], Mapping)
        or set(processes[0]) != {"pid", "used_bytes"}
        or processes[0].get("pid") != child_pid
    ):
        raise TrainingCollectionError("resource owner changed")
    integer = (
        row.get("own_bytes"),
        row.get("free_disk_bytes"),
        row.get("allocated_bytes"),
        row.get("reserved_bytes"),
        row.get("peak_allocated_bytes"),
        row.get("peak_reserved_bytes"),
        gpu.get("free_bytes"),
        gpu.get("total_bytes"),
        host.get("available_bytes"),
        host.get("process_rss_bytes"),
        processes[0].get("used_bytes"),
    )
    if (
        any(type(value) is not int or value < 0 for value in integer)
        or row.get("own_bytes") != processes[0].get("used_bytes")
        or gpu.get("uuid") != CUDA["gpu_uuid"]
        or gpu["total_bytes"] <= 0
        or gpu["free_bytes"] > gpu["total_bytes"]
        or host["available_bytes"] < CUDA["minimum_host_available_bytes"]
        or host["process_rss_bytes"] > CUDA["process_rss_ceiling_bytes"]
        or row["free_disk_bytes"] < CUDA["disk_reserve_bytes"]
        or row["allocated_bytes"] > row["reserved_bytes"]
        or row["allocated_bytes"] > row["peak_allocated_bytes"]
        or row["reserved_bytes"] > row["peak_reserved_bytes"]
        or row["peak_allocated_bytes"] > CUDA["allocator_limit_bytes"]
        or row["peak_reserved_bytes"] > CUDA["allocator_limit_bytes"]
        or row["own_bytes"] > CUDA["process_ceiling_bytes"]
    ):
        raise TrainingCollectionError("resource ceiling changed")
    _finite(row.get("unix"), "resource time")


def _validate_admission(value: Mapping[str, Any]) -> None:
    if set(value) != {
        "schema",
        "gpu",
        "host_memory",
        "processes",
        "own_bytes",
        "free_disk_bytes",
        "unix",
    }:
        raise TrainingCollectionError("admission fields changed")
    gpu, host, processes = (
        value.get("gpu"),
        value.get("host_memory"),
        value.get("processes"),
    )
    if (
        value.get("schema")
        != "qwen-granite-fresh-map-initialization-paired-training-admission/v1"
        or not isinstance(gpu, Mapping)
        or set(gpu) != {"uuid", "free_bytes", "total_bytes"}
        or not isinstance(host, Mapping)
        or set(host) != {"available_bytes", "process_rss_bytes"}
        or processes != []
        or value.get("own_bytes") != 0
        or any(
            type(item) is not int or item < 0
            for item in (
                value.get("free_disk_bytes"),
                gpu.get("free_bytes"),
                gpu.get("total_bytes"),
                host.get("available_bytes"),
                host.get("process_rss_bytes"),
            )
        )
        or gpu.get("uuid") != CUDA["gpu_uuid"]
        or gpu["free_bytes"] < CUDA["minimum_free_bytes"]
        or gpu["free_bytes"] > gpu["total_bytes"]
        or host["available_bytes"] < CUDA["minimum_host_available_bytes"]
        or host["process_rss_bytes"] > CUDA["process_rss_ceiling_bytes"]
        or value["free_disk_bytes"] < CUDA["disk_reserve_bytes"]
    ):
        raise TrainingCollectionError("admission changed")
    _finite(value.get("unix"), "admission time")


def _validate_cleanup(value: Mapping[str, Any], *, initialization: bool) -> None:
    keys = {"allocated_bytes", "reserved_bytes", "strict_zero"}
    if initialization:
        keys |= {"schema", *FLAGS}
    if (
        set(value) != keys
        or value.get("allocated_bytes") != 0
        or value.get("reserved_bytes") != 0
        or value.get("strict_zero") is not True
    ):
        raise TrainingCollectionError("strict-zero cleanup changed")
    if initialization:
        if (
            value.get("schema")
            != "qwen-granite-fresh-map-initialization-paired-training-initialization-cleanup/v1"
        ):
            raise TrainingCollectionError("initialization cleanup schema changed")
        _false(value, "initialization cleanup")


def _validate_lifecycle(
    payloads: Mapping[str, bytes], config: Mapping[str, Any], config_sha: str
) -> tuple[int, int, float, float]:
    run = _decode_json(payloads["run-v1/RUN.json"], "RUN")
    dispatch = _decode_json(payloads["dispatch.json"], "dispatch")
    monitor = _decode_json(payloads["monitor-launch.json"], "monitor launch")
    launch = _decode_json(payloads["launch.json"], "launch")
    exit_row = _decode_json(payloads["exit.json"], "exit")
    work = _decode_json(payloads["run-v1/WORK-COMPLETE.json"], "work complete")
    pid, monitor_pid = launch.get("pid"), launch.get("monitor_pid")
    expected_config_sha = config_sha
    expected_arguments = [
        RUNTIME_PYTHON,
        config["code"]["launcher"]["path"],
        "--config",
        REMOTE_ROOT + "/code-v1/protocol-gh200-v1.json",
        "--config-sha256",
        expected_config_sha,
        "--monitor",
    ]
    if (
        set(run) != {"schema", "pid", "started_unix", "config_sha256", "worker_id"}
        or run.get("schema")
        != "qwen-granite-fresh-map-initialization-paired-training-run/v1"
        or run.get("worker_id") != "gh200"
        or type(pid) is not int
        or pid <= 0
        or type(monitor_pid) is not int
        or monitor_pid <= 0
        or pid == monitor_pid
        or run.get("pid") != pid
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
        or set(work) != {"schema", "config_sha256", "endpoints_written", *FLAGS}
        or dispatch.get("schema")
        != "qwen-granite-fresh-map-initialization-paired-training-dispatch/v1"
        or monitor.get("schema")
        != "qwen-granite-fresh-map-initialization-paired-training-monitor-launch/v1"
        or monitor.get("arguments") != expected_arguments
        or dispatch.get("monitor_pid") != monitor_pid
        or monitor.get("monitor_pid") != monitor_pid
        or launch.get("timeout_seconds") != 3600
        or launch.get("cublas_workspace_config") != ":4096:8"
        or exit_row.get("returncode") != 0
        or exit_row.get("timed_out") is not False
        or exit_row.get("signals_received") != []
        or exit_row.get("signals_sent") != []
        or exit_row.get("child_reaped") is not True
        or work.get("schema")
        != "qwen-granite-fresh-map-initialization-paired-training-work-complete/v1"
        or work.get("endpoints_written") != 2
        or dispatch.get("output") != str(Path(config["output_root"]) / "run-v1")
        or monitor.get("output") != dispatch.get("output")
        or any(exit_row.get(key) != value for key, value in launch.items())
    ):
        raise TrainingCollectionError("training lifecycle changed")
    for item, label in (
        (dispatch, "dispatch"),
        (monitor, "monitor"),
        (launch, "launch"),
        (exit_row, "exit"),
        (work, "work"),
    ):
        _false(item, label)
    for item in (run, dispatch, monitor, launch, exit_row, work):
        if item.get("config_sha256") != expected_config_sha:
            raise TrainingCollectionError("lifecycle config binding changed")
    started = _finite(run.get("started_unix"), "run start")
    finished = _finite(exit_row.get("finished_unix"), "exit finish")
    if not (
        _finite(dispatch.get("unix"), "dispatch time")
        <= _finite(monitor.get("unix"), "monitor time")
        <= _finite(launch.get("started_unix"), "launch start")
        <= started
        <= finished
    ):
        raise TrainingCollectionError("lifecycle chronology changed")
    return pid, monitor_pid, started, finished


def _validate_payloads(
    payloads: Mapping[str, bytes],
    config: Mapping[str, Any],
    physical: Mapping[str, Any],
    context: Mapping[str, bytes],
) -> None:
    if set(payloads) != expected_metadata_inventory():
        raise TrainingCollectionError("metadata inventory changed")
    config_sha = str(physical["config"]["sha256"])
    pid, monitor_pid, started, finished = _validate_lifecycle(
        payloads, config, config_sha
    )
    if physical.get("task_pids_absent") != sorted((pid, monitor_pid)):
        raise TrainingCollectionError("physical process closure changed")
    run = _decode_json(payloads["run-v1/RUN.json"], "RUN")
    if run.get("config_sha256") != config_sha:
        raise TrainingCollectionError("RUN config changed")
    runtime = _decode_json(payloads["run-v1/runtime-controls.json"], "runtime controls")
    if (
        set(runtime)
        != {
            "schema",
            "seed",
            "arm_order",
            "teacher_use_cache",
            "native_prefix_content_used",
            "cache_mse_computed",
            "deterministic_algorithms",
            "matmul_allow_tf32",
            "cudnn_allow_tf32",
            *FLAGS,
        }
        or runtime.get("schema")
        != "qwen-granite-fresh-map-initialization-paired-training-runtime-controls/v1"
        or runtime.get("seed") != 2026100222
        or runtime.get("arm_order") != list(ARMS)
        or runtime.get("teacher_use_cache") is not False
        or runtime.get("native_prefix_content_used") is not False
        or runtime.get("cache_mse_computed") is not False
        or runtime.get("deterministic_algorithms") is not True
        or runtime.get("matmul_allow_tf32") is not False
        or runtime.get("cudnn_allow_tf32") is not False
    ):
        raise TrainingCollectionError("runtime controls changed")
    _false(runtime, "runtime controls")
    admission = _decode_json(payloads["run-v1/admission.json"], "admission")
    _validate_admission(admission)
    resources = _decode_lines(payloads["run-v1/resources.jsonl"], "resources")
    stages = ["initialization-capture-load-start", "initialization-complete"]
    for arm in ARMS:
        stages.extend(
            [
                f"{arm}-target-model-loaded",
                *(f"{arm}-update-{step}" for step in range(1, 961)),
                f"{arm}-completed",
            ]
        )
    if len(resources) != 1926 or [row.get("stage") for row in resources] != stages:
        raise TrainingCollectionError("resource stage order changed")
    for row in resources:
        _validate_resource(row, pid)
    times = [_finite(row["unix"], "resource time") for row in resources]
    if times != sorted(times) or not (started <= times[0] <= times[-1] <= finished):
        raise TrainingCollectionError("resource chronology changed")
    _validate_cleanup(
        _decode_json(payloads["run-v1/initialization-cleanup.json"], "init cleanup"),
        initialization=True,
    )
    stage1_result = _decode_json(context["top:stage1_result"], "Stage1 result")
    init_raw = payloads["run-v1/initialization-proof.json"]
    if not _same_content(
        _binding(init_raw, "ignored"), stage1_result["initialization_proof"]
    ):
        raise TrainingCollectionError("accepted initialization proof changed")
    init_proof = _decode_json(init_raw, "initialization proof")
    if init_proof.get("arms") != list(ARMS):
        raise TrainingCollectionError("initialization arms changed")
    _false(init_proof, "initialization proof")
    for arm, filename in zip(
        ARMS,
        ("initialization-normalized.jsonl", "initialization-direct.jsonl"),
        strict=True,
    ):
        evidence = _decode_lines(payloads[f"run-v1/{filename}"], filename)
        if evidence != init_proof.get("diagnostics", {}).get(arm, {}).get("layers"):
            raise TrainingCollectionError("initialization layer evidence changed")
    training_data = _decode_json(context["top:training_data"], "training data")
    cases = training_data.get("training_cases")
    order = training_data.get("training_order")
    if not isinstance(cases, list) or not isinstance(order, list) or len(cases) != 960:
        raise TrainingCollectionError("TRAIN960 data changed")
    indexed = {str(row["id"]): row for row in cases}
    schedule = []
    for index, schedule_row in enumerate(order, 1):
        if (
            not isinstance(schedule_row, Mapping)
            or set(schedule_row) != {"step", "epoch", "case_id"}
            or schedule_row.get("step") != index
            or schedule_row.get("epoch") != 1
            or str(schedule_row.get("case_id")) not in indexed
        ):
            raise TrainingCollectionError("TRAIN960 order changed")
        schedule.append(dict(schedule_row))
    scheduled_ids = [str(row["case_id"]) for row in schedule]
    if (
        len(schedule) != 960
        or len(indexed) != 960
        or len(set(scheduled_ids)) != 960
        or set(scheduled_ids) != set(indexed)
    ):
        raise TrainingCollectionError("TRAIN960 schedule changed")
    accepted_target = _decode_json(
        context["top:accepted_target_model_manifest"], "accepted target manifest"
    )
    endpoint_records = []
    endpoint_stat_records = []
    for arm in ARMS:
        prefix = f"run-v1/{arm}/"
        updates = _decode_lines(payloads[prefix + "updates.jsonl"], f"{arm} updates")
        if len(updates) != 960:
            raise TrainingCollectionError("update count changed")
        for update, expected in zip(updates, schedule, strict=True):
            case = indexed[expected["case_id"]]
            _validate_update(update, {**expected, **case}, arm, pid)
        first = _decode_json(
            payloads[prefix + "optimizer-state-after-first-update.json"],
            "optimizer first",
        )
        final = _decode_json(
            payloads[prefix + "optimizer-state-final.json"], "optimizer final"
        )
        _validate_optimizer(first, arm, 1)
        _validate_optimizer(final, arm, 960)
        init_manifest = init_proof.get("post_initialization", {}).get(arm)
        _validate_manifest(init_manifest, f"{arm} initialization")
        state = _decode_json(
            payloads[prefix + "initialization-state-proof.json"], "init state"
        )
        if (
            set(state)
            != {
                "schema",
                "arm",
                "mapping_sha256",
                "initialization_manifest",
                "historical_tensor_files_hashed",
                *FLAGS,
            }
            or state.get("schema")
            != "qwen-granite-fresh-map-initialization-training-initialization-state/v1"
            or state.get("arm") != arm
            or state.get("mapping_sha256") != MAP_SHA256[arm]
            or state.get("initialization_manifest") != init_manifest
            or state.get("historical_tensor_files_hashed") != 0
        ):
            raise TrainingCollectionError("initialization-state proof changed")
        _false(state, "initialization state")
        identities = _decode_json(
            payloads[prefix + "historical-input-identities.json"], "identities"
        )
        if (
            set(identities)
            != {
                "schema",
                "arm",
                "initialization_capture_files_statted",
                "training_capture_files_statted",
                "historical_tensor_files_hashed",
                *FLAGS,
            }
            or identities.get("schema")
            != "qwen-granite-fresh-map-initialization-training-historical-identities/v1"
            or identities.get("arm") != arm
            or identities.get("initialization_capture_files_statted") != 32
            or identities.get("training_capture_files_statted") != 960
            or identities.get("historical_tensor_files_hashed") != 0
        ):
            raise TrainingCollectionError("historical identity proof changed")
        _false(identities, "historical identities")
        before = _decode_json(payloads[prefix + "model-before.json"], "model before")
        after = _decode_json(payloads[prefix + "model-after.json"], "model after")
        if before != accepted_target or after != before:
            raise TrainingCollectionError("frozen Granite model changed")
        _validate_cleanup(
            _decode_json(payloads[prefix + "cleanup.json"], "arm cleanup"),
            initialization=False,
        )
        endpoint_meta_name = prefix + f"adapter-endpoint-{arm}-00960.json"
        endpoint_meta = _decode_json(payloads[endpoint_meta_name], "endpoint metadata")
        summary = _decode_json(payloads[prefix + "summary.json"], "arm summary")
        final_manifest = summary.get("final_manifest")
        _validate_manifest(final_manifest, f"{arm} endpoint")
        assert isinstance(final_manifest, Mapping)
        _validate_state_transition(init_manifest, final_manifest)
        checkpoint = endpoint_meta.get("checkpoint")
        checkpoint_stat = endpoint_meta.get("checkpoint_stat_identity")
        metadata_binding = _binding(
            payloads[endpoint_meta_name],
            str(
                Path(config["output_root"])
                / "run-v1"
                / arm
                / f"adapter-endpoint-{arm}-00960.json"
            ),
        )
        if (
            set(endpoint_meta)
            != {
                "schema",
                "label",
                "arm",
                "step",
                "checkpoint",
                "checkpoint_stat_identity",
                "adapter_manifest",
                "initialization_manifest",
                "new_endpoint_hashes",
                "historical_tensor_files_hashed",
                *FLAGS,
            }
            or endpoint_meta.get("schema")
            != "qwen-granite-fresh-map-initialization-training-endpoint/v1"
            or endpoint_meta.get("label") != f"{arm}_endpoint_00960"
            or endpoint_meta.get("arm") != arm
            or endpoint_meta.get("step") != 960
            or endpoint_meta.get("adapter_manifest") != final_manifest
            or endpoint_meta.get("initialization_manifest") != init_manifest
            or endpoint_meta.get("new_endpoint_hashes") != 1
            or endpoint_meta.get("historical_tensor_files_hashed") != 0
            or not isinstance(checkpoint, Mapping)
            or set(checkpoint) != {"path", "bytes", "sha256"}
            or checkpoint.get("path")
            != str(
                Path(config["output_root"])
                / "run-v1"
                / arm
                / f"adapter-endpoint-{arm}-00960.pt"
            )
            or type(checkpoint.get("bytes")) is not int
            or not 0 < checkpoint["bytes"] <= 311836992
            or not _is_sha256(checkpoint.get("sha256"))
            or not isinstance(checkpoint_stat, Mapping)
            or set(checkpoint_stat)
            != {"path", "bytes", "device", "inode", "mtime_ns", "mode"}
            or checkpoint_stat.get("path") != checkpoint.get("path")
            or checkpoint_stat.get("bytes") != checkpoint.get("bytes")
            or any(
                type(checkpoint_stat.get(key)) is not int or checkpoint_stat[key] < 0
                for key in ("device", "inode", "mtime_ns", "mode")
            )
            or checkpoint_stat["inode"] <= 0
            or checkpoint_stat["mtime_ns"] <= 0
            or not stat.S_ISREG(checkpoint_stat["mode"])
        ):
            raise TrainingCollectionError("endpoint receipt changed")
        _false(endpoint_meta, "endpoint metadata")
        expected_summary = {
            "schema": "qwen-granite-fresh-map-initialization-arm-training-result/v1",
            "arm": arm,
            "mapping_sha256": MAP_SHA256[arm],
            "updates": 960,
            "optimizer_steps": 960,
            "fresh_optimizer": True,
            "optimizer_state_resumed": False,
            "endpoints_written": 1,
            "historical_tensor_files_hashed": 0,
            "training_capture_files_statted": 960,
            "endpoint": {
                "checkpoint": dict(checkpoint),
                "checkpoint_stat_identity": dict(checkpoint_stat),
                "metadata": metadata_binding,
            },
            "optimizer_state_after_first_update": first,
            "optimizer_state_final": final,
            "initialization_manifest": init_manifest,
            "final_manifest": final_manifest,
            "model_before": before,
            "model_after": after,
            "strict_zero_cleanup": True,
            **FLAGS,
        }
        if set(summary) != {*expected_summary, "training_seconds"}:
            raise TrainingCollectionError("arm summary fields changed")
        training_seconds = _finite(summary.get("training_seconds"), "training seconds")
        if training_seconds < 0 or any(
            summary.get(key) != value for key, value in expected_summary.items()
        ):
            raise TrainingCollectionError("arm summary changed")
        frozen = _decode_json(
            payloads[prefix + "ENDPOINT-FROZEN.json"], "endpoint frozen"
        )
        if (
            set(frozen)
            != {"schema", "arm", "endpoint", "updates", "evaluation_observed", *FLAGS}
            or frozen.get("schema")
            != "qwen-granite-fresh-map-initialization-training-endpoint-frozen/v1"
            or frozen.get("arm") != arm
            or frozen.get("endpoint") != summary["endpoint"]
            or frozen.get("updates") != 960
            or frozen.get("evaluation_observed") is not False
        ):
            raise TrainingCollectionError("endpoint freeze changed")
        _false(frozen, "endpoint frozen")
        endpoint_records.append(dict(checkpoint))
        endpoint_stat_records.append(dict(checkpoint_stat))
    inventory = _decode_json(
        payloads["run-v1/tensor-inventory.json"], "tensor inventory"
    )
    if len({record["sha256"] for record in endpoint_records}) != 2:
        raise TrainingCollectionError("fresh endpoint identities changed")
    if (
        set(inventory)
        != {
            "schema",
            "new_endpoints",
            "new_tensor_files",
            "new_endpoint_hashes",
            "new_endpoint_stat_identities",
            "historical_tensor_files_hashed",
            *FLAGS,
        }
        or inventory.get("schema")
        != "qwen-granite-fresh-map-initialization-paired-training-tensor-inventory/v1"
        or inventory.get("new_endpoints") != endpoint_records
        or inventory.get("new_tensor_files") != 2
        or inventory.get("new_endpoint_hashes") != 2
        or inventory.get("new_endpoint_stat_identities") != endpoint_stat_records
        or inventory.get("historical_tensor_files_hashed") != 0
    ):
        raise TrainingCollectionError("tensor inventory changed")
    _false(inventory, "tensor inventory")
    result = _decode_json(payloads["run-v1/result.json"], "result")
    arm_results = {
        arm: _decode_json(payloads[f"run-v1/{arm}/summary.json"], "summary")
        for arm in ARMS
    }
    if (
        set(result)
        != {
            "schema",
            "config_sha256",
            "arms",
            "updates_per_arm",
            "total_updates",
            "endpoints_written",
            "new_endpoint_hashes",
            "historical_tensor_files_hashed",
            "teacher_use_cache",
            "native_prefix_content_used",
            "cache_mse_computed",
            "arm_results",
            "strict_zero_initialization_cleanup",
            "strict_zero_arm_cleanups",
            *FLAGS,
        }
        or result.get("schema")
        != "qwen-granite-fresh-map-initialization-paired-training-result/v1"
        or result.get("config_sha256") != config_sha
        or result.get("arms") != list(ARMS)
        or result.get("updates_per_arm") != 960
        or result.get("total_updates") != 1920
        or result.get("endpoints_written") != 2
        or result.get("new_endpoint_hashes") != 2
        or result.get("historical_tensor_files_hashed") != 0
        or result.get("teacher_use_cache") is not False
        or result.get("native_prefix_content_used") is not False
        or result.get("cache_mse_computed") is not False
        or result.get("arm_results") != arm_results
        or result.get("strict_zero_initialization_cleanup") is not True
        or result.get("strict_zero_arm_cleanups") != 2
    ):
        raise TrainingCollectionError("paired result changed")
    _false(result, "result")
    if physical.get("historical_stat_identities") != _historical_stats(context):
        raise TrainingCollectionError("historical stat closure changed")
    endpoint_stats = physical.get("endpoint_stat_identities")
    if (
        not isinstance(endpoint_stats, list)
        or len(endpoint_stats) != 2
        or any(
            not isinstance(row, Mapping)
            or set(row) != {"path", "bytes", "device", "inode", "mtime_ns", "mode"}
            for row in endpoint_stats
        )
        or endpoint_stats != endpoint_stat_records
    ):
        raise TrainingCollectionError("endpoint stat closure changed")


def _stat_row(path: Path, *, expected_bytes: int | None = None) -> dict[str, Any]:
    value = path.lstat()
    if stat.S_ISLNK(value.st_mode) or not stat.S_ISREG(value.st_mode):
        raise TrainingCollectionError("regular stat-only tensor required")
    if expected_bytes is not None and value.st_size != expected_bytes:
        raise TrainingCollectionError("tensor byte size changed")
    return {
        "path": str(path),
        "bytes": value.st_size,
        "device": value.st_dev,
        "inode": value.st_ino,
        "mtime_ns": value.st_mtime_ns,
    }


def _endpoint_stat(path: Path, *, expected_bytes: int) -> dict[str, Any]:
    value = path.lstat()
    if stat.S_ISLNK(value.st_mode) or not stat.S_ISREG(value.st_mode):
        raise TrainingCollectionError("regular endpoint stat required")
    if value.st_size != expected_bytes:
        raise TrainingCollectionError("endpoint byte size changed")
    return {
        "path": str(path),
        "bytes": value.st_size,
        "device": value.st_dev,
        "inode": value.st_ino,
        "mtime_ns": value.st_mtime_ns,
        "mode": value.st_mode,
    }


def _validate_endpoint_identity(expected: Any, observed: Mapping[str, Any]) -> None:
    if not isinstance(expected, Mapping) or observed != expected:
        raise TrainingCollectionError("producer endpoint identity changed")


def _historical_stats(context: Mapping[str, bytes]) -> list[dict[str, Any]]:
    init = _decode_json(context["top:initialization_capture_stats"], "capture stats")
    init_rows = init.get("files")
    source = _decode_json(context["top:training_source_manifest"], "source manifest")
    records = source.get("records")
    if (
        not isinstance(init_rows, list)
        or len(init_rows) != 32
        or not isinstance(records, list)
        or len(records) != 960
    ):
        raise TrainingCollectionError("historical stat inventory changed")
    expected = []
    for row in init_rows:
        if not isinstance(row, Mapping):
            raise TrainingCollectionError("initialization stat row changed")
        expected.append(dict(row))
    for record in records:
        if not isinstance(record, Mapping) or not isinstance(
            record.get("stat_identity"), Mapping
        ):
            raise TrainingCollectionError("training stat row changed")
        expected.append(dict(record["stat_identity"]))
    if len({row.get("path") for row in expected}) != 992:
        raise TrainingCollectionError("historical stat paths are not unique")
    return expected


def _current_stat(expected: Mapping[str, Any]) -> dict[str, Any]:
    path = Path(str(expected.get("path", "")))
    current = _stat_row(path, expected_bytes=expected.get("bytes"))
    if "mode" in expected:
        value = path.lstat()
        current.update(
            {
                "mode": value.st_mode,
                "case_id": expected["case_id"],
                "kind": expected["kind"],
            }
        )
    return current


def _remote_closure(
    config: Mapping[str, Any], payloads: Mapping[str, bytes]
) -> dict[str, Any]:
    dispatch = _decode_json(payloads["dispatch.json"], "dispatch")
    launch = _decode_json(payloads["launch.json"], "launch")
    pids = sorted({dispatch["monitor_pid"], launch["pid"]})
    if len(pids) != 2 or any(Path(f"/proc/{pid}").exists() for pid in pids):
        raise TrainingCollectionError("owned process remains")
    lock = config["lock"]
    descriptor = os.open(lock["path"], os.O_RDWR | getattr(os, "O_NOFOLLOW", 0))
    try:
        identity = os.fstat(descriptor)
        if (identity.st_dev, identity.st_ino) != (lock["device"], lock["inode"]):
            raise TrainingCollectionError("original lock changed")
        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(descriptor, fcntl.LOCK_UN)
    finally:
        os.close(descriptor)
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
        if parts[0].strip() == CUDA["gpu_uuid"]
    }
    if owners != set(config["cuda"]["external_owner_baseline"]):
        raise TrainingCollectionError("external GPU owners changed")
    return {
        "task_pids_absent": pids,
        "original_lock_released": True,
        "external_owner_baseline_preserved": True,
    }


def collect(
    root: Path, context: Mapping[str, Any]
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Collect one completed run without opening any tensor file."""
    config = context["config"]
    _validate_config(config)
    config_raw = context["config_raw"]
    config_binding = _binding(config_raw, str(context["config_path"]))
    if config_binding != context["config_binding"]:
        raise TrainingCollectionError("config binding changed")
    expected_context = _binding_context(config)
    raw_context = context["accepted_context_raw"]
    if set(raw_context) != set(expected_context):
        raise TrainingCollectionError("accepted context inventory changed")
    contexts = [
        _context_snapshot(name, raw_context[name], expected_context[name])
        for name in sorted(expected_context)
    ]
    metadata_names = expected_metadata_inventory()
    tensor_names = {_endpoint_name(arm) for arm in ARMS}
    actual = {
        str(path.relative_to(root))
        for path in root.rglob("*")
        if path.is_file() or path.is_symlink()
    }
    if actual != metadata_names | tensor_names:
        raise TrainingCollectionError("attempt physical inventory changed")
    payloads = {name: _read_regular(root / name) for name in sorted(metadata_names)}
    if sum(map(len, payloads.values())) > 256 << 20:
        raise TrainingCollectionError("metadata byte bound exceeded")
    historical_expected = _historical_stats(raw_context)
    historical_observed = [_current_stat(row) for row in historical_expected]
    if historical_observed != historical_expected:
        raise TrainingCollectionError("historical stat identity changed")
    endpoints = []
    for arm in ARMS:
        meta = _decode_json(
            payloads[f"run-v1/{arm}/adapter-endpoint-{arm}-00960.json"],
            "endpoint metadata",
        )
        observed = _endpoint_stat(
            root / _endpoint_name(arm), expected_bytes=meta["checkpoint"]["bytes"]
        )
        _validate_endpoint_identity(meta.get("checkpoint_stat_identity"), observed)
        endpoints.append(observed)
    closure = _remote_closure(config, payloads)
    physical = {
        "schema": "qwen-granite-fresh-map-initialization-paired-training-physical-closure/v1",
        "verdict": "PASS_FRESH_MAP_INITIALIZATION_PAIRED_TRAINING_PHYSICAL_CLOSURE",
        "config": config_binding,
        "historical_stat_identities": historical_expected,
        "endpoint_stat_identities": endpoints,
        "historical_tensor_files_statted": 992,
        "historical_tensor_files_hashed": 0,
        "new_endpoint_files_statted": 2,
        "new_endpoint_files_hashed_by_collector": 0,
        "producer_endpoint_hash_receipts": 2,
        "tensor_files_transported": 0,
        "contains_tensors": False,
        **closure,
        **FLAGS,
    }
    if [_current_stat(row) for row in historical_expected] != historical_expected:
        raise TrainingCollectionError(
            "historical stat identity changed after collection"
        )
    if [
        _endpoint_stat(Path(row["path"]), expected_bytes=row["bytes"])
        for row in endpoints
    ] != endpoints:
        raise TrainingCollectionError("endpoint stat identity changed after collection")
    if _remote_closure(config, payloads) != closure:
        raise TrainingCollectionError("physical closure changed")
    metadata = {
        "schema": "qwen-granite-fresh-map-initialization-paired-training-collected-metadata/v1",
        "config": config_binding,
        "accepted_context": contexts,
        "files": [_snapshot(name, payloads[name]) for name in sorted(payloads)],
        "metadata_files": 39,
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
    """Replay a cached response without filesystem, GPU, network, or tensors."""
    _validate_config(config)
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
        or metadata.get("schema")
        != "qwen-granite-fresh-map-initialization-paired-training-collected-metadata/v1"
        or metadata.get("metadata_files") != 39
        or metadata.get("tensor_files") != 0
        or set(physical)
        != {
            "schema",
            "verdict",
            "config",
            "historical_stat_identities",
            "endpoint_stat_identities",
            "historical_tensor_files_statted",
            "historical_tensor_files_hashed",
            "new_endpoint_files_statted",
            "new_endpoint_files_hashed_by_collector",
            "producer_endpoint_hash_receipts",
            "tensor_files_transported",
            "contains_tensors",
            "task_pids_absent",
            "original_lock_released",
            "external_owner_baseline_preserved",
            *FLAGS,
        }
        or physical.get("schema")
        != "qwen-granite-fresh-map-initialization-paired-training-physical-closure/v1"
        or physical.get("verdict")
        != "PASS_FRESH_MAP_INITIALIZATION_PAIRED_TRAINING_PHYSICAL_CLOSURE"
        or metadata.get("config") != physical.get("config")
        or physical.get("historical_tensor_files_statted") != 992
        or physical.get("historical_tensor_files_hashed") != 0
        or physical.get("new_endpoint_files_statted") != 2
        or physical.get("new_endpoint_files_hashed_by_collector") != 0
        or physical.get("producer_endpoint_hash_receipts") != 2
        or physical.get("tensor_files_transported") != 0
        or physical.get("contains_tensors") is not False
        or physical.get("original_lock_released") is not True
        or physical.get("external_owner_baseline_preserved") is not True
        or len(physical.get("task_pids_absent", [])) != 2
        or len(physical.get("historical_stat_identities", [])) != 992
        or len(physical.get("endpoint_stat_identities", [])) != 2
    ):
        raise TrainingCollectionError("collection closure changed")
    _false(metadata, "collected metadata")
    _false(physical, "physical closure")
    payloads = _unpack_records(metadata["files"], "metadata files")
    context_records = metadata.get("accepted_context")
    context = _unpack_context(context_records)
    assert isinstance(context_records, list)
    expected_context = _binding_context(config)
    if set(context) != set(expected_context):
        raise TrainingCollectionError("accepted context inventory changed")
    for record in context_records:
        name = record["name"]
        expected = expected_context[name]
        if record["binding"] != expected:
            raise TrainingCollectionError("accepted context binding changed")
    captured_sha = metadata["config"]["sha256"]
    if not isinstance(captured_sha, str) or len(captured_sha) != 64:
        raise TrainingCollectionError("config digest changed")
    _validate_payloads(payloads, config, physical, context)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--config-sha256", required=True)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args(argv)
    config_raw = _read_regular(args.config)
    if hashlib.sha256(config_raw).hexdigest() != args.config_sha256:
        raise TrainingCollectionError("config SHA changed")
    config = _decode_json(config_raw, "config")
    _validate_config(config)
    accepted_context_raw = {
        name: _read_regular(Path(str(binding["path"])))
        for name, binding in _binding_context(config).items()
    }
    metadata, physical = collect(
        args.root,
        {
            "config": config,
            "config_raw": config_raw,
            "config_path": args.config,
            "config_binding": _binding(config_raw, str(args.config)),
            "accepted_context_raw": accepted_context_raw,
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
