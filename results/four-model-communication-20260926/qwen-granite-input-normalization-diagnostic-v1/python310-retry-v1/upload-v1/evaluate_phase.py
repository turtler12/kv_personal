"""Fixed TRAIN-only input-normalization diagnostic for Qwen3 -> Granite."""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.util
import json
import os
import signal
import stat
import sys
import time
import traceback
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

CONFIG_SCHEMA = "qwen-granite-input-normalization-diagnostic-config/v1"
RESULT_SCHEMA = "qwen-granite-input-normalization-diagnostic-result/v1"
CPU_SCHEMA = "qwen-granite-input-normalization-diagnostic-cpu-validation/v1"
SELECTION_SCHEMA = "qwen-granite-input-normalization-selection/v1"
WORKER = "gh200"
SEED = 2026100222
TIMEOUT = 600
INNER_TIMEOUT = 480
OUTPUT_ROOT = "/home/ubuntu/model-mesh-20260926/qwen-granite-input-normalization-diagnostic-v1-python310-retry-v1/attempt-v1"
ARMS = (
    "original_map_original_stats",
    "direct_map_original_stats",
    "direct_map_recalibrated_x_stats",
)
FLAGS = {
    "quality_certified": False,
    "qualification_allowed": False,
    "route_qualified": False,
    "promotion_allowed": False,
    "winner_selected": False,
}
TOP_KEYS = {
    "schema",
    "worker_id",
    "seed",
    "reference_evaluation_driver",
    "reference_evaluation_config",
    "selection",
    "selection_review",
    "proposal",
    "proposal_review",
    "normalization_intervention",
    "normalization_intervention_review",
    "normalization_summary",
    "normalization_summary_review",
    "resource_projection",
    "resource_projection_review",
    "cache_error_metrics",
    "cache_error_metrics_review",
    "common_checkpoint",
    "common_checkpoint_stat",
    "code",
    "cuda",
    "lock",
    "limits",
    "output_root",
    "timeout_seconds",
    "inner_timeout_seconds",
    "flags",
}
CODE_KEYS = {"driver", "launcher", "collector"}
BINDING_KEYS = {"path", "bytes", "sha256"}
LIMITS = {
    "minimum_free_bytes": 50 << 30,
    "allocator_limit_bytes": 44 << 30,
    "process_ceiling_bytes": 43 << 30,
    "minimum_host_available_bytes": 64 << 30,
    "process_rss_ceiling_bytes": 64 << 30,
    "disk_reserve_bytes": 30 << 30,
}
PARITY = {"kl_maximum": 1e-5, "nll_delta_maximum": 1e-4, "argmax_matches": 64}
PROPOSAL_SELECTION_REVIEW_SHA256 = (
    "957cdde14e342ba52b85fce6e6267b59f78c8faf78b3b425efabb2d069006c8f"
)
METRICS_REVIEW_SHA256 = (
    "04811df5e519f881c2513ed5f771148d83b6165d0f96dc669a505e0cd37b7d28"
)
INTERVENTION_SHA256 = "61f0a8093544923bed10966444ab94b4eef84b70b858e5c44df596dbbdef4c07"
INTERVENTION_TEST_SHA256 = (
    "698539291bee18d0aac6c56022eae13e4505887a12dba0dc2e9d43e786608c6a"
)
METRICS_SHA256 = "927114cdba9d407e70b21de80f9a76252570519f69a229be4533f68a862d48b1"
SUMMARY_SHA256 = "175baa462769897cde7ad48972350c10ff9fde63dc7d17dca4f33f71548d7f62"
SUMMARY_TEST_SHA256 = "38f2b9cbb372e6f3e14d6b88ca43ce554255d7603b5f3f0ac18d5a052c1886a9"
SUMMARY_REVIEW_SHA256 = (
    "0579eeb56a41b0ddede0476854f7a324c0970d1e2fa050bc7393d60aadb31461"
)
PROJECTION_SHA256 = "1559b62583cdcbb96745e53d41d13d6474134715cb705f367434fda20f2881f8"
PROJECTION_REVIEW_SHA256 = (
    "02f3d144dc3e1b65ac3bfdeb21e018d6d1d414932752b02ba0512a58e0d55e37"
)
PROJECTION_SCRIPT_SHA256 = (
    "e28907cbdcd97819054f6aac01d34743b9c4143ac052f41d4fb2626f91b7e933"
)
COMMON_CHECKPOINT = {
    "path": "/home/ubuntu/model-mesh-20260926/qwen-granite-matched-fresh-coverage-v1/training-budget-contract-v1/attempt-v1/run-v1/training/adapter-endpoint-02496.pt",
    "bytes": 278_287_737,
    "sha256": "b682a83ec6e989abffc7a028f1930fb979fb75b367ce7814894275ff3d04530b",
}
COMMON_CHECKPOINT_STAT = {
    "path": COMMON_CHECKPOINT["path"],
    "bytes": COMMON_CHECKPOINT["bytes"],
    "device": 64_769,
    "inode": 29_304_139,
    "mtime_ns": 1_791_091_738_260_437_991,
}
PROJECTION_KEYS = {
    "schema",
    "inputs",
    "shapes",
    "calibration_aligned_storage_bytes",
    "one_layer_feature_bytes",
    "one_native_content_bytes",
    "one_source_content_bytes",
    "full_logits_upper_bytes",
    "added_gpu_envelope_bytes",
    "projected_allocated_bytes",
    "projected_reserved_bytes",
    "projected_process_gpu_bytes",
    "projected_process_rss_bytes",
    "allocator_limit_bytes",
    "process_gpu_limit_bytes",
    "process_rss_limit_bytes",
    "producer_metadata_limit_bytes",
    "outer_timeout_seconds",
    "inner_timeout_seconds",
    "planning_estimate_only_runtime_caps_enforced",
    "tensor_values_read",
    "gpu_used",
    *FLAGS,
}
PROJECTION_SHAPES = {
    "arms": 3,
    "calibration_cases": 32,
    "measurement_cases": 32,
    "calibration_aligned_tokens": 15_837,
    "calibration_sampled_rows": 13_464,
    "max_source_prefix_tokens": 617,
    "max_target_prefix_tokens": 714,
    "target_vocab_upper_bound": 262_144,
}


class NormalizationDiagnosticError(RuntimeError):
    """The frozen normalization diagnostic contract was not satisfied."""


def canonical(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def read_regular(path: Path) -> bytes:
    descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    try:
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode):
            raise NormalizationDiagnosticError(f"not a regular file: {path}")
        chunks = []
        while True:
            chunk = os.read(descriptor, 1 << 20)
            if not chunk:
                break
            chunks.append(chunk)
        raw = b"".join(chunks)
        after = os.fstat(descriptor)
    finally:
        os.close(descriptor)
    if (before.st_dev, before.st_ino, before.st_size) != (
        after.st_dev,
        after.st_ino,
        after.st_size,
    ) or len(raw) != after.st_size:
        raise NormalizationDiagnosticError(f"file changed while reading: {path}")
    return raw


def binding(raw: bytes, path: Path) -> dict[str, Any]:
    return {
        "path": str(path),
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def bound_bytes(record: Mapping[str, Any], label: str) -> tuple[Path, bytes]:
    if set(record) != BINDING_KEYS:
        raise NormalizationDiagnosticError(f"{label} binding changed")
    path = Path(str(record["path"]))
    raw = read_regular(path)
    if binding(raw, path) != dict(record):
        raise NormalizationDiagnosticError(f"{label} bytes changed")
    return path, raw


def load_module(name: str, path: Path, raw: bytes) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None:
        raise NormalizationDiagnosticError(f"cannot load module: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    exec(compile(raw, str(path), "exec"), module.__dict__)
    return module


def stat_identity(path: Path) -> dict[str, Any]:
    row = path.lstat()
    if path.is_symlink() or not stat.S_ISREG(row.st_mode):
        raise NormalizationDiagnosticError(f"tensor path is not regular: {path}")
    return {
        "path": str(path),
        "bytes": row.st_size,
        "device": row.st_dev,
        "inode": row.st_ino,
        "mtime_ns": row.st_mtime_ns,
    }


def false_flags(record: Mapping[str, Any], label: str) -> None:
    if any(record.get(key) is not False for key in FLAGS):
        raise NormalizationDiagnosticError(f"{label} qualification flags changed")


def same_content(left: Any, right: Any) -> bool:
    return (
        isinstance(left, Mapping)
        and isinstance(right, Mapping)
        and set(left) == BINDING_KEYS
        and set(right) == BINDING_KEYS
        and left.get("bytes") == right.get("bytes")
        and left.get("sha256") == right.get("sha256")
    )


def write_json(path: Path, value: Any) -> dict[str, Any]:
    raw = (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    with path.open("xb") as stream:
        view = memoryview(raw)
        while view:
            written = stream.write(view)
            if written is None or written <= 0:
                raise NormalizationDiagnosticError("short metadata write")
            view = view[written:]
        stream.flush()
        os.fsync(stream.fileno())
    return binding(raw, path)


def append_json(path: Path, value: Any) -> int:
    raw = (
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    ).encode()
    with path.open("ab") as stream:
        view = memoryview(raw)
        while view:
            written = stream.write(view)
            if written is None or written <= 0:
                raise NormalizationDiagnosticError("short metadata append")
            view = view[written:]
        stream.flush()
        os.fsync(stream.fileno())
    return len(raw)


def cpu_resource_row(stage: str, torch: Any) -> dict[str, Any]:
    if torch.cuda.is_initialized():
        raise NormalizationDiagnosticError("CUDA initialized during CPU calibration")
    try:
        status = {
            line.split(":", 1)[0]: line.split(":", 1)[1].strip()
            for line in Path("/proc/self/status").read_text().splitlines()
            if ":" in line
        }
        memory = {
            line.split(":", 1)[0]: line.split(":", 1)[1].strip()
            for line in Path("/proc/meminfo").read_text().splitlines()
            if ":" in line
        }
        rss = int(status["VmRSS"].split()[0]) * 1024
        available = int(memory["MemAvailable"].split()[0]) * 1024
    except (OSError, KeyError, ValueError, IndexError) as error:
        raise NormalizationDiagnosticError(
            "CPU resource evidence unavailable"
        ) from error
    if rss > LIMITS["process_rss_ceiling_bytes"]:
        raise NormalizationDiagnosticError("CPU calibration RSS ceiling exceeded")
    if available < LIMITS["minimum_host_available_bytes"]:
        raise NormalizationDiagnosticError("CPU calibration host floor violated")
    return {
        "schema": "qwen-granite-input-normalization-diagnostic-cpu-resource/v1",
        "stage": stage,
        "recorded_unix": time.time(),
        "process_rss_bytes": rss,
        "host_available_bytes": available,
        "gpu_initialized": False,
        **FLAGS,
    }


def _run_cleanup_steps(
    primary: BaseException | None, steps: Sequence[tuple[str, Any]]
) -> list[str]:
    current = primary
    failures = []
    for label, action in steps:
        try:
            action()
        except BaseException as error:
            detail = f"{label}: {type(error).__name__}: {error}"
            failures.append(detail)
            if current is None:
                current = error
            else:
                notes = list(getattr(current, "cleanup_notes", []))
                notes.append(detail)
                setattr(current, "cleanup_notes", notes)
                add_note = getattr(current, "add_note", None)
                if callable(add_note):
                    add_note(f"secondary cleanup failure: {detail}")
    if primary is None and current is not None:
        raise current
    return failures


def validate_config(config: Mapping[str, Any], raw: bytes, claimed: str) -> None:
    if set(config) != TOP_KEYS or config.get("schema") != CONFIG_SCHEMA:
        raise NormalizationDiagnosticError("config schema or keys changed")
    if hashlib.sha256(raw).hexdigest() != claimed:
        raise NormalizationDiagnosticError("config SHA changed")
    if (
        config.get("worker_id") != WORKER
        or config.get("seed") != SEED
        or config.get("timeout_seconds") != TIMEOUT
        or config.get("inner_timeout_seconds") != INNER_TIMEOUT
        or config.get("output_root") != OUTPUT_ROOT
        or config.get("flags") != FLAGS
        or config.get("limits") != LIMITS
        or set(config.get("code", {})) != CODE_KEYS
    ):
        raise NormalizationDiagnosticError("fixed config envelope changed")
    for label in TOP_KEYS - {
        "schema",
        "worker_id",
        "seed",
        "code",
        "cuda",
        "lock",
        "limits",
        "common_checkpoint_stat",
        "common_checkpoint",
        "output_root",
        "timeout_seconds",
        "inner_timeout_seconds",
        "flags",
    }:
        if (
            not isinstance(config.get(label), Mapping)
            or set(config[label]) != BINDING_KEYS
        ):
            raise NormalizationDiagnosticError(f"{label} binding changed")
    for label, record in config["code"].items():
        if not isinstance(record, Mapping) or set(record) != BINDING_KEYS:
            raise NormalizationDiagnosticError(f"code.{label} binding changed")
    if (
        not isinstance(config.get("common_checkpoint"), Mapping)
        or set(config["common_checkpoint"]) != BINDING_KEYS
        or not isinstance(config.get("common_checkpoint_stat"), Mapping)
        or set(config["common_checkpoint_stat"])
        != {"path", "bytes", "device", "inode", "mtime_ns"}
    ):
        raise NormalizationDiagnosticError("common checkpoint binding changed")
    if (
        config["common_checkpoint"] != COMMON_CHECKPOINT
        or config["common_checkpoint_stat"] != COMMON_CHECKPOINT_STAT
    ):
        raise NormalizationDiagnosticError("common checkpoint lineage changed")
    if set(config.get("cuda", {})) != {
        "gpu_uuid",
        "device",
        "external_owner_baseline",
        "allocator_limit_bytes",
        "process_ceiling_bytes",
        "minimum_free_bytes",
        "minimum_host_available_bytes",
        "process_rss_ceiling_bytes",
        "disk_reserve_bytes",
    }:
        raise NormalizationDiagnosticError("CUDA contract changed")
    if (
        config["cuda"]["device"] != "cuda:0"
        or config["cuda"]["external_owner_baseline"] != []
        or any(config["cuda"].get(key) != LIMITS[key] for key in LIMITS)
    ):
        raise NormalizationDiagnosticError("CUDA limits changed")


def _validate_selection(selection: Mapping[str, Any]) -> dict[str, Any]:
    wanted = {
        "schema",
        "provenance",
        "selection_rule",
        "calibration",
        "measurement",
        "case_disjoint",
        "article_disjoint",
        "source_file_disjoint",
        "outcome_blind",
        "tensor_values_read",
        "new_dev_cases",
        *FLAGS,
    }
    if set(selection) != wanted or selection.get("schema") != SELECTION_SCHEMA:
        raise NormalizationDiagnosticError("selection schema changed")
    false_flags(selection, "selection")
    if (
        selection.get("case_disjoint") is not True
        or selection.get("article_disjoint") is not True
        or selection.get("source_file_disjoint") is not True
        or selection.get("outcome_blind") is not True
        or selection.get("tensor_values_read") is not False
        or selection.get("new_dev_cases") != 0
    ):
        raise NormalizationDiagnosticError("selection disjointness changed")
    provenance = selection.get("provenance")
    if (
        not isinstance(provenance, Mapping)
        or set(provenance) != {"data", "source_manifest"}
        or any(
            not isinstance(item, Mapping) or set(item) != BINDING_KEYS
            for item in provenance.values()
        )
    ):
        raise NormalizationDiagnosticError("selection provenance changed")
    for label in ("calibration", "measurement"):
        block = selection.get(label)
        if not isinstance(block, Mapping) or set(block) != {
            "case_ids",
            "case_ids_sha256",
            "original_steps",
            "cases",
            "records",
            "bucket_counts",
        }:
            raise NormalizationDiagnosticError(f"{label} selection block changed")
    calibration = selection["calibration"]["cases"]
    measurement = selection["measurement"]["cases"]
    records = selection["calibration"]["records"] + selection["measurement"]["records"]
    if not all(
        isinstance(rows, list) and len(rows) == 32
        for rows in (calibration, measurement)
    ):
        raise NormalizationDiagnosticError("selection must contain balanced TRAIN32+32")
    if not isinstance(records, list) or len(records) != 64:
        raise NormalizationDiagnosticError("source record inventory changed")
    ids_a = [row.get("id") for row in calibration]
    ids_b = [row.get("id") for row in measurement]
    if (
        any(not isinstance(item, str) or not item for item in ids_a + ids_b)
        or len(set(ids_a + ids_b)) != 64
    ):
        raise NormalizationDiagnosticError("selected case IDs changed")
    articles_a = {row.get("article_sha256") for row in calibration}
    articles_b = {row.get("article_sha256") for row in measurement}
    if len(articles_a) != 32 or len(articles_b) != 32 or articles_a & articles_b:
        raise NormalizationDiagnosticError(
            "calibration and measurement articles overlap"
        )
    for rows, expected in (
        (calibration, {"approximately-256": 16, "approximately-512": 16}),
        (measurement, {"approximately-256": 16, "approximately-512": 16}),
    ):
        observed = {
            bucket: sum(row.get("prefix_bucket") == bucket for row in rows)
            for bucket in expected
        }
        if observed != expected:
            raise NormalizationDiagnosticError("prefix bucket balance changed")
    if (
        selection["calibration"]["case_ids"] != ids_a
        or selection["measurement"]["case_ids"] != ids_b
    ):
        raise NormalizationDiagnosticError("selection ID order changed")
    for label in ("calibration", "measurement"):
        pretty = (
            json.dumps(
                selection[label]["case_ids"],
                sort_keys=True,
                indent=2,
                allow_nan=False,
            )
            + "\n"
        ).encode()
        if selection[label]["case_ids_sha256"] != hashlib.sha256(
            pretty
        ).hexdigest() or selection[label]["bucket_counts"] != {
            "approximately-256": 16,
            "approximately-512": 16,
        }:
            raise NormalizationDiagnosticError("selection proof changed")
        steps = selection[label]["original_steps"]
        if (
            not isinstance(steps, list)
            or len(steps) != 32
            or any(type(step) is not int or step <= 0 for step in steps)
        ):
            raise NormalizationDiagnosticError("selection step order changed")
    by_id = {row.get("case_id"): row for row in records}
    if set(by_id) != set(ids_a + ids_b):
        raise NormalizationDiagnosticError("selection/source manifest join changed")
    for case_id, record in by_id.items():
        file = record.get("file")
        accepted = record.get("stat_identity")
        if (
            record.get("study_split") != "training"
            or record.get("provenance") != "matched_fresh_new_source_capture"
            or not isinstance(file, Mapping)
            or set(file) != BINDING_KEYS
            or not isinstance(accepted, Mapping)
            or stat_identity(Path(str(file["path"]))) != dict(accepted)
            or file.get("bytes") != accepted.get("bytes")
            or record.get("case_id") != case_id
        ):
            raise NormalizationDiagnosticError("source stat binding changed")
    return {
        "calibration": calibration,
        "measurement": measurement,
        "source_by_id": by_id,
    }


def _validate_projection(projection: Mapping[str, Any]) -> None:
    if (
        set(projection) != PROJECTION_KEYS
        or projection.get("schema")
        != "qwen-granite-input-normalization-resource-projection/v1"
        or projection.get("shapes") != PROJECTION_SHAPES
        or projection.get("calibration_aligned_storage_bytes") != 4_670_521_344
        or projection.get("one_layer_feature_bytes") != 220_594_176
        or projection.get("projected_process_gpu_bytes") != 42_883_416_171
        or projection.get("projected_process_rss_bytes") != 20_132_440_925
        or projection.get("allocator_limit_bytes") != LIMITS["allocator_limit_bytes"]
        or projection.get("process_gpu_limit_bytes") != LIMITS["process_ceiling_bytes"]
        or projection.get("process_rss_limit_bytes")
        != LIMITS["process_rss_ceiling_bytes"]
        or projection.get("producer_metadata_limit_bytes") != 10 << 20
        or projection.get("outer_timeout_seconds") != TIMEOUT
        or projection.get("inner_timeout_seconds") != INNER_TIMEOUT
        or projection.get("planning_estimate_only_runtime_caps_enforced") is not True
        or projection.get("tensor_values_read") is not False
        or projection.get("gpu_used") is not False
    ):
        raise NormalizationDiagnosticError("resource projection changed")
    false_flags(projection, "resource projection")


def _validate_target_vocab(runtime: Any, projection: Mapping[str, Any]) -> None:
    vocab_size = getattr(getattr(runtime.model, "config", None), "vocab_size", None)
    if (
        not isinstance(vocab_size, int)
        or isinstance(vocab_size, bool)
        or vocab_size <= 0
        or vocab_size > projection["shapes"]["target_vocab_upper_bound"]
    ):
        raise NormalizationDiagnosticError("target vocabulary exceeds projection")


def validate_prerequisites(config: Mapping[str, Any]) -> dict[str, Any]:
    snapshots: dict[str, tuple[Path, bytes]] = {}
    for label in TOP_KEYS - {
        "schema",
        "worker_id",
        "seed",
        "code",
        "cuda",
        "lock",
        "limits",
        "common_checkpoint_stat",
        "common_checkpoint",
        "output_root",
        "timeout_seconds",
        "inner_timeout_seconds",
        "flags",
    }:
        snapshots[label] = bound_bytes(config[label], label)
    for label, record in config["code"].items():
        snapshots[f"code.{label}"] = bound_bytes(record, f"code.{label}")
    reference = load_module(
        "normalization_reference_evaluation", *snapshots["reference_evaluation_driver"]
    )
    intervention = load_module(
        "normalization_intervention", *snapshots["normalization_intervention"]
    )
    metrics = load_module("normalization_metrics", *snapshots["cache_error_metrics"])
    summary = load_module("normalization_summary", *snapshots["normalization_summary"])
    projection = json.loads(snapshots["resource_projection"][1])
    reference_config = json.loads(snapshots["reference_evaluation_config"][1])
    selection = json.loads(snapshots["selection"][1])
    selected = _validate_selection(selection)
    _validate_projection(projection)
    if stat_identity(Path(str(config["common_checkpoint"]["path"]))) != config[
        "common_checkpoint_stat"
    ] or config["common_checkpoint"]["bytes"] != config["common_checkpoint_stat"].get(
        "bytes"
    ):
        raise NormalizationDiagnosticError("common checkpoint stat binding changed")
    proposal_review = json.loads(snapshots["proposal_review"][1])
    selection_review = json.loads(snapshots["selection_review"][1])
    if (
        config["proposal_review"]["sha256"] != PROPOSAL_SELECTION_REVIEW_SHA256
        or config["selection_review"]["sha256"] != PROPOSAL_SELECTION_REVIEW_SHA256
        or proposal_review != selection_review
        or proposal_review.get("schema")
        != "qwen-granite-input-normalization-proposal-selection-review/v1"
        or proposal_review.get("verdict")
        != "APPROVE_FIXED_TRAIN_NORMALIZATION_DIAGNOSTIC"
        or proposal_review.get("approved") is not True
        or proposal_review.get("reviewed_by") != "/root/local_probe_review"
        or not same_content(proposal_review.get("proposal"), config["proposal"])
        or not same_content(proposal_review.get("selection"), config["selection"])
    ):
        raise NormalizationDiagnosticError("proposal/selection review changed")
    false_flags(proposal_review, "proposal/selection review")
    intervention_review = json.loads(snapshots["normalization_intervention_review"][1])
    if (
        intervention_review.get("schema")
        != "qwen-granite-input-normalization-helper-review/v1"
        or intervention_review.get("verdict")
        != "APPROVE_FIXED_SOURCE_ONLY_NORMALIZATION_HELPER"
        or intervention_review.get("approved") is not True
        or intervention_review.get("reviewed_by") != "/root/local_probe_review"
        or config["normalization_intervention"]["sha256"] != INTERVENTION_SHA256
        or not same_content(
            intervention_review.get("helper"), config["normalization_intervention"]
        )
        or intervention_review.get("test", {}).get("sha256") != INTERVENTION_TEST_SHA256
        or intervention_review.get("tests_passed") != 17
    ):
        raise NormalizationDiagnosticError("normalization helper review changed")
    false_flags(intervention_review, "normalization helper review")
    metrics_review = json.loads(snapshots["cache_error_metrics_review"][1])
    if (
        config["cache_error_metrics_review"]["sha256"] != METRICS_REVIEW_SHA256
        or config["cache_error_metrics"]["sha256"] != METRICS_SHA256
        or metrics_review.get("schema")
        != "qwen-granite-cache-error-decomposition-code-review/v1"
        or metrics_review.get("verdict")
        != "APPROVE_FIXED_E64_CACHE_ERROR_DIAGNOSTIC_CODE"
        or metrics_review.get("approved") is not True
        or metrics_review.get("reviewed_by") != "/root/local_probe_review"
        or not same_content(
            metrics_review.get("files", {}).get("cache_error_metrics.py"),
            config["cache_error_metrics"],
        )
    ):
        raise NormalizationDiagnosticError("cache-error metrics review changed")
    false_flags(metrics_review, "cache-error metrics review")
    summary_review = json.loads(snapshots["normalization_summary_review"][1])
    if (
        config["normalization_summary"]["sha256"] != SUMMARY_SHA256
        or config["normalization_summary_review"]["sha256"] != SUMMARY_REVIEW_SHA256
        or summary_review.get("schema")
        != "qwen-granite-input-normalization-summary-review/v1"
        or summary_review.get("verdict") != "APPROVE_FIXED_NORMALIZATION_SUMMARY"
        or summary_review.get("approved") is not True
        or summary_review.get("reviewed_by") != "/root/local_probe_review"
        or not same_content(
            summary_review.get("summary"), config["normalization_summary"]
        )
        or summary_review.get("test", {}).get("sha256") != SUMMARY_TEST_SHA256
        or summary_review.get("tests_passed") != 23
        or summary_review.get("exact_score_native_domain_join") is not True
        or summary_review.get("nll_delta_consistency_checked") is not True
    ):
        raise NormalizationDiagnosticError("normalization summary review changed")
    false_flags(summary_review, "normalization summary review")
    projection_review = json.loads(snapshots["resource_projection_review"][1])
    if (
        config["resource_projection"]["sha256"] != PROJECTION_SHA256
        or config["resource_projection_review"]["sha256"] != PROJECTION_REVIEW_SHA256
        or projection_review.get("schema")
        != "qwen-granite-input-normalization-resource-review/v1"
        or projection_review.get("verdict")
        != "APPROVE_FIXED_NORMALIZATION_RESOURCE_ENVELOPE"
        or projection_review.get("approved") is not True
        or projection_review.get("reviewed_by") != "/root/local_probe_review"
        or not same_content(
            projection_review.get("projection"), config["resource_projection"]
        )
        or projection_review.get("script", {}).get("sha256") != PROJECTION_SCRIPT_SHA256
        or projection_review.get("conservative_process_gpu_high_water") is not True
        or projection_review.get("planning_estimate_only_runtime_caps_enforced")
        is not True
    ):
        raise NormalizationDiagnosticError("resource projection review changed")
    false_flags(projection_review, "resource projection review")
    if (
        reference_config.get("cuda") != config["cuda"]
        or reference_config.get("lock") != config["lock"]
    ):
        raise NormalizationDiagnosticError("accepted runtime CUDA/lock changed")
    if reference_config.get("parity") != PARITY:
        raise NormalizationDiagnosticError("accepted parity changed")
    return {
        "reference": reference,
        "reference_config": reference_config,
        "intervention": intervention,
        "metrics": metrics,
        "summary": summary,
        "projection": projection,
        "selection": selection,
        **selected,
        "snapshots": snapshots,
    }


def cpu_validate(config_path: Path, claimed: str) -> dict[str, Any]:
    raw = read_regular(config_path)
    config = json.loads(raw)
    validate_config(config, raw, claimed)
    validated = validate_prerequisites(config)
    modules = validated["reference"].load_helpers(validated["reference_config"])
    import torch

    if torch.cuda.is_initialized():
        raise NormalizationDiagnosticError("CPU validation initialized CUDA")
    return {
        "schema": CPU_SCHEMA,
        "config_sha256": claimed,
        "cpu_validation_passed": True,
        "calibration_cases_verified": 32,
        "measurement_cases_verified": 32,
        "source_files_statted": 64,
        "checkpoint_files_statted": 1,
        "tensor_values_loaded": 0,
        "gpu_started": False,
        "imported_helpers": sorted(modules),
        "torch_imported": True,
        "cuda_initialized": False,
        **FLAGS,
    }


def _trace_cached(
    trace: Sequence[Mapping[str, Any]], purpose: str, tokens: int
) -> bool:
    return bool(trace) and all(
        row.get("purpose") == purpose
        and row.get("cache_present") is True
        and row.get("cache_seq_length") == tokens
        and row.get("prefix_tokens_forwarded") == 0
        and row.get("used_native_prefix") is False
        and row.get("generated_native_prefix") is False
        for row in trace
    )


def require_frozen(module: Any, label: str) -> None:
    if getattr(module, "training", False):
        raise NormalizationDiagnosticError(f"{label} is in training mode")
    parameters = getattr(module, "parameters", None)
    if not callable(parameters):
        raise NormalizationDiagnosticError(f"{label} parameters are not frozen")
    parameter_rows: Any = parameters()
    if any(bool(parameter.requires_grad) for parameter in parameter_rows):
        raise NormalizationDiagnosticError(f"{label} parameters are not frozen")


def _arm_case(
    *,
    arm: str,
    adapter: Any,
    source: Any,
    plan: Any,
    native: Any,
    native_logits: Any,
    runtime: Any,
    rendered: Mapping[str, Any],
    modules: Mapping[str, Any],
    torch: Any,
) -> dict[str, Any]:
    mesh = modules["mesh_adapter"]
    architectures = modules["mesh_architectures"]
    scoring = modules["continuation_scoring"]
    runtime_api = modules["transfer_runtime"]
    require_frozen(runtime.model, "target model")
    require_frozen(adapter, arm)
    controls = modules["transfer_controls"]
    mapped = mapped_cache = mapped_logits = zero_source = zero_mapped = zero_cache = (
        zero_logits
    ) = None
    try:
        with torch.no_grad():
            mapped = mesh.map_content(adapter, source, plan).detach().float()
            if tuple(mapped.shape) != tuple(native.shape) or not bool(
                torch.isfinite(mapped).all()
            ):
                raise NormalizationDiagnosticError("mapped content changed")
            metric_rows = modules["cache_error_metrics"].compute_case_metrics(
                mapped, native
            )
            mapped_cache = architectures.content_to_cache(mapped, runtime.model)
            mapped_logits = runtime_api.continuation_logits(
                runtime, rendered, mapped_cache, f"{arm}_mapped"
            )
            mapped_trace = list(runtime.trace)
            mapped_proof = scoring.validate_execution(
                runtime.trace,
                len(rendered["prefix_ids"]),
                rendered["continuation_ids"],
                execution_kind="cached_suffix",
                model_id="granite",
                purpose=f"{arm}_mapped",
            )
            if not _trace_cached(
                mapped_trace, f"{arm}_mapped", len(rendered["prefix_ids"])
            ):
                raise NormalizationDiagnosticError("mapped path executed a prefix")
            mapped_scores = scoring.score_logits(
                native_logits, mapped_logits, rendered["target_ids"], torch
            )
            zero_source, zero_proof = controls.physical_zero(source, torch)
            zero_mapped = mesh.map_content(adapter, zero_source, plan).detach().float()
            zero_cache = architectures.content_to_cache(zero_mapped, runtime.model)
            zero_logits = runtime_api.continuation_logits(
                runtime, rendered, zero_cache, f"{arm}_physical_zero"
            )
            zero_trace = list(runtime.trace)
            zero_suffix_proof = scoring.validate_execution(
                runtime.trace,
                len(rendered["prefix_ids"]),
                rendered["continuation_ids"],
                execution_kind="cached_suffix",
                model_id="granite",
                purpose=f"{arm}_physical_zero",
            )
            if not _trace_cached(
                zero_trace, f"{arm}_physical_zero", len(rendered["prefix_ids"])
            ):
                raise NormalizationDiagnosticError("zero path executed a prefix")
            zero_scores = scoring.score_logits(
                native_logits, zero_logits, rendered["target_ids"], torch
            )
        return {
            "arm": arm,
            "metric_rows": metric_rows,
            "mapped": {
                "metrics": mapped_scores,
                "suffix_trace": mapped_trace,
                "suffix_proof": mapped_proof,
            },
            "physical_source_zero": {
                "metrics": zero_scores,
                "control_proof": zero_proof,
                "suffix_trace": zero_trace,
                "suffix_proof": zero_suffix_proof,
            },
            "wrong_source_rerun": False,
            "seeded_control_rerun": False,
            **FLAGS,
        }
    finally:
        mapped = mapped_cache = mapped_logits = zero_source = zero_mapped = (
            zero_cache
        ) = zero_logits = None
        _run_cleanup_steps(sys.exc_info()[1], [("arm gc", gc.collect)])


def measure_case(
    *,
    case: Mapping[str, Any],
    source_record: Mapping[str, Any],
    arms: Mapping[str, Any],
    runtime: Any,
    modules: Mapping[str, Any],
    torch: Any,
) -> dict[str, Any]:
    fit = modules["fit_probe"]
    rendering = modules["mesh_rendering"]
    architectures = modules["mesh_architectures"]
    scoring = modules["continuation_scoring"]
    runtime_api = modules["transfer_runtime"]
    require_frozen(runtime.model, "target model")
    for arm, adapter in arms.items():
        require_frozen(adapter, arm)
    rendered = fit._render(runtime, case, rendering)
    native_logits = native_cache = native = cached_logits = source = plan = None
    try:
        with torch.no_grad():
            native_logits = runtime_api.continuation_logits(
                runtime, rendered, purpose="frozen_native_full"
            )
            native_full_trace = list(runtime.trace)
            native_full_proof = scoring.validate_execution(
                runtime.trace,
                len(rendered["prefix_ids"]),
                rendered["continuation_ids"],
                execution_kind="native_full",
                prefix_ids=rendered["prefix_ids"],
                model_id="granite",
                purpose="frozen_native_full",
            )
            native_cache = runtime_api.prefix_cache(
                runtime, rendered, "frozen_native_prefix"
            )
            native_prefix_trace = list(runtime.trace)
            native_prefix_proof = scoring.validate_prefill(
                runtime.trace,
                rendered["prefix_ids"],
                model_id="granite",
                purpose="frozen_native_prefix",
            )
            native = (
                architectures.cache_to_content(native_cache, runtime.model)
                .detach()
                .float()
            )
            cached_logits = runtime_api.continuation_logits(
                runtime, rendered, native_cache, "frozen_native_cached"
            )
            native_cached_trace = list(runtime.trace)
            native_cached_proof = scoring.validate_execution(
                runtime.trace,
                len(rendered["prefix_ids"]),
                rendered["continuation_ids"],
                execution_kind="cached_suffix",
                model_id="granite",
                purpose="frozen_native_cached",
            )
            parity_scores = scoring.score_logits(
                native_logits, cached_logits, rendered["target_ids"], torch
            )
            argmax = int(
                (native_logits.argmax(-1) == cached_logits.argmax(-1)).sum().item()
            )
            parity = {
                "kl": parity_scores["kl_native_to_arm"],
                "nll_delta": parity_scores["nll_delta"],
                "argmax_matches": argmax,
            }
            parity["passed"] = (
                abs(parity["kl"]) <= PARITY["kl_maximum"]
                and abs(parity["nll_delta"]) <= PARITY["nll_delta_maximum"]
                and argmax == PARITY["argmax_matches"]
            )
            if not parity["passed"]:
                raise NormalizationDiagnosticError("native cached parity failed")
            source = source_record["source"].to("cuda:0")
            if bool(source.requires_grad) or not bool(torch.isfinite(source).all()):
                raise NormalizationDiagnosticError("measurement source is not frozen")
            plan = rendering.alignment_plan(
                source_record["source_geometry"], rendered["geometry"], device="cuda:0"
            )
            arm_rows = []
            for arm in ARMS:
                adapter = arms[arm].to("cuda:0", dtype=torch.float32)
                try:
                    arm_rows.append(
                        _arm_case(
                            arm=arm,
                            adapter=adapter,
                            source=source,
                            plan=plan,
                            native=native,
                            native_logits=native_logits,
                            runtime=runtime,
                            rendered=rendered,
                            modules=modules,
                            torch=torch,
                        )
                    )
                finally:
                    _run_cleanup_steps(
                        sys.exc_info()[1],
                        [
                            ("adapter to cpu", lambda: adapter.to("cpu")),
                            ("CUDA synchronize", torch.cuda.synchronize),
                            ("CUDA empty cache", torch.cuda.empty_cache),
                        ],
                    )
        return {
            "case_id": case["id"],
            "article_sha256": case["article_sha256"],
            "bucket": case["prefix_bucket"],
            "native": {
                "full_trace": native_full_trace,
                "full_proof": native_full_proof,
                "prefix_trace": native_prefix_trace,
                "prefix_proof": native_prefix_proof,
                "cached_trace": native_cached_trace,
                "cached_proof": native_cached_proof,
                "parity": parity,
            },
            "arms": arm_rows,
            **FLAGS,
        }
    finally:
        native_logits = native_cache = native = cached_logits = source = plan = None
        gc.collect()


def _align_calibration_source(
    payload: Mapping[str, Any],
    case: Mapping[str, Any],
    runtime: Any,
    modules: Mapping[str, Any],
    torch: Any,
) -> Mapping[str, Any]:
    rendered = modules["fit_probe"]._render(runtime, case, modules["mesh_rendering"])
    source = payload["source"].to("cpu", dtype=torch.float32)
    plan = modules["mesh_rendering"].alignment_plan(
        payload["source_geometry"], rendered["geometry"], device="cpu"
    )
    dense = plan.to_dense().to(dtype=source.dtype)
    aligned = torch.einsum("ts,lsw->ltw", dense, source).detach().float()
    return {
        "case_id": case["id"],
        "input_ids": list(rendered["prefix_ids"]),
        "source": aligned,
    }


def _adapter_manifest(
    adapter: Any, modules: Mapping[str, Any], torch: Any, roster: Any
) -> Mapping[str, Any]:
    return modules["fit_probe"]._manifest(torch, roster, adapter)


def _cleanup(
    torch: Any, roster: Any, runtime: Any, output: Path, modules: Mapping[str, Any]
) -> Mapping[str, Any]:
    return modules["fit_probe"]._cleanup(
        torch, roster, runtime, output / "cleanup.json"
    )


def execute(config_path: Path, claimed: str, output: Path) -> dict[str, Any]:
    raw = read_regular(config_path)
    config = json.loads(raw)
    validate_config(config, raw, claimed)
    validated = validate_prerequisites(config)
    reference = validated["reference"]
    reference_config = validated["reference_config"]
    output.mkdir(parents=False, exist_ok=False)
    started = time.time()
    write_json(
        output / "RUN.json",
        {
            "schema": "qwen-granite-input-normalization-diagnostic-run/v1",
            "pid": os.getpid(),
            "started_unix": started,
            "config_sha256": claimed,
            "worker_id": WORKER,
        },
    )
    resource_config = dict(reference_config)
    resource_config["output_root"] = config["output_root"]
    resource_config["cuda"] = config["cuda"]
    admission = reference.resource_snapshot(resource_config, admission=True)
    write_json(
        output / "admission.json",
        {
            "schema": "qwen-granite-input-normalization-diagnostic-admission/v1",
            **admission,
        },
    )
    if (
        os.environ.get("CUDA_VISIBLE_DEVICES") != config["cuda"]["gpu_uuid"]
        or os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8"
    ):
        raise NormalizationDiagnosticError("CUDA environment changed")
    import torch
    import transformers  # type: ignore[import-not-found]

    modules = reference.load_helpers(reference_config)
    modules["cache_error_metrics"] = validated["metrics"]
    if "transfer_controls" not in modules:
        raise NormalizationDiagnosticError("accepted transfer controls helper missing")
    resources = output / "resources.jsonl"
    runtime = None
    arms: dict[str, Any] = {}
    roster = modules["roster_runtime"]
    primary: BaseException | None = None
    try:
        append_json(resources, cpu_resource_row("calibration-start", torch))
        manifest = reference.read_bound(reference_config, "manifest")
        target_spec = manifest["models"]["granite"]
        tokenizer = transformers.AutoTokenizer.from_pretrained(
            target_spec["path"], local_files_only=True, trust_remote_code=False
        )
        calibration_runtime = SimpleNamespace(tokenizer=tokenizer, alias="granite")

        source_by_id = validated["source_by_id"]
        calibration = []
        for index, case in enumerate(validated["calibration"], 1):
            payload = _load_training_source(source_by_id[case["id"]], torch)
            calibration.append(
                _align_calibration_source(
                    payload, case, calibration_runtime, modules, torch
                )
            )
            payload = None
            if index % 4 == 0:
                append_json(
                    resources, cpu_resource_row(f"calibration-{index:02d}", torch)
                )

        checkpoint = reference.torch_load_statted(
            config["common_checkpoint"], config["common_checkpoint_stat"], torch
        )
        common_state = checkpoint.get("state_dict")
        if not isinstance(common_state, Mapping):
            raise NormalizationDiagnosticError("common checkpoint state changed")
        construction_rng = []
        base_class = modules["mesh_adapter"].PositionAwareAdapter
        adapter_class = modules["selected_layer_training"].mapped_adapter_class(
            base_class, "normalized_depth", torch
        )
        dimensions = reference_config["dimensions"]

        def factory() -> Any:
            torch.manual_seed(SEED)
            construction_rng.append(SEED)
            return (
                adapter_class(**dimensions)
                .to("cpu", dtype=torch.float32)
                .eval()
                .requires_grad_(False)
            )

        arms, intervention_proof = validated["intervention"].build_intervention_arms(
            factory, common_state, calibration, torch=torch
        )
        if construction_rng != [SEED, SEED, SEED]:
            raise NormalizationDiagnosticError("arm construction RNG reset changed")
        intervention_proof["rng_reset_before_each_arm_construction"] = True
        intervention_proof["rng_seed"] = SEED
        intervention_binding = write_json(
            output / "intervention-proof.json", intervention_proof
        )
        append_json(resources, cpu_resource_row("calibration-complete", torch))
        calibration = []
        checkpoint = common_state = None
        gc.collect()

        # No CUDA/model operation occurs before source-only calibration is frozen.
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.manual_seed(SEED)
        torch.cuda.manual_seed_all(SEED)
        torch.cuda.set_device(0)
        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(
            config["limits"]["allocator_limit_bytes"] / total, 0
        )
        write_json(
            output / "runtime-controls.json",
            {
                "schema": "qwen-granite-input-normalization-diagnostic-runtime-controls/v1",
                "seed": SEED,
                "calibration_device": "cpu",
                "calibration_target_forward_performed": False,
                "deterministic_algorithms": True,
                "matmul_allow_tf32": False,
                "cudnn_allow_tf32": False,
                **FLAGS,
            },
        )
        runtime = modules["selected_layer_training"].build_bf16_runtime(
            target_spec,
            torch=torch,
            transformers=transformers,
            rendering=modules["mesh_rendering"],
            roster=roster,
        )
        _validate_target_vocab(runtime, validated["projection"])
        roster._validate_execution_domain(torch, runtime.model)
        model_before = _adapter_manifest(runtime.model, modules, torch, roster)
        write_json(output / "model-before.json", model_before)
        append_json(
            resources,
            reference.resource_row(resource_config, torch, "target-model-loaded"),
        )
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        before = {
            arm: _adapter_manifest(adapters, modules, torch, roster)
            for arm, adapters in arms.items()
        }
        rows = []
        for index, case in enumerate(validated["measurement"]):
            source_payload = _load_training_source(source_by_id[case["id"]], torch)
            row = measure_case(
                case=case,
                source_record=source_payload,
                arms=arms,
                runtime=runtime,
                modules=modules,
                torch=torch,
            )
            rows.append(row)
            append_json(output / "measurements.jsonl", row)
            source_payload = None
            gc.collect()
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            append_json(
                resources,
                reference.resource_row(
                    resource_config, torch, f"measurement-{index + 1:02d}"
                ),
            )
        after = {
            arm: _adapter_manifest(adapters, modules, torch, roster)
            for arm, adapters in arms.items()
        }
        if before != after:
            raise NormalizationDiagnosticError(
                "adapter state changed during measurement"
            )
        frozen_binding = write_json(
            output / "adapter-frozen.json",
            {
                "schema": "qwen-granite-input-normalization-diagnostic-adapters-frozen/v1",
                "before": before,
                "after": after,
                "unchanged": True,
                **FLAGS,
            },
        )
        summary = validated["summary"].summarize(rows)
        summary_binding = write_json(output / "summary.json", summary)
        source_before = [
            source_by_id[case["id"]]["stat_identity"]
            for case in validated["calibration"] + validated["measurement"]
        ]
        source_after = [stat_identity(Path(row["path"])) for row in source_before]
        if source_after != source_before:
            raise NormalizationDiagnosticError("source identities changed")
        source_identities = write_json(
            output / "source-identities.json",
            {
                "schema": "qwen-granite-input-normalization-diagnostic-source-identities/v1",
                "before": source_before,
                "after": source_after,
                "unchanged": True,
                **FLAGS,
            },
        )
        checkpoint_after = stat_identity(Path(config["common_checkpoint"]["path"]))
        if checkpoint_after != config["common_checkpoint_stat"]:
            raise NormalizationDiagnosticError("common checkpoint identity changed")
        checkpoint_identities = write_json(
            output / "checkpoint-identities.json",
            {
                "schema": "qwen-granite-input-normalization-diagnostic-checkpoint-identities/v1",
                "before": config["common_checkpoint_stat"],
                "after": checkpoint_after,
                "unchanged": True,
                **FLAGS,
            },
        )
        for adapter in arms.values():
            adapter.to("cpu")
        arms = {}
        model_after = _adapter_manifest(runtime.model, modules, torch, roster)
        if model_after != model_before:
            raise NormalizationDiagnosticError("target model changed")
        write_json(output / "model-after.json", model_after)
        append_json(
            resources, reference.resource_row(resource_config, torch, "completed")
        )
        cleanup = _cleanup(torch, roster, runtime, output, modules)
        runtime = None
        if cleanup.get("strict_zero") is not True:
            raise NormalizationDiagnosticError("strict-zero cleanup failed")
        validate_prerequisites(config)
        result = {
            "schema": RESULT_SCHEMA,
            "config_sha256": claimed,
            "arms": list(ARMS),
            "calibration_cases": 32,
            "measurement_cases": 32,
            "measurement_resident_cases_maximum": 1,
            "arm_case_executions": 96,
            "source_files_statted": 64,
            "checkpoint_files_statted": 1,
            "historical_tensor_files_hashed": 0,
            "new_tensor_files_written": 0,
            "intervention_proof": intervention_binding,
            "adapter_frozen": frozen_binding,
            "measurements": binding(
                read_regular(output / "measurements.jsonl"),
                output / "measurements.jsonl",
            ),
            "summary": summary_binding,
            "source_identities": source_identities,
            "checkpoint_identities": checkpoint_identities,
            "resources": binding(read_regular(resources), resources),
            "cleanup": binding(
                read_regular(output / "cleanup.json"), output / "cleanup.json"
            ),
            "wrong_source_rerun": False,
            "seeded_control_rerun": False,
            "quality_comparison_performed": False,
            "strict_zero": True,
            "elapsed_seconds": time.time() - started,
            **FLAGS,
        }
        result_binding = write_json(output / "result.json", result)
        write_json(
            output / "WORK-COMPLETE.json",
            {
                "schema": "qwen-granite-input-normalization-diagnostic-work-complete/v1",
                "pid": os.getpid(),
                "completed_unix": time.time(),
                "config_sha256": claimed,
                "result": result_binding,
                "flags": FLAGS,
            },
        )
        return result
    except BaseException as error:
        primary = error
        cleanup_failures: list[str] = []
        if runtime is not None:
            cleanup_failures.extend(
                _run_cleanup_steps(
                    error,
                    [
                        (
                            "runtime cleanup",
                            lambda: _cleanup(torch, roster, runtime, output, modules),
                        )
                    ],
                )
            )
            runtime = None
        elif not (output / "cleanup.json").exists():

            def empty_cleanup() -> None:
                gc.collect()
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
                write_json(
                    output / "cleanup.json",
                    {
                        "schema": "qwen-granite-input-normalization-diagnostic-empty-cleanup/v1",
                        "allocated_bytes": int(torch.cuda.memory_allocated()),
                        "reserved_bytes": int(torch.cuda.memory_reserved()),
                        "strict_zero": int(torch.cuda.memory_allocated()) == 0
                        and int(torch.cuda.memory_reserved()) == 0,
                        **FLAGS,
                    },
                )

            cleanup_failures.extend(
                _run_cleanup_steps(error, [("empty CUDA cleanup", empty_cleanup)])
            )
        try:
            write_json(
                output / "primary-error.json",
                {
                    "error_type": type(error).__name__,
                    "error_message": str(error),
                    "traceback": traceback.format_exc(),
                    "cleanup_failures": cleanup_failures,
                    **FLAGS,
                },
            )
        except BaseException:
            pass
        raise primary


def _load_training_source(record: Mapping[str, Any], torch: Any) -> Mapping[str, Any]:
    file = record["file"]
    path = Path(str(file["path"]))
    descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    try:
        before_stat = os.fstat(descriptor)
        before = {
            "path": str(path),
            "bytes": before_stat.st_size,
            "device": before_stat.st_dev,
            "inode": before_stat.st_ino,
            "mtime_ns": before_stat.st_mtime_ns,
        }
        if before != record["stat_identity"] or not stat.S_ISREG(before_stat.st_mode):
            raise NormalizationDiagnosticError("source identity changed before load")
        with os.fdopen(descriptor, "rb", closefd=False) as stream:
            payload = torch.load(stream, map_location="cpu", weights_only=False)
        after_stat = os.fstat(descriptor)
    finally:
        os.close(descriptor)
    if (
        before_stat.st_dev,
        before_stat.st_ino,
        before_stat.st_size,
        before_stat.st_mtime_ns,
    ) != (
        after_stat.st_dev,
        after_stat.st_ino,
        after_stat.st_size,
        after_stat.st_mtime_ns,
    ) or stat_identity(path) != before:
        raise NormalizationDiagnosticError("source identity changed during load")
    source = payload.get("source")
    if (
        payload.get("schema") != "qwen-granite-matched-fresh-coverage-source-capture/v1"
        or payload.get("case_id") != record.get("case_id")
        or payload.get("article_sha256") != record.get("article_sha256")
        or payload.get("source_geometry") != record.get("source_geometry")
        or canonical(payload.get("prefix_ids")) != record.get("prefix_ids_sha256")
        or getattr(source, "ndim", None) != 3
        or list(source.shape) != record.get("shape")
        or str(source.dtype) != record.get("dtype")
        or bool(source.requires_grad)
        or not bool(torch.isfinite(source).all())
    ):
        raise NormalizationDiagnosticError("source payload changed")
    return payload


def _summarize(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    if len(rows) != 32:
        raise NormalizationDiagnosticError("measurement row count changed")
    buckets = ("approximately-256", "approximately-512")
    summary: dict[str, Any] = {
        "schema": "qwen-granite-input-normalization-diagnostic-summary/v1",
        "arms": list(ARMS),
        "buckets": {},
        "interpretation_is_conditional": True,
    }
    for bucket in buckets:
        selected = [row for row in rows if row["bucket"] == bucket]
        if len(selected) != 16:
            raise NormalizationDiagnosticError("measurement bucket count changed")
        arm_summary = {}
        for arm in ARMS:
            items = [
                next(item for item in row["arms"] if item["arm"] == arm)
                for row in selected
            ]
            arm_summary[arm] = {
                "cases": 16,
                "mapped_kl_mean": sum(
                    float(item["mapped"]["metrics"]["kl_native_to_arm"])
                    for item in items
                )
                / 16,
                "mapped_nll_delta_mean": sum(
                    float(item["mapped"]["metrics"]["nll_delta"]) for item in items
                )
                / 16,
                "physical_zero_kl_mean": sum(
                    float(item["physical_source_zero"]["metrics"]["kl_native_to_arm"])
                    for item in items
                )
                / 16,
                "cache_error_rows": sum(len(item["metric_rows"]) for item in items),
            }
        summary["buckets"][bucket] = arm_summary
    summary.update(
        {
            "conditional_contrasts": ["B-A", "C-B", "C-A"],
            "no_quality_or_optimal_map_claim": True,
            **FLAGS,
        }
    )
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--config-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args(argv)
    if args.validate_only:
        print(
            json.dumps(
                cpu_validate(args.config, args.config_sha256),
                sort_keys=True,
                separators=(",", ":"),
            )
        )
        return 0
    previous = {
        sig: signal.getsignal(sig)
        for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP, signal.SIGALRM)
    }

    def stop(signum: int, _frame: Any) -> None:
        raise NormalizationDiagnosticError(f"received signal {signum}")

    for sig in previous:
        signal.signal(sig, stop)
    signal.setitimer(signal.ITIMER_REAL, INNER_TIMEOUT)
    try:
        value = execute(args.config, args.config_sha256, args.output)
    except BaseException as error:
        if args.output.is_dir() and not (args.output / "FAILED.json").exists():
            try:
                write_json(
                    args.output / "FAILED.json",
                    {
                        "schema": "qwen-granite-input-normalization-diagnostic-failed/v1",
                        "error_type": type(error).__name__,
                        "error_message": str(error),
                        "traceback": traceback.format_exc(),
                        "config_sha256": args.config_sha256,
                        **FLAGS,
                    },
                )
            except BaseException:
                pass
        raise
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        for sig, handler in previous.items():
            signal.signal(sig, handler)
    print(json.dumps(value, sort_keys=True, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
