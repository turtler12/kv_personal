"""Conditional matched fresh-map paired training producer."""

from __future__ import annotations

import argparse
import ctypes
import gc
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import stat
import sys
import tempfile
import time
from types import ModuleType
from typing import Any, Mapping, Sequence

CONFIG_SCHEMA = "qwen-granite-fresh-map-initialization-paired-training-config/v1"
RESULT_SCHEMA = "qwen-granite-fresh-map-initialization-paired-training-result/v1"
CPU_SCHEMA = "qwen-granite-fresh-map-initialization-paired-training-cpu-validation/v1"
OUTPUT_ROOT = (
    "/home/ubuntu/model-mesh-20260926/qwen-granite-fresh-map-initialization-v1/"
    "matched-training-v1/attempt-v1"
)
SEED = 2026100222
ARMS = (
    "fresh_normalized_depth",
    "fresh_evaluated_direct_primary_monotone_2ff7d727",
)
BASE_HELPERS = (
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
)
TOP_KEYS = {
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
FLAGS = {
    "quality_certified": False,
    "qualification_allowed": False,
    "route_qualified": False,
    "promotion_allowed": False,
    "winner_selected": False,
}
CUDA = {
    "allocator_limit_bytes": 44 << 30,
    "device": "cuda:0",
    "disk_reserve_bytes": 30 << 30,
    "external_owner_baseline": [],
    "gpu_uuid": "GPU-6921986c-762e-7cca-b03f-abc354e13109",
    "minimum_free_bytes": 50 << 30,
    "minimum_host_available_bytes": 64 << 30,
    "process_ceiling_bytes": 43 << 30,
    "process_rss_ceiling_bytes": 64 << 30,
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
    "seed": SEED,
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


class TrainingPhaseError(RuntimeError):
    pass


def read_regular(path: Path) -> bytes:
    return read_regular_with_identity(path)[0]


def read_regular_with_identity(path: Path) -> tuple[bytes, dict[str, Any]]:
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode):
            raise TrainingPhaseError("regular bound file required")
        with os.fdopen(descriptor, "rb", closefd=False) as stream:
            raw = stream.read()
        after = os.fstat(descriptor)
        current = path.lstat()
        identity = lambda value: (  # noqa: E731
            value.st_dev,
            value.st_ino,
            value.st_size,
            value.st_mtime_ns,
        )
        if identity(before) != identity(after) or identity(after) != identity(current):
            raise TrainingPhaseError("bound file changed during read")
        return raw, {
            "path": str(path),
            "bytes": after.st_size,
            "device": after.st_dev,
            "inode": after.st_ino,
            "mtime_ns": after.st_mtime_ns,
            "mode": after.st_mode,
        }
    finally:
        os.close(descriptor)


def binding(raw: bytes, path: str | Path) -> dict[str, Any]:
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


def _bound(config: Mapping[str, Any], key: str) -> bytes:
    value = config.get(key)
    if not isinstance(value, Mapping) or set(value) != {"path", "bytes", "sha256"}:
        raise TrainingPhaseError(f"{key} binding changed")
    raw = read_regular(Path(str(value["path"])))
    if binding(raw, str(value["path"])) != dict(value):
        raise TrainingPhaseError(f"{key} bytes changed")
    return raw


def _bound_value(value: Mapping[str, Any], label: str) -> bytes:
    if set(value) != {"path", "bytes", "sha256"}:
        raise TrainingPhaseError(f"{label} binding changed")
    raw = read_regular(Path(str(value["path"])))
    if binding(raw, str(value["path"])) != dict(value):
        raise TrainingPhaseError(f"{label} bytes changed")
    return raw


def _json(raw: bytes, label: str) -> Mapping[str, Any]:
    value = json.loads(raw)
    if not isinstance(value, Mapping):
        raise TrainingPhaseError(f"{label} object changed")
    return value


def load_module(name: str, path: Path, raw: bytes) -> ModuleType:
    spec = importlib.util.spec_from_loader(name, loader=None, origin=str(path))
    if spec is None:
        raise TrainingPhaseError(f"cannot compile {name}")
    module = importlib.util.module_from_spec(spec)
    module.__file__ = str(path)
    sys.modules[name] = module
    exec(compile(raw, str(path), "exec"), module.__dict__)
    return module


def _load_base_helpers(
    config: Mapping[str, Any], reference_config: Mapping[str, Any]
) -> dict[str, ModuleType]:
    order = (
        "resource_guard",
        "roster_runtime",
        "mesh_architectures",
        "mesh_rendering",
        "continuation_scoring",
        "mesh_adapter",
        "transfer_runtime",
        "selected_layer_training",
        "train_core",
        "fit_probe",
    )
    modules: dict[str, ModuleType] = {}
    for name in order:
        if name == "train_core":
            dependency = reference_config["helpers"]["objective_switch"]
            dependency_raw = _bound_value(
                dependency, "transitive helper objective_switch"
            )
            load_module(
                "objective_switch", Path(str(dependency["path"])), dependency_raw
            )
        value = config["helpers"][name]
        raw = _bound_value(value, f"helper {name}")
        modules[name] = load_module(name, Path(str(value["path"])), raw)
    return modules


def validate_config(config: Mapping[str, Any], raw: bytes, claimed: str) -> None:
    if (
        hashlib.sha256(raw).hexdigest() != claimed
        or set(config) != TOP_KEYS
        or config.get("schema") != CONFIG_SCHEMA
        or config.get("worker_id") != "gh200"
        or config.get("seed") != SEED
        or config.get("output_root") != OUTPUT_ROOT
        or config.get("flags") != FLAGS
        or config.get("training") != TRAINING
        or config.get("tensor_budget") != TENSOR_BUDGET
        or config.get("cuda") != CUDA
        or config.get("lock") != LOCK
        or config.get("timeout_seconds") != 3600
        or config.get("inner_timeout_seconds") != 3480
        or set(config.get("helpers", {})) != set(BASE_HELPERS)
        or set(config.get("code", {})) != {"driver", "launcher", "collector"}
    ):
        raise TrainingPhaseError("paired training config changed")
    for key in TOP_KEYS - {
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
    }:
        _bound(config, key)
    for group in (config["helpers"], config["code"]):
        for key in group:
            value = group[key]
            if not isinstance(value, Mapping) or set(value) != {
                "path",
                "bytes",
                "sha256",
            }:
                raise TrainingPhaseError("code binding changed")


def validate_prerequisites(config: Mapping[str, Any]) -> dict[str, Any]:
    stage1_acceptance = _json(_bound(config, "stage1_acceptance"), "Stage1 acceptance")
    if (
        stage1_acceptance.get("schema")
        != "qwen-granite-fresh-map-initialization-screen-independent-acceptance/v1"
        or stage1_acceptance.get("verdict")
        != "ACCEPT_VALID_FRESH_MAP_INITIALIZATION_SCREEN"
        or stage1_acceptance.get("approved") is not True
        or stage1_acceptance.get("reviewed_by") != "/root/local_probe_review"
        or stage1_acceptance.get("numerical_screen_passed") is not True
        or stage1_acceptance.get("native_parity_valid") is not True
        or stage1_acceptance.get("strict_zero_initialization_cleanup") is not True
        or stage1_acceptance.get("strict_zero_final_cleanup") is not True
        or any(stage1_acceptance.get(key) is not False for key in FLAGS)
        or not _same_content(stage1_acceptance["config"], config["stage1_config"])
        or not _same_content(stage1_acceptance["result"], config["stage1_result"])
        or not _same_content(stage1_acceptance["summary"], config["stage1_summary"])
        or not _same_content(
            stage1_acceptance["physical"], config["stage1_physical_closure"]
        )
    ):
        raise TrainingPhaseError("accepted Stage1 gate changed")
    stage1_raw = _bound(config, "stage1_driver")
    stage1 = load_module(
        "reviewed_fresh_map_stage1_driver",
        Path(str(config["stage1_driver"]["path"])),
        stage1_raw,
    )
    stage1_config_raw = _bound(config, "stage1_config")
    stage1_config = _json(stage1_config_raw, "Stage1 config")
    stage1.validate_config(
        stage1_config, stage1_config_raw, config["stage1_config"]["sha256"]
    )
    for local, stage1_key in (
        ("measurement_selection", "measurement_selection"),
        ("initialization_capture_candidate", "initialization_capture_candidate"),
        ("initialization_capture_stats", "initialization_capture_stats"),
        ("source_capture_metadata", "source_capture_metadata"),
        ("target_capture_metadata", "target_capture_metadata"),
        ("exact_map_initializer", "exact_map_initializer"),
        ("exact_map_initializer_review", "exact_map_initializer_review"),
    ):
        if not _same_content(config[local], stage1_config[stage1_key]):
            raise TrainingPhaseError(f"{local} Stage1 binding changed")
    capture = stage1._validate_capture_contract(
        _json(_bound(config, "initialization_capture_candidate"), "capture candidate"),
        _json(_bound(config, "initialization_capture_stats"), "capture stats"),
        _json(_bound(config, "source_capture_metadata"), "source metadata"),
        _json(_bound(config, "target_capture_metadata"), "target metadata"),
    )

    reference_raw = _bound(config, "reference_training_phase")
    reference = load_module(
        "reviewed_cache_supervision_training_phase",
        Path(str(config["reference_training_phase"]["path"])),
        reference_raw,
    )
    reference_config_raw = _bound(config, "reference_training_config")
    reference_config = _json(reference_config_raw, "reference training config")
    for local, reference_key in (
        ("training_data", "data"),
        ("training_data_acceptance", "data_acceptance"),
        ("training_source_manifest", "training_source_manifest"),
        ("accepted_target_model_manifest", "accepted_target_model_manifest"),
    ):
        if not _same_content(config[local], reference_config[reference_key]):
            raise TrainingPhaseError(f"{local} reference changed")
    for name in BASE_HELPERS:
        if not _same_content(
            config["helpers"][name], reference_config["helpers"][name]
        ):
            raise TrainingPhaseError(f"helper {name} reference changed")
    if reference.SCHEDULE_SHA256 != TRAINING["schedule_sha256"]:
        raise TrainingPhaseError("accepted TRAIN960 schedule changed")
    data = _json(_bound(config, "training_data"), "training data")
    data_acceptance = _json(
        _bound(config, "training_data_acceptance"), "training data acceptance"
    )
    source_manifest = _json(
        _bound(config, "training_source_manifest"), "training source manifest"
    )
    target_manifest = _json(
        _bound(config, "accepted_target_model_manifest"), "target model manifest"
    )
    projection = _json(_bound(config, "resource_projection"), "resource projection")
    projection_review = _json(
        _bound(config, "resource_projection_review"), "resource projection review"
    )
    fresh_acceptance = _json(
        _bound(config, "fresh_dev_acceptance"), "fresh DEV acceptance"
    )
    fresh_cohort = _json(_bound(config, "fresh_dev_cohort"), "fresh DEV cohort")
    order = data.get("training_order")
    training_cases = data.get("training_cases")
    if (
        not isinstance(order, list)
        or not isinstance(training_cases, list)
        or len(training_cases) != 960
        or data.get("training_order_sha256") != reference.SCHEDULE_SHA256
        or data_acceptance.get("verdict") != "ACCEPT_FROZEN_MATCHED_FRESH_COHORT"
        or data_acceptance.get("approved") is not True
        or not _same_content(data_acceptance["cases"], config["training_data"])
        or source_manifest.get("cases") != 960
        or source_manifest.get("source_only") is not True
        or len(source_manifest.get("records", ())) != 960
        or any(source_manifest.get(key) is not False for key in FLAGS)
        or projection.get("artifact_budget", {}).get("historical_tensor_files_statted")
        != 992
        or projection.get("artifact_budget", {}).get("historical_tensor_files_hashed")
        != 0
        or projection.get("artifact_budget", {}).get("endpoint_count") != 2
        or projection.get("artifact_budget", {}).get("new_endpoint_files_hashed_once")
        != 2
        or projection_review.get("approved") is not True
        or projection_review.get("schema")
        != "qwen-granite-fresh-map-matched-training-resource-review/v1"
        or projection_review.get("verdict")
        != "APPROVE_FIXED_PAIRED_TRAINING_RESOURCE_PROJECTION"
        or projection_review.get("reviewed_by") != "/root/local_probe_review"
        or any(projection_review.get(key) is not False for key in FLAGS)
        or not _same_content(
            projection_review["projection"], config["resource_projection"]
        )
        or fresh_acceptance.get("schema")
        != "qwen-granite-fresh-map-initialization-cohort-independent-acceptance/v1"
        or fresh_acceptance.get("verdict") != "ACCEPT_FROZEN_OUTCOME_BLIND_DEV64"
        or fresh_acceptance.get("approved") is not True
        or fresh_acceptance.get("reviewed_by") != "/root/local_probe_review"
        or fresh_acceptance.get("cases") != 64
        or any(fresh_acceptance.get(key) is not False for key in FLAGS)
        or not _same_content(fresh_acceptance["cohort"], config["fresh_dev_cohort"])
        or fresh_cohort.get("schema")
        != "qwen-granite-fresh-map-initialization-cases/v1"
        or len(fresh_cohort.get("validation_cases", ())) != 64
        or len(fresh_cohort.get("validation_ids", ())) != 64
        or fresh_cohort.get("selection_outcome_blind") is not True
        or fresh_cohort.get("tensor_values_read") is not False
        or fresh_cohort.get("model_forward_performed") is not False
        or fresh_cohort.get("gpu_used") is not False
        or fresh_cohort.get("network_used") is not False
    ):
        raise TrainingPhaseError("accepted TRAIN960 metadata changed")
    schedule = reference.schedule(order)
    indexed = {str(row["id"]): row for row in training_cases}
    scheduled_ids = [str(row["case_id"]) for row in schedule]
    if (
        len(indexed) != 960
        or len(scheduled_ids) != 960
        or len(set(scheduled_ids)) != 960
        or set(scheduled_ids) != set(indexed)
    ):
        raise TrainingPhaseError("TRAIN960 identity order changed")
    manifest = _json(
        _bound_value(reference_config["manifest"], "reference model manifest"),
        "reference model manifest",
    )
    initializer = load_module(
        "reviewed_exact_map_initializer",
        Path(str(config["exact_map_initializer"]["path"])),
        _bound(config, "exact_map_initializer"),
    )
    pure_kl = load_module(
        "reviewed_pure_kl_training",
        Path(str(config["pure_kl_training"]["path"])),
        _bound(config, "pure_kl_training"),
    )
    trainer = load_module(
        "reviewed_train_initialized_arm",
        Path(str(config["train_initialized_arm"]["path"])),
        _bound(config, "train_initialized_arm"),
    )
    expected_mappings = {
        ARMS[0]: initializer.NORMALIZED_DEPTH_SHA256,
        ARMS[1]: initializer.EVALUATED_DIRECT_SHA256,
    }
    if (
        trainer.ARMS != ARMS
        or trainer.MAP_SHA256 != expected_mappings
        or initializer.NORMALIZED_ARM != ARMS[0]
        or initializer.DIRECT_ARM != ARMS[1]
    ):
        raise TrainingPhaseError("accepted exact-map route binding changed")
    return {
        "stage1": stage1,
        "stage1_config": stage1_config,
        "capture": capture,
        "reference": reference,
        "reference_config": reference_config,
        "schedule": schedule,
        "indexed": indexed,
        "training_source_manifest": source_manifest,
        "accepted_target_model_manifest": target_manifest,
        "frozen_manifest": manifest,
        "historical_tensor_files_statted": 992,
        "initializer": initializer,
        "pure_kl": pure_kl,
        "trainer": trainer,
    }


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _rename_noreplace(source: Path, destination: Path) -> None:
    libc = ctypes.CDLL(None, use_errno=True)
    source_raw, destination_raw = os.fsencode(source), os.fsencode(destination)
    if sys.platform == "darwin":
        function = getattr(libc, "renamex_np", None)
        result = -1 if function is None else function(source_raw, destination_raw, 0x4)
    else:
        function = getattr(libc, "renameat2", None)
        result = (
            -1
            if function is None
            else function(-100, source_raw, -100, destination_raw, 1)
        )
    if result != 0:
        code = ctypes.get_errno()
        if function is None:
            raise TrainingPhaseError("atomic no-replace unavailable")
        raise OSError(code, os.strerror(code), str(destination))


def _rollback_owned(path: Path, identity: tuple[int, int]) -> None:
    quarantine = path.with_name(f".{path.name}.rollback-{os.getpid()}-{time.time_ns()}")
    try:
        _rename_noreplace(path, quarantine)
    except FileNotFoundError:
        return
    current = quarantine.lstat()
    if (current.st_dev, current.st_ino) != identity:
        _rename_noreplace(quarantine, path)
        raise TrainingPhaseError("refusing to remove replaced output")
    quarantine.unlink()
    _fsync_directory(path.parent)


def _record_cleanup_failure(primary: BaseException, cleanup: BaseException) -> None:
    message = f"owned-output rollback failed: {cleanup!r}"
    if hasattr(primary, "add_note"):
        primary.add_note(message)
    else:
        notes = list(getattr(primary, "cleanup_notes", []))
        notes.append(message)
        setattr(primary, "cleanup_notes", notes)


def _write_exclusive(path: Path, raw: bytes) -> tuple[int, int]:
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    opened = os.fstat(descriptor)
    try:
        view = memoryview(raw)
        while view:
            written = os.write(descriptor, view)
            if written <= 0:
                raise TrainingPhaseError("short metadata write")
            view = view[written:]
        os.fsync(descriptor)
    except BaseException as primary:
        try:
            _rollback_owned(path, (opened.st_dev, opened.st_ino))
        except BaseException as cleanup:
            _record_cleanup_failure(primary, cleanup)
        raise
    finally:
        os.close(descriptor)
    return (opened.st_dev, opened.st_ino)


def _write_json(path: Path, value: Mapping[str, Any]) -> dict[str, Any]:
    raw = (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    _write_exclusive(path, raw)
    return binding(raw, path)


def _append_json(path: Path, value: Mapping[str, Any]) -> None:
    raw = (
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    ).encode()
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
    try:
        view = memoryview(raw)
        while view:
            written = os.write(descriptor, view)
            if written <= 0:
                raise TrainingPhaseError("short metadata append")
            view = view[written:]
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _endpoint_writer(
    torch: Any, arm: str, payload: Mapping[str, Any], arm_dir: Path
) -> Mapping[str, Any]:
    stem = f"adapter-endpoint-{arm}-00960"
    final = arm_dir / f"{stem}.pt"
    metadata_path = arm_dir / f"{stem}.json"
    temporary: Path | None = None
    final_identity: tuple[int, int] | None = None
    metadata_identity: tuple[int, int] | None = None
    try:
        with tempfile.NamedTemporaryFile(dir=arm_dir, delete=False) as stream:
            temporary = Path(stream.name)
        torch.save(dict(payload), temporary)
        descriptor = os.open(temporary, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
        os.link(temporary, final)
        linked = final.lstat()
        final_identity = (linked.st_dev, linked.st_ino)
        raw, checkpoint_stat_identity = read_regular_with_identity(final)
        if len(raw) > TENSOR_BUDGET["endpoint_bytes_maximum"]:
            raise TrainingPhaseError("new endpoint exceeded storage bound")
        checkpoint = binding(raw, final)
        metadata_value = {
            "schema": "qwen-granite-fresh-map-initialization-training-endpoint/v1",
            "label": f"{arm}_endpoint_00960",
            "arm": arm,
            "step": 960,
            "checkpoint": checkpoint,
            "checkpoint_stat_identity": checkpoint_stat_identity,
            "adapter_manifest": payload["adapter_manifest"],
            "initialization_manifest": payload["initialization_manifest"],
            "new_endpoint_hashes": 1,
            "historical_tensor_files_hashed": 0,
            **FLAGS,
        }
        metadata_raw = (
            json.dumps(metadata_value, indent=2, sort_keys=True, allow_nan=False) + "\n"
        ).encode()
        metadata_identity = _write_exclusive(metadata_path, metadata_raw)
        metadata = binding(metadata_raw, metadata_path)
        current_raw, current_stat_identity = read_regular_with_identity(final)
        current_metadata = metadata_path.lstat()
        if (
            current_stat_identity != checkpoint_stat_identity
            or (current_metadata.st_dev, current_metadata.st_ino) != metadata_identity
            or current_raw != raw
            or read_regular(metadata_path) != metadata_raw
        ):
            raise TrainingPhaseError("published endpoint changed")
        return {
            "checkpoint": checkpoint,
            "checkpoint_stat_identity": checkpoint_stat_identity,
            "metadata": metadata,
        }
    except BaseException as primary:
        for path, identity in (
            (metadata_path, metadata_identity),
            (final, final_identity),
        ):
            if identity is None:
                continue
            try:
                _rollback_owned(path, identity)
            except BaseException as cleanup:
                _record_cleanup_failure(primary, cleanup)
        raise
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _initialize_arms(
    config: Mapping[str, Any],
    validated: Mapping[str, Any],
    modules: Mapping[str, Any],
    torch: Any,
    output: Path,
) -> tuple[dict[str, Any], Mapping[str, Any]]:
    reference = validated["reference"]
    stage1 = validated["stage1"]
    roster = modules["roster_runtime"]
    resources = output / "resources.jsonl"
    evidence = {
        ARMS[0]: output / "initialization-normalized.jsonl",
        ARMS[1]: output / "initialization-direct.jsonl",
    }
    pairs: list[Any] = []
    primary: BaseException | None = None
    try:
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.manual_seed(SEED)
        torch.cuda.manual_seed_all(SEED)
        torch.cuda.set_device(0)
        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(
            config["cuda"]["allocator_limit_bytes"] / total, 0
        )
        _write_json(
            output / "runtime-controls.json",
            {
                "schema": "qwen-granite-fresh-map-initialization-paired-training-runtime-controls/v1",
                "seed": SEED,
                "arm_order": list(ARMS),
                "teacher_use_cache": False,
                "native_prefix_content_used": False,
                "cache_mse_computed": False,
                "deterministic_algorithms": True,
                "matmul_allow_tf32": False,
                "cudnn_allow_tf32": False,
                **FLAGS,
            },
        )
        _append_json(
            resources,
            reference.resource_row(config, torch, "initialization-capture-load-start"),
        )
        pairs = stage1.load_initialization_pairs(
            validated["capture"]["ordered_pairs"],
            modules["mesh_rendering"],
            torch,
        )
        arms, proof = stage1.construct_and_initialize_arms(
            modules["mesh_adapter"].PositionAwareAdapter,
            validated["reference_config"]["dimensions"],
            validated["initializer"],
            pairs,
            torch,
            evidence,
        )
        _write_json(output / "initialization-proof.json", proof)
        return arms, proof
    except BaseException as error:
        primary = error
        raise
    finally:
        pairs = []
        gc.collect()
        try:
            cleanup = stage1._canonical_empty_cleanup(
                torch,
                roster,
                schema="qwen-granite-fresh-map-initialization-paired-training-initialization-cleanup/v1",
            )
            _write_json(output / "initialization-cleanup.json", cleanup)
            if cleanup["strict_zero"] is not True:
                raise TrainingPhaseError("initialization cleanup was not strict zero")
        except BaseException as cleanup_error:
            if primary is None:
                raise
            detail = f"initialization cleanup: {type(cleanup_error).__name__}: {cleanup_error}"
            if hasattr(primary, "add_note"):
                primary.add_note(f"secondary cleanup failure: {detail}")
            else:
                notes = list(getattr(primary, "cleanup_notes", []))
                notes.append(detail)
                setattr(primary, "cleanup_notes", notes)


def execute(config_path: Path, claimed: str, output: Path) -> dict[str, Any]:
    raw = read_regular(config_path)
    config = _json(raw, "config")
    validate_config(config, raw, claimed)
    validated = validate_prerequisites(config)
    if str(output) != OUTPUT_ROOT + "/run-v1":
        raise TrainingPhaseError("output path changed")
    output.mkdir(parents=False, exist_ok=False)
    _write_json(
        output / "RUN.json",
        {
            "schema": "qwen-granite-fresh-map-initialization-paired-training-run/v1",
            "pid": os.getpid(),
            "started_unix": time.time(),
            "config_sha256": claimed,
            "worker_id": "gh200",
        },
    )
    reference = validated["reference"]
    admission = reference.resources(config, admission=True)
    _write_json(
        output / "admission.json",
        {
            "schema": "qwen-granite-fresh-map-initialization-paired-training-admission/v1",
            **admission,
        },
    )
    if (
        os.environ.get("CUDA_VISIBLE_DEVICES") != config["cuda"]["gpu_uuid"]
        or os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8"
    ):
        raise TrainingPhaseError("CUDA environment changed")
    import torch
    import transformers  # type: ignore[import-not-found]

    modules = _load_base_helpers(config, validated["reference_config"])
    modules.update(
        {
            "reference_training_phase": reference,
            "pure_kl_training": validated["pure_kl"],
        }
    )
    resources = output / "resources.jsonl"
    arms, initialization_proof = _initialize_arms(
        config, validated, modules, torch, output
    )
    stage1 = validated["stage1"]
    _append_json(
        resources, reference.resource_row(config, torch, "initialization-complete")
    )
    initialization_manifests = {
        arm: initialization_proof["post_initialization"][arm] for arm in ARMS
    }
    arm_results: dict[str, Any] = {}
    for arm in ARMS:
        result = validated["trainer"].train_initialized_arm(
            arm=arm,
            adapter=arms.pop(arm),
            initialization_manifest=initialization_manifests[arm],
            config=config,
            validated={
                "schedule": validated["schedule"],
                "indexed": validated["indexed"],
                "training_source_manifest": validated["training_source_manifest"],
                "accepted_target_model_manifest": validated[
                    "accepted_target_model_manifest"
                ],
                "frozen_manifest": validated["frozen_manifest"],
                "mapping_sha256": validated["trainer"].MAP_SHA256,
            },
            modules=modules,
            torch=torch,
            transformers=transformers,
            output=output,
            endpoint_writer=lambda payload, arm_dir, current=arm: _endpoint_writer(
                torch, current, payload, arm_dir
            ),
            update_sink=lambda row, current=arm: _append_json(
                output / current / "updates.jsonl", row
            ),
            resource_sink=lambda row: _append_json(resources, row),
            adapter_manifest=lambda adapter: stage1.state_manifest(adapter, torch),
        )
        arm_results[arm] = result
        _write_json(output / arm / "model-before.json", result["model_before"])
        _write_json(output / arm / "model-after.json", result["model_after"])
        _write_json(
            output / arm / "optimizer-state-after-first-update.json",
            result["optimizer_state_after_first_update"],
        )
        _write_json(
            output / arm / "optimizer-state-final.json",
            result["optimizer_state_final"],
        )
        _write_json(
            output / arm / "initialization-state-proof.json",
            {
                "schema": "qwen-granite-fresh-map-initialization-training-initialization-state/v1",
                "arm": arm,
                "mapping_sha256": validated["trainer"].MAP_SHA256[arm],
                "initialization_manifest": result["initialization_manifest"],
                "historical_tensor_files_hashed": 0,
                **FLAGS,
            },
        )
        _write_json(
            output / arm / "historical-input-identities.json",
            {
                "schema": "qwen-granite-fresh-map-initialization-training-historical-identities/v1",
                "arm": arm,
                "initialization_capture_files_statted": 32,
                "training_capture_files_statted": 960,
                "historical_tensor_files_hashed": 0,
                **FLAGS,
            },
        )
        _write_json(output / arm / "summary.json", result)
        _write_json(
            output / arm / "ENDPOINT-FROZEN.json",
            {
                "schema": "qwen-granite-fresh-map-initialization-training-endpoint-frozen/v1",
                "arm": arm,
                "endpoint": result["endpoint"],
                "updates": 960,
                "evaluation_observed": False,
                **FLAGS,
            },
        )
    endpoint_bindings = [arm_results[arm]["endpoint"]["checkpoint"] for arm in ARMS]
    endpoint_stat_identities = [
        arm_results[arm]["endpoint"]["checkpoint_stat_identity"] for arm in ARMS
    ]
    if (
        sum(int(value["bytes"]) for value in endpoint_bindings)
        > TENSOR_BUDGET["pair_endpoint_serialized_bytes_maximum"]
    ):
        raise TrainingPhaseError("endpoint pair exceeded storage bound")
    _write_json(
        output / "tensor-inventory.json",
        {
            "schema": "qwen-granite-fresh-map-initialization-paired-training-tensor-inventory/v1",
            "new_endpoints": endpoint_bindings,
            "new_endpoint_stat_identities": endpoint_stat_identities,
            "new_tensor_files": 2,
            "new_endpoint_hashes": 2,
            "historical_tensor_files_hashed": 0,
            **FLAGS,
        },
    )
    result = {
        "schema": RESULT_SCHEMA,
        "config_sha256": claimed,
        "arms": list(ARMS),
        "updates_per_arm": 960,
        "total_updates": 1920,
        "endpoints_written": 2,
        "new_endpoint_hashes": 2,
        "historical_tensor_files_hashed": 0,
        "teacher_use_cache": False,
        "native_prefix_content_used": False,
        "cache_mse_computed": False,
        "arm_results": arm_results,
        "strict_zero_initialization_cleanup": True,
        "strict_zero_arm_cleanups": 2,
        **FLAGS,
    }
    _write_json(output / "result.json", result)
    _write_json(
        output / "WORK-COMPLETE.json",
        {
            "schema": "qwen-granite-fresh-map-initialization-paired-training-work-complete/v1",
            "config_sha256": claimed,
            "endpoints_written": 2,
            **FLAGS,
        },
    )
    return result


def cpu_validate(config_path: Path, claimed: str) -> dict[str, Any]:
    raw = read_regular(config_path)
    config = _json(raw, "config")
    validate_config(config, raw, claimed)
    validated = validate_prerequisites(config)
    modules = _load_base_helpers(config, validated["reference_config"])
    source_records = validated["training_source_manifest"]["records"]
    source_paths: set[str] = set()
    for record in source_records:
        path = Path(str(record["file"]["path"]))
        validated["reference"].verify_stat_identity(path, record["stat_identity"])
        source_paths.add(str(path))
    capture_paths = {
        str(row[key]["path"])
        for row in validated["capture"]["ordered_pairs"]
        for key in ("source_stat", "target_stat")
    }
    if (
        len(source_paths) != 960
        or len(capture_paths) != 32
        or source_paths & capture_paths
    ):
        raise TrainingPhaseError("historical stat inventory changed")
    torch_module = sys.modules.get("torch")
    torch_imported = torch_module is not None
    cuda_initialized = bool(
        torch_imported
        and hasattr(torch_module, "cuda")
        and torch_module.cuda.is_initialized()
    )
    if cuda_initialized:
        raise TrainingPhaseError("CPU validation initialized CUDA")
    return {
        "schema": CPU_SCHEMA,
        "config_sha256": claimed,
        "cpu_validation_passed": True,
        "training_cases_verified": len(validated["schedule"]),
        "arms_verified": 2,
        "total_updates_planned": 1920,
        "historical_tensor_files_statted": 992,
        "historical_tensor_files_hashed": 0,
        "tensor_values_loaded": 0,
        "gpu_started": False,
        "imported_helpers": sorted(modules),
        "torch_imported": torch_imported,
        "cuda_initialized": cuda_initialized,
        **FLAGS,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--config-sha256", required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args(argv)
    value = (
        cpu_validate(args.config, args.config_sha256)
        if args.validate_only
        else execute(args.config, args.config_sha256, args.output)
    )
    print(json.dumps(value, sort_keys=True, allow_nan=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
