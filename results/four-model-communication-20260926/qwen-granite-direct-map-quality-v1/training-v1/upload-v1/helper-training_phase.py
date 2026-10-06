"""Fixed paired cache-supervision Qwen-to-Granite training phase."""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import signal
import shutil
import stat
import subprocess
import sys
import time
import traceback
import zipfile
from typing import Any, Mapping, Sequence


CONFIG_SCHEMA = "qwen-granite-cache-supervision-paired-training-config/v1"
RESULT_SCHEMA = "qwen-granite-cache-supervision-paired-training-result/v1"
UPDATES = 960
PRIOR_UPDATES = 2496
CUMULATIVE_UPDATES = 3456
SCHEDULE_SHA256 = "c9c899cd0872f565dcf19badf05bf237f10f325ad7550ddb5584741501c77a32"
FEASIBILITY_PRODUCER_SHA256 = (
    "0e0fce5fe55cdfc13432516c38caaa35fdfb906195541f3f3ea659c9366c019f"
)
SEED = 2026100222
DIMENSIONS = {
    "source_layers": 36,
    "source_width": 2048,
    "target_layers": 40,
    "target_width": 2048,
    "rank": 256,
    "residual_rank": 64,
}
CONTROL = "pure_kl_control"
TREATMENT = "kl_cache_0p02_treatment"
ARMS = (CONTROL, TREATMENT)
BASE_PARAMETERS = 69_079_040
TREATMENT_PARAMETERS = BASE_PARAMETERS
BASE_STATE_NAMES = (
    "encoder",
    "decoder",
    "bias",
    "residual_down",
    "residual_up",
    "film_scale_weight",
    "film_scale_bias",
    "film_shift_weight",
    "film_shift_bias",
    "selected",
    "x_mean",
    "x_scale",
    "y_mean",
    "y_scale",
)
TREATMENT_STATE_NAMES = BASE_STATE_NAMES
TREATMENT_SERIALIZATION_NAMES = BASE_STATE_NAMES
FEASIBILITY_PHYSICAL_SCHEMA = "qwen-granite-cache-supervision-feasibility-objective-contract-v2-physical-closure/v1"
FEASIBILITY_PHYSICAL_VERDICT = (
    "PASS_CACHE_SUPERVISION_FEASIBILITY_OBJECTIVE_CONTRACT_V2_PHYSICAL_CLOSURE"
)


def validate_feasibility_physical_contract(value: Mapping[str, Any]) -> None:
    if (
        value.get("schema") != FEASIBILITY_PHYSICAL_SCHEMA
        or value.get("verdict") != FEASIBILITY_PHYSICAL_VERDICT
        or value.get("strict_zero_cleanup") is not True
    ):
        raise TrainingPhaseError("accepted feasibility physical closure changed")


def state_specs(
    dimensions: Mapping[str, int], arm: str
) -> dict[str, tuple[list[int], str]]:
    layers = dimensions["target_layers"]
    width = dimensions["source_width"] * 2
    target = dimensions["target_width"]
    rank = dimensions["rank"]
    residual = dimensions["residual_rank"]
    specs = {
        "encoder": ([layers, width, rank], "torch.float32"),
        "decoder": ([layers, rank, target], "torch.float32"),
        "bias": ([layers, 1, target], "torch.float32"),
        "residual_down": ([layers, rank, residual], "torch.float32"),
        "residual_up": ([layers, residual, target], "torch.float32"),
        "film_scale_weight": ([layers, 8, rank], "torch.float32"),
        "film_scale_bias": ([layers, 1, rank], "torch.float32"),
        "film_shift_weight": ([layers, 8, rank], "torch.float32"),
        "film_shift_bias": ([layers, 1, rank], "torch.float32"),
        "selected": ([layers], "torch.int64"),
        "x_mean": ([layers, 1, width], "torch.float32"),
        "x_scale": ([layers, 1, width], "torch.float32"),
        "y_mean": ([layers, 1, target], "torch.float32"),
        "y_scale": ([layers, 1, target], "torch.float32"),
    }
    if arm not in ARMS:
        raise TrainingPhaseError("unknown training arm")
    return specs


SOURCE_IDENTITY = "Qwen/Qwen3-4B-Instruct-2507@cdbee75f17c01a7cc42f958dc650907174af0554"
SOURCE_ARTIFACT = "52d0a66a307d90bb89140cf33f967debafade77164c925e0b3bf69ddc8f9d553"
TARGET_IDENTITY = (
    "ibm-granite/granite-3.3-8b-instruct@51dd4bc2ade4059a6bd87649d68aa11e4fb2529b"
)
TARGET_ARTIFACT = "696ec44a0e05f3f599c9157a9daa70e5d08fa2a5723a5bf69e08020f9b121e0a"
FLAGS = {
    "quality_certified": False,
    "qualification_allowed": False,
    "route_qualified": False,
    "promotion_allowed": False,
    "winner_selected": False,
}
HELPERS = {
    "resource_guard",
    "roster_runtime",
    "mesh_adapter",
    "mesh_architectures",
    "mesh_rendering",
    "continuation_scoring",
    "transfer_runtime",
    "selected_layer_training",
    "objective_switch",
    "train_core",
    "fit_probe",
    "feasibility_phase",
}
HELPER_IMPORT_ORDER = (
    "resource_guard",
    "roster_runtime",
    "mesh_architectures",
    "mesh_rendering",
    "continuation_scoring",
    "mesh_adapter",
    "transfer_runtime",
    "selected_layer_training",
    "objective_switch",
    "train_core",
    "fit_probe",
    "feasibility_phase",
)
TOP_KEYS = {
    "schema",
    "worker_id",
    "seed",
    "helpers",
    "data",
    "data_acceptance",
    "capture_acceptance",
    "capture_result",
    "capture_physical_closure",
    "source_manifest",
    "training_source_manifest",
    "prior_training_acceptance",
    "prior_training_result",
    "prior_training_physical_closure",
    "starting_checkpoint",
    "starting_checkpoint_metadata",
    "starting_adapter_manifest",
    "seeded_control_checkpoint",
    "seeded_control_metadata",
    "seeded_control_manifest",
    "prospective_inputs",
    "accepted_target_model_manifest",
    "manifest",
    "plan",
    "plan_approval",
    "code",
    "cuda",
    "lock",
    "output_root",
    "timeout_seconds",
    "inner_timeout_seconds",
    "models",
    "dimensions",
    "training",
    "tensor_budget",
    "flags",
    "proposal",
    "proposal_review",
    "objective_switch",
    "objective_review",
    "runtime_serialization_amendment",
    "runtime_serialization_review",
    "feasibility_acceptance",
    "feasibility_result",
    "feasibility_physical_closure",
    "cache_capture_acceptance",
    "cache_capture_result",
    "cache_capture_physical_closure",
    "serialization_sources",
}

SERIALIZATION_SOURCE_SHA256 = {
    "serialization": "8263ad671446bb287b1d343309dfa7dcd4aa12ec37e89498b2522bf840e905e0",
    "tensor": "e4ee029526fbfe0b91d814722e572d1c8a4d181d4a3643dafaf4f7bf266324b0",
    "serialization_config": "62aaaf398db79fc47f52a1da340035c712a775e87814b7fb0deaa95b5913d0ed",
    "inline_container": "98bc69fea832dc5718ba77e1fd6200adc0e8eabdf0587c538b9ccd6aad356a87",
}


def false_flags(value: Mapping[str, Any]) -> bool:
    return all(value.get(key) is expected for key, expected in FLAGS.items())


class TrainingPhaseError(RuntimeError):
    pass


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def binding(path: Path) -> dict[str, Any]:
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": sha256(path)}


def check(value: Any) -> Path:
    if not isinstance(value, Mapping) or set(value) != {"path", "bytes", "sha256"}:
        raise TrainingPhaseError("file binding fields changed")
    path = Path(str(value["path"]))
    if (
        not path.is_absolute()
        or not path.is_file()
        or path.is_symlink()
        or path.stat().st_size != value["bytes"]
        or sha256(path) != value["sha256"]
    ):
        raise TrainingPhaseError(f"bound input changed: {path}")
    return path


def stat_check(value: Any) -> Path:
    if not isinstance(value, Mapping) or set(value) != {"path", "bytes", "sha256"}:
        raise TrainingPhaseError("file binding fields changed")
    path = Path(str(value["path"]))
    if (
        not path.is_absolute()
        or not path.is_file()
        or path.is_symlink()
        or path.stat().st_size != value["bytes"]
    ):
        raise TrainingPhaseError(f"bound file identity changed: {path}")
    return path


def stat_identity(path: Path) -> dict[str, Any]:
    observed = path.stat()
    return {
        "path": str(path),
        "bytes": observed.st_size,
        "device": observed.st_dev,
        "inode": observed.st_ino,
        "mtime_ns": observed.st_mtime_ns,
    }


def descriptor_identity(path: Path, value: os.stat_result) -> dict[str, Any]:
    return {
        "path": str(path),
        "bytes": value.st_size,
        "device": value.st_dev,
        "inode": value.st_ino,
        "mtime_ns": value.st_mtime_ns,
    }


def load_verified_torch(
    path: Path, accepted: Mapping[str, Any], torch: Any, label: str
) -> tuple[Any, dict[str, Any]]:
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        before = os.fstat(descriptor)
        current_before = path.lstat()
        before_identity = descriptor_identity(path, before)
        if (
            not stat.S_ISREG(before.st_mode)
            or before_identity != accepted
            or descriptor_identity(path, current_before) != accepted
        ):
            raise TrainingPhaseError(f"{label} physical identity changed")
        with os.fdopen(os.dup(descriptor), "rb") as stream:
            payload = torch.load(stream, map_location="cpu", weights_only=True)
        after = os.fstat(descriptor)
        current_after = path.lstat()
        if (
            descriptor_identity(path, after) != before_identity
            or descriptor_identity(path, current_after) != before_identity
        ):
            raise TrainingPhaseError(f"{label} identity changed during load")
        return payload, before_identity
    finally:
        os.close(descriptor)


def verify_stat_identity(path: Path, accepted: Mapping[str, Any]) -> dict[str, Any]:
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        before = os.fstat(descriptor)
        after = os.fstat(descriptor)
        current = path.lstat()
        observed = descriptor_identity(path, before)
        if (
            not stat.S_ISREG(before.st_mode)
            or observed != accepted
            or descriptor_identity(path, after) != observed
            or descriptor_identity(path, current) != observed
        ):
            raise TrainingPhaseError("historical file physical identity changed")
        return observed
    finally:
        os.close(descriptor)


def same_content_binding(left: Any, right: Any) -> bool:
    return (
        isinstance(left, Mapping)
        and isinstance(right, Mapping)
        and left.get("bytes") == right.get("bytes")
        and left.get("sha256") == right.get("sha256")
    )


def write_all(descriptor: int, raw: bytes) -> None:
    view = memoryview(raw)
    offset = 0
    while offset < len(view):
        written = os.write(descriptor, view[offset:])
        if written <= 0:
            raise TrainingPhaseError("metadata write made no progress")
        offset += written


def write(path: Path, value: Any) -> dict[str, Any]:
    raw = (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    descriptor = os.open(
        path,
        os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0),
        0o644,
    )
    try:
        write_all(descriptor, raw)
        os.fsync(descriptor)
        if os.fstat(descriptor).st_size != len(raw):
            raise TrainingPhaseError("metadata write length changed")
    finally:
        os.close(descriptor)
    return binding(path)


def append(path: Path, value: Any) -> None:
    raw = (
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    ).encode()
    descriptor = os.open(
        path,
        os.O_WRONLY | os.O_CREAT | os.O_APPEND | getattr(os, "O_NOFOLLOW", 0),
        0o644,
    )
    try:
        write_all(descriptor, raw)
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise TrainingPhaseError(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def load_helpers(config: Mapping[str, Any]) -> dict[str, Any]:
    paths = {name: check(config["helpers"][name]) for name in HELPER_IMPORT_ORDER}
    for parent in reversed(
        list(dict.fromkeys(str(path.parent) for path in paths.values()))
    ):
        if parent not in sys.path:
            sys.path.insert(0, parent)
    modules: dict[str, Any] = {}
    for name in HELPER_IMPORT_ORDER:
        modules[name] = load_module(name, paths[name])
        if Path(str(modules[name].__file__)).resolve() != paths[name].resolve():
            raise TrainingPhaseError(f"helper import resolved outside binding: {name}")
    return modules


def schedule(training_order: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    if len(training_order) != UPDATES:
        raise TrainingPhaseError("TRAIN order must contain exactly 960 cases")
    rows = [
        {"step": index, "epoch": 1, "case_id": str(row["case_id"])}
        for index, row in enumerate(training_order, 1)
    ]
    if len({row["case_id"] for row in rows}) != UPDATES:
        raise TrainingPhaseError("TRAIN schedule must contain 960 unique cases")
    if canonical(rows) != SCHEDULE_SHA256:
        raise TrainingPhaseError("accepted 960-case training schedule changed")
    return rows


def validate_training_source_manifest(
    operative: Mapping[str, Any],
    source_manifest: Mapping[str, Any],
    source_manifest_binding: Mapping[str, Any],
    train_ids: Sequence[str],
    validation_ids: Sequence[str],
) -> list[Mapping[str, Any]]:
    operative_keys = {
        "schema",
        "source_manifest",
        "records",
        "case_ids",
        "cases",
        "dev_case_ids_excluded",
        "dev_paths_excluded",
        "source_only",
        *FLAGS,
    }
    full_records = source_manifest.get("records")
    if not isinstance(full_records, list) or len(full_records) != 1024:
        raise TrainingPhaseError("full source manifest changed")
    full_by_id = {str(row.get("case_id")): row for row in full_records}
    validation_set = set(validation_ids)
    if (
        len(full_by_id) != 1024
        or len(validation_set) != 64
        or not set(train_ids).isdisjoint(validation_set)
        or [str(row.get("case_id")) for row in full_records]
        != [*validation_ids, *train_ids]
        or any(
            row.get("provenance") != "matched_fresh_new_source_capture"
            for row in full_records
        )
    ):
        raise TrainingPhaseError("source manifest case identity changed")
    try:
        expected_records = [full_by_id[case_id] for case_id in train_ids]
    except KeyError as error:
        raise TrainingPhaseError("TRAIN source record is missing") from error
    dev_records = [
        full_by_id[case_id] for case_id in validation_ids if case_id in full_by_id
    ]
    if len(dev_records) != 64:
        raise TrainingPhaseError("DEV source records are incomplete")
    dev_paths = {row["file"]["path"] for row in dev_records}
    observed_records = operative.get("records")
    operative_paths = (
        {row.get("file", {}).get("path") for row in observed_records}
        if isinstance(observed_records, list)
        else set()
    )
    if (
        set(operative) != operative_keys
        or operative.get("schema")
        != "qwen-granite-matched-fresh-coverage-training-source-manifest/v1"
        or not same_content_binding(
            operative.get("source_manifest"), source_manifest_binding
        )
        or observed_records != expected_records
        or operative.get("case_ids") != list(train_ids)
        or operative.get("cases") != UPDATES
        or operative.get("dev_case_ids_excluded") != list(validation_ids)
        or operative.get("dev_paths_excluded")
        != [row["file"]["path"] for row in dev_records]
        or operative.get("source_only") is not True
        or operative_paths & dev_paths
        or any(row.get("study_split") != "training" for row in expected_records)
        or any(
            row.get("provenance") != "matched_fresh_new_source_capture"
            for row in expected_records
        )
        or any(operative.get(key) is not expected for key, expected in FLAGS.items())
    ):
        raise TrainingPhaseError("operative TRAIN source manifest changed")
    return expected_records


def validate_config(
    config: Mapping[str, Any], path: Path, claimed: str
) -> dict[str, Any]:
    if (
        set(config) != TOP_KEYS
        or config.get("schema") != CONFIG_SCHEMA
        or sha256(path) != claimed
    ):
        raise TrainingPhaseError("config contract or SHA changed")
    expected_training = {
        "updates": UPDATES,
        "epochs": 1,
        "cases": UPDATES,
        "objectives": {CONTROL: "pure_kl", TREATMENT: TREATMENT},
        "scored_tokens": 64,
        "prior_updates": PRIOR_UPDATES,
        "added_updates": UPDATES,
        "cumulative_updates": CUMULATIVE_UPDATES,
        "optimizer_steps": UPDATES,
        "total_optimizer_steps": 2 * UPDATES,
        "fresh_optimizer": True,
        "optimizer_state_resumed": False,
        "arm_order": list(ARMS),
        "endpoint_labels": [f"{arm}_endpoint_03456" for arm in ARMS],
    }
    if (
        config.get("worker_id") != "gh200"
        or config.get("seed") != SEED
        or not isinstance(config.get("timeout_seconds"), int)
        or not isinstance(config.get("inner_timeout_seconds"), int)
        or config["timeout_seconds"] <= config["inner_timeout_seconds"]
        or config["inner_timeout_seconds"] <= 0
        or config.get("dimensions") != DIMENSIONS
        or config.get("flags") != FLAGS
        or config.get("training") != expected_training
    ):
        raise TrainingPhaseError("fixed matched-fresh training contract changed")
    if set(config.get("helpers", {})) != HELPERS or set(config.get("code", {})) != {
        "driver",
        "launcher",
        "collector",
    }:
        raise TrainingPhaseError("helper/code inventory changed")
    if (
        not same_content_binding(
            config["helpers"]["objective_switch"], config["objective_switch"]
        )
        or config["helpers"]["feasibility_phase"].get("sha256")
        != FEASIBILITY_PRODUCER_SHA256
    ):
        raise TrainingPhaseError("runtime helper authorization changed")
    hashed = (
        *config["helpers"].values(),
        *config["code"].values(),
        config["data"],
        config["data_acceptance"],
        config["capture_acceptance"],
        config["capture_result"],
        config["capture_physical_closure"],
        config["source_manifest"],
        config["training_source_manifest"],
        config["prior_training_acceptance"],
        config["prior_training_result"],
        config["prior_training_physical_closure"],
        config["starting_checkpoint_metadata"],
        config["starting_adapter_manifest"],
        config["seeded_control_metadata"],
        config["seeded_control_manifest"],
        config["accepted_target_model_manifest"],
        config["manifest"],
        config["plan"],
        config["plan_approval"],
        config["prospective_inputs"],
        config["proposal"],
        config["proposal_review"],
        config["objective_switch"],
        config["objective_review"],
        config["runtime_serialization_amendment"],
        config["runtime_serialization_review"],
        config["feasibility_acceptance"],
        config["feasibility_result"],
        config["feasibility_physical_closure"],
        config["cache_capture_acceptance"],
        config["cache_capture_result"],
        config["cache_capture_physical_closure"],
    )
    for record in hashed:
        check(record)
    if set(config.get("serialization_sources", {})) != set(SERIALIZATION_SOURCE_SHA256):
        raise TrainingPhaseError("serialization source inventory changed")
    for name, expected in SERIALIZATION_SOURCE_SHA256.items():
        record = config["serialization_sources"][name]
        if check(record) is None or record.get("sha256") != expected:
            raise TrainingPhaseError("serialization source identity changed")
    stat_check(config["starting_checkpoint"])
    stat_check(config["seeded_control_checkpoint"])
    if check(config["code"]["driver"]).resolve() != Path(__file__).resolve():
        raise TrainingPhaseError("active driver is not bound")
    if config.get("cuda") != {
        "device": "cuda:0",
        "gpu_uuid": "GPU-6921986c-762e-7cca-b03f-abc354e13109",
        "external_owner_baseline": [],
        "minimum_free_bytes": 50 << 30,
        "allocator_limit_bytes": 44 << 30,
        "process_ceiling_bytes": 43 << 30,
        "minimum_host_available_bytes": 64 << 30,
        "process_rss_ceiling_bytes": 64 << 30,
        "disk_reserve_bytes": 30 << 30,
    } or config.get("lock") != {
        "path": "/home/ubuntu/model-mesh-20260926/.counterfactual-cuda-fp32.lock",
        "device": 64769,
        "inode": 19190451,
    }:
        raise TrainingPhaseError("resource contract changed")
    if (
        config.get("output_root")
        != "/home/ubuntu/model-mesh-20260926/qwen-granite-cache-supervision-v1/training-v1/attempt-v1"
    ):
        raise TrainingPhaseError("training output root changed")
    if config.get("models") != {
        "source": {
            "alias": "qwen3",
            "identity": SOURCE_IDENTITY,
            "artifact_manifest_sha256": SOURCE_ARTIFACT,
            "load_dtype": "float16",
            "execution_dtype": "float32",
        },
        "target": {
            "alias": "granite",
            "identity": TARGET_IDENTITY,
            "artifact_manifest_sha256": TARGET_ARTIFACT,
            "load_dtype": "bfloat16",
            "execution_dtype": "float32",
        },
    }:
        raise TrainingPhaseError("model or tensor budget changed")
    tensor_budget = config.get("tensor_budget")
    if (
        not isinstance(tensor_budget, Mapping)
        or set(tensor_budget)
        != {
            "endpoint_bytes_maximum",
            "control_endpoint_serialized_bytes_maximum",
            "treatment_endpoint_serialized_bytes_maximum",
            "pair_endpoint_serialized_bytes_maximum",
            "source_serialized_bytes_maximum",
            "study_serialized_bytes_maximum",
            "minimum_free_bytes",
            "disk_reserve_bytes",
        }
        or tensor_budget["endpoint_bytes_maximum"] != 1 << 30
        or tensor_budget["source_serialized_bytes_maximum"] != 140_397_055_533
        or tensor_budget["study_serialized_bytes_maximum"] != 172_609_310_253
        or tensor_budget["minimum_free_bytes"] != 172_609_310_253
        or tensor_budget["disk_reserve_bytes"] != 30 << 30
    ):
        raise TrainingPhaseError(
            "tensor budget shape or inherited storage bounds changed"
        )

    data = json.loads(check(config["data"]).read_text())
    data_acceptance = json.loads(check(config["data_acceptance"]).read_text())
    training_cases = data.get("training_cases")
    validation_cases = data.get("validation_cases")
    order = data.get("training_order")
    train_ids = data.get("operative_training_ids")
    validation_ids = data.get("validation_ids")
    if (
        data.get("schema") != "qwen-granite-matched-fresh-coverage-cases/v1"
        or not isinstance(training_cases, list)
        or len(training_cases) != UPDATES
        or not isinstance(validation_cases, list)
        or len(validation_cases) != 64
        or not isinstance(order, list)
        or data.get("training_order_sha256") != SCHEDULE_SHA256
        or canonical(order) != SCHEDULE_SHA256
        or not isinstance(train_ids, list)
        or train_ids != [str(row.get("case_id")) for row in order]
        or validation_ids != [str(row.get("id")) for row in validation_cases]
        or data_acceptance.get("schema")
        != "qwen-granite-matched-fresh-coverage-data-independent-acceptance/v1"
        or data_acceptance.get("verdict") != "ACCEPT_FROZEN_MATCHED_FRESH_COHORT"
        or data_acceptance.get("approved") is not True
        or not same_content_binding(data_acceptance.get("cases"), config["data"])
        or data_acceptance.get("cases_count") != 1024
        or data_acceptance.get("training_cases") != 960
        or data_acceptance.get("validation_cases") != 64
        or data_acceptance.get("ordered_case_ids_sha256")
        != canonical([*validation_ids, *train_ids])
        or data_acceptance.get("final_cohort_frozen") is not True
        or not false_flags(data_acceptance)
    ):
        raise TrainingPhaseError("matched-fresh cohort changed")
    rows = schedule(order)
    indexed = {str(row["id"]): row for row in training_cases}
    if (
        len(indexed) != UPDATES
        or [row["case_id"] for row in rows] != list(train_ids)
        or set(train_ids) != set(indexed)
        or set(train_ids) & set(validation_ids)
        or any(row.get("study_split") != "training" for row in training_cases)
        or any(
            row.get("study_split") != "candidate_validation" for row in validation_cases
        )
        or data.get("training_quartile_counts")
        != {
            "approximately-256": {"q1": 26, "q2": 109, "q3": 199, "q4": 146},
            "approximately-512": {"q1": 29, "q2": 186, "q3": 167, "q4": 98},
        }
    ):
        raise TrainingPhaseError("TRAIN-only schedule changed")

    prospective = json.loads(check(config["prospective_inputs"]).read_text())
    fixed_training = prospective.get("fixed_training")
    if (
        prospective.get("schema")
        != "qwen-granite-matched-fresh-coverage-prospective-inputs/v1"
        or prospective.get("state") != "PROSPECTIVE_PLAN_ONLY_EXECUTION_BLOCKED"
        or not isinstance(fixed_training, Mapping)
        or fixed_training.get("updates") != UPDATES
        or fixed_training.get("cases") != UPDATES
        or fixed_training.get("epochs") != 1
        or fixed_training.get("runtime_seed") != SEED
        or fixed_training.get("objective") != "pure_kl"
        or fixed_training.get("scored_tokens") != 64
        or fixed_training.get("mapping") != "normalized_depth"
        or fixed_training.get("optimizer")
        != {
            "name": "AdamW",
            "lr": 1e-5,
            "betas": [0.9, 0.999],
            "eps": 1e-6,
            "weight_decay": 0.01,
            "clip_norm": 1.0,
            "foreach": False,
        }
        or fixed_training.get("fresh_optimizer") is not True
        or fixed_training.get("optimizer_state_resumed") is not False
        or fixed_training.get("save_only_final_endpoint") is not True
        or any(
            prospective.get(key) is not False
            for key in (
                "data_selected",
                "tensor_values_read",
                "model_forward_performed",
                "gpu_used",
                "network_used",
            )
        )
        or not false_flags(prospective)
    ):
        raise TrainingPhaseError("matched-fresh prospective contract changed")

    capture = json.loads(check(config["capture_result"]).read_text())
    capture_acceptance = json.loads(check(config["capture_acceptance"]).read_text())
    capture_physical = json.loads(check(config["capture_physical_closure"]).read_text())
    source_manifest = json.loads(check(config["source_manifest"]).read_text())
    if (
        capture.get("schema")
        != "qwen-granite-matched-fresh-coverage-source-capture-result/v1"
        or capture.get("training_cases") != 960
        or capture.get("dev_cases") != 64
        or capture.get("combined_manifest", {}).get("sha256")
        != config["source_manifest"]["sha256"]
        or capture.get("dev_continuation_or_target_forward_performed") is not False
        or capture.get("recipient_forward_performed") is not False
        or source_manifest.get("schema")
        != "qwen-granite-matched-fresh-coverage-source-combined-manifest/v1"
        or source_manifest.get("total_cases") != 1024
        or source_manifest.get("training_cases") != 960
        or source_manifest.get("dev_cases") != 64
        or len(source_manifest.get("records", [])) != 1024
        or capture_acceptance.get("schema")
        != "qwen-granite-matched-fresh-coverage-source-capture-independent-acceptance/v1"
        or capture_acceptance.get("verdict")
        != "ACCEPT_VALID_MATCHED_FRESH_SOURCE_CAPTURE_PHASE"
        or capture_acceptance.get("approved") is not True
        or capture_acceptance.get("config_sha256") != capture.get("config_sha256")
        or not same_content_binding(
            capture_acceptance.get("result"), config["capture_result"]
        )
        or not same_content_binding(
            capture_acceptance.get("physical_closure"),
            config["capture_physical_closure"],
        )
        or capture_physical.get("schema")
        != "qwen-granite-matched-fresh-coverage-source-capture-physical-closure/v1"
        or capture_physical.get("verdict")
        != "PASS_MATCHED_FRESH_COVERAGE_SOURCE_CAPTURE_PHYSICAL_CLOSURE"
        or capture_physical.get("config", {}).get("sha256")
        != capture.get("config_sha256")
        or capture_physical.get("result", {}).get("sha256")
        != config["capture_result"]["sha256"]
        or capture_physical.get("new_tensor_files_rehashed") != 1024
        or capture_physical.get("historical_tensor_files_rehashed") != 0
        or capture_physical.get("strict_zero_cleanup") is not True
        or not false_flags(capture_acceptance)
        or not false_flags(capture_physical)
    ):
        raise TrainingPhaseError("accepted matched-fresh capture lineage changed")
    operative = json.loads(check(config["training_source_manifest"]).read_text())
    operative_records = validate_training_source_manifest(
        operative, source_manifest, config["source_manifest"], train_ids, validation_ids
    )

    prior_acceptance = json.loads(
        check(config["prior_training_acceptance"]).read_text()
    )
    prior_result = json.loads(check(config["prior_training_result"]).read_text())
    prior_physical = json.loads(
        check(config["prior_training_physical_closure"]).read_text()
    )
    metadata = json.loads(check(config["starting_checkpoint_metadata"]).read_text())
    starting_manifest = json.loads(
        check(config["starting_adapter_manifest"]).read_text()
    )
    seeded_metadata = json.loads(check(config["seeded_control_metadata"]).read_text())
    seeded_manifest = json.loads(check(config["seeded_control_manifest"]).read_text())
    accepted_target = json.loads(
        check(config["accepted_target_model_manifest"]).read_text()
    )
    accepted_starting_stat = prior_physical.get("endpoint_stat")
    accepted_seeded_stat = prior_physical.get("seeded_control_stat")
    if (
        prior_acceptance.get("schema")
        != "qwen-granite-matched-fresh-coverage-training-independent-acceptance/v1"
        or prior_acceptance.get("verdict")
        != "ACCEPT_VALID_MATCHED_FRESH_COVERAGE_TRAINING_PHASE"
        or prior_acceptance.get("approved") is not True
        or prior_acceptance.get("config_sha256") != prior_result.get("config_sha256")
        or not same_content_binding(
            prior_acceptance.get("result"), config["prior_training_result"]
        )
        or not same_content_binding(
            prior_acceptance.get("physical_closure"),
            config["prior_training_physical_closure"],
        )
        or prior_result.get("schema")
        != "qwen-granite-matched-fresh-coverage-training-result/v1"
        or prior_result.get("training_performed") is not True
        or prior_result.get("dev_evaluation_performed") is not False
        or prior_result.get("cumulative_updates") != PRIOR_UPDATES
        or prior_physical.get("schema")
        != "qwen-granite-matched-fresh-coverage-training-physical-closure/v1"
        or prior_physical.get("verdict")
        != "PASS_MATCHED_FRESH_COVERAGE_TRAINING_PHYSICAL_CLOSURE"
        or prior_physical.get("result", {}).get("sha256")
        != config["prior_training_result"]["sha256"]
        or prior_physical.get("config", {}).get("sha256")
        != prior_result.get("config_sha256")
        or prior_physical.get("strict_zero_cleanup") is not True
        or prior_physical.get("new_endpoint_files_rehashed") != 1
        or prior_physical.get("historical_checkpoint_files_rehashed") != 0
        or prior_physical.get("endpoint") != config["starting_checkpoint"]
        or not isinstance(accepted_starting_stat, Mapping)
        or set(accepted_starting_stat)
        != {"path", "bytes", "device", "inode", "mtime_ns"}
        or accepted_starting_stat.get("path") != config["starting_checkpoint"]["path"]
        or accepted_starting_stat.get("bytes") != config["starting_checkpoint"]["bytes"]
        or not isinstance(accepted_seeded_stat, Mapping)
        or set(accepted_seeded_stat) != {"path", "bytes", "device", "inode", "mtime_ns"}
        or metadata.get("schema")
        != "qwen-granite-matched-fresh-coverage-training-checkpoint/v1"
        or metadata.get("label") != "fresh_coverage_endpoint_02496"
        or metadata.get("step") != PRIOR_UPDATES
        or metadata.get("checkpoint") != config["starting_checkpoint"]
        or metadata.get("adapter_manifest") != starting_manifest
        or seeded_metadata.get("schema") != "qwen-granite-adapter-fit-checkpoint/v1"
        or seeded_metadata.get("label") != "seeded-untrained"
        or seeded_metadata.get("step") != 0
        or seeded_metadata.get("checkpoint") != config["seeded_control_checkpoint"]
        or seeded_metadata.get("adapter_manifest") != seeded_manifest
        or metadata.get("dimensions") != DIMENSIONS
        or metadata.get("mapping") != "normalized_depth"
        or metadata.get("objective") != "pure_kl"
        or metadata.get("seed") != SEED
        or not false_flags(metadata)
    ):
        raise TrainingPhaseError("accepted prior endpoint lineage changed")
    if (
        config["starting_checkpoint"].get("sha256")
        != "b682a83ec6e989abffc7a028f1930fb979fb75b367ce7814894275ff3d04530b"
    ):
        raise TrainingPhaseError("accepted prior endpoint digest changed")
    if not same_content_binding(
        prior_result.get("model_before"), config["accepted_target_model_manifest"]
    ):
        raise TrainingPhaseError("accepted target manifest binding changed")
    approval = json.loads(check(config["plan_approval"]).read_text())
    if (
        approval.get("schema")
        != "qwen-granite-matched-fresh-coverage-prospective-plan-review/v1"
        or approval.get("verdict") != "APPROVE_FIXED_MATCHED_FRESH_COVERAGE_PLAN"
        or approval.get("approved") is not True
        or not same_content_binding(approval.get("plan"), config["plan"])
        or not same_content_binding(
            approval.get("prospective_inputs"), config["prospective_inputs"]
        )
        or not false_flags(approval)
    ):
        raise TrainingPhaseError("matched-fresh plan approval changed")
    for label, record in (
        ("data acceptance", data_acceptance),
        ("capture acceptance", capture_acceptance),
        ("capture result", capture),
        ("capture physical closure", capture_physical),
        ("prior training acceptance", prior_acceptance),
        ("prior training result", prior_result),
        ("prior training physical closure", prior_physical),
        ("plan approval", approval),
    ):
        if any(record.get(key) is not expected for key, expected in FLAGS.items()):
            raise TrainingPhaseError(f"{label} flags changed")
    proposal_review = json.loads(check(config["proposal_review"]).read_text())
    objective_review = json.loads(check(config["objective_review"]).read_text())
    runtime_serialization_review = json.loads(
        check(config["runtime_serialization_review"]).read_text()
    )
    feasibility = json.loads(check(config["feasibility_acceptance"]).read_text())
    feasibility_result = json.loads(check(config["feasibility_result"]).read_text())
    feasibility_physical = json.loads(
        check(config["feasibility_physical_closure"]).read_text()
    )
    cache_capture = json.loads(check(config["cache_capture_acceptance"]).read_text())
    cache_capture_result = json.loads(check(config["cache_capture_result"]).read_text())
    cache_capture_physical = json.loads(
        check(config["cache_capture_physical_closure"]).read_text()
    )
    validate_feasibility_physical_contract(feasibility_physical)
    objective = load_module(
        "reviewed_cache_supervision_objective", check(config["objective_switch"])
    )
    if (
        proposal_review.get("schema")
        != "qwen-granite-cache-supervision-proposal-independent-review/v1"
        or proposal_review.get("verdict")
        != "APPROVE_PROSPECTIVE_CACHE_SUPERVISION_PROPOSAL_ONLY"
        or proposal_review.get("approved") is not True
        or not same_content_binding(proposal_review.get("proposal"), config["proposal"])
        or objective_review.get("schema")
        != "qwen-granite-cache-supervision-objective-code-review/v1"
        or objective_review.get("verdict") != "APPROVE_FIXED_KL_CACHE_0P02_OBJECTIVE"
        or objective_review.get("approved") is not True
        or not same_content_binding(
            objective_review.get("objective"), config["objective_switch"]
        )
        or objective.specification(CONTROL)
        != {
            "label": CONTROL,
            "ce_weight": 0.0,
            "kl_weight": 1.0,
            "normalized_prefix_cache_mse_weight": 0.0,
            "weight_sweep": False,
        }
        or objective.specification(TREATMENT)
        != {
            "label": TREATMENT,
            "ce_weight": 0.0,
            "kl_weight": 1.0,
            "normalized_prefix_cache_mse_weight": 0.02,
            "weight_sweep": False,
        }
        or runtime_serialization_review.get("schema")
        != "qwen-granite-cache-supervision-runtime-serialization-independent-review/v1"
        or runtime_serialization_review.get("verdict")
        != "APPROVE_FIXED_CACHE_SUPERVISION_RUNTIME_AND_SERIALIZATION_BOUNDS"
        or runtime_serialization_review.get("approved") is not True
        or not same_content_binding(
            runtime_serialization_review.get("amendment"),
            config["runtime_serialization_amendment"],
        )
        or runtime_serialization_review.get("outer_timeout_seconds")
        != config["timeout_seconds"]
        or runtime_serialization_review.get("inner_timeout_seconds")
        != config["inner_timeout_seconds"]
        or runtime_serialization_review.get("control_endpoint_maximum")
        != tensor_budget["control_endpoint_serialized_bytes_maximum"]
        or runtime_serialization_review.get("treatment_endpoint_maximum")
        != tensor_budget["treatment_endpoint_serialized_bytes_maximum"]
        or runtime_serialization_review.get("pair_endpoint_maximum")
        != tensor_budget["pair_endpoint_serialized_bytes_maximum"]
        or feasibility.get("schema")
        != "qwen-granite-cache-supervision-feasibility-independent-acceptance/v1"
        or feasibility.get("verdict") != "ACCEPT_VALID_CACHE_SUPERVISION_FEASIBILITY"
        or feasibility.get("approved") is not True
        or feasibility_result.get("config_sha256") != feasibility.get("config_sha256")
        or feasibility_physical.get("config_sha256") != feasibility.get("config_sha256")
        or not same_content_binding(
            feasibility.get("result"), config["feasibility_result"]
        )
        or not same_content_binding(
            feasibility.get("physical_closure"), config["feasibility_physical_closure"]
        )
        or feasibility_result.get("schema")
        != "qwen-granite-cache-supervision-feasibility-result/v1"
        or feasibility_result.get("probes") != 2
        or feasibility_result.get("forward_backward_passes") != 4
        or feasibility_result.get("optimizer_steps") != 2
        or feasibility_result.get("endpoints_written") != 0
        or feasibility_result.get("tensor_values_written") != 0
        or feasibility_result.get("strict_zero_cleanups") != 2
        or cache_capture.get("schema")
        != "qwen-granite-cache-supervision-source-capture-independent-acceptance/v1"
        or cache_capture.get("verdict")
        != "ACCEPT_VALID_CACHE_SUPERVISION_SOURCE_CAPTURE"
        or cache_capture.get("approved") is not True
        or cache_capture.get("config_sha256")
        != cache_capture_result.get("config_sha256")
        or not same_content_binding(
            cache_capture.get("result"), config["cache_capture_result"]
        )
        or not same_content_binding(
            cache_capture.get("physical_closure"),
            config["cache_capture_physical_closure"],
        )
        or cache_capture_result.get("schema")
        != "qwen-granite-cache-supervision-source-capture-result/v1"
        or cache_capture_result.get("training_cases") != 0
        or cache_capture_result.get("dev_cases") != 64
        or cache_capture_physical.get("schema")
        != "qwen-granite-cache-supervision-source-capture-physical-closure/v1"
        or cache_capture_physical.get("verdict")
        != "PASS_CACHE_SUPERVISION_SOURCE_CAPTURE_PHYSICAL_CLOSURE"
        or cache_capture_physical.get("config", {}).get("sha256")
        != cache_capture_result.get("config_sha256")
        or cache_capture_physical.get("result", {}).get("sha256")
        != config["cache_capture_result"]["sha256"]
        or cache_capture_physical.get("new_tensor_files_rehashed") != 64
        or cache_capture_physical.get("historical_files_rehashed") != 0
        or any(
            not false_flags(record)
            for record in (
                proposal_review,
                objective_review,
                runtime_serialization_review,
                feasibility,
                feasibility_physical,
                cache_capture,
                cache_capture_physical,
            )
        )
    ):
        raise TrainingPhaseError("cache-supervision authorization lineage changed")
    return {
        "data": data,
        "schedule": rows,
        "indexed": indexed,
        "source_manifest": {"records": operative_records},
        "starting_manifest": starting_manifest,
        "starting_metadata": metadata,
        "starting_accepted_stat": accepted_starting_stat,
        "seeded_accepted_stat": accepted_seeded_stat,
        "seeded_manifest": seeded_manifest,
        "accepted_target_model_manifest": accepted_target,
        "prospective_inputs": prospective,
        "validation_ids": list(validation_ids),
    }


def load_source(record: Mapping[str, Any], torch: Any) -> Mapping[str, Any]:
    file_record = record.get("file")
    if not isinstance(file_record, Mapping):
        raise TrainingPhaseError("source capture file binding missing")
    path = Path(str(file_record.get("path")))
    accepted_identity = record.get("stat_identity")
    if not isinstance(accepted_identity, Mapping) or accepted_identity.get(
        "bytes"
    ) != file_record.get("bytes"):
        raise TrainingPhaseError("source capture physical identity changed")
    if (
        record.get("provenance") != "matched_fresh_new_source_capture"
        or record.get("study_split") != "training"
    ):
        raise TrainingPhaseError(
            "only frozen matched-fresh TRAIN captures may be loaded"
        )
    payload, _ = load_verified_torch(path, accepted_identity, torch, "source capture")
    source = payload.get("source")
    if (
        payload.get("schema") != "qwen-granite-matched-fresh-coverage-source-capture/v1"
        or payload.get("case_id") != record.get("case_id")
        or record.get("source_model_identity") != SOURCE_IDENTITY
        or payload.get("source_geometry") != record.get("source_geometry")
        or payload.get("article_sha256") != record.get("article_sha256")
        or canonical(payload.get("prefix_ids")) != record.get("prefix_ids_sha256")
        or getattr(source, "ndim", None) != 3
        or list(source.shape) != record.get("shape")
        or str(source.dtype) != record.get("dtype")
        or source.requires_grad
        or not bool(torch.isfinite(source).all())
    ):
        raise TrainingPhaseError("source capture payload changed")
    return payload


def prepare_output(output: Path) -> None:
    output.mkdir(parents=False, exist_ok=False)
    if any(output.iterdir()):
        raise TrainingPhaseError("launcher must provide one new empty run directory")


def validate_output_path(config: Mapping[str, Any], output: Path) -> None:
    if output != Path(str(config["output_root"])) / "run-v1":
        raise TrainingPhaseError("training output path changed")


def optimizer_state_proof(
    optimizer: Any, adapter: Any, torch: Any, expected_step: int
) -> dict[str, Any]:
    parameters = list(adapter.parameters())
    state = optimizer.state
    groups = optimizer.param_groups
    if (
        len(groups) != 1
        or groups[0].get("lr") != 1e-5
        or groups[0].get("eps") != 1e-6
        or groups[0].get("weight_decay") != 0.01
        or groups[0].get("foreach") is not False
        or tuple(groups[0].get("betas", ())) != (0.9, 0.999)
        or list(groups[0].get("params", ())) != parameters
    ):
        raise TrainingPhaseError("fresh AdamW group contract changed")
    if set(state) != set(parameters):
        raise TrainingPhaseError("AdamW state did not materialize for every parameter")
    rows = []
    for parameter in parameters:
        item = state[parameter]
        if set(item) != {"step", "exp_avg", "exp_avg_sq"}:
            raise TrainingPhaseError("AdamW state fields changed")
        if tuple(item["exp_avg"].shape) != tuple(parameter.shape) or tuple(
            item["exp_avg_sq"].shape
        ) != tuple(parameter.shape):
            raise TrainingPhaseError("AdamW state shape changed")
        if any(
            not bool(torch.isfinite(item[key]).all())
            for key in ("step", "exp_avg", "exp_avg_sq")
        ):
            raise TrainingPhaseError("AdamW state is nonfinite")
        step = float(item["step"].item())
        if step != expected_step:
            raise TrainingPhaseError("AdamW state step changed")
        rows.append(
            {
                "name": next(
                    name
                    for name, value in adapter.named_parameters()
                    if value is parameter
                ),
                "shape": list(parameter.shape),
                "step": step,
            }
        )
    return {
        "schema": "qwen-granite-cache-supervision-paired-training-optimizer-state/v1",
        "parameters": len(rows),
        "expected_step": expected_step,
        "rows": rows,
        "group": {
            "lr": 1e-5,
            "eps": 1e-6,
            "weight_decay": 0.01,
            "foreach": False,
            "betas": [0.9, 0.999],
        },
        **FLAGS,
    }


def training_update_row(
    schedule_row: Mapping[str, Any], measured: Mapping[str, Any]
) -> dict[str, Any]:
    phase_update = int(schedule_row["step"])
    if not 1 <= phase_update <= UPDATES:
        raise TrainingPhaseError("phase update is outside the frozen schedule")
    return {
        **schedule_row,
        **measured,
        "phase_update": phase_update,
        "prior_updates": PRIOR_UPDATES,
        "cumulative_update": PRIOR_UPDATES + phase_update,
        **FLAGS,
    }


def endpoint_change_proof(starting, endpoint, arm):
    start_rows = starting.get("tensors")
    end_rows = endpoint.get("tensors")
    if not isinstance(start_rows, list) or not isinstance(end_rows, list):
        raise TrainingPhaseError("endpoint manifest rows changed")
    start_by_name = {row.get("name"): row for row in start_rows}
    end_by_name = {row.get("name"): row for row in end_rows}
    expected_start = {
        name
        for name, (_, dtype) in state_specs(DIMENSIONS, CONTROL).items()
        if dtype == "torch.float32"
    }
    expected_end = {
        name
        for name, (_, dtype) in state_specs(DIMENSIONS, arm).items()
        if dtype == "torch.float32"
    }
    if set(start_by_name) != expected_start or set(end_by_name) != expected_end:
        raise TrainingPhaseError("endpoint adapter tensor names changed")
    for name, (shape, dtype) in state_specs(DIMENSIONS, arm).items():
        if dtype != "torch.float32":
            continue
        row = end_by_name[name]
        count = math.prod(shape)
        if (
            row.get("shape") != shape
            or row.get("dtype") != dtype
            or row.get("count") != count
        ):
            raise TrainingPhaseError("endpoint adapter structure changed")
    changed = sum(
        row.get("native_sha256") != end_by_name[name].get("native_sha256")
        for name, row in start_by_name.items()
    )
    if changed <= 0 or starting.get("manifest_sha256") == endpoint.get(
        "manifest_sha256"
    ):
        raise TrainingPhaseError("endpoint adapter did not change")
    return {
        "schema": "qwen-granite-cache-supervision-paired-endpoint-change-proof/v1",
        "arm": arm,
        "starting_manifest_sha256": starting["manifest_sha256"],
        "endpoint_manifest_sha256": endpoint["manifest_sha256"],
        "base_tensors": len(start_rows),
        "added_tensors": 0,
        "changed_base_tensors": changed,
        **FLAGS,
    }


def _plain_cpu_state(adapter, torch, arm, dimensions=DIMENSIONS):
    observed = adapter.state_dict()
    observed_names = list(observed)
    expected_names = list(BASE_STATE_NAMES if arm == CONTROL else TREATMENT_STATE_NAMES)
    if observed_names != expected_names:
        raise TrainingPhaseError("endpoint state inventory changed")
    specs = state_specs(dimensions, arm)
    state = {}
    pointers = set()
    serialization_names = (
        BASE_STATE_NAMES if arm == CONTROL else TREATMENT_SERIALIZATION_NAMES
    )
    for name in serialization_names:
        value = observed[name]
        item = value.detach().to(device="cpu", copy=True).contiguous()
        expected_shape, expected_dtype = specs[name]
        expected_stride = list(torch.empty(expected_shape, dtype=item.dtype).stride())
        if (
            type(item) is not torch.Tensor
            or item.requires_grad
            or item.layout != torch.strided
            or list(item.shape) != expected_shape
            or str(item.dtype) != expected_dtype
            or list(item.stride()) != expected_stride
        ):
            raise TrainingPhaseError("endpoint state tensor contract changed")
        if (
            item.storage_offset() != 0
            or not item.is_contiguous()
            or item.__dict__
            or item.untyped_storage().nbytes() != item.numel() * item.element_size()
            or getattr(item, "_backward_hooks", None)
        ):
            raise TrainingPhaseError("endpoint state storage contract changed")
        pointer = int(item.untyped_storage().data_ptr())
        if pointer in pointers:
            raise TrainingPhaseError("endpoint state storages alias")
        pointers.add(pointer)
        state[name] = item
    return state


def _validate_archive(path, storage_count):
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
    tails = {name.split("/", 1)[1] for name in names if "/" in name}
    expected = {
        "data.pkl",
        ".format_version",
        ".storage_alignment",
        "byteorder",
        "version",
        ".data/serialization_id",
    } | {f"data/{index}" for index in range(storage_count)}
    if len(names) != storage_count + 6 or tails != expected:
        raise TrainingPhaseError("endpoint archive record inventory changed")


def _write_checkpoint(path, payload, torch, *, storage_count, tensor_bytes, maximum):
    if not str(torch.__version__).startswith("2.7.0"):
        raise TrainingPhaseError("reviewed PyTorch serializer version changed")
    try:
        with path.open("xb") as stream:
            torch.save(
                payload,
                stream,
                pickle_protocol=2,
                _use_new_zipfile_serialization=True,
                _disable_byteorder_record=False,
            )
            stream.flush()
            os.fsync(stream.fileno())
        size = path.stat().st_size
        if size > maximum or size <= tensor_bytes:
            raise TrainingPhaseError("endpoint serialized bound failed")
        _validate_archive(path, storage_count)
    except BaseException:
        path.unlink(missing_ok=True)
        raise
    return size


def save_endpoint(adapter, out, arm, config, roster, torch):
    checkpoint_path = out / f"adapter-endpoint-{arm}-03456.pt"
    state = _plain_cpu_state(adapter, torch, arm)
    tensor_bytes = sum(
        int(value.numel() * value.element_size()) for value in state.values()
    )
    expected_raw = 278_282_560
    maximum = (
        config["tensor_budget"]["control_endpoint_serialized_bytes_maximum"]
        if arm == CONTROL
        else config["tensor_budget"]["treatment_endpoint_serialized_bytes_maximum"]
    )
    if tensor_bytes != expected_raw or tensor_bytes > int(
        config["tensor_budget"]["endpoint_bytes_maximum"]
    ):
        raise TrainingPhaseError("endpoint raw storage inventory changed")
    if shutil.disk_usage(out).free < maximum + int(
        config["tensor_budget"]["disk_reserve_bytes"]
    ):
        raise TrainingPhaseError("endpoint would consume fixed disk reserve")
    payload = {
        "schema": "qwen-granite-cache-supervision-paired-training-checkpoint/v1",
        "label": f"{arm}_endpoint_03456",
        "step": CUMULATIVE_UPDATES,
        "prior_updates": PRIOR_UPDATES,
        "added_updates": UPDATES,
        "cumulative_updates": CUMULATIVE_UPDATES,
        "optimizer_steps": UPDATES,
        "fresh_optimizer": True,
        "optimizer_state_resumed": False,
        "dimensions": DIMENSIONS,
        "mapping": "normalized_depth",
        "seed": SEED,
        "objective": arm,
        "state_dict": state,
        **FLAGS,
    }
    if set(payload) != {
        "schema",
        "label",
        "step",
        "prior_updates",
        "added_updates",
        "cumulative_updates",
        "optimizer_steps",
        "fresh_optimizer",
        "optimizer_state_resumed",
        "dimensions",
        "mapping",
        "seed",
        "objective",
        "state_dict",
        *FLAGS,
    }:
        raise TrainingPhaseError("endpoint payload graph changed")
    _write_checkpoint(
        checkpoint_path,
        payload,
        torch,
        storage_count=len(state),
        tensor_bytes=tensor_bytes,
        maximum=maximum,
    )
    metadata = {key: value for key, value in payload.items() if key != "state_dict"} | {
        "checkpoint": binding(checkpoint_path),
        "raw_tensor_bytes": tensor_bytes,
        "serialized_bytes_maximum": maximum,
        "adapter_manifest": roster.parameter_manifest(torch, adapter),
    }
    write(out / f"adapter-endpoint-{arm}-03456.json", metadata)
    return metadata


def resources(config: Mapping[str, Any], *, admission: bool) -> dict[str, Any]:
    cuda = config["cuda"]
    apps = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-compute-apps=gpu_uuid,pid,used_memory",
            "--format=csv,noheader,nounits",
        ],
        text=True,
        timeout=15,
    )
    processes = [
        {"pid": int(row[1]), "used_bytes": int(row[2]) << 20}
        for row in csv.reader(apps.splitlines(), skipinitialspace=True)
        if row and row[0] == cuda["gpu_uuid"]
    ]
    allowed = set() if admission else {os.getpid()}
    if {row["pid"] for row in processes} - allowed:
        raise TrainingPhaseError("unexpected external GH200 owner")
    if admission and processes != cuda["external_owner_baseline"]:
        raise TrainingPhaseError("GH200 admission owner baseline changed")
    query = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=uuid,memory.free,memory.total",
            "--format=csv,noheader,nounits",
        ],
        text=True,
        timeout=15,
    )
    gpu = next(
        (
            {
                "uuid": row[0],
                "free_bytes": int(row[1]) << 20,
                "total_bytes": int(row[2]) << 20,
            }
            for row in csv.reader(query.splitlines(), skipinitialspace=True)
            if row and row[0] == cuda["gpu_uuid"]
        ),
        None,
    )
    if gpu is None or (admission and gpu["free_bytes"] < cuda["minimum_free_bytes"]):
        raise TrainingPhaseError("GPU capacity admission failed")

    def memory(path: str, key: str) -> int:
        for line in Path(path).read_text().splitlines():
            parts = line.split()
            if parts and parts[0] == key + ":":
                return int(parts[1]) * 1024
        raise TrainingPhaseError("host memory evidence missing")

    host = {
        "available_bytes": memory("/proc/meminfo", "MemAvailable"),
        "process_rss_bytes": memory("/proc/self/status", "VmRSS"),
    }
    if (
        host["available_bytes"] < cuda["minimum_host_available_bytes"]
        or host["process_rss_bytes"] > cuda["process_rss_ceiling_bytes"]
    ):
        raise TrainingPhaseError("host capacity gate failed")
    own = sum(row["used_bytes"] for row in processes if row["pid"] == os.getpid())
    if own > cuda["process_ceiling_bytes"]:
        raise TrainingPhaseError("own GPU ceiling exceeded")
    free_disk = shutil.disk_usage(Path(str(config["output_root"])).parent).free
    if admission and free_disk < config["tensor_budget"]["minimum_free_bytes"]:
        raise TrainingPhaseError("training disk admission failed")
    if not admission and free_disk < cuda["disk_reserve_bytes"]:
        raise TrainingPhaseError("disk reserve unavailable")
    return {
        "gpu": gpu,
        "host_memory": host,
        "processes": processes,
        "own_bytes": own,
        "free_disk_bytes": free_disk,
        "unix": time.time(),
    }


def resource_row(config: Mapping[str, Any], torch: Any, stage: str) -> dict[str, Any]:
    row = {
        "stage": stage,
        **resources(config, admission=False),
        "allocated_bytes": int(torch.cuda.memory_allocated()),
        "reserved_bytes": int(torch.cuda.memory_reserved()),
        "peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
        "peak_reserved_bytes": int(torch.cuda.max_memory_reserved()),
    }
    if (
        int(row["own_bytes"]) > config["cuda"]["process_ceiling_bytes"]
        or int(row["peak_allocated_bytes"]) > config["cuda"]["allocator_limit_bytes"]
        or int(row["peak_reserved_bytes"]) > config["cuda"]["allocator_limit_bytes"]
        or int(row["host_memory"]["process_rss_bytes"])
        > config["cuda"]["process_rss_ceiling_bytes"]
        or {item["pid"] for item in row["processes"]} != {os.getpid()}
    ):
        raise TrainingPhaseError("resource ceiling crossed")
    return row


def training_gradient_proof(adapter, torch, *, arm, first_update):
    rows = []
    for name, parameter in adapter.named_parameters():
        gradient = parameter.grad
        if gradient is None or not bool(torch.isfinite(gradient).all()):
            raise TrainingPhaseError("adapter gradient missing or nonfinite")
        norm = float(torch.linalg.vector_norm(gradient.detach().float()).item())
        if not math.isfinite(norm):
            raise TrainingPhaseError("adapter gradient norm is nonfinite")
        rows.append(
            {"name": name, "shape": list(parameter.shape), "norm": norm, "finite": True}
        )
    if arm not in ARMS or not isinstance(first_update, bool):
        raise TrainingPhaseError("training gradient arm or update marker changed")
    if not any(row["norm"] > 0.0 for row in rows):
        raise TrainingPhaseError("adapter gradient norm must be positive")
    return {"parameters": len(rows), "rows": rows, "all_finite": True}


def _float(value: Any, *, label: str) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise TrainingPhaseError(f"{label} is nonfinite")
    return result


def _set_forward(runtime: Any, purpose: str, prefix_tokens: int) -> None:
    runtime.trace.clear()
    runtime._native_prefix_length = prefix_tokens
    runtime._forward_purpose = purpose


def _clear_forward(runtime: Any) -> None:
    runtime._native_prefix_length = 0
    runtime._forward_purpose = None


def forward_backward(
    runtime: Any,
    adapter: Any,
    source: Any,
    plan: Any,
    rendered: Mapping[str, Any],
    modules: Mapping[str, Any],
    torch: Any,
    *,
    arm: str,
    pass_index: int,
) -> dict[str, Any]:
    scoring = modules["continuation_scoring"]
    architectures = modules["mesh_architectures"]
    mesh_adapter = modules["mesh_adapter"]
    train_core = modules["train_core"]
    objective_switch = modules["objective_switch"]
    prefix = list(rendered["prefix_ids"])
    continuation = list(rendered["continuation_ids"])
    targets = list(rendered["target_ids"])
    if (
        not prefix
        or len(continuation) != 65
        or continuation[1:] != targets
        or len(targets) != 64
    ):
        raise TrainingPhaseError("64-token continuation contract changed")
    if (
        getattr(source, "ndim", None) != 3
        or not source.is_floating_point()
        or source.requires_grad
        or not bool(torch.isfinite(source).all())
    ):
        raise TrainingPhaseError("source must remain frozen and finite")
    parameters = list(adapter.parameters())
    model_parameters = list(runtime.model.parameters())
    if (
        not parameters
        or not adapter.training
        or any(not parameter.requires_grad for parameter in parameters)
    ):
        raise TrainingPhaseError("adapter must remain trainable")
    if (
        not model_parameters
        or runtime.model.training
        or any(parameter.requires_grad for parameter in model_parameters)
        or any(
            not bool(torch.isfinite(parameter).all()) for parameter in model_parameters
        )
    ):
        raise TrainingPhaseError("recipient must remain frozen")
    runtime.model.zero_grad(set_to_none=True)
    source_before_version = int(source._version)
    _set_forward(runtime, f"cache_supervision_{arm}_teacher", len(prefix))
    try:
        with torch.no_grad():
            teacher = runtime.model(
                input_ids=runtime.ids(prefix + continuation[:-1]),
                use_cache=True,
                logits_to_keep=64,
            )
    finally:
        _clear_forward(runtime)
    teacher_trace = list(runtime.trace)
    teacher_proof = scoring.validate_execution(
        teacher_trace,
        len(prefix),
        continuation,
        execution_kind="native_full",
        prefix_ids=prefix,
        model_id=runtime.alias,
        purpose=f"cache_supervision_{arm}_teacher",
    )
    teacher_logits = teacher.logits[:, -64:].detach().float()
    teacher_content_full = architectures.cache_to_content(
        teacher.past_key_values, runtime.model
    )
    teacher_content = teacher_content_full[:, : len(prefix), :].detach().float().clone()
    del teacher, teacher_content_full
    if (
        tuple(teacher_logits.shape[:2]) != (1, 64)
        or not bool(torch.isfinite(teacher_logits).all())
        or not bool(torch.isfinite(teacher_content).all())
        or teacher_content.requires_grad
    ):
        raise TrainingPhaseError("native teacher logits or prefix content changed")
    predicted = mesh_adapter.map_content(adapter, source, plan)
    if not predicted.requires_grad or not bool(torch.isfinite(predicted).all()):
        raise TrainingPhaseError("adapter mapping is not graph-connected and finite")
    if tuple(predicted.shape) != tuple(teacher_content.shape):
        raise TrainingPhaseError("mapped and native prefix cache geometry differs")
    mse = train_core._normalized_cache_mse(
        predicted, teacher_content, adapter.y_scale, torch
    )
    mapped_cache = architectures.content_to_cache(predicted, runtime.model)
    cache_tensors: list[Any] = []
    for pair in architectures.cache_pairs(mapped_cache):
        for tensor in pair:
            if id(tensor) not in {id(item) for item in cache_tensors}:
                cache_tensors.append(tensor)
    if not cache_tensors or any(
        not tensor.requires_grad or tensor.grad_fn is None for tensor in cache_tensors
    ):
        raise TrainingPhaseError("mapped cache is not connected to adapter gradients")
    for tensor in cache_tensors:
        tensor.retain_grad()
    cache_versions = [int(tensor._version) for tensor in cache_tensors]
    _set_forward(runtime, f"cache_supervision_{arm}_mapped", 0)
    try:
        mapped = runtime.model(
            input_ids=runtime.ids(continuation[:-1]),
            past_key_values=mapped_cache,
            use_cache=False,
            logits_to_keep=64,
        )
    finally:
        _clear_forward(runtime)
    mapped_trace = list(runtime.trace)
    mapped_proof = scoring.validate_execution(
        mapped_trace,
        len(prefix),
        continuation,
        execution_kind="cached_suffix",
        model_id=runtime.alias,
        purpose=f"cache_supervision_{arm}_mapped",
    )
    if [int(tensor._version) for tensor in cache_tensors] != cache_versions:
        raise TrainingPhaseError("recipient mutated the graph-connected input cache")
    logits = mapped.logits[:, -64:].float()
    labels = runtime.ids(targets)
    if (
        tuple(logits.shape) != tuple(teacher_logits.shape)
        or not logits.requires_grad
        or not bool(torch.isfinite(logits).all())
    ):
        raise TrainingPhaseError("mapped logits are not finite and graph-connected")
    ce = torch.nn.functional.cross_entropy(
        logits.reshape(-1, logits.shape[-1]), labels.reshape(-1)
    )
    kl = (
        torch.nn.functional.kl_div(
            logits.log_softmax(-1), teacher_logits.softmax(-1), reduction="batchmean"
        )
        / 64
    )
    loss = objective_switch.combine(arm, ce, kl, mse)
    specification = objective_switch.specification(arm)
    cache_contribution = (0.02 if arm == TREATMENT else 0.0) * mse
    expected_loss = 0.0 * ce + 1.0 * kl + cache_contribution
    if (
        not loss.requires_grad
        or not bool(torch.isfinite(loss))
        or not bool(torch.isfinite(cache_contribution))
        or not torch.equal(
            loss.detach().reshape(1).view(torch.uint8),
            expected_loss.detach().reshape(1).view(torch.uint8),
        )
    ):
        raise TrainingPhaseError("fixed objective arithmetic changed")
    loss.backward()
    cache_gradient_square = 0.0
    cache_gradient_tensors = 0
    for tensor in cache_tensors:
        gradient = tensor.grad
        if gradient is None or not bool(torch.isfinite(gradient).all()):
            raise TrainingPhaseError("mapped cache did not receive finite gradients")
        cache_gradient_square += float(gradient.detach().float().square().sum().item())
        cache_gradient_tensors += 1
    cache_gradient_norm = math.sqrt(cache_gradient_square)
    if not math.isfinite(cache_gradient_norm) or cache_gradient_norm <= 0:
        raise TrainingPhaseError("mapped cache gradient norm must be positive")
    if (
        source.grad is not None
        or int(source._version) != source_before_version
        or any(parameter.grad is not None for parameter in model_parameters)
    ):
        raise TrainingPhaseError("frozen source or recipient changed during backward")
    gradients = training_gradient_proof(
        adapter, torch, arm=arm, first_update=(pass_index == 1)
    )
    return {
        "objective": specification,
        "ce": _float(ce.detach().cpu().item(), label="CE"),
        "kl_native_to_mapped": _float(kl.detach().cpu().item(), label="KL"),
        "normalized_prefix_cache_mse": _float(
            mse.detach().cpu().item(), label="normalized MSE"
        ),
        "loss": _float(loss.detach().cpu().item(), label="loss"),
        "cache_supervision_contribution": _float(
            cache_contribution.detach().cpu().item(), label="cache contribution"
        ),
        "objective_arithmetic_raw_equal": True,
        "gradients": gradients,
        "input_cache_gradient_norm": cache_gradient_norm,
        "input_cache_gradient_tensors": cache_gradient_tensors,
        "teacher_forward_calls": 1,
        "teacher_forward_trace": teacher_trace,
        "teacher_full_prefix_proof": teacher_proof,
        "mapped_forward_calls": 1,
        "mapped_forward_trace": mapped_trace,
        "mapped_suffix_only_proof": mapped_proof,
        "source_mappings": 1,
        "scored_tokens": 64,
        "target_ids_sha256": canonical(targets),
        "source_frozen": True,
        "recipient_frozen": True,
        "_keepalive": {
            "teacher_content": teacher_content,
            "teacher_logits": teacher_logits,
            "predicted": predicted,
            "mapped_cache": mapped_cache,
            "cache_tensors": cache_tensors,
            "mapped_output": mapped,
            "mapped_logits": logits,
            "labels": labels,
            "ce": ce,
            "kl": kl,
            "mse": mse,
            "loss": loss,
        },
    }


def execute(config_path: Path, claimed: str, output: Path) -> dict[str, Any]:
    config = json.loads(config_path.read_text())
    inputs = validate_config(config, config_path, claimed)
    validate_output_path(config, output)
    prepare_output(output)
    run = output
    write(
        run / "RUN.json",
        {
            "schema": "qwen-granite-cache-supervision-paired-training-run/v1",
            "pid": os.getpid(),
            "started_unix": time.time(),
            "config_sha256": claimed,
            "worker_id": "gh200",
            "arm_order": list(ARMS),
        },
    )
    mods = load_helpers(config)
    admission = resources(config, admission=True)
    write(
        run / "admission.json",
        {
            "schema": "qwen-granite-cache-supervision-paired-training-admission/v1",
            **admission,
        },
    )
    if (
        os.environ.get("CUDA_VISIBLE_DEVICES") != config["cuda"]["gpu_uuid"]
        or os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8"
    ):
        raise TrainingPhaseError("CUDA environment controls changed")
    import torch
    import transformers

    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.cuda.set_device(0)
    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(
        config["cuda"]["allocator_limit_bytes"] / total, 0
    )
    write(
        run / "runtime-controls.json",
        {
            "schema": "qwen-granite-cache-supervision-paired-training-runtime-controls/v1",
            "seed": SEED,
            "arm_order": list(ARMS),
            "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"],
            "cublas_workspace_config": os.environ["CUBLAS_WORKSPACE_CONFIG"],
            "deterministic_algorithms": True,
            "matmul_allow_tf32": False,
            "cudnn_allow_tf32": False,
            "allocator_limit_bytes": config["cuda"]["allocator_limit_bytes"],
            **FLAGS,
        },
    )
    resources_path = run / "resources.jsonl"
    source_rows = {
        str(row["case_id"]): row for row in inputs["source_manifest"]["records"]
    }
    arm_results = {}
    endpoints = []
    cleanups = {}
    primary = None
    overall_started = time.perf_counter()
    for arm in ARMS:
        runtime = adapter = optimizer = None
        source_payload = source = plan = measured = keepalive = pre_clip = None
        arm_dir = run / arm
        arm_dir.mkdir()
        try:
            torch.manual_seed(SEED)
            torch.cuda.manual_seed_all(SEED)
            roster = mods["roster_runtime"]
            frozen_manifest = json.loads(check(config["manifest"]).read_text())
            runtime = mods["selected_layer_training"].build_bf16_runtime(
                frozen_manifest["models"]["granite"],
                torch=torch,
                transformers=transformers,
                rendering=mods["mesh_rendering"],
                roster=roster,
            )
            roster._validate_execution_domain(torch, runtime.model)
            if (
                runtime.identity != TARGET_IDENTITY
                or runtime.model_artifacts_sha256 != TARGET_ARTIFACT
            ):
                raise TrainingPhaseError("Granite runtime identity changed")
            model_before = mods["fit_probe"]._manifest(torch, roster, runtime.model)
            if model_before != inputs["accepted_target_model_manifest"]:
                raise TrainingPhaseError("accepted Granite parameter manifest changed")
            write(arm_dir / "model-before.json", model_before)
            append(
                resources_path,
                resource_row(config, torch, f"{arm}-target-model-loaded"),
            )
            adapter = (
                mods["mesh_adapter"]
                .PositionAwareAdapter(**DIMENSIONS)
                .to(device="cpu", dtype=torch.float32)
            )
            starting_path = stat_check(config["starting_checkpoint"])
            starting_before = verify_stat_identity(
                starting_path, inputs["starting_accepted_stat"]
            )
            seeded_path = stat_check(config["seeded_control_checkpoint"])
            seeded_before = verify_stat_identity(
                seeded_path, inputs["seeded_accepted_stat"]
            )
            checkpoint, starting_before = load_verified_torch(
                starting_path,
                inputs["starting_accepted_stat"],
                torch,
                "fresh 2496 endpoint",
            )
            if (
                checkpoint.get("schema")
                != "qwen-granite-matched-fresh-coverage-training-checkpoint/v1"
                or checkpoint.get("label") != "fresh_coverage_endpoint_02496"
                or checkpoint.get("step") != PRIOR_UPDATES
            ):
                raise TrainingPhaseError(
                    "accepted fresh endpoint checkpoint payload changed"
                )
            adapter.load_state_dict(checkpoint["state_dict"], strict=True)
            checkpoint = None
            adapter.to("cuda:0", dtype=torch.float32).train()
            parameters = sum(value.numel() for value in adapter.parameters())
            if parameters != BASE_PARAMETERS:
                raise TrainingPhaseError("arm parameter inventory changed")
            optimizer = mods["train_core"].build_optimizer(adapter, torch)
            if optimizer.state:
                raise TrainingPhaseError("fresh AdamW did not start empty")
            updates_path = arm_dir / "updates.jsonl"
            arm_started = time.perf_counter()
            first_optimizer = None
            for schedule_row in inputs["schedule"]:
                if (
                    time.perf_counter() - overall_started
                    > config["inner_timeout_seconds"]
                ):
                    raise TimeoutError("paired training inner deadline exceeded")
                case_id = schedule_row["case_id"]
                try:
                    case = inputs["indexed"][case_id]
                    source_payload = load_source(source_rows[case_id], torch)
                    rendered = mods["fit_probe"]._render(
                        runtime, case, mods["mesh_rendering"]
                    )
                    source = source_payload["source"].to("cuda:0")
                    plan = mods["mesh_rendering"].alignment_plan(
                        source_payload["source_geometry"],
                        rendered["geometry"],
                        device="cuda:0",
                    )
                    optimizer.zero_grad(set_to_none=True)
                    measured = forward_backward(
                        runtime,
                        adapter,
                        source,
                        plan,
                        rendered,
                        mods,
                        torch,
                        arm=arm,
                        pass_index=1 if schedule_row["step"] == 1 else 2,
                    )
                    keepalive = measured.pop("_keepalive")
                    pre_clip = torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0)
                    if not bool(torch.isfinite(pre_clip)):
                        raise TrainingPhaseError("gradient clipping norm is nonfinite")
                    pre_clip_value = float(pre_clip.detach().cpu().item())
                    measured.update(
                        {
                            "arm": arm,
                            "pre_clip_grad_norm": pre_clip_value,
                            "clip_norm": 1.0,
                            "clip_scale": min(1.0, 1.0 / (pre_clip_value + 1e-6)),
                            "clip_applied": pre_clip_value > 1.0,
                            "optimizer_updates": 1,
                        }
                    )
                    optimizer.step()
                    keepalive = pre_clip = None
                    source_record = source_rows[case_id]
                    verify_stat_identity(
                        Path(str(source_record["file"]["path"])),
                        source_record["stat_identity"],
                    )
                    append(
                        resources_path,
                        resource_row(
                            config, torch, f"{arm}-update-{schedule_row['step']}"
                        ),
                    )
                    append(updates_path, training_update_row(schedule_row, measured))
                    if schedule_row["step"] == 1:
                        first_optimizer = write(
                            arm_dir / "optimizer-state-after-first-update.json",
                            optimizer_state_proof(optimizer, adapter, torch, 1),
                        )
                finally:
                    source_payload = source = plan = measured = keepalive = pre_clip = (
                        None
                    )
                    gc.collect()
                    torch.cuda.synchronize()
                    torch.cuda.empty_cache()
                    torch.cuda.synchronize()
            final_optimizer = write(
                arm_dir / "optimizer-state-final.json",
                optimizer_state_proof(optimizer, adapter, torch, UPDATES),
            )
            optimizer.zero_grad(set_to_none=True)
            optimizer = None
            adapter.eval().requires_grad_(False)
            endpoint = save_endpoint(adapter, arm_dir, arm, config, roster, torch)
            endpoint_metadata = binding(arm_dir / f"adapter-endpoint-{arm}-03456.json")
            endpoint_change = write(
                arm_dir / "endpoint-change-proof.json",
                endpoint_change_proof(
                    inputs["starting_manifest"], endpoint["adapter_manifest"], arm
                ),
            )
            starting_after = verify_stat_identity(
                starting_path, inputs["starting_accepted_stat"]
            )
            if starting_after != starting_before:
                raise TrainingPhaseError("starting endpoint changed during arm")
            seeded_after = verify_stat_identity(
                seeded_path, inputs["seeded_accepted_stat"]
            )
            if seeded_after != seeded_before:
                raise TrainingPhaseError("seeded control changed during arm")
            historical_identity = write(
                arm_dir / "historical-checkpoint-identities.json",
                {
                    "schema": "qwen-granite-cache-supervision-paired-historical-identities/v1",
                    "arm": arm,
                    "starting": {"before": starting_before, "after": starting_after},
                    "seeded": {"before": seeded_before, "after": seeded_after},
                    "historical_tensor_files_hashed": 0,
                    **FLAGS,
                },
            )
            summary = write(
                arm_dir / "summary.json",
                {
                    "schema": "qwen-granite-cache-supervision-paired-training-arm-summary/v1",
                    "arm": arm,
                    "updates": UPDATES,
                    "objective": arm,
                    "schedule_sha256": SCHEDULE_SHA256,
                    "prior_updates": PRIOR_UPDATES,
                    "cumulative_updates": CUMULATIVE_UPDATES,
                    "fresh_optimizer": True,
                    "optimizer_state_resumed": False,
                    "training_seconds": time.perf_counter() - arm_started,
                    **FLAGS,
                },
            )
            frozen = write(
                arm_dir / "ENDPOINT-FROZEN.json",
                {
                    "schema": "qwen-granite-cache-supervision-paired-training-endpoint-frozen/v1",
                    "arm": arm,
                    "endpoint": endpoint_metadata,
                    "summary": summary,
                    "endpoint_change_proof": endpoint_change,
                    "final_optimizer_state": final_optimizer,
                    "updates": UPDATES,
                    "cumulative_updates": CUMULATIVE_UPDATES,
                    "evaluation_observed": False,
                    **FLAGS,
                },
            )
            model_after = mods["fit_probe"]._manifest(torch, roster, runtime.model)
            write(arm_dir / "model-after.json", model_after)
            if model_after != model_before:
                raise TrainingPhaseError("Granite model changed during paired training")
            adapter = None
            gc.collect()
            cleanup = mods["fit_probe"]._cleanup(
                torch, roster, runtime, arm_dir / "cleanup.json"
            )
            runtime = None
            if cleanup.get("strict_zero") is not True:
                raise TrainingPhaseError("arm cleanup was not strict zero")
            cleanups[arm] = binding(arm_dir / "cleanup.json")
            endpoints.append(endpoint_metadata)
            arm_results[arm] = {
                "summary": summary,
                "endpoint": endpoint_metadata,
                "endpoint_frozen": frozen,
                "endpoint_change_proof": endpoint_change,
                "optimizer_state_after_first_update": first_optimizer,
                "optimizer_state_final": final_optimizer,
                "historical_checkpoint_identities": historical_identity,
            }
        except BaseException as error:
            primary = error
            raise
        finally:
            source_payload = source = plan = measured = keepalive = pre_clip = (
                optimizer
            ) = None
            del keepalive
            if adapter is not None:
                try:
                    adapter.to("cpu")
                except BaseException:
                    pass
            adapter = None
            gc.collect()
            if runtime is not None:
                try:
                    mods["fit_probe"]._cleanup(
                        torch,
                        mods["roster_runtime"],
                        runtime,
                        arm_dir / "cleanup-error-state.json",
                    )
                except BaseException as cleanup_error:
                    try:
                        write(
                            arm_dir / "cleanup-error.json",
                            {
                                "error_type": type(cleanup_error).__name__,
                                "error_message": str(cleanup_error),
                                "primary_error": type(primary).__name__
                                if primary
                                else None,
                                **FLAGS,
                            },
                        )
                    except BaseException:
                        pass
    append(resources_path, resource_row(config, torch, "completed"))
    tensor_inventory = write(
        run / "tensor-inventory.json",
        {
            "schema": "qwen-granite-cache-supervision-paired-training-tensor-inventory/v1",
            "records": endpoints,
            "new_tensor_files": 2,
            "historical_tensor_files_hashed": 0,
            **FLAGS,
        },
    )
    result = {
        "schema": RESULT_SCHEMA,
        "config_sha256": claimed,
        "arm_order": list(ARMS),
        "arms": arm_results,
        "endpoints": endpoints,
        "cleanups": cleanups,
        "updates_per_arm": UPDATES,
        "optimizer_steps": 2 * UPDATES,
        "prior_updates": PRIOR_UPDATES,
        "cumulative_updates": CUMULATIVE_UPDATES,
        "fresh_optimizer_each_arm": True,
        "optimizer_state_resumed": False,
        "strict_zero_cleanups": 2,
        "training_performed": True,
        "dev_source_values_loaded": False,
        "dev_evaluation_performed": False,
        "historical_tensor_files_hashed": 0,
        "new_endpoint_files_hashed": 2,
        "tensor_inventory": tensor_inventory,
        "resources": binding(resources_path),
        "proposal": dict(config["proposal"]),
        "runtime_serialization_amendment": dict(
            config["runtime_serialization_amendment"]
        ),
        "runtime_serialization_review": dict(config["runtime_serialization_review"]),
        "feasibility_acceptance": dict(config["feasibility_acceptance"]),
        "cache_capture_acceptance": dict(config["cache_capture_acceptance"]),
        "prior_training_acceptance": dict(config["prior_training_acceptance"]),
        "data": dict(config["data"]),
        "training_source_manifest": dict(config["training_source_manifest"]),
        **FLAGS,
    }
    result_binding = write(run / "result.json", result)
    write(
        run / "WORK-COMPLETE.json",
        {
            "schema": "qwen-granite-cache-supervision-paired-training-work-complete/v1",
            "pid": os.getpid(),
            "completed_unix": time.time(),
            "config_sha256": claimed,
            "result": result_binding,
            **FLAGS,
        },
    )
    return result


def validate_only(config_path: Path, claimed: str) -> dict[str, Any]:
    config = json.loads(config_path.read_text())
    inputs = validate_config(config, config_path, claimed)
    for record in inputs["source_manifest"]["records"]:
        file_record = record["file"]
        path = Path(str(file_record["path"]))
        if (
            record["stat_identity"].get("bytes") != file_record["bytes"]
            or verify_stat_identity(path, record["stat_identity"])
            != record["stat_identity"]
        ):
            raise TrainingPhaseError("TRAIN source stat identity changed")
    imported = sorted(load_helpers(config))
    import torch

    if torch.cuda.is_initialized():
        raise TrainingPhaseError("CPU validation initialized CUDA")
    return {
        "schema": "qwen-granite-cache-supervision-paired-training-cpu-validation/v1",
        "config_sha256": claimed,
        "cpu_validation_passed": True,
        "imported_helpers": sorted(imported),
        "torch_imported": True,
        "cuda_initialized": False,
        "training_cases_verified": UPDATES,
        "dev_cases_verified_metadata_only": len(inputs["validation_ids"]),
        "dev_source_tensors_loaded": 0,
        **FLAGS,
    }


def install_signal_handlers() -> dict[signal.Signals, Any]:
    signals = (signal.SIGTERM, signal.SIGINT, signal.SIGHUP, signal.SIGALRM)
    previous = {item: signal.getsignal(item) for item in signals}

    def stop(signum: int, _frame: Any) -> None:
        raise TrainingPhaseError(f"received signal {signum}")

    for item in signals:
        signal.signal(item, stop)
    return previous


def restore_signal_handlers(previous: Mapping[signal.Signals, Any]) -> None:
    signal.setitimer(signal.ITIMER_REAL, 0)
    for item, handler in previous.items():
        signal.signal(item, handler)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--config-sha256", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    if args.validate_only:
        print(
            json.dumps(validate_only(args.config, args.config_sha256), sort_keys=True)
        )
        return
    previous = install_signal_handlers()
    try:
        execute(args.config, args.config_sha256, args.output)
    except BaseException as error:
        target = args.output / "FAILED.json"
        if args.output.is_dir() and not target.exists():
            try:
                write(
                    target,
                    {
                        "schema": "qwen-granite-cache-supervision-paired-training-failed/v1",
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
        restore_signal_handlers(previous)


if __name__ == "__main__":
    main()
