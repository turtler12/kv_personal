"""Fixed repeat-pass Qwen-to-Granite training phase."""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import signal
import shutil
import subprocess
import sys
import time
import traceback
from typing import Any, Mapping, Sequence


CONFIG_SCHEMA = "qwen-granite-repeat-pass-training-config/v1"
RESULT_SCHEMA = "qwen-granite-repeat-pass-training-result/v1"
UPDATES = 960
PRIOR_UPDATES = 1536
CUMULATIVE_UPDATES = 2496
SCHEDULE_SHA256 = "d015c4ba5e8a7ba66032ac9854c384211aebdf4f15640afefdbcac63508fd7a5"
TIMEOUT = 3600
INNER_TIMEOUT = 3480
SEED = 2026100222
DIMENSIONS = {
    "source_layers": 36,
    "source_width": 2048,
    "target_layers": 40,
    "target_width": 2048,
    "rank": 256,
    "residual_rank": 64,
}
PARAMETERS = 69_079_040
SOURCE_IDENTITY = "Qwen/Qwen3-4B-Instruct-2507@cdbee75f17c01a7cc42f958dc650907174af0554"
SOURCE_ARTIFACT = "52d0a66a307d90bb89140cf33f967debafade77164c925e0b3bf69ddc8f9d553"
TARGET_IDENTITY = "ibm-granite/granite-3.3-8b-instruct@51dd4bc2ade4059a6bd87649d68aa11e4fb2529b"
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
}
HELPER_IMPORT_ORDER = (
    "resource_guard", "roster_runtime", "mesh_architectures", "mesh_rendering",
    "continuation_scoring", "mesh_adapter", "transfer_runtime",
    "selected_layer_training", "objective_switch", "train_core", "fit_probe",
)
TOP_KEYS = {
    "schema", "worker_id", "seed", "helpers", "data", "data_readiness",
    "capture_acceptance", "capture_result", "capture_physical_closure",
    "source_manifest", "training_source_manifest", "quartile_clarification",
    "prior_training_acceptance", "prior_training_result", "prior_training_physical_closure",
    "starting_checkpoint",
    "starting_checkpoint_metadata", "starting_adapter_manifest",
    "seeded_control_checkpoint", "seeded_control_metadata",
    "seeded_control_manifest",
    "prospective_inputs", "fresh_dev_cases", "fresh_dev_acceptance",
    "accepted_target_model_manifest", "manifest", "plan", "plan_approval",
    "code", "cuda", "lock", "output_root", "timeout_seconds",
    "inner_timeout_seconds", "models", "dimensions", "training",
    "tensor_budget", "flags",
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
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def binding(path: Path) -> dict[str, Any]:
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": sha256(path)}


def check(value: Any) -> Path:
    if not isinstance(value, Mapping) or set(value) != {"path", "bytes", "sha256"}:
        raise TrainingPhaseError("file binding fields changed")
    path = Path(str(value["path"]))
    if (
        not path.is_absolute() or not path.is_file() or path.is_symlink()
        or path.stat().st_size != value["bytes"] or sha256(path) != value["sha256"]
    ):
        raise TrainingPhaseError(f"bound input changed: {path}")
    return path


def stat_check(value: Any) -> Path:
    if not isinstance(value, Mapping) or set(value) != {"path", "bytes", "sha256"}:
        raise TrainingPhaseError("file binding fields changed")
    path = Path(str(value["path"]))
    if not path.is_absolute() or not path.is_file() or path.is_symlink() or path.stat().st_size != value["bytes"]:
        raise TrainingPhaseError(f"bound file identity changed: {path}")
    return path


def stat_identity(path: Path) -> dict[str, Any]:
    observed = path.stat()
    return {
        "path": str(path), "bytes": observed.st_size, "device": observed.st_dev,
        "inode": observed.st_ino, "mtime_ns": observed.st_mtime_ns,
    }


def verify_stat_identity(path: Path, accepted: Mapping[str, Any]) -> dict[str, Any]:
    observed = stat_identity(path)
    if observed != accepted:
        raise TrainingPhaseError("starting endpoint physical identity changed")
    return observed


def same_content_binding(left: Any, right: Any) -> bool:
    return (
        isinstance(left, Mapping) and isinstance(right, Mapping)
        and left.get("bytes") == right.get("bytes")
        and left.get("sha256") == right.get("sha256")
    )


def validate_quartile_clarification(
    quartile: Mapping[str, Any], data: Mapping[str, Any]
) -> None:
    labels = ("q1", "q2", "q3", "q4")
    buckets = ("approximately-256", "approximately-512")
    expected = {
        "training": {bucket: {label: 120 for label in labels} for bucket in buckets},
        "validation": {bucket: {label: 8 for label in labels} for bucket in buckets},
    }
    if (
        quartile.get("schema")
        != "qwen-granite-coverage-960-quartile-clarification/v1"
        or quartile.get("training_order_sha256") != data.get("training_order_sha256")
        or quartile.get("selected_counts") != expected
        or quartile.get("selection_reperformed") is not False
        or quartile.get("cohort_changed") is not False
        or any(quartile.get(key) is not value for key, value in FLAGS.items())
    ):
        raise TrainingPhaseError("quartile clarification changed")


def write(path: Path, value: Any) -> dict[str, Any]:
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    return binding(path)


def append(path: Path, value: Any) -> None:
    with path.open("a") as stream:
        stream.write(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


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
    for parent in reversed(list(dict.fromkeys(str(path.parent) for path in paths.values()))):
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


def validate_fresh_dev(
    candidate: Mapping[str, Any], acceptance: Mapping[str, Any], candidate_binding: Mapping[str, Any]
) -> list[str]:
    rows = candidate.get("cases")
    case_ids = candidate.get("case_ids")
    if (
        candidate.get("schema") != "qwen-granite-repeat-pass-fresh-dev-preparation/v1"
        or not isinstance(rows, list) or len(rows) != 64
        or not isinstance(case_ids, list) or len(case_ids) != 64
        or case_ids != [str(row.get("id", row.get("case_id"))) for row in rows]
        or candidate.get("case_ids_sha256") != canonical(case_ids)
        or acceptance.get("schema")
        != "qwen-granite-repeat-pass-fresh-dev-independent-acceptance/v1"
        or acceptance.get("verdict") != "ACCEPT_FROZEN_FRESH_DEV_COHORT"
        or acceptance.get("approved") is not True
        or not same_content_binding(acceptance.get("candidate"), candidate_binding)
        or acceptance.get("cases") != 64
        or acceptance.get("ordered_case_ids_sha256") != canonical(case_ids)
        or acceptance.get("final_dev_frozen") is not True
        or not false_flags(acceptance)
    ):
        raise TrainingPhaseError("fresh DEV prerequisite changed")
    articles = [str(row.get("article_sha256")) for row in rows]
    buckets = [str(row.get("prefix_bucket")) for row in rows]
    quartiles = [str(row.get("granite_prefix_quantile_stratum")) for row in rows]
    if (
        len(set(case_ids)) != 64 or len(set(articles)) != 64 or "None" in articles
        or any(row.get("study_split") != "candidate_validation" for row in rows)
        or {bucket: buckets.count(bucket) for bucket in set(buckets)}
        != {"approximately-256": 32, "approximately-512": 32}
        or any(
            sum(b == bucket and q == quartile for b, q in zip(buckets, quartiles, strict=True)) != 8
            for bucket in ("approximately-256", "approximately-512")
            for quartile in ("q1", "q2", "q3", "q4")
        )
    ):
        raise TrainingPhaseError("fresh DEV cohort structure changed")
    return case_ids


def validate_training_source_manifest(
    operative: Mapping[str, Any],
    source_manifest: Mapping[str, Any],
    source_manifest_binding: Mapping[str, Any],
    train_ids: Sequence[str],
    validation_ids: Sequence[str],
) -> list[Mapping[str, Any]]:
    operative_keys = {
        "schema", "source_manifest", "records", "case_ids", "cases",
        "dev_case_ids_excluded", "dev_paths_excluded", "source_only", *FLAGS,
    }
    full_records = source_manifest.get("records")
    if not isinstance(full_records, list) or len(full_records) != 1024:
        raise TrainingPhaseError("full source manifest changed")
    full_by_id = {str(row.get("case_id")): row for row in full_records}
    validation_set = set(validation_ids)
    if (
        len(full_by_id) != 1024 or len(validation_set) != 64
        or not set(train_ids).isdisjoint(validation_set)
    ):
        raise TrainingPhaseError("source manifest case identity changed")
    try:
        expected_records = [full_by_id[case_id] for case_id in train_ids]
    except KeyError as error:
        raise TrainingPhaseError("TRAIN source record is missing") from error
    dev_records = [full_by_id[case_id] for case_id in validation_ids if case_id in full_by_id]
    if len(dev_records) != 64:
        raise TrainingPhaseError("DEV source records are incomplete")
    dev_paths = {row["file"]["path"] for row in dev_records}
    observed_records = operative.get("records")
    operative_paths = {
        row.get("file", {}).get("path")
        for row in observed_records
    } if isinstance(observed_records, list) else set()
    if (
        set(operative) != operative_keys
        or operative.get("schema") != "qwen-granite-coverage-960-training-source-manifest/v1"
        or not same_content_binding(operative.get("source_manifest"), source_manifest_binding)
        or observed_records != expected_records
        or operative.get("case_ids") != list(train_ids)
        or operative.get("cases") != UPDATES
        or operative.get("dev_case_ids_excluded") != list(validation_ids)
        or operative.get("dev_paths_excluded") != [row["file"]["path"] for row in dev_records]
        or operative.get("source_only") is not True
        or operative_paths & dev_paths
        or any(row.get("study_split") != "training" for row in expected_records)
        or any(operative.get(key) is not expected for key, expected in FLAGS.items())
    ):
        raise TrainingPhaseError("operative TRAIN source manifest changed")
    return expected_records


def validate_config(config: Mapping[str, Any], path: Path, claimed: str) -> dict[str, Any]:
    if set(config) != TOP_KEYS or config.get("schema") != CONFIG_SCHEMA or sha256(path) != claimed:
        raise TrainingPhaseError("config contract or SHA changed")
    expected_training = {
        "updates": UPDATES, "epochs": 1, "cases": UPDATES,
        "objective": "pure_kl", "scored_tokens": 64,
        "prior_updates": PRIOR_UPDATES, "added_updates": UPDATES,
        "cumulative_updates": CUMULATIVE_UPDATES, "optimizer_steps": UPDATES,
        "fresh_optimizer": True, "optimizer_state_resumed": False,
    }
    if (
        config.get("worker_id") != "gh200" or config.get("seed") != SEED
        or config.get("timeout_seconds") != TIMEOUT
        or config.get("inner_timeout_seconds") != INNER_TIMEOUT
        or config.get("dimensions") != DIMENSIONS or config.get("flags") != FLAGS
        or config.get("training") != expected_training
    ):
        raise TrainingPhaseError("fixed repeat-pass training contract changed")
    if set(config.get("helpers", {})) != HELPERS or set(config.get("code", {})) != {"driver", "launcher", "collector"}:
        raise TrainingPhaseError("helper/code inventory changed")
    hashed = (
        *config["helpers"].values(), *config["code"].values(), config["data"],
        config["data_readiness"], config["capture_acceptance"],
        config["capture_result"], config["capture_physical_closure"],
        config["source_manifest"], config["training_source_manifest"],
        config["prior_training_acceptance"], config["prior_training_result"],
        config["prior_training_physical_closure"], config["quartile_clarification"],
        config["starting_checkpoint_metadata"], config["starting_adapter_manifest"],
        config["seeded_control_metadata"], config["seeded_control_manifest"],
        config["accepted_target_model_manifest"], config["manifest"], config["plan"],
        config["plan_approval"], config["prospective_inputs"],
        config["fresh_dev_cases"], config["fresh_dev_acceptance"],
    )
    for record in hashed:
        check(record)
    stat_check(config["starting_checkpoint"])
    stat_check(config["seeded_control_checkpoint"])
    if check(config["code"]["driver"]).resolve() != Path(__file__).resolve():
        raise TrainingPhaseError("active driver is not bound")
    if config.get("cuda") != {
        "device": "cuda:0", "gpu_uuid": "GPU-6921986c-762e-7cca-b03f-abc354e13109",
        "external_owner_baseline": [], "minimum_free_bytes": 50 << 30,
        "allocator_limit_bytes": 44 << 30, "process_ceiling_bytes": 43 << 30,
        "minimum_host_available_bytes": 64 << 30, "process_rss_ceiling_bytes": 64 << 30,
        "disk_reserve_bytes": 30 << 30,
    } or config.get("lock") != {
        "path": "/home/ubuntu/model-mesh-20260926/.counterfactual-cuda-fp32.lock",
        "device": 64769, "inode": 19190451,
    }:
        raise TrainingPhaseError("resource contract changed")
    if config.get("output_root") != "/home/ubuntu/model-mesh-20260926/qwen-granite-repeat-pass-v1/training-v1/attempt-v1":
        raise TrainingPhaseError("training output root changed")
    if config.get("models") != {
        "source": {"alias": "qwen3", "identity": SOURCE_IDENTITY,
                   "artifact_manifest_sha256": SOURCE_ARTIFACT,
                   "load_dtype": "float16", "execution_dtype": "float32"},
        "target": {"alias": "granite", "identity": TARGET_IDENTITY,
                   "artifact_manifest_sha256": TARGET_ARTIFACT,
                   "load_dtype": "bfloat16", "execution_dtype": "float32"},
    } or config.get("tensor_budget") != {
        "endpoint_bytes_maximum": 1 << 30,
        "endpoint_serialized_bytes_maximum": 308_207_968,
        "minimum_free_bytes": 32_520_462_688,
        "disk_reserve_bytes": 30 << 30,
    }:
        raise TrainingPhaseError("model or tensor budget changed")

    data = json.loads(check(config["data"]).read_text())
    readiness = json.loads(check(config["data_readiness"]).read_text())
    training_cases, validation_cases, order = (
        data.get("training_cases"), data.get("validation_cases"), data.get("training_order")
    )
    if (
        data.get("schema") != "qwen-granite-coverage-960-cases/v1"
        or not isinstance(training_cases, list) or len(training_cases) != UPDATES
        or not isinstance(validation_cases, list) or len(validation_cases) != 64
        or not isinstance(order, list) or data.get("training_order_sha256") != canonical(order)
        or readiness.get("schema") != "qwen-granite-coverage-960-data-readiness/v1"
        or readiness.get("verdict") != "PASS_FROZEN_QWEN_GRANITE_COVERAGE_960_DATA"
        or readiness.get("cases_sha256") != canonical(data)
        or readiness.get("launch_approved") is not False
    ):
        raise TrainingPhaseError("coverage-960 data changed")
    rows = schedule(order)
    indexed = {str(row["id"]): row for row in training_cases}
    validation_ids = [str(row["id"]) for row in validation_cases]
    if (
        len(indexed) != UPDATES or {row["case_id"] for row in rows} != set(indexed)
        or set(indexed) & set(validation_ids)
        or any(row.get("study_split") != "training" for row in training_cases)
        or any(row.get("study_split") != "candidate_validation" for row in validation_cases)
    ):
        raise TrainingPhaseError("TRAIN-only schedule changed")

    prospective = json.loads(check(config["prospective_inputs"]).read_text())
    fixed_training = prospective.get("fixed_training")
    if (
        prospective.get("schema") != "qwen-granite-repeat-pass-prospective-inputs/v1"
        or prospective.get("state") != "PROSPECTIVE_PLAN_ONLY_EXECUTION_BLOCKED"
        or not isinstance(fixed_training, Mapping)
        or fixed_training.get("prior_updates") != PRIOR_UPDATES
        or fixed_training.get("added_updates") != UPDATES
        or fixed_training.get("cumulative_updates") != CUMULATIVE_UPDATES
        or fixed_training.get("schedule_sha256") != SCHEDULE_SHA256
        or fixed_training.get("objective") != "pure_kl"
        or fixed_training.get("optimizer") != {
            "name": "AdamW", "lr": 1e-5, "betas": [0.9, 0.999], "eps": 1e-6,
            "weight_decay": 0.01, "clip_norm": 1.0, "foreach": False,
        }
        or fixed_training.get("fresh_optimizer") is not True
        or fixed_training.get("optimizer_state_resumed") is not False
        or fixed_training.get("same_accepted_training_order") is not True
        or any(prospective.get(key) is not False for key in (
            "data_selected", "tensor_values_read", "model_forward_performed", "gpu_used", "network_used"
        ))
        or not false_flags(prospective)
        or not same_content_binding(prospective.get("starting_checkpoint"), config["starting_checkpoint"])
    ):
        raise TrainingPhaseError("repeat-pass prospective contract changed")
    fresh_dev = json.loads(check(config["fresh_dev_cases"]).read_text())
    fresh_dev_acceptance = json.loads(check(config["fresh_dev_acceptance"]).read_text())
    fresh_dev_ids = validate_fresh_dev(fresh_dev, fresh_dev_acceptance, config["fresh_dev_cases"])
    prior_articles = {
        str(row.get("article_sha256")) for row in [*training_cases, *validation_cases]
    }
    fresh_articles = {str(row.get("article_sha256")) for row in fresh_dev["cases"]}
    if set(fresh_dev_ids) & (set(indexed) | set(validation_ids)) or prior_articles & fresh_articles:
        raise TrainingPhaseError("fresh DEV overlaps accepted coverage data")

    capture = json.loads(check(config["capture_result"]).read_text())
    capture_acceptance = json.loads(check(config["capture_acceptance"]).read_text())
    capture_physical = json.loads(check(config["capture_physical_closure"]).read_text())
    source_manifest = json.loads(check(config["source_manifest"]).read_text())
    if (
        capture.get("schema") != "qwen-granite-coverage-960-source-capture-result/v1"
        or capture.get("training_cases") != 960 or capture.get("dev_cases") != 64
        or capture.get("combined_manifest", {}).get("sha256") != config["source_manifest"]["sha256"]
        or capture.get("dev_continuation_or_target_forward_performed") is not False
        or capture.get("recipient_forward_performed") is not False
        or source_manifest.get("schema") != "qwen-granite-coverage-960-source-combined-manifest/v1"
        or source_manifest.get("total_cases") != 1024
        or source_manifest.get("training_cases") != 960
        or source_manifest.get("dev_cases") != 64
        or len(source_manifest.get("records", [])) != 1024
        or capture_acceptance.get("schema") != "qwen-granite-coverage-960-source-capture-independent-acceptance/v1"
        or capture_acceptance.get("verdict") != "ACCEPT_VALID_SOURCE_CAPTURE_PHASE"
        or capture_acceptance.get("approved") is not True
        or capture_acceptance.get("config_sha256") != capture.get("config_sha256")
        or capture_acceptance.get("result", {}).get("sha256") != config["capture_result"]["sha256"]
        or capture_acceptance.get("physical_closure", {}).get("sha256") != config["capture_physical_closure"]["sha256"]
        or capture_physical.get("schema") != "qwen-granite-coverage-960-source-capture-physical-closure/v1"
        or capture_physical.get("verdict") != "PASS_SOURCE_CAPTURE_PHYSICAL_CLOSURE"
        or capture_physical.get("config", {}).get("sha256") != capture.get("config_sha256")
        or capture_physical.get("result", {}).get("sha256") != config["capture_result"]["sha256"]
        or capture_physical.get("new_tensor_files_rehashed") != 1024
        or capture_physical.get("historical_files_rehashed") != 0
        or capture_physical.get("strict_zero_cleanup") is not True
    ):
        raise TrainingPhaseError("accepted coverage capture lineage changed")

    operative = json.loads(check(config["training_source_manifest"]).read_text())
    train_ids = [row["case_id"] for row in rows]
    validate_training_source_manifest(
        operative, source_manifest, config["source_manifest"], train_ids, validation_ids
    )

    prior_training_acceptance = json.loads(check(config["prior_training_acceptance"]).read_text())
    prior_training_result = json.loads(check(config["prior_training_result"]).read_text())
    prior_physical = json.loads(check(config["prior_training_physical_closure"]).read_text())
    quartile = json.loads(check(config["quartile_clarification"]).read_text())
    metadata = json.loads(check(config["starting_checkpoint_metadata"]).read_text())
    starting_manifest = json.loads(check(config["starting_adapter_manifest"]).read_text())
    seeded_metadata = json.loads(check(config["seeded_control_metadata"]).read_text())
    seeded_manifest = json.loads(check(config["seeded_control_manifest"]).read_text())
    accepted_target = json.loads(check(config["accepted_target_model_manifest"]).read_text())
    accepted_starting_stat = prior_physical.get("endpoint_stat")
    accepted_seeded_stat = prior_physical.get("seeded_control_stat")
    if (
        prior_training_acceptance.get("schema")
        != "qwen-granite-coverage-960-training-independent-acceptance/v1"
        or prior_training_acceptance.get("verdict")
        != "ACCEPT_VALID_COVERAGE_960_TRAINING_PHASE"
        or prior_training_acceptance.get("approved") is not True
        or prior_training_acceptance.get("config_sha256") != prior_training_result.get("config_sha256")
        or not same_content_binding(prior_training_acceptance.get("result"), config["prior_training_result"])
        or not same_content_binding(prior_training_acceptance.get("physical_closure"), config["prior_training_physical_closure"])
        or prior_training_result.get("schema") != "qwen-granite-coverage-960-training-result/v1"
        or prior_training_result.get("training_performed") is not True
        or prior_training_result.get("dev_evaluation_performed") is not False
        or prior_training_result.get("cumulative_updates") != PRIOR_UPDATES
        or prior_physical.get("schema")
        != "qwen-granite-coverage-960-training-physical-closure/v1"
        or prior_physical.get("verdict")
        != "PASS_COVERAGE_960_TRAINING_PHYSICAL_CLOSURE"
        or prior_physical.get("result", {}).get("sha256")
        != config["prior_training_result"]["sha256"]
        or prior_physical.get("config", {}).get("sha256")
        != prior_training_result.get("config_sha256")
        or prior_physical.get("strict_zero_cleanup") is not True
        or prior_physical.get("new_endpoint_files_rehashed") != 1
        or prior_physical.get("historical_checkpoint_files_rehashed") != 0
        or prior_physical.get("endpoint") != config["starting_checkpoint"]
        or not isinstance(accepted_starting_stat, Mapping)
        or set(accepted_starting_stat) != {"path", "bytes", "device", "inode", "mtime_ns"}
        or accepted_starting_stat.get("path") != config["starting_checkpoint"]["path"]
        or accepted_starting_stat.get("bytes") != config["starting_checkpoint"]["bytes"]
        or not isinstance(accepted_seeded_stat, Mapping)
        or set(accepted_seeded_stat) != {"path", "bytes", "device", "inode", "mtime_ns"}
        or accepted_seeded_stat.get("path") != config["seeded_control_checkpoint"]["path"]
        or accepted_seeded_stat.get("bytes") != config["seeded_control_checkpoint"]["bytes"]
        or metadata.get("schema") != "qwen-granite-coverage-960-training-checkpoint/v1"
        or metadata.get("label") != "endpoint-01536" or metadata.get("step") != PRIOR_UPDATES
        or metadata.get("checkpoint") != config["starting_checkpoint"]
        or metadata.get("adapter_manifest") != starting_manifest
        or seeded_metadata.get("schema") != "qwen-granite-adapter-fit-checkpoint/v1"
        or seeded_metadata.get("label") != "seeded-untrained" or seeded_metadata.get("step") != 0
        or seeded_metadata.get("checkpoint") != config["seeded_control_checkpoint"]
        or seeded_metadata.get("adapter_manifest") != seeded_manifest
        or metadata.get("dimensions") != DIMENSIONS or seeded_metadata.get("dimensions") != DIMENSIONS
        or metadata.get("mapping") != "normalized_depth"
        or seeded_metadata.get("mapping") != "normalized_depth"
        or [metadata.get(key) for key in (
            "prior_updates", "added_updates", "cumulative_updates", "optimizer_steps"
        )] != [576, 960, PRIOR_UPDATES, 960]
        or metadata.get("fresh_optimizer") is not True
        or metadata.get("optimizer_state_resumed") is not False
        or metadata.get("objective") != "pure_kl"
        or metadata.get("seed") != SEED
        or not false_flags(metadata)
    ):
        raise TrainingPhaseError("accepted prior endpoint lineage changed")
    validate_quartile_clarification(quartile, data)
    if config["starting_checkpoint"].get("sha256") != "c93b2718ce7fe98ff2cfaaccff768fb31ab316e6dd058bd376b1e128f6c4e27f":
        raise TrainingPhaseError("accepted prior endpoint digest changed")
    if not same_content_binding(prior_training_result.get("model_before"), config["accepted_target_model_manifest"]):
        raise TrainingPhaseError("accepted target manifest binding changed")

    approval = json.loads(check(config["plan_approval"]).read_text())
    if (
        approval.get("schema") != "qwen-granite-repeat-pass-plan-review/v1"
        or approval.get("verdict") != "APPROVE_FIXED_REPEAT_PASS_PLAN"
        or approval.get("approved") is not True
        or approval.get("data_selected") is not False
        or approval.get("gpu_run_performed") is not False
        or approval.get("implementation_frozen") is not False
        or not same_content_binding(approval.get("plan"), config["plan"])
        or not same_content_binding(approval.get("prospective_inputs"), config["prospective_inputs"])
        or not false_flags(approval)
    ):
        raise TrainingPhaseError("repeat-pass plan approval changed")
    for label, record in (
        ("readiness", readiness), ("capture acceptance", capture_acceptance),
        ("capture result", capture), ("capture physical closure", capture_physical),
        ("prior training acceptance", prior_training_acceptance),
        ("prior training result", prior_training_result),
        ("prior training physical closure", prior_physical),
        ("quartile clarification", quartile), ("plan approval", approval),
        ("fresh DEV acceptance", fresh_dev_acceptance),
    ):
        if any(record.get(key) is not expected for key, expected in FLAGS.items()):
            raise TrainingPhaseError(f"{label} flags changed")
    return {
        "data": data, "schedule": rows, "indexed": indexed,
        "source_manifest": operative, "starting_manifest": starting_manifest,
        "starting_metadata": metadata,
        "starting_accepted_stat": accepted_starting_stat,
        "seeded_accepted_stat": accepted_seeded_stat,
        "seeded_manifest": seeded_manifest,
        "accepted_target_model_manifest": accepted_target,
        "prospective_inputs": prospective, "fresh_dev": fresh_dev,
        "fresh_dev_acceptance": fresh_dev_acceptance, "fresh_dev_ids": fresh_dev_ids,
    }

def load_source(record: Mapping[str, Any], torch: Any) -> Mapping[str, Any]:
    file_record = record.get("file")
    if not isinstance(file_record, Mapping):
        raise TrainingPhaseError("source capture file binding missing")
    path = Path(str(file_record.get("path")))
    stat_result = path.stat()
    observed_identity = {
        "path": str(path), "bytes": stat_result.st_size, "device": stat_result.st_dev,
        "inode": stat_result.st_ino, "mtime_ns": stat_result.st_mtime_ns,
    }
    if (
        not path.is_file() or path.is_symlink()
        or stat_result.st_size != file_record.get("bytes")
        or observed_identity != record.get("stat_identity")
    ):
        raise TrainingPhaseError("source capture physical identity changed")
    if (
        record.get("provenance") != "coverage_960_new_source_capture"
        or record.get("study_split") != "training"
    ):
        raise TrainingPhaseError("only frozen coverage-960 TRAIN captures may be loaded")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if stat_identity(path) != observed_identity:
        raise TrainingPhaseError("source capture identity changed during load")
    source = payload.get("source")
    if (
        payload.get("schema") != "qwen-granite-coverage-960-source-capture/v1"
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
        if tuple(item["exp_avg"].shape) != tuple(parameter.shape) or tuple(item["exp_avg_sq"].shape) != tuple(parameter.shape):
            raise TrainingPhaseError("AdamW state shape changed")
        if any(not bool(torch.isfinite(item[key]).all()) for key in ("step", "exp_avg", "exp_avg_sq")):
            raise TrainingPhaseError("AdamW state is nonfinite")
        step = float(item["step"].item())
        if step != expected_step:
            raise TrainingPhaseError("AdamW state step changed")
        rows.append({"name": next(name for name, value in adapter.named_parameters() if value is parameter),
                     "shape": list(parameter.shape), "step": step})
    return {
        "schema": "qwen-granite-coverage-960-optimizer-state/v1",
        "parameters": len(rows), "expected_step": expected_step, "rows": rows,
        "group": {"lr": 1e-5, "eps": 1e-6, "weight_decay": 0.01,
                  "foreach": False, "betas": [0.9, 0.999]},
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


def endpoint_change_proof(
    starting: Mapping[str, Any], endpoint: Mapping[str, Any]
) -> dict[str, Any]:
    def structure(row: Mapping[str, Any]) -> tuple[Any, ...]:
        return (
            row.get("name"), row.get("shape"), row.get("dtype"), row.get("count")
        )

    start_rows = starting.get("tensors")
    end_rows = endpoint.get("tensors")
    if (
        not isinstance(start_rows, list) or not isinstance(end_rows, list)
        or starting.get("tensor_count") != len(end_rows)
        or starting.get("tensor_count") != endpoint.get("tensor_count")
        or [structure(row) for row in start_rows] != [structure(row) for row in end_rows]
    ):
        raise TrainingPhaseError("endpoint adapter structure changed")
    changed = sum(
        left.get("native_sha256") != right.get("native_sha256")
        for left, right in zip(start_rows, end_rows, strict=True)
    )
    if starting.get("manifest_sha256") == endpoint.get("manifest_sha256") or changed <= 0:
        raise TrainingPhaseError("endpoint adapter did not change")
    return {
        "schema": "qwen-granite-repeat-pass-training-endpoint-change-proof/v1",
        "starting_manifest_sha256": starting["manifest_sha256"],
        "endpoint_manifest_sha256": endpoint["manifest_sha256"],
        "tensor_count": endpoint["tensor_count"],
        "changed_tensors": changed,
        **FLAGS,
    }


def save_endpoint(
    adapter: Any,
    out: Path,
    config: Mapping[str, Any],
    roster: Any,
    torch: Any,
) -> dict[str, Any]:
    checkpoint_path = out / "adapter-endpoint-02496.pt"
    state = {name: value.detach().cpu() for name, value in adapter.state_dict().items()}
    tensor_bytes = sum(int(value.numel() * value.element_size()) for value in state.values())
    if tensor_bytes > int(config["tensor_budget"]["endpoint_bytes_maximum"]):
        raise TrainingPhaseError("endpoint exceeds fixed 1 GiB tensor budget")
    if __import__("shutil").disk_usage(out).free < tensor_bytes + int(
        config["tensor_budget"]["disk_reserve_bytes"]
    ):
        raise TrainingPhaseError("endpoint would consume fixed disk reserve")
    payload = {
        "schema": "qwen-granite-repeat-pass-training-checkpoint/v1",
        "label": "endpoint-02496",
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
        "objective": "pure_kl",
        "state_dict": state,
        **FLAGS,
    }
    with checkpoint_path.open("xb") as stream:
        torch.save(payload, stream)
    metadata = {
        key: value for key, value in payload.items() if key != "state_dict"
    } | {
        "checkpoint": binding(checkpoint_path),
        "adapter_manifest": roster.parameter_manifest(torch, adapter),
    }
    write(out / "adapter-endpoint-02496.json", metadata)
    return metadata


def resources(config: Mapping[str, Any], *, admission: bool) -> dict[str, Any]:
    cuda = config["cuda"]
    apps = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_memory",
         "--format=csv,noheader,nounits"], text=True, timeout=15,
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
        ["nvidia-smi", "--query-gpu=uuid,memory.free,memory.total",
         "--format=csv,noheader,nounits"], text=True, timeout=15,
    )
    gpu = next(({
        "uuid": row[0], "free_bytes": int(row[1]) << 20,
        "total_bytes": int(row[2]) << 20,
    } for row in csv.reader(query.splitlines(), skipinitialspace=True)
        if row and row[0] == cuda["gpu_uuid"]), None)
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
    if (host["available_bytes"] < cuda["minimum_host_available_bytes"]
            or host["process_rss_bytes"] > cuda["process_rss_ceiling_bytes"]):
        raise TrainingPhaseError("host capacity gate failed")
    own = sum(row["used_bytes"] for row in processes if row["pid"] == os.getpid())
    if own > cuda["process_ceiling_bytes"]:
        raise TrainingPhaseError("own GPU ceiling exceeded")
    free_disk = shutil.disk_usage(Path(str(config["output_root"])).parent).free
    if admission and free_disk < config["tensor_budget"]["minimum_free_bytes"]:
        raise TrainingPhaseError("training disk admission failed")
    if not admission and free_disk < cuda["disk_reserve_bytes"]:
        raise TrainingPhaseError("disk reserve unavailable")
    return {"gpu": gpu, "host_memory": host, "processes": processes,
            "own_bytes": own, "free_disk_bytes": free_disk, "unix": time.time()}


def resource_row(config: Mapping[str, Any], torch: Any, stage: str) -> dict[str, Any]:
    row = {
        "stage": stage, **resources(config, admission=False),
        "allocated_bytes": int(torch.cuda.memory_allocated()),
        "reserved_bytes": int(torch.cuda.memory_reserved()),
        "peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
        "peak_reserved_bytes": int(torch.cuda.max_memory_reserved()),
    }
    if (int(row["own_bytes"]) > config["cuda"]["process_ceiling_bytes"]
            or int(row["peak_allocated_bytes"]) > config["cuda"]["allocator_limit_bytes"]
            or int(row["peak_reserved_bytes"]) > config["cuda"]["allocator_limit_bytes"]
            or int(row["host_memory"]["process_rss_bytes"])
            > config["cuda"]["process_rss_ceiling_bytes"]
            or {item["pid"] for item in row["processes"]} != {os.getpid()}):
        raise TrainingPhaseError("resource ceiling crossed")
    return row


def execute(config_path: Path, claimed: str, output: Path) -> dict[str, Any]:
    config = json.loads(config_path.read_text())
    inputs = validate_config(config, config_path, claimed)
    validate_output_path(config, output)
    prepare_output(output)
    run = output
    write(run / "RUN.json", {"schema": "qwen-granite-repeat-pass-training-run/v1", "pid": os.getpid(),
                              "started_unix": time.time(), "config_sha256": claimed, "worker_id": "gh200"})
    mods = load_helpers(config)
    admission = resources(config, admission=True)
    write(run / "admission.json", {"schema": "qwen-granite-repeat-pass-training-admission/v1", **admission})
    if os.environ.get("CUDA_VISIBLE_DEVICES") != config["cuda"]["gpu_uuid"] or os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        raise TrainingPhaseError("CUDA environment controls changed")
    import torch
    import transformers
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.cuda.set_device(0)
    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(config["cuda"]["allocator_limit_bytes"] / total, 0)
    write(run / "runtime-controls.json", {
        "schema": "qwen-granite-repeat-pass-training-runtime-controls/v1", "seed": SEED,
        "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"],
        "cublas_workspace_config": os.environ["CUBLAS_WORKSPACE_CONFIG"],
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
        "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
        "allocator_limit_bytes": config["cuda"]["allocator_limit_bytes"], **FLAGS,
    })
    training = run / "training"
    training.mkdir()
    resources_path = run / "resources.jsonl"
    runtime = adapter = optimizer = None
    primary: BaseException | None = None
    try:
        roster = mods["roster_runtime"]
        frozen_manifest = json.loads(check(config["manifest"]).read_text())
        runtime = mods["selected_layer_training"].build_bf16_runtime(
            frozen_manifest["models"]["granite"], torch=torch, transformers=transformers,
            rendering=mods["mesh_rendering"], roster=roster,
        )
        roster._validate_execution_domain(torch, runtime.model)
        if runtime.identity != TARGET_IDENTITY or runtime.model_artifacts_sha256 != TARGET_ARTIFACT:
            raise TrainingPhaseError("Granite runtime identity changed")
        model_before = mods["fit_probe"]._manifest(torch, roster, runtime.model)
        if model_before != inputs["accepted_target_model_manifest"]:
            raise TrainingPhaseError("accepted Granite parameter manifest changed")
        write(run / "model-before.json", model_before)
        append(resources_path, resource_row(config, torch, "target-model-loaded"))
        adapter_class = mods["selected_layer_training"].mapped_adapter_class(
            mods["mesh_adapter"].PositionAwareAdapter, "normalized_depth", torch
        )
        adapter = adapter_class(**DIMENSIONS).to(device="cpu", dtype=torch.float32)
        starting_path = stat_check(config["starting_checkpoint"])
        starting_before = verify_stat_identity(starting_path, inputs["starting_accepted_stat"])
        seeded_path = stat_check(config["seeded_control_checkpoint"])
        seeded_before = verify_stat_identity(seeded_path, inputs["seeded_accepted_stat"])
        checkpoint = torch.load(starting_path, map_location="cpu", weights_only=True)
        if (
            checkpoint.get("schema")
            != "qwen-granite-coverage-960-training-checkpoint/v1"
            or checkpoint.get("label") != "endpoint-01536"
            or checkpoint.get("step") != PRIOR_UPDATES
            or {key: value for key, value in checkpoint.items() if key != "state_dict"}
            != {
                key: value for key, value in inputs["starting_metadata"].items()
                if key not in {"checkpoint", "adapter_manifest"}
            }
        ):
            raise TrainingPhaseError("accepted prior endpoint checkpoint payload changed")
        adapter.load_state_dict(checkpoint["state_dict"], strict=True)
        checkpoint = None
        adapter.to("cuda:0", dtype=torch.float32)
        starting_manifest = inputs["starting_manifest"]
        if mods["fit_probe"]._manifest(torch, roster, adapter) != starting_manifest:
            raise TrainingPhaseError("accepted prior endpoint adapter manifest changed")
        optimizer = mods["train_core"].build_optimizer(adapter, torch)
        if optimizer.state:
            raise TrainingPhaseError("fresh AdamW did not start with empty state")
        source_rows = {str(row["case_id"]): row for row in inputs["source_manifest"]["records"]}
        updates_path = training / "updates.jsonl"
        started = time.perf_counter()
        for schedule_row in inputs["schedule"]:
            case_id = schedule_row["case_id"]
            source_payload = source = plan = None
            try:
                case = inputs["indexed"][case_id]
                source_payload = load_source(source_rows[case_id], torch)
                rendered = mods["fit_probe"]._render(runtime, case, mods["mesh_rendering"])
                source = source_payload["source"].to("cuda:0")
                plan = mods["mesh_rendering"].alignment_plan(
                    source_payload["source_geometry"], rendered["geometry"], device="cuda:0"
                )
                measured = mods["train_core"].train_step(
                    runtime, adapter, source, plan, rendered, optimizer, torch, "pure_kl"
                )
                append(resources_path, resource_row(config, torch, f"update-{schedule_row['step']}-before-barrier"))
                append(updates_path, training_update_row(schedule_row, measured))
                if schedule_row["step"] == 1:
                    write(training / "optimizer-state-after-first-update.json",
                          optimizer_state_proof(optimizer, adapter, torch, 1))
            finally:
                source_payload = source = plan = None
                gc.collect()
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
        training_seconds = time.perf_counter() - started
        final_optimizer_state = write(
            training / "optimizer-state-final.json",
            optimizer_state_proof(optimizer, adapter, torch, UPDATES),
        )
        optimizer.zero_grad(set_to_none=True)
        optimizer = None
        adapter.eval().requires_grad_(False)
        endpoint = save_endpoint(adapter, training, config, roster, torch)
        endpoint_change = write(
            training / "endpoint-change-proof.json",
            endpoint_change_proof(starting_manifest, endpoint["adapter_manifest"]),
        )
        starting_after = stat_identity(starting_path)
        if starting_before != starting_after:
            raise TrainingPhaseError("starting endpoint identity changed during training")
        starting_identity = write(
            training / "starting-checkpoint-identity.json",
            {
                "schema": "qwen-granite-repeat-pass-starting-checkpoint-identity/v1",
                "binding": dict(config["starting_checkpoint"]),
                "accepted": inputs["starting_accepted_stat"],
                "before": starting_before,
                "after": starting_after,
                "unchanged": True,
                **FLAGS,
            },
        )
        seeded_after = stat_identity(seeded_path)
        if seeded_before != seeded_after:
            raise TrainingPhaseError("seeded control identity changed during training")
        seeded_identity = write(
            training / "seeded-control-identity.json",
            {
                "schema": "qwen-granite-repeat-pass-seeded-control-identity/v1",
                "binding": dict(config["seeded_control_checkpoint"]),
                "accepted": inputs["seeded_accepted_stat"],
                "before": seeded_before,
                "after": seeded_after,
                "adapter_manifest": inputs["seeded_manifest"],
                "unchanged": True,
                **FLAGS,
            },
        )
        summary = {
            "schema": "qwen-granite-repeat-pass-training-summary/v1", "updates": UPDATES,
            "epochs": 1, "cases": UPDATES, "objective": "pure_kl",
            "schedule_sha256": canonical(inputs["schedule"]), "updates_file": binding(updates_path),
            "training_seconds": training_seconds, "fresh_optimizer": True,
            "optimizer_state_resumed": False,
            "prior_updates": PRIOR_UPDATES, "added_updates": UPDATES,
            "cumulative_updates": CUMULATIVE_UPDATES, "optimizer_steps": UPDATES,
            "starting_checkpoint": dict(config["starting_checkpoint"]), **FLAGS,
        }
        summary_binding = write(training / "summary.json", summary)
        endpoint_binding = binding(training / "adapter-endpoint-02496.json")
        tensor_inventory = write(
            run / "tensor-inventory.json",
            {
                "schema": "qwen-granite-repeat-pass-training-tensor-inventory/v1",
                "records": [endpoint["checkpoint"]],
                "new_tensor_files": 1,
                "historical_tensor_files_hashed": 0,
                **FLAGS,
            },
        )
        frozen = write(training / "ENDPOINT-FROZEN.json", {
            "schema": "qwen-granite-repeat-pass-training-endpoint-frozen/v1",
            "endpoint": endpoint_binding, "training_summary": summary_binding,
            "endpoint_change_proof": endpoint_change,
            "final_optimizer_state": final_optimizer_state,
            "starting_checkpoint_identity": starting_identity,
            "seeded_control_identity": seeded_identity,
            "updates": UPDATES,
            "prior_updates": PRIOR_UPDATES, "added_updates": UPDATES,
            "cumulative_updates": CUMULATIVE_UPDATES, "optimizer_steps": UPDATES,
            "fresh_optimizer": True, "optimizer_state_resumed": False,
            "evaluation_observed": False, **FLAGS,
        })
        model_after = mods["fit_probe"]._manifest(torch, roster, runtime.model)
        write(run / "model-after.json", model_after)
        if model_before != model_after:
            raise TrainingPhaseError("Granite model changed during route training")
        append(resources_path, resource_row(config, torch, "completed"))
        adapter = None
        gc.collect()
        cleanup = mods["fit_probe"]._cleanup(torch, roster, runtime, run / "cleanup.json")
        runtime = None
        result = {
            "schema": RESULT_SCHEMA, "config_sha256": claimed,
            "training_summary": summary_binding, "endpoint": endpoint_binding,
            "endpoint_frozen": frozen, "optimizer_state_after_first_update": binding(
                training / "optimizer-state-after-first-update.json"),
            "optimizer_state_final": final_optimizer_state,
            "endpoint_change_proof": endpoint_change,
            "starting_checkpoint_identity": starting_identity,
            "seeded_control_identity": seeded_identity,
            "prior_training_acceptance": dict(config["prior_training_acceptance"]),
            "prior_training_result": dict(config["prior_training_result"]),
            "prior_training_physical_closure": dict(config["prior_training_physical_closure"]),
            "prospective_inputs": dict(config["prospective_inputs"]),
            "fresh_dev_cases": dict(config["fresh_dev_cases"]),
            "fresh_dev_acceptance": dict(config["fresh_dev_acceptance"]),
            "capture_acceptance": dict(config["capture_acceptance"]),
            "capture_physical_closure": dict(config["capture_physical_closure"]),
            "quartile_clarification": dict(config["quartile_clarification"]),
            "source_manifest": dict(config["source_manifest"]),
            "training_source_manifest": dict(config["training_source_manifest"]),
            "tensor_inventory": tensor_inventory,
            "admission": binding(run / "admission.json"),
            "runtime_controls": binding(run / "runtime-controls.json"),
            "resources": binding(resources_path), "model_before": binding(run / "model-before.json"),
            "model_after": binding(run / "model-after.json"), "cleanup": binding(run / "cleanup.json"),
            "strict_zero": cleanup["strict_zero"],
            "updates": UPDATES,
            "prior_updates": PRIOR_UPDATES, "added_updates": UPDATES,
            "cumulative_updates": CUMULATIVE_UPDATES, "optimizer_steps": UPDATES,
            "training_performed": True, "evaluation_performed": False,
            "dev_evaluation_performed": False,
            "dev_source_values_loaded": False,
            "operative_source_cases": UPDATES,
            "accepted_source_capture_consumed": True,
            "fresh_optimizer": True, "optimizer_state_resumed": False, **FLAGS,
        }
        result_binding = write(run / "result.json", result)
        write(run / "WORK-COMPLETE.json", {
            "schema": "qwen-granite-repeat-pass-training-work-complete/v1", "pid": os.getpid(),
            "completed_unix": time.time(), "config_sha256": claimed,
            "result": result_binding, "flags": FLAGS,
        })
        return result
    except BaseException as error:
        primary = error
        try:
            write(run / "primary-error.json", {"error_type": type(error).__name__,
                  "error_message": str(error), "traceback": traceback.format_exc(), **FLAGS})
        except BaseException:
            pass
        traceback.clear_frames(error.__traceback__)
        raise
    finally:
        optimizer = None
        if adapter is not None:
            try:
                adapter.to("cpu")
            except BaseException:
                pass
        adapter = None
        gc.collect()
        if runtime is not None:
            try:
                mods["fit_probe"]._cleanup(torch, mods["roster_runtime"], runtime, run / "cleanup-error-state.json")
            except BaseException as cleanup_error:
                try:
                    write(run / "cleanup-error.json", {"error_type": type(cleanup_error).__name__,
                          "error_message": str(cleanup_error), "primary_error": type(primary).__name__ if primary else None, **FLAGS})
                except BaseException:
                    pass


def validate_only(config_path: Path, claimed: str) -> dict[str, Any]:
    config = json.loads(config_path.read_text())
    inputs = validate_config(config, config_path, claimed)
    for record in inputs["source_manifest"]["records"]:
        file_record = record["file"]
        path = Path(str(file_record["path"]))
        if (not path.is_file() or path.is_symlink()
                or path.stat().st_size != file_record["bytes"]
                or stat_identity(path) != record["stat_identity"]):
            raise TrainingPhaseError("TRAIN source stat identity changed")
    imported = sorted(load_helpers(config))
    import torch
    if torch.cuda.is_initialized():
        raise TrainingPhaseError("CPU validation initialized CUDA")
    return {"schema": "qwen-granite-repeat-pass-training-cpu-validation/v1",
            "config_sha256": claimed, "cpu_validation_passed": True,
            "imported_helpers": sorted(imported), "torch_imported": True,
            "cuda_initialized": False, "training_cases_verified": UPDATES,
            "fresh_dev_cases_verified": len(inputs["fresh_dev_ids"]),
            "dev_source_tensors_loaded": 0, **FLAGS}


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
        print(json.dumps(validate_only(args.config, args.config_sha256), sort_keys=True))
        return
    previous = install_signal_handlers()
    signal.setitimer(signal.ITIMER_REAL, INNER_TIMEOUT)
    try:
        execute(args.config, args.config_sha256, args.output)
    except BaseException as error:
        target = args.output / "FAILED.json"
        if args.output.is_dir() and not target.exists():
            try:
                write(target, {"schema": "qwen-granite-repeat-pass-training-failed/v1",
                    "error_type": type(error).__name__, "error_message": str(error),
                    "traceback": traceback.format_exc(), "config_sha256": args.config_sha256, **FLAGS})
            except BaseException:
                pass
        raise
    finally:
        restore_signal_handlers(previous)


if __name__ == "__main__":
    main()
