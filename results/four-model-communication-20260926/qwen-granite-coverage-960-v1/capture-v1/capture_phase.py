"""Source-only Qwen3 capture for the prospective coverage-960 cohort."""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import signal
import stat
import subprocess
import sys
import time
import traceback
from typing import Any, Mapping


CONFIG_SCHEMA = "qwen-granite-coverage-960-source-capture-config/v1"
RESULT_SCHEMA = "qwen-granite-coverage-960-source-capture-result/v1"
DATA_SCHEMA = "qwen-granite-coverage-960-cases/v1"
READINESS_SCHEMA = "qwen-granite-coverage-960-data-readiness/v1"
CONSTRUCTION_SCHEMA = "qwen-granite-coverage-960-data-construction/v1"
EXCLUSIONS_SCHEMA = "qwen-granite-coverage-960-exclusions/v1"
AUDIT_SCHEMA = "qwen-granite-coverage-960-data-availability-audit/v1"
APPROVAL_SCHEMA = "qwen-granite-coverage-960-prospective-plan-review/v1"
AUDIT_ACCEPTANCE_SCHEMA = (
    "qwen-granite-coverage-960-data-audit-independent-acceptance/v1"
)
AUDIT_ACCEPTANCE_VERDICT = "ACCEPT_FRESH_BALANCED_960_TRAIN_64_DEV"
DEPENDENCIES_SCHEMA = "qwen-granite-coverage-960-data-audit-dependencies/v1"
REGISTRY_SCHEMA = "qwen-granite-coverage-960-exclusion-registry/v1"
PREPARER_REVIEW_SCHEMA = "qwen-granite-coverage-960-data-preparer-review/v1"
PREPARER_REVIEW_VERDICT = "APPROVE_METADATA_ONLY_COVERAGE_960_PREPARER"
QUARTILE_CLARIFICATION_SCHEMA = (
    "qwen-granite-coverage-960-quartile-clarification/v1"
)
RESERVATION_SEMANTICS = "reserve_selected_rows_only_after_balanced_bucket_pass"
BASE_CONFIG_SCHEMA = "qwen-granite-generalization-config/v1"
FROZEN_SHA256S = {
    "base_driver": "edbc3f2dad610fc6d1ce4fc863b2d9a39a036e87f92bcb93cc49317c93e88bdb",
    "base_config": "b4fdc2dbc898dd73f3b434c4d4c35764ef68ca442cb6d7229008b9bfe7e5418e",
    "plan": "1c7ddbc28a42d4bab1a2b18b7e9552c88b9cbe9f3a79328986c516a8f203c6a4",
    "prospective_inputs": "ea61f39c9f9c5aeb5e76fbfbebddbeb66b789294c98327df4ca1353b600f6410",
    "plan_approval": "303fbede35b7c61a445bab3ab3ea7d4f5be51a04e8bb3ef1d3d390d127230d56",
}
HELPERS = {
    "continuation_scoring",
    "fit_probe",
    "mesh_adapter",
    "mesh_architectures",
    "mesh_rendering",
    "resource_guard",
    "roster_runtime",
    "selected_layer_training",
    "transfer_controls",
    "transfer_runtime",
}
TOP_KEYS = {
    "schema",
    "worker_id",
    "seed",
    "base_driver",
    "base_config",
    "data",
    "data_readiness",
    "data_construction",
    "exclusions",
    "quartile_clarification",
    "data_audit",
    "data_audit_acceptance",
    "preparer_review",
    "dependency_bindings",
    "exclusion_registry",
    "plan",
    "prospective_inputs",
    "plan_approval",
    "code",
    "cuda",
    "lock",
    "output_root",
    "timeout_seconds",
    "inner_timeout_seconds",
    "model",
    "capture",
    "tensor_budget",
    "flags",
}
FLAGS = {
    "quality_certified": False,
    "qualification_allowed": False,
    "route_qualified": False,
    "promotion_allowed": False,
    "winner_selected": False,
}
SOURCE_IDENTITY = (
    "Qwen/Qwen3-4B-Instruct-2507@cdbee75f17c01a7cc42f958dc650907174af0554"
)
SOURCE_ARTIFACT = "52d0a66a307d90bb89140cf33f967debafade77164c925e0b3bf69ddc8f9d553"
TOTAL_CASES = 1024
TRAIN_CASES = 960
DEV_CASES = 64
REUSED_CASES = 0
NEW_CASES = TOTAL_CASES
SOURCE_SERIALIZED_HARD_CAP = 768 << 30
DISK_RESERVE = 30 << 30
TIMEOUT = 3600
INNER_TIMEOUT = 3480
OUTPUT_ROOT = "/home/ubuntu/model-mesh-20260926/qwen-granite-coverage-960-v1/capture-v1/attempt-v1"
SOURCE_LAYERS = 36
SOURCE_WIDTH = 2048
FP32_BYTES = 4
MODEL = {
    "alias": "qwen3",
    "identity": SOURCE_IDENTITY,
    "artifact_manifest_sha256": SOURCE_ARTIFACT,
    "load_dtype": "float16",
    "execution_dtype": "float32",
}
CAPTURE_FIXED = {
    "total_cases": 1024,
    "training_cases": 960,
    "dev_cases": 64,
    "reused_cases": 0,
    "new_cases": 1024,
    "content_dtype": "float32",
    "source_only": True,
    "scored_tokens": 64,
    "dev_prefix_preprocessing_allowed": True,
    "dev_continuation_or_target_forward_allowed": False,
    "recipient_forward_allowed": False,
}
CUDA = {
    "allocator_limit_bytes": 44 << 30,
    "device": "cuda:0",
    "disk_reserve_bytes": DISK_RESERVE,
    "gpu_uuid": "GPU-6921986c-762e-7cca-b03f-abc354e13109",
    "minimum_free_bytes": 50 << 30,
    "minimum_host_available_bytes": 64 << 30,
    "process_ceiling_bytes": 43 << 30,
    "process_rss_ceiling_bytes": 64 << 30,
    "external_owner_baseline": [],
}
LOCK = {
    "path": "/home/ubuntu/model-mesh-20260926/.counterfactual-cuda-fp32.lock",
    "device": 64769,
    "inode": 19190451,
}


class CaptureError(RuntimeError):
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


def same_content(left: Any, right: Any) -> bool:
    return (
        isinstance(left, Mapping)
        and isinstance(right, Mapping)
        and left.get("bytes") == right.get("bytes")
        and left.get("sha256") == right.get("sha256")
    )


def stat_identity(path: Path) -> dict[str, Any]:
    observed = path.lstat()
    if path.is_symlink() or not stat.S_ISREG(observed.st_mode):
        raise CaptureError(f"capture is not a regular nonsymlink: {path}")
    return {
        "path": str(path),
        "bytes": observed.st_size,
        "device": observed.st_dev,
        "inode": observed.st_ino,
        "mtime_ns": observed.st_mtime_ns,
    }


def check(value: Any) -> Path:
    if not isinstance(value, Mapping) or set(value) != {"path", "bytes", "sha256"}:
        raise CaptureError("file binding fields changed")
    path = Path(str(value["path"]))
    if (
        not path.is_absolute()
        or not path.is_file()
        or path.is_symlink()
        or path.stat().st_size != value["bytes"]
        or sha256(path) != value["sha256"]
    ):
        raise CaptureError(f"bound input changed: {path}")
    return path


def write(path: Path, value: Any) -> dict[str, Any]:
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    return binding(path)


def append(path: Path, value: Any) -> None:
    with path.open("a") as stream:
        stream.write(json.dumps(value, sort_keys=True, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def try_write_error(path: Path, value: Mapping[str, Any]) -> str | None:
    try:
        if not path.exists():
            write(path, value)
        return None
    except BaseException as error:
        return f"{type(error).__name__}: {error}"


def load_module(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise CaptureError(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def validated_base(config: Mapping[str, Any]) -> tuple[Any, dict[str, Any]]:
    driver = load_module(check(config["base_driver"]), "qwen_generalization_base")
    base_path = check(config["base_config"])
    base = json.loads(base_path.read_text())
    if (
        base.get("schema") != BASE_CONFIG_SCHEMA
        or set(base.get("helpers", {})) != HELPERS
        or base.get("worker_id") != "gh200"
        or base.get("models", {}).get("source") != config.get("model")
        or base.get("cuda") != config.get("cuda")
        or base.get("lock") != config.get("lock")
        or not isinstance(base.get("manifest"), Mapping)
    ):
        raise CaptureError("accepted Qwen base config changed")
    for value in [*base["helpers"].values(), base["manifest"]]:
        check(value)
    return driver, base


def _capture_contract(config: Mapping[str, Any]) -> Mapping[str, Any]:
    value = config.get("capture")
    if not isinstance(value, Mapping) or set(value) != {
        "total_cases",
        "training_cases",
        "dev_cases",
        "reused_cases",
        "new_cases",
        "content_dtype",
        "source_only",
        "scored_tokens",
        "total_source_tokens",
        "total_raw_bytes",
        "new_source_tokens",
        "new_raw_bytes",
        "dev_prefix_preprocessing_allowed",
        "dev_continuation_or_target_forward_allowed",
        "recipient_forward_allowed",
    }:
        raise CaptureError("capture contract fields changed")
    fixed = CAPTURE_FIXED
    for key, expected in fixed.items():
        if value.get(key) != expected:
            raise CaptureError(f"capture contract changed: {key}")
    for key in (
        "total_source_tokens",
        "total_raw_bytes",
        "new_source_tokens",
        "new_raw_bytes",
    ):
        if type(value.get(key)) is not int or int(value[key]) <= 0:
            raise CaptureError(f"capture capacity field changed: {key}")
    if (
        value["total_source_tokens"] != value["new_source_tokens"]
        or value["total_raw_bytes"] != value["new_raw_bytes"]
    ):
        raise CaptureError("all-new capture capacity changed")
    return value


def _tensor_budget(config: Mapping[str, Any]) -> Mapping[str, Any]:
    value = config.get("tensor_budget")
    expected_keys = {
        "source_files",
        "source_raw_bytes",
        "source_serialized_bytes_maximum",
        "study_serialized_bytes_maximum",
        "minimum_free_bytes",
        "disk_reserve_bytes",
    }
    if not isinstance(value, Mapping) or set(value) != expected_keys:
        raise CaptureError("tensor budget fields changed")
    capture = _capture_contract(config)
    if (
        value.get("source_files") != TOTAL_CASES
        or value.get("source_raw_bytes") != capture["total_raw_bytes"]
        or type(value.get("source_serialized_bytes_maximum")) is not int
        or value["source_serialized_bytes_maximum"] <= value["source_raw_bytes"]
        or value["source_serialized_bytes_maximum"] > SOURCE_SERIALIZED_HARD_CAP
        or type(value.get("study_serialized_bytes_maximum")) is not int
        or value["study_serialized_bytes_maximum"]
        < value["source_serialized_bytes_maximum"]
        or value["minimum_free_bytes"]
        != value["study_serialized_bytes_maximum"] + DISK_RESERVE
        or value.get("disk_reserve_bytes") != DISK_RESERVE
    ):
        raise CaptureError("tensor budget changed")
    return value


def validate_config(config: Mapping[str, Any]) -> dict[str, Any]:
    if set(config) != TOP_KEYS or config.get("schema") != CONFIG_SCHEMA:
        raise CaptureError("config contract changed")
    if any(
        config.get(name, {}).get("sha256") != wanted
        for name, wanted in FROZEN_SHA256S.items()
    ):
        raise CaptureError("frozen input binding changed")
    if config.get("worker_id") != "gh200" or config.get("seed") != 2026100222:
        raise CaptureError("worker or seed changed")
    if set(config.get("code", {})) != {"driver", "launcher", "collector"}:
        raise CaptureError("code inventory changed")
    if (
        config.get("timeout_seconds") != TIMEOUT
        or config.get("inner_timeout_seconds") != INNER_TIMEOUT
    ):
        raise CaptureError("timeout contract changed")
    if config.get("output_root") != OUTPUT_ROOT:
        raise CaptureError("output root changed")
    if config.get("model") != MODEL:
        raise CaptureError("source model contract changed")
    _capture_contract(config)
    _tensor_budget(config)
    if config.get("flags") != FLAGS:
        raise CaptureError("quality flags changed")
    if config.get("cuda") != CUDA:
        raise CaptureError("CUDA resource contract changed")
    if config.get("lock") != LOCK:
        raise CaptureError("lock identity changed")
    for value in [config["base_driver"], config["base_config"], *config["code"].values()]:
        check(value)
    if check(config["code"]["driver"]).resolve() != Path(__file__).resolve():
        raise CaptureError("active capture driver is not bound")
    base_driver, base_config = validated_base(config)
    return {"base_driver": base_driver, "base_config": base_config}


def _rows(
    data: Mapping[str, Any], config: Mapping[str, Any]
) -> tuple[dict[str, Mapping[str, Any]], list[str]]:
    if data.get("schema") != DATA_SCHEMA:
        raise CaptureError("coverage-960 cases schema changed")
    training, validation, order = (
        data.get("training_cases"),
        data.get("validation_cases"),
        data.get("training_order"),
    )
    if (
        not isinstance(training, list)
        or not isinstance(validation, list)
        or not isinstance(order, list)
    ):
        raise CaptureError("case inventory changed")
    if (len(training), len(validation), len(order)) != (
        TRAIN_CASES,
        DEV_CASES,
        TRAIN_CASES,
    ):
        raise CaptureError("case counts changed")
    if any(row.get("study_split") != "training" for row in training) or any(
        row.get("study_split") != "candidate_validation" for row in validation
    ):
        raise CaptureError("case split changed")
    rows = [*training, *validation]
    by_id = {str(row.get("id")): row for row in rows}
    ordered = [str(row.get("case_id")) for row in order] + [
        str(row.get("id")) for row in validation
    ]
    articles = [str(row.get("article_sha256")) for row in rows]
    if (
        len(by_id) != TOTAL_CASES
        or len(set(ordered)) != TOTAL_CASES
        or set(by_id) != set(ordered)
    ):
        raise CaptureError("ordered cases are not an exact 1,024-case permutation")
    if len(set(articles)) != TOTAL_CASES or any(len(value) != 64 for value in articles):
        raise CaptureError("case articles are not disjoint")
    if canonical(order) != data.get("training_order_sha256"):
        raise CaptureError("TRAIN order digest changed")
    tokens = 0
    for case_id in ordered:
        check_row = by_id[case_id].get("render_checks", {}).get("qwen3")
        if not isinstance(check_row, Mapping):
            raise CaptureError("Qwen3 render proof missing")
        prefix = check_row.get("prefix_ids")
        if not isinstance(prefix, Mapping) or set(prefix) != {"count", "sha256"}:
            raise CaptureError("prefix render proof changed")
        count = check_row.get("prefix_tokens")
        if type(count) is not int or count != prefix.get("count") or count <= 0:
            raise CaptureError("prefix token count changed")
        tokens += count
    expected_bytes = tokens * SOURCE_LAYERS * SOURCE_WIDTH * FP32_BYTES
    capture = _capture_contract(config)
    if (
        tokens != capture["total_source_tokens"]
        or tokens != capture["new_source_tokens"]
        or expected_bytes != capture["total_raw_bytes"]
        or expected_bytes != capture["new_raw_bytes"]
        or expected_bytes != config["tensor_budget"]["source_raw_bytes"]
    ):
        raise CaptureError("source token/byte capacity arithmetic changed")
    return by_id, ordered


def _validate_selected_row_reservation_lineage(
    *,
    config: Mapping[str, Any],
    data: Mapping[str, Any],
    readiness: Mapping[str, Any],
    construction: Mapping[str, Any],
    exclusions: Mapping[str, Any],
    audit: Mapping[str, Any],
    acceptance: Mapping[str, Any],
    dependencies: Mapping[str, Any],
    preparer_review: Mapping[str, Any],
) -> None:
    lineage = dependencies.get("selected_row_reservation_lineage")
    availability = audit.get("training_candidate_availability")
    reservation = data.get("selected_row_reservation")
    expected_reservation_keys = {
        "preparer",
        "tests",
        "preparer_review",
        "audit",
        "dependencies",
        "exclusion_registry",
        "audit_acceptance",
        "lineage",
        "reservation_semantics",
        "scientific_selection_criteria_changed",
        "previous_per_stratum",
        "required_per_stratum",
    }
    expected_lineage_keys = {
        "predecessor_preparer",
        "predecessor_tests",
        "predecessor_review",
        "predecessor_failure",
        "original_failure",
        "repair_note",
    }
    if (
        not isinstance(lineage, Mapping)
        or set(lineage) != expected_lineage_keys
        or audit.get("selected_row_reservation_lineage") != lineage
        or acceptance.get("selected_row_reservation_lineage") != lineage
        or not isinstance(availability, Mapping)
        or availability.get("predecessor_algorithm_reused") is not True
        or availability.get("selection_algorithm_changed") is not False
        or availability.get("fixed_per_stratum_changed_from_predecessor") is not True
        or availability.get("previous_per_stratum") != 240
        or availability.get("required_per_stratum") != 120
        or availability.get("scientific_selection_criteria_changed") is not True
        or availability.get("candidate_reservation_semantics")
        != RESERVATION_SEMANTICS
        or not isinstance(reservation, Mapping)
        or set(reservation) != expected_reservation_keys
        or reservation.get("lineage") != lineage
        or reservation.get("reservation_semantics") != RESERVATION_SEMANTICS
        or reservation.get("scientific_selection_criteria_changed") is not True
        or reservation.get("previous_per_stratum") != 240
        or reservation.get("required_per_stratum") != 120
        or not same_content(
            reservation.get("preparer_review"), config["preparer_review"]
        )
        or not same_content(reservation.get("audit"), config["data_audit"])
        or not same_content(
            reservation.get("dependencies"), config["dependency_bindings"]
        )
        or not same_content(
            reservation.get("exclusion_registry"), config["exclusion_registry"]
        )
        or not same_content(
            reservation.get("audit_acceptance"), config["data_audit_acceptance"]
        )
        or any(
            value.get("selected_row_reservation") != reservation
            for value in (readiness, construction, exclusions)
        )
    ):
        raise CaptureError("selected-row reservation lineage changed")
    review_keys = {
        "schema",
        "verdict",
        "approved",
        "preparer",
        "tests",
        "plan",
        "prospective_inputs",
        "prospective_plan_review",
        "h_fresh_dev_acceptance",
        "h_fresh_dev_candidate",
        "initial_availability_failure",
        "exact_pool_availability_failure",
        "dependencies",
        "tokenizers",
        "parquet_files",
        "candidate_pool_availability",
        *expected_lineage_keys,
        *FLAGS,
    }
    if (
        set(preparer_review) != review_keys
        or preparer_review.get("schema") != PREPARER_REVIEW_SCHEMA
        or preparer_review.get("verdict") != PREPARER_REVIEW_VERDICT
        or preparer_review.get("approved") is not True
        or any(preparer_review.get(name) != row for name, row in lineage.items())
    ):
        raise CaptureError("selected-row reservation preparer review changed")


def _validate_audit_acceptance(
    acceptance: Mapping[str, Any], config: Mapping[str, Any]
) -> None:
    if (
        set(acceptance)
        != {
            "schema",
            "verdict",
            "approved",
            "candidate_historical_overlap_count",
            "selection_outcome_blind",
            "model_forward_performed",
            "tensor_values_read",
            "gpu_used",
            "network_used",
            "data_audit",
            "exclusion_registry",
            "dependency_bindings",
            "preparer_review",
            "quartile_clarification",
            "selected_row_reservation_lineage",
            *FLAGS,
        }
        or acceptance.get("schema") != AUDIT_ACCEPTANCE_SCHEMA
        or acceptance.get("verdict") != AUDIT_ACCEPTANCE_VERDICT
        or acceptance.get("approved") is not True
        or acceptance.get("candidate_historical_overlap_count") != 0
        or acceptance.get("selection_outcome_blind") is not True
        or any(
            acceptance.get(name) is not False
            for name in (
                "model_forward_performed",
                "tensor_values_read",
                "gpu_used",
                "network_used",
            )
        )
        or not same_content(acceptance.get("data_audit"), config["data_audit"])
        or not same_content(
            acceptance.get("exclusion_registry"), config["exclusion_registry"]
        )
        or not same_content(
            acceptance.get("dependency_bindings"), config["dependency_bindings"]
        )
        or not same_content(
            acceptance.get("preparer_review"), config["preparer_review"]
        )
        or not same_content(
            acceptance.get("quartile_clarification"),
            config["quartile_clarification"],
        )
        or any(acceptance.get(name) is not expected for name, expected in FLAGS.items())
    ):
        raise CaptureError("accepted data evidence changed")


def _validate_quartile_clarification(
    *,
    clarification: Mapping[str, Any],
    audit: Mapping[str, Any],
    data: Mapping[str, Any],
    config: Mapping[str, Any],
) -> None:
    buckets = ("approximately-256", "approximately-512")
    strata = ("q1", "q2", "q3", "q4")
    keys = {
        "schema",
        "data_audit",
        "historical_reference_helper_metadata",
        "reference_quartile_definitions",
        "selected_counts",
        "case_ids_sha256",
        "training_order_sha256",
        "historical_count_semantics",
        "selection_reperformed",
        "cohort_changed",
        *FLAGS,
    }
    reference = audit.get("granite_prefix_quartile_matching")
    definitions = {
        bucket: {
            name: reference[bucket][name]
            for name in (
                "cut_prefix_token_article_tuples",
                "reference_order_sha256",
                "reference_train_cases",
            )
        }
        for bucket in buckets
    } if isinstance(reference, Mapping) and set(reference) == set(buckets) else None
    selected_counts = {
        split: {
            bucket: {
                stratum: sum(
                    row.get("prefix_bucket") == bucket
                    and row.get("granite_prefix_quantile_stratum") == stratum
                    for row in data[f"{split}_cases"]
                )
                for stratum in strata
            }
            for bucket in buckets
        }
        for split in ("training", "validation")
    }
    normalized = {
        bucket: {
            **definitions[bucket],
            "selected_train_per_stratum": selected_counts["training"][bucket],
            "selected_dev_per_stratum": selected_counts["validation"][bucket],
        }
        for bucket in buckets
    } if definitions is not None else None
    raw_ids = [
        row.get("id")
        for row in [*audit.get("candidate_training_cases", []), *audit.get("candidate_validation_cases", [])]
    ]
    if (
        set(clarification) != keys
        or clarification.get("schema") != QUARTILE_CLARIFICATION_SCHEMA
        or not same_content(clarification.get("data_audit"), config["data_audit"])
        or clarification.get("historical_reference_helper_metadata") != reference
        or clarification.get("reference_quartile_definitions") != definitions
        or clarification.get("selected_counts") != selected_counts
        or clarification.get("case_ids_sha256") != canonical(raw_ids)
        or clarification.get("training_order_sha256") != audit.get("training_order_sha256")
        or not isinstance(clarification.get("historical_count_semantics"), str)
        or "historical helper metadata" not in clarification["historical_count_semantics"]
        or clarification.get("selection_reperformed") is not False
        or clarification.get("cohort_changed") is not False
        or data.get("granite_prefix_quartile_matching") != normalized
        or any(
            selected_counts["training"][bucket][stratum] != 120
            or selected_counts["validation"][bucket][stratum] != 8
            for bucket in buckets
            for stratum in strata
        )
        or any(clarification.get(name) is not expected for name, expected in FLAGS.items())
    ):
        raise CaptureError("quartile clarification changed")


def load_inputs(config: Mapping[str, Any]) -> dict[str, Any]:
    for value in config["code"].values():
        check(value)
    names = (
        "data",
        "data_readiness",
        "data_construction",
        "exclusions",
        "quartile_clarification",
        "data_audit",
        "data_audit_acceptance",
        "preparer_review",
        "dependency_bindings",
        "exclusion_registry",
        "plan",
        "prospective_inputs",
        "plan_approval",
    )
    paths = {name: check(config[name]) for name in names}
    values = {
        name: json.loads(path.read_text())
        for name, path in paths.items()
        if name != "plan"
    }
    data = values["data"]
    by_id, ordered = _rows(data, config)
    if (
        not same_content(data.get("data_audit"), config["data_audit"])
        or not same_content(
            data.get("dependency_bindings"), config["dependency_bindings"]
        )
        or not same_content(
            data.get("audit_acceptance"), config["data_audit_acceptance"]
        )
        or data.get("source_prefix_tokens_total")
        != config["capture"]["total_source_tokens"]
        or data.get("projected_source_capture_raw_bytes")
        != config["capture"]["total_raw_bytes"]
    ):
        raise CaptureError("frozen data provenance changed")
    readiness, construction, exclusions = (
        values["data_readiness"],
        values["data_construction"],
        values["exclusions"],
    )
    clarification = values["quartile_clarification"]
    if (
        readiness.get("schema") != READINESS_SCHEMA
        or readiness.get("verdict")
        != "PASS_FROZEN_QWEN_GRANITE_COVERAGE_960_DATA"
        or readiness.get("cases_sha256") != canonical(data)
        or readiness.get("construction_sha256") != canonical(construction)
        or readiness.get("exclusions_sha256") != canonical(exclusions)
        or readiness.get("launch_approved") is not False
        or readiness.get("training_cases") != TRAIN_CASES
        or readiness.get("validation_cases") != DEV_CASES
        or readiness.get("source_prefix_tokens_total")
        != config["capture"]["total_source_tokens"]
        or readiness.get("projected_source_capture_raw_bytes")
        != config["capture"]["total_raw_bytes"]
        or readiness.get("remote_free_disk_required_bytes")
        != config["tensor_budget"]["minimum_free_bytes"]
        or any(
            not same_content(value.get("quartile_clarification"), config["quartile_clarification"])
            for value in (data, readiness, construction, exclusions)
        )
    ):
        raise CaptureError("data readiness changed")
    if (
        construction.get("schema") != CONSTRUCTION_SCHEMA
        or exclusions.get("schema") != EXCLUSIONS_SCHEMA
        or not same_content(construction.get("data_audit"), config["data_audit"])
        or not same_content(
            construction.get("audit_dependencies"), config["dependency_bindings"]
        )
        or not same_content(
            construction.get("audit_exclusion_registry"), config["exclusion_registry"]
        )
        or not same_content(
            exclusions.get("audit_exclusion_registry"), config["exclusion_registry"]
        )
        or construction.get("h_fresh_dev_prerequisite")
        != data.get("h_fresh_dev_prerequisite")
        or exclusions.get("h_fresh_dev_prerequisite")
        != data.get("h_fresh_dev_prerequisite")
    ):
        raise CaptureError("data construction or exclusions changed")
    audit, acceptance, dependencies, preparer_review = (
        values["data_audit"],
        values["data_audit_acceptance"],
        values["dependency_bindings"],
        values["preparer_review"],
    )
    if (
        audit.get("schema") != AUDIT_SCHEMA
        or audit.get("selection_seed") != 2026100301
        or audit.get("runtime_seed") != 2026100222
        or len(audit.get("candidate_training_cases", [])) != TRAIN_CASES
        or len(audit.get("candidate_validation_cases", [])) != DEV_CASES
        or audit.get("source_prefix_tokens_total")
        != config["capture"]["total_source_tokens"]
        or audit.get("storage_projection", {}).get("source_capture_raw_bytes")
        != config["capture"]["total_raw_bytes"]
    ):
        raise CaptureError("availability audit changed")
    _validate_quartile_clarification(
        clarification=clarification,
        audit=audit,
        data=data,
        config=config,
    )
    if (
        audit["candidate_training_cases"] != data["training_cases"]
        or audit["candidate_validation_cases"] != data["validation_cases"]
    ):
        raise CaptureError("frozen cases differ from availability audit")
    _validate_audit_acceptance(acceptance, config)
    if (
        dependencies.get("schema") != DEPENDENCIES_SCHEMA
        or values["exclusion_registry"].get("schema") != REGISTRY_SCHEMA
        or preparer_review.get("schema") != PREPARER_REVIEW_SCHEMA
        or preparer_review.get("approved") is not True
    ):
        raise CaptureError("accepted data evidence changed")
    _validate_selected_row_reservation_lineage(
        config=config,
        data=data,
        readiness=readiness,
        construction=construction,
        exclusions=exclusions,
        audit=audit,
        acceptance=acceptance,
        dependencies=dependencies,
        preparer_review=preparer_review,
    )
    for label, expected in (
        ("data_audit", config["data_audit"]),
        ("audit_acceptance", config["data_audit_acceptance"]),
        ("preparer_review", config["preparer_review"]),
        ("dependency_bindings", config["dependency_bindings"]),
    ):
        if not same_content(readiness.get(label), expected):
            raise CaptureError(f"readiness {label} binding changed")
    approval = values["plan_approval"]
    if (
        approval.get("schema") != APPROVAL_SCHEMA
        or approval.get("verdict") != "APPROVE_FIXED_COVERAGE_960_PLAN"
        or approval.get("approved") is not True
        or approval.get("scope") != "prospective_plan_only"
        or approval.get("gpu_execution_approved") is not False
        or approval.get("inputs", {}).get("plan", {}).get("sha256")
        != config["plan"]["sha256"]
        or approval.get("inputs", {}).get("prospective_inputs", {}).get("sha256")
        != config["prospective_inputs"]["sha256"]
    ):
        raise CaptureError("capture plan approval changed")
    for label, record in (
        ("data", data),
        ("readiness", readiness),
        ("construction", construction),
        ("exclusions", exclusions),
        ("quartile clarification", clarification),
        ("availability audit", audit),
        ("audit acceptance", acceptance),
        ("preparer review", preparer_review),
        ("dependency bindings", dependencies),
        ("plan approval", approval),
    ):
        for key, expected in FLAGS.items():
            if record.get(key) is not expected:
                raise CaptureError(f"{label} {key} changed")
    return {**values, "paths": paths, "by_id": by_id, "ordered_ids": ordered}


def runtime_controls(config: Mapping[str, Any], torch: Any) -> dict[str, Any]:
    if (
        os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8"
        or os.environ.get("CUDA_VISIBLE_DEVICES") != config["cuda"]["gpu_uuid"]
    ):
        raise CaptureError("CUDA environment changed")
    torch.manual_seed(int(config["seed"]))
    torch.cuda.manual_seed_all(int(config["seed"]))
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.cuda.set_device(0)
    total = int(torch.cuda.get_device_properties(0).total_memory)
    torch.cuda.set_per_process_memory_fraction(
        config["cuda"]["allocator_limit_bytes"] / total, 0
    )
    return {
        "schema": "qwen-granite-coverage-960-source-runtime-controls/v1",
        "seed": int(config["seed"]),
        "cuda_seeded": True,
        "cublas_workspace_config": os.environ["CUBLAS_WORKSPACE_CONFIG"],
        "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"],
        "deterministic_algorithms": bool(torch.are_deterministic_algorithms_enabled()),
        "matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
        "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
        "allocator_limit_bytes": config["cuda"]["allocator_limit_bytes"],
        "device_total_memory": total,
        **FLAGS,
    }


def render_case(
    runtime: Any, case: Mapping[str, Any], rendering: Any
) -> dict[str, Any]:
    rendered = rendering.render_natural(runtime.tokenizer, case, scored_tokens=64)
    expected = case["render_checks"]["qwen3"]
    # Continuation rendering is checked for frozen-data identity only. It is not
    # passed to the source model; capture_source consumes prefix_ids exclusively.
    for key in ("prefix_ids", "continuation_ids", "target_ids"):
        if (
            len(rendered[key]) != expected[key]["count"]
            or canonical(rendered[key]) != expected[key]["sha256"]
        ):
            raise CaptureError(f"Qwen3 render changed for {case['id']}")
    if int(rendered["prefix_tokens"]) != expected["prefix_tokens"]:
        raise CaptureError("Qwen3 prefix tokens changed")
    return rendered


def validate_captured_source(source: Any, prefix_tokens: int) -> None:
    if (
        list(source.shape) != [SOURCE_LAYERS, prefix_tokens, SOURCE_WIDTH]
        or str(source.dtype) != "torch.float32"
    ):
        raise CaptureError("Qwen3 source capture geometry changed")
    if bool(source.requires_grad):
        raise CaptureError("Qwen3 source capture is not detached content")


def disk_guard(output: Path, written: int, next_bytes: int, limit: int) -> None:
    if written + next_bytes > limit:
        raise CaptureError("new source captures exceed the reviewed serialized cap")
    if shutil.disk_usage(output).free < next_bytes + DISK_RESERVE:
        raise CaptureError("disk reserve would be crossed by next capture")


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
        raise CaptureError("unexpected external GH200 owner")
    if admission and processes != cuda["external_owner_baseline"]:
        raise CaptureError("GH200 admission owner baseline changed")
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
        raise CaptureError("GPU capacity admission failed")

    def memory(path: str, key: str) -> int:
        for line in Path(path).read_text().splitlines():
            parts = line.split()
            if parts and parts[0] == key + ":":
                return int(parts[1]) * 1024
        raise CaptureError("host memory evidence missing")

    host = {
        "available_bytes": memory("/proc/meminfo", "MemAvailable"),
        "process_rss_bytes": memory("/proc/self/status", "VmRSS"),
    }
    if (
        host["available_bytes"] < cuda["minimum_host_available_bytes"]
        or host["process_rss_bytes"] > cuda["process_rss_ceiling_bytes"]
    ):
        raise CaptureError("host capacity gate failed")
    own = sum(row["used_bytes"] for row in processes if row["pid"] == os.getpid())
    if own > cuda["process_ceiling_bytes"]:
        raise CaptureError("own GPU ceiling exceeded")
    free_disk = shutil.disk_usage(Path(str(config["output_root"])).parent).free
    if admission and free_disk < config["tensor_budget"]["minimum_free_bytes"]:
        raise CaptureError("study disk admission failed")
    if not admission and free_disk < cuda["disk_reserve_bytes"]:
        raise CaptureError("disk reserve unavailable")
    return {
        "gpu": gpu,
        "host_memory": host,
        "processes": processes,
        "own_bytes": own,
        "free_disk_bytes": free_disk,
        "unix": time.time(),
    }


def resource_row(
    config: Mapping[str, Any], _guard: Any, torch: Any, stage: str
) -> dict[str, Any]:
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
        raise CaptureError("resource ceiling crossed")
    return row


def _cleanup(torch: Any, roster: Any, runtime: Any, path: Path) -> dict[str, Any]:
    receipt = roster._final_cleanup(torch, runtime)
    write(path, receipt)
    if receipt.get("strict_zero") is not True:
        raise CaptureError("source CUDA allocations survived cleanup")
    return receipt


def capture(config: Mapping[str, Any], claimed: str, output: Path) -> dict[str, Any]:
    import torch
    import transformers

    validated = validate_config(config)
    inputs = load_inputs(config)
    if output != Path(str(config["output_root"])) / "run-v1":
        raise CaptureError("output path changed")
    if output.exists():
        raise CaptureError(f"refusing existing output {output}")
    output.mkdir(parents=True)
    source_dir = output / "source"
    new_dir = source_dir / "new"
    new_dir.mkdir(parents=True)
    resources_path = output / "resources.jsonl"
    write(
        output / "RUN.json",
        {
            "schema": "qwen-granite-coverage-960-source-capture-run/v1",
            "pid": os.getpid(),
            "started_unix": time.time(),
            "config_sha256": claimed,
            **FLAGS,
        },
    )
    base_driver, base_config = validated["base_driver"], validated["base_config"]
    modules = base_driver.load_helpers(base_config)
    if set(modules) != HELPERS:
        raise CaptureError("accepted helper imports changed")
    manifest = json.loads(check(base_config["manifest"]).read_text())
    guard = None
    write(
        output / "admission.json",
        {
            "schema": "qwen-granite-coverage-960-source-capture-admission/v1",
            **resources(config, admission=True),
        },
    )
    disk_free = shutil.disk_usage(output).free
    if disk_free < config["tensor_budget"]["minimum_free_bytes"]:
        raise CaptureError("fixed source capture storage admission failed")
    write(
        output / "storage-admission.json",
        {
            "schema": "qwen-granite-coverage-960-source-capture-storage-admission/v1",
            "source_serialized_bytes_maximum": config["tensor_budget"][
                "source_serialized_bytes_maximum"
            ],
            "study_serialized_bytes_maximum": config["tensor_budget"][
                "study_serialized_bytes_maximum"
            ],
            "minimum_free_bytes": config["tensor_budget"]["minimum_free_bytes"],
            "reserve_bytes": DISK_RESERVE,
            "free_bytes": disk_free,
            "passed": True,
            **FLAGS,
        },
    )
    write(output / "runtime-controls.json", runtime_controls(config, torch))
    roster = modules["roster_runtime"]
    runtime = roster.NativeRuntime.__new__(roster.NativeRuntime)
    runtime.trace = []
    runtime.last_answer_evidence = None
    runtime.model = None
    primary: BaseException | None = None
    primary_text: str | None = None
    cleanup_secondary: str | None = None
    cleanup_receipt: dict[str, Any] | None = None
    records: list[dict[str, Any]] = []
    written = 0
    source = None
    started = time.perf_counter()
    capture_seconds = 0.0
    runtime_seconds = 0.0
    try:
        model_started = time.perf_counter()
        roster.NativeRuntime.__init__(
            runtime,
            torch,
            transformers,
            modules["mesh_rendering"],
            manifest,
            "qwen3",
            "cuda:0",
        )
        runtime.geometry = modules["mesh_architectures"].geometry(runtime.model)
        roster._validate_execution_domain(torch, runtime.model)
        if (
            runtime.identity != SOURCE_IDENTITY
            or runtime.model_artifacts_sha256 != SOURCE_ARTIFACT
        ):
            raise CaptureError("source model identity changed")
        model_seconds = time.perf_counter() - model_started
        before_started = time.perf_counter()
        before = roster.parameter_manifest(torch, runtime.model)
        before_seconds = time.perf_counter() - before_started
        write(output / "parameter-before.json", before)
        append(
            resources_path, resource_row(config, guard, torch, "source-model-loaded")
        )
        for index, case_id in enumerate(inputs["ordered_ids"]):
            source = None
            case = inputs["by_id"][case_id]
            rendered = render_case(runtime, case, modules["mesh_rendering"])
            try:
                capture_started = time.perf_counter()
                source = (
                    modules["transfer_runtime"]
                    .capture_source(runtime, rendered)
                    .detach()
                    .cpu()
                )
                capture_seconds += time.perf_counter() - capture_started
                proof = modules["continuation_scoring"].validate_prefill(
                    runtime.trace,
                    rendered["prefix_ids"],
                    model_id="qwen3",
                    purpose="source-prefix-capture",
                )
                validate_captured_source(source, len(rendered["prefix_ids"]))
                estimate = int(source.numel() * source.element_size()) + (2 << 20)
                append(
                    resources_path,
                    resource_row(
                        config, guard, torch, f"source-{index + 1}-before-write"
                    ),
                )
                disk_guard(
                    output,
                    written,
                    estimate,
                    config["tensor_budget"]["source_serialized_bytes_maximum"],
                )
                path = new_dir / f"{index:04d}.pt"
                with path.open("xb") as stream:
                    torch.save(
                        {
                            "schema": "qwen-granite-coverage-960-source-capture/v1",
                            "case_id": case_id,
                            "article_sha256": case["article_sha256"],
                            "source": source,
                            "source_geometry": rendered["geometry"],
                            "prefix_ids": rendered["prefix_ids"],
                            "prefix_sha256": rendered["prefix_sha256"],
                            "source_only_trace": list(runtime.trace),
                            "prefill_proof": proof,
                        },
                        stream,
                    )
                file_record = binding(path)
                written += int(file_record["bytes"])
                if (
                    written
                    > config["tensor_budget"]["source_serialized_bytes_maximum"]
                    or shutil.disk_usage(output).free < DISK_RESERVE
                ):
                    raise CaptureError("serialized captures crossed storage bound")
                record = {
                    "case_id": case_id,
                    "order_index": index,
                    "study_split": case["study_split"],
                    "provenance": "coverage_960_new_source_capture",
                    "file": file_record,
                    "stat_identity": stat_identity(path),
                    "shape": list(source.shape),
                    "dtype": str(source.dtype),
                    "article_sha256": case["article_sha256"],
                    "source_model_identity": runtime.identity,
                    "source_artifact_manifest_sha256": runtime.model_artifacts_sha256,
                    "source_geometry": rendered["geometry"],
                    "render_check": case["render_checks"]["qwen3"],
                    "prefix_ids_sha256": canonical(rendered["prefix_ids"]),
                    "source_only_trace": list(runtime.trace),
                    "prefill_proof": proof,
                    "content_hash_computed_once_at_finalization": True,
                    **FLAGS,
                }
                append(source_dir / "new-captures.jsonl", record)
                records.append(record)
            finally:
                source = None
                gc.collect()
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
        after_started = time.perf_counter()
        after = roster.parameter_manifest(torch, runtime.model)
        after_seconds = time.perf_counter() - after_started
        write(output / "parameter-after.json", after)
        if before != after:
            raise CaptureError("source model changed")
        write(
            source_dir / "combined-manifest.json",
            {
                "schema": "qwen-granite-coverage-960-source-combined-manifest/v1",
                "records": records,
                "case_ids_sha256": canonical(inputs["ordered_ids"]),
                "total_cases": TOTAL_CASES,
                "training_cases": TRAIN_CASES,
                "dev_cases": DEV_CASES,
                "reused_cases": 0,
                "new_cases": TOTAL_CASES,
                "new_bytes": written,
                "historical_files_rehashed": 0,
                "new_file_hashes_computed_once": TOTAL_CASES,
                "source_model": config["model"],
                "content_dtype": "float32",
                "source_only": True,
                "dev_continuation_or_target_forward_performed": False,
                "recipient_forward_performed": False,
                **FLAGS,
            },
        )
        write(
            source_dir / "SOURCE-CAPTURES-FROZEN.json",
            {
                "schema": "qwen-granite-coverage-960-source-captures-frozen/v1",
                "manifest": binding(source_dir / "combined-manifest.json"),
                "new_manifest": binding(source_dir / "new-captures.jsonl"),
                "new_files": TOTAL_CASES,
                "new_bytes": written,
                "source_only": True,
                "target_model_loaded": False,
                "training_performed": False,
                "dev_continuation_or_target_forward_performed": False,
                "recipient_forward_performed": False,
                "frozen_unix": time.time(),
                **FLAGS,
            },
        )
        runtime_seconds = time.perf_counter() - started
        write(
            source_dir / "timings.json",
            {
                "schema": "qwen-granite-coverage-960-source-capture-timings/v1",
                "model_load_seconds": model_seconds,
                "parameter_manifest_before_seconds": before_seconds,
                "capture_seconds": capture_seconds,
                "parameter_manifest_after_seconds": after_seconds,
                "total_seconds": runtime_seconds,
                **FLAGS,
            },
        )
        append(
            resources_path, resource_row(config, guard, torch, "source-captures-frozen")
        )
    except BaseException as error:
        primary = error
        primary_text = "".join(traceback.format_exception(error))
        if error.__traceback__ is not None:
            traceback.clear_frames(error.__traceback__)
    finally:
        source = None
        gc.collect()
        try:
            cleanup_receipt = _cleanup(
                torch, roster, runtime, output / "source-cleanup.json"
            )
        except BaseException as cleanup_error:
            cleanup_secondary = f"{type(cleanup_error).__name__}: {cleanup_error}"
            publication = try_write_error(
                output / "cleanup-error.json",
                {
                    "schema": "qwen-granite-coverage-960-source-cleanup-error/v1",
                    "error": cleanup_secondary,
                    **FLAGS,
                },
            )
            if publication is not None:
                cleanup_secondary += f"; publication_error={publication}"
            if primary is None:
                raise
    if primary is not None:
        if primary_text is not None:
            try_write_error(
                output / "primary-error.json",
                {
                    "schema": "qwen-granite-coverage-960-source-primary-error/v1",
                    "error_type": type(primary).__name__,
                    "error": str(primary),
                    "traceback": primary_text,
                    **FLAGS,
                },
            )
        raise primary.with_traceback(None)
    if (
        cleanup_secondary is not None
        or cleanup_receipt is None
        or cleanup_receipt.get("strict_zero") is not True
    ):
        raise CaptureError("source cleanup failed")
    tensor_records = [
        {"case_id": row["case_id"], "file": row["file"]} for row in records
    ]
    write(
        output / "tensor-inventory.json",
        {
            "schema": "qwen-granite-coverage-960-source-tensor-inventory/v1",
            "records": tensor_records,
            "files": len(tensor_records),
            "bytes": sum(int(row["file"]["bytes"]) for row in tensor_records),
            "new_content_hashes_computed_once_at_finalization": True,
            "historical_content_rehashed": False,
            **FLAGS,
        },
    )
    result = {
        "schema": RESULT_SCHEMA,
        "config_sha256": claimed,
        "total_cases": TOTAL_CASES,
        "training_cases": TRAIN_CASES,
        "dev_cases": DEV_CASES,
        "reused_cases": 0,
        "new_cases": TOTAL_CASES,
        "new_bytes": written,
        "runtime_seconds": runtime_seconds,
        "source_only": True,
        "source_model_loaded_then_cleaned": True,
        "target_model_loaded": False,
        "training_performed": False,
        "dev_continuation_or_target_forward_performed": False,
        "recipient_forward_performed": False,
        "model_frozen": True,
        **{
            name: dict(config[name])
            for name in (
                "base_driver",
                "base_config",
                "data",
                "data_readiness",
                "data_construction",
                "exclusions",
                "quartile_clarification",
                "data_audit",
                "data_audit_acceptance",
                "preparer_review",
                "dependency_bindings",
                "exclusion_registry",
                "plan",
                "prospective_inputs",
                "plan_approval",
            )
        },
        "admission": binding(output / "admission.json"),
        "storage_admission": binding(output / "storage-admission.json"),
        "runtime_controls": binding(output / "runtime-controls.json"),
        "parameter_before": binding(output / "parameter-before.json"),
        "parameter_after": binding(output / "parameter-after.json"),
        "resources": binding(resources_path),
        "timings": binding(source_dir / "timings.json"),
        "new_captures": binding(source_dir / "new-captures.jsonl"),
        "combined_manifest": binding(source_dir / "combined-manifest.json"),
        "captures_frozen": binding(source_dir / "SOURCE-CAPTURES-FROZEN.json"),
        "tensor_inventory": binding(output / "tensor-inventory.json"),
        "cleanup": binding(output / "source-cleanup.json"),
        "strict_zero": cleanup_receipt["strict_zero"],
        **FLAGS,
    }
    result_binding = write(output / "result.json", result)
    write(
        output / "WORK-COMPLETE.json",
        {
            "schema": "qwen-granite-coverage-960-source-capture-work-complete/v1",
            "pid": os.getpid(),
            "completed_unix": time.time(),
            "config_sha256": claimed,
            "result": result_binding,
            **FLAGS,
        },
    )
    return result


def validate_only(config: Mapping[str, Any], claimed: str) -> dict[str, Any]:
    validated = validate_config(config)
    inputs = load_inputs(config)
    modules = validated["base_driver"].load_helpers(validated["base_config"])
    if set(modules) != HELPERS:
        raise CaptureError("accepted helper imports changed")
    json.loads(check(validated["base_config"]["manifest"]).read_text())
    import torch

    if torch.cuda.is_initialized():
        raise CaptureError("CPU validation initialized CUDA")
    return {
        "schema": "qwen-granite-coverage-960-source-capture-cpu-validation/v1",
        "config_sha256": claimed,
        "cpu_validation_passed": True,
        "cases_verified": len(inputs["ordered_ids"]),
        "reused_source_files_verified": 0,
        "imported_helpers": sorted(modules),
        "torch_imported": True,
        "cuda_initialized": False,
        **FLAGS,
    }


def execute(config_path: Path, claimed: str, output: Path) -> dict[str, Any]:
    if sha256(config_path) != claimed:
        raise CaptureError("config SHA changed")
    return capture(json.loads(config_path.read_text()), claimed, output)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--config-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    if sha256(args.config) != args.config_sha256:
        raise CaptureError("config SHA changed")
    config = json.loads(args.config.read_text())
    if args.validate_only:
        print(json.dumps(validate_only(config, args.config_sha256), sort_keys=True))
        return 0
    previous = {
        name: signal.getsignal(name)
        for name in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP)
    }
    alarm_previous = signal.getsignal(signal.SIGALRM)

    def stop(signum: int, _frame: Any) -> None:
        raise CaptureError(f"received signal {signum}")

    for name in previous:
        signal.signal(name, stop)
    signal.signal(
        signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError("inner timeout"))
    )
    signal.setitimer(signal.ITIMER_REAL, INNER_TIMEOUT)
    try:
        execute(args.config, args.config_sha256, args.output)
    except BaseException as error:
        if args.output.exists() and not (args.output / "FAILED.json").exists():
            try_write_error(
                args.output / "FAILED.json",
                {
                    "schema": "qwen-granite-coverage-960-source-capture-failed/v1",
                    "error_type": type(error).__name__,
                    "error": str(error),
                    "traceback": "".join(traceback.format_exception(error)),
                    "config_sha256": args.config_sha256,
                    **FLAGS,
                },
            )
        raise
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, alarm_previous)
        for name, handler in previous.items():
            signal.signal(name, handler)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
