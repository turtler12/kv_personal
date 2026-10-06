"""Fixed one-epoch OLMo2-to-Granite adapter training phase."""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import signal
import sys
import time
import traceback
from typing import Any, Mapping, Sequence


CONFIG_SCHEMA = "olmo-granite-cache-supervision-training-config/v1"
RESULT_SCHEMA = "olmo-granite-cache-supervision-training-result/v1"
UPDATES = 2048
SCHEDULE_SHA256 = "ce32552aab226eefc733deb8a7cb81f38b7d2f559c9760b54fbe4d7930292b65"
TIMEOUT = 5400
INNER_TIMEOUT = 5280
SEED = 2026100222
DIMENSIONS = {
    "source_layers": 32,
    "source_width": 8192,
    "target_layers": 40,
    "target_width": 2048,
    "rank": 256,
    "residual_rank": 64,
}
PARAMETERS = 194_908_160
SOURCE_IDENTITY = (
    "allenai/OLMo-2-1124-7B-Instruct@470b1fba1ae01581f270116362ee4aa1b97f4c84"
)
TARGET_IDENTITY = (
    "ibm-granite/granite-3.3-8b-instruct@51dd4bc2ade4059a6bd87649d68aa11e4fb2529b"
)
TARGET_ARTIFACT = "696ec44a0e05f3f599c9157a9daa70e5d08fa2a5723a5bf69e08020f9b121e0a"
PREDECESSOR_CONFIG_SHA256 = (
    "2e08b038bb1a3268f6cf389fe749fea09ba17ef6df6a60aac483a425fce24a3d"
)
ACCEPTED_TRAIN_CORE_SHA256 = (
    "5ada9e9ed4572b8655744e6e355ad74b2806ebc7129631ea638e4a9c6a264e3a"
)
OBJECTIVE = {
    "label": "kl_cache",
    "ce_weight": 0.0,
    "kl_weight": 1.0,
    "normalized_prefix_cache_mse_weight": 0.02,
    "weight_sweep": False,
}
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
)
TOP_KEYS = {
    "schema",
    "predecessor_config",
    "worker_id",
    "seed",
    "helpers",
    "data",
    "data_readiness",
    "capture_acceptance",
    "capture_result",
    "capture_physical_closure",
    "source_manifest",
    "initialization_acceptance",
    "initialization_result",
    "initialization_physical_closure",
    "initialized_checkpoint",
    "initialized_checkpoint_metadata",
    "initialized_adapter_manifest",
    "seeded_control_checkpoint",
    "seeded_control_metadata",
    "seeded_control_proof",
    "fresh_dev_acceptance",
    "fresh_dev_cases",
    "prospective_inputs",
    "primary_mapping",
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
}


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


def same_content_binding(left: Any, right: Any) -> bool:
    return (
        isinstance(left, Mapping)
        and isinstance(right, Mapping)
        and left.get("bytes") == right.get("bytes")
        and left.get("sha256") == right.get("sha256")
    )


def write(path: Path, value: Any) -> dict[str, Any]:
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    return binding(path)


def append(path: Path, value: Any) -> None:
    with path.open("a") as stream:
        stream.write(
            json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
            + "\n"
        )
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
        raise TrainingPhaseError("TRAIN order must contain exactly 2048 cases")
    rows = [
        {"step": index, "epoch": 1, "case_id": str(row["case_id"])}
        for index, row in enumerate(training_order, 1)
    ]
    if len({row["case_id"] for row in rows}) != UPDATES:
        raise TrainingPhaseError("TRAIN schedule must contain 2048 unique cases")
    return rows


def validate_fixed_schedule(
    rows: Sequence[Mapping[str, Any]],
    prospective: Mapping[str, Any],
    source_manifest: Mapping[str, Any],
    config: Mapping[str, Any],
) -> None:
    fixed = prospective.get("fixed_training")
    accepted = prospective.get("accepted_evidence_bindings", {}).get(
        "accepted_training_source_manifest"
    )
    if (
        prospective.get("schema")
        != "olmo-granite-cache-supervision-prospective-inputs/v1"
        or not isinstance(fixed, Mapping)
        or fixed.get("schedule_sha256") != SCHEDULE_SHA256
        or canonical(rows) != SCHEDULE_SHA256
        or not same_content_binding(accepted, source_manifest)
        or not same_content_binding(
            fixed.get("initialized_checkpoint"), config["initialized_checkpoint"]
        )
        or fixed.get("updates") != UPDATES
        or fixed.get("cases") != UPDATES
        or fixed.get("epochs") != 1
        or fixed.get("seed") != SEED
        or fixed.get("scored_tokens") != 64
        or fixed.get("mapping") != "primary_monotone"
        or fixed.get("optimizer")
        != {
            "name": "AdamW",
            "lr": 1e-5,
            "eps": 1e-6,
            "weight_decay": 0.01,
            "betas": [0.9, 0.999],
            "foreach": False,
            "clip_norm": 1.0,
            "fresh_state": True,
        }
    ):
        raise TrainingPhaseError("accepted TRAIN schedule changed")


def validate_prospective_timeouts(config: Mapping[str, Any], prospective: Mapping[str, Any]) -> None:
    bounds = prospective.get("resource_contract", {})
    if (config.get("timeout_seconds") != bounds.get("training_outer_timeout_seconds")
            or config.get("inner_timeout_seconds") != bounds.get("training_inner_timeout_seconds")):
        raise TrainingPhaseError("prospective training timeout bounds changed")


def validate_file_inventory(config: Mapping[str, Any]) -> None:
    metadata = [
        *config["helpers"].values(),
        *config["code"].values(),
        *(
            config[key]
            for key in (
                "data",
                "data_readiness",
                "capture_acceptance",
                "capture_result",
                "capture_physical_closure",
                "source_manifest",
                "initialization_acceptance",
                "initialization_result",
                "initialization_physical_closure",
                "initialized_checkpoint_metadata",
                "initialized_adapter_manifest",
                "seeded_control_metadata",
                "seeded_control_proof",
                "fresh_dev_acceptance",
                "fresh_dev_cases",
                "prospective_inputs",
                "manifest",
                "plan",
                "plan_approval",
                "predecessor_config",
            )
        ),
    ]
    for record in metadata:
        check(record)
    stat_check(config["initialized_checkpoint"])
    stat_check(config["seeded_control_checkpoint"])


def validate_predecessor_contract(config: Mapping[str, Any]) -> None:
    """Prove that the accepted training contract changed only at declared seams."""
    predecessor_path = check(config["predecessor_config"])
    if sha256(predecessor_path) != PREDECESSOR_CONFIG_SHA256:
        raise TrainingPhaseError("accepted predecessor config changed")
    predecessor = json.loads(predecessor_path.read_text())
    predecessor_keys = TOP_KEYS - {"predecessor_config"}
    if (
        set(predecessor) != predecessor_keys
        or predecessor.get("schema") != "olmo-granite-selected-layer-training-config/v1"
    ):
        raise TrainingPhaseError("accepted predecessor config contract changed")
    changed = {
        "schema",
        "helpers",
        "fresh_dev_acceptance",
        "fresh_dev_cases",
        "prospective_inputs",
        "plan",
        "plan_approval",
        "code",
        "output_root",
        "timeout_seconds",
        "inner_timeout_seconds",
        "training",
    }
    for key in predecessor_keys - changed:
        if config.get(key) != predecessor.get(key):
            raise TrainingPhaseError(f"undeclared predecessor field changed: {key}")
    old_helpers = predecessor.get("helpers")
    new_helpers = config.get("helpers")
    if not isinstance(old_helpers, Mapping) or not isinstance(new_helpers, Mapping):
        raise TrainingPhaseError("helper contract changed")
    for key in HELPERS - {"objective_switch"}:
        if new_helpers.get(key) != old_helpers.get(key):
            raise TrainingPhaseError(f"accepted helper changed: {key}")
    if (
        old_helpers.get("train_core", {}).get("sha256")
        != ACCEPTED_TRAIN_CORE_SHA256
        or new_helpers.get("train_core", {}).get("sha256")
        != ACCEPTED_TRAIN_CORE_SHA256
        or new_helpers.get("objective_switch") == old_helpers.get("objective_switch")
    ):
        raise TrainingPhaseError("objective-only helper delta changed")


def validate_initialization_lineage(
    result: Mapping[str, Any],
    report: Mapping[str, Any],
    proof: Mapping[str, Any],
    initialized_manifest: Mapping[str, Any],
    config: Mapping[str, Any],
) -> None:
    mapping = config["primary_mapping"]
    case_ids = report.get("case_ids")
    declarations = report.get("declarations")
    reports = report.get("reports")
    if (
        report.get("schema") != "olmo-granite-selected-layer-initialization-report/v1"
        or not same_content_binding(
            report.get("seeded_control_proof"), config.get("seeded_control_proof")
        )
        or not isinstance(case_ids, list)
        or len(case_ids) != 16
        or report.get("case_ids_sha256") != canonical(case_ids)
        or report.get("mapping") != mapping
        or report.get("mapping_sha256") != canonical(mapping)
        or report.get("layers") != 40
        or report.get("ridge") != 0.01
        or report.get("maximum_tokens") != 16384
        or not isinstance(declarations, list)
        or len(declarations) != 16
        or [row.get("case_id") for row in declarations] != case_ids
        or not isinstance(reports, list)
        or len(reports) != 40
        or [row.get("layer") for row in reports] != list(range(40))
        or report.get("adapter_manifest") != initialized_manifest
    ):
        raise TrainingPhaseError("map-specific initializer report changed")
    if (
        proof.get("schema") != "olmo-granite-selected-layer-seeded-control-proof/v1"
        or proof.get("dimensions") != DIMENSIONS
        or proof.get("mapping") != "primary_monotone"
        or proof.get("mapping_sha256") != canonical(mapping)
        or proof.get("seed") != SEED
        or proof.get("pre_initialization_state_equal") is not True
        or proof.get("storage_aliased") is not False
        or proof.get("original_normalization_preserved") is not True
        or not isinstance(proof.get("state_rows"), int)
    ):
        raise TrainingPhaseError("mapping-matched seeded control proof changed")
    for label, record in (
        ("initializer report", report),
        ("seeded control proof", proof),
    ):
        for key, expected in FLAGS.items():
            if record.get(key) is not expected:
                raise TrainingPhaseError(f"{label} {key} changed")


def validate_config(
    config: Mapping[str, Any], path: Path, claimed: str
) -> dict[str, Any]:
    if (
        set(config) != TOP_KEYS
        or config.get("schema") != CONFIG_SCHEMA
        or sha256(path) != claimed
    ):
        raise TrainingPhaseError("config contract or SHA changed")
    if (
        config.get("worker_id") != "h100"
        or config.get("seed") != SEED
        or config.get("timeout_seconds") != TIMEOUT
        or config.get("inner_timeout_seconds") != INNER_TIMEOUT
        or config.get("dimensions") != DIMENSIONS
        or config.get("flags") != FLAGS
        or config.get("training")
        != {
            "updates": UPDATES,
            "epochs": 1,
            "cases": UPDATES,
            "objective": "kl_cache",
            "scored_tokens": 64,
        }
    ):
        raise TrainingPhaseError("fixed training contract changed")
    if set(config.get("helpers", {})) != HELPERS or set(config.get("code", {})) != {
        "driver",
        "launcher",
    }:
        raise TrainingPhaseError("helper/code inventory changed")
    validate_file_inventory(config)
    validate_predecessor_contract(config)
    objective_path = check(config["helpers"]["objective_switch"])
    local_objective = Path(__file__).with_name("objective_switch.py")
    if (
        objective_path.resolve() != local_objective.resolve()
        or load_module("objective_switch_contract", objective_path).specification(
            "kl_cache"
        )
        != OBJECTIVE
    ):
        raise TrainingPhaseError("cache-supervision objective changed")
    if check(config["code"]["driver"]).resolve() != Path(__file__).resolve():
        raise TrainingPhaseError("active driver is not bound")
    if config.get("cuda") != {
        "device": "cuda:0",
        "gpu_uuid": "GPU-884d201e-f9b6-7c1f-7dce-0fed92e25b2e",
        "protected_pid": 68068,
        "minimum_free_bytes": 50 << 30,
        "allocator_limit_bytes": 44 << 30,
        "process_ceiling_bytes": 43 << 30,
        "minimum_host_available_bytes": 64 << 30,
        "process_rss_ceiling_bytes": 64 << 30,
        "disk_reserve_bytes": 30 << 30,
    }:
        raise TrainingPhaseError("CUDA resource contract changed")
    if config.get("lock") != {
        "path": "/home/ubuntu/model-mesh-20260926/.counterfactual-cuda-fp32.lock",
        "device": 64769,
        "inode": 30718008,
    }:
        raise TrainingPhaseError("persistent lock contract changed")
    if config.get("output_root") != (
        "/home/ubuntu/model-mesh-20260926/olmo-granite-cache-supervision-v1/"
        "training-v1/attempt-v1"
    ):
        raise TrainingPhaseError("training output root changed")
    if config.get("models") != {
        "source": {
            "identity": SOURCE_IDENTITY,
            "load_dtype": "float16",
            "execution_dtype": "float32",
        },
        "target": {
            "identity": TARGET_IDENTITY,
            "artifact_manifest_sha256": TARGET_ARTIFACT,
            "load_dtype": "bfloat16",
            "execution_dtype": "float32",
        },
    }:
        raise TrainingPhaseError("model contract changed")
    if config.get("tensor_budget") != {
        "endpoint_bytes_maximum": 1 << 30,
        "disk_reserve_bytes": 30 << 30,
    }:
        raise TrainingPhaseError("tensor budget changed")
    data = json.loads(check(config["data"]).read_text())
    training_cases = data.get("training_cases")
    order = data.get("training_order")
    if (
        not isinstance(training_cases, list)
        or not isinstance(order, list)
        or len(training_cases) != UPDATES
    ):
        raise TrainingPhaseError("route TRAIN inventory changed")
    rows = schedule(order)
    prospective = json.loads(check(config["prospective_inputs"]).read_text())
    if prospective.get("intervention", {}).get("objective") != OBJECTIVE:
        raise TrainingPhaseError("prospective cache-supervision objective changed")
    indexed = {str(row["id"]): row for row in training_cases}
    validate_fixed_schedule(rows, prospective, config["source_manifest"], config)
    validate_prospective_timeouts(config, prospective)
    if len(indexed) != UPDATES or {row["case_id"] for row in rows} != set(indexed):
        raise TrainingPhaseError("route TRAIN schedule differs from cases")
    if data.get("training_order_sha256") != canonical(order):
        raise TrainingPhaseError("route TRAIN order digest changed")
    capture = json.loads(check(config["capture_result"]).read_text())
    capture_physical = json.loads(check(config["capture_physical_closure"]).read_text())
    manifest = json.loads(check(config["source_manifest"]).read_text())
    acceptance = json.loads(check(config["capture_acceptance"]).read_text())
    if (
        capture.get("schema") != "olmo-granite-route-source-capture-result/v1"
        or capture.get("combined_manifest", {}).get("sha256")
        != config["source_manifest"]["sha256"]
        or acceptance.get("schema")
        != "olmo-granite-route-source-capture-independent-acceptance/v1"
        or acceptance.get("verdict") != "ACCEPT_VALID_SOURCE_CAPTURE_PHASE"
        or acceptance.get("approved") is not True
        or acceptance.get("config_sha256") != capture.get("config_sha256")
        or acceptance.get("result", {}).get("sha256")
        != config["capture_result"]["sha256"]
        or acceptance.get("physical_closure", {}).get("sha256")
        != config["capture_physical_closure"]["sha256"]
        or len(manifest.get("records", [])) != 2112
    ):
        raise TrainingPhaseError("accepted source capture lineage changed")
    records = manifest["records"]
    scheduled_ids = [row["case_id"] for row in rows]
    operative_records = [
        row for row in records if str(row.get("case_id")) in set(scheduled_ids)
    ]
    if len(operative_records) != UPDATES or {
        str(row.get("case_id")) for row in operative_records
    } != set(scheduled_ids):
        raise TrainingPhaseError("operative TRAIN source inventory changed")
    new_bindings = [
        row["file"] for row in records if row.get("provenance") == "new_source_capture"
    ]
    reused_identities = [
        row["stat_identity"]
        for row in records
        if row.get("provenance") == "accepted_fit_reuse"
    ]
    if (
        capture_physical.get("schema")
        != "olmo-granite-route-source-capture-physical-closure/v1"
        or capture_physical.get("verdict") != "PASS_SOURCE_CAPTURE_PHYSICAL_CLOSURE"
        or capture_physical.get("result", {}).get("sha256")
        != config["capture_result"]["sha256"]
        or capture_physical.get("config", {}).get("sha256")
        != capture.get("config_sha256")
        or capture_physical.get("prehash_metadata_validated") is not True
        or capture_physical.get("new_tensor_files_rehashed") != 2092
        or int(capture_physical.get("new_tensor_bytes_rehashed", 1 << 50))
        + int(config["tensor_budget"]["endpoint_bytes_maximum"])
        + (1 << 30)
        > (1 << 40)
        or capture_physical.get("new_tensor_bindings") != new_bindings
        or capture_physical.get("reused_files_statted") != 20
        or capture_physical.get("reused_stat_identities") != reused_identities
        or capture_physical.get("historical_files_rehashed") != 0
        or not isinstance(capture_physical.get("task_pids_absent"), list)
        or len(capture_physical["task_pids_absent"]) != 2
        or len(set(capture_physical["task_pids_absent"])) != 2
        or any(
            isinstance(pid, bool) or not isinstance(pid, int) or pid <= 0
            for pid in capture_physical["task_pids_absent"]
        )
        or capture_physical.get("original_lock_released") is not True
        or capture_physical.get("protected_pid_present") != 68068
        or capture_physical.get("strict_zero_cleanup") is not True
    ):
        raise TrainingPhaseError("source capture physical closure changed")
    readiness = json.loads(check(config["data_readiness"]).read_text())
    if (
        readiness.get("schema") != "olmo-granite-route-data-readiness/v1"
        or readiness.get("verdict") != "PASS_POSITIVE_FIT_GATED_DATA_FREEZE"
        or readiness.get("cases_sha256") != canonical(data)
    ):
        raise TrainingPhaseError("route data readiness changed")
    init_acceptance = json.loads(check(config["initialization_acceptance"]).read_text())
    init_result = json.loads(check(config["initialization_result"]).read_text())
    init_physical = json.loads(
        check(config["initialization_physical_closure"]).read_text()
    )
    metadata = json.loads(check(config["initialized_checkpoint_metadata"]).read_text())
    control_metadata = json.loads(check(config["seeded_control_metadata"]).read_text())
    initialized_manifest = json.loads(
        check(config["initialized_adapter_manifest"]).read_text()
    )
    initialization_report = json.loads(check(init_result["report"]).read_text())
    seeded_control_proof = json.loads(check(config["seeded_control_proof"]).read_text())
    pre_initialization_manifest = json.loads(
        check(initialization_report["pre_initialization_adapter"]).read_text()
    )
    mapping = config.get("primary_mapping")
    if (
        not isinstance(mapping, list)
        or len(mapping) != 40
        or mapping != sorted(mapping)
        or any(type(value) is not int or value < 0 or value >= 32 for value in mapping)
        or canonical(mapping)
        != "66601e8fdf7a5d3b13538c491d2ae7dc8caded580397bbc77090ad52a42c00f5"
    ):
        raise TrainingPhaseError("frozen primary mapping changed")
    if (
        init_acceptance.get("schema")
        != "olmo-granite-selected-layer-initialization-independent-acceptance/v1"
        or init_acceptance.get("verdict") != "ACCEPT_VALID_MAP_SPECIFIC_INITIALIZATION"
        or init_acceptance.get("approved") is not True
        or not same_content_binding(
            init_acceptance.get("result"), config["initialization_result"]
        )
        or not same_content_binding(
            init_acceptance.get("physical_closure"),
            config["initialization_physical_closure"],
        )
        or init_result.get("schema")
        != "olmo-granite-selected-layer-initialization-result/v1"
        or init_result.get("mapping") != "primary_monotone"
        or init_result.get("mapping_sha256") != canonical(mapping)
        or init_physical.get("schema")
        != "olmo-granite-selected-layer-initialization-physical-closure/v1"
        or init_physical.get("verdict")
        != "PASS_SELECTED_LAYER_INITIALIZATION_PHYSICAL_CLOSURE"
        or not same_content_binding(
            init_physical.get("result"), config["initialization_result"]
        )
        or init_physical.get("source_files_statted") != 16
        or init_physical.get("historical_tensor_files_rehashed") != 0
        or init_physical.get("new_checkpoint_files_hashed") != 2
        or init_physical.get("strict_zero_cleanup") is not True
    ):
        raise TrainingPhaseError("accepted map-specific initialization changed")
    if (
        metadata.get("schema")
        != "olmo-granite-selected-layer-initialization-checkpoint/v1"
        or metadata.get("label") != "initialized-primary-monotone"
        or metadata.get("step") != 0
        or metadata.get("dimensions") != DIMENSIONS
        or metadata.get("mapping") != "primary_monotone"
        or metadata.get("mapping_values") != mapping
        or not same_content_binding(
            metadata.get("checkpoint"), config["initialized_checkpoint"]
        )
        or metadata.get("adapter_manifest") != initialized_manifest
        or control_metadata.get("schema")
        != "olmo-granite-selected-layer-initialization-checkpoint/v1"
        or control_metadata.get("label") != "seeded-untrained"
        or control_metadata.get("step") != 0
        or control_metadata.get("mapping_values") != mapping
        or not same_content_binding(
            control_metadata.get("checkpoint"), config["seeded_control_checkpoint"]
        )
        or control_metadata.get("adapter_manifest") != pre_initialization_manifest
        or not same_content_binding(
            init_result.get("initialized_checkpoint"),
            config["initialized_checkpoint_metadata"],
        )
        or not same_content_binding(
            init_result.get("seeded_control"), config["seeded_control_metadata"]
        )
    ):
        raise TrainingPhaseError("map-specific checkpoint lineage changed")
    validate_initialization_lineage(
        init_result,
        initialization_report,
        seeded_control_proof,
        initialized_manifest,
        config,
    )
    identities = init_physical.get("new_checkpoint_identities")
    if not isinstance(identities, list) or len(identities) != 2:
        raise TrainingPhaseError("initializer checkpoint physical inventory changed")
    for checkpoint in (
        config["initialized_checkpoint"],
        config["seeded_control_checkpoint"],
    ):
        if not any(
            same_content_binding(identity, checkpoint) for identity in identities
        ):
            raise TrainingPhaseError("initializer checkpoint physical binding changed")
    plan_approval = json.loads(check(config["plan_approval"]).read_text())
    if (
        plan_approval.get("schema")
        != "olmo-granite-cache-supervision-plan-review/v1"
        or plan_approval.get("verdict") != "APPROVE_FIXED_CACHE_SUPERVISION_PLAN"
        or plan_approval.get("approved") is not True
        or not same_content_binding(plan_approval.get("plan"), config["plan"])
        or not same_content_binding(
            plan_approval.get("prospective_inputs"), config["prospective_inputs"]
        )
    ):
        raise TrainingPhaseError("cache-supervision plan approval changed")
    fresh = json.loads(check(config["fresh_dev_acceptance"]).read_text())
    fresh_cases = json.loads(check(config["fresh_dev_cases"]).read_text())
    fresh_ids = fresh_cases.get("case_ids") or fresh_cases.get("validation_ids")
    if (
        fresh.get("schema")
        != "olmo-granite-cache-supervision-fresh-dev-independent-acceptance/v1"
        or fresh.get("verdict") != "ACCEPT_FROZEN_FRESH_DEV_COHORT"
        or fresh.get("approved") is not True
        or fresh.get("final_dev_frozen") is not True
        or fresh.get("cases") != 64
        or not same_content_binding(fresh.get("candidate"), config["fresh_dev_cases"])
        or not isinstance(fresh_ids, list)
        or len(fresh_ids) != 64
        or fresh.get("ordered_case_ids_sha256") != canonical(fresh_ids)
    ):
        raise TrainingPhaseError("fresh DEV metadata freeze changed")
    for label, record in (
        ("capture acceptance", acceptance),
        ("capture result", capture),
        ("capture physical closure", capture_physical),
        ("initialization acceptance", init_acceptance),
        ("initialization result", init_result),
        ("initialization physical closure", init_physical),
        ("plan approval", plan_approval),
        ("fresh DEV acceptance", fresh),
    ):
        for key, expected in FLAGS.items():
            if record.get(key) is not expected:
                raise TrainingPhaseError(f"{label} {key} changed")
    checkpoint_identities = {
        str(identity["path"]): {
            key: identity[key]
            for key in ("path", "bytes", "device", "inode", "mtime_ns")
        }
        for identity in identities
    }
    return {
        "data": data,
        "schedule": rows,
        "indexed": indexed,
        "source_manifest": manifest,
        "operative_source_records": operative_records,
        "checkpoint_identities": checkpoint_identities,
    }


def load_source(record: Mapping[str, Any], torch: Any) -> Mapping[str, Any]:
    file_record = record.get("file")
    if not isinstance(file_record, Mapping):
        raise TrainingPhaseError("source capture file binding missing")
    path = Path(str(file_record.get("path")))
    stat_result = path.stat()
    observed_identity = {
        "path": str(path),
        "bytes": stat_result.st_size,
        "device": stat_result.st_dev,
        "inode": stat_result.st_ino,
        "mtime_ns": stat_result.st_mtime_ns,
    }
    if (
        not path.is_file()
        or path.is_symlink()
        or stat_result.st_size != file_record.get("bytes")
        or observed_identity != record.get("stat_identity")
    ):
        raise TrainingPhaseError("source capture physical identity changed")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if stat_identity(path) != record.get("stat_identity"):
        raise TrainingPhaseError("source capture changed during load")
    source = payload.get("source")
    expected_schema = (
        None
        if record.get("provenance") == "accepted_fit_reuse"
        else "olmo-granite-route-source-capture/v1"
    )
    if (
        record.get("provenance") not in {"accepted_fit_reuse", "new_source_capture"}
        or payload.get("schema") != expected_schema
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


def optimizer_state_proof(
    optimizer: Any, adapter: Any, torch: Any, expected_step: int
) -> dict[str, Any]:
    parameters = list(adapter.parameters())
    state = optimizer.state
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
        "schema": "olmo-granite-route-optimizer-state/v1",
        "parameters": len(rows),
        "expected_step": expected_step,
        "rows": rows,
        **FLAGS,
    }


def endpoint_change_proof(
    initialized: Mapping[str, Any], endpoint: Mapping[str, Any]
) -> dict[str, Any]:
    def structure(row: Mapping[str, Any]) -> tuple[Any, ...]:
        return (row.get("name"), row.get("shape"), row.get("dtype"), row.get("count"))

    start_rows = initialized.get("tensors")
    end_rows = endpoint.get("tensors")
    if (
        not isinstance(start_rows, list)
        or not isinstance(end_rows, list)
        or initialized.get("tensor_count") != len(end_rows)
        or initialized.get("tensor_count") != endpoint.get("tensor_count")
        or [structure(row) for row in start_rows]
        != [structure(row) for row in end_rows]
    ):
        raise TrainingPhaseError("endpoint adapter structure changed")
    changed = sum(
        left.get("native_sha256") != right.get("native_sha256")
        for left, right in zip(start_rows, end_rows, strict=True)
    )
    if (
        initialized.get("manifest_sha256") == endpoint.get("manifest_sha256")
        or changed <= 0
    ):
        raise TrainingPhaseError("endpoint adapter did not change")
    return {
        "schema": "olmo-granite-cache-supervision-training-endpoint-change-proof/v1",
        "initialized_manifest_sha256": initialized["manifest_sha256"],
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
    checkpoint_path = out / "adapter-endpoint-primary-monotone-kl-cache-02048.pt"
    state = {name: value.detach().cpu() for name, value in adapter.state_dict().items()}
    tensor_bytes = sum(
        int(value.numel() * value.element_size()) for value in state.values()
    )
    if tensor_bytes > int(config["tensor_budget"]["endpoint_bytes_maximum"]):
        raise TrainingPhaseError("endpoint exceeds fixed 1 GiB tensor budget")
    if __import__("shutil").disk_usage(out).free < tensor_bytes + int(
        config["tensor_budget"]["disk_reserve_bytes"]
    ):
        raise TrainingPhaseError("endpoint would consume fixed disk reserve")
    payload = {
        "schema": "olmo-granite-cache-supervision-training-checkpoint/v1",
        "label": "endpoint-primary-monotone-kl-cache-02048",
        "step": UPDATES,
        "dimensions": DIMENSIONS,
        "mapping": "primary_monotone",
        "seed": SEED,
        "objective": "kl_cache",
        "state_dict": state,
        **FLAGS,
    }
    with checkpoint_path.open("xb") as stream:
        torch.save(payload, stream)
    metadata = {key: value for key, value in payload.items() if key != "state_dict"} | {
        "checkpoint": binding(checkpoint_path),
        "adapter_manifest": roster.parameter_manifest(torch, adapter),
    }
    write(out / "adapter-endpoint-primary-monotone-kl-cache-02048.json", metadata)
    return metadata


def execute(config_path: Path, claimed: str, output: Path) -> dict[str, Any]:
    config = json.loads(config_path.read_text())
    inputs = validate_config(config, config_path, claimed)
    prepare_output(output)
    run = output
    write(
        run / "RUN.json",
        {
            "schema": "olmo-granite-cache-supervision-training-run/v1",
            "pid": os.getpid(),
            "started_unix": time.time(),
            "config_sha256": claimed,
            "worker_id": "h100",
        },
    )
    mods = load_helpers(config)
    if mods["objective_switch"].specification("kl_cache") != OBJECTIVE:
        raise TrainingPhaseError("cache-supervision objective changed")
    admission = mods["resource_guard"].resources(dict(config), admission=True)
    write(
        run / "admission.json",
        {"schema": "olmo-granite-cache-supervision-training-admission/v1", **admission},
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
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.cuda.set_device(0)
    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(
        config["cuda"]["allocator_limit_bytes"] / total, 0
    )
    write(
        run / "runtime-controls.json",
        {
            "schema": "olmo-granite-cache-supervision-training-runtime-controls/v1",
            "seed": SEED,
            "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"],
            "cublas_workspace_config": os.environ["CUBLAS_WORKSPACE_CONFIG"],
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
            "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
            "allocator_limit_bytes": config["cuda"]["allocator_limit_bytes"],
            **FLAGS,
        },
    )
    training = run / "training"
    training.mkdir()
    resources = run / "resources.jsonl"
    runtime = adapter = optimizer = None
    primary: BaseException | None = None
    try:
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
        write(run / "model-before.json", model_before)
        append(
            resources,
            mods["fit_probe"].resource_row(
                config, mods["resource_guard"], torch, "target-model-loaded"
            ),
        )
        adapter_class = mods["selected_layer_training"].mapped_adapter_class(
            mods["mesh_adapter"].PositionAwareAdapter, "primary_monotone", torch
        )
        adapter = adapter_class(**DIMENSIONS).to(device="cpu", dtype=torch.float32)
        initialized_path = stat_check(config["initialized_checkpoint"])
        initialized_before = stat_identity(initialized_path)
        expected_initialized = inputs["checkpoint_identities"].get(
            str(initialized_path)
        )
        control_path = stat_check(config["seeded_control_checkpoint"])
        control_before = stat_identity(control_path)
        expected_control = inputs["checkpoint_identities"].get(str(control_path))
        if (
            initialized_before != expected_initialized
            or control_before != expected_control
        ):
            raise TrainingPhaseError("accepted initializer checkpoint stat changed")
        checkpoint = torch.load(initialized_path, map_location="cpu", weights_only=True)
        if stat_identity(initialized_path) != initialized_before:
            raise TrainingPhaseError("initialized checkpoint changed during load")
        if (
            checkpoint.get("label") != "initialized-primary-monotone"
            or checkpoint.get("step") != 0
            or checkpoint.get("mapping") != "primary_monotone"
            or checkpoint.get("mapping_values") != config["primary_mapping"]
        ):
            raise TrainingPhaseError("map-specific initialized checkpoint changed")
        adapter.load_state_dict(checkpoint["state_dict"], strict=True)
        checkpoint = None
        adapter.to("cuda:0", dtype=torch.float32)
        initialized_manifest = json.loads(
            check(config["initialized_adapter_manifest"]).read_text()
        )
        if mods["fit_probe"]._manifest(torch, roster, adapter) != initialized_manifest:
            raise TrainingPhaseError("initialized-start adapter manifest changed")
        optimizer = mods["train_core"].build_optimizer(adapter, torch)
        if optimizer.state:
            raise TrainingPhaseError("fresh AdamW did not start with empty state")
        source_rows = {
            str(row["case_id"]): row for row in inputs["operative_source_records"]
        }
        updates_path = training / "updates.jsonl"
        started = time.perf_counter()
        for schedule_row in inputs["schedule"]:
            case_id = schedule_row["case_id"]
            source_payload = source = plan = None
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
                measured = mods["train_core"].train_step(
                    runtime,
                    adapter,
                    source,
                    plan,
                    rendered,
                    optimizer,
                    torch,
                    "kl_cache",
                )
                append(
                    resources,
                    mods["fit_probe"].resource_row(
                        config,
                        mods["resource_guard"],
                        torch,
                        f"update-{schedule_row['step']}-before-barrier",
                    ),
                )
                append(updates_path, {**schedule_row, **measured, **FLAGS})
                if schedule_row["step"] == 1:
                    write(
                        training / "optimizer-state-after-first-update.json",
                        optimizer_state_proof(optimizer, adapter, torch, 1),
                    )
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
            endpoint_change_proof(initialized_manifest, endpoint["adapter_manifest"]),
        )
        initialized_after = stat_identity(initialized_path)
        control_after = stat_identity(control_path)
        if initialized_before != initialized_after or control_before != control_after:
            raise TrainingPhaseError(
                "initializer checkpoint identity changed during training"
            )
        initialized_identity = write(
            training / "initialized-checkpoint-identity.json",
            {
                "schema": "olmo-granite-route-initialized-checkpoint-identity/v1",
                "binding": dict(config["initialized_checkpoint"]),
                "before": initialized_before,
                "after": initialized_after,
                "seeded_control_binding": dict(config["seeded_control_checkpoint"]),
                "seeded_control_before": control_before,
                "seeded_control_after": control_after,
                "unchanged": True,
                **FLAGS,
            },
        )
        summary = {
            "schema": "olmo-granite-cache-supervision-training-summary/v1",
            "updates": UPDATES,
            "epochs": 1,
            "cases": UPDATES,
            "objective": "kl_cache",
            "schedule_sha256": canonical(inputs["schedule"]),
            "updates_file": binding(updates_path),
            "training_seconds": training_seconds,
            "fresh_optimizer": True,
            "starting_checkpoint": dict(config["initialized_checkpoint"]),
            **FLAGS,
        }
        summary_binding = write(training / "summary.json", summary)
        endpoint_binding = binding(
            training / "adapter-endpoint-primary-monotone-kl-cache-02048.json"
        )
        frozen = write(
            training / "ENDPOINT-FROZEN.json",
            {
                "schema": "olmo-granite-cache-supervision-training-endpoint-frozen/v1",
                "endpoint": endpoint_binding,
                "training_summary": summary_binding,
                "endpoint_change_proof": endpoint_change,
                "final_optimizer_state": final_optimizer_state,
                "initialized_checkpoint_identity": initialized_identity,
                "updates": UPDATES,
                "evaluation_observed": False,
                **FLAGS,
            },
        )
        model_after = mods["fit_probe"]._manifest(torch, roster, runtime.model)
        write(run / "model-after.json", model_after)
        if model_before != model_after:
            raise TrainingPhaseError("Granite model changed during route training")
        append(
            resources,
            mods["fit_probe"].resource_row(
                config, mods["resource_guard"], torch, "completed"
            ),
        )
        adapter = None
        gc.collect()
        cleanup = mods["fit_probe"]._cleanup(
            torch, roster, runtime, run / "cleanup.json"
        )
        runtime = None
        result = {
            "schema": RESULT_SCHEMA,
            "config_sha256": claimed,
            "training_summary": summary_binding,
            "endpoint": endpoint_binding,
            "endpoint_frozen": frozen,
            "optimizer_state_after_first_update": binding(
                training / "optimizer-state-after-first-update.json"
            ),
            "optimizer_state_final": final_optimizer_state,
            "endpoint_change_proof": endpoint_change,
            "initialized_checkpoint_identity": initialized_identity,
            "resources": binding(resources),
            "model_before": binding(run / "model-before.json"),
            "model_after": binding(run / "model-after.json"),
            "cleanup": binding(run / "cleanup.json"),
            "strict_zero": cleanup["strict_zero"],
            "updates": UPDATES,
            "training_performed": True,
            "evaluation_performed": False,
            "source_capture_reused": True,
            "fresh_optimizer": True,
            **FLAGS,
            "initialization_acceptance": dict(config["initialization_acceptance"]),
            "fresh_dev_prerequisite": dict(config["fresh_dev_acceptance"]),
        }
        result_binding = write(run / "result.json", result)
        write(
            run / "WORK-COMPLETE.json",
            {
                "schema": "olmo-granite-cache-supervision-training-work-complete/v1",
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
        try:
            write(
                run / "primary-error.json",
                {
                    "error_type": type(error).__name__,
                    "error_message": str(error),
                    "traceback": traceback.format_exc(),
                    **FLAGS,
                },
            )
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
                mods["fit_probe"]._cleanup(
                    torch,
                    mods["roster_runtime"],
                    runtime,
                    run / "cleanup-error-state.json",
                )
            except BaseException as cleanup_error:
                try:
                    write(
                        run / "cleanup-error.json",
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


def validate_only(config_path: Path, claimed: str) -> dict[str, Any]:
    config = json.loads(config_path.read_text())
    validated = validate_config(config, config_path, claimed)
    for record in validated["operative_source_records"]:
        file_record = record.get("file")
        if not isinstance(file_record, Mapping):
            raise TrainingPhaseError("source capture file binding missing")
        path = Path(str(file_record.get("path")))
        if stat_identity(path) != record.get("stat_identity"):
            raise TrainingPhaseError("TRAIN source stat changed")
    imported = sorted(load_helpers(config))
    import torch

    if torch.cuda.is_initialized():
        raise TrainingPhaseError("CPU validation initialized CUDA")
    return {
        "schema": "olmo-granite-cache-supervision-training-cpu-validation/v1",
        "config_sha256": claimed,
        "cpu_validation_passed": True,
        "imported_helpers": sorted(imported),
        "torch_imported": True,
        "source_files_statted": len(validated["operative_source_records"]),
        "tensor_values_loaded": 0,
        "dev_source_tensors_loaded": 0,
        "fresh_dev_frozen": True,
        "cuda_initialized": False,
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
    signal.setitimer(signal.ITIMER_REAL, INNER_TIMEOUT)
    try:
        execute(args.config, args.config_sha256, args.output)
    except BaseException as error:
        target = args.output / "FAILED.json"
        if args.output.is_dir() and not target.exists():
            try:
                write(
                    target,
                    {
                        "schema": "olmo-granite-cache-supervision-training-failed/v1",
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
