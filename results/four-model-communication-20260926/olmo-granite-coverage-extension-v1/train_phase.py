"""Fixed optimizer-reset coverage-extension training phase."""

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


CONFIG_SCHEMA = "olmo-granite-coverage-extension-training-config/v1"
RESULT_SCHEMA = "olmo-granite-coverage-extension-training-result/v1"
UPDATES = 2048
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
SOURCE_IDENTITY = "allenai/OLMo-2-1124-7B-Instruct@470b1fba1ae01581f270116362ee4aa1b97f4c84"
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
    "source_manifest", "training_source_manifest",
    "prior_training_acceptance", "prior_training_result",
    "prior_training_physical_closure", "prior_evaluation_acceptance",
    "prior_evaluation_physical_closure",
    "starting_checkpoint",
    "starting_checkpoint_metadata", "starting_adapter_manifest",
    "accepted_target_model_manifest", "manifest", "plan", "plan_approval",
    "code", "cuda", "lock", "output_root", "timeout_seconds",
    "inner_timeout_seconds", "models", "dimensions", "training",
    "tensor_budget", "flags",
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
        raise TrainingPhaseError("TRAIN order must contain exactly 2048 cases")
    rows = [
        {"step": index, "epoch": 1, "case_id": str(row["case_id"])}
        for index, row in enumerate(training_order, 1)
    ]
    if len({row["case_id"] for row in rows}) != UPDATES:
        raise TrainingPhaseError("TRAIN schedule must contain 2048 unique cases")
    return rows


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
    if not isinstance(full_records, list) or len(full_records) != 2112:
        raise TrainingPhaseError("full source manifest changed")
    full_by_id = {str(row.get("case_id")): row for row in full_records}
    validation_set = set(validation_ids)
    if (
        len(full_by_id) != 2112 or len(validation_set) != 64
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
        or operative.get("schema") != "olmo-granite-coverage-extension-training-source-manifest/v1"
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


def accepted_checkpoint_stat(
    closure: Mapping[str, Any], checkpoint: Mapping[str, Any]
) -> Mapping[str, Any]:
    rows = closure.get("checkpoint_stat_identities")
    matched = [
        row for row in rows
        if isinstance(row, Mapping) and row.get("path") == checkpoint.get("path")
    ] if isinstance(rows, list) else []
    if (
        closure.get("schema") != "olmo-granite-route-evaluation-physical-closure/v1"
        or closure.get("verdict") != "PASS_ROUTE_EVALUATION_PHYSICAL_CLOSURE"
        or closure.get("historical_checkpoint_files_rehashed") != 0
        or len(matched) != 1
        or matched[0].get("bytes") != checkpoint.get("bytes")
    ):
        raise TrainingPhaseError("accepted endpoint stat lineage changed")
    return matched[0]


def validate_config(config: Mapping[str, Any], path: Path, claimed: str) -> dict[str, Any]:
    if set(config) != TOP_KEYS or config.get("schema") != CONFIG_SCHEMA or sha256(path) != claimed:
        raise TrainingPhaseError("config contract or SHA changed")
    expected_training = {
        "updates": UPDATES, "epochs": 1, "cases": UPDATES,
        "objective": "pure_kl", "scored_tokens": 64,
        "prior_updates": 2048, "added_updates": 2048,
        "cumulative_updates": 4096, "optimizer_steps": 2048,
        "fresh_optimizer": True, "optimizer_state_resumed": False,
    }
    if (
        config.get("worker_id") != "h100" or config.get("seed") != SEED
        or config.get("timeout_seconds") != TIMEOUT
        or config.get("inner_timeout_seconds") != INNER_TIMEOUT
        or config.get("dimensions") != DIMENSIONS or config.get("flags") != FLAGS
        or config.get("training") != expected_training
    ):
        raise TrainingPhaseError("fixed coverage training contract changed")
    if set(config.get("helpers", {})) != HELPERS or set(config.get("code", {})) != {"driver", "launcher"}:
        raise TrainingPhaseError("helper/code inventory changed")
    hashed = (
        *config["helpers"].values(), *config["code"].values(), config["data"],
        config["data_readiness"], config["capture_acceptance"],
        config["capture_result"], config["capture_physical_closure"],
        config["source_manifest"], config["training_source_manifest"],
        config["prior_training_acceptance"], config["prior_training_result"],
        config["prior_training_physical_closure"],
        config["prior_evaluation_acceptance"],
        config["prior_evaluation_physical_closure"],
        config["starting_checkpoint_metadata"], config["starting_adapter_manifest"],
        config["accepted_target_model_manifest"], config["manifest"], config["plan"],
        config["plan_approval"],
    )
    for record in hashed:
        check(record)
    stat_check(config["starting_checkpoint"])
    if check(config["code"]["driver"]).resolve() != Path(__file__).resolve():
        raise TrainingPhaseError("active driver is not bound")
    if config.get("cuda") != {
        "device": "cuda:0", "gpu_uuid": "GPU-884d201e-f9b6-7c1f-7dce-0fed92e25b2e",
        "protected_pid": 68068, "minimum_free_bytes": 50 << 30,
        "allocator_limit_bytes": 44 << 30, "process_ceiling_bytes": 43 << 30,
        "minimum_host_available_bytes": 64 << 30, "process_rss_ceiling_bytes": 64 << 30,
        "disk_reserve_bytes": 30 << 30,
    } or config.get("lock") != {
        "path": "/home/ubuntu/model-mesh-20260926/.counterfactual-cuda-fp32.lock",
        "device": 64769, "inode": 30718008,
    }:
        raise TrainingPhaseError("resource contract changed")
    if config.get("output_root") != "/home/ubuntu/model-mesh-20260926/olmo-granite-coverage-extension-v1/training-v1/attempt-v1":
        raise TrainingPhaseError("training output root changed")
    if config.get("models") != {
        "source": {"identity": SOURCE_IDENTITY, "load_dtype": "float16", "execution_dtype": "float32"},
        "target": {"identity": TARGET_IDENTITY, "artifact_manifest_sha256": TARGET_ARTIFACT,
                   "load_dtype": "bfloat16", "execution_dtype": "float32"},
    } or config.get("tensor_budget") != {
        "endpoint_bytes_maximum": 1 << 30, "disk_reserve_bytes": 30 << 30,
    }:
        raise TrainingPhaseError("model or tensor budget changed")

    data = json.loads(check(config["data"]).read_text())
    readiness = json.loads(check(config["data_readiness"]).read_text())
    training_cases, validation_cases, order = (
        data.get("training_cases"), data.get("validation_cases"), data.get("training_order")
    )
    if (
        data.get("schema") != "olmo-granite-coverage-extension-cases/v1"
        or not isinstance(training_cases, list) or len(training_cases) != UPDATES
        or not isinstance(validation_cases, list) or len(validation_cases) != 64
        or not isinstance(order, list) or data.get("training_order_sha256") != canonical(order)
        or readiness.get("schema") != "olmo-granite-coverage-extension-data-readiness/v1"
        or readiness.get("verdict") != "PASS_FROZEN_COVERAGE_EXTENSION_DATA"
        or readiness.get("cases_sha256") != canonical(data)
        or readiness.get("launch_approved") is not False
    ):
        raise TrainingPhaseError("coverage-extension data changed")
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

    capture = json.loads(check(config["capture_result"]).read_text())
    capture_acceptance = json.loads(check(config["capture_acceptance"]).read_text())
    capture_physical = json.loads(check(config["capture_physical_closure"]).read_text())
    source_manifest = json.loads(check(config["source_manifest"]).read_text())
    if (
        capture.get("schema") != "olmo-granite-coverage-extension-source-capture-result/v1"
        or capture.get("training_cases") != 2048 or capture.get("dev_cases") != 64
        or capture.get("combined_manifest", {}).get("sha256") != config["source_manifest"]["sha256"]
        or capture.get("dev_continuation_or_target_forward_performed") is not False
        or capture.get("recipient_forward_performed") is not False
        or source_manifest.get("schema") != "olmo-granite-coverage-extension-source-combined-manifest/v1"
        or source_manifest.get("total_cases") != 2112
        or source_manifest.get("training_cases") != 2048
        or source_manifest.get("dev_cases") != 64
        or len(source_manifest.get("records", [])) != 2112
        or capture_acceptance.get("schema") != "olmo-granite-coverage-extension-source-capture-independent-acceptance/v1"
        or capture_acceptance.get("verdict") != "ACCEPT_VALID_SOURCE_CAPTURE_PHASE"
        or capture_acceptance.get("approved") is not True
        or capture_acceptance.get("config_sha256") != capture.get("config_sha256")
        or capture_acceptance.get("result", {}).get("sha256") != config["capture_result"]["sha256"]
        or capture_acceptance.get("physical_closure", {}).get("sha256") != config["capture_physical_closure"]["sha256"]
        or capture_physical.get("schema") != "olmo-granite-coverage-extension-source-capture-physical-closure/v1"
        or capture_physical.get("verdict") != "PASS_SOURCE_CAPTURE_PHYSICAL_CLOSURE"
        or capture_physical.get("config", {}).get("sha256") != capture.get("config_sha256")
        or capture_physical.get("result", {}).get("sha256") != config["capture_result"]["sha256"]
        or capture_physical.get("new_tensor_files_rehashed") != 2112
        or capture_physical.get("historical_files_rehashed") != 0
        or capture_physical.get("strict_zero_cleanup") is not True
    ):
        raise TrainingPhaseError("accepted coverage capture lineage changed")

    operative = json.loads(check(config["training_source_manifest"]).read_text())
    train_ids = [row["case_id"] for row in rows]
    validate_training_source_manifest(
        operative, source_manifest, config["source_manifest"], train_ids, validation_ids
    )

    prior_acceptance = json.loads(check(config["prior_training_acceptance"]).read_text())
    prior_result = json.loads(check(config["prior_training_result"]).read_text())
    prior_physical = json.loads(check(config["prior_training_physical_closure"]).read_text())
    prior_evaluation_physical = json.loads(
        check(config["prior_evaluation_physical_closure"]).read_text()
    )
    prior_evaluation_acceptance = json.loads(
        check(config["prior_evaluation_acceptance"]).read_text()
    )
    metadata = json.loads(check(config["starting_checkpoint_metadata"]).read_text())
    starting_manifest = json.loads(check(config["starting_adapter_manifest"]).read_text())
    accepted_target = json.loads(check(config["accepted_target_model_manifest"]).read_text())
    accepted_starting_stat = accepted_checkpoint_stat(
        prior_evaluation_physical, config["starting_checkpoint"]
    )
    if (
        prior_acceptance.get("schema") != "olmo-granite-route-training-independent-acceptance/v1"
        or prior_acceptance.get("verdict") != "ACCEPT_VALID_ROUTE_TRAINING_PHASE"
        or prior_acceptance.get("approved") is not True
        or prior_acceptance.get("config_sha256") != prior_result.get("config_sha256")
        or prior_acceptance.get("result", {}).get("sha256") != config["prior_training_result"]["sha256"]
        or prior_acceptance.get("physical_closure", {}).get("sha256") != config["prior_training_physical_closure"]["sha256"]
        or prior_result.get("schema") != "olmo-granite-route-training-result/v1"
        or prior_result.get("training_performed") is not True
        or prior_result.get("evaluation_performed") is not False
        or prior_result.get("updates") != 2048
        or prior_physical.get("schema") != "olmo-granite-route-training-physical-closure/v1"
        or prior_physical.get("verdict") != "PASS_ROUTE_TRAINING_PHYSICAL_CLOSURE"
        or prior_physical.get("config", {}).get("sha256") != prior_result.get("config_sha256")
        or prior_physical.get("result", {}).get("sha256") != config["prior_training_result"]["sha256"]
        or prior_physical.get("endpoint") != config["starting_checkpoint"]
        or prior_physical.get("new_endpoint_files_rehashed") != 1
        or prior_physical.get("strict_zero_cleanup") is not True
        or prior_evaluation_acceptance.get("schema")
        != "olmo-granite-route-evaluation-independent-acceptance/v1"
        or prior_evaluation_acceptance.get("verdict")
        != "ACCEPT_VALID_ROUTE_EVALUATION_PHASE"
        or prior_evaluation_acceptance.get("approved") is not True
        or prior_evaluation_acceptance.get("physical_closure", {}).get("sha256")
        != config["prior_evaluation_physical_closure"]["sha256"]
        or metadata.get("schema") != "olmo-granite-route-training-checkpoint/v1"
        or metadata.get("label") != "endpoint-02048" or metadata.get("step") != 2048
        or metadata.get("checkpoint") != config["starting_checkpoint"]
        or metadata.get("adapter_manifest") != starting_manifest
        or metadata.get("dimensions") != DIMENSIONS or metadata.get("mapping") != "normalized_depth"
    ):
        raise TrainingPhaseError("accepted endpoint-02048 lineage changed")
    # The checkpoint itself is stat-only. Its accepted SHA is crosslinked through
    # the prior physical closure; do not rehash it in validation or execution.
    if config["starting_checkpoint"].get("sha256") != "4c307b4d074703e8c5eff1571e59e10a7fbf35c6b22dd6fa3ae202226eb6683d":
        raise TrainingPhaseError("accepted endpoint-02048 digest changed")
    if not same_content_binding(
        prior_result.get("model_before"), config["accepted_target_model_manifest"]
    ):
        raise TrainingPhaseError("accepted target manifest binding changed")

    approval = json.loads(check(config["plan_approval"]).read_text())
    if (
        approval.get("schema") != "olmo-granite-coverage-extension-training-plan-approval/v1"
        or approval.get("verdict") != "APPROVE_FROZEN_COVERAGE_EXTENSION_TRAINING"
        or approval.get("approved") is not True
        or approval.get("launch_approved") is not False
        or approval.get("plan_sha256") != config["plan"]["sha256"]
        or approval.get("data_sha256") != config["data"]["sha256"]
        or approval.get("readiness_sha256") != config["data_readiness"]["sha256"]
    ):
        raise TrainingPhaseError("coverage training approval changed")
    for label, record in (
        ("readiness", readiness), ("capture acceptance", capture_acceptance),
        ("capture result", capture), ("capture physical closure", capture_physical),
        ("prior acceptance", prior_acceptance), ("prior result", prior_result),
        ("prior physical closure", prior_physical), ("plan approval", approval),
        ("prior evaluation acceptance", prior_evaluation_acceptance),
        ("prior evaluation physical closure", prior_evaluation_physical),
    ):
        if any(record.get(key) is not expected for key, expected in FLAGS.items()):
            raise TrainingPhaseError(f"{label} flags changed")
    return {
        "data": data, "schedule": rows, "indexed": indexed,
        "source_manifest": operative, "starting_manifest": starting_manifest,
        "starting_accepted_stat": accepted_starting_stat,
        "accepted_target_model_manifest": accepted_target,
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
        record.get("provenance") != "coverage_extension_new_source_capture"
        or record.get("study_split") != "training"
    ):
        raise TrainingPhaseError("only frozen coverage-extension TRAIN captures may be loaded")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    source = payload.get("source")
    if (
        payload.get("schema") != "olmo-granite-coverage-extension-source-capture/v1"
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
        if tuple(item["exp_avg"].shape) != tuple(parameter.shape) or tuple(item["exp_avg_sq"].shape) != tuple(parameter.shape):
            raise TrainingPhaseError("AdamW state shape changed")
        if any(not bool(torch.isfinite(item[key]).all()) for key in ("step", "exp_avg", "exp_avg_sq")):
            raise TrainingPhaseError("AdamW state is nonfinite")
        step = float(item["step"].item())
        if step != expected_step:
            raise TrainingPhaseError("AdamW state step changed")
        rows.append({"name": next(name for name, value in adapter.named_parameters() if value is parameter),
                     "shape": list(parameter.shape), "step": step})
    return {"schema": "olmo-granite-coverage-extension-optimizer-state/v1", "parameters": len(rows),
            "expected_step": expected_step, "rows": rows, **FLAGS}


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
        "prior_updates": 2048,
        "cumulative_update": 2048 + phase_update,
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
        "schema": "olmo-granite-coverage-extension-training-endpoint-change-proof/v1",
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
    checkpoint_path = out / "adapter-endpoint-04096.pt"
    state = {name: value.detach().cpu() for name, value in adapter.state_dict().items()}
    tensor_bytes = sum(int(value.numel() * value.element_size()) for value in state.values())
    if tensor_bytes > int(config["tensor_budget"]["endpoint_bytes_maximum"]):
        raise TrainingPhaseError("endpoint exceeds fixed 1 GiB tensor budget")
    if __import__("shutil").disk_usage(out).free < tensor_bytes + int(
        config["tensor_budget"]["disk_reserve_bytes"]
    ):
        raise TrainingPhaseError("endpoint would consume fixed disk reserve")
    payload = {
        "schema": "olmo-granite-coverage-extension-training-checkpoint/v1",
        "label": "endpoint-04096",
        "step": 4096,
        "prior_updates": 2048,
        "added_updates": UPDATES,
        "cumulative_updates": 4096,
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
    write(out / "adapter-endpoint-04096.json", metadata)
    return metadata


def execute(config_path: Path, claimed: str, output: Path) -> dict[str, Any]:
    config = json.loads(config_path.read_text())
    inputs = validate_config(config, config_path, claimed)
    prepare_output(output)
    run = output
    write(run / "RUN.json", {"schema": "olmo-granite-coverage-extension-training-run/v1", "pid": os.getpid(),
                              "started_unix": time.time(), "config_sha256": claimed, "worker_id": "h100"})
    mods = load_helpers(config)
    admission = mods["resource_guard"].resources(dict(config), admission=True)
    write(run / "admission.json", {"schema": "olmo-granite-coverage-extension-training-admission/v1", **admission})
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
        "schema": "olmo-granite-coverage-extension-training-runtime-controls/v1", "seed": SEED,
        "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"],
        "cublas_workspace_config": os.environ["CUBLAS_WORKSPACE_CONFIG"],
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
        "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
        "allocator_limit_bytes": config["cuda"]["allocator_limit_bytes"], **FLAGS,
    })
    training = run / "training"
    training.mkdir()
    resources = run / "resources.jsonl"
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
        append(resources, mods["fit_probe"].resource_row(
            config, mods["resource_guard"], torch, "target-model-loaded"
        ))
        adapter_class = mods["selected_layer_training"].mapped_adapter_class(
            mods["mesh_adapter"].PositionAwareAdapter, "normalized_depth", torch
        )
        adapter = adapter_class(**DIMENSIONS).to(device="cpu", dtype=torch.float32)
        starting_path = stat_check(config["starting_checkpoint"])
        starting_before = verify_stat_identity(starting_path, inputs["starting_accepted_stat"])
        checkpoint = torch.load(starting_path, map_location="cpu", weights_only=True)
        if (
            checkpoint.get("schema") != "olmo-granite-route-training-checkpoint/v1"
            or checkpoint.get("label") != "endpoint-02048"
            or checkpoint.get("step") != 2048
        ):
            raise TrainingPhaseError("accepted endpoint-02048 checkpoint payload changed")
        adapter.load_state_dict(checkpoint["state_dict"], strict=True)
        checkpoint = None
        adapter.to("cuda:0", dtype=torch.float32)
        starting_manifest = inputs["starting_manifest"]
        if mods["fit_probe"]._manifest(torch, roster, adapter) != starting_manifest:
            raise TrainingPhaseError("accepted endpoint-02048 adapter manifest changed")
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
                append(resources, mods["fit_probe"].resource_row(
                    config, mods["resource_guard"], torch,
                    f"update-{schedule_row['step']}-before-barrier",
                ))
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
                "schema": "olmo-granite-coverage-extension-starting-checkpoint-identity/v1",
                "binding": dict(config["starting_checkpoint"]),
                "accepted": inputs["starting_accepted_stat"],
                "before": starting_before,
                "after": starting_after,
                "unchanged": True,
                **FLAGS,
            },
        )
        summary = {
            "schema": "olmo-granite-coverage-extension-training-summary/v1", "updates": UPDATES,
            "epochs": 1, "cases": UPDATES, "objective": "pure_kl",
            "schedule_sha256": canonical(inputs["schedule"]), "updates_file": binding(updates_path),
            "training_seconds": training_seconds, "fresh_optimizer": True,
            "optimizer_state_resumed": False,
            "prior_updates": 2048, "added_updates": UPDATES,
            "cumulative_updates": 4096, "optimizer_steps": UPDATES,
            "starting_checkpoint": dict(config["starting_checkpoint"]), **FLAGS,
        }
        summary_binding = write(training / "summary.json", summary)
        endpoint_binding = binding(training / "adapter-endpoint-04096.json")
        frozen = write(training / "ENDPOINT-FROZEN.json", {
            "schema": "olmo-granite-coverage-extension-training-endpoint-frozen/v1",
            "endpoint": endpoint_binding, "training_summary": summary_binding,
            "endpoint_change_proof": endpoint_change,
            "final_optimizer_state": final_optimizer_state,
            "starting_checkpoint_identity": starting_identity,
            "updates": UPDATES,
            "prior_updates": 2048, "added_updates": UPDATES,
            "cumulative_updates": 4096, "optimizer_steps": UPDATES,
            "fresh_optimizer": True, "optimizer_state_resumed": False,
            "evaluation_observed": False, **FLAGS,
        })
        model_after = mods["fit_probe"]._manifest(torch, roster, runtime.model)
        write(run / "model-after.json", model_after)
        if model_before != model_after:
            raise TrainingPhaseError("Granite model changed during route training")
        append(resources, mods["fit_probe"].resource_row(
            config, mods["resource_guard"], torch, "completed"
        ))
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
            "prior_evaluation_acceptance": dict(config["prior_evaluation_acceptance"]),
            "prior_evaluation_physical_closure": dict(
                config["prior_evaluation_physical_closure"]
            ),
            "resources": binding(resources), "model_before": binding(run / "model-before.json"),
            "model_after": binding(run / "model-after.json"), "cleanup": binding(run / "cleanup.json"),
            "strict_zero": cleanup["strict_zero"],
            "updates": UPDATES,
            "prior_updates": 2048, "added_updates": UPDATES,
            "cumulative_updates": 4096, "optimizer_steps": UPDATES,
            "training_performed": True, "evaluation_performed": False,
            "dev_source_values_loaded": False,
            "operative_source_cases": UPDATES,
            "accepted_source_capture_consumed": True,
            "fresh_optimizer": True, "optimizer_state_resumed": False, **FLAGS,
        }
        result_binding = write(run / "result.json", result)
        write(run / "WORK-COMPLETE.json", {
            "schema": "olmo-granite-coverage-extension-training-work-complete/v1", "pid": os.getpid(),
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
    validate_config(config, config_path, claimed)
    imported = sorted(load_helpers(config))
    import torch
    if torch.cuda.is_initialized():
        raise TrainingPhaseError("CPU validation initialized CUDA")
    return {"schema": "olmo-granite-coverage-extension-training-cpu-validation/v1",
            "config_sha256": claimed, "cpu_validation_passed": True,
            "imported_helpers": sorted(imported), "torch_imported": True,
            "cuda_initialized": False, **FLAGS}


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
                write(target, {"schema": "olmo-granite-coverage-extension-training-failed/v1",
                    "error_type": type(error).__name__, "error_message": str(error),
                    "traceback": traceback.format_exc(), "config_sha256": args.config_sha256, **FLAGS})
            except BaseException:
                pass
        raise
    finally:
        restore_signal_handlers(previous)


if __name__ == "__main__":
    main()
