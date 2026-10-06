"""Frozen evaluation-only phase for the OLMo2-to-Granite route study."""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import signal
import sys
import time
import traceback
from typing import Any, Mapping

CONFIG_SCHEMA = "olmo-granite-route-evaluation-config/v1"
RESULT_SCHEMA = "olmo-granite-route-evaluation-result/v1"
SEED = 2026100222
TIMEOUT = 1800
INNER_TIMEOUT = 1680
DIMENSIONS = {
    "source_layers": 32,
    "source_width": 8192,
    "target_layers": 40,
    "target_width": 2048,
    "rank": 256,
    "residual_rank": 64,
}
SOURCE_IDENTITY = (
    "allenai/OLMo-2-1124-7B-Instruct@470b1fba1ae01581f270116362ee4aa1b97f4c84"
)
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
LABELS = ("initialized_start", "endpoint")
HELPER_IMPORT_ORDER = (
    "resource_guard",
    "roster_runtime",
    "mesh_architectures",
    "mesh_rendering",
    "continuation_scoring",
    "mesh_adapter",
    "transfer_controls",
    "transfer_runtime",
    "selected_layer_training",
    "fit_probe",
)
HELPERS = set(HELPER_IMPORT_ORDER)
TOP_KEYS = {
    "schema",
    "worker_id",
    "seed",
    "helpers",
    "data",
    "data_readiness",
    "capture_acceptance",
    "capture_result",
    "capture_physical_closure",
    "source_manifest",
    "training_acceptance",
    "training_result",
    "training_physical_closure",
    "fit_acceptance",
    "fit_result",
    "fit_physical_closure",
    "initialized_checkpoint",
    "initialized_checkpoint_metadata",
    "initialized_adapter_manifest",
    "initialization_report",
    "endpoint_checkpoint",
    "endpoint_checkpoint_metadata",
    "seeded_untrained_checkpoint",
    "seeded_untrained_metadata",
    "seeded_control_proof",
    "wrong_source_plan",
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
    "parity",
    "tensor_budget",
    "flags",
}
INITIALIZATION_REPORT_KEYS = {
    "schema",
    "adapter_manifest",
    "case_ids",
    "declarations",
    "layers",
    "load_precision_evidence",
    "mapping",
    "pre_initialization_adapter",
    "reports",
    "seeded_control_proof",
    "timings",
    *FLAGS,
}
SEEDED_CONTROL_PROOF_KEYS = {
    "schema",
    "adapter_class",
    "dimensions",
    "mapping",
    "seed",
    "state_rows",
    "pre_initialization_state_equal",
    "storage_aliased",
    "original_normalization_preserved",
    *FLAGS,
}


class EvaluationPhaseError(RuntimeError):
    pass


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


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
        raise EvaluationPhaseError("file binding fields changed")
    p = Path(str(value["path"]))
    if (
        not p.is_absolute()
        or not p.is_file()
        or p.is_symlink()
        or p.stat().st_size != value["bytes"]
        or sha256(p) != value["sha256"]
    ):
        raise EvaluationPhaseError(f"bound input changed: {p}")
    return p


def stat_check(value: Any) -> Path:
    if not isinstance(value, Mapping) or set(value) != {"path", "bytes", "sha256"}:
        raise EvaluationPhaseError("file binding fields changed")
    p = Path(str(value["path"]))
    if (
        not p.is_absolute()
        or not p.is_file()
        or p.is_symlink()
        or p.stat().st_size != value["bytes"]
    ):
        raise EvaluationPhaseError(f"bound file identity changed: {p}")
    return p


def stat_identity(p: Path) -> dict[str, Any]:
    s = p.stat()
    return {
        "path": str(p),
        "bytes": s.st_size,
        "device": s.st_dev,
        "inode": s.st_ino,
        "mtime_ns": s.st_mtime_ns,
    }


def write(path: Path, value: Any) -> dict[str, Any]:
    with path.open("x") as f:
        json.dump(value, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    return binding(path)


def append(path: Path, value: Any) -> None:
    with path.open("a") as f:
        f.write(
            json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
            + "\n"
        )
        f.flush()
        os.fsync(f.fileno())


def load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise EvaluationPhaseError(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def load_helpers(config: Mapping[str, Any]) -> dict[str, Any]:
    paths = {name: check(config["helpers"][name]) for name in HELPER_IMPORT_ORDER}
    for parent in reversed(list(dict.fromkeys(str(p.parent) for p in paths.values()))):
        if parent not in sys.path:
            sys.path.insert(0, parent)
    modules = {}
    for name in HELPER_IMPORT_ORDER:
        modules[name] = load_module(name, paths[name])
        if Path(str(modules[name].__file__)).resolve() != paths[name].resolve():
            raise EvaluationPhaseError(
                f"helper import resolved outside binding: {name}"
            )
    return modules


def prepare_output(output: Path) -> None:
    output.mkdir(parents=False, exist_ok=False)


def _false(record: Mapping[str, Any], label: str) -> None:
    for key, value in FLAGS.items():
        if record.get(key) is not value:
            raise EvaluationPhaseError(f"{label} {key} changed")


def validate_config(
    config: Mapping[str, Any], path: Path, claimed: str
) -> dict[str, Any]:
    if (
        set(config) != TOP_KEYS
        or config.get("schema") != CONFIG_SCHEMA
        or sha256(path) != claimed
    ):
        raise EvaluationPhaseError("config contract or SHA changed")
    if (
        config.get("worker_id") != "h100"
        or config.get("seed") != SEED
        or config.get("timeout_seconds") != TIMEOUT
        or config.get("inner_timeout_seconds") != INNER_TIMEOUT
        or config.get("dimensions") != DIMENSIONS
        or config.get("flags") != FLAGS
    ):
        raise EvaluationPhaseError("fixed evaluation contract changed")
    if set(config.get("helpers", {})) != HELPERS or set(config.get("code", {})) != {
        "driver",
        "launcher",
    }:
        raise EvaluationPhaseError("helper/code inventory changed")
    for record in [
        *config["helpers"].values(),
        *config["code"].values(),
        config["data"],
        config["data_readiness"],
        config["capture_acceptance"],
        config["capture_result"],
        config["capture_physical_closure"],
        config["source_manifest"],
        config["training_acceptance"],
        config["training_result"],
        config["training_physical_closure"],
        config["fit_acceptance"],
        config["fit_result"],
        config["fit_physical_closure"],
        config["initialized_checkpoint_metadata"],
        config["initialized_adapter_manifest"],
        config["initialization_report"],
        config["endpoint_checkpoint_metadata"],
        config["seeded_untrained_metadata"],
        config["seeded_control_proof"],
        config["wrong_source_plan"],
        config["manifest"],
        config["plan"],
        config["plan_approval"],
    ]:
        check(record)
    for name in (
        "initialized_checkpoint",
        "endpoint_checkpoint",
        "seeded_untrained_checkpoint",
    ):
        stat_check(config[name])
    if check(config["code"]["driver"]).resolve() != Path(__file__).resolve():
        raise EvaluationPhaseError("active driver is not bound")
    if (
        config.get("output_root")
        != "/home/ubuntu/model-mesh-20260926/olmo-granite-route-v1/evaluation-manifest-device-retry-v1/attempt-v1"
    ):
        raise EvaluationPhaseError("evaluation output root changed")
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
        raise EvaluationPhaseError("CUDA resource contract changed")
    if config.get("lock") != {
        "path": "/home/ubuntu/model-mesh-20260926/.counterfactual-cuda-fp32.lock",
        "device": 64769,
        "inode": 30718008,
    }:
        raise EvaluationPhaseError("lock contract changed")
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
        raise EvaluationPhaseError("model contract changed")
    if config.get("parity") != {
        "kl_maximum": 1e-5,
        "nll_delta_maximum": 1e-4,
        "argmax_matches": 64,
    }:
        raise EvaluationPhaseError("parity contract changed")
    if config.get("tensor_budget") != {
        "native_reference_bytes_maximum": 1 << 30,
        "disk_reserve_bytes": 30 << 30,
    }:
        raise EvaluationPhaseError("tensor budget changed")
    data = json.loads(check(config["data"]).read_text())
    readiness = json.loads(check(config["data_readiness"]).read_text())
    plan_approval = json.loads(check(config["plan_approval"]).read_text())
    if (
        readiness.get("schema") != "olmo-granite-route-data-readiness/v1"
        or readiness.get("verdict") != "PASS_POSITIVE_FIT_GATED_DATA_FREEZE"
        or readiness.get("positive_fit_classification") != "FIT_IMPROVED"
        or readiness.get("cases_sha256") != canonical(data)
        or plan_approval.get("schema")
        != "olmo-granite-route-prospective-plan-data-approval/v1"
        or plan_approval.get("verdict") != "APPROVE_PROSPECTIVE_PLAN_AND_FROZEN_DATA"
        or plan_approval.get("approved") is not True
        or plan_approval.get("launch_approved") is not False
        or plan_approval.get("plan", {}).get("sha256") != config["plan"]["sha256"]
    ):
        raise EvaluationPhaseError("data/plan readiness changed")
    dev = data.get("validation_cases")
    if (
        not isinstance(dev, list)
        or len(dev) != 64
        or data.get("validation_order_sha256") != canonical([r["id"] for r in dev])
    ):
        raise EvaluationPhaseError("DEV inventory changed")
    if [r.get("prefix_bucket") for r in dev].count("approximately-256") != 32 or [
        r.get("prefix_bucket") for r in dev
    ].count("approximately-512") != 32:
        raise EvaluationPhaseError("DEV buckets changed")
    source_manifest = json.loads(check(config["source_manifest"]).read_text())
    rows = source_manifest.get("records")
    if not isinstance(rows, list) or len(rows) != 2112:
        raise EvaluationPhaseError("source manifest changed")
    source_by_id = {r["case_id"]: r for r in rows}
    if any(case["id"] not in source_by_id for case in dev):
        raise EvaluationPhaseError("DEV source captures missing")
    wrong = json.loads(check(config["wrong_source_plan"]).read_text())
    permutation = wrong.get("permutation")
    if (
        wrong.get("schema") != "olmo-granite-route-wrong-source-plan/v1"
        or wrong.get("data_sha256") != config["data"]["sha256"]
        or wrong.get("algorithm")
        != "cyclic-next-within-bucket-in-frozen-validation-order"
        or wrong.get("resampling_helper_sha256")
        != "b7f2c03b2e81a8120f2b0f1173a34e0c7e579fae7e9b85c6e83732dcc2b421f8"
        or wrong.get("same_donor_at_both_endpoints") is not True
        or wrong.get("proof_required")
        != [
            "donor identity",
            "shape",
            "finite",
            "nonalias",
            "unchanged donor",
            "cached-suffix-only recipient",
        ]
        or wrong.get("resampling")
        != "transfer_controls.resample_wrong_source(donor_content, correct_source_token_count)"
        or wrong.get("alignment")
        != "correct-source geometry to recipient plan after donor resampling"
        or not isinstance(permutation, list)
        or len(permutation) != 64
        or [r["case_id"] for r in permutation] != [r["id"] for r in dev]
        or len({r["donor_id"] for r in permutation}) != 64
    ):
        raise EvaluationPhaseError("wrong-source plan changed")
    cases_by_id = {case["id"]: case for case in dev}
    expected_donor = {}
    for bucket in ("approximately-256", "approximately-512"):
        bucket_ids = [case["id"] for case in dev if case["prefix_bucket"] == bucket]
        expected_donor.update(
            {
                case_id: bucket_ids[(index + 1) % len(bucket_ids)]
                for index, case_id in enumerate(bucket_ids)
            }
        )
    for row in permutation:
        case = cases_by_id[row["case_id"]]
        donor_case = cases_by_id.get(row["donor_id"])
        if (
            donor_case is None
            or row["donor_id"] != expected_donor[row["case_id"]]
            or row["donor_id"] == row["case_id"]
            or row["prefix_bucket"] != case["prefix_bucket"]
            or donor_case["prefix_bucket"] != case["prefix_bucket"]
            or row["case_article_sha256"] != case["article_sha256"]
            or row["donor_article_sha256"] != donor_case["article_sha256"]
            or row["case_article_sha256"] == row["donor_article_sha256"]
            or row["correct_source_prefix_tokens"]
            != source_by_id[row["case_id"]]["shape"][1]
            or row["donor_source_prefix_tokens"]
            != source_by_id[row["donor_id"]]["shape"][1]
        ):
            raise EvaluationPhaseError("wrong-source permutation semantics changed")
    donor = {r["case_id"]: r["donor_id"] for r in permutation}
    if any(
        source_by_id[donor[c["id"]]]["study_split"] != "candidate_validation"
        or source_by_id[donor[c["id"]]]["provenance"] != "new_source_capture"
        for c in dev
    ):
        raise EvaluationPhaseError("wrong-source donor changed")
    capture = json.loads(check(config["capture_result"]).read_text())
    capture_accept = json.loads(check(config["capture_acceptance"]).read_text())
    capture_physical = json.loads(check(config["capture_physical_closure"]).read_text())
    new_rows = [r for r in rows if r.get("provenance") == "new_source_capture"]
    reused_rows = [r for r in rows if r.get("provenance") == "accepted_fit_reuse"]
    if (
        len(new_rows) != 2092
        or len(reused_rows) != 20
        or capture_physical.get("new_tensor_bindings") != [r["file"] for r in new_rows]
        or capture_physical.get("reused_stat_identities")
        != [r["stat_identity"] for r in reused_rows]
        or capture_physical.get("new_tensor_files_rehashed") != 2092
        or capture_physical.get("reused_files_statted") != 20
        or capture_physical.get("historical_files_rehashed") != 0
        or capture_physical.get("strict_zero_cleanup") is not True
        or capture_physical.get("original_lock_released") is not True
        or capture_physical.get("protected_pid_present") != 68068
    ):
        raise EvaluationPhaseError("source physical closure changed")
    if (
        capture.get("combined_manifest", {}).get("sha256")
        != config["source_manifest"]["sha256"]
        or capture_accept.get("schema")
        != "olmo-granite-route-source-capture-independent-acceptance/v1"
        or capture_accept.get("verdict") != "ACCEPT_VALID_SOURCE_CAPTURE_PHASE"
        or capture_accept.get("approved") is not True
        or capture_accept.get("config_sha256") != capture.get("config_sha256")
        or capture_accept.get("result", {}).get("sha256")
        != config["capture_result"]["sha256"]
        or capture_accept.get("physical_closure", {}).get("sha256")
        != config["capture_physical_closure"]["sha256"]
        or capture_physical.get("schema")
        != "olmo-granite-route-source-capture-physical-closure/v1"
        or capture_physical.get("verdict") != "PASS_SOURCE_CAPTURE_PHYSICAL_CLOSURE"
        or capture_physical.get("result", {}).get("sha256")
        != config["capture_result"]["sha256"]
        or capture_physical.get("config", {}).get("sha256")
        != capture.get("config_sha256")
    ):
        raise EvaluationPhaseError("capture acceptance changed")
    training = json.loads(check(config["training_result"]).read_text())
    training_accept = json.loads(check(config["training_acceptance"]).read_text())
    training_physical = json.loads(
        check(config["training_physical_closure"]).read_text()
    )
    endpoint_frozen = json.loads(check(training["endpoint_frozen"]).read_text())
    if (
        training.get("endpoint", {}).get("sha256")
        != config["endpoint_checkpoint_metadata"]["sha256"]
        or set(endpoint_frozen)
        != {
            "schema",
            "endpoint",
            "training_summary",
            "endpoint_change_proof",
            "final_optimizer_state",
            "initialized_checkpoint_identity",
            "updates",
            "evaluation_observed",
            *FLAGS,
        }
        or endpoint_frozen.get("schema")
        != "olmo-granite-route-training-endpoint-frozen/v1"
        or endpoint_frozen.get("endpoint") != config["endpoint_checkpoint_metadata"]
        or endpoint_frozen.get("training_summary") != training.get("training_summary")
        or endpoint_frozen.get("endpoint_change_proof")
        != training.get("endpoint_change_proof")
        or endpoint_frozen.get("final_optimizer_state")
        != training.get("optimizer_state_final")
        or endpoint_frozen.get("initialized_checkpoint_identity")
        != training.get("initialized_checkpoint_identity")
        or endpoint_frozen.get("updates") != 2048
        or endpoint_frozen.get("evaluation_observed") is not False
        or training_accept.get("schema")
        != "olmo-granite-route-training-independent-acceptance/v1"
        or training_accept.get("verdict") != "ACCEPT_VALID_ROUTE_TRAINING_PHASE"
        or training_accept.get("approved") is not True
        or training_accept.get("config_sha256") != training.get("config_sha256")
        or training_accept.get("result", {}).get("sha256")
        != config["training_result"]["sha256"]
        or training_accept.get("physical_closure", {}).get("sha256")
        != config["training_physical_closure"]["sha256"]
        or training_physical.get("schema")
        != "olmo-granite-route-training-physical-closure/v1"
        or training_physical.get("verdict") != "PASS_ROUTE_TRAINING_PHYSICAL_CLOSURE"
        or training_physical.get("result", {}).get("sha256")
        != config["training_result"]["sha256"]
        or training_physical.get("config", {}).get("sha256")
        != training.get("config_sha256")
    ):
        raise EvaluationPhaseError("training acceptance changed")
    fit = json.loads(check(config["fit_result"]).read_text())
    fit_accept = json.loads(check(config["fit_acceptance"]).read_text())
    fit_physical = json.loads(check(config["fit_physical_closure"]).read_text())
    if (
        fit_accept.get("schema") != "olmo-granite-adapter-fit-independent-acceptance/v1"
        or fit_accept.get("verdict") != "ACCEPT_VALID_BOUNDED_TRAIN_FIT"
        or fit_accept.get("approved") is not True
        or fit_accept.get("classification") != "FIT_IMPROVED"
        or fit_accept.get("result", {}).get("sha256") != config["fit_result"]["sha256"]
        or fit_accept.get("physical_closure", {}).get("sha256")
        != config["fit_physical_closure"]["sha256"]
        or fit_physical.get("schema") != "olmo-granite-adapter-fit-physical-closure/v1"
        or fit_physical.get("verdict") != "PASS_ADAPTER_FIT_PHYSICAL_CLOSURE"
        or fit_physical.get("result", {}).get("sha256")
        != config["fit_result"]["sha256"]
        or fit_physical.get("config", {}).get("sha256") != fit.get("config_sha256")
    ):
        raise EvaluationPhaseError("fit acceptance changed")
    metadata = {
        label: json.loads(check(config[f"{label}_metadata"]).read_text())
        for label in (
            "initialized_checkpoint",
            "endpoint_checkpoint",
            "seeded_untrained",
        )
    }
    for label, binding_name, wanted in (
        ("initialized_checkpoint", "initialized_checkpoint", "initialized-start"),
        ("endpoint_checkpoint", "endpoint_checkpoint", "endpoint-02048"),
        ("seeded_untrained", "seeded_untrained_checkpoint", "seeded-untrained"),
    ):
        expected_schema = (
            "olmo-granite-route-training-checkpoint/v1"
            if label == "endpoint_checkpoint"
            else "olmo-granite-adapter-fit-checkpoint/v1"
        )
        if (
            set(metadata[label])
            != {
                "schema",
                "label",
                "step",
                "dimensions",
                "mapping",
                "seed",
                "objective",
                "checkpoint",
                "adapter_manifest",
                *FLAGS,
            }
            or metadata[label].get("schema") != expected_schema
            or metadata[label].get("label") != wanted
            or metadata[label].get("checkpoint") != config[binding_name]
            or metadata[label].get("dimensions") != DIMENSIONS
            or metadata[label].get("mapping") != "normalized_depth"
            or metadata[label].get("seed") != SEED
            or metadata[label].get("objective") != "pure_kl"
        ):
            raise EvaluationPhaseError(f"{label} lineage changed")
    initialized_manifest = json.loads(
        check(config["initialized_adapter_manifest"]).read_text()
    )
    initialization_report = json.loads(
        check(config["initialization_report"]).read_text()
    )
    seeded_proof = json.loads(check(config["seeded_control_proof"]).read_text())
    if (
        set(initialization_report) != INITIALIZATION_REPORT_KEYS
        or metadata["initialized_checkpoint"].get("adapter_manifest")
        != initialized_manifest
        or fit.get("initialization") != config["initialization_report"]
        or initialization_report.get("schema")
        != "olmo-granite-adapter-fit-initialization/v1"
        or initialization_report.get("case_ids") != data.get("initialization_ids")
        or initialization_report.get("adapter_manifest") != initialized_manifest
        or initialization_report.get("seeded_control_proof")
        != config["seeded_control_proof"]
    ):
        raise EvaluationPhaseError("initializer lineage changed")
    if (
        set(seeded_proof) != SEEDED_CONTROL_PROOF_KEYS
        or seeded_proof.get("schema")
        != "olmo-granite-adapter-fit-seeded-control-proof/v1"
        or seeded_proof.get("dimensions") != DIMENSIONS
        or seeded_proof.get("mapping") != "normalized_depth"
        or seeded_proof.get("seed") != SEED
        or seeded_proof.get("pre_initialization_state_equal") is not True
        or seeded_proof.get("storage_aliased") is not False
        or seeded_proof.get("original_normalization_preserved") is not True
    ):
        raise EvaluationPhaseError("seeded control proof changed")
    physical_bindings = fit_physical.get("tensor_bindings")
    if (
        not isinstance(physical_bindings, Mapping)
        or physical_bindings.get(config["initialized_checkpoint"]["path"])
        != config["initialized_checkpoint"]
        or physical_bindings.get(config["seeded_untrained_checkpoint"]["path"])
        != config["seeded_untrained_checkpoint"]
    ):
        raise EvaluationPhaseError("fit checkpoint physical lineage changed")
    endpoint_binding = training_physical.get("endpoint")
    if endpoint_binding != config["endpoint_checkpoint"]:
        raise EvaluationPhaseError("endpoint physical lineage changed")
    for label, record in (
        ("capture result", capture),
        ("capture acceptance", capture_accept),
        ("capture physical", capture_physical),
        ("training result", training),
        ("training acceptance", training_accept),
        ("training physical", training_physical),
        ("fit result", fit),
        ("fit acceptance", fit_accept),
        ("fit physical", fit_physical),
        ("data readiness", readiness),
        ("plan approval", plan_approval),
        ("initialization report", initialization_report),
        ("seeded control proof", seeded_proof),
        ("initialized checkpoint metadata", metadata["initialized_checkpoint"]),
        ("endpoint checkpoint metadata", metadata["endpoint_checkpoint"]),
        ("seeded checkpoint metadata", metadata["seeded_untrained"]),
        ("endpoint freeze", endpoint_frozen),
    ):
        _false(record, label)
    accepted_model_manifest = json.loads(check(training["model_before"]).read_text())
    return {
        "data": data,
        "dev": dev,
        "source_by_id": source_by_id,
        "donor": donor,
        "metadata": metadata,
        "fit": fit,
        "accepted_model_manifest": accepted_model_manifest,
    }


def load_source(record: Mapping[str, Any], torch: Any) -> Mapping[str, Any]:
    p = stat_check(record["file"])
    if stat_identity(p) != record.get("stat_identity"):
        raise EvaluationPhaseError("source stat identity changed")
    payload = torch.load(p, map_location="cpu", weights_only=True)
    expected = (
        None
        if record.get("provenance") == "accepted_fit_reuse"
        else "olmo-granite-route-source-capture/v1"
    )
    source = payload.get("source")
    if (
        payload.get("schema") != expected
        or payload.get("case_id") != record.get("case_id")
        or payload.get("source_geometry") != record.get("source_geometry")
        or payload.get("article_sha256") != record.get("article_sha256")
        or canonical(payload.get("prefix_ids")) != record.get("prefix_ids_sha256")
        or getattr(source, "ndim", None) != 3
        or list(source.shape) != record.get("shape")
        or str(source.dtype) != record.get("dtype")
        or source.requires_grad
        or not bool(torch.isfinite(source).all())
    ):
        raise EvaluationPhaseError("source payload changed")
    return payload


def same_manifest_after_cpu_to_cuda(
    expected: Mapping[str, Any], observed: Mapping[str, Any]
) -> bool:
    manifest_keys = {"tensor_count", "finite", "tensors", "manifest_sha256"}
    tensor_keys = {
        "name",
        "shape",
        "count",
        "dtype",
        "device",
        "native_sha256",
        "finite",
    }
    if set(expected) != manifest_keys or set(observed) != manifest_keys:
        return False
    expected_count = expected.get("tensor_count")
    observed_count = observed.get("tensor_count")
    if (
        isinstance(expected_count, bool)
        or not isinstance(expected_count, int)
        or isinstance(observed_count, bool)
        or not isinstance(observed_count, int)
    ):
        return False
    expected_core = {key: expected[key] for key in manifest_keys - {"manifest_sha256"}}
    observed_core = {key: observed[key] for key in manifest_keys - {"manifest_sha256"}}
    if (
        expected.get("manifest_sha256") != canonical(expected_core)
        or observed.get("manifest_sha256") != canonical(observed_core)
        or expected_count != observed_count
        or expected.get("finite") is not True
        or observed.get("finite") is not True
        or not isinstance(expected.get("tensors"), list)
        or not isinstance(observed.get("tensors"), list)
        or len(expected["tensors"]) != expected_count
        or len(observed["tensors"]) != observed_count
    ):
        return False
    for expected_row, observed_row in zip(
        expected["tensors"], observed["tensors"], strict=True
    ):
        if (
            not isinstance(expected_row, Mapping)
            or not isinstance(observed_row, Mapping)
            or set(expected_row) != tensor_keys
            or set(observed_row) != tensor_keys
            or expected_row.get("device") != "cpu"
            or observed_row.get("device") != "cuda"
            or {key: expected_row[key] for key in tensor_keys - {"device"}}
            != {key: observed_row[key] for key in tensor_keys - {"device"}}
        ):
            return False
    return True


def load_adapter(
    config: Mapping[str, Any],
    label: str,
    mods: Mapping[str, Any],
    torch: Any,
    roster: Any,
) -> Any:
    key, metadata_key = {
        "initialized_start": (
            "initialized_checkpoint",
            "initialized_checkpoint_metadata",
        ),
        "endpoint": ("endpoint_checkpoint", "endpoint_checkpoint_metadata"),
        "seeded_untrained": (
            "seeded_untrained_checkpoint",
            "seeded_untrained_metadata",
        ),
    }[label]
    adapter_class = mods["selected_layer_training"].mapped_adapter_class(
        mods["mesh_adapter"].PositionAwareAdapter, "normalized_depth", torch
    )
    adapter = adapter_class(**DIMENSIONS).to(device="cpu", dtype=torch.float32)
    payload = torch.load(stat_check(config[key]), map_location="cpu", weights_only=True)
    wanted = {
        "initialized_start": ("initialized-start", 0),
        "endpoint": ("endpoint-02048", 2048),
        "seeded_untrained": ("seeded-untrained", 0),
    }[label]
    if (
        payload.get("label") != wanted[0]
        or payload.get("step") != wanted[1]
        or payload.get("dimensions") != DIMENSIONS
        or payload.get("mapping") != "normalized_depth"
        or payload.get("seed") != SEED
        or not isinstance(payload.get("state_dict"), Mapping)
    ):
        raise EvaluationPhaseError(f"{label} checkpoint payload changed")
    adapter.load_state_dict(payload["state_dict"], strict=True)
    adapter.to("cuda:0", dtype=torch.float32).eval().requires_grad_(False)
    expected = config[metadata_key]
    metadata = json.loads(check(expected).read_text())
    observed_manifest = mods["fit_probe"]._manifest(torch, roster, adapter)
    manifest_matches = (
        same_manifest_after_cpu_to_cuda(
            metadata["adapter_manifest"], observed_manifest
        )
        if label == "seeded_untrained"
        else observed_manifest == metadata["adapter_manifest"]
    )
    if not manifest_matches:
        raise EvaluationPhaseError(f"{label} adapter manifest changed")
    return adapter


def native_references(
    config: Mapping[str, Any],
    inputs: Mapping[str, Any],
    runtime: Any,
    out: Path,
    mods: Mapping[str, Any],
    torch: Any,
    resources: Path,
) -> dict[str, Any]:
    refs = {}
    written = 0
    for index, case in enumerate(inputs["dev"]):
        rendered = mods["fit_probe"]._render(runtime, case, mods["mesh_rendering"])
        logits = None
        cpu = None
        try:
            logits = mods["transfer_runtime"].continuation_logits(
                runtime, rendered, purpose="frozen_native_full"
            )
            proof = mods["continuation_scoring"].validate_execution(
                runtime.trace,
                len(rendered["prefix_ids"]),
                rendered["continuation_ids"],
                execution_kind="native_full",
                prefix_ids=rendered["prefix_ids"],
                model_id="granite",
                purpose="frozen_native_full",
            )
            cpu = logits.detach().float().cpu()
            if (
                cpu.ndim != 3
                or list(cpu.shape[:2]) != [1, 64]
                or int(cpu.shape[2]) != 49159
                or int(runtime.model.config.vocab_size) != 49159
                or not bool(torch.isfinite(cpu).all())
                or len(rendered["target_ids"]) != 64
            ):
                raise EvaluationPhaseError("native reference logits changed")
            estimated = int(cpu.numel() * cpu.element_size()) + (2 << 20)
            if (
                written + estimated
                > config["tensor_budget"]["native_reference_bytes_maximum"]
                or shutil.disk_usage(out).free
                < estimated + config["tensor_budget"]["disk_reserve_bytes"]
            ):
                raise EvaluationPhaseError("native reference tensor budget changed")
            path = out / f"{index:02d}.pt"
            with path.open("xb") as stream:
                torch.save(
                    {
                        "schema": "olmo-granite-route-native-reference/v1",
                        "case_id": case["id"],
                        "article_sha256": case["article_sha256"],
                        "logits": cpu,
                        "target_ids": rendered["target_ids"],
                        "trace": list(runtime.trace),
                        "execution_proof": proof,
                    },
                    stream,
                )
            file = binding(path)
            written += file["bytes"]
            refs[case["id"]] = {
                "file": file,
                "logits": cpu,
                "target_ids_sha256": canonical(rendered["target_ids"]),
                "trace": list(runtime.trace),
                "execution_proof": proof,
                "shape": list(cpu.shape),
                "dtype": str(cpu.dtype),
            }
            append(
                resources,
                mods["fit_probe"].resource_row(
                    config,
                    mods["resource_guard"],
                    torch,
                    f"native-reference-{index + 1}",
                ),
            )
        finally:
            logits = cpu = None
            gc.collect()
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
    if written > config["tensor_budget"]["native_reference_bytes_maximum"]:
        raise EvaluationPhaseError("native reference bytes changed")
    manifest = {
        "schema": "olmo-granite-route-native-reference-manifest/v1",
        "records": [
            {
                "case_id": case["id"],
                **{x: y for x, y in refs[case["id"]].items() if x != "logits"},
            }
            for case in inputs["dev"]
        ],
        "files": 64,
        "bytes": written,
        **FLAGS,
    }
    manifest_binding = write(out / "references.json", manifest)
    freeze = write(
        out / "NATIVE-REFERENCES-FROZEN.json",
        {
            "schema": "olmo-granite-route-native-references-frozen/v1",
            "manifest": manifest_binding,
            "cases": 64,
            "bytes": written,
            "candidate_evaluation_observed": False,
            **FLAGS,
        },
    )
    return {"rows": refs, "manifest": manifest_binding, "freeze": freeze}


def normalized_row(raw: Mapping[str, Any], bucket: str) -> dict[str, Any]:
    native = raw["arms"]["native_cached"]
    parity = native["parity"]
    native_metrics = native["metrics"]
    if (
        parity.get("passed") is not True
        or abs(parity.get("kl", float("inf"))) > 1e-5
        or abs(parity.get("nll_delta", float("inf"))) > 1e-4
        or parity.get("argmax_matches") != 64
    ):
        raise EvaluationPhaseError("native parity changed")
    arms = {
        "native_cached": {
            "kl": native_metrics["kl_native_to_arm"],
            "nll_delta": native_metrics["nll_delta"],
            "evidence": {
                key: value
                for key, value in native.items()
                if key not in {"metrics", "parity"}
            },
        }
    }
    for name in (
        "mapped_correct_source",
        "physical_source_zero",
        "within_bucket_wrong_source",
        "seeded_untrained",
    ):
        item = raw["arms"][name]
        metrics = item["metrics"]
        kl = metrics["kl_native_to_arm"]
        nll = metrics["nll_delta"]
        if (
            isinstance(kl, bool)
            or isinstance(nll, bool)
            or not isinstance(kl, (int, float))
            or not isinstance(nll, (int, float))
            or not math.isfinite(kl)
            or not math.isfinite(nll)
            or kl < -1e-5
        ):
            raise EvaluationPhaseError("evaluation metric changed")
        arms[name] = {
            "kl": kl,
            "nll_delta": nll,
            "evidence": {k: v for k, v in item.items() if k != "metrics"},
        }
    return {
        "case_id": raw["case_id"],
        "article_sha256": raw["article_sha256"],
        "bucket": bucket,
        "parity": parity,
        "arms": arms,
        **FLAGS,
    }


def evaluate_candidate(
    label: str,
    adapter: Any,
    untrained: Any,
    runtime: Any,
    config: Mapping[str, Any],
    inputs: Mapping[str, Any],
    refs: Mapping[str, Any],
    out: Path,
    mods: Mapping[str, Any],
    torch: Any,
    resources: Path,
    roster: Any,
) -> dict[str, Any]:
    rows = []
    path = out / f"{label}-measurements.jsonl"
    started = time.perf_counter()
    before = mods["fit_probe"]._manifest(torch, roster, adapter)
    before_binding = write(out / f"{label}-adapter-before.json", before)
    for index, case in enumerate(inputs["dev"]):
        correct = wrong = None
        try:
            correct = load_source(inputs["source_by_id"][case["id"]], torch)
            wrong_id = inputs["donor"][case["id"]]
            wrong = load_source(inputs["source_by_id"][wrong_id], torch)
            raw = mods["fit_probe"]._measure(
                runtime,
                case,
                {"cases": inputs["dev"]},
                {},
                {case["id"]: correct, wrong_id: wrong},
                refs,
                adapter,
                untrained,
                wrong_id,
                config,
                mods,
                torch,
            )
            row = normalized_row(raw, case["prefix_bucket"])
            append(path, row)
            rows.append(row)
            append(
                resources,
                mods["fit_probe"].resource_row(
                    config, mods["resource_guard"], torch, f"case-{label}-{index + 1}"
                ),
            )
        finally:
            correct = wrong = None
            gc.collect()
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
    after = mods["fit_probe"]._manifest(torch, roster, adapter)
    if after != before:
        raise EvaluationPhaseError(f"{label} adapter changed during evaluation")
    after_binding = write(out / f"{label}-adapter-after.json", after)
    return {
        "label": label,
        "rows": 64,
        "measurements": binding(path),
        "adapter_before": before_binding,
        "adapter_after": after_binding,
        "adapter_frozen": True,
        "evaluation_seconds": time.perf_counter() - started,
        "case_ids": [r["case_id"] for r in rows],
        **FLAGS,
    }


def execute(config_path: Path, claimed: str, output: Path) -> dict[str, Any]:
    config = json.loads(config_path.read_text())
    inputs = validate_config(config, config_path, claimed)
    prepare_output(output)
    run = output
    write(
        run / "RUN.json",
        {
            "schema": "olmo-granite-route-evaluation-run/v1",
            "pid": os.getpid(),
            "started_unix": time.time(),
            "config_sha256": claimed,
            "worker_id": "h100",
        },
    )
    mods = load_helpers(config)
    guard = mods["resource_guard"]
    write(
        run / "admission.json",
        {
            "schema": "olmo-granite-route-evaluation-admission/v1",
            **guard.resources(dict(config), admission=True),
        },
    )
    if (
        os.environ.get("CUDA_VISIBLE_DEVICES") != config["cuda"]["gpu_uuid"]
        or os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8"
    ):
        raise EvaluationPhaseError("CUDA environment changed")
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
            "schema": "olmo-granite-route-evaluation-runtime-controls/v1",
            "seed": SEED,
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"],
            "cublas_workspace_config": os.environ["CUBLAS_WORKSPACE_CONFIG"],
            "matmul_allow_tf32": False,
            "cudnn_allow_tf32": False,
            **FLAGS,
        },
    )
    resources = run / "resources.jsonl"
    native_dir = run / "native"
    native_dir.mkdir()
    evaluation = run / "evaluation"
    evaluation.mkdir()
    runtime = adapter = untrained = None
    primary = None
    checkpoint_before = {
        name: stat_identity(stat_check(config[name]))
        for name in (
            "initialized_checkpoint",
            "endpoint_checkpoint",
            "seeded_untrained_checkpoint",
        )
    }
    try:
        roster = mods["roster_runtime"]
        manifest = json.loads(check(config["manifest"]).read_text())
        runtime = mods["selected_layer_training"].build_bf16_runtime(
            manifest["models"]["granite"],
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
            raise EvaluationPhaseError("Granite identity changed")
        model_before = mods["fit_probe"]._manifest(torch, roster, runtime.model)
        if model_before != inputs["accepted_model_manifest"]:
            raise EvaluationPhaseError("accepted Granite model manifest changed")
        write(run / "model-before.json", model_before)
        append(
            resources,
            mods["fit_probe"].resource_row(config, guard, torch, "target-model-loaded"),
        )
        native = native_references(
            config, inputs, runtime, native_dir, mods, torch, resources
        )
        append(
            resources,
            mods["fit_probe"].resource_row(
                config, guard, torch, "native-references-frozen"
            ),
        )
        untrained = load_adapter(config, "seeded_untrained", mods, torch, roster)
        untrained_before = mods["fit_probe"]._manifest(torch, roster, untrained)
        untrained_before_binding = write(
            evaluation / "seeded-untrained-before.json", untrained_before
        )
        results = {}
        for label in LABELS:
            adapter = load_adapter(config, label, mods, torch, roster)
            append(
                resources,
                mods["fit_probe"].resource_row(
                    config, guard, torch, f"candidate-{label}-loaded"
                ),
            )
            results[label] = evaluate_candidate(
                label,
                adapter,
                untrained,
                runtime,
                config,
                inputs,
                native["rows"],
                evaluation,
                mods,
                torch,
                resources,
                roster,
            )
            adapter.to("cpu")
            adapter = None
            gc.collect()
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            append(
                resources,
                mods["fit_probe"].resource_row(
                    config, guard, torch, f"candidate-{label}-complete"
                ),
            )
        untrained_after = mods["fit_probe"]._manifest(torch, roster, untrained)
        if untrained_after != untrained_before:
            raise EvaluationPhaseError(
                "seeded-untrained control changed during evaluation"
            )
        untrained_after_binding = write(
            evaluation / "seeded-untrained-after.json", untrained_after
        )
        model_after = mods["fit_probe"]._manifest(torch, roster, runtime.model)
        write(run / "model-after.json", model_after)
        if model_before != model_after:
            raise EvaluationPhaseError("Granite model changed")
        append(
            resources, mods["fit_probe"].resource_row(config, guard, torch, "completed")
        )
        untrained.to("cpu")
        untrained = None
        gc.collect()
        cleanup = mods["fit_probe"]._cleanup(
            torch, roster, runtime, run / "cleanup.json"
        )
        runtime = None
        checkpoint_after = {
            name: stat_identity(stat_check(config[name])) for name in checkpoint_before
        }
        if checkpoint_after != checkpoint_before:
            raise EvaluationPhaseError("checkpoint identity changed during evaluation")
        checkpoint_identities = write(
            run / "checkpoint-identities.json",
            {
                "schema": "olmo-granite-route-evaluation-checkpoint-identities/v1",
                "before": checkpoint_before,
                "after": checkpoint_after,
                "unchanged": True,
                **FLAGS,
            },
        )
        inventory = write(
            run / "tensor-inventory.json",
            {
                "schema": "olmo-granite-route-evaluation-tensor-inventory/v1",
                "records": [
                    {"case_id": case["id"], "file": native["rows"][case["id"]]["file"]}
                    for case in inputs["dev"]
                ],
                "files": 64,
                "bytes": sum(row["file"]["bytes"] for row in native["rows"].values()),
                **FLAGS,
            },
        )
        result = {
            "schema": RESULT_SCHEMA,
            "config_sha256": claimed,
            "native_references": native["manifest"],
            "native_references_frozen": native["freeze"],
            "tensor_inventory": inventory,
            "checkpoint_identities": checkpoint_identities,
            "seeded_untrained_before": untrained_before_binding,
            "seeded_untrained_after": untrained_after_binding,
            "seeded_untrained_frozen": True,
            "evaluations": results,
            "resources": binding(resources),
            "model_before": binding(run / "model-before.json"),
            "model_after": binding(run / "model-after.json"),
            "cleanup": binding(run / "cleanup.json"),
            "strict_zero": cleanup["strict_zero"],
            "evaluation_rows": 128,
            "training_performed": False,
            "dev_evaluation_performed": True,
            **FLAGS,
        }
        rb = write(run / "result.json", result)
        write(
            run / "WORK-COMPLETE.json",
            {
                "schema": "olmo-granite-route-evaluation-work-complete/v1",
                "pid": os.getpid(),
                "completed_unix": time.time(),
                "config_sha256": claimed,
                "result": rb,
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
        for value in (adapter, untrained):
            if value is not None:
                try:
                    value.to("cpu")
                except BaseException:
                    pass
        adapter = untrained = None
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
    validate_config(config, config_path, claimed)
    imported = sorted(load_helpers(config))
    import torch

    if torch.cuda.is_initialized():
        raise EvaluationPhaseError("CPU validation initialized CUDA")
    return {
        "schema": "olmo-granite-route-evaluation-cpu-validation/v1",
        "config_sha256": claimed,
        "cpu_validation_passed": True,
        "imported_helpers": imported,
        "torch_imported": True,
        "cuda_initialized": False,
        **FLAGS,
    }


def install_signal_handlers() -> dict[signal.Signals, Any]:
    signals = (signal.SIGTERM, signal.SIGINT, signal.SIGHUP, signal.SIGALRM)
    previous = {x: signal.getsignal(x) for x in signals}

    def stop(signum: int, _frame: Any) -> None:
        raise EvaluationPhaseError(f"received signal {signum}")

    for item in signals:
        signal.signal(item, stop)
    return previous


def restore_signal_handlers(previous: Mapping[signal.Signals, Any]) -> None:
    signal.setitimer(signal.ITIMER_REAL, 0)
    for item, handler in previous.items():
        signal.signal(item, handler)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True, type=Path)
    p.add_argument("--config-sha256", required=True)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--validate-only", action="store_true")
    a = p.parse_args()
    if a.validate_only:
        print(json.dumps(validate_only(a.config, a.config_sha256), sort_keys=True))
        return
    previous = install_signal_handlers()
    signal.setitimer(signal.ITIMER_REAL, INNER_TIMEOUT)
    try:
        execute(a.config, a.config_sha256, a.output)
    except BaseException as error:
        if a.output.is_dir() and not (a.output / "FAILED.json").exists():
            try:
                write(
                    a.output / "FAILED.json",
                    {
                        "schema": "olmo-granite-route-evaluation-failed/v1",
                        "error_type": type(error).__name__,
                        "error_message": str(error),
                        "traceback": traceback.format_exc(),
                        "config_sha256": a.config_sha256,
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
