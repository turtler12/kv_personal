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

CONFIG_SCHEMA = "olmo-granite-coverage-extension-evaluation-config/v1"
RESULT_SCHEMA = "olmo-granite-coverage-extension-evaluation-result/v1"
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
LABELS = ("current_endpoint", "extended_endpoint")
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
    "current_endpoint_checkpoint",
    "current_endpoint_metadata",
        "initialization_report",
    "extended_endpoint_checkpoint",
    "extended_endpoint_metadata",
    "seeded_untrained_checkpoint",
    "seeded_untrained_metadata",
    "seeded_control_proof",
    'baseline_training_acceptance',
    'baseline_training_result',
    'baseline_training_physical_closure',
    'baseline_evaluation_acceptance',
    'baseline_evaluation_physical_closure',
    'endpoint_frozen',
    'accepted_target_model_manifest',
    'checkpoint_stat_identities',
    "wrong_source_plan",
    "comparator",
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


def same_content(left: Any, right: Mapping[str, Any]) -> bool:
    return isinstance(left, Mapping) and left.get("bytes") == right.get("bytes") and left.get("sha256") == right.get("sha256")


def read_bound(config: Mapping[str, Any], name: str) -> dict[str, Any]:
    value = json.loads(check(config[name]).read_text())
    if not isinstance(value, dict):
        raise EvaluationPhaseError(f"{name} metadata is not an object")
    return value


def validate_acceptance(config: Mapping[str, Any], prefix: str, schema_prefix: str,
                        verdict: str) -> tuple[dict[str, Any], dict[str, Any]]:
    accepted = read_bound(config, prefix + "_acceptance")
    result = read_bound(config, prefix + "_result")
    physical = read_bound(config, prefix + "_physical_closure")
    if (accepted.get("schema") != schema_prefix + "-independent-acceptance/v1"
            or accepted.get("verdict") != verdict or accepted.get("approved") is not True
            or accepted.get("config_sha256") != result.get("config_sha256")
            or not same_content(accepted.get("result"), config[prefix + "_result"])
            or not same_content(accepted.get("physical_closure"), config[prefix + "_physical_closure"])
            or physical.get("schema") != schema_prefix + "-physical-closure/v1"
            or physical.get("config", {}).get("sha256") != result.get("config_sha256")
            or not same_content(physical.get("result"), config[prefix + "_result"])
            or physical.get("strict_zero_cleanup") is not True
            or physical.get("contains_tensors") is not False):
        raise EvaluationPhaseError(f"{prefix} lacks accepted physical closure")
    for value in (accepted, result, physical):
        _false(value, prefix)
    return result, physical


def validate_checkpoint_metadata(config: Mapping[str, Any], key: str,
                                 metadata_key: str, schema: str,
                                 label: str, step: int) -> dict[str, Any]:
    metadata = read_bound(config, metadata_key)
    basic = {"schema", "label", "step", "dimensions", "mapping", "seed", "objective",
             "checkpoint", "adapter_manifest", *FLAGS}
    extension = {"prior_updates", "added_updates", "cumulative_updates", "optimizer_steps",
                 "fresh_optimizer", "optimizer_state_resumed"} if step == 4096 else set()
    if (set(metadata) != basic | extension or metadata.get("schema") != schema
            or metadata.get("label") != label or metadata.get("step") != step
            or metadata.get("checkpoint") != config[key]
            or metadata.get("dimensions") != DIMENSIONS
            or metadata.get("mapping") != "normalized_depth"
            or metadata.get("seed") != SEED or metadata.get("objective") != "pure_kl"):
        raise EvaluationPhaseError(f"{metadata_key} lineage changed")
    if step == 4096 and (metadata.get("prior_updates") != 2048
            or metadata.get("added_updates") != 2048
            or metadata.get("cumulative_updates") != 4096
            or metadata.get("optimizer_steps") != 2048
            or metadata.get("fresh_optimizer") is not True
            or metadata.get("optimizer_state_resumed") is not False):
        raise EvaluationPhaseError("extended endpoint optimizer lineage changed")
    _false(metadata, metadata_key)
    return metadata


def validate_prerequisites(config: Mapping[str, Any]) -> dict[str, Any]:
    # Acceptance is required before any DEV value is loaded or model is imported.
    training, training_physical = validate_acceptance(
        config, "training", "olmo-granite-coverage-extension-training",
        "ACCEPT_VALID_COVERAGE_EXTENSION_TRAINING_PHASE")
    baseline, baseline_physical = validate_acceptance(
        config, "baseline_training", "olmo-granite-route-training",
        "ACCEPT_VALID_ROUTE_TRAINING_PHASE")
    if (training.get("schema") != "olmo-granite-coverage-extension-training-result/v1"
            or training.get("config_sha256") != "c1ef7c4d1da4a4ea94f9181efa559157cb67525b04aed3c6bdb53aed4a293bc1"
            or training.get("updates") != 2048 or training.get("prior_updates") != 2048
            or training.get("added_updates") != 2048 or training.get("cumulative_updates") != 4096
            or training.get("optimizer_steps") != 2048 or training.get("fresh_optimizer") is not True
            or training.get("optimizer_state_resumed") is not False
            or training.get("training_performed") is not True
            or training.get("evaluation_performed") is not False
            or training.get("dev_source_values_loaded") is not False
            or training.get("operative_source_cases") != 2048
            or training_physical.get("verdict") != "PASS_COVERAGE_EXTENSION_TRAINING_PHYSICAL_CLOSURE"
            or training_physical.get("new_endpoint_files_rehashed") != 1
            or training_physical.get("source_files_statted") != 2048
            or training_physical.get("dev_source_files_statted") != 0
            or training_physical.get("source_files_rehashed") != 0
            or training_physical.get("starting_checkpoint_rehashed") is not False
            or training_physical.get("endpoint") != config["extended_endpoint_checkpoint"]
            or baseline.get("config_sha256") != "ef04831ace906c11afde85d05db67a4b8974e2e581f8b94b48bbc442b8647656"
            or baseline.get("updates") != 2048
            or baseline.get("evaluation_performed") is not False
            or baseline_physical.get("verdict") != "PASS_ROUTE_TRAINING_PHYSICAL_CLOSURE"
            or baseline_physical.get("endpoint") != config["current_endpoint_checkpoint"]):
        raise EvaluationPhaseError("accepted training stages changed")
    frozen = read_bound(config, "endpoint_frozen")
    expected_frozen = {"schema", "endpoint", "training_summary", "endpoint_change_proof",
                       "final_optimizer_state", "starting_checkpoint_identity", "updates", "prior_updates",
                       "added_updates", "cumulative_updates", "optimizer_steps", "fresh_optimizer",
                       "optimizer_state_resumed", "evaluation_observed", *FLAGS}
    if (set(frozen) != expected_frozen
            or not same_content(training.get("endpoint_frozen"), config["endpoint_frozen"])
            or frozen.get("schema") != "olmo-granite-coverage-extension-training-endpoint-frozen/v1"
            or not same_content(frozen.get("endpoint"), config["extended_endpoint_metadata"])
            or frozen.get("training_summary") != training.get("training_summary")
            or frozen.get("endpoint_change_proof") != training.get("endpoint_change_proof")
            or frozen.get("final_optimizer_state") != training.get("optimizer_state_final")
            or frozen.get("starting_checkpoint_identity") != training.get("starting_checkpoint_identity")
            or any(frozen.get(k) != training.get(k) for k in ("updates", "prior_updates", "added_updates",
                    "cumulative_updates", "optimizer_steps", "fresh_optimizer", "optimizer_state_resumed"))
            or frozen.get("evaluation_observed") is not False):
        raise EvaluationPhaseError("endpoint was not frozen before DEV evaluation")
    _false(frozen, "endpoint freeze")
    data = read_bound(config, "data")
    readiness = read_bound(config, "data_readiness")
    plan_approval = read_bound(config, "plan_approval")
    if (config["data"]["sha256"] != "349df740d1fea4ca2a0bfb42afc34ccc9801e7e306efe051664fe8c62347d5fb"
            or data.get("schema") != "olmo-granite-coverage-extension-cases/v1"
            or readiness.get("schema") != "olmo-granite-coverage-extension-data-readiness/v1"
            or readiness.get("verdict") != "PASS_FROZEN_COVERAGE_EXTENSION_DATA"
            or readiness.get("cases_sha256") != canonical(data)
            or plan_approval.get("schema") != "olmo-granite-coverage-extension-evaluation-plan-approval/v1"
            or plan_approval.get("verdict") != "APPROVE_FIXED_EXTENSION_EVALUATION"
            or plan_approval.get("approved") is not True
            or plan_approval.get("launch_approved") is not False
            or plan_approval.get("plan_sha256") != config["plan"]["sha256"]
            or plan_approval.get("data_sha256") != config["data"]["sha256"]):
        raise EvaluationPhaseError("fixed data or evaluation plan approval changed")
    dev = data.get("validation_cases")
    if (not isinstance(dev, list) or len(dev) != 64
            or [r["id"] for r in dev] != data.get("validation_ids")
            or len({r["article_sha256"] for r in dev}) != 64
            or set(data["training_ids"]) & set(data["validation_ids"])):
        raise EvaluationPhaseError("DEV inventory changed")
    if any(sum(r["prefix_bucket"] == bucket for r in dev) != 32
           for bucket in ("approximately-256", "approximately-512")):
        raise EvaluationPhaseError("DEV buckets changed")
    source_manifest = read_bound(config, "source_manifest")
    rows = source_manifest.get("records")
    if (source_manifest.get("schema") != "olmo-granite-coverage-extension-source-combined-manifest/v1"
            or not isinstance(rows, list) or len(rows) != 2112
            or [r["case_id"] for r in rows] != [r["case_id"] for r in data["training_order"]] + data["validation_ids"]
            or any(r.get("provenance") != "coverage_extension_new_source_capture" for r in rows)
            or any(r.get("study_split") != "candidate_validation" for r in rows[2048:])):
        raise EvaluationPhaseError("source manifest changed")
    source_by_id = {r["case_id"]: r for r in rows[2048:]}
    if len(source_by_id) != 64:
        raise EvaluationPhaseError("DEV source captures missing")
    wrong = read_bound(config, "wrong_source_plan")
    if (set(wrong) != {"schema", "data_sha256", "resampling_helper_sha256", "donor_ids", "evidence", *FLAGS}
            or wrong.get("schema") != "olmo-granite-coverage-extension-wrong-source-plan/v1"
            or wrong.get("data_sha256") != config["data"]["sha256"]
            or wrong.get("resampling_helper_sha256") != config["helpers"]["transfer_controls"]["sha256"]
            or wrong.get("donor_ids") != data.get("wrong_source_ids")
            or wrong.get("evidence") != data.get("wrong_source_evidence")):
        raise EvaluationPhaseError("frozen wrong-source plan changed")
    donor = wrong["donor_ids"]
    expected = {}
    for bucket in ("approximately-256", "approximately-512"):
        ids = [c["id"] for c in dev if c["prefix_bucket"] == bucket]
        expected.update({case_id: ids[(i + 1) % len(ids)] for i, case_id in enumerate(ids)})
    if donor != expected or set(donor.values()) != set(source_by_id):
        raise EvaluationPhaseError("wrong-source permutation changed")
    cases_by_id = {c["id"]: c for c in dev}
    for item in wrong["evidence"]:
        case = cases_by_id[item["case_id"]]
        other = cases_by_id[donor[case["id"]]]
        if (item.get("donor_case_id") != other["id"] or item.get("method") != "cyclic_next_within_bucket"
                or item.get("prefix_bucket") != case["prefix_bucket"]
                or item.get("case_article_sha256") != case["article_sha256"]
                or item.get("donor_article_sha256") != other["article_sha256"]
                or case["article_sha256"] == other["article_sha256"]):
            raise EvaluationPhaseError("donor provenance changed")
    capture, capture_physical = validate_acceptance(config, "capture",
        "olmo-granite-coverage-extension-source-capture", "ACCEPT_VALID_SOURCE_CAPTURE_PHASE")
    if (capture.get("total_cases") != 2112 or capture.get("new_cases") != 2112
            or capture.get("reused_cases") != 0 or capture.get("source_only") is not True
            or capture.get("recipient_forward_performed") is not False
            or capture.get("dev_continuation_or_target_forward_performed") is not False
            or not same_content(capture.get("combined_manifest"), config["source_manifest"])
            or capture_physical.get("new_tensor_bindings") != [row["file"] for row in rows]
            or capture_physical.get("new_tensor_files_rehashed") != 2112
            or capture_physical.get("historical_files_rehashed") != 0
            or capture_physical.get("reused_files_statted") != 0):
        raise EvaluationPhaseError("accepted source capture changed")
    fit, fit_physical = validate_acceptance(config, "fit", "olmo-granite-adapter-fit", "ACCEPT_VALID_BOUNDED_TRAIN_FIT")
    metadata = {
        "current_endpoint": validate_checkpoint_metadata(config, "current_endpoint_checkpoint", "current_endpoint_metadata",
             "olmo-granite-route-training-checkpoint/v1", "endpoint-02048", 2048),
        "extended_endpoint": validate_checkpoint_metadata(config, "extended_endpoint_checkpoint", "extended_endpoint_metadata",
             "olmo-granite-coverage-extension-training-checkpoint/v1", "endpoint-04096", 4096),
        "seeded_untrained": validate_checkpoint_metadata(config, "seeded_untrained_checkpoint", "seeded_untrained_metadata",
             "olmo-granite-adapter-fit-checkpoint/v1", "seeded-untrained", 0),
    }
    if (not same_content(baseline.get("endpoint"), config["current_endpoint_metadata"])
            or not same_content(training.get("endpoint"), config["extended_endpoint_metadata"])
            or fit_physical.get("tensor_bindings", {}).get(config["seeded_untrained_checkpoint"]["path"])
            != config["seeded_untrained_checkpoint"]):
        raise EvaluationPhaseError("candidate checkpoint metadata lineage changed")
    report = read_bound(config, "initialization_report")
    seeded_proof = read_bound(config, "seeded_control_proof")
    if (set(report) != INITIALIZATION_REPORT_KEYS
            or not same_content(fit.get("initialization"), config["initialization_report"])
            or not same_content(report.get("seeded_control_proof"), config["seeded_control_proof"])
            or set(seeded_proof) != SEEDED_CONTROL_PROOF_KEYS
            or seeded_proof.get("schema") != "olmo-granite-adapter-fit-seeded-control-proof/v1"
            or seeded_proof.get("dimensions") != DIMENSIONS or seeded_proof.get("mapping") != "normalized_depth"
            or seeded_proof.get("seed") != SEED or seeded_proof.get("pre_initialization_state_equal") is not True
            or seeded_proof.get("storage_aliased") is not False
            or seeded_proof.get("original_normalization_preserved") is not True):
        raise EvaluationPhaseError("original seeded control provenance changed")
    eval_accept = read_bound(config, "baseline_evaluation_acceptance")
    eval_physical = read_bound(config, "baseline_evaluation_physical_closure")
    if (eval_accept.get("schema") != "olmo-granite-route-evaluation-independent-acceptance/v1"
            or eval_accept.get("verdict") != "ACCEPT_VALID_ROUTE_EVALUATION_PHASE"
            or eval_accept.get("approved") is not True
            or not same_content(eval_accept.get("physical_closure"), config["baseline_evaluation_physical_closure"])
            or eval_physical.get("schema") != "olmo-granite-route-evaluation-physical-closure/v1"
            or eval_physical.get("verdict") != "PASS_ROUTE_EVALUATION_PHYSICAL_CLOSURE"
            or eval_physical.get("historical_checkpoint_files_rehashed") != 0
            or eval_accept.get("config_sha256") != eval_physical.get("config", {}).get("sha256")
            or not same_content(eval_accept.get("result"), eval_physical.get("result", {}))
            or eval_physical.get("strict_zero_cleanup") is not True
            or eval_physical.get("contains_tensors") is not False):
        raise EvaluationPhaseError("prior checkpoint stat lineage changed")
    anchor = read_bound(config, "checkpoint_stat_identities")
    keys = ("current_endpoint_checkpoint", "extended_endpoint_checkpoint", "seeded_untrained_checkpoint")
    anchored = anchor.get("files")
    if (anchor.get("schema") != "olmo-granite-coverage-extension-evaluation-checkpoint-stat-anchors/v1"
            or anchor.get("training_physical_closure_sha256") != config["training_physical_closure"]["sha256"]
            or anchor.get("historical_files_hashed") != 0
            or not isinstance(anchored, list) or len(anchored) != 3
            or [x.get("path") for x in anchored] != [config[k]["path"] for k in keys]):
        raise EvaluationPhaseError("checkpoint stat anchors changed")
    checkpoint_stats = dict(zip(keys, anchored))
    old_stats = {x["path"]: x for x in eval_physical["checkpoint_stat_identities"]}
    for key in ("current_endpoint_checkpoint", "seeded_untrained_checkpoint"):
        if checkpoint_stats[key] != old_stats.get(config[key]["path"]):
            raise EvaluationPhaseError("historical checkpoint stat identity changed")
    if checkpoint_stats["current_endpoint_checkpoint"] != training_physical.get("starting_checkpoint_stat"):
        raise EvaluationPhaseError("extension starting checkpoint stat identity changed")
    if checkpoint_stats["extended_endpoint_checkpoint"] != training_physical.get("endpoint_stat"):
        raise EvaluationPhaseError("extended checkpoint accepted hash-time stat identity changed")
    for key in keys:
        if checkpoint_stats[key] != stat_identity(stat_check(config[key])):
            raise EvaluationPhaseError("current checkpoint stat identity changed")
    model_manifest = read_bound(config, "accepted_target_model_manifest")
    if not same_content(training.get("model_before"), config["accepted_target_model_manifest"]):
        raise EvaluationPhaseError("accepted Granite parameter manifest changed")
    for name, value in (("data", data), ("readiness", readiness), ("plan approval", plan_approval),
                        ("source", source_manifest), ("wrong", wrong), ("report", report),
                        ("seeded proof", seeded_proof), ("baseline eval", eval_accept), ("baseline closure", eval_physical)):
        _false(value, name)
    return {"data": data, "dev": dev, "source_by_id": source_by_id, "donor": donor,
            "metadata": metadata, "fit": fit, "accepted_model_manifest": model_manifest,
            "checkpoint_stats": checkpoint_stats}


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
        config["current_endpoint_metadata"],
        config["initialization_report"],
        config["extended_endpoint_metadata"],
        config["seeded_untrained_metadata"],
        config["seeded_control_proof"],
        config['baseline_training_acceptance'],
        config['baseline_training_result'],
        config['baseline_training_physical_closure'],
        config['baseline_evaluation_acceptance'],
        config['baseline_evaluation_physical_closure'],
        config['endpoint_frozen'],
        config['accepted_target_model_manifest'],
        config['checkpoint_stat_identities'],
        config["wrong_source_plan"],
        config["comparator"],
        config["manifest"],
        config["plan"],
        config["plan_approval"],
    ]:
        check(record)
    for name in (
        "current_endpoint_checkpoint",
        "extended_endpoint_checkpoint",
        "seeded_untrained_checkpoint",
    ):
        stat_check(config[name])
    if check(config["code"]["driver"]).resolve() != Path(__file__).resolve():
        raise EvaluationPhaseError("active driver is not bound")
    if (
        config.get("output_root")
        != "/home/ubuntu/model-mesh-20260926/olmo-granite-coverage-extension-v1/evaluation-v1/attempt-v1"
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
    return validate_prerequisites(config)


def load_source(record: Mapping[str, Any], torch: Any) -> Mapping[str, Any]:
    p = stat_check(record["file"])
    if stat_identity(p) != record.get("stat_identity"):
        raise EvaluationPhaseError("source stat identity changed")
    payload = torch.load(p, map_location="cpu", weights_only=True)
    expected = "olmo-granite-coverage-extension-source-capture/v1"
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
        "current_endpoint": (
            "current_endpoint_checkpoint",
            "current_endpoint_metadata",
        ),
        "extended_endpoint": ("extended_endpoint_checkpoint", "extended_endpoint_metadata"),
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
        "current_endpoint": ("endpoint-02048", 2048),
        "extended_endpoint": ("endpoint-04096", 4096),
        "seeded_untrained": ("seeded-untrained", 0),
    }[label]
    expected_schema = {
        "current_endpoint": "olmo-granite-route-training-checkpoint/v1",
        "extended_endpoint": "olmo-granite-coverage-extension-training-checkpoint/v1",
        "seeded_untrained": "olmo-granite-adapter-fit-checkpoint/v1",
    }[label]
    if (
        payload.get("schema") != expected_schema
        or payload.get("objective") != "pure_kl"
        or payload.get("label") != wanted[0]
        or payload.get("step") != wanted[1]
        or payload.get("dimensions") != DIMENSIONS
        or payload.get("mapping") != "normalized_depth"
        or payload.get("seed") != SEED
        or not isinstance(payload.get("state_dict"), Mapping)
    ):
        raise EvaluationPhaseError(f"{label} checkpoint payload changed")
    if label == "extended_endpoint" and any(payload.get(k) != v for k, v in {
        "prior_updates": 2048, "added_updates": 2048, "cumulative_updates": 4096,
        "optimizer_steps": 2048, "fresh_optimizer": True, "optimizer_state_resumed": False,
    }.items()):
        raise EvaluationPhaseError("extended checkpoint optimizer lineage changed")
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
                        "schema": "olmo-granite-coverage-extension-native-reference/v1",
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
        "schema": "olmo-granite-coverage-extension-native-reference-manifest/v1",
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
            "schema": "olmo-granite-coverage-extension-native-references-frozen/v1",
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
            "schema": "olmo-granite-coverage-extension-evaluation-run/v1",
            "pid": os.getpid(),
            "started_unix": time.time(),
            "config_sha256": claimed,
            "worker_id": "h100",
        },
    )
    mods = load_helpers(config)
    guard = mods["resource_guard"]
    admission = guard.resources(dict(config), admission=True)
    if admission["free_disk_bytes"] < sum(config["tensor_budget"].values()):
        raise EvaluationPhaseError("native reference budget would consume the disk reserve")
    write(
        run / "admission.json",
        {"schema": "olmo-granite-coverage-extension-evaluation-admission/v1", **admission},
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
            "schema": "olmo-granite-coverage-extension-evaluation-runtime-controls/v1",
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
            "current_endpoint_checkpoint",
            "extended_endpoint_checkpoint",
            "seeded_untrained_checkpoint",
        )
    }
    if checkpoint_before != inputs["checkpoint_stats"]:
        raise EvaluationPhaseError("accepted checkpoint stat anchors changed")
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
                "schema": "olmo-granite-coverage-extension-evaluation-checkpoint-identities/v1",
                "before": checkpoint_before,
                "after": checkpoint_after,
                "unchanged": True,
                **FLAGS,
            },
        )
        inventory = write(
            run / "tensor-inventory.json",
            {
                "schema": "olmo-granite-coverage-extension-evaluation-tensor-inventory/v1",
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
                "schema": "olmo-granite-coverage-extension-evaluation-work-complete/v1",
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
        "schema": "olmo-granite-coverage-extension-evaluation-cpu-validation/v1",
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
                        "schema": "olmo-granite-coverage-extension-evaluation-failed/v1",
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
