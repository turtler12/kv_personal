"""Frozen evaluation-only phase for the Qwen3-to-Granite route study."""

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
import shutil
import signal
import subprocess
import sys
import time
import traceback
from typing import Any, Mapping

CONFIG_SCHEMA = "qwen-granite-coverage-960-evaluation-config/v1"
RESULT_SCHEMA = "qwen-granite-coverage-960-evaluation-result/v1"
SEED = 2026100222
TIMEOUT = 1800
INNER_TIMEOUT = 1680
DIMENSIONS = {
    "source_layers": 36,
    "source_width": 2048,
    "target_layers": 40,
    "target_width": 2048,
    "rank": 256,
    "residual_rank": 64,
}
SOURCE_IDENTITY = (
    "Qwen/Qwen3-4B-Instruct-2507@cdbee75f17c01a7cc42f958dc650907174af0554"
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
LABELS = ("current_endpoint_00576", "extended_endpoint_01536")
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
    "prior_training_acceptance",
    "prior_training_result",
    "prior_training_physical_closure",
    "prior_evaluation_acceptance",
    "prior_evaluation_result",
    "prior_evaluation_physical_closure",
    "prior_evaluation_comparison",
    "fit_acceptance",
    "fit_result",
    "fit_physical_closure",
    "current_endpoint_00576_checkpoint",
    "current_endpoint_00576_metadata",
    "extended_endpoint_01536_checkpoint",
    "extended_endpoint_01536_metadata",
    "seeded_untrained_checkpoint",
    "seeded_untrained_metadata",
    'endpoint_frozen',
    'accepted_target_model_manifest',
    'checkpoint_stat_identities',
    "comparator",
    "postprocessor",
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


def resource_snapshot(config: Mapping[str, Any], *, admission: bool) -> dict[str, Any]:
    """Observe the empty-baseline GH200 contract without legacy protected PIDs."""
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
        raise EvaluationPhaseError("unexpected external GH200 owner")
    if admission and processes != cuda["external_owner_baseline"]:
        raise EvaluationPhaseError("GH200 admission owner baseline changed")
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
    if gpu is None or (
        admission and gpu["free_bytes"] < cuda["minimum_free_bytes"]
    ):
        raise EvaluationPhaseError("GPU capacity admission failed")

    def memory(path: str, key: str) -> int:
        for line in Path(path).read_text().splitlines():
            parts = line.split()
            if parts and parts[0] == key + ":":
                return int(parts[1]) * 1024
        raise EvaluationPhaseError("host memory evidence missing")

    host = {
        "available_bytes": memory("/proc/meminfo", "MemAvailable"),
        "process_rss_bytes": memory("/proc/self/status", "VmRSS"),
    }
    if (
        host["available_bytes"] < cuda["minimum_host_available_bytes"]
        or host["process_rss_bytes"] > cuda["process_rss_ceiling_bytes"]
    ):
        raise EvaluationPhaseError("host capacity gate failed")
    own = sum(
        row["used_bytes"] for row in processes if row["pid"] == os.getpid()
    )
    if own > cuda["process_ceiling_bytes"]:
        raise EvaluationPhaseError("own GPU ceiling exceeded")
    free_disk = shutil.disk_usage(Path(str(config["output_root"])).parent).free
    required = cuda["disk_reserve_bytes"]
    if admission:
        required += config["tensor_budget"]["native_reference_bytes_maximum"]
    if free_disk < required:
        raise EvaluationPhaseError("evaluation disk reserve unavailable")
    return {
        "gpu": gpu,
        "host_memory": host,
        "processes": processes,
        "own_bytes": own,
        "free_disk_bytes": free_disk,
        "unix": time.time(),
    }


def resource_row(
    config: Mapping[str, Any], torch: Any, stage: str
) -> dict[str, Any]:
    row = {
        "stage": stage,
        **resource_snapshot(config, admission=False),
        "allocated_bytes": int(torch.cuda.memory_allocated()),
        "reserved_bytes": int(torch.cuda.memory_reserved()),
        "peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
        "peak_reserved_bytes": int(torch.cuda.max_memory_reserved()),
    }
    if (
        int(row["own_bytes"]) > config["cuda"]["process_ceiling_bytes"]
        or int(row["peak_allocated_bytes"])
        > config["cuda"]["allocator_limit_bytes"]
        or int(row["peak_reserved_bytes"])
        > config["cuda"]["allocator_limit_bytes"]
        or int(row["host_memory"]["process_rss_bytes"])
        > config["cuda"]["process_rss_ceiling_bytes"]
        or {item["pid"] for item in row["processes"]} != {os.getpid()}
    ):
        raise EvaluationPhaseError("resource ceiling crossed")
    return row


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
                 "fresh_optimizer", "optimizer_state_resumed"} if step in (576, 1536) else set()
    if (set(metadata) != basic | extension or metadata.get("schema") != schema
            or metadata.get("label") != label or metadata.get("step") != step
            or metadata.get("checkpoint") != config[key]
            or metadata.get("dimensions") != DIMENSIONS
            or metadata.get("mapping") != "normalized_depth"
            or metadata.get("seed") != SEED or metadata.get("objective") != "pure_kl"):
        raise EvaluationPhaseError(f"{metadata_key} lineage changed")
    expected = {576: (64, 512, 576, 512), 1536: (576, 960, 1536, 960)}.get(step)
    if expected and ((metadata.get("prior_updates"), metadata.get("added_updates"),
                      metadata.get("cumulative_updates"), metadata.get("optimizer_steps")) != expected
            or metadata.get("fresh_optimizer") is not True
            or metadata.get("optimizer_state_resumed") is not False):
        raise EvaluationPhaseError("checkpoint optimizer lineage changed")
    _false(metadata, metadata_key)
    return metadata


def validate_prerequisites(config: Mapping[str, Any]) -> dict[str, Any]:
    # No DEV source value is opened until all accepted phases and metadata pass.
    training, training_physical = validate_acceptance(
        config, "training", "qwen-granite-coverage-960-training",
        "ACCEPT_VALID_COVERAGE_960_TRAINING_PHASE",
    )
    prior_training, prior_physical = validate_acceptance(
        config, "prior_training", "qwen-granite-coverage-extension-training",
        "ACCEPT_VALID_COVERAGE_EXTENSION_TRAINING_PHASE",
    )
    prior_eval, prior_eval_physical = validate_acceptance(
        config, "prior_evaluation", "qwen-granite-coverage-extension-evaluation",
        "ACCEPT_VALID_COVERAGE_EXTENSION_EVALUATION_PHASE",
    )
    prior_comparison = read_bound(config, "prior_evaluation_comparison")
    if (
        prior_eval.get("evaluation_rows") != 128
        or prior_eval.get("dev_evaluation_performed") is not True
        or prior_eval.get("training_performed") is not False
        or prior_eval_physical.get("verdict")
        != "PASS_COVERAGE_EXTENSION_EVALUATION_PHYSICAL_CLOSURE"
        or prior_comparison.get("schema")
        != "qwen-granite-coverage-extension-gate-summary/v1"
        or prior_comparison.get("classification")
        != "QWEN_GRANITE_COVERAGE_EXTENSION_SUPPORTED"
        or not same_content(
            prior_comparison.get("result"), config["prior_evaluation_result"]
        )
        or not same_content(
            prior_comparison.get("physical_closure"),
            config["prior_evaluation_physical_closure"],
        )
        or not same_content(
            prior_comparison.get("execution_acceptance"),
            config["prior_evaluation_acceptance"],
        )
    ):
        raise EvaluationPhaseError("accepted prior held-out evaluation changed")
    _false(prior_comparison, "prior evaluation comparison")
    fit, fit_physical = validate_acceptance(
        config, "fit", "qwen-granite-adapter-fit",
        "ACCEPT_VALID_BOUNDED_TRAIN_FIT",
    )
    if (
        training.get("schema") != "qwen-granite-coverage-960-training-result/v1"
        or training_physical.get("verdict") != "PASS_COVERAGE_960_TRAINING_PHYSICAL_CLOSURE"
        or training.get("updates") != 960
        or training.get("prior_updates") != 576
        or training.get("added_updates") != 960
        or training.get("cumulative_updates") != 1536
        or training.get("optimizer_steps") != 960
        or training.get("fresh_optimizer") is not True
        or training.get("optimizer_state_resumed") is not False
        or training.get("training_performed") is not True
        or training.get("evaluation_performed") is not False
        or training.get("dev_evaluation_performed") is not False
        or training.get("dev_source_values_loaded") is not False
        or training.get("operative_source_cases") != 960
        or training_physical.get("new_endpoint_files_rehashed") != 1
        or training_physical.get("source_files_statted") != 960
        or training_physical.get("dev_source_files_statted") != 0
        or training_physical.get("source_files_rehashed") != 0
        or training_physical.get("starting_checkpoint_rehashed") is not False
        or not same_content(training.get("endpoint"), config["extended_endpoint_01536_metadata"])
        or fit.get("schema") != "qwen-granite-adapter-fit-result/v1"
        or fit.get("fit_gate", {}).get("classification") != "FIT_IMPROVED"
        or fit.get("dev_evaluation_performed") is not False
        or fit_physical.get("new_tensor_files_rehashed") != 43
        or fit_physical.get("classification") != "FIT_IMPROVED"
        or prior_training.get("cumulative_updates") != 576
        or prior_physical.get("endpoint") != config["current_endpoint_00576_checkpoint"]
        or not same_content(
            prior_training.get("endpoint"), config["current_endpoint_00576_metadata"]
        )
    ):
        raise EvaluationPhaseError("accepted training stages changed")
    frozen = read_bound(config, "endpoint_frozen")
    if (
        frozen.get("schema") != "qwen-granite-coverage-960-training-endpoint-frozen/v1"
        or not same_content(training.get("endpoint_frozen"), config["endpoint_frozen"])
        or not same_content(frozen.get("endpoint"), config["extended_endpoint_01536_metadata"])
        or frozen.get("updates") != 960
        or frozen.get("prior_updates") != 576
        or frozen.get("added_updates") != 960
        or frozen.get("cumulative_updates") != 1536
        or frozen.get("optimizer_steps") != 960
        or frozen.get("fresh_optimizer") is not True
        or frozen.get("optimizer_state_resumed") is not False
        or frozen.get("evaluation_observed") is not False
    ):
        raise EvaluationPhaseError("endpoint was not frozen before DEV evaluation")
    _false(frozen, "endpoint freeze")
    data = read_bound(config, "data")
    readiness = read_bound(config, "data_readiness")
    approval = read_bound(config, "plan_approval")
    if (
        data.get("schema") != "qwen-granite-coverage-960-cases/v1"
        or readiness.get("schema") != "qwen-granite-coverage-960-data-readiness/v1"
        or readiness.get("verdict") != "PASS_FROZEN_QWEN_GRANITE_COVERAGE_960_DATA"
        or readiness.get("cases_sha256") != canonical(data)
        or approval.get("schema") != "qwen-granite-coverage-960-prospective-plan-review/v1"
        or approval.get("verdict") != "APPROVE_FIXED_COVERAGE_960_PLAN"
        or approval.get("approved") is not True
        or approval.get("gpu_execution_approved") is not False
    ):
        raise EvaluationPhaseError("fixed data or plan approval changed")
    dev = data.get("validation_cases")
    ids = data.get("validation_ids")
    if (
        not isinstance(dev, list) or len(dev) != 64
        or not isinstance(ids, list) or [r.get("id") for r in dev] != ids
        or len(set(ids)) != 64
        or len({r.get("article_sha256") for r in dev}) != 64
        or set(data.get("training_ids", [])) & set(ids)
        or any(sum(r.get("prefix_bucket") == bucket for r in dev) != 32
               for bucket in ("approximately-256", "approximately-512"))
    ):
        raise EvaluationPhaseError("DEV inventory changed")
    manifest = read_bound(config, "source_manifest")
    rows = manifest.get("records")
    ordered = [r.get("case_id") for r in data.get("training_order", [])] + ids
    if (
        manifest.get("schema") != "qwen-granite-coverage-960-source-combined-manifest/v1"
        or not isinstance(rows, list) or len(rows) != 1024
        or [r.get("case_id") for r in rows] != ordered
        or manifest.get("training_cases") != 960 or manifest.get("dev_cases") != 64
        or any(r.get("study_split") != "candidate_validation" for r in rows[960:])
    ):
        raise EvaluationPhaseError("source manifest changed")
    source_by_id = {r["case_id"]: r for r in rows[960:]}
    donors = data.get("wrong_source_ids")
    evidence = data.get("wrong_source_evidence")
    if not isinstance(donors, dict) or set(donors) != set(ids) or not isinstance(evidence, list) or len(evidence) != 64:
        raise EvaluationPhaseError("wrong-source plan changed")
    indexed = {r["id"]: r for r in dev}
    for case_id, row in zip(ids, evidence, strict=True):
        donor = donors[case_id]
        if (row.get("case_id") != case_id or row.get("donor_case_id") != donor
                or donor == case_id or indexed[donor]["prefix_bucket"] != indexed[case_id]["prefix_bucket"]
                or indexed[donor]["article_sha256"] == indexed[case_id]["article_sha256"]):
            raise EvaluationPhaseError("wrong-source evidence changed")
    capture, capture_physical = validate_acceptance(
        config, "capture", "qwen-granite-coverage-960-source-capture",
        "ACCEPT_VALID_SOURCE_CAPTURE_PHASE",
    )
    if (
        capture.get("total_cases") != 1024 or capture.get("new_cases") != 1024
        or capture.get("reused_cases") != 0 or capture.get("source_only") is not True
        or capture.get("recipient_forward_performed") is not False
        or capture.get("dev_continuation_or_target_forward_performed") is not False
        or not same_content(capture.get("combined_manifest"), config["source_manifest"])
        or capture_physical.get("new_tensor_bindings") != [r["file"] for r in rows]
        or capture_physical.get("new_tensor_files_rehashed") != 1024
        or capture_physical.get("historical_files_rehashed") != 0
    ):
        raise EvaluationPhaseError("accepted source capture changed")
    metadata = {
        "current_endpoint_00576": validate_checkpoint_metadata(
            config, "current_endpoint_00576_checkpoint", "current_endpoint_00576_metadata",
            "qwen-granite-coverage-extension-training-checkpoint/v1", "endpoint-00576", 576),
        "extended_endpoint_01536": validate_checkpoint_metadata(
            config, "extended_endpoint_01536_checkpoint", "extended_endpoint_01536_metadata",
            "qwen-granite-coverage-960-training-checkpoint/v1", "endpoint-01536", 1536),
        "seeded_untrained": validate_checkpoint_metadata(
            config, "seeded_untrained_checkpoint", "seeded_untrained_metadata",
            "qwen-granite-adapter-fit-checkpoint/v1", "seeded-untrained", 0),
    }
    anchor = read_bound(config, "checkpoint_stat_identities")
    keys = ("current_endpoint_00576_checkpoint", "extended_endpoint_01536_checkpoint", "seeded_untrained_checkpoint")
    anchored = anchor.get("files")
    if (anchor.get("schema") != "qwen-granite-coverage-960-evaluation-checkpoint-stat-anchors/v1"
            or anchor.get("training_physical_closure_sha256") != config["training_physical_closure"]["sha256"]
            or anchor.get("fit_physical_closure_sha256") != config["fit_physical_closure"]["sha256"]
            or anchor.get("historical_files_hashed") != 0
            or not isinstance(anchored, list) or len(anchored) != 3
            or [r.get("path") for r in anchored] != [config[k]["path"] for k in keys]):
        raise EvaluationPhaseError("checkpoint stat anchors changed")
    checkpoint_stats = dict(zip(keys, anchored, strict=True))
    fit_tensors = fit_physical.get("tensor_bindings", {})
    if fit_tensors.get(config["seeded_untrained_checkpoint"]["path"]) != config["seeded_untrained_checkpoint"]:
        raise EvaluationPhaseError("accepted fit checkpoint content binding changed")
    if prior_physical.get("endpoint") != config["current_endpoint_00576_checkpoint"]:
        raise EvaluationPhaseError("accepted current checkpoint content binding changed")
    if training_physical.get("endpoint") != config["extended_endpoint_01536_checkpoint"]:
        raise EvaluationPhaseError("accepted extended checkpoint content binding changed")
    for key in keys:
        if checkpoint_stats[key] != stat_identity(stat_check(config[key])):
            raise EvaluationPhaseError("current checkpoint stat identity changed")
    model_manifest = read_bound(config, "accepted_target_model_manifest")
    if not same_content(training.get("model_before"), config["accepted_target_model_manifest"]):
        raise EvaluationPhaseError("accepted Granite model manifest changed")
    for name, record in (("data", data), ("readiness", readiness), ("approval", approval),
                         ("source", manifest), ("capture", capture), ("fit", fit), ("training", training)):
        _false(record, name)
    return {"data": data, "dev": dev, "source_by_id": source_by_id, "donor": donors,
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
        config.get("worker_id") != "gh200"
        or config.get("seed") != SEED
        or config.get("timeout_seconds") != TIMEOUT
        or config.get("inner_timeout_seconds") != INNER_TIMEOUT
        or config.get("dimensions") != DIMENSIONS
        or config.get("flags") != FLAGS
    ):
        raise EvaluationPhaseError("fixed evaluation contract changed")
    if set(config.get("helpers", {})) != HELPERS or set(config.get("code", {})) != {
        "driver", "launcher", "collector",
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
        config["prior_training_acceptance"],
        config["prior_training_result"],
        config["prior_training_physical_closure"],
        config["prior_evaluation_acceptance"],
        config["prior_evaluation_result"],
        config["prior_evaluation_physical_closure"],
        config["prior_evaluation_comparison"],
        config["fit_acceptance"],
        config["fit_result"],
        config["fit_physical_closure"],
        config["current_endpoint_00576_metadata"],
        config["extended_endpoint_01536_metadata"],
        config["seeded_untrained_metadata"],
        config['endpoint_frozen'],
        config['accepted_target_model_manifest'],
        config['checkpoint_stat_identities'],
        config["comparator"],
        config["postprocessor"],
        config["manifest"],
        config["plan"],
        config["plan_approval"],
    ]:
        check(record)
    for name in (
        "current_endpoint_00576_checkpoint",
        "extended_endpoint_01536_checkpoint",
        "seeded_untrained_checkpoint",
    ):
        stat_check(config[name])
    if check(config["code"]["driver"]).resolve() != Path(__file__).resolve():
        raise EvaluationPhaseError("active driver is not bound")
    if (
        config.get("output_root")
        != "/home/ubuntu/model-mesh-20260926/qwen-granite-coverage-960-v1/evaluation-v1/attempt-v1"
    ):
        raise EvaluationPhaseError("evaluation output root changed")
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
    }:
        raise EvaluationPhaseError("CUDA resource contract changed")
    if config.get("lock") != {
        "path": "/home/ubuntu/model-mesh-20260926/.counterfactual-cuda-fp32.lock",
        "device": 64769,
        "inode": 19190451,
    }:
        raise EvaluationPhaseError("lock contract changed")
    if config.get("models") != {
        "source": {
            "alias": "qwen3",
            "identity": SOURCE_IDENTITY,
            "artifact_manifest_sha256": "52d0a66a307d90bb89140cf33f967debafade77164c925e0b3bf69ddc8f9d553",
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
    expected = "qwen-granite-coverage-960-source-capture/v1"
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
        "current_endpoint_00576": (
            "current_endpoint_00576_checkpoint",
            "current_endpoint_00576_metadata",
        ),
        "extended_endpoint_01536": ("extended_endpoint_01536_checkpoint", "extended_endpoint_01536_metadata"),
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
        "current_endpoint_00576": ("endpoint-00576", 576),
        "extended_endpoint_01536": ("endpoint-01536", 1536),
        "seeded_untrained": ("seeded-untrained", 0),
    }[label]
    expected_schema = {
        "current_endpoint_00576": "qwen-granite-coverage-extension-training-checkpoint/v1",
        "extended_endpoint_01536": "qwen-granite-coverage-960-training-checkpoint/v1",
        "seeded_untrained": "qwen-granite-adapter-fit-checkpoint/v1",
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
    if label == "extended_endpoint_01536" and any(payload.get(k) != v for k, v in {
        "prior_updates": 576, "added_updates": 960, "cumulative_updates": 1536,
        "optimizer_steps": 960, "fresh_optimizer": True, "optimizer_state_resumed": False,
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
                        "schema": "qwen-granite-coverage-960-native-reference/v1",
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
                resource_row(
                    config,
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
        "schema": "qwen-granite-coverage-960-native-reference-manifest/v1",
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
            "schema": "qwen-granite-coverage-960-native-references-frozen/v1",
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
                resource_row(
                    config, torch, f"case-{label}-{index + 1}"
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
            "schema": "qwen-granite-coverage-960-evaluation-run/v1",
            "pid": os.getpid(),
            "started_unix": time.time(),
            "config_sha256": claimed,
            "worker_id": "gh200",
        },
    )
    mods = load_helpers(config)
    admission = resource_snapshot(config, admission=True)
    if admission["free_disk_bytes"] < sum(config["tensor_budget"].values()):
        raise EvaluationPhaseError("native reference budget would consume the disk reserve")
    write(
        run / "admission.json",
        {"schema": "qwen-granite-coverage-960-evaluation-admission/v1", **admission},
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
            "schema": "qwen-granite-coverage-960-evaluation-runtime-controls/v1",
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
            "current_endpoint_00576_checkpoint",
            "extended_endpoint_01536_checkpoint",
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
            resource_row(config, torch, "target-model-loaded"),
        )
        native = native_references(
            config, inputs, runtime, native_dir, mods, torch, resources
        )
        append(
            resources,
            resource_row(
                config, torch, "native-references-frozen"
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
                resource_row(config, torch, f"candidate-{label}-loaded"),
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
                resource_row(config, torch, f"candidate-{label}-complete"),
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
            resources, resource_row(config, torch, "completed")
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
                "schema": "qwen-granite-coverage-960-evaluation-checkpoint-identities/v1",
                "before": checkpoint_before,
                "after": checkpoint_after,
                "unchanged": True,
                **FLAGS,
            },
        )
        inventory = write(
            run / "tensor-inventory.json",
            {
                "schema": "qwen-granite-coverage-960-evaluation-tensor-inventory/v1",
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
                "schema": "qwen-granite-coverage-960-evaluation-work-complete/v1",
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
        "schema": "qwen-granite-coverage-960-evaluation-cpu-validation/v1",
        "config_sha256": claimed,
        "cpu_validation_passed": True,
        "gpu_started": False,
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
                        "schema": "qwen-granite-coverage-960-evaluation-failed/v1",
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
