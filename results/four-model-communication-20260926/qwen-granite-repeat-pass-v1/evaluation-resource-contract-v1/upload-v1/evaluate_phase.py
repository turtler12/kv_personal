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

CONFIG_SCHEMA = "qwen-granite-repeat-pass-evaluation-config/v1"
RESULT_SCHEMA = "qwen-granite-repeat-pass-evaluation-result/v1"
SEED = 2026100222
TIMEOUT = 2400
INNER_TIMEOUT = 2280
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
LABELS = ("accepted_endpoint_01536", "repeat_pass_endpoint_02496")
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
    "fresh_dev_cases", "fresh_dev_acceptance",
    "dev_capture_acceptance", "dev_capture_result",
    "dev_capture_physical_closure", "dev_source_manifest",
    "repeat_training_acceptance", "repeat_training_result",
    "repeat_training_physical_closure",
    "coverage_training_acceptance", "coverage_training_result",
    "coverage_training_physical_closure",
    "train_fit_selection", "train_fit_data_acceptance",
    "train_fit_acceptance", "train_fit_result",
    "train_fit_physical_closure", "train_fit_source_manifest",
    "train_native_references",
    "accepted_endpoint_01536_checkpoint",
    "accepted_endpoint_01536_metadata",
    "repeat_pass_endpoint_02496_checkpoint",
    "repeat_pass_endpoint_02496_metadata",
    "seeded_untrained_checkpoint",
    "seeded_untrained_metadata",
    'endpoint_frozen',
    'accepted_target_model_manifest',
    'checkpoint_stat_identities',
    "comparator",
    "manifest",
    "plan",
    "prospective_inputs",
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


def observe_resources(config: Mapping[str, Any], *, admission: bool) -> dict[str, Any]:
    """Observe the GH200 resource contract without an H100 protected owner."""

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
    if gpu is None or (admission and gpu["free_bytes"] < cuda["minimum_free_bytes"]):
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
    own = sum(row["used_bytes"] for row in processes if row["pid"] == os.getpid())
    if own > cuda["process_ceiling_bytes"]:
        raise EvaluationPhaseError("own GPU ceiling exceeded")
    free_disk = shutil.disk_usage(Path(str(config["output_root"])).parent).free
    if free_disk < cuda["disk_reserve_bytes"]:
        raise EvaluationPhaseError("disk reserve unavailable")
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
    """Record one in-process GH200 resource observation under the frozen caps."""

    row = {
        "stage": stage,
        **observe_resources(config, admission=False),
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
                        verdict: str, physical_verdict: str) -> tuple[dict[str, Any], dict[str, Any]]:
    accepted = read_bound(config, prefix + "_acceptance")
    result = read_bound(config, prefix + "_result")
    physical = read_bound(config, prefix + "_physical_closure")
    if (accepted.get("schema") != schema_prefix + "-independent-acceptance/v1"
            or accepted.get("verdict") != verdict or accepted.get("approved") is not True
            or accepted.get("config_sha256") != result.get("config_sha256")
            or not same_content(accepted.get("result"), config[prefix + "_result"])
            or not same_content(accepted.get("physical_closure"), config[prefix + "_physical_closure"])
            or physical.get("schema") != schema_prefix + "-physical-closure/v1"
            or physical.get("verdict") != physical_verdict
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
    extension = {
        "prior_updates", "added_updates", "cumulative_updates", "optimizer_steps",
        "fresh_optimizer", "optimizer_state_resumed",
    } if step in {1536, 2496} else set()
    if (set(metadata) != basic | extension or metadata.get("schema") != schema
            or metadata.get("label") != label or metadata.get("step") != step
            or metadata.get("checkpoint") != config[key]
            or metadata.get("dimensions") != DIMENSIONS
            or metadata.get("mapping") != "normalized_depth"
            or metadata.get("seed") != SEED or metadata.get("objective") != "pure_kl"):
        raise EvaluationPhaseError(f"{metadata_key} lineage changed")
    lineage = {
        1536: (576, 960, 1536, 960),
        2496: (1536, 960, 2496, 960),
    }
    if step in lineage and (
        tuple(
            metadata.get(key)
            for key in (
                "prior_updates", "added_updates", "cumulative_updates", "optimizer_steps"
            )
        )
        != lineage[step]
        or metadata.get("fresh_optimizer") is not True
        or metadata.get("optimizer_state_resumed") is not False
    ):
        raise EvaluationPhaseError("endpoint optimizer lineage changed")
    _false(metadata, metadata_key)
    return metadata


def validate_prerequisites(config: Mapping[str, Any]) -> dict[str, Any]:
    prospective = read_bound(config, "prospective_inputs")
    plan_approval = read_bound(config, "plan_approval")
    if (
        prospective.get("schema")
        != "qwen-granite-repeat-pass-prospective-inputs/v1"
        or prospective.get("evaluation", {}).get("candidates")
        != ["accepted_endpoint_01536", "repeat_pass_endpoint_02496"]
        or prospective.get("evaluation", {}).get("new_dev_rows") != 128
        or prospective.get("evaluation", {}).get("reused_train_fit_rows") != 128
        or prospective.get("resource_bounds_seconds", {}).get("combined_evaluation")
        != {"outer": TIMEOUT, "inner": INNER_TIMEOUT}
        or plan_approval.get("schema")
        != "qwen-granite-repeat-pass-plan-review/v1"
        or plan_approval.get("verdict") != "APPROVE_FIXED_REPEAT_PASS_PLAN"
        or plan_approval.get("approved") is not True
        or not same_content(plan_approval.get("plan"), config["plan"])
        or not same_content(
            plan_approval.get("prospective_inputs"), config["prospective_inputs"]
        )
    ):
        raise EvaluationPhaseError("prospective evaluation contract changed")
    _false(prospective, "prospective inputs")
    _false(plan_approval, "plan approval")

    dev_cases = read_bound(config, "fresh_dev_cases")
    dev_acceptance = read_bound(config, "fresh_dev_acceptance")
    dev = dev_cases.get("cases")
    dev_ids = dev_cases.get("case_ids")
    dev_donors = dev_cases.get("wrong_source_ids")
    if (
        dev_cases.get("schema")
        != "qwen-granite-repeat-pass-fresh-dev-preparation/v1"
        or not isinstance(dev, list)
        or not isinstance(dev_ids, list)
        or len(dev) != 64
        or dev_ids != [row.get("id") for row in dev]
        or dev_cases.get("case_ids_sha256") != canonical(dev_ids)
        or len(set(dev_ids)) != 64
        or len({row.get("article_sha256") for row in dev}) != 64
        or not isinstance(dev_donors, dict)
        or set(dev_donors) != set(dev_ids)
        or dev_acceptance.get("schema")
        != "qwen-granite-repeat-pass-fresh-dev-independent-acceptance/v1"
        or dev_acceptance.get("verdict") != "ACCEPT_FROZEN_FRESH_DEV_COHORT"
        or dev_acceptance.get("approved") is not True
        or dev_acceptance.get("cases") != 64
        or dev_acceptance.get("ordered_case_ids_sha256") != canonical(dev_ids)
        or dev_acceptance.get("final_dev_frozen") is not True
        or not same_content(dev_acceptance.get("candidate"), config["fresh_dev_cases"])
    ):
        raise EvaluationPhaseError("accepted new DEV64 changed")
    _false(dev_cases, "fresh DEV")
    _false(dev_acceptance, "fresh DEV acceptance")

    capture_result, capture_physical = validate_acceptance(
        config,
        "dev_capture",
        "qwen-granite-repeat-pass-source-capture",
        "ACCEPT_VALID_REPEAT_PASS_SOURCE_CAPTURE_PHASE",
        "PASS_REPEAT_PASS_SOURCE_CAPTURE_PHYSICAL_CLOSURE",
    )
    dev_manifest = read_bound(config, "dev_source_manifest")
    dev_records = dev_manifest.get("records")
    if not isinstance(dev_records, list):
        raise EvaluationPhaseError("accepted DEV source capture changed")
    if (
        capture_result.get("total_cases") != 64
        or capture_result.get("training_cases") != 0
        or capture_result.get("dev_cases") != 64
        or capture_result.get("source_only") is not True
        or not same_content(capture_result.get("combined_manifest"), config["dev_source_manifest"])
        or capture_physical.get("new_tensor_files_rehashed") != 64
        or capture_physical.get("new_tensor_bindings")
        != [row.get("file") for row in dev_records]
        or capture_physical.get("historical_files_rehashed") != 0
        or dev_manifest.get("schema")
        != "qwen-granite-repeat-pass-source-combined-manifest/v1"
        or [row.get("case_id") for row in dev_records] != dev_ids
    ):
        raise EvaluationPhaseError("accepted DEV source capture changed")
    for record in dev_records:
        if stat_identity(stat_check(record["file"])) != record.get("stat_identity"):
            raise EvaluationPhaseError("DEV source stat identity changed")

    repeat_result, repeat_physical = validate_acceptance(
        config,
        "repeat_training",
        "qwen-granite-repeat-pass-training",
        "ACCEPT_VALID_REPEAT_PASS_TRAINING_PHASE",
        "PASS_REPEAT_PASS_TRAINING_PHYSICAL_CLOSURE",
    )
    current_result, current_physical = validate_acceptance(
        config,
        "coverage_training",
        "qwen-granite-coverage-960-training",
        "ACCEPT_VALID_COVERAGE_960_TRAINING_PHASE",
        "PASS_COVERAGE_960_TRAINING_PHYSICAL_CLOSURE",
    )
    if (
        repeat_result.get("schema") != "qwen-granite-repeat-pass-training-result/v1"
        or repeat_result.get("updates") != 960
        or repeat_result.get("prior_updates") != 1536
        or repeat_result.get("cumulative_updates") != 2496
        or repeat_result.get("training_performed") is not True
        or repeat_result.get("evaluation_performed") is not False
        or repeat_physical.get("source_files_statted") != 960
        or repeat_physical.get("source_files_rehashed") != 0
        or repeat_physical.get("new_endpoint_files_rehashed") != 1
        or current_result.get("schema") != "qwen-granite-coverage-960-training-result/v1"
        or current_physical.get("new_endpoint_files_rehashed") != 1
    ):
        raise EvaluationPhaseError("accepted candidate training changed")

    train_selection = read_bound(config, "train_fit_selection")
    train_data_acceptance = read_bound(config, "train_fit_data_acceptance")
    train_acceptance = read_bound(config, "train_fit_acceptance")
    train_result = read_bound(config, "train_fit_result")
    train_physical = read_bound(config, "train_fit_physical_closure")
    train_manifest = read_bound(config, "train_fit_source_manifest")
    train = train_selection.get("cases")
    train_records = train_selection.get("records")
    source_records = train_manifest.get("records")
    if (
        train_selection.get("schema") != "qwen-granite-1536-train-fit-selection/v1"
        or not isinstance(train, list)
        or not isinstance(train_records, list)
        or len(train) != len(train_records) != 64
        or [row.get("id") for row in train]
        != [row.get("case_id") for row in train_records]
        or train_data_acceptance.get("schema")
        != "qwen-granite-1536-train-fit-data-independent-acceptance/v1"
        or train_data_acceptance.get("verdict") != "ACCEPT_FROZEN_TRAIN_FIT_COHORT"
        or train_acceptance.get("schema")
        != "qwen-granite-1536-train-fit-independent-acceptance/v1"
        or train_acceptance.get("verdict") != "ACCEPT_VALID_TRAIN_FIT_DIAGNOSTIC"
        or train_acceptance.get("approved") is not True
        or not same_content(train_acceptance.get("result"), config["train_fit_result"])
        or not same_content(
            train_acceptance.get("physical_closure"),
            config["train_fit_physical_closure"],
        )
        or train_result.get("schema") != "qwen-granite-1536-train-fit-result/v1"
        or not same_content(
            train_result.get("native_references"), config["train_native_references"]
        )
        or train_physical.get("schema")
        != "qwen-granite-1536-train-fit-physical-closure/v1"
        or train_physical.get("verdict") != "PASS_TRAIN_FIT_PHYSICAL_CLOSURE"
        or train_physical.get("contains_tensors") is not False
        or not same_content(train_physical.get("result"), config["train_fit_result"])
        or train_physical.get("source_files_statted") != 64
        or train_physical.get("historical_source_files_rehashed") != 0
        or train_physical.get("new_native_reference_files_rehashed") != 64
        or train_manifest.get("schema")
        != "qwen-granite-1536-train-fit-operative-source-manifest/v1"
        or not same_content(
            train_data_acceptance.get("selection"), config["train_fit_selection"]
        )
        or not same_content(
            train_data_acceptance.get("operative_source_manifest"),
            config["train_fit_source_manifest"],
        )
        or not isinstance(source_records, list)
        or [row.get("case_id") for row in source_records]
        != [row.get("id") for row in train]
        or len(train_physical.get("native_reference_stat_identities", [])) != 64
    ):
        raise EvaluationPhaseError("accepted TRAIN-fit64 changed")
    for label, value in (
        ("train selection", train_selection),
        ("train data acceptance", train_data_acceptance),
        ("train acceptance", train_acceptance),
        ("train result", train_result),
        ("train physical", train_physical),
        ("train source", train_manifest),
    ):
        _false(value, label)
    for record in source_records:
        if stat_identity(stat_check(record["file"])) != record.get("stat_identity"):
            raise EvaluationPhaseError("TRAIN source stat identity changed")

    metadata = {
        "accepted_endpoint_01536": validate_checkpoint_metadata(
            config,
            "accepted_endpoint_01536_checkpoint",
            "accepted_endpoint_01536_metadata",
            "qwen-granite-coverage-960-training-checkpoint/v1",
            "endpoint-01536",
            1536,
        ),
        "repeat_pass_endpoint_02496": validate_checkpoint_metadata(
            config,
            "repeat_pass_endpoint_02496_checkpoint",
            "repeat_pass_endpoint_02496_metadata",
            "qwen-granite-repeat-pass-training-checkpoint/v1",
            "endpoint-02496",
            2496,
        ),
        "seeded_untrained": validate_checkpoint_metadata(
            config,
            "seeded_untrained_checkpoint",
            "seeded_untrained_metadata",
            "qwen-granite-adapter-fit-checkpoint/v1",
            "seeded-untrained",
            0,
        ),
    }
    if (
        not same_content(current_result.get("endpoint"), config["accepted_endpoint_01536_metadata"])
        or current_physical.get("endpoint") != config["accepted_endpoint_01536_checkpoint"]
        or not same_content(repeat_result.get("endpoint"), config["repeat_pass_endpoint_02496_metadata"])
        or repeat_physical.get("endpoint") != config["repeat_pass_endpoint_02496_checkpoint"]
    ):
        raise EvaluationPhaseError("candidate endpoint binding changed")
    frozen = read_bound(config, "endpoint_frozen")
    if (
        frozen.get("schema") != "qwen-granite-repeat-pass-training-endpoint-frozen/v1"
        or frozen.get("updates") != 960
        or frozen.get("cumulative_updates") != 2496
        or frozen.get("evaluation_observed") is not False
        or not same_content(frozen.get("endpoint"), config["repeat_pass_endpoint_02496_metadata"])
    ):
        raise EvaluationPhaseError("repeat endpoint was not frozen")
    _false(frozen, "endpoint freeze")

    anchor = read_bound(config, "checkpoint_stat_identities")
    checkpoint_keys = (
        "accepted_endpoint_01536_checkpoint",
        "repeat_pass_endpoint_02496_checkpoint",
        "seeded_untrained_checkpoint",
    )
    anchored = anchor.get("files")
    if (
        anchor.get("schema")
        != "qwen-granite-repeat-pass-evaluation-checkpoint-stat-anchors/v1"
        or anchor.get("historical_files_hashed") != 0
        or not isinstance(anchored, list)
        or len(anchored) != 3
        or anchored
        != [
            current_physical.get("endpoint_stat"),
            repeat_physical.get("endpoint_stat"),
            repeat_physical.get("seeded_control_stat"),
        ]
        or [row.get("path") for row in anchored]
        != [config[key]["path"] for key in checkpoint_keys]
    ):
        raise EvaluationPhaseError("checkpoint stat anchors changed")
    checkpoint_stats = dict(zip(checkpoint_keys, anchored, strict=True))
    for key in checkpoint_keys:
        if checkpoint_stats[key] != stat_identity(stat_check(config[key])):
            raise EvaluationPhaseError("checkpoint stat identity changed")

    native_manifest = read_bound(config, "train_native_references")
    native_rows = native_manifest.get("records")
    native_stats = train_physical["native_reference_stat_identities"]
    if (
        not isinstance(native_rows, list)
        or len(native_rows) != 64
        or [row.get("case_id") for row in native_rows]
        != [row.get("id") for row in train]
        or [row.get("file", {}).get("path") for row in native_rows]
        != [row.get("path") for row in native_stats]
        or train_physical.get("native_reference_bindings")
        != [row.get("file") for row in native_rows]
    ):
        raise EvaluationPhaseError("historical TRAIN native references changed")

    model_manifest = read_bound(config, "accepted_target_model_manifest")
    if (
        not same_content(
            repeat_result.get("model_before"), config["accepted_target_model_manifest"]
        )
        or not same_content(
            current_result.get("model_before"), config["accepted_target_model_manifest"]
        )
    ):
        raise EvaluationPhaseError("accepted Granite model manifest changed")
    return {
        "scopes": {
            "dev": {
                "cases": dev,
                "source_by_id": {row["case_id"]: row for row in dev_records},
                "donor": {str(key): str(value) for key, value in dev_donors.items()},
                "selection": None,
            },
            "train": {
                "cases": train,
                "source_by_id": {row["case_id"]: row for row in source_records},
                "donor": {
                    row["case_id"]: row["wrong_source_case_id"]
                    for row in train_records
                },
                "selection": {row["case_id"]: row for row in train_records},
            },
        },
        "metadata": metadata,
        "accepted_model_manifest": model_manifest,
        "checkpoint_stats": checkpoint_stats,
        "train_native_manifest": native_manifest,
        "train_native_stats": native_stats,
    }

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
        config["fresh_dev_cases"], config["fresh_dev_acceptance"],
        config["dev_capture_acceptance"], config["dev_capture_result"],
        config["dev_capture_physical_closure"], config["dev_source_manifest"],
        config["repeat_training_acceptance"], config["repeat_training_result"],
        config["repeat_training_physical_closure"],
        config["coverage_training_acceptance"], config["coverage_training_result"],
        config["coverage_training_physical_closure"],
        config["train_fit_selection"], config["train_fit_data_acceptance"],
        config["train_fit_acceptance"], config["train_fit_result"],
        config["train_fit_physical_closure"], config["train_fit_source_manifest"],
        config["train_native_references"],
        config["accepted_endpoint_01536_metadata"],
        config["repeat_pass_endpoint_02496_metadata"],
        config["seeded_untrained_metadata"],
        config['endpoint_frozen'],
        config['accepted_target_model_manifest'],
        config['checkpoint_stat_identities'],
        config["comparator"],
        config["manifest"],
        config["plan"],
        config["prospective_inputs"],
        config["plan_approval"],
    ]:
        check(record)
    for name in (
        "accepted_endpoint_01536_checkpoint",
        "repeat_pass_endpoint_02496_checkpoint",
        "seeded_untrained_checkpoint",
    ):
        stat_check(config[name])
    if check(config["code"]["driver"]).resolve() != Path(__file__).resolve():
        raise EvaluationPhaseError("active driver is not bound")
    if (
        config.get("output_root")
        != "/home/ubuntu/model-mesh-20260926/qwen-granite-repeat-pass-v1/evaluation-resource-contract-v1/attempt-v1"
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
    expected = {
        "qwen-granite-repeat-pass-source-capture/v1",
        "qwen-granite-coverage-960-source-capture/v1",
    }
    source = payload.get("source")
    if (
        payload.get("schema") not in expected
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
        "accepted_endpoint_01536": (
            "accepted_endpoint_01536_checkpoint",
            "accepted_endpoint_01536_metadata",
        ),
        "repeat_pass_endpoint_02496": (
            "repeat_pass_endpoint_02496_checkpoint",
            "repeat_pass_endpoint_02496_metadata",
        ),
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
        "accepted_endpoint_01536": ("endpoint-01536", 1536),
        "repeat_pass_endpoint_02496": ("endpoint-02496", 2496),
        "seeded_untrained": ("seeded-untrained", 0),
    }[label]
    expected_schema = {
        "accepted_endpoint_01536": "qwen-granite-coverage-960-training-checkpoint/v1",
        "repeat_pass_endpoint_02496": "qwen-granite-repeat-pass-training-checkpoint/v1",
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
    expected_lineage = {
        "accepted_endpoint_01536": {
            "prior_updates": 576, "added_updates": 960,
            "cumulative_updates": 1536, "optimizer_steps": 960,
            "fresh_optimizer": True, "optimizer_state_resumed": False,
        },
        "repeat_pass_endpoint_02496": {
            "prior_updates": 1536, "added_updates": 960,
            "cumulative_updates": 2496, "optimizer_steps": 960,
            "fresh_optimizer": True, "optimizer_state_resumed": False,
        },
    }
    if label in expected_lineage and any(
        payload.get(k) != v for k, v in expected_lineage[label].items()
    ):
        raise EvaluationPhaseError("candidate checkpoint optimizer lineage changed")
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
    dev_cases = inputs["scopes"]["dev"]["cases"]
    for index, case in enumerate(dev_cases):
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
                        "schema": "qwen-granite-repeat-pass-native-reference/v1",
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
                resource_row(config, torch, f"native-reference-{index + 1}"),
            )
        finally:
            logits = cpu = None
            gc.collect()
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
    if written > config["tensor_budget"]["native_reference_bytes_maximum"]:
        raise EvaluationPhaseError("native reference bytes changed")
    manifest = {
        "schema": "qwen-granite-repeat-pass-native-reference-manifest/v1",
        "records": [
            {
                "case_id": case["id"],
                **{x: y for x, y in refs[case["id"]].items() if x != "logits"},
            }
            for case in dev_cases
        ],
        "files": 64,
        "bytes": written,
        **FLAGS,
    }
    manifest_binding = write(out / "references.json", manifest)
    freeze = write(
        out / "NATIVE-REFERENCES-FROZEN.json",
        {
            "schema": "qwen-granite-repeat-pass-native-references-frozen/v1",
            "manifest": manifest_binding,
            "cases": 64,
            "bytes": written,
            "candidate_evaluation_observed": False,
            **FLAGS,
        },
    )
    return {"rows": refs, "manifest": manifest_binding, "freeze": freeze}


def historical_native_references(
    inputs: Mapping[str, Any], torch: Any
) -> dict[str, Any]:
    refs: dict[str, Any] = {}
    records = inputs["train_native_manifest"]["records"]
    stats = inputs["train_native_stats"]
    for record, accepted_stat in zip(records, stats, strict=True):
        path = stat_check(record["file"])
        if stat_identity(path) != accepted_stat:
            raise EvaluationPhaseError("historical native reference identity changed")
        payload = torch.load(path, map_location="cpu", weights_only=True)
        logits = payload.get("logits")
        if (
            payload.get("case_id") != record.get("case_id")
            or getattr(logits, "ndim", None) != 3
            or list(logits.shape) != record.get("shape")
            or str(logits.dtype) != record.get("dtype")
            or not bool(torch.isfinite(logits).all())
            or canonical(payload.get("target_ids"))
            != record.get("target_ids_sha256")
        ):
            raise EvaluationPhaseError("historical native reference payload changed")
        refs[str(record["case_id"])] = {
            **dict(record),
            "logits": logits,
        }
    if set(refs) != {
        str(case["id"]) for case in inputs["scopes"]["train"]["cases"]
    }:
        raise EvaluationPhaseError("historical native reference cases changed")
    return refs


def normalized_row(
    raw: Mapping[str, Any],
    case: Mapping[str, Any],
    *,
    scope: str,
    selection: Mapping[str, Any] | None,
) -> dict[str, Any]:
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
        "bucket": case["prefix_bucket"],
        "parity": parity,
        "arms": arms,
        **(
            {
                "scope": "training_fit_diagnostic",
                "granite_prefix_quantile_stratum": case[
                    "granite_prefix_quantile_stratum"
                ],
                "selection": selection,
            }
            if scope == "train"
            else {}
        ),
        **FLAGS,
    }


def evaluate_candidate(
    scope: str,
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
    scope_inputs = inputs["scopes"][scope]
    rows = []
    path = out / f"{scope}-{label}-measurements.jsonl"
    started = time.perf_counter()
    before = mods["fit_probe"]._manifest(torch, roster, adapter)
    before_binding = write(out / f"{scope}-{label}-adapter-before.json", before)
    for index, case in enumerate(scope_inputs["cases"]):
        correct = wrong = None
        try:
            correct = load_source(scope_inputs["source_by_id"][case["id"]], torch)
            wrong_id = scope_inputs["donor"][case["id"]]
            wrong = load_source(scope_inputs["source_by_id"][wrong_id], torch)
            raw = mods["fit_probe"]._measure(
                runtime,
                case,
                {"cases": scope_inputs["cases"]},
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
            row = normalized_row(
                raw,
                case,
                scope=scope,
                selection=(
                    scope_inputs["selection"][case["id"]]
                    if scope_inputs["selection"] is not None
                    else None
                ),
            )
            append(path, row)
            rows.append(row)
            append(
                resources,
                resource_row(config, torch, f"case-{scope}-{label}-{index + 1}"),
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
    after_binding = write(out / f"{scope}-{label}-adapter-after.json", after)
    return {
        "scope": scope,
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
            "schema": "qwen-granite-repeat-pass-evaluation-run/v1",
            "pid": os.getpid(),
            "started_unix": time.time(),
            "config_sha256": claimed,
            "worker_id": "gh200",
        },
    )
    mods = load_helpers(config)
    admission = observe_resources(config, admission=True)
    if admission["free_disk_bytes"] < sum(config["tensor_budget"].values()):
        raise EvaluationPhaseError("native reference budget would consume the disk reserve")
    write(
        run / "admission.json",
        {"schema": "qwen-granite-repeat-pass-evaluation-admission/v1", **admission},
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
            "schema": "qwen-granite-repeat-pass-evaluation-runtime-controls/v1",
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
            "accepted_endpoint_01536_checkpoint",
            "repeat_pass_endpoint_02496_checkpoint",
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
        train_native = historical_native_references(inputs, torch)
        append(
            resources,
            resource_row(config, torch, "native-references-frozen"),
        )
        untrained = load_adapter(config, "seeded_untrained", mods, torch, roster)
        untrained_before = mods["fit_probe"]._manifest(torch, roster, untrained)
        untrained_before_binding = write(
            evaluation / "seeded-untrained-before.json", untrained_before
        )
        results = {"dev": {}, "train": {}}
        for label in LABELS:
            adapter = load_adapter(config, label, mods, torch, roster)
            append(
                resources,
                resource_row(config, torch, f"candidate-{label}-loaded"),
            )
            for scope, references in (
                ("dev", native["rows"]),
                ("train", train_native),
            ):
                results[scope][label] = evaluate_candidate(
                    scope,
                    label,
                    adapter,
                    untrained,
                    runtime,
                    config,
                    inputs,
                    references,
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
                "schema": "qwen-granite-repeat-pass-evaluation-checkpoint-identities/v1",
                "before": checkpoint_before,
                "after": checkpoint_after,
                "unchanged": True,
                **FLAGS,
            },
        )
        inventory = write(
            run / "tensor-inventory.json",
            {
                "schema": "qwen-granite-repeat-pass-evaluation-tensor-inventory/v1",
                "records": [
                    {"case_id": case["id"], "file": native["rows"][case["id"]]["file"]}
                    for case in inputs["scopes"]["dev"]["cases"]
                ],
                "files": 64,
                "bytes": sum(row["file"]["bytes"] for row in native["rows"].values()),
                **FLAGS,
            },
        )
        result = {
            "schema": RESULT_SCHEMA,
            "config_sha256": claimed,
            "native_references": {
                "dev": native["manifest"],
                "train": dict(config["train_native_references"]),
            },
            "native_references_frozen": native["freeze"],
            "tensor_inventory": inventory,
            "checkpoint_identities": checkpoint_identities,
            "seeded_untrained_before": untrained_before_binding,
            "seeded_untrained_after": untrained_after_binding,
            "seeded_untrained_frozen": True,
            "rows_by_scope": results,
            "frozen_cases": {
                scope: [dict(case) for case in inputs["scopes"][scope]["cases"]]
                for scope in ("dev", "train")
            },
            "resources": binding(resources),
            "model_before": binding(run / "model-before.json"),
            "model_after": binding(run / "model-after.json"),
            "cleanup": binding(run / "cleanup.json"),
            "strict_zero": cleanup["strict_zero"],
            "evaluation_rows": 256,
            "training_performed": False,
            "dev_evaluation_performed": True,
            "train_evaluation_performed": True,
            **FLAGS,
        }
        rb = write(run / "result.json", result)
        write(
            run / "WORK-COMPLETE.json",
            {
                "schema": "qwen-granite-repeat-pass-evaluation-work-complete/v1",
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
        "schema": "qwen-granite-repeat-pass-evaluation-cpu-validation/v1",
        "config_sha256": claimed,
        "cpu_validation_passed": True,
        "scope_cases_verified": {"dev": 64, "train": 64},
        "source_files_statted": 128,
        "historical_native_files_statted": 64,
        "tensor_values_loaded": 0,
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
                        "schema": "qwen-granite-repeat-pass-evaluation-failed/v1",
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
