"""Frozen fresh-DEV evaluation of normalized-depth and direct-map endpoints."""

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
import stat
import subprocess
import sys
import time
import traceback
from typing import Any, Mapping

CONFIG_SCHEMA = "qwen-granite-fresh-map-initialization-fresh-dev-evaluation-config/v1"
RESULT_SCHEMA = "qwen-granite-fresh-map-initialization-fresh-dev-evaluation-result/v1"
SEED = 2026100222
TIMEOUT = 600
INNER_TIMEOUT = 480
ACCEPTED_STAGE1_DRIVER_SHA256 = (
    "cc7dc7f287e1d937cb5969a01d8db4c41769ea4cd13b49e6cea8171f01a0b3a1"
)
DIMENSIONS = {
    "source_layers": 36,
    "source_width": 2048,
    "target_layers": 40,
    "target_width": 2048,
    "rank": 256,
    "residual_rank": 64,
}
SOURCE_IDENTITY = "Qwen/Qwen3-4B-Instruct-2507@cdbee75f17c01a7cc42f958dc650907174af0554"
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
CONTROL = "fresh_normalized_depth"
TREATMENT = "fresh_evaluated_direct_primary_monotone_2ff7d727"
LABELS = (f"{CONTROL}_endpoint_00960", f"{TREATMENT}_endpoint_00960")
DIRECT_MAP = [
    0,
    4,
    7,
    7,
    8,
    9,
    9,
    9,
    9,
    9,
    12,
    22,
    22,
    22,
    22,
    22,
    22,
    22,
    22,
    22,
    22,
    22,
    22,
    22,
    22,
    27,
    27,
    27,
    27,
    27,
    27,
    27,
    27,
    27,
    27,
    27,
    27,
    27,
    30,
    35,
]
DIRECT_MAP_SHA256 = "2ff7d727acc096f666afd5fcad4b956732b4eced9d6d04860ab9cc95894369b9"
NORMALIZED_MAP = [int(round(i * 35 / 39)) for i in range(40)]
NORMALIZED_MAP_SHA256 = (
    "b86162795edf2ca903da3fbcd42915b2d9349868b98d3a82e1a8e72a0e8a9da4"
)
MAPPINGS = {LABELS[0]: NORMALIZED_MAP, LABELS[1]: DIRECT_MAP}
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
    "exact_map_initializer",
)
HELPERS = set(HELPER_IMPORT_ORDER)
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
    "training_acceptance",
    "training_result",
    "training_physical_closure",
    f"{LABELS[0]}_checkpoint",
    f"{LABELS[0]}_metadata",
    f"{LABELS[1]}_checkpoint",
    f"{LABELS[1]}_metadata",
    "accepted_target_model_manifest",
    "checkpoint_stat_identities",
    "comparator",
    "manifest",
    "proposal",
    "proposal_review",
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


_RAW_SNAPSHOTS: dict[Path, bytes] = {}


def _read_regular(path: Path) -> bytes:
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode):
            raise EvaluationPhaseError("regular file required")
        with os.fdopen(descriptor, "rb", closefd=False) as stream:
            raw = stream.read()
        after = os.fstat(descriptor)
        current = path.lstat()

        def identity(value: os.stat_result) -> tuple[int, int, int, int]:
            return (value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns)

        if identity(before) != identity(after) or identity(after) != identity(current):
            raise EvaluationPhaseError("file changed during read")
        return raw
    finally:
        os.close(descriptor)


def bound_bytes(value: Any) -> tuple[Path, bytes]:
    if not isinstance(value, Mapping) or set(value) != {"path", "bytes", "sha256"}:
        raise EvaluationPhaseError("file binding fields changed")
    path = Path(str(value["path"]))
    if not path.is_absolute():
        raise EvaluationPhaseError("bound path is not absolute")
    if path not in _RAW_SNAPSHOTS:
        _RAW_SNAPSHOTS[path] = _read_regular(path)
    raw = _RAW_SNAPSHOTS[path]
    if len(raw) != value["bytes"] or hashlib.sha256(raw).hexdigest() != value["sha256"]:
        raise EvaluationPhaseError(f"bound input changed: {path}")
    return path, raw


def check(value: Any) -> Path:
    return bound_bytes(value)[0]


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
        "mode": s.st_mode,
    }


def torch_load_statted(
    value: Any, expected_identity: Mapping[str, Any], torch: Any
) -> Any:
    path = stat_check(value)
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        before = os.fstat(descriptor)
        observed = {
            "path": str(path),
            "bytes": before.st_size,
            "device": before.st_dev,
            "inode": before.st_ino,
            "mtime_ns": before.st_mtime_ns,
            "mode": before.st_mode,
        }
        if observed != expected_identity or not stat.S_ISREG(before.st_mode):
            raise EvaluationPhaseError("tensor stat identity changed before load")
        with os.fdopen(descriptor, "rb", closefd=False) as stream:
            payload = torch.load(stream, map_location="cpu", weights_only=True)
        after = os.fstat(descriptor)
        current = path.lstat()

        def identity(item: os.stat_result) -> tuple[int, int, int, int, int]:
            return (
                item.st_dev,
                item.st_ino,
                item.st_size,
                item.st_mtime_ns,
                item.st_mode,
            )

        if identity(before) != identity(after) or identity(after) != identity(current):
            raise EvaluationPhaseError("tensor changed during load")
        return payload
    finally:
        os.close(descriptor)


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


def load_module(name: str, path: Path, raw: bytes) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise EvaluationPhaseError(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    exec(compile(raw, str(path), "exec"), module.__dict__)
    return module


def load_helpers(config: Mapping[str, Any]) -> dict[str, Any]:
    snapshots = {
        name: bound_bytes(config["helpers"][name]) for name in HELPER_IMPORT_ORDER
    }
    paths = {name: value[0] for name, value in snapshots.items()}
    for parent in reversed(list(dict.fromkeys(str(p.parent) for p in paths.values()))):
        if parent not in sys.path:
            sys.path.insert(0, parent)
    modules = {}
    for name in HELPER_IMPORT_ORDER:
        modules[name] = load_module(name, paths[name], snapshots[name][1])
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
    required_host = cuda["minimum_host_available_bytes"]
    if admission:
        required_host += config["tensor_budget"]["native_reference_cpu_bytes_maximum"]
    if (
        host["available_bytes"] < required_host
        or host["process_rss_bytes"] > cuda["process_rss_ceiling_bytes"]
    ):
        raise EvaluationPhaseError("host capacity gate failed")
    own = sum(row["used_bytes"] for row in processes if row["pid"] == os.getpid())
    if own > cuda["process_ceiling_bytes"]:
        raise EvaluationPhaseError("own GPU ceiling exceeded")
    free_disk = shutil.disk_usage(Path(str(config["output_root"])).parent).free
    if free_disk < cuda["disk_reserve_bytes"]:
        raise EvaluationPhaseError("evaluation disk reserve unavailable")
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
        **resource_snapshot(config, admission=False),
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
        raise EvaluationPhaseError("resource ceiling crossed")
    return row


def _false(record: Mapping[str, Any], label: str) -> None:
    for key, value in FLAGS.items():
        if record.get(key) is not value:
            raise EvaluationPhaseError(f"{label} {key} changed")


def same_content(left: Any, right: Mapping[str, Any]) -> bool:
    return (
        isinstance(left, Mapping)
        and left.get("bytes") == right.get("bytes")
        and left.get("sha256") == right.get("sha256")
    )


def read_bound(config: Mapping[str, Any], name: str) -> dict[str, Any]:
    _, raw = bound_bytes(config[name])
    value = json.loads(raw)
    if not isinstance(value, dict):
        raise EvaluationPhaseError(f"{name} metadata is not an object")
    return value


def validate_acceptance(
    config: Mapping[str, Any], prefix: str, schema_prefix: str, verdict: str
) -> tuple[dict[str, Any], dict[str, Any]]:
    accepted = read_bound(config, prefix + "_acceptance")
    result = read_bound(config, prefix + "_result")
    physical = read_bound(config, prefix + "_physical_closure")
    if (
        accepted.get("schema") != schema_prefix + "-independent-acceptance/v1"
        or accepted.get("verdict") != verdict
        or accepted.get("approved") is not True
        or accepted.get("config_sha256") != result.get("config_sha256")
        or not same_content(accepted.get("result"), config[prefix + "_result"])
        or not same_content(
            accepted.get("physical_closure"), config[prefix + "_physical_closure"]
        )
        or physical.get("schema") != schema_prefix + "-physical-closure/v1"
        or physical.get("config", {}).get("sha256") != result.get("config_sha256")
        or not same_content(physical.get("result"), config[prefix + "_result"])
        or (
            physical.get("strict_zero_cleanup") is not True
            and physical.get("strict_zero_cleanups") not in (1, 2)
        )
        or physical.get("contains_tensors") is not False
    ):
        raise EvaluationPhaseError(f"{prefix} lacks accepted physical closure")
    for value in (accepted, result, physical):
        _false(value, prefix)
    return result, physical


def validate_prerequisites(config: Mapping[str, Any]) -> dict[str, Any]:
    bound_bytes(config["proposal"])
    proposal_review = read_bound(config, "proposal_review")
    if (
        set(proposal_review)
        != {
            "schema",
            "verdict",
            "approved",
            "proposal",
            "reviewed_by",
            "recorded_by",
            "reviewed_at_utc",
            "closed_review_findings",
            "superseded_draft_preserved",
            "implementation_required_before_dispatch",
            "payload_created",
            "gpu_launched",
            "quality_certified",
        }
        or proposal_review.get("schema")
        != "fresh-map-initialization-proposal-independent-review/v1"
        or proposal_review.get("verdict") != "APPROVE_BOUNDED_PROSPECTIVE_PROPOSAL"
        or proposal_review.get("approved") is not True
        or not same_content(proposal_review.get("proposal"), config["proposal"])
        or proposal_review.get("implementation_required_before_dispatch") is not True
        or proposal_review.get("payload_created") is not False
        or proposal_review.get("gpu_launched") is not False
        or proposal_review.get("quality_certified") is not False
    ):
        raise EvaluationPhaseError("approved fresh-map proposal changed")

    data = read_bound(config, "data")
    accepted_data = read_bound(config, "data_acceptance")
    dev = data.get("validation_cases")
    ids = data.get("validation_ids")
    if (
        data.get("schema") != "qwen-granite-fresh-map-initialization-cases/v1"
        or accepted_data.get("schema")
        != "qwen-granite-fresh-map-initialization-cohort-independent-acceptance/v1"
        or accepted_data.get("verdict") != "ACCEPT_FROZEN_OUTCOME_BLIND_DEV64"
        or accepted_data.get("approved") is not True
        or not same_content(accepted_data.get("cohort"), config["data"])
        or accepted_data.get("cases") != 64
        or accepted_data.get("fresh_dev") is not True
        or accepted_data.get("frozen_before_screen_results") is not True
        or not isinstance(dev, list)
        or len(dev) != 64
        or not isinstance(ids, list)
        or [row.get("id") for row in dev] != ids
        or data.get("validation_order_sha256") != canonical(ids)
        or len(set(ids)) != 64
        or len({row.get("article_sha256") for row in dev}) != 64
    ):
        raise EvaluationPhaseError("frozen fresh DEV64 inventory changed")
    _false(data, "data")
    _false(accepted_data, "data acceptance")

    manifest = read_bound(config, "source_manifest")
    rows = manifest.get("records")
    if (
        manifest.get("schema")
        != "qwen-granite-fresh-map-initialization-source-combined-manifest/v1"
        or not isinstance(rows, list)
        or len(rows) != 64
        or [row.get("case_id") for row in rows] != ids
        or manifest.get("total_cases") != 64
        or manifest.get("source_only") is not True
        or manifest.get("historical_files_rehashed") != 0
        or manifest.get("new_file_hashes_computed_once") != 64
    ):
        raise EvaluationPhaseError("fresh DEV64 source manifest changed")
    _false(manifest, "source manifest")
    donors, evidence = data.get("wrong_source_ids"), data.get("wrong_source_evidence")
    indexed = {row["id"]: row for row in dev}
    if (
        not isinstance(donors, dict)
        or set(donors) != set(ids)
        or not isinstance(evidence, list)
        or len(evidence) != 64
    ):
        raise EvaluationPhaseError("wrong-source plan changed")
    for case_id, row in zip(ids, evidence, strict=True):
        donor = donors[case_id]
        if (
            row.get("case_id") != case_id
            or row.get("donor_case_id") != donor
            or donor == case_id
            or indexed[donor]["prefix_bucket"] != indexed[case_id]["prefix_bucket"]
            or indexed[donor]["article_sha256"] == indexed[case_id]["article_sha256"]
        ):
            raise EvaluationPhaseError("wrong-source evidence changed")

    capture_acceptance = read_bound(config, "capture_acceptance")
    capture_result = read_bound(config, "capture_result")
    capture_physical = read_bound(config, "capture_physical_closure")
    physical_source_stats = capture_physical.get("new_tensor_stat_identities")
    producer_stat_keys = {"path", "bytes", "device", "inode", "mtime_ns"}
    physical_stat_keys = producer_stat_keys | {"mode"}
    if (
        capture_acceptance.get("schema")
        != "qwen-granite-fresh-map-initialization-fresh-dev-source-capture-independent-acceptance/v1"
        or capture_acceptance.get("verdict") != "ACCEPT_VALID_FRESH_DEV_SOURCE_CAPTURE"
        or capture_acceptance.get("approved") is not True
        or not same_content(capture_acceptance.get("result"), config["capture_result"])
        or not same_content(
            capture_acceptance.get("physical_closure"),
            config["capture_physical_closure"],
        )
        or capture_result.get("schema")
        != "qwen-granite-fresh-map-initialization-source-capture-result/v1"
        or capture_result.get("total_cases") != 64
        or capture_result.get("dev_cases") != 64
        or capture_result.get("new_cases") != 64
        or capture_result.get("reused_cases") != 0
        or capture_result.get("source_only") is not True
        or capture_result.get("recipient_forward_performed") is not False
        or capture_result.get("target_model_loaded") is not False
        or capture_result.get("dev_continuation_or_target_forward_performed")
        is not False
        or not same_content(
            capture_result.get("combined_manifest"), config["source_manifest"]
        )
        or capture_physical.get("schema")
        != "qwen-granite-fresh-map-initialization-source-capture-physical-closure/v1"
        or capture_physical.get("verdict")
        != "PASS_FRESH_MAP_INITIALIZATION_SOURCE_CAPTURE_PHYSICAL_CLOSURE"
        or capture_physical.get("new_tensor_files_rehashed") != 64
        or capture_physical.get("historical_files_rehashed") != 0
        or not isinstance(physical_source_stats, list)
        or len(physical_source_stats) != 64
        or any(
            not isinstance(observed, Mapping)
            or set(observed) != physical_stat_keys
            or not stat.S_ISREG(observed.get("mode", 0))
            or {key: observed[key] for key in producer_stat_keys}
            != row.get("stat_identity")
            for row, observed in zip(rows, physical_source_stats, strict=True)
        )
    ):
        raise EvaluationPhaseError("accepted fresh DEV64 source capture changed")
    for name, record in (
        ("capture acceptance", capture_acceptance),
        ("capture result", capture_result),
        ("capture physical", capture_physical),
    ):
        _false(record, name)
    source_by_id = {
        row["case_id"]: {**row, "stat_identity": physical_stat}
        for row, physical_stat in zip(rows, physical_source_stats, strict=True)
    }

    training_acceptance = read_bound(config, "training_acceptance")
    training = read_bound(config, "training_result")
    training_physical = read_bound(config, "training_physical_closure")
    if (
        training_acceptance.get("schema")
        != "qwen-granite-fresh-map-initialization-paired-training-independent-acceptance/v1"
        or training_acceptance.get("verdict")
        != "ACCEPT_VALID_FRESH_MAP_INITIALIZATION_PAIRED_TRAINING"
        or training_acceptance.get("approved") is not True
        or not same_content(
            training_acceptance.get("result"), config["training_result"]
        )
        or not same_content(
            training_acceptance.get("physical_closure"),
            config["training_physical_closure"],
        )
        or training.get("schema")
        != "qwen-granite-fresh-map-initialization-paired-training-result/v1"
        or training.get("arms") != [CONTROL, TREATMENT]
        or training.get("updates_per_arm") != 960
        or training.get("total_updates") != 1920
        or training.get("endpoints_written") != 2
        or training.get("new_endpoint_hashes") != 2
        or training.get("historical_tensor_files_hashed") != 0
        or training.get("teacher_use_cache") is not False
        or training.get("native_prefix_content_used") is not False
        or training.get("cache_mse_computed") is not False
        or training.get("strict_zero_initialization_cleanup") is not True
        or training.get("strict_zero_arm_cleanups") != 2
        or training_physical.get("verdict")
        != "PASS_FRESH_MAP_INITIALIZATION_PAIRED_TRAINING_PHYSICAL_CLOSURE"
        or training_physical.get("new_endpoint_files_hashed_by_collector") != 0
        or training_physical.get("new_endpoint_files_statted") != 2
        or training_physical.get("historical_tensor_files_hashed") != 0
    ):
        raise EvaluationPhaseError("accepted fresh paired training changed")
    for name, record in (
        ("training acceptance", training_acceptance),
        ("training result", training),
        ("training physical", training_physical),
    ):
        _false(record, name)

    metadata: dict[str, Any] = {}
    endpoints = training.get("arm_results")
    physical_endpoints = training_physical.get("endpoint_stat_identities")
    if not isinstance(endpoints, Mapping) or not isinstance(physical_endpoints, list):
        raise EvaluationPhaseError("accepted endpoint inventory changed")
    for label, arm in zip(LABELS, (CONTROL, TREATMENT), strict=True):
        checkpoint_key, metadata_key = f"{label}_checkpoint", f"{label}_metadata"
        row = read_bound(config, metadata_key)
        if (
            row.get("schema")
            != "qwen-granite-fresh-map-initialization-training-endpoint/v1"
            or row.get("label") != label
            or row.get("arm") != arm
            or row.get("step") != 960
            or row.get("checkpoint") != config[checkpoint_key]
            or row.get("new_endpoint_hashes") != 1
            or row.get("historical_tensor_files_hashed") != 0
            or not same_content(
                endpoints[arm].get("endpoint", {}).get("metadata"), config[metadata_key]
            )
            or endpoints[arm].get("endpoint", {}).get("checkpoint")
            != config[checkpoint_key]
        ):
            raise EvaluationPhaseError(f"accepted {label} binding changed")
        _false(row, metadata_key)
        metadata[label] = row

    anchor = read_bound(config, "checkpoint_stat_identities")
    keys = tuple(f"{label}_checkpoint" for label in LABELS)
    anchored = anchor.get("files")
    if (
        anchor.get("schema")
        != "qwen-granite-fresh-map-initialization-fresh-dev-evaluation-checkpoint-stat-anchors/v1"
        or anchor.get("training_physical_closure_sha256")
        != config["training_physical_closure"]["sha256"]
        or anchor.get("historical_files_hashed") != 0
        or not isinstance(anchored, list)
        or len(anchored) != 2
        or anchored != physical_endpoints
        or [row.get("path") for row in anchored]
        != [config[key]["path"] for key in keys]
    ):
        raise EvaluationPhaseError("checkpoint stat anchors changed")
    _false(anchor, "checkpoint stat anchors")
    checkpoint_stats = dict(zip(keys, anchored, strict=True))
    for key in keys:
        if checkpoint_stats[key] != stat_identity(stat_check(config[key])):
            raise EvaluationPhaseError("checkpoint stat identity changed")

    model_manifest = read_bound(config, "accepted_target_model_manifest")
    for arm in (CONTROL, TREATMENT):
        if training["arm_results"][arm].get("model_before") != model_manifest:
            raise EvaluationPhaseError("accepted Granite model manifest changed")
    return {
        "data": data,
        "dev": dev,
        "source_by_id": source_by_id,
        "donor": donors,
        "metadata": metadata,
        "accepted_model_manifest": model_manifest,
        "checkpoint_stats": checkpoint_stats,
    }


def validate_config(
    config: Mapping[str, Any],
    path: Path,
    claimed: str,
    *,
    observed_sha: str | None = None,
) -> dict[str, Any]:
    if observed_sha is None:
        observed_sha = hashlib.sha256(_read_regular(path)).hexdigest()
    if (
        set(config) != TOP_KEYS
        or config.get("schema") != CONFIG_SCHEMA
        or observed_sha != claimed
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
        "driver",
        "launcher",
        "collector",
    }:
        raise EvaluationPhaseError("helper/code inventory changed")
    for record in [
        *config["helpers"].values(),
        *config["code"].values(),
        config["data"],
        config["data_acceptance"],
        config["capture_acceptance"],
        config["capture_result"],
        config["capture_physical_closure"],
        config["source_manifest"],
        config["training_acceptance"],
        config["training_result"],
        config["training_physical_closure"],
        config[f"{LABELS[0]}_metadata"],
        config[f"{LABELS[1]}_metadata"],
        config["accepted_target_model_manifest"],
        config["checkpoint_stat_identities"],
        config["comparator"],
        config["manifest"],
        config["proposal"],
        config["proposal_review"],
    ]:
        check(record)
    for name in (
        f"{LABELS[0]}_checkpoint",
        f"{LABELS[1]}_checkpoint",
    ):
        stat_check(config[name])
    if check(config["code"]["driver"]).resolve() != Path(__file__).resolve():
        raise EvaluationPhaseError("active driver is not bound")
    if (
        config.get("output_root")
        != "/home/ubuntu/model-mesh-20260926/qwen-granite-fresh-map-initialization-v1/fresh-dev-evaluation-manifest-repair-v1/attempt-v1"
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
        "native_reference_cpu_bytes_maximum": 1 << 30,
        "disk_reserve_bytes": 30 << 30,
    }:
        raise EvaluationPhaseError("tensor budget changed")
    return validate_prerequisites(config)


def load_source(record: Mapping[str, Any], torch: Any) -> Mapping[str, Any]:
    payload = torch_load_statted(record["file"], record["stat_identity"], torch)
    expected = "qwen-granite-fresh-map-initialization-source-capture/v1"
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


def _stage1_tensor_digest(value: Any, torch: Any) -> str:
    """Reproduce the accepted Stage1 state-manifest tensor digest exactly."""
    tensor = value.detach().contiguous().cpu()
    header = json.dumps(
        {"shape": list(tensor.shape), "dtype": str(tensor.dtype)},
        sort_keys=True,
        separators=(",", ":"),
    ).encode()
    return hashlib.sha256(
        header + b"\0" + tensor.view(torch.uint8).numpy().tobytes()
    ).hexdigest()


def stage1_state_manifest(adapter: Any, torch: Any) -> dict[str, Any]:
    """Reproduce the accepted Stage1 manifest used by J checkpoint production."""
    rows = []
    for name, value in adapter.state_dict().items():
        rows.append(
            {
                "name": name,
                "shape": list(value.shape),
                "dtype": str(value.dtype),
                "sha256": _stage1_tensor_digest(value, torch),
            }
        )
    return {"rows": rows, "sha256": canonical(rows)}


def load_adapter(
    config: Mapping[str, Any],
    label: str,
    mods: Mapping[str, Any],
    torch: Any,
    roster: Any,
) -> Any:
    if label not in LABELS:
        raise EvaluationPhaseError("unknown fresh endpoint")
    key = f"{label}_checkpoint"
    metadata_key = f"{label}_metadata"
    anchors = read_bound(config, "checkpoint_stat_identities")
    expected_stats = dict(
        zip((f"{item}_checkpoint" for item in LABELS), anchors["files"], strict=True)
    )
    payload = torch_load_statted(config[key], expected_stats[key], torch)
    arm = CONTROL if label == LABELS[0] else TREATMENT
    mapping = MAPPINGS[label]
    mapping_sha256 = NORMALIZED_MAP_SHA256 if label == LABELS[0] else DIRECT_MAP_SHA256
    if (
        payload.get("schema")
        != "qwen-granite-fresh-map-initialization-training-checkpoint/v1"
        or payload.get("label") != label
        or payload.get("arm") != arm
        or payload.get("mapping_sha256") != mapping_sha256
        or payload.get("step") != 960
        or payload.get("optimizer_steps") != 960
        or payload.get("fresh_optimizer") is not True
        or not isinstance(payload.get("state_dict"), Mapping)
        or not isinstance(payload.get("adapter_manifest"), Mapping)
        or not isinstance(payload.get("initialization_manifest"), Mapping)
    ):
        raise EvaluationPhaseError(f"{label} checkpoint payload changed")
    base_class = mods["mesh_adapter"].PositionAwareAdapter
    adapter_class = mods["exact_map_initializer"].exact_mapped_adapter_class(
        base_class, arm=arm, route=mapping, torch=torch
    )
    adapter = adapter_class(**DIMENSIONS).to(device="cpu", dtype=torch.float32)
    adapter.load_state_dict(payload["state_dict"], strict=True)
    if adapter.selected.detach().cpu().tolist() != mapping:
        raise EvaluationPhaseError(f"{label} selected-layer map changed")
    adapter.to("cuda:0", dtype=torch.float32).eval().requires_grad_(False)
    metadata = read_bound(config, metadata_key)
    observed_manifest = stage1_state_manifest(adapter, torch)
    if (
        metadata.get("schema")
        != "qwen-granite-fresh-map-initialization-training-endpoint/v1"
        or metadata.get("label") != label
        or metadata.get("arm") != arm
        or metadata.get("step") != 960
        or metadata.get("checkpoint") != config[key]
        or metadata.get("checkpoint_stat_identity") != expected_stats[key]
        or metadata.get("adapter_manifest") != payload["adapter_manifest"]
        or payload["adapter_manifest"] != observed_manifest
        or metadata.get("initialization_manifest") != payload["initialization_manifest"]
        or metadata.get("new_endpoint_hashes") != 1
        or metadata.get("historical_tensor_files_hashed") != 0
    ):
        raise EvaluationPhaseError(f"{label} endpoint metadata changed")
    _false(metadata, metadata_key)
    return adapter


def _floating_state_digest(adapter: Any, torch: Any) -> str:
    rows = []
    for name, value in sorted(adapter.state_dict().items()):
        if value.is_floating_point():
            cpu = value.detach().contiguous().cpu()
            rows.append(
                {
                    "name": name,
                    "shape": list(cpu.shape),
                    "dtype": str(cpu.dtype),
                    "sha256": hashlib.sha256(
                        cpu.view(torch.uint8).numpy().tobytes()
                    ).hexdigest(),
                }
            )
    return canonical(rows)


def _native_content_digest(cpu: Any, torch: Any) -> str:
    header = json.dumps(
        {"shape": list(cpu.shape), "dtype": str(cpu.dtype)},
        sort_keys=True,
        separators=(",", ":"),
    ).encode()
    return hashlib.sha256(
        header + b"\0" + cpu.view(torch.uint8).numpy().tobytes()
    ).hexdigest()


def construct_seeded_route_control(
    label: str,
    mods: Mapping[str, Any],
    torch: Any,
    roster: Any,
) -> Any:
    """Construct one checkpoint-free seeded control at the fixed RNG boundary."""
    if label not in LABELS:
        raise EvaluationPhaseError("unknown seeded-control route")
    arm = CONTROL if label == LABELS[0] else TREATMENT
    mapping = MAPPINGS[label]
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    base_class = mods["mesh_adapter"].PositionAwareAdapter
    adapter_class = mods["exact_map_initializer"].exact_mapped_adapter_class(
        base_class, arm=arm, route=mapping, torch=torch
    )
    adapter = adapter_class(**DIMENSIONS).to(device="cpu", dtype=torch.float32)
    if adapter.selected.detach().cpu().tolist() != mapping:
        raise EvaluationPhaseError("seeded-control exact route changed")
    adapter._evaluation_mapping = list(mapping)
    adapter._evaluation_floating_digest = _floating_state_digest(adapter, torch)
    adapter.to("cuda:0", dtype=torch.float32).eval().requires_grad_(False)
    if any(parameter.requires_grad for parameter in adapter.parameters()):
        raise EvaluationPhaseError("seeded control is trainable")
    adapter._evaluation_manifest = mods["fit_probe"]._manifest(torch, roster, adapter)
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
    """Build and freeze the exact 64-reference CPU bank without tensor files."""
    refs: dict[str, Any] = {}
    resident_bytes = 0
    records = []
    for index, case in enumerate(inputs["dev"]):
        logits = cpu = None
        try:
            rendered = mods["fit_probe"]._render(runtime, case, mods["mesh_rendering"])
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
            cpu = logits.detach().to(device="cpu", dtype=torch.float32).contiguous()
            if (
                list(cpu.shape) != [1, 64, 49159]
                or int(runtime.model.config.vocab_size) != 49159
                or not bool(torch.isfinite(cpu).all())
                or len(rendered["target_ids"]) != 64
            ):
                raise EvaluationPhaseError("native reference logits changed")
            tensor_bytes = int(cpu.numel() * cpu.element_size())
            resident_bytes += tensor_bytes
            if (
                resident_bytes
                > config["tensor_budget"]["native_reference_cpu_bytes_maximum"]
            ):
                raise EvaluationPhaseError("native reference CPU bank exceeded its cap")
            digest = _native_content_digest(cpu, torch)
            row = {
                "case_id": case["id"],
                "article_sha256": case["article_sha256"],
                "target_ids_sha256": canonical(rendered["target_ids"]),
                "shape": [1, 64, 49159],
                "dtype": "torch.float32",
                "resident_bytes": tensor_bytes,
                "in_memory_content_sha256": digest,
                "trace": list(runtime.trace),
                "execution_proof": proof,
            }
            memory_reference = {
                "storage": "cpu_memory",
                "case_id": case["id"],
                "bytes": tensor_bytes,
                "content_sha256": digest,
            }
            row["memory_reference"] = memory_reference
            refs[case["id"]] = {**row, "file": memory_reference, "logits": cpu}
            records.append(row)
            append(
                resources, resource_row(config, torch, f"native-reference-{index + 1}")
            )
        finally:
            logits = None
            gc.collect()
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
    expected_bytes = 64 * 64 * 49159 * 4
    if resident_bytes != expected_bytes or len(refs) != 64:
        raise EvaluationPhaseError("native reference CPU residency changed")
    manifest = write(
        out / "references.json",
        {
            "schema": "qwen-granite-fresh-map-initialization-fresh-dev-native-reference-manifest/v1",
            "records": records,
            "cases": 64,
            "resident_cpu_tensor_bytes": resident_bytes,
            "resident_cpu_tensor_bytes_maximum": 1 << 30,
            "tensor_files": 0,
            "persisted_tensor_bytes": 0,
            "tensor_file_hashes": 0,
            **FLAGS,
        },
    )
    freeze = write(
        out / "NATIVE-REFERENCES-FROZEN.json",
        {
            "schema": "qwen-granite-fresh-map-initialization-fresh-dev-native-references-frozen/v1",
            "manifest": manifest,
            "cases": 64,
            "resident_cpu_tensor_bytes": resident_bytes,
            "tensor_files": 0,
            "persisted_tensor_bytes": 0,
            "tensor_file_hashes": 0,
            "candidate_evaluation_observed": False,
            **FLAGS,
        },
    )
    return {
        "rows": refs,
        "manifest": manifest,
        "freeze": freeze,
        "resident_bytes": resident_bytes,
    }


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
                resource_row(config, torch, f"case-{label}-{index + 1}"),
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
    result = {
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
    return result


def execute(config_path: Path, claimed: str, output: Path) -> dict[str, Any]:
    _RAW_SNAPSHOTS.clear()
    config_raw = _read_regular(config_path)
    if hashlib.sha256(config_raw).hexdigest() != claimed:
        raise EvaluationPhaseError("config SHA changed")
    config = json.loads(config_raw)
    inputs = validate_config(config, config_path, claimed, observed_sha=claimed)
    prepare_output(output)
    run = output
    write(
        run / "RUN.json",
        {
            "schema": "qwen-granite-fresh-map-initialization-fresh-dev-evaluation-run/v1",
            "pid": os.getpid(),
            "started_unix": time.time(),
            "config_sha256": claimed,
            "worker_id": "gh200",
        },
    )
    mods = load_helpers(config)
    admission = resource_snapshot(config, admission=True)
    if admission["free_disk_bytes"] < config["tensor_budget"]["disk_reserve_bytes"]:
        raise EvaluationPhaseError(
            "native reference budget would consume the disk reserve"
        )
    write(
        run / "admission.json",
        {
            "schema": "qwen-granite-fresh-map-initialization-fresh-dev-evaluation-admission/v1",
            **admission,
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
            "schema": "qwen-granite-fresh-map-initialization-fresh-dev-evaluation-runtime-controls/v1",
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
            f"{LABELS[0]}_checkpoint",
            f"{LABELS[1]}_checkpoint",
        )
    }
    if checkpoint_before != inputs["checkpoint_stats"]:
        raise EvaluationPhaseError("accepted checkpoint stat anchors changed")
    try:
        roster = mods["roster_runtime"]
        manifest = read_bound(config, "manifest")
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
            resource_row(config, torch, "native-references-frozen"),
        )
        results = {}
        seeded_controls = {}
        seeded_floating_digest = None
        for label in LABELS:
            adapter = load_adapter(config, label, mods, torch, roster)
            untrained = construct_seeded_route_control(label, mods, torch, roster)
            if seeded_floating_digest is None:
                seeded_floating_digest = untrained._evaluation_floating_digest
            elif untrained._evaluation_floating_digest != seeded_floating_digest:
                raise EvaluationPhaseError("seeded controls do not share FLOAT state")
            untrained_before = mods["fit_probe"]._manifest(torch, roster, untrained)
            untrained_before_binding = write(
                evaluation / f"seeded-{label}-before.json", untrained_before
            )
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
            untrained_after = mods["fit_probe"]._manifest(torch, roster, untrained)
            if untrained_after != untrained_before:
                raise EvaluationPhaseError(
                    f"seeded-{label} control changed during evaluation"
                )
            untrained_after_binding = write(
                evaluation / f"seeded-{label}-after.json", untrained_after
            )
            seeded_controls[label] = {
                "mapping": MAPPINGS[label],
                "mapping_sha256": (
                    NORMALIZED_MAP_SHA256 if label == LABELS[0] else DIRECT_MAP_SHA256
                ),
                "floating_state_sha256": untrained._evaluation_floating_digest,
                "before": untrained_before_binding,
                "after": untrained_after_binding,
                "frozen": True,
                "optimizer_constructed": False,
            }
            adapter.to("cpu")
            untrained.to("cpu")
            adapter = untrained = None
            gc.collect()
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            append(
                resources,
                resource_row(config, torch, f"candidate-{label}-complete"),
            )
        if (
            set(seeded_controls) != set(LABELS)
            or seeded_controls[LABELS[0]]["floating_state_sha256"]
            != seeded_controls[LABELS[1]]["floating_state_sha256"]
            or seeded_controls[LABELS[0]]["mapping"]
            == seeded_controls[LABELS[1]]["mapping"]
        ):
            raise EvaluationPhaseError("map-matched seeded controls changed")
        seeded_controls_proof = write(
            evaluation / "seeded-controls-proof.json",
            {
                "schema": "qwen-granite-fresh-map-initialization-fresh-dev-seeded-controls-proof/v1",
                "candidate_order": list(LABELS),
                "controls": seeded_controls,
                "floating_state_byte_identical": True,
                "selected_maps_distinct": True,
                **FLAGS,
            },
        )
        model_after = mods["fit_probe"]._manifest(torch, roster, runtime.model)
        write(run / "model-after.json", model_after)
        if model_before != model_after:
            raise EvaluationPhaseError("Granite model changed")
        append(resources, resource_row(config, torch, "completed"))
        gc.collect()
        cleanup = mods["fit_probe"]._cleanup(
            torch, roster, runtime, run / "cleanup.json"
        )
        if cleanup.get("strict_zero") is not True:
            raise EvaluationPhaseError("evaluation cleanup was not strict zero")
        runtime = None
        checkpoint_after = {
            name: stat_identity(stat_check(config[name])) for name in checkpoint_before
        }
        if checkpoint_after != checkpoint_before:
            raise EvaluationPhaseError("checkpoint identity changed during evaluation")
        checkpoint_identities = write(
            run / "checkpoint-identities.json",
            {
                "schema": "qwen-granite-fresh-map-initialization-fresh-dev-evaluation-checkpoint-identities/v1",
                "before": checkpoint_before,
                "after": checkpoint_after,
                "unchanged": True,
                **FLAGS,
            },
        )
        inventory = write(
            run / "tensor-inventory.json",
            {
                "schema": "qwen-granite-fresh-map-initialization-fresh-dev-evaluation-tensor-inventory/v1",
                "records": [],
                "new_tensor_files_written": 0,
                "native_reference_tensor_files": 0,
                "native_reference_file_hashes": 0,
                "persisted_native_reference_bytes": 0,
                "historical_tensor_files_hashed": 0,
                **FLAGS,
            },
        )
        if sum(1 for _ in resources.open()) != 199:
            raise EvaluationPhaseError("evaluation resource row count changed")
        result = {
            "schema": RESULT_SCHEMA,
            "config_sha256": claimed,
            "native_references": native["manifest"],
            "native_references_frozen": native["freeze"],
            "tensor_inventory": inventory,
            "checkpoint_identities": checkpoint_identities,
            "seeded_controls": seeded_controls,
            "seeded_controls_proof": seeded_controls_proof,
            "seeded_float_state_byte_identical": True,
            "candidate_order": list(LABELS),
            "native_references_frozen_before_candidates": True,
            "evaluations": results,
            "resources": binding(resources),
            "model_before": binding(run / "model-before.json"),
            "model_after": binding(run / "model-after.json"),
            "cleanup": binding(run / "cleanup.json"),
            "strict_zero": cleanup["strict_zero"],
            "evaluation_rows": 128,
            "resource_rows": 199,
            "native_reference_resident_cpu_bytes": native["resident_bytes"],
            "native_reference_tensor_files": 0,
            "native_reference_file_hashes": 0,
            "new_tensor_files_written": 0,
            "historical_tensor_files_hashed": 0,
            "training_performed": False,
            "dev_evaluation_performed": True,
            **FLAGS,
        }
        rb = write(run / "result.json", result)
        write(
            run / "WORK-COMPLETE.json",
            {
                "schema": "qwen-granite-fresh-map-initialization-fresh-dev-evaluation-work-complete/v1",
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
        cleanup_value = None
        for cleanup_value in (adapter, untrained):
            if cleanup_value is not None:
                try:
                    cleanup_value.to("cpu")
                except BaseException:
                    pass
        cleanup_value = None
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
    _RAW_SNAPSHOTS.clear()
    config_raw = _read_regular(config_path)
    if hashlib.sha256(config_raw).hexdigest() != claimed:
        raise EvaluationPhaseError("config SHA changed")
    config = json.loads(config_raw)
    inputs = validate_config(config, config_path, claimed, observed_sha=claimed)
    source_stats = 0
    for record in inputs["source_by_id"].values():
        path = stat_check(record["file"])
        if stat_identity(path) != record.get("stat_identity"):
            raise EvaluationPhaseError("source stat identity changed")
        source_stats += 1
    if source_stats != 64:
        raise EvaluationPhaseError("DEV source stat inventory changed")
    imported = sorted(load_helpers(config))
    import torch

    if torch.cuda.is_initialized():
        raise EvaluationPhaseError("CPU validation initialized CUDA")
    return {
        "schema": "qwen-granite-fresh-map-initialization-fresh-dev-evaluation-cpu-validation/v1",
        "config_sha256": claimed,
        "cpu_validation_passed": True,
        "evaluation_cases_verified": 64,
        "source_files_statted": 64,
        "checkpoint_files_statted": 2,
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
                        "schema": "qwen-granite-fresh-map-initialization-fresh-dev-evaluation-failed/v1",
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
