"""Frozen evaluation-only phase for the OLMo2-to-Granite route study."""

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
from types import SimpleNamespace
from typing import Any, Mapping

CONFIG_SCHEMA = "olmo-granite-primary-capacity-evaluation-config/v1"
RESULT_SCHEMA = "olmo-granite-primary-capacity-evaluation-result/v1"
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
CONTROL = "fixed_primary_control"
TREATMENT = "independent_rank64_treatment"
LABELS = (f"{CONTROL}_endpoint_02048", f"{TREATMENT}_endpoint_02048")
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
    "primary_capacity_adapter",
)
HELPERS = set(HELPER_IMPORT_ORDER)
TOP_KEYS = {
    "schema",
    "worker_id",
    "seed",
    "helpers",
    "fresh_dev_cases",
    "fresh_dev_acceptance",
    "capture_acceptance",
    "capture_result",
    "capture_physical_closure",
    "source_manifest",
    "training_acceptance",
    "training_result",
    "training_physical_closure",
    "fixed_primary_control_endpoint_02048_checkpoint",
    "fixed_primary_control_endpoint_02048_metadata",
    "independent_rank64_treatment_endpoint_02048_checkpoint",
    "independent_rank64_treatment_endpoint_02048_metadata",
    "seeded_untrained_checkpoint",
    "seeded_untrained_metadata",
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
        }
        if observed != expected_identity or not stat.S_ISREG(before.st_mode):
            raise EvaluationPhaseError("tensor stat identity changed before load")
        with os.fdopen(descriptor, "rb", closefd=False) as stream:
            payload = torch.load(stream, map_location="cpu", weights_only=True)
        after = os.fstat(descriptor)
        current = path.lstat()

        def identity(item: os.stat_result) -> tuple[int, int, int, int]:
            return (item.st_dev, item.st_ino, item.st_size, item.st_mtime_ns)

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
    """Observe the H100 contract with the accepted protected service owner."""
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
    protected = int(cuda["protected_pid"])
    allowed = {protected} if admission else {protected, os.getpid()}
    if {row["pid"] for row in processes} != allowed:
        raise EvaluationPhaseError("H100 owner contract changed")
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
        or {item["pid"] for item in row["processes"]}
        != {int(config["cuda"]["protected_pid"]), os.getpid()}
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
            and physical.get("strict_zero_cleanups") != 2
        )
        or physical.get("contains_tensors") is not False
    ):
        raise EvaluationPhaseError(f"{prefix} lacks accepted physical closure")
    for value in (accepted, result, physical):
        _false(value, prefix)
    return result, physical


def validate_checkpoint_metadata(
    config: Mapping[str, Any], key: str, metadata_key: str, arm: str
) -> dict[str, Any]:
    metadata = read_bound(config, metadata_key)
    expected = {
        "schema",
        "label",
        "arm",
        "step",
        "dimensions",
        "mapping",
        "seed",
        "objective",
        "checkpoint",
        "raw_tensor_bytes",
        "serialized_bytes_maximum",
        "adapter_manifest",
        *FLAGS,
    }
    if (
        set(metadata) != expected
        or metadata.get("schema")
        != "olmo-granite-primary-capacity-paired-training-checkpoint/v1"
        or metadata.get("label") != f"{arm}_endpoint_02048"
        or metadata.get("step") != 2048
        or metadata.get("checkpoint") != config[key]
        or metadata.get("dimensions") != DIMENSIONS
        or metadata.get("mapping") != "primary_monotone"
        or metadata.get("seed") != SEED
        or metadata.get("objective") != "pure_kl"
        or metadata.get("arm") != arm
        or isinstance(metadata.get("raw_tensor_bytes"), bool)
        or not isinstance(metadata.get("raw_tensor_bytes"), int)
        or metadata["raw_tensor_bytes"] <= 0
        or isinstance(metadata.get("serialized_bytes_maximum"), bool)
        or not isinstance(metadata.get("serialized_bytes_maximum"), int)
        or metadata["serialized_bytes_maximum"] < metadata["raw_tensor_bytes"]
    ):
        raise EvaluationPhaseError(f"{metadata_key} lineage changed")
    manifest = metadata.get("adapter_manifest")
    specs = {
        "bias": [40, 1, 2048],
        "decoder": [40, 256, 2048],
        "encoder": [40, 16384, 256],
        "film_scale_bias": [40, 1, 256],
        "film_scale_weight": [40, 8, 256],
        "film_shift_bias": [40, 1, 256],
        "film_shift_weight": [40, 8, 256],
        "residual_down": [40, 256, 64],
        "residual_up": [40, 64, 2048],
        "x_mean": [40, 1, 16384],
        "x_scale": [40, 1, 16384],
        "y_mean": [40, 1, 2048],
        "y_scale": [40, 1, 2048],
    }
    if arm == TREATMENT:
        specs |= {
            "capacity_decoder": [40, 64, 2048],
            "capacity_encoder": [40, 16384, 64],
        }
    rows = manifest.get("tensors") if isinstance(manifest, Mapping) else None
    core = (
        {key: manifest[key] for key in ("tensor_count", "finite", "tensors")}
        if isinstance(manifest, Mapping)
        and {"tensor_count", "finite", "tensors"} <= set(manifest)
        else None
    )
    if (
        not isinstance(manifest, Mapping)
        or set(manifest) != {"tensor_count", "finite", "tensors", "manifest_sha256"}
        or manifest.get("tensor_count") != len(specs)
        or manifest.get("finite") is not True
        or not isinstance(rows, list)
        or len(rows) != len(specs)
        or manifest.get("manifest_sha256") != canonical(core)
    ):
        raise EvaluationPhaseError(f"{metadata_key} adapter manifest changed")
    tensor_keys = {
        "name",
        "shape",
        "count",
        "dtype",
        "device",
        "native_sha256",
        "finite",
    }
    for row, (name, shape) in zip(rows, sorted(specs.items()), strict=True):
        if (
            not isinstance(row, Mapping)
            or set(row) != tensor_keys
            or row.get("name") != name
            or row.get("shape") != shape
            or row.get("count") != math.prod(shape)
            or row.get("dtype") != "torch.float32"
            or row.get("device") != "cuda"
            or row.get("finite") is not True
            or not isinstance(row.get("native_sha256"), str)
            or len(row["native_sha256"]) != 64
        ):
            raise EvaluationPhaseError(f"{metadata_key} adapter manifest row changed")
    _false(metadata, metadata_key)
    return metadata


def validate_prerequisites(config: Mapping[str, Any]) -> dict[str, Any]:
    bound_bytes(config["proposal"])
    proposal_review = read_bound(config, "proposal_review")
    if (
        proposal_review.get("schema")
        != "olmo-granite-primary-capacity-proposal-independent-review/v1"
        or proposal_review.get("verdict")
        != "APPROVE_PROSPECTIVE_PRIMARY_CAPACITY_PROPOSAL_ONLY"
        or proposal_review.get("approved") is not True
        or not same_content(proposal_review.get("proposal"), config["proposal"])
    ):
        raise EvaluationPhaseError("approved primary-capacity proposal changed")
    _false(proposal_review, "proposal review")

    data = read_bound(config, "fresh_dev_cases")
    accepted_data = read_bound(config, "fresh_dev_acceptance")
    dev = data.get("validation_cases")
    ids = data.get("validation_ids")
    if (
        data.get("schema") != "olmo-granite-primary-capacity-cases/v1"
        or accepted_data.get("schema")
        != "olmo-granite-primary-capacity-cohort-independent-acceptance/v1"
        or accepted_data.get("verdict") != "ACCEPT_FROZEN_PRIMARY_CAPACITY_DEV64_COHORT"
        or accepted_data.get("approved") is not True
        or not same_content(accepted_data.get("data"), config["fresh_dev_cases"])
        or accepted_data.get("unique_cases") != 64
        or accepted_data.get("unique_articles") != 64
        or accepted_data.get("wrong_source_donors_verified") != 64
        or not isinstance(dev, list)
        or len(dev) != 64
        or not isinstance(ids, list)
        or [row.get("id") for row in dev] != ids
        or data.get("validation_order_sha256") != canonical(ids)
        or len(set(ids)) != 64
        or len({row.get("article_sha256") for row in dev}) != 64
    ):
        raise EvaluationPhaseError("frozen primary-capacity DEV inventory changed")
    for record in (data, accepted_data):
        _false(record, "data")

    manifest = read_bound(config, "source_manifest")
    rows = manifest.get("records")
    if (
        manifest.get("schema")
        != "olmo-granite-primary-capacity-source-combined-manifest/v1"
        or not isinstance(rows, list)
        or len(rows) != 64
        or [row.get("case_id") for row in rows] != ids
        or manifest.get("total_cases") != 64
        or manifest.get("dev_cases") != 64
        or manifest.get("training_cases") != 0
        or any(row.get("study_split") != "candidate_validation" for row in rows)
    ):
        raise EvaluationPhaseError("primary-capacity source manifest changed")
    source_by_id = {row["case_id"]: row for row in rows}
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

    capture, capture_physical = validate_acceptance(
        config,
        "capture",
        "olmo-granite-primary-capacity-source-capture",
        "ACCEPT_VALID_PRIMARY_CAPACITY_SOURCE_CAPTURE",
    )
    if (
        capture.get("total_cases") != 64
        or capture.get("new_cases") != 64
        or capture.get("reused_cases") != 0
        or capture.get("source_only") is not True
        or capture.get("recipient_forward_performed") is not False
        or capture.get("dev_continuation_or_target_forward_performed") is not False
        or not same_content(capture.get("combined_manifest"), config["source_manifest"])
        or capture_physical.get("verdict")
        != "PASS_PRIMARY_CAPACITY_SOURCE_CAPTURE_PHYSICAL_CLOSURE"
        or capture_physical.get("new_tensor_files_rehashed") != 64
        or capture_physical.get("historical_files_rehashed") != 0
    ):
        raise EvaluationPhaseError("accepted primary-capacity source capture changed")

    training, training_physical = validate_acceptance(
        config,
        "training",
        "olmo-granite-primary-capacity-paired-training",
        "ACCEPT_VALID_PRIMARY_CAPACITY_PAIRED_TRAINING_PHASE",
    )
    if (
        training.get("arm_order") != [CONTROL, TREATMENT]
        or training.get("updates_per_arm") != 2048
        or training.get("optimizer_steps") != 4096
        or training.get("prior_updates") != 0
        or training.get("cumulative_updates") != 2048
        or training.get("fresh_optimizer_each_arm") is not True
        or training.get("optimizer_state_resumed") is not False
        or training.get("strict_zero_cleanups") != 2
        or training.get("training_performed") is not True
        or training.get("dev_source_values_loaded") is not False
        or training.get("dev_evaluation_performed") is not False
        or training.get("historical_tensor_files_hashed") != 0
        or training.get("new_endpoint_files_hashed") != 2
        or training_physical.get("verdict")
        != "PASS_PRIMARY_CAPACITY_PAIRED_TRAINING_PHYSICAL_CLOSURE"
        or training_physical.get("new_endpoint_files_rehashed") != 2
        or training_physical.get("historical_source_files_rehashed") != 0
        or training_physical.get("strict_zero_cleanups") != 2
    ):
        raise EvaluationPhaseError("accepted primary-capacity paired training changed")

    metadata = {
        label: validate_checkpoint_metadata(
            config,
            f"{label}_checkpoint",
            f"{label}_metadata",
            CONTROL if label.startswith(CONTROL) else TREATMENT,
        )
        for label in LABELS
    }
    seeded = read_bound(config, "seeded_untrained_metadata")
    seeded_keys = {
        "schema",
        "label",
        "step",
        "checkpoint",
        "dimensions",
        "mapping",
        "mapping_values",
        "seed",
        "adapter_manifest",
        *FLAGS,
    }
    if (
        set(seeded) != seeded_keys
        or seeded.get("schema")
        != "olmo-granite-selected-layer-initialization-checkpoint/v1"
        or seeded.get("label") != "seeded-untrained"
        or seeded.get("step") != 0
        or seeded.get("checkpoint") != config["seeded_untrained_checkpoint"]
        or seeded.get("dimensions") != DIMENSIONS
        or seeded.get("mapping") != "primary_monotone"
        or seeded.get("seed") != SEED
        or not isinstance(seeded.get("mapping_values"), list)
        or len(seeded["mapping_values"]) != 40
        or not isinstance(seeded.get("adapter_manifest"), Mapping)
        or seeded["adapter_manifest"].get("tensor_count") != 13
    ):
        raise EvaluationPhaseError("seeded control metadata changed")
    _false(seeded, "seeded control")
    endpoint_bindings = training.get("endpoints")
    if (
        not isinstance(endpoint_bindings, list)
        or len(endpoint_bindings) != 2
        or any(
            not same_content(binding, config[f"{label}_metadata"])
            for binding, label in zip(endpoint_bindings, LABELS, strict=True)
        )
    ):
        raise EvaluationPhaseError("accepted endpoint metadata bindings changed")
    physical_endpoints = training_physical.get("endpoints")
    if (
        not isinstance(physical_endpoints, Mapping)
        or physical_endpoints.get(CONTROL) != config[f"{LABELS[0]}_checkpoint"]
        or physical_endpoints.get(TREATMENT) != config[f"{LABELS[1]}_checkpoint"]
    ):
        raise EvaluationPhaseError("accepted endpoint checkpoint bindings changed")

    anchor = read_bound(config, "checkpoint_stat_identities")
    keys = tuple(f"{label}_checkpoint" for label in LABELS) + (
        "seeded_untrained_checkpoint",
    )
    anchored = anchor.get("files")
    if (
        anchor.get("schema")
        != "olmo-granite-primary-capacity-evaluation-checkpoint-stat-anchors/v1"
        or anchor.get("training_physical_closure_sha256")
        != config["training_physical_closure"]["sha256"]
        or anchor.get("historical_files_hashed") != 0
        or not isinstance(anchored, list)
        or len(anchored) != 3
        or [row.get("path") for row in anchored]
        != [config[key]["path"] for key in keys]
    ):
        raise EvaluationPhaseError("checkpoint stat anchors changed")
    checkpoint_stats = dict(zip(keys, anchored, strict=True))
    for key in keys:
        if checkpoint_stats[key] != stat_identity(stat_check(config[key])):
            raise EvaluationPhaseError("checkpoint stat identity changed")
    model_manifest = read_bound(config, "accepted_target_model_manifest")
    physical_files = training_physical.get("files")
    model_keys = [f"run-v1/{arm}/model-before.json" for arm in (CONTROL, TREATMENT)]
    if not isinstance(physical_files, Mapping) or any(
        not same_content(
            physical_files.get(key), config["accepted_target_model_manifest"]
        )
        for key in model_keys
    ):
        raise EvaluationPhaseError("accepted Granite model manifest changed")
    for name, record in (
        ("source", manifest),
        ("capture", capture),
        ("training", training),
    ):
        _false(record, name)
    return {
        "data": data,
        "dev": dev,
        "source_by_id": source_by_id,
        "donor": donors,
        "metadata": metadata | {"seeded_untrained": seeded},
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
        "collector",
    }:
        raise EvaluationPhaseError("helper/code inventory changed")
    for record in [
        *config["helpers"].values(),
        *config["code"].values(),
        config["fresh_dev_cases"],
        config["fresh_dev_acceptance"],
        config["capture_acceptance"],
        config["capture_result"],
        config["capture_physical_closure"],
        config["source_manifest"],
        config["training_acceptance"],
        config["training_result"],
        config["training_physical_closure"],
        config["fixed_primary_control_endpoint_02048_metadata"],
        config["independent_rank64_treatment_endpoint_02048_metadata"],
        config["seeded_untrained_metadata"],
        config["accepted_target_model_manifest"],
        config["checkpoint_stat_identities"],
        config["comparator"],
        config["manifest"],
        config["proposal"],
        config["proposal_review"],
    ]:
        check(record)
    for name in (
        "fixed_primary_control_endpoint_02048_checkpoint",
        "independent_rank64_treatment_endpoint_02048_checkpoint",
        "seeded_untrained_checkpoint",
    ):
        stat_check(config[name])
    if check(config["code"]["driver"]).resolve() != Path(__file__).resolve():
        raise EvaluationPhaseError("active driver is not bound")
    if (
        config.get("output_root")
        != "/home/ubuntu/model-mesh-20260926/olmo-granite-primary-capacity-v1/evaluation-v1/attempt-v1"
    ):
        raise EvaluationPhaseError("evaluation output root changed")
    if config.get("cuda") != {
        "device": "cuda:0",
        "gpu_uuid": "GPU-884d201e-f9b6-7c1f-7dce-0fed92e25b2e",
        "protected_pid": 68068,
        "minimum_free_bytes": 50 << 30,
        "allocator_limit_bytes": 42 << 30,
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
    payload = torch_load_statted(record["file"], record["stat_identity"], torch)
    expected = "olmo-granite-primary-capacity-source-capture/v1"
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


def validate_capacity_branch(adapter: Any, torch: Any) -> None:
    parameters = dict(adapter.named_parameters())
    for name in ("capacity_encoder", "capacity_decoder"):
        value = parameters.get(name)
        if (
            value is None
            or not bool(torch.isfinite(value).all())
            or int(torch.count_nonzero(value).item()) == 0
        ):
            raise EvaluationPhaseError("capacity branch is not finite and active")


def capacity_branch_contribution(
    adapter: Any, source: Any, plan: Any, torch: Any
) -> dict[str, Any]:
    device = adapter.capacity_encoder.device
    with torch.no_grad():
        value = source.to(device)
        features = adapter.normalized_features(value)
        capacity_source = torch.bmm(features, adapter.capacity_encoder)
        capacity_aligned = adapter.align_capacity(capacity_source, plan)
        normalized_branch = torch.bmm(capacity_aligned, adapter.capacity_decoder)
        scaled_branch = normalized_branch * adapter.y_scale
        norm = float(torch.linalg.vector_norm(scaled_branch.float()).item())
        finite = bool(torch.isfinite(scaled_branch).all()) and math.isfinite(norm)
    value = features = capacity_source = capacity_aligned = None
    normalized_branch = scaled_branch = None
    if not finite or norm <= 0.0:
        raise EvaluationPhaseError(
            "capacity branch contribution is not finite and active"
        )
    return {
        "norm": norm,
        "units": "scaled_target_cache_l2",
        "finite": True,
        "nonzero": True,
    }


def load_adapter(
    config: Mapping[str, Any],
    label: str,
    mods: Mapping[str, Any],
    torch: Any,
    roster: Any,
) -> Any:
    key, metadata_key = {
        LABELS[0]: (
            f"{LABELS[0]}_checkpoint",
            f"{LABELS[0]}_metadata",
        ),
        LABELS[1]: (
            f"{LABELS[1]}_checkpoint",
            f"{LABELS[1]}_metadata",
        ),
        "seeded_untrained": (
            "seeded_untrained_checkpoint",
            "seeded_untrained_metadata",
        ),
    }[label]
    base_class = (
        mods["primary_capacity_adapter"].PrimaryCapacityPositionAwareAdapter
        if label == LABELS[1]
        else mods["mesh_adapter"].PositionAwareAdapter
    )
    adapter = base_class(**DIMENSIONS).to(device="cpu", dtype=torch.float32)
    anchors = read_bound(config, "checkpoint_stat_identities")
    anchor_keys = (
        f"{LABELS[0]}_checkpoint",
        f"{LABELS[1]}_checkpoint",
        "seeded_untrained_checkpoint",
    )
    expected_stats: dict[str, Any] = dict(
        zip(anchor_keys, anchors["files"], strict=True)
    )
    payload = torch_load_statted(config[key], expected_stats[key], torch)
    wanted = {
        LABELS[0]: (LABELS[0], 2048),
        LABELS[1]: (LABELS[1], 2048),
        "seeded_untrained": ("seeded-untrained", 0),
    }[label]
    expected_schema = {
        LABELS[0]: "olmo-granite-primary-capacity-paired-training-checkpoint/v1",
        LABELS[1]: "olmo-granite-primary-capacity-paired-training-checkpoint/v1",
        "seeded_untrained": (
            "olmo-granite-selected-layer-initialization-checkpoint/v1"
        ),
    }[label]
    if (
        payload.get("schema") != expected_schema
        or payload.get("label") != wanted[0]
        or payload.get("step") != wanted[1]
        or payload.get("dimensions") != DIMENSIONS
        or payload.get("mapping") != "primary_monotone"
        or payload.get("seed") != SEED
        or (label in LABELS and payload.get("objective") != "pure_kl")
        or (label == "seeded_untrained" and "objective" in payload)
        or not isinstance(payload.get("state_dict"), Mapping)
    ):
        raise EvaluationPhaseError(f"{label} checkpoint payload changed")
    if label in LABELS and payload.get("arm") != (
        CONTROL if label == LABELS[0] else TREATMENT
    ):
        raise EvaluationPhaseError("paired checkpoint arm changed")
    adapter.load_state_dict(payload["state_dict"], strict=True)
    adapter.to("cuda:0", dtype=torch.float32).eval().requires_grad_(False)
    if label == LABELS[1]:
        validate_capacity_branch(adapter, torch)
    metadata = read_bound(config, metadata_key)
    observed_manifest = mods["fit_probe"]._manifest(torch, roster, adapter)
    manifest_matches = (
        same_manifest_after_cpu_to_cuda(metadata["adapter_manifest"], observed_manifest)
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
                        "schema": "olmo-granite-primary-capacity-native-reference/v1",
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
        "schema": "olmo-granite-primary-capacity-native-reference-manifest/v1",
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
            "schema": "olmo-granite-primary-capacity-native-references-frozen/v1",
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
    contribution_path = out / f"{label}-branch-contributions.jsonl"
    contribution_norms: list[float] = []
    started = time.perf_counter()
    before = mods["fit_probe"]._manifest(torch, roster, adapter)
    before_binding = write(out / f"{label}-adapter-before.json", before)
    measure_mods = mods
    if label == LABELS[1]:
        measure_mods = dict(mods)
        measure_mods["mesh_adapter"] = SimpleNamespace(
            map_content=mods["primary_capacity_adapter"].map_primary_capacity_content
        )
    for index, case in enumerate(inputs["dev"]):
        correct = wrong = None
        try:
            correct = load_source(inputs["source_by_id"][case["id"]], torch)
            wrong_id = inputs["donor"][case["id"]]
            wrong = load_source(inputs["source_by_id"][wrong_id], torch)
            if label == LABELS[1]:
                rendered = mods["fit_probe"]._render(
                    runtime, case, mods["mesh_rendering"]
                )
                plan = mods["mesh_rendering"].alignment_plan(
                    correct["source_geometry"],
                    rendered["geometry"],
                    device=str(adapter.capacity_encoder.device),
                )
                contribution = capacity_branch_contribution(
                    adapter, correct["source"], plan, torch
                )
                contribution_row = {
                    "case_id": case["id"],
                    **contribution,
                    **FLAGS,
                }
                append(contribution_path, contribution_row)
                contribution_norms.append(contribution["norm"])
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
                measure_mods,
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
    if label == LABELS[1]:
        if len(contribution_norms) != 64:
            raise EvaluationPhaseError("capacity branch contribution count changed")
        result["branch_contributions"] = binding(contribution_path)
        result["branch_contribution_summary"] = {
            "cases": 64,
            "units": "scaled_target_cache_l2",
            "minimum_norm": min(contribution_norms),
            "maximum_norm": max(contribution_norms),
            "all_finite": True,
            "all_nonzero": True,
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
            "schema": "olmo-granite-primary-capacity-evaluation-run/v1",
            "pid": os.getpid(),
            "started_unix": time.time(),
            "config_sha256": claimed,
            "worker_id": "h100",
        },
    )
    mods = load_helpers(config)
    admission = resource_snapshot(config, admission=True)
    if admission["free_disk_bytes"] < sum(config["tensor_budget"].values()):
        raise EvaluationPhaseError(
            "native reference budget would consume the disk reserve"
        )
    write(
        run / "admission.json",
        {
            "schema": "olmo-granite-primary-capacity-evaluation-admission/v1",
            **admission,
        },
    )
    if (
        os.environ.get("CUDA_VISIBLE_DEVICES") != config["cuda"]["gpu_uuid"]
        or os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8"
    ):
        raise EvaluationPhaseError("CUDA environment changed")
    resources = run / "resources.jsonl"
    native_dir = run / "native"
    native_dir.mkdir()
    evaluation = run / "evaluation"
    evaluation.mkdir()
    runtime = adapter = untrained = None
    primary = None
    cleanup_complete = False
    checkpoint_before = {
        name: stat_identity(stat_check(config[name]))
        for name in (
            f"{LABELS[0]}_checkpoint",
            f"{LABELS[1]}_checkpoint",
            "seeded_untrained_checkpoint",
        )
    }
    if checkpoint_before != inputs["checkpoint_stats"]:
        raise EvaluationPhaseError("accepted checkpoint stat anchors changed")
    torch = transformers = None
    try:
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
                "schema": "olmo-granite-primary-capacity-evaluation-runtime-controls/v1",
                "seed": SEED,
                "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
                "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"],
                "cublas_workspace_config": os.environ["CUBLAS_WORKSPACE_CONFIG"],
                "matmul_allow_tf32": False,
                "cudnn_allow_tf32": False,
                **FLAGS,
            },
        )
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
        append(resources, resource_row(config, torch, "completed"))
        untrained.to("cpu")
        untrained = None
        gc.collect()
        cleanup = mods["fit_probe"]._cleanup(
            torch, roster, runtime, run / "cleanup.json"
        )
        if cleanup.get("strict_zero") is not True:
            raise EvaluationPhaseError("CUDA cleanup was not strict zero")
        cleanup_complete = True
        runtime = None
        checkpoint_after = {
            name: stat_identity(stat_check(config[name])) for name in checkpoint_before
        }
        if checkpoint_after != checkpoint_before:
            raise EvaluationPhaseError("checkpoint identity changed during evaluation")
        checkpoint_identities = write(
            run / "checkpoint-identities.json",
            {
                "schema": "olmo-granite-primary-capacity-evaluation-checkpoint-identities/v1",
                "before": checkpoint_before,
                "after": checkpoint_after,
                "unchanged": True,
                **FLAGS,
            },
        )
        inventory = write(
            run / "tensor-inventory.json",
            {
                "schema": "olmo-granite-primary-capacity-evaluation-tensor-inventory/v1",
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
            "candidate_order": list(LABELS),
            "native_references_frozen_before_candidates": True,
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
                "schema": "olmo-granite-primary-capacity-evaluation-work-complete/v1",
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
        elif not cleanup_complete and torch is not None and torch.cuda.is_initialized():
            try:
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
                allocated = int(torch.cuda.memory_allocated())
                reserved = int(torch.cuda.memory_reserved())
                write(
                    run / "cleanup-error-state.json",
                    {
                        "allocated_bytes": allocated,
                        "reserved_bytes": reserved,
                        "strict_zero": allocated == 0 and reserved == 0,
                        **FLAGS,
                    },
                )
                if allocated != 0 or reserved != 0:
                    raise EvaluationPhaseError("CUDA cleanup was not strict zero")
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
        "schema": "olmo-granite-primary-capacity-evaluation-cpu-validation/v1",
        "config_sha256": claimed,
        "cpu_validation_passed": True,
        "evaluation_cases_verified": 64,
        "source_files_statted": 64,
        "checkpoint_files_statted": 3,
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
                        "schema": "olmo-granite-primary-capacity-evaluation-failed/v1",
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
