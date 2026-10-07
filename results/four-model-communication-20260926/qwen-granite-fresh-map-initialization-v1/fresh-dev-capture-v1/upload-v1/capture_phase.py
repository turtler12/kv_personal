"""Source-only Qwen3 capture for the frozen fresh-map-initialization DEV cohort."""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import stat
import subprocess
import sys
import time
import types
import traceback
from typing import Any, Mapping


CONFIG_SCHEMA = "qwen-granite-fresh-map-initialization-source-capture-config/v1"
RESULT_SCHEMA = "qwen-granite-fresh-map-initialization-source-capture-result/v1"
DATA_SCHEMA = "qwen-granite-fresh-map-initialization-cases/v1"
DATA_ACCEPTANCE_SCHEMA = (
    "qwen-granite-fresh-map-initialization-cohort-independent-acceptance/v1"
)
TRAINING_RESULT_SCHEMA = "qwen-granite-fresh-map-initialization-paired-training-result/v1"
TRAINING_PHYSICAL_SCHEMA = "qwen-granite-fresh-map-initialization-paired-training-physical-closure/v1"
TRAINING_ACCEPTANCE_SCHEMA = (
    "qwen-granite-fresh-map-initialization-paired-training-independent-acceptance/v1"
)
HELPERS = {
    "roster_runtime",
    "resource_guard",
    "mesh_architectures",
    "mesh_rendering",
    "continuation_scoring",
    "transfer_runtime",
}
HELPER_IMPORT_ORDER = (
    "resource_guard",
    "roster_runtime",
    "mesh_architectures",
    "mesh_rendering",
    "continuation_scoring",
    "transfer_runtime",
)
TOP_KEYS = {
    "schema",
    "worker_id",
    "seed",
    "helpers",
    "fresh_dev_cases",
    "fresh_dev_acceptance",
    "training_acceptance",
    "training_result",
    "training_physical_closure",
    "manifest",
    "proposal",
    "proposal_review",
    "training_config",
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
SOURCE_IDENTITY = "Qwen/Qwen3-4B-Instruct-2507@cdbee75f17c01a7cc42f958dc650907174af0554"
SOURCE_ARTIFACT = "52d0a66a307d90bb89140cf33f967debafade77164c925e0b3bf69ddc8f9d553"
TOTAL_CASES = 64
TRAIN_CASES = 0
DEV_CASES = 64
REUSED_CASES = 0
NEW_CASES = TOTAL_CASES
NEW_BYTES_MAX = 64 << 30
DISK_RESERVE = 30 << 30
TIMEOUT = 900
INNER_TIMEOUT = 780
OUTPUT_ROOT = "/home/ubuntu/model-mesh-20260926/qwen-granite-fresh-map-initialization-v1/fresh-dev-capture-v1/attempt-v1"
SOURCE_LAYERS = 36
SOURCE_WIDTH = 2048
FP32_BYTES = 4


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


def load_module(path: Path, name: str, raw: bytes) -> Any:
    module = types.ModuleType(name)
    module.__file__ = str(path)
    sys.modules[name] = module
    try:
        exec(compile(raw, str(path), "exec"), module.__dict__)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return module


def load_helpers(config: Mapping[str, Any]) -> dict[str, Any]:
    snapshots = {
        name: snapshot_metadata(config["helpers"][name]) for name in HELPER_IMPORT_ORDER
    }
    paths = {name: snapshot[0] for name, snapshot in snapshots.items()}
    for parent in reversed(
        list(dict.fromkeys(str(path.parent) for path in paths.values()))
    ):
        if parent not in sys.path:
            sys.path.insert(0, parent)
    modules = {
        name: load_module(paths[name], name, snapshots[name][1])
        for name in HELPER_IMPORT_ORDER
    }
    for name, module in modules.items():
        if Path(str(module.__file__)).resolve() != paths[name].resolve():
            raise CaptureError(f"helper import resolved outside binding: {name}")
    return modules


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
    fixed = {
        "total_cases": TOTAL_CASES,
        "training_cases": TRAIN_CASES,
        "dev_cases": DEV_CASES,
        "reused_cases": 0,
        "new_cases": TOTAL_CASES,
        "content_dtype": "float32",
        "source_only": True,
        "scored_tokens": 64,
        "dev_prefix_preprocessing_allowed": True,
        "dev_continuation_or_target_forward_allowed": False,
        "recipient_forward_allowed": False,
    }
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


def validate_config(config: Mapping[str, Any]) -> None:
    if set(config) != TOP_KEYS or config.get("schema") != CONFIG_SCHEMA:
        raise CaptureError("config contract changed")
    if config.get("worker_id") != "gh200" or config.get("seed") != 2026100222:
        raise CaptureError("worker or seed changed")
    if set(config.get("helpers", {})) != HELPERS:
        raise CaptureError("helper inventory changed")
    if set(config.get("code", {})) != {"driver", "launcher"}:
        raise CaptureError("code inventory changed")
    if (
        config.get("timeout_seconds") != TIMEOUT
        or config.get("inner_timeout_seconds") != INNER_TIMEOUT
    ):
        raise CaptureError("timeout contract changed")
    if config.get("output_root") != OUTPUT_ROOT:
        raise CaptureError("output root changed")
    if config.get("model") != {
        "alias": "qwen3",
        "identity": SOURCE_IDENTITY,
        "artifact_manifest_sha256": SOURCE_ARTIFACT,
        "load_dtype": "float16",
        "execution_dtype": "float32",
    }:
        raise CaptureError("source model contract changed")
    _capture_contract(config)
    budget = config.get("tensor_budget")
    if (
        not isinstance(budget, Mapping)
        or set(budget)
        != {
            "new_files",
            "new_bytes_maximum",
            "serialized_bytes_maximum",
            "disk_reserve_bytes",
        }
        or budget.get("new_files") != NEW_CASES
        or budget.get("new_bytes_maximum") != NEW_BYTES_MAX
        or type(budget.get("serialized_bytes_maximum")) is not int
        or not 0 < budget["serialized_bytes_maximum"] <= NEW_BYTES_MAX
        or budget.get("disk_reserve_bytes") != DISK_RESERVE
    ):
        raise CaptureError("tensor budget changed")
    if config.get("flags") != FLAGS:
        raise CaptureError("quality flags changed")
    if config.get("cuda") != {
        "allocator_limit_bytes": 44 << 30,
        "device": "cuda:0",
        "disk_reserve_bytes": DISK_RESERVE,
        "external_owner_baseline": [],
        "gpu_uuid": "GPU-6921986c-762e-7cca-b03f-abc354e13109",
        "minimum_free_bytes": 50 << 30,
        "minimum_host_available_bytes": 64 << 30,
        "process_ceiling_bytes": 43 << 30,
        "process_rss_ceiling_bytes": 64 << 30,
    }:
        raise CaptureError("CUDA resource contract changed")
    if config.get("lock") != {
        "path": "/home/ubuntu/model-mesh-20260926/.counterfactual-cuda-fp32.lock",
        "device": 64769,
        "inode": 19190451,
    }:
        raise CaptureError("lock identity changed")


def _rows(
    data: Mapping[str, Any], config: Mapping[str, Any]
) -> tuple[dict[str, Mapping[str, Any]], list[str]]:
    if data.get("schema") != DATA_SCHEMA:
        raise CaptureError("fresh DEV cases schema changed")
    rows, ordered = data.get("validation_cases"), data.get("validation_ids")
    if not isinstance(rows, list) or not isinstance(ordered, list):
        raise CaptureError("case inventory changed")
    if len(rows) != DEV_CASES or len(ordered) != DEV_CASES:
        raise CaptureError("case counts changed")
    if any(row.get("study_split") != "candidate_validation" for row in rows):
        raise CaptureError("case split changed")
    by_id = {str(row.get("id")): row for row in rows}
    ordered = [str(value) for value in ordered]
    articles = [str(row.get("article_sha256")) for row in rows]
    if (
        len(by_id) != DEV_CASES
        or len(set(ordered)) != DEV_CASES
        or set(by_id) != set(ordered)
    ):
        raise CaptureError("ordered cases are not the exact frozen DEV64")
    if len(set(articles)) != DEV_CASES or any(len(value) != 64 for value in articles):
        raise CaptureError("case articles are not disjoint")
    if data.get("validation_order_sha256") != canonical(ordered):
        raise CaptureError("fresh DEV order digest changed")
    for bucket in ("approximately-256", "approximately-512"):
        for quartile in ("q1", "q2", "q3", "q4"):
            if (
                sum(
                    row.get("prefix_bucket") == bucket
                    and row.get("granite_prefix_quantile_stratum") == quartile
                    for row in rows
                )
                != 8
            ):
                raise CaptureError("fresh DEV bucket/quartile balance changed")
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
        or expected_bytes != capture["total_raw_bytes"]
        or expected_bytes > config["tensor_budget"]["serialized_bytes_maximum"]
    ):
        raise CaptureError("source token/byte capacity arithmetic changed")
    return by_id, ordered


def _false_flags(value: Mapping[str, Any], label: str) -> None:
    for key, expected in FLAGS.items():
        if value.get(key) is not expected:
            raise CaptureError(f"{label} {key} changed")


def _same_content(left: Any, right: Any) -> bool:
    return (
        isinstance(left, Mapping)
        and isinstance(right, Mapping)
        and left.get("bytes") == right.get("bytes")
        and left.get("sha256") == right.get("sha256")
    )


FIXED_METADATA = {
    "proposal": "5890b84c99221e567396f51ac9f245aecf51a075f6391cce77e914c041102759",
    "proposal_review": "80ae41985e98ed4b5fcdafc55354ddabf5fbefc153029c568a66f750936ec01e",
    "fresh_dev_cases": "c66dd295ce08778905c9a1b8a4f02f56137e8402960dbdcab9c44c5316ac6962",
    "fresh_dev_acceptance": "9e676db5e629060dd5fead36a46070a4a753d9714ddb8bf7ac28904568d98223",
    "training_config": "62416e5c5823a69e5ce930b113be9414baa682a68c5a4413b88d4ffd5d5f8e3a",
    "training_acceptance": "c4603b00de75ff6eb5fe37bc01b0f77ab2749fbb044b4ebb6f52e0fc0fc5b29a",
    "training_result": "3b451c54671a144b138f9f47394c43a3f710527a7302255532aadd264200ff58",
    "training_physical_closure": "8d91ffd8bf7c30559ef84c242447abc5f1532bc3455d33d0c0bc0d0a3160ff6f",
}


def snapshot_metadata(record: Mapping[str, Any]) -> tuple[Path, bytes]:
    """Read only bound metadata from one stable, non-symlink descriptor."""
    if set(record) != {"path", "bytes", "sha256"}:
        raise CaptureError("metadata binding fields changed")
    path = Path(str(record["path"]))
    if path.suffix not in {".json", ".md", ".py"}:
        raise CaptureError("metadata-only prerequisite required")
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    try:
        before = os.fstat(fd)
        if not stat.S_ISREG(before.st_mode):
            raise CaptureError("regular metadata prerequisite required")
        with os.fdopen(fd, "rb", closefd=False) as stream:
            raw = stream.read()
        after = os.fstat(fd)
        current = path.lstat()

        def identity(value: os.stat_result) -> tuple[int, int, int, int]:
            return value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns

        if (
            stat.S_ISLNK(current.st_mode)
            or identity(before) != identity(after)
            or identity(after) != identity(current)
        ):
            raise CaptureError("metadata changed during read")
    finally:
        os.close(fd)
    if (
        len(raw) != record["bytes"]
        or hashlib.sha256(raw).hexdigest() != record["sha256"]
    ):
        raise CaptureError("metadata content binding changed")
    return path, raw


def load_inputs(config: Mapping[str, Any]) -> dict[str, Any]:
    for record in config["code"].values():
        snapshot_metadata(record)
    names = (
        "fresh_dev_cases",
        "fresh_dev_acceptance",
        "training_config",
        "training_acceptance",
        "training_result",
        "training_physical_closure",
        "manifest",
        "proposal",
        "proposal_review",
    )
    captured = {name: snapshot_metadata(config[name]) for name in names}
    for name, digest in FIXED_METADATA.items():
        if config[name]["sha256"] != digest:
            raise CaptureError("fixed prerequisite changed: " + name)
    paths = {name: value[0] for name, value in captured.items()}
    values = {
        name: json.loads(value[1])
        for name, value in captured.items()
        if name != "proposal"
    }
    data = values["fresh_dev_cases"]
    by_id, ordered = _rows(data, config)
    approval = values["proposal_review"]
    if (
        approval.get("schema")
        != "fresh-map-initialization-proposal-independent-review/v1"
        or approval.get("verdict") != "APPROVE_BOUNDED_PROSPECTIVE_PROPOSAL"
        or approval.get("approved") is not True
        or approval.get("payload_created") is not False
        or approval.get("gpu_launched") is not False
        or approval.get("implementation_required_before_dispatch") is not True
        or approval.get("reviewed_by") != "/root/direct_map_init"
        or not _same_content(approval.get("proposal"), config["proposal"])
    ):
        raise CaptureError("prospective proposal acceptance changed")
    fresh = values["fresh_dev_acceptance"]
    if (
        fresh.get("schema") != DATA_ACCEPTANCE_SCHEMA
        or fresh.get("verdict") != "ACCEPT_FROZEN_OUTCOME_BLIND_DEV64"
        or fresh.get("approved") is not True
        or fresh.get("cases") != DEV_CASES
        or fresh.get("fresh_dev") is not True
        or fresh.get("frozen_before_screen_results") is not True
        or fresh.get("reviewed_by") != "/root/local_probe_review"
        or not _same_content(fresh.get("cohort"), config["fresh_dev_cases"])
    ):
        raise CaptureError("fresh DEV acceptance changed")
    accepted = values["training_acceptance"]
    result = values["training_result"]
    physical = values["training_physical_closure"]
    if (
        accepted.get("schema") != TRAINING_ACCEPTANCE_SCHEMA
        or accepted.get("verdict") != "ACCEPT_VALID_FRESH_MAP_INITIALIZATION_PAIRED_TRAINING"
        or accepted.get("approved") is not True
        or accepted.get("reviewed_by") != "/root/local_probe_review"
        or accepted.get("metadata_files") != 39
        or accepted.get("historical_tensor_files_statted") != 992
        or accepted.get("historical_tensor_files_hashed") != 0
        or accepted.get("endpoints_written") != 2
        or accepted.get("total_updates") != 1920
        or accepted.get("strict_zero_cleanup") is not True
        or set(accepted.get("raw_response", {})) != {"path", "bytes", "sha256"}
        or set(accepted.get("collector", {})) != {"path", "bytes", "sha256"}
        or result.get("schema") != TRAINING_RESULT_SCHEMA
        or physical.get("schema") != TRAINING_PHYSICAL_SCHEMA
        or physical.get("verdict") != "PASS_FRESH_MAP_INITIALIZATION_PAIRED_TRAINING_PHYSICAL_CLOSURE"
        or result.get("config_sha256") != config["training_config"]["sha256"]
        or not _same_content(accepted.get("config"), config["training_config"])
        or not _same_content(accepted.get("result"), config["training_result"])
        or not _same_content(
            accepted.get("physical_closure"), config["training_physical_closure"]
        )
        or not _same_content(physical.get("config"), config["training_config"])
        or result.get("arms")
        != [
            "fresh_normalized_depth",
            "fresh_evaluated_direct_primary_monotone_2ff7d727",
        ]
        or [
            result.get(key)
            for key in (
                "updates_per_arm",
                "total_updates",
                "endpoints_written",
                "new_endpoint_hashes",
                "historical_tensor_files_hashed",
                "strict_zero_arm_cleanups",
            )
        ]
        != [960, 1920, 2, 2, 0, 2]
        or result.get("strict_zero_initialization_cleanup") is not True
        or result.get("teacher_use_cache") is not False
        or result.get("native_prefix_content_used") is not False
        or result.get("cache_mse_computed") is not False
        or set(result.get("arm_results", {}))
        != {
            "fresh_normalized_depth",
            "fresh_evaluated_direct_primary_monotone_2ff7d727",
        }
        or any(
            result["arm_results"][arm].get("updates") != 960
            or result["arm_results"][arm].get("optimizer_steps") != 960
            or result["arm_results"][arm].get("strict_zero_cleanup") is not True
            or result["arm_results"][arm]
            .get("endpoint", {})
            .get("checkpoint", {})
            .get("path", "")
            .endswith(f"/{arm}/adapter-endpoint-{arm}-00960.pt")
            is not True
            for arm in result["arms"]
        )
        or len(physical.get("endpoint_stat_identities", [])) != 2
        or [
            result["arm_results"][arm]
            .get("endpoint", {})
            .get("checkpoint_stat_identity")
            for arm in result["arms"]
        ]
        != physical.get("endpoint_stat_identities")
        or physical.get("new_endpoint_files_statted") != 2
        or physical.get("new_endpoint_files_hashed_by_collector") != 0
        or physical.get("producer_endpoint_hash_receipts") != 2
        or physical.get("historical_tensor_files_statted") != 992
        or physical.get("historical_tensor_files_hashed") != 0
        or physical.get("tensor_files_transported") != 0
        or physical.get("contains_tensors") is not False
    ):
        raise CaptureError(
            "fresh-map paired training is not independently accepted"
        )
    for label, record in (
        ("cohort", data),
        ("cohort acceptance", fresh),
        ("training acceptance", accepted),
        ("training result", result),
        ("training physical closure", physical),
    ):
        _false_flags(record, label)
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
        "schema": "qwen-granite-fresh-map-initialization-source-runtime-controls/v1",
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


def disk_guard(output: Path, written: int, next_bytes: int, maximum: int) -> None:
    if written + next_bytes > maximum:
        raise CaptureError("new source captures exceed the reviewed serialization cap")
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
    if (
        admission
        and free_disk
        < config["tensor_budget"]["serialized_bytes_maximum"]
        + cuda["disk_reserve_bytes"]
    ):
        raise CaptureError("source-capture disk admission failed")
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
        or int(row["free_disk_bytes"]) < config["cuda"]["disk_reserve_bytes"]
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

    validate_config(config)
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
            "schema": "qwen-granite-fresh-map-initialization-source-capture-run/v1",
            "pid": os.getpid(),
            "started_unix": time.time(),
            "config_sha256": claimed,
            **FLAGS,
        },
    )
    modules = load_helpers(config)
    guard = modules["resource_guard"]
    write(
        output / "admission.json",
        {
            "schema": "qwen-granite-fresh-map-initialization-source-capture-admission/v1",
            **resources(config, admission=True),
        },
    )
    disk_free = shutil.disk_usage(output).free
    serialized_maximum = int(config["tensor_budget"]["serialized_bytes_maximum"])
    if disk_free < serialized_maximum + DISK_RESERVE:
        raise CaptureError("fixed source capture storage admission failed")
    write(
        output / "storage-admission.json",
        {
            "schema": "qwen-granite-fresh-map-initialization-source-capture-storage-admission/v1",
            "new_bytes_maximum": serialized_maximum,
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
            inputs["manifest"],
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
                disk_guard(output, written, estimate, serialized_maximum)
                path = new_dir / f"{index:04d}.pt"
                with path.open("xb") as stream:
                    torch.save(
                        {
                            "schema": "qwen-granite-fresh-map-initialization-source-capture/v1",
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
                    stream.flush()
                    os.fsync(stream.fileno())
                file_record = binding(path)
                written += int(file_record["bytes"])
                if (
                    written > serialized_maximum
                    or shutil.disk_usage(output).free < DISK_RESERVE
                ):
                    raise CaptureError("serialized captures crossed storage bound")
                record = {
                    "case_id": case_id,
                    "order_index": index,
                    "study_split": case["study_split"],
                    "provenance": "fresh_map_initialization_fresh_dev_source_capture",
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
                "schema": "qwen-granite-fresh-map-initialization-source-combined-manifest/v1",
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
                "schema": "qwen-granite-fresh-map-initialization-source-captures-frozen/v1",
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
                "schema": "qwen-granite-fresh-map-initialization-source-capture-timings/v1",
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
                    "schema": "qwen-granite-fresh-map-initialization-source-cleanup-error/v1",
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
                    "schema": "qwen-granite-fresh-map-initialization-source-primary-error/v1",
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
            "schema": "qwen-granite-fresh-map-initialization-source-tensor-inventory/v1",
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
                "fresh_dev_cases",
                "fresh_dev_acceptance",
                "training_acceptance",
                "training_result",
                "training_physical_closure",
                "proposal",
                "proposal_review",
                "training_config",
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
            "schema": "qwen-granite-fresh-map-initialization-source-capture-work-complete/v1",
            "pid": os.getpid(),
            "completed_unix": time.time(),
            "config_sha256": claimed,
            "result": result_binding,
            **FLAGS,
        },
    )
    return result


def validate_only(config: Mapping[str, Any], claimed: str) -> dict[str, Any]:
    validate_config(config)
    inputs = load_inputs(config)
    modules = load_helpers(config)
    import torch

    if torch.cuda.is_initialized():
        raise CaptureError("CPU validation initialized CUDA")
    return {
        "schema": "qwen-granite-fresh-map-initialization-source-capture-cpu-validation/v1",
        "config_sha256": claimed,
        "cpu_validation_passed": True,
        "cases_verified": len(inputs["ordered_ids"]),
        "reused_source_files_verified": 0,
        "imported_helpers": sorted(modules),
        "torch_imported": True,
        "cuda_initialized": False,
        **FLAGS,
    }


def load_config(config_path: Path, claimed: str) -> dict[str, Any]:
    _, raw = snapshot_metadata(
        {
            "path": str(config_path),
            "bytes": config_path.lstat().st_size,
            "sha256": claimed,
        }
    )
    config = json.loads(raw)
    if not isinstance(config, dict):
        raise CaptureError("config object required")
    return config


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--config-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config, args.config_sha256)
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
        capture(config, args.config_sha256, args.output)
    except BaseException as error:
        if args.output.exists() and not (args.output / "FAILED.json").exists():
            try_write_error(
                args.output / "FAILED.json",
                {
                    "schema": "qwen-granite-fresh-map-initialization-source-capture-failed/v1",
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
