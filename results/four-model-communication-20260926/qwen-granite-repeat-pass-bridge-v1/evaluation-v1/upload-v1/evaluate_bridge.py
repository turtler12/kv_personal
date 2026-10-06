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

CONFIG_SCHEMA = "qwen-granite-repeat-pass-bridge-evaluation-config/v1"
RESULT_SCHEMA = "qwen-granite-repeat-pass-bridge-evaluation-result/v1"
CPU_SCHEMA = "qwen-granite-repeat-pass-bridge-evaluation-cpu-validation/v1"
SEED = 2026100222
TIMEOUT = 900
INNER_TIMEOUT = 780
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
LABEL = "current_endpoint_00576"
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
    "models",
    "manifest",
    "dimensions",
    "parity",
    "tensor_budget",
    "cuda",
    "lock",
    "timeout_seconds",
    "inner_timeout_seconds",
    "output_root",
    "flags",
    "plan",
    "plan_approval",
    "prospective_inputs",
    "code",
    "fresh_dev_cases",
    "fresh_dev_acceptance",
    "dev_capture_acceptance",
    "dev_capture_result",
    "dev_capture_physical_closure",
    "dev_source_manifest",
    "repeat_evaluation_config",
    "repeat_evaluation_result",
    "repeat_evaluation_physical_closure",
    "repeat_evaluation_acceptance",
    "accepted_checkpoint_identities",
    "accepted_tensor_inventory",
    "dev_native_references",
    "dev_native_references_frozen",
    "endpoint_00576_training_acceptance",
    "endpoint_00576_training_result",
    "endpoint_00576_training_physical_closure",
    "endpoint_00576_frozen",
    "current_endpoint_00576_metadata",
    "current_endpoint_00576_checkpoint",
    "accepted_seeded_control_identity",
    "seeded_untrained_metadata",
    "seeded_untrained_checkpoint",
    "accepted_target_model_manifest",
}
METADATA_KEYS = TOP_KEYS - {
    "schema",
    "worker_id",
    "seed",
    "helpers",
    "models",
    "dimensions",
    "parity",
    "tensor_budget",
    "cuda",
    "lock",
    "timeout_seconds",
    "inner_timeout_seconds",
    "output_root",
    "flags",
    "current_endpoint_00576_checkpoint",
    "seeded_untrained_checkpoint",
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


def resource_row(config: Mapping[str, Any], torch: Any, stage: str) -> dict[str, Any]:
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
        or int(row["peak_allocated_bytes"]) > config["cuda"]["allocator_limit_bytes"]
        or int(row["peak_reserved_bytes"]) > config["cuda"]["allocator_limit_bytes"]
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
    return (
        isinstance(left, Mapping)
        and left.get("bytes") == right.get("bytes")
        and left.get("sha256") == right.get("sha256")
    )


def read_bound(config: Mapping[str, Any], name: str) -> dict[str, Any]:
    value = json.loads(check(config[name]).read_text())
    if not isinstance(value, dict):
        raise EvaluationPhaseError(f"{name} metadata is not an object")
    return value


def validate_acceptance(
    config: Mapping[str, Any],
    prefix: str,
    schema_prefix: str,
    verdict: str,
    physical_verdict: str,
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
        or physical.get("verdict") != physical_verdict
        or physical.get("config", {}).get("sha256") != result.get("config_sha256")
        or not same_content(physical.get("result"), config[prefix + "_result"])
        or physical.get("strict_zero_cleanup") is not True
        or physical.get("contains_tensors") is not False
    ):
        raise EvaluationPhaseError(f"{prefix} lacks accepted physical closure")
    for value in (accepted, result, physical):
        _false(value, prefix)
    return result, physical


def validate_flags(record: Mapping[str, Any], label: str) -> None:
    _false(record, label)


def validate_measurement_row(
    row: Mapping[str, Any], expected_case: Mapping[str, Any], expected_donor: str
) -> None:
    expected_keys = {"case_id", "article_sha256", "bucket", "parity", "arms", *FLAGS}
    if set(row) != expected_keys:
        raise EvaluationPhaseError("measurement row fields changed")
    if (
        row.get("case_id") != expected_case.get("id")
        or row.get("article_sha256") != expected_case.get("article_sha256")
        or row.get("bucket") != expected_case.get("prefix_bucket")
        or set(row.get("arms", {}))
        != {
            "native_cached",
            "mapped_correct_source",
            "physical_source_zero",
            "within_bucket_wrong_source",
            "seeded_untrained",
        }
    ):
        raise EvaluationPhaseError("measurement row provenance changed")
    parity = row["parity"]
    if (
        set(parity) != {"kl", "nll_delta", "argmax_matches", "passed"}
        or parity.get("passed") is not True
        or abs(float(parity.get("kl", float("inf")))) > 1e-5
        or abs(float(parity.get("nll_delta", float("inf")))) > 1e-4
        or parity.get("argmax_matches") != 64
    ):
        raise EvaluationPhaseError("measurement parity changed")
    for arm, value in row["arms"].items():
        if set(value) != {"kl", "nll_delta", "evidence"}:
            raise EvaluationPhaseError(f"{arm} fields changed")
        for metric in (value["kl"], value["nll_delta"]):
            if (
                isinstance(metric, bool)
                or not isinstance(metric, (int, float))
                or not math.isfinite(metric)
            ):
                raise EvaluationPhaseError(f"{arm} metric changed")
        if value["kl"] < -1e-5:
            raise EvaluationPhaseError(f"{arm} KL changed")
    case_id = str(expected_case["id"])
    native_evidence = row["arms"]["native_cached"]["evidence"]
    if set(native_evidence) != {
        "frozen_native_reference",
        "prefix_proof",
        "prefix_trace",
        "suffix_proof",
        "suffix_trace",
    }:
        raise EvaluationPhaseError("native evidence fields changed")
    native_proof = native_evidence["suffix_proof"]
    target_ids = native_proof.get("target_ids")
    target_sha = native_proof.get("target_ids_sha256")
    if (
        not isinstance(target_ids, list)
        or len(target_ids) != 64
        or any(
            isinstance(token, bool) or not isinstance(token, int)
            for token in target_ids
        )
        or not isinstance(target_sha, str)
        or len(target_sha) != 64
    ):
        raise EvaluationPhaseError("native target-token proof changed")
    for arm in (
        "mapped_correct_source",
        "physical_source_zero",
        "within_bucket_wrong_source",
        "seeded_untrained",
    ):
        evidence = row["arms"][arm]["evidence"]
        if set(evidence) != {
            "control_proof",
            "source_case_id",
            "suffix_proof",
            "suffix_trace",
        }:
            raise EvaluationPhaseError(f"{arm} evidence fields changed")
        proof = evidence["suffix_proof"]
        trace = evidence["suffix_trace"]
        if (
            proof.get("execution_kind") != "cached_suffix"
            or proof.get("input_tokens") != 64
            or proof.get("scored_tokens") != 64
            or proof.get("target_ids") != target_ids
            or proof.get("target_ids_sha256") != target_sha
            or not isinstance(trace, list)
            or len(trace) != 1
            or trace[0].get("purpose") != arm
            or trace[0].get("cache_present") is not True
            or trace[0].get("prefix_tokens_forwarded") != 0
            or trace[0].get("generated_native_prefix") is not False
            or trace[0].get("used_native_prefix") is not False
            or trace[0].get("model_artifacts_sha256") != TARGET_ARTIFACT
        ):
            raise EvaluationPhaseError(f"{arm} source-only suffix proof changed")
    for arm in ("mapped_correct_source", "seeded_untrained"):
        evidence = row["arms"][arm]["evidence"]
        control = evidence["control_proof"]
        if (
            evidence.get("source_case_id") != case_id
            or control.get("control") != "correct_source"
            or control.get("recipient_case_id") != case_id
            or control.get("source_case_id") != case_id
        ):
            raise EvaluationPhaseError(f"{arm} source provenance changed")
    zero = row["arms"]["physical_source_zero"]["evidence"]
    zero_control = zero["control_proof"]
    if (
        zero.get("source_case_id") != case_id
        or zero_control.get("control") != "physical_pre_adapter_source_zero"
        or zero_control.get("recipient_case_id") != case_id
        or zero_control.get("source_case_id") != case_id
        or zero_control.get("applied_before_adapter") is not True
        or zero_control.get("method") != "zeros_like_float32"
        or zero_control.get("dtype") != "float32"
        or zero_control.get("nonzero_values") != 0
        or zero_control.get("input_mutated") is not False
    ):
        raise EvaluationPhaseError("physical source-zero proof changed")
    wrong = row["arms"]["within_bucket_wrong_source"]["evidence"]
    wrong_control = wrong["control_proof"]
    source_tokens = wrong_control.get("source_tokens")
    target_source_tokens = wrong_control.get("target_source_tokens")
    source_shape = wrong_control.get("source_shape")
    result_shape = wrong_control.get("result_shape")
    geometry_matches = source_tokens == target_source_tokens
    alignment_valid = (
        wrong_control.get("method") == "identity_clone"
        and wrong_control.get("align_corners") is None
        and source_shape == result_shape
        if geometry_matches
        else wrong_control.get("method") == "linear_interpolate_align_corners_false"
        and wrong_control.get("align_corners") is False
    )
    if (
        expected_donor == case_id
        or wrong.get("source_case_id") != expected_donor
        or wrong_control.get("control") != "mismatched_shuffled_source"
        or wrong_control.get("recipient_case_id") != case_id
        or wrong_control.get("source_case_id") != expected_donor
        or wrong_control.get("wrong_source_case_id") != expected_donor
        or wrong_control.get("alignment_geometry_case_id") != case_id
        or wrong_control.get("dtype") != "float32"
        or isinstance(source_tokens, bool)
        or not isinstance(source_tokens, int)
        or source_tokens <= 0
        or isinstance(target_source_tokens, bool)
        or not isinstance(target_source_tokens, int)
        or target_source_tokens <= 0
        or source_shape
        != [DIMENSIONS["source_layers"], source_tokens, DIMENSIONS["source_width"]]
        or result_shape
        != [
            DIMENSIONS["source_layers"],
            target_source_tokens,
            DIMENSIONS["source_width"],
        ]
        or not alignment_valid
        or wrong_control.get("input_mutated") is not False
    ):
        raise EvaluationPhaseError("wrong-source provenance changed")
    _false(row, "measurement row")


def validate_checkpoint_receipt(
    receipt: Mapping[str, Any], expected: Mapping[str, Any]
) -> None:
    if set(receipt) != {"schema", "before", "after", "unchanged", *FLAGS}:
        raise EvaluationPhaseError("checkpoint receipt fields changed")
    if (
        receipt.get("schema")
        != "qwen-granite-repeat-pass-bridge-evaluation-checkpoint-identities/v1"
        or receipt.get("before") != expected
        or receipt.get("after") != expected
        or receipt.get("unchanged") is not True
    ):
        raise EvaluationPhaseError("checkpoint receipt changed")
    _false(receipt, "checkpoint receipt")


def validate_tensor_inventory(
    inventory: Mapping[str, Any], inputs: Mapping[str, Any]
) -> None:
    expected_keys = {
        "schema",
        "source_records",
        "native_records",
        "checkpoint_records",
        "historical_tensor_files",
        "source_files_loaded",
        "source_files_metadata_only",
        "native_files_loaded",
        "checkpoint_files_loaded",
        "historical_files_hashed",
        "historical_files_copied",
        "historical_files_transported",
        "new_tensor_files",
        *FLAGS,
    }
    if set(inventory) != expected_keys:
        raise EvaluationPhaseError("tensor inventory fields changed")
    if (
        inventory.get("schema")
        != "qwen-granite-repeat-pass-bridge-evaluation-tensor-inventory/v1"
        or inventory.get("source_records")
        != [r["file"] for r in inputs["dev_source_records"]]
        or inventory.get("native_records")
        != [r["file"] for r in inputs["native_records"]]
        or inventory.get("checkpoint_records")
        != [
            inputs["checkpoint_stats"]["current_endpoint_00576_checkpoint"],
            inputs["checkpoint_stats"]["seeded_untrained_checkpoint"],
        ]
        or inventory.get("historical_tensor_files") != 130
        or inventory.get("source_files_loaded") != 64
        or inventory.get("source_files_metadata_only") != 64
        or inventory.get("native_files_loaded") != 64
        or inventory.get("checkpoint_files_loaded") != 2
        or any(
            inventory.get(k) != 0
            for k in (
                "historical_files_hashed",
                "historical_files_copied",
                "historical_files_transported",
                "new_tensor_files",
            )
        )
    ):
        raise EvaluationPhaseError("tensor inventory changed")
    _false(inventory, "tensor inventory")


def validate_resource_receipts(
    rows: list[Mapping[str, Any]], config: Mapping[str, Any], pid: int
) -> None:
    expected = [
        "target-model-loaded",
        "historical-native-validated",
        f"candidate-{LABEL}-loaded",
    ]
    expected += [f"case-dev-{LABEL}-{i}" for i in range(1, 65)]
    expected += [f"candidate-{LABEL}-complete", "completed"]
    if len(rows) != 69 or [r.get("stage") for r in rows] != expected:
        raise EvaluationPhaseError("resource stage sequence changed")
    for row in rows:
        required = {
            "stage",
            "gpu",
            "host_memory",
            "processes",
            "own_bytes",
            "free_disk_bytes",
            "unix",
            "allocated_bytes",
            "reserved_bytes",
            "peak_allocated_bytes",
            "peak_reserved_bytes",
        }
        if (
            set(row) != required
            or row.get("gpu", {}).get("uuid") != config["cuda"]["gpu_uuid"]
        ):
            raise EvaluationPhaseError("resource row fields changed")
        ints = [
            row.get("own_bytes"),
            row.get("free_disk_bytes"),
            row.get("allocated_bytes"),
            row.get("reserved_bytes"),
            row.get("peak_allocated_bytes"),
            row.get("peak_reserved_bytes"),
            row.get("host_memory", {}).get("available_bytes"),
            row.get("host_memory", {}).get("process_rss_bytes"),
            row.get("gpu", {}).get("free_bytes"),
            row.get("gpu", {}).get("total_bytes"),
        ]
        if any(isinstance(v, bool) or not isinstance(v, int) or v < 0 for v in ints):
            raise EvaluationPhaseError("resource value changed")
        if (
            row["own_bytes"] > config["cuda"]["process_ceiling_bytes"]
            or row["peak_allocated_bytes"] > config["cuda"]["allocator_limit_bytes"]
            or row["peak_reserved_bytes"] > config["cuda"]["allocator_limit_bytes"]
            or row["host_memory"]["process_rss_bytes"]
            > config["cuda"]["process_rss_ceiling_bytes"]
            or row["host_memory"]["available_bytes"]
            < config["cuda"]["minimum_host_available_bytes"]
            or {p.get("pid") for p in row["processes"]} != {pid}
            or sum(p.get("used_bytes", -1) for p in row["processes"])
            != row["own_bytes"]
        ):
            raise EvaluationPhaseError("resource contract changed")


def _same_stat(left: Mapping[str, Any], right: Mapping[str, Any]) -> bool:
    return dict(left) == dict(right)


def validate_prerequisites(config: Mapping[str, Any]) -> dict[str, Any]:
    prospective = read_bound(config, "prospective_inputs")
    approval = read_bound(config, "plan_approval")
    if (
        prospective.get("schema")
        != "qwen-granite-repeat-pass-bridge-prospective-inputs/v1"
        or prospective.get("state") != "PROSPECTIVE_PLAN_ONLY_EXECUTION_BLOCKED"
        or prospective.get("fixed_evaluation", {}).get("candidate_order") != [LABEL]
        or prospective.get("fixed_evaluation", {}).get("cases") != 64
        or prospective.get("fixed_evaluation", {}).get("rows") != 64
        or prospective.get("historical_tensor_policy", {}).get(
            "historical_tensor_files"
        )
        != 130
        or prospective.get("historical_tensor_policy", {}).get("checkpoint_files") != 2
        or prospective.get("historical_tensor_policy", {}).get(
            "content_hashes_computed"
        )
        != 0
        or approval.get("schema")
        != "qwen-granite-repeat-pass-bridge-prospective-plan-review/v1"
        or approval.get("verdict") != "APPROVE_FIXED_REPEAT_PASS_BRIDGE_PLAN"
        or approval.get("approved") is not True
        or not same_content(approval.get("plan"), config["plan"])
        or not same_content(
            approval.get("prospective_inputs"), config["prospective_inputs"]
        )
    ):
        raise EvaluationPhaseError("prospective bridge contract changed")
    _false(prospective, "prospective inputs")
    _false(approval, "plan approval")

    cases = read_bound(config, "fresh_dev_cases")
    acceptance = read_bound(config, "fresh_dev_acceptance")
    dev = cases.get("cases")
    ids = cases.get("case_ids")
    donors = cases.get("wrong_source_ids")
    if (
        cases.get("schema") != "qwen-granite-repeat-pass-fresh-dev-preparation/v1"
        or not isinstance(dev, list)
        or len(dev) != 64
        or not isinstance(ids, list)
        or ids != [c.get("id") for c in dev]
        or len(set(ids or [])) != 64
        or cases.get("case_ids_sha256") != canonical(ids)
        or not isinstance(donors, dict)
        or set(donors) != set(ids)
        or acceptance.get("schema")
        != "qwen-granite-repeat-pass-fresh-dev-independent-acceptance/v1"
        or acceptance.get("verdict") != "ACCEPT_FROZEN_FRESH_DEV_COHORT"
        or acceptance.get("approved") is not True
        or acceptance.get("cases") != 64
        or acceptance.get("ordered_case_ids_sha256") != canonical(ids)
        or acceptance.get("final_dev_frozen") is not True
        or not same_content(acceptance.get("candidate"), config["fresh_dev_cases"])
    ):
        raise EvaluationPhaseError("accepted bridge DEV64 changed")
    by_id = {str(case["id"]): case for case in dev}
    for case_id, donor_id in donors.items():
        case = by_id[str(case_id)]
        donor = by_id.get(str(donor_id))
        if (
            donor is None
            or donor_id == case_id
            or donor.get("article_sha256") == case.get("article_sha256")
            or donor.get("prefix_bucket") != case.get("prefix_bucket")
        ):
            raise EvaluationPhaseError("accepted DEV donor plan changed")
    _false(cases, "fresh DEV")
    _false(acceptance, "fresh DEV acceptance")

    capture_result, capture_physical = validate_acceptance(
        config,
        "dev_capture",
        "qwen-granite-repeat-pass-source-capture",
        "ACCEPT_VALID_REPEAT_PASS_SOURCE_CAPTURE_PHASE",
        "PASS_REPEAT_PASS_SOURCE_CAPTURE_PHYSICAL_CLOSURE",
    )
    source_manifest = read_bound(config, "dev_source_manifest")
    source_records = source_manifest.get("records")
    if (
        capture_result.get("total_cases") != 64
        or capture_result.get("training_cases") != 0
        or capture_result.get("dev_cases") != 64
        or capture_result.get("source_only") is not True
        or not same_content(
            capture_result.get("combined_manifest"), config["dev_source_manifest"]
        )
        or capture_physical.get("new_tensor_files_rehashed") != 64
        or capture_physical.get("historical_files_rehashed") != 0
        or source_manifest.get("schema")
        != "qwen-granite-repeat-pass-source-combined-manifest/v1"
        or not isinstance(source_records, list)
        or len(source_records) != 64
        or [r.get("case_id") for r in source_records] != ids
        or capture_physical.get("new_tensor_bindings")
        != [r.get("file") for r in source_records]
    ):
        raise EvaluationPhaseError("accepted DEV source capture changed")
    for record in source_records:
        if stat_identity(stat_check(record["file"])) != record.get("stat_identity"):
            raise EvaluationPhaseError("DEV source stat identity changed")

    eval_config = read_bound(config, "repeat_evaluation_config")
    eval_result = read_bound(config, "repeat_evaluation_result")
    eval_physical = read_bound(config, "repeat_evaluation_physical_closure")
    eval_acceptance = read_bound(config, "repeat_evaluation_acceptance")
    if (
        eval_config.get("schema") != "qwen-granite-repeat-pass-evaluation-config/v1"
        or eval_result.get("schema") != "qwen-granite-repeat-pass-evaluation-result/v1"
        or eval_result.get("evaluation_rows") != 256
        or eval_result.get("training_performed") is not False
        or eval_acceptance.get("schema")
        != "qwen-granite-repeat-pass-evaluation-independent-acceptance/v1"
        or eval_acceptance.get("verdict") != "ACCEPT_VALID_REPEAT_PASS_EVALUATION_PHASE"
        or eval_acceptance.get("approved") is not True
        or not same_content(
            eval_acceptance.get("result"), config["repeat_evaluation_result"]
        )
        or not same_content(
            eval_acceptance.get("physical_closure"),
            config["repeat_evaluation_physical_closure"],
        )
        or eval_physical.get("schema")
        != "qwen-granite-repeat-pass-evaluation-physical-closure/v1"
        or eval_physical.get("verdict")
        != "PASS_REPEAT_PASS_EVALUATION_PHYSICAL_CLOSURE"
        or eval_physical.get("strict_zero_cleanup") is not True
        or eval_physical.get("contains_tensors") is not False
        or eval_physical.get("source_files_statted") != 128
        or eval_physical.get("historical_source_files_rehashed") != 0
        or eval_physical.get("historical_native_files_rehashed") != 0
        or eval_physical.get("historical_checkpoint_files_rehashed") != 0
    ):
        raise EvaluationPhaseError("accepted repeat evaluation changed")
    for value in (eval_result, eval_physical, eval_acceptance):
        _false(value, "repeat evaluation")
    accepted_rows = eval_result.get("rows_by_scope", {}).get("dev", {})
    if set(accepted_rows) != {"accepted_endpoint_01536", "repeat_pass_endpoint_02496"}:
        raise EvaluationPhaseError("accepted DEV candidate inventory changed")
    for label, expected_hash in (
        (
            "accepted_endpoint_01536",
            "5b5b549be2ae65bc97119072845c788b688d2c106b63eb92599b438576c06c30",
        ),
        (
            "repeat_pass_endpoint_02496",
            "4daa25b7124a45e09dafb6d96fac82354b0ef7933e56e3711479df691fb07bd1",
        ),
    ):
        rowset = accepted_rows[label]
        if (
            rowset.get("rows") != 64
            or rowset.get("case_ids") != ids
            or rowset.get("measurements", {}).get("sha256") != expected_hash
        ):
            raise EvaluationPhaseError("accepted DEV rows changed")
        check(rowset["measurements"])

    native_manifest = read_bound(config, "dev_native_references")
    native_frozen = read_bound(config, "dev_native_references_frozen")
    native_records = native_manifest.get("records")
    native_stats = eval_physical.get("native_reference_stat_identities")
    if (
        not same_content(
            eval_result.get("native_references", {}).get("dev"),
            config["dev_native_references"],
        )
        or not same_content(
            eval_result.get("native_references_frozen"),
            config["dev_native_references_frozen"],
        )
        or not isinstance(native_records, list)
        or len(native_records) != 64
        or [r.get("case_id") for r in native_records] != ids
        or not isinstance(native_stats, list)
        or len(native_stats) != 64
        or [r.get("file", {}).get("path") for r in native_records]
        != [r.get("path") for r in native_stats]
        or eval_physical.get("native_reference_bindings")
        != [r.get("file") for r in native_records]
        or native_frozen.get("cases") != 64
        or native_frozen.get("candidate_evaluation_observed") is not False
    ):
        raise EvaluationPhaseError("accepted DEV native references changed")
    for record, accepted_stat in zip(native_records, native_stats, strict=True):
        if stat_identity(stat_check(record["file"])) != accepted_stat:
            raise EvaluationPhaseError("DEV native stat identity changed")

    training_result, training_physical = validate_acceptance(
        config,
        "endpoint_00576_training",
        "qwen-granite-coverage-extension-training",
        "ACCEPT_VALID_COVERAGE_EXTENSION_TRAINING_PHASE",
        "PASS_COVERAGE_EXTENSION_TRAINING_PHYSICAL_CLOSURE",
    )
    metadata = read_bound(config, "current_endpoint_00576_metadata")
    frozen = read_bound(config, "endpoint_00576_frozen")
    expected_checkpoint = config["current_endpoint_00576_checkpoint"]
    if (
        training_result.get("schema")
        != "qwen-granite-coverage-extension-training-result/v1"
        or training_physical.get("new_endpoint_files_rehashed") != 1
        or training_physical.get("endpoint") != expected_checkpoint
        or metadata.get("schema")
        != "qwen-granite-coverage-extension-training-checkpoint/v1"
        or metadata.get("label") != "endpoint-00576"
        or metadata.get("step") != 576
        or metadata.get("checkpoint") != expected_checkpoint
        or metadata.get("dimensions") != DIMENSIONS
        or metadata.get("mapping") != "normalized_depth"
        or metadata.get("objective") != "pure_kl"
        or metadata.get("seed") != SEED
        or tuple(
            metadata.get(k)
            for k in (
                "prior_updates",
                "added_updates",
                "cumulative_updates",
                "optimizer_steps",
            )
        )
        != (64, 512, 576, 512)
        or metadata.get("fresh_optimizer") is not True
        or metadata.get("optimizer_state_resumed") is not False
        or not same_content(
            training_result.get("endpoint"), config["current_endpoint_00576_metadata"]
        )
        or frozen.get("schema")
        != "qwen-granite-coverage-extension-training-endpoint-frozen/v1"
        or frozen.get("cumulative_updates") != 576
        or frozen.get("evaluation_observed") is not False
        or not same_content(
            frozen.get("endpoint"), config["current_endpoint_00576_metadata"]
        )
    ):
        raise EvaluationPhaseError("step-576 endpoint lineage changed")
    for value in (metadata, frozen):
        _false(value, "step-576 endpoint")

    seeded_metadata = read_bound(config, "seeded_untrained_metadata")
    seeded_identity = read_bound(config, "accepted_seeded_control_identity")
    accepted_checkpoints = read_bound(config, "accepted_checkpoint_identities")
    accepted_inventory = read_bound(config, "accepted_tensor_inventory")
    seeded_stat = seeded_identity.get("accepted")
    if (
        seeded_metadata.get("schema") != "qwen-granite-adapter-fit-checkpoint/v1"
        or seeded_metadata.get("label") != "seeded-untrained"
        or seeded_metadata.get("step") != 0
        or seeded_metadata.get("checkpoint") != config["seeded_untrained_checkpoint"]
        or seeded_stat
        != accepted_checkpoints.get("before", {}).get("seeded_untrained_checkpoint")
        or seeded_stat
        != accepted_checkpoints.get("after", {}).get("seeded_untrained_checkpoint")
        or seeded_stat not in eval_physical.get("checkpoint_stat_identities", [])
        or accepted_checkpoints.get("unchanged") is not True
        or accepted_inventory.get("files") != 64
    ):
        raise EvaluationPhaseError("seeded checkpoint identity changed")
    for value in (
        seeded_metadata,
        seeded_identity,
        accepted_checkpoints,
        accepted_inventory,
    ):
        _false(value, "historical identity")

    checkpoint_stats = {
        "current_endpoint_00576_checkpoint": training_physical.get("endpoint_stat"),
        "seeded_untrained_checkpoint": seeded_stat,
    }
    for key, expected in checkpoint_stats.items():
        if stat_identity(stat_check(config[key])) != expected:
            raise EvaluationPhaseError("historical checkpoint stat identity changed")

    model_manifest = read_bound(config, "accepted_target_model_manifest")
    if (
        eval_result.get("model_before", {}).get("sha256")
        != config["accepted_target_model_manifest"]["sha256"]
        or eval_result.get("model_after", {}).get("sha256")
        != config["accepted_target_model_manifest"]["sha256"]
    ):
        raise EvaluationPhaseError("accepted target manifest changed")
    _false(model_manifest, "target manifest") if all(
        k in model_manifest for k in FLAGS
    ) else None

    return {
        "dev_cases": dev,
        "dev_ids": ids,
        "donor": donors,
        "dev_source_records": source_records,
        "source_by_id": {r["case_id"]: r for r in source_records},
        "native_records": native_records,
        "native_stats": native_stats,
        "checkpoint_stats": checkpoint_stats,
        "accepted_model_manifest": model_manifest,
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
        or set(config.get("helpers", {})) != HELPERS
        or set(config.get("code", {})) != {"driver", "launcher", "collector"}
    ):
        raise EvaluationPhaseError("fixed bridge contract changed")
    for key in METADATA_KEYS:
        if key in {"output_root", "code", "helpers", "manifest"}:
            continue
        check(config[key])
    check(config["manifest"])
    for record in [*config["helpers"].values(), *config["code"].values()]:
        check(record)
    for key in ("current_endpoint_00576_checkpoint", "seeded_untrained_checkpoint"):
        stat_check(config[key])
    if check(config["code"]["driver"]).resolve() != Path(__file__).resolve():
        raise EvaluationPhaseError("active driver is not bound")
    if (
        config.get("output_root")
        != "/home/ubuntu/model-mesh-20260926/qwen-granite-repeat-pass-bridge-v1/evaluation-v1/attempt-v1"
    ):
        raise EvaluationPhaseError("bridge output root changed")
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
        "historical_tensor_files": 130,
        "new_tensor_files": 0,
        "disk_reserve_bytes": 30 << 30,
    }:
        raise EvaluationPhaseError("tensor budget changed")
    return validate_prerequisites(config)


def _fd_identity(fd: int, path: Path) -> dict[str, Any]:
    s = os.fstat(fd)
    return {
        "path": str(path),
        "bytes": s.st_size,
        "device": s.st_dev,
        "inode": s.st_ino,
        "mtime_ns": s.st_mtime_ns,
    }


def load_historical(
    path_value: Mapping[str, Any], accepted_stat: Mapping[str, Any], torch: Any
) -> Any:
    path = stat_check(path_value)
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(path, flags)
    try:
        before = _fd_identity(fd, path)
        if before != accepted_stat or stat_identity(path) != accepted_stat:
            raise EvaluationPhaseError("historical tensor stat bracket changed")
        with os.fdopen(os.dup(fd), "rb") as stream:
            payload = torch.load(stream, map_location="cpu", weights_only=True)
        if (
            _fd_identity(fd, path) != accepted_stat
            or stat_identity(path) != accepted_stat
        ):
            raise EvaluationPhaseError("historical tensor changed during load")
        return payload
    finally:
        os.close(fd)


def load_source(record: Mapping[str, Any], torch: Any) -> Mapping[str, Any]:
    payload = load_historical(record["file"], record["stat_identity"], torch)
    source = payload.get("source")
    if (
        payload.get("schema") != "qwen-granite-repeat-pass-source-capture/v1"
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
    inputs: Mapping[str, Any],
    label: str,
    mods: Mapping[str, Any],
    torch: Any,
    roster: Any,
) -> Any:
    key, metadata_key, schema, wanted, step = {
        LABEL: (
            "current_endpoint_00576_checkpoint",
            "current_endpoint_00576_metadata",
            "qwen-granite-coverage-extension-training-checkpoint/v1",
            "endpoint-00576",
            576,
        ),
        "seeded_untrained": (
            "seeded_untrained_checkpoint",
            "seeded_untrained_metadata",
            "qwen-granite-adapter-fit-checkpoint/v1",
            "seeded-untrained",
            0,
        ),
    }[label]
    adapter_class = mods["selected_layer_training"].mapped_adapter_class(
        mods["mesh_adapter"].PositionAwareAdapter, "normalized_depth", torch
    )
    adapter = adapter_class(**DIMENSIONS).to(device="cpu", dtype=torch.float32)
    payload = load_historical(config[key], inputs["checkpoint_stats"][key], torch)
    if (
        payload.get("schema") != schema
        or payload.get("objective") != "pure_kl"
        or payload.get("label") != wanted
        or payload.get("step") != step
        or payload.get("dimensions") != DIMENSIONS
        or payload.get("mapping") != "normalized_depth"
        or payload.get("seed") != SEED
        or not isinstance(payload.get("state_dict"), Mapping)
    ):
        raise EvaluationPhaseError(f"{label} checkpoint payload changed")
    if label == LABEL and any(
        payload.get(k) != v
        for k, v in {
            "prior_updates": 64,
            "added_updates": 512,
            "cumulative_updates": 576,
            "optimizer_steps": 512,
            "fresh_optimizer": True,
            "optimizer_state_resumed": False,
        }.items()
    ):
        raise EvaluationPhaseError("step-576 optimizer lineage changed")
    adapter.load_state_dict(payload["state_dict"], strict=True)
    adapter.to("cuda:0", dtype=torch.float32).eval().requires_grad_(False)
    metadata = json.loads(check(config[metadata_key]).read_text())
    observed = mods["fit_probe"]._manifest(torch, roster, adapter)
    matches = (
        same_manifest_after_cpu_to_cuda(metadata["adapter_manifest"], observed)
        if label == "seeded_untrained"
        else observed == metadata["adapter_manifest"]
    )
    if not matches:
        raise EvaluationPhaseError(f"{label} adapter manifest changed")
    return adapter


def historical_native_references(
    inputs: Mapping[str, Any], torch: Any
) -> dict[str, Any]:
    refs = {}
    for record, accepted_stat in zip(
        inputs["native_records"], inputs["native_stats"], strict=True
    ):
        payload = load_historical(record["file"], accepted_stat, torch)
        logits = payload.get("logits")
        if (
            payload.get("case_id") != record.get("case_id")
            or getattr(logits, "ndim", None) != 3
            or list(logits.shape) != record.get("shape")
            or str(logits.dtype) != record.get("dtype")
            or not bool(torch.isfinite(logits).all())
            or canonical(payload.get("target_ids")) != record.get("target_ids_sha256")
        ):
            raise EvaluationPhaseError("historical native payload changed")
        refs[str(record["case_id"])] = {**dict(record), "logits": logits}
    if set(refs) != set(inputs["dev_ids"]):
        raise EvaluationPhaseError("historical native cases changed")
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
            validate_measurement_row(row, case, str(wrong_id))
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
    if len(rows) != 64 or [row["case_id"] for row in rows] != [
        case["id"] for case in scope_inputs["cases"]
    ]:
        raise EvaluationPhaseError("candidate row inventory changed")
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
    if output != Path(str(config["output_root"])) / "run-v1":
        raise EvaluationPhaseError("bridge run output changed")
    prepare_output(output)
    run = output
    write(
        run / "RUN.json",
        {
            "schema": "qwen-granite-repeat-pass-bridge-evaluation-run/v1",
            "pid": os.getpid(),
            "started_unix": time.time(),
            "config_sha256": claimed,
            "worker_id": "gh200",
        },
    )
    mods = load_helpers(config)
    admission = observe_resources(config, admission=True)
    write(
        run / "admission.json",
        {
            "schema": "qwen-granite-repeat-pass-bridge-evaluation-admission/v1",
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
            "schema": "qwen-granite-repeat-pass-bridge-evaluation-runtime-controls/v1",
            "seed": SEED,
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"],
            "cublas_workspace_config": os.environ["CUBLAS_WORKSPACE_CONFIG"],
            "matmul_allow_tf32": False,
            "cudnn_allow_tf32": False,
            **FLAGS,
        },
    )
    resources_path = run / "resources.jsonl"
    evaluation = run / "evaluation"
    evaluation.mkdir()
    runtime = adapter = untrained = None
    primary = None
    checkpoint_before = {
        k: stat_identity(stat_check(config[k])) for k in inputs["checkpoint_stats"]
    }
    if checkpoint_before != inputs["checkpoint_stats"]:
        raise EvaluationPhaseError("checkpoint stat anchors changed")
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
        append(resources_path, resource_row(config, torch, "target-model-loaded"))
        native = historical_native_references(inputs, torch)
        append(
            resources_path, resource_row(config, torch, "historical-native-validated")
        )
        untrained = load_adapter(
            config, inputs, "seeded_untrained", mods, torch, roster
        )
        untrained_before = mods["fit_probe"]._manifest(torch, roster, untrained)
        untrained_before_binding = write(
            evaluation / "seeded-untrained-before.json", untrained_before
        )
        adapter = load_adapter(config, inputs, LABEL, mods, torch, roster)
        append(resources_path, resource_row(config, torch, f"candidate-{LABEL}-loaded"))
        scope_inputs = {
            "cases": inputs["dev_cases"],
            "source_by_id": inputs["source_by_id"],
            "donor": inputs["donor"],
            "selection": None,
        }
        eval_inputs = {"scopes": {"dev": scope_inputs}}
        candidate = evaluate_candidate(
            "dev",
            LABEL,
            adapter,
            untrained,
            runtime,
            config,
            eval_inputs,
            native,
            evaluation,
            mods,
            torch,
            resources_path,
            roster,
        )
        adapter.to("cpu")
        adapter = None
        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        append(
            resources_path, resource_row(config, torch, f"candidate-{LABEL}-complete")
        )
        untrained_after = mods["fit_probe"]._manifest(torch, roster, untrained)
        if untrained_after != untrained_before:
            raise EvaluationPhaseError("seeded control changed")
        untrained_after_binding = write(
            evaluation / "seeded-untrained-after.json", untrained_after
        )
        model_after = mods["fit_probe"]._manifest(torch, roster, runtime.model)
        if model_after != model_before:
            raise EvaluationPhaseError("Granite model changed")
        write(run / "model-after.json", model_after)
        append(resources_path, resource_row(config, torch, "completed"))
        untrained.to("cpu")
        untrained = None
        gc.collect()
        cleanup = mods["fit_probe"]._cleanup(
            torch, roster, runtime, run / "cleanup.json"
        )
        runtime = None
        if (
            cleanup.get("allocated_bytes") != 0
            or cleanup.get("reserved_bytes") != 0
            or cleanup.get("strict_zero") is not True
        ):
            raise EvaluationPhaseError("strict-zero cleanup changed")
        checkpoint_after = {
            k: stat_identity(stat_check(config[k])) for k in checkpoint_before
        }
        receipt = {
            "schema": "qwen-granite-repeat-pass-bridge-evaluation-checkpoint-identities/v1",
            "before": checkpoint_before,
            "after": checkpoint_after,
            "unchanged": checkpoint_after == checkpoint_before,
            **FLAGS,
        }
        validate_checkpoint_receipt(receipt, inputs["checkpoint_stats"])
        checkpoint_binding = write(run / "checkpoint-identities.json", receipt)
        inventory = {
            "schema": "qwen-granite-repeat-pass-bridge-evaluation-tensor-inventory/v1",
            "source_records": [r["file"] for r in inputs["dev_source_records"]],
            "native_records": [r["file"] for r in inputs["native_records"]],
            "checkpoint_records": [
                inputs["checkpoint_stats"]["current_endpoint_00576_checkpoint"],
                inputs["checkpoint_stats"]["seeded_untrained_checkpoint"],
            ],
            "historical_tensor_files": 130,
            "source_files_loaded": 64,
            "source_files_metadata_only": 64,
            "native_files_loaded": 64,
            "checkpoint_files_loaded": 2,
            "historical_files_hashed": 0,
            "historical_files_copied": 0,
            "historical_files_transported": 0,
            "new_tensor_files": 0,
            **FLAGS,
        }
        validate_tensor_inventory(inventory, inputs)
        inventory_binding = write(run / "tensor-inventory.json", inventory)
        resource_rows = [
            json.loads(line) for line in resources_path.read_text().splitlines()
        ]
        validate_resource_receipts(resource_rows, config, os.getpid())
        result = {
            "schema": RESULT_SCHEMA,
            "config_sha256": claimed,
            "cases": 64,
            "evaluation_rows": 64,
            "evaluation": {LABEL: candidate},
            "frozen_cases": {"dev": [dict(c) for c in inputs["dev_cases"]]},
            "historical_native_references": dict(config["dev_native_references"]),
            "historical_native_references_frozen": dict(
                config["dev_native_references_frozen"]
            ),
            "tensor_inventory": inventory_binding,
            "checkpoint_identities": checkpoint_binding,
            "seeded_untrained_before": untrained_before_binding,
            "seeded_untrained_after": untrained_after_binding,
            "seeded_untrained_frozen": True,
            "resources": binding(resources_path),
            "model_before": binding(run / "model-before.json"),
            "model_after": binding(run / "model-after.json"),
            "cleanup": binding(run / "cleanup.json"),
            "strict_zero": cleanup["strict_zero"],
            "training_performed": False,
            "data_selection_performed": False,
            "source_capture_performed": False,
            "native_reference_creation_performed": False,
            "dev_evaluation_performed": True,
            **FLAGS,
        }
        rb = write(run / "result.json", result)
        write(
            run / "WORK-COMPLETE.json",
            {
                "schema": "qwen-granite-repeat-pass-bridge-evaluation-work-complete/v1",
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
        "schema": CPU_SCHEMA,
        "config_sha256": claimed,
        "cpu_validation_passed": True,
        "cases_verified": 64,
        "source_files_statted": 64,
        "native_files_statted": 64,
        "checkpoint_files_statted": 2,
        "tensor_values_loaded": 0,
        "gpu_started": False,
        "training_performed": False,
        "data_selection_performed": False,
        "source_capture_performed": False,
        "native_reference_creation_performed": False,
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
                        "schema": "qwen-granite-repeat-pass-bridge-evaluation-failed/v1",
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
