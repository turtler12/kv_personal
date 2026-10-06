"""Metadata-only collector for the four primary-capacity feasibility probes."""

from __future__ import annotations
import argparse
import base64
import ctypes
import hashlib
import json
import math
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parent
HOST = "192.222.52.111"
PROTECTED_PID = 68068
REMOTE_ROOT = Path(
    "/home/ubuntu/model-mesh-20260926/olmo-granite-primary-capacity-v1/feasibility-source-contract-v2"
)
REMOTE_CODE = REMOTE_ROOT / "code-v1"
ATTEMPT = REMOTE_ROOT / "attempt-v1"
RUN = ATTEMPT / "run-v1"
FLAGS = {
    k: False
    for k in (
        "quality_certified",
        "qualification_allowed",
        "route_qualified",
        "promotion_allowed",
        "winner_selected",
    )
}
ARMS = (
    "fixed_primary_control",
    "independent_rank64_treatment",
    "fixed_primary_control",
    "independent_rank64_treatment",
)
BASE_PARAMETER_NAMES = (
    "encoder",
    "decoder",
    "bias",
    "residual_down",
    "residual_up",
    "film_scale_weight",
    "film_scale_bias",
    "film_shift_weight",
    "film_shift_bias",
)
EXTREMES = ("maximum_source", "maximum_source", "maximum_target", "maximum_target")
STAGES = tuple(
    (index, stage)
    for index in range(1, 5)
    for stage in (
        "target-model-loaded",
        "first-backward-complete",
        "first-step-complete",
        "moments-resident-pass-complete",
    )
)
RUN_FILES = (
    "RUN.json",
    "admission.json",
    "runtime-controls.json",
    "resources.jsonl",
    *[f"probes/probe-{i:02d}.json" for i in range(1, 5)],
    *[f"probes/probe-{i:02d}-cleanup.json" for i in range(1, 5)],
    "result.json",
    "WORK-COMPLETE.json",
)
ALL_FILES = (
    "dispatch.json",
    "monitor-launch.json",
    "launch.json",
    "exit.json",
    "run.log",
    "monitor.log",
    *[f"run-v1/{name}" for name in RUN_FILES],
)
EXPECTED_INSTALLED = {
    "predecessor-config.json",
    "proposal.md",
    "proposal-review.json",
    "serialization-bound-amendment.md",
    "serialization-bound-review.json",
    "primary_capacity_adapter.py",
    "adapter-review.json",
    "code-review-v1.json",
    "probe_phase.py",
    "launch_feasibility.py",
    "collect_feasibility.py",
    "build_bundle.py",
    "operate.py",
    "protocol-h100-v1.json",
    "helper-predecessor_phase.py",
    "helper-primary_capacity_adapter.py",
    *{
        f"helper-{name}.py"
        for name in (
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
            "exact_zero_gate",
        )
    },
}

RESULT_SCHEMA = "olmo-granite-primary-capacity-feasibility-result/v1"
PHYSICAL_SCHEMA = "olmo-granite-primary-capacity-feasibility-physical-closure/v1"
VERDICT = "PASS_PRIMARY_CAPACITY_FEASIBILITY_PHYSICAL_CLOSURE"
PRODUCER_SHA256 = "cbf3c4b9f957b60cac852e3813790149a0e1fb7f5506672f107c55edb074d188"
CAMPAIGN = ROOT.parent.parent
TRAIN_DATA = CAMPAIGN / "olmo-granite-route-v1/data-v1/cases-v1.json"
SOURCE_MANIFEST = (
    CAMPAIGN
    / "olmo-granite-route-v1/retrieved-capture-v1/run-v1/source/combined-manifest.json"
)
INITIALIZED_METADATA = (
    CAMPAIGN
    / "olmo-granite-selected-layer-comparison-v1/initialization-trace-retry-v1/"
    "retrieved-initialization-v1/run-v1/initialization/"
    "adapter-initialized-primary-monotone.json"
)
INITIALIZATION_PHYSICAL = (
    CAMPAIGN
    / "olmo-granite-selected-layer-comparison-v1/initialization-trace-retry-v1/"
    "initialization-physical-closure-v1.json"
)


def canonical(v: Any) -> str:
    return hashlib.sha256(
        json.dumps(v, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def binding(raw: bytes, path: Path) -> dict[str, Any]:
    return {
        "path": str(path),
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def false_flags(v: Mapping[str, Any], label: str) -> None:
    if any(v.get(k) is not False for k in FLAGS):
        raise ValueError(label + " flags changed")


def finite(v: Any) -> bool:
    return not isinstance(v, bool) and isinstance(v, (int, float)) and math.isfinite(v)


def exact_binding(v: Any) -> bool:
    return (
        isinstance(v, Mapping)
        and set(v) == {"path", "bytes", "sha256"}
        and isinstance(v["path"], str)
        and type(v["bytes"]) is int
        and v["bytes"] >= 0
        and isinstance(v["sha256"], str)
        and len(v["sha256"]) == 64
    )


def same(a: Any, b: Any) -> bool:
    return (
        isinstance(a, Mapping)
        and isinstance(b, Mapping)
        and a.get("bytes") == b.get("bytes")
        and a.get("sha256") == b.get("sha256")
    )


def read_regular(path: Path) -> bytes:
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        before = os.fstat(fd)
        if not stat.S_ISREG(before.st_mode):
            raise ValueError("regular file required")
        chunks = []
        while chunk := os.read(fd, 8 << 20):
            chunks.append(chunk)
        after = os.fstat(fd)
    finally:
        os.close(fd)
    current = path.lstat()

    def ident(value: os.stat_result) -> tuple[int, int, int, int]:
        return value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns

    raw = b"".join(chunks)
    if (
        ident(before) != ident(after)
        or ident(after) != ident(current)
        or len(raw) != after.st_size
    ):
        raise ValueError("file changed during snapshot")
    return raw


def validate_gradient(v: Any, names: list[str], arm: str, pass_index: int) -> None:
    if (
        not isinstance(v, Mapping)
        or set(v) != {"parameters", "rows", "all_finite"}
        or v.get("parameters") != len(names)
        or v.get("all_finite") is not True
        or not isinstance(v.get("rows"), list)
        or len(v["rows"]) != len(names)
    ):
        raise ValueError("gradient inventory changed")
    got = []
    for row in v["rows"]:
        if (
            not isinstance(row, Mapping)
            or set(row) != {"name", "shape", "norm", "sha256", "finite"}
            or not isinstance(row["name"], str)
            or not isinstance(row["shape"], list)
            or not row["shape"]
            or any(type(x) is not int or x <= 0 for x in row["shape"])
            or not finite(row["norm"])
            or row["norm"] < 0
            or not isinstance(row["sha256"], str)
            or len(row["sha256"]) != 64
            or row["finite"] is not True
        ):
            raise ValueError("gradient proof changed")
        got.append(row["name"])
    if got != names:
        raise ValueError("gradient parameter order changed")
    if arm == "independent_rank64_treatment":
        by = {r["name"]: r for r in v["rows"]}
        if pass_index == 1 and (
            by["capacity_encoder"]["norm"] != 0 or by["capacity_decoder"]["norm"] <= 0
        ):
            raise ValueError("first capacity gradient changed")
        if pass_index == 2 and (
            by["capacity_encoder"]["norm"] <= 0 or by["capacity_decoder"]["norm"] <= 0
        ):
            raise ValueError("second capacity gradient changed")


def validate_execution(
    v: Any,
    names: list[str],
    arm: str,
    pass_index: int,
    target: Mapping[str, Any],
    pid: int,
    artifact: str,
) -> None:
    keys = {
        "objective",
        "ce",
        "kl_native_to_mapped",
        "normalized_prefix_cache_mse",
        "loss",
        "gradients",
        "input_cache_gradient_norm",
        "input_cache_gradient_tensors",
        "teacher_trace",
        "teacher_proof",
        "mapped_trace",
        "mapped_proof",
        "scored_tokens",
        "target_ids_sha256",
        "source_frozen",
        "recipient_frozen",
    }
    if pass_index == 1:
        keys.add("pre_clip_grad_norm")
    if (
        not isinstance(v, Mapping)
        or set(v) != keys
        or not finite(v["loss"])
        or v["loss"] < 0
        or v.get("objective")
        != {
            "label": "pure_kl",
            "ce_weight": 0.0,
            "kl_weight": 1.0,
            "normalized_prefix_cache_mse_weight": 0.0,
            "weight_sweep": False,
        }
        or any(
            not finite(v.get(key)) or v[key] < 0
            for key in ("ce", "kl_native_to_mapped", "normalized_prefix_cache_mse")
        )
        or v["loss"] != v["kl_native_to_mapped"]
        or not finite(v.get("input_cache_gradient_norm"))
        or v["input_cache_gradient_norm"] <= 0
        or type(v.get("input_cache_gradient_tensors")) is not int
        or v["input_cache_gradient_tensors"] <= 0
        or v["scored_tokens"] != 64
        or v["source_frozen"] is not True
        or v["recipient_frozen"] is not True
        or (
            pass_index == 1
            and (
                not finite(v.get("pre_clip_grad_norm")) or v["pre_clip_grad_norm"] <= 0
            )
        )
    ):
        raise ValueError("forward/backward proof changed")
    validate_gradient(v["gradients"], names, arm, pass_index)
    prefix_count = target.get("prefix_ids", {}).get("count")
    prefix_sha = target.get("prefix_ids", {}).get("sha256")
    continuation_sha = target.get("continuation_ids", {}).get("sha256")
    target_sha = target.get("target_ids", {}).get("sha256")
    if not isinstance(prefix_count, int) or prefix_count <= 0:
        raise ValueError("frozen target proof changed")
    for prefix, cached in (("teacher", False), ("mapped", True)):
        trace = v[prefix + "_trace"]
        proof = v[prefix + "_proof"]
        if (
            not isinstance(trace, list)
            or len(trace) != 1
            or not isinstance(trace[0], Mapping)
            or set(trace[0])
            != {
                "model_id",
                "purpose",
                "process_id",
                "input_tokens",
                "input_ids_sha256",
                "cache_present",
                "cache_seq_length",
                "prefix_tokens_forwarded",
                "generated_native_prefix",
                "used_native_prefix",
                "model_artifacts_sha256",
            }
            or not isinstance(proof, Mapping)
            or set(proof)
            != {
                "execution_kind",
                "prefix_tokens",
                "cache_tokens_consumed",
                "input_tokens",
                "consumed_input_ids",
                "input_ids_sha256",
                "target_ids",
                "target_ids_sha256",
                "scored_tokens",
            }
        ):
            raise ValueError("execution trace/proof fields changed")
        event = trace[0]
        consumed = proof["consumed_input_ids"]
        targets = proof["target_ids"]
        if (
            not isinstance(consumed, list)
            or not isinstance(targets, list)
            or any(type(x) is not int or x < 0 for x in consumed + targets)
            or len(targets) != 64
            or len(consumed) != (64 if cached else prefix_count + 64)
            or proof["input_tokens"] != len(consumed)
            or consumed[-63:] != targets[:-1]
            or canonical(consumed[-64:] + [targets[-1]]) != continuation_sha
            or canonical([consumed]) != proof["input_ids_sha256"]
            or canonical(targets) != target_sha
            or canonical([targets]) != proof["target_ids_sha256"]
            or proof["scored_tokens"] != 64
            or v["target_ids_sha256"] != target_sha
        ):
            raise ValueError("execution token proof changed")
        purpose = f"primary_capacity_{arm}_{prefix}"
        if (
            event["purpose"] != purpose
            or event["process_id"] != pid
            or event["model_id"] != "granite"
            or event["model_artifacts_sha256"] != artifact
            or event["input_ids_sha256"] != proof["input_ids_sha256"]
            or event["cache_present"] is not cached
        ):
            raise ValueError("execution trace identity changed")
        if cached:
            if (
                proof["execution_kind"] != "cached_suffix"
                or proof["prefix_tokens"] != prefix_count
                or proof["cache_tokens_consumed"] != prefix_count
                or event["input_tokens"] != 64
                or event["cache_seq_length"] != prefix_count
                or event["prefix_tokens_forwarded"] != 0
                or event["generated_native_prefix"] is not False
                or event["used_native_prefix"] is not False
            ):
                raise ValueError("mapped suffix proof changed")
        elif (
            proof["execution_kind"] != "native_full"
            or proof["prefix_tokens"] != prefix_count
            or proof["cache_tokens_consumed"] != 0
            or event["input_tokens"] != prefix_count + 64
            or event["cache_seq_length"] != 0
            or event["prefix_tokens_forwarded"] != prefix_count
            or event["generated_native_prefix"] is not True
            or event["used_native_prefix"] is not True
            or canonical(consumed[:-64]) != prefix_sha
        ):
            raise ValueError("teacher native proof changed")


def validate_optimizer(v: Any, names: list[str]) -> None:
    if (
        not isinstance(v, Mapping)
        or set(v) != {"expected_step", "parameters", "rows", "group"}
        or v.get("expected_step") != 1
        or v.get("parameters") != len(names)
        or not isinstance(v.get("rows"), list)
        or len(v["rows"]) != len(names)
        or v.get("group")
        != {
            "name": "AdamW",
            "lr": 1e-5,
            "eps": 1e-6,
            "betas": [0.9, 0.999],
            "weight_decay": 0.01,
            "foreach": False,
            "clip_norm": 1.0,
        }
    ):
        raise ValueError("optimizer proof changed")
    pointers = []
    for name, row in zip(names, v["rows"], strict=True):
        keys = {
            "name",
            "shape",
            "step",
            "exp_avg_shape",
            "exp_avg_sq_shape",
            "exp_avg_data_ptr",
            "exp_avg_sq_data_ptr",
            "exp_avg_version",
            "exp_avg_sq_version",
            "dtype",
            "device",
            "finite",
        }
        if (
            not isinstance(row, Mapping)
            or set(row) != keys
            or row["name"] != name
            or row["shape"] != row["exp_avg_shape"]
            or row["shape"] != row["exp_avg_sq_shape"]
            or row["step"] != 1
            or row["finite"] is not True
            or not row["shape"]
            or any(type(x) is not int or x <= 0 for x in row["shape"])
            or row["dtype"] != "torch.float32"
            or row["device"] != "cuda:0"
        ):
            raise ValueError("optimizer row changed")
        for key in ("exp_avg_data_ptr", "exp_avg_sq_data_ptr"):
            if type(row[key]) is not int or row[key] <= 0:
                raise ValueError("optimizer pointer changed")
            pointers.append(row[key])
        for key in ("exp_avg_version", "exp_avg_sq_version"):
            if type(row[key]) is not int or row[key] < 0:
                raise ValueError("optimizer version changed")
    if len(set(pointers)) != len(pointers):
        raise ValueError("optimizer moment alias changed")


def validate_probe(
    v: Mapping[str, Any],
    index: int,
    expected: Mapping[str, Any],
    target: Mapping[str, Any],
    pid: int,
    artifact: str,
    base_inventory: Mapping[str, list[int]],
    control: Mapping[str, Any] | None = None,
) -> None:
    false_flags(v, "probe")
    required = {
        "schema",
        "probe_index",
        "case_id",
        "training_step",
        "source_tokens",
        "target_tokens",
        "extreme",
        "arm",
        "parameter_manifest_before",
        "parameter_manifest_after",
        "trainable_parameters",
        "initial_output_raw_equal",
        "initial_base_gradients_equal_control",
        "first_pass",
        "second_pass",
        "optimizer_state_after_step",
        "optimizer_state_after_second_pass",
        "optimizer_steps",
        "forward_backward_passes",
        "endpoint_written",
        "source_frozen",
        "recipient_frozen",
        *FLAGS,
    }
    if (
        set(v) != required
        or v.get("schema") != "olmo-granite-primary-capacity-feasibility-probe/v1"
        or v.get("probe_index") != index
        or any(
            v.get(k) != expected[k]
            for k in (
                "case_id",
                "training_step",
                "source_tokens",
                "target_tokens",
                "extreme",
                "arm",
            )
        )
        or v.get("optimizer_steps") != 1
        or v.get("forward_backward_passes") != 2
        or v.get("endpoint_written") is not False
        or v.get("source_frozen") is not True
        or v.get("recipient_frozen") is not True
    ):
        raise ValueError("probe receipt changed")
    before = v["parameter_manifest_before"]
    after = v["parameter_manifest_after"]
    count = 9 if expected["arm"] == ARMS[0] else 11
    total = 194908160 if count == 9 else 242094080
    if (
        not isinstance(before, list)
        or not isinstance(after, list)
        or len(before) != count
        or len(after) != count
        or v.get("trainable_parameters") != total
    ):
        raise ValueError("parameter inventory changed")
    names = []
    for left, right in zip(before, after, strict=True):
        keys = {"name", "shape", "dtype", "requires_grad", "version"}
        if (
            not isinstance(left, Mapping)
            or not isinstance(right, Mapping)
            or set(left) != keys
            or set(right) != keys
            or left["name"] != right["name"]
            or left["shape"] != right["shape"]
            or left["dtype"] != "torch.float32"
            or right["dtype"] != "torch.float32"
            or left["requires_grad"] is not True
            or right["requires_grad"] is not True
            or type(left["version"]) is not int
            or type(right["version"]) is not int
            or right["version"] <= left["version"]
            or not left["shape"]
            or any(type(x) is not int or x <= 0 for x in left["shape"])
        ):
            raise ValueError("parameter manifest changed")
        names.append(left["name"])
    if len(set(names)) != count or (
        count == 11 and names[-2:] != ["capacity_encoder", "capacity_decoder"]
    ):
        raise ValueError("parameter order changed")
    expected_base = list(base_inventory)
    if names[:9] != expected_base or any(
        before[index]["shape"] != base_inventory[name]
        for index, name in enumerate(expected_base)
    ):
        raise ValueError("accepted endpoint parameter inventory changed")
    if count == 11 and (
        before[-2]["shape"] != [40, 16384, 64] or before[-1]["shape"] != [40, 64, 2048]
    ):
        raise ValueError("capacity parameter inventory changed")
    validate_execution(
        v["first_pass"], names, expected["arm"], 1, target, pid, artifact
    )
    validate_execution(
        v["second_pass"], names, expected["arm"], 2, target, pid, artifact
    )
    validate_optimizer(v["optimizer_state_after_step"], names)
    validate_optimizer(v["optimizer_state_after_second_pass"], names)
    if v["optimizer_state_after_step"] != v["optimizer_state_after_second_pass"]:
        raise ValueError("moments changed without second step")
    if expected["arm"] == ARMS[0]:
        if (
            v["initial_output_raw_equal"] is not False
            or v["initial_base_gradients_equal_control"] is not False
        ):
            raise ValueError("control initialization changed")
    else:
        if (
            v["initial_output_raw_equal"] is not True
            or v["initial_base_gradients_equal_control"] is not True
            or control is None
            or v["first_pass"]["gradients"]["rows"][:-2]
            != control["first_pass"]["gradients"]["rows"]
        ):
            raise ValueError("treatment initialization/gradient contrast changed")


def validate_cleanup(v: Any) -> None:
    if (
        not isinstance(v, Mapping)
        or set(v) != {"allocated_bytes", "reserved_bytes", "strict_zero"}
        or v != {"allocated_bytes": 0, "reserved_bytes": 0, "strict_zero": True}
    ):
        raise ValueError("strict-zero cleanup changed")


def validate_resources(
    rows: list[Any], pid: int, started: float, completed: float
) -> int:
    if len(rows) != 16:
        raise ValueError("resource row count changed")
    previous = -math.inf
    total_bytes: int | None = None
    for row, (probe, stage) in zip(rows, STAGES, strict=True):
        if (
            not isinstance(row, Mapping)
            or set(row)
            != {
                "probe",
                "stage",
                "unix",
                "gpu",
                "host_memory",
                "free_disk_bytes",
                "processes",
                "own_bytes",
                "allocated_bytes",
                "reserved_bytes",
                "peak_allocated_bytes",
                "peak_reserved_bytes",
            }
            or row.get("probe") != probe
            or row.get("stage") != stage
            or not finite(row.get("unix"))
            or row["unix"] < previous
            or row["unix"] < started
            or row["unix"] > completed
        ):
            raise ValueError("resource order changed")
        previous = row["unix"]
        gpu = row.get("gpu")
        host = row.get("host_memory")
        processes = row.get("processes")
        if (
            not isinstance(gpu, Mapping)
            or set(gpu) != {"uuid", "free_bytes", "total_bytes"}
            or gpu["uuid"] != "GPU-884d201e-f9b6-7c1f-7dce-0fed92e25b2e"
            or any(
                type(gpu[k]) is not int or gpu[k] < 0
                for k in ("free_bytes", "total_bytes")
            )
            or gpu["total_bytes"] <= 0
            or gpu["free_bytes"] > gpu["total_bytes"]
        ):
            raise ValueError("resource GPU changed")
        if total_bytes is None:
            total_bytes = gpu["total_bytes"]
        elif gpu["total_bytes"] != total_bytes:
            raise ValueError("resource GPU total changed")
        if (
            not isinstance(host, Mapping)
            or set(host) != {"available_bytes", "process_rss_bytes"}
            or any(type(host[k]) is not int or host[k] < 0 for k in host)
            or host["available_bytes"] < 64 << 30
            or host["process_rss_bytes"] > 64 << 30
        ):
            raise ValueError("host memory changed")
        if (
            not isinstance(processes, list)
            or len(processes) != 2
            or any(
                not isinstance(x, Mapping)
                or set(x) != {"pid", "used_bytes"}
                or type(x["pid"]) is not int
                or x["pid"] <= 0
                or type(x["used_bytes"]) is not int
                or x["used_bytes"] < 0
                for x in processes
            )
            or len({x["pid"] for x in processes}) != len(processes)
            or pid == PROTECTED_PID
            or {x["pid"] for x in processes} != {pid, PROTECTED_PID}
        ):
            raise ValueError("resource processes changed")
        own = sum(x["used_bytes"] for x in processes if x["pid"] == pid)
        if row.get("own_bytes") != own or own > 43 << 30:
            raise ValueError("resource ownership changed")
        for key in (
            "allocated_bytes",
            "reserved_bytes",
            "peak_allocated_bytes",
            "peak_reserved_bytes",
            "free_disk_bytes",
        ):
            if type(row[key]) is not int or row[key] < 0:
                raise ValueError("resource byte counter changed")
        if row["free_disk_bytes"] < 30 << 30 or row["peak_reserved_bytes"] > 42 << 30:
            raise ValueError("resource cap changed")
        if not (
            row["allocated_bytes"]
            <= row["reserved_bytes"]
            <= row["peak_reserved_bytes"]
            and row["allocated_bytes"]
            <= row["peak_allocated_bytes"]
            <= row["peak_reserved_bytes"]
        ):
            raise ValueError("resource byte relationship changed")
    assert total_bytes is not None
    return total_bytes


def validate_admission(value: Any, expected_gpu_total: int) -> None:
    if (
        not isinstance(value, Mapping)
        or set(value)
        != {
            "schema",
            "unix",
            "gpu",
            "host_memory",
            "free_disk_bytes",
            "processes",
            "own_bytes",
        }
        or value.get("schema")
        != "olmo-granite-primary-capacity-feasibility-admission/v1"
        or not finite(value.get("unix"))
    ):
        raise ValueError("admission changed")
    gpu, host = value.get("gpu"), value.get("host_memory")
    if (
        not isinstance(gpu, Mapping)
        or set(gpu) != {"uuid", "free_bytes", "total_bytes"}
        or gpu.get("uuid") != "GPU-884d201e-f9b6-7c1f-7dce-0fed92e25b2e"
        or any(
            type(gpu.get(key)) is not int or gpu[key] < 0
            for key in ("free_bytes", "total_bytes")
        )
        or gpu["total_bytes"] <= 0
        or gpu["total_bytes"] != expected_gpu_total
        or gpu["free_bytes"] > gpu["total_bytes"]
        or gpu["free_bytes"] < 50 << 30
    ):
        raise ValueError("admission GPU changed")
    if (
        not isinstance(host, Mapping)
        or set(host) != {"available_bytes", "process_rss_bytes"}
        or any(type(host.get(key)) is not int or host[key] < 0 for key in host)
        or host["available_bytes"] < 64 << 30
        or host["process_rss_bytes"] > 64 << 30
        or type(value.get("free_disk_bytes")) is not int
        or value["free_disk_bytes"] < 30 << 30
        or not isinstance(value.get("processes"), list)
        or len(value["processes"]) != 1
        or not isinstance(value["processes"][0], Mapping)
        or set(value["processes"][0]) != {"pid", "used_bytes"}
        or type(value["processes"][0].get("pid")) is not int
        or value["processes"][0]["pid"] != PROTECTED_PID
        or type(value["processes"][0].get("used_bytes")) is not int
        or value["processes"][0]["used_bytes"] < 0
        or value.get("own_bytes") != 0
    ):
        raise ValueError("admission host/disk/ownership changed")


def validate_runtime_controls(value: Any, config: Mapping[str, Any]) -> None:
    if not isinstance(value, Mapping):
        raise ValueError("runtime controls changed")
    false_flags(value, "runtime controls")
    if (
        set(value) != {"schema", "seed", "probe_order", "allocator_limit_bytes", *FLAGS}
        or value.get("schema")
        != "olmo-granite-primary-capacity-feasibility-runtime-controls/v1"
        or value.get("seed") != 2026100222
        or value.get("probe_order") != config["probes"]
        or value.get("allocator_limit_bytes") != 42 << 30
    ):
        raise ValueError("runtime controls changed")


def validate_tree(
    values: Mapping[str, bytes],
    config: Mapping[str, Any],
    config_sha: str,
    targets: Mapping[str, Mapping[str, Any]],
    artifact: str,
    base_inventory: Mapping[str, list[int]],
) -> dict[str, Any]:
    if set(values) != set(ALL_FILES):
        raise ValueError("exact 20-file inventory changed")
    objs = {
        name: json.loads(raw) for name, raw in values.items() if name.endswith(".json")
    }
    run = objs["run-v1/RUN.json"]
    launch = objs["launch.json"]
    monitor = objs["monitor-launch.json"]
    dispatch = objs["dispatch.json"]
    exitrow = objs["exit.json"]
    work = objs["run-v1/WORK-COMPLETE.json"]
    result = objs["run-v1/result.json"]
    lifecycle_flags = set(FLAGS)
    child = launch.get("pid")
    monitor_pid = monitor.get("monitor_pid")
    if (
        set(dispatch)
        != {
            "schema",
            "monitor_pid",
            "unix",
            "config_sha256",
            "output",
            *lifecycle_flags,
        }
        or set(monitor)
        != {
            "schema",
            "monitor_pid",
            "unix",
            "config_sha256",
            "output",
            "arguments",
            *lifecycle_flags,
        }
        or set(launch)
        != {
            "pid",
            "monitor_pid",
            "started_unix",
            "timeout_seconds",
            "config_sha256",
            "cublas_workspace_config",
            *lifecycle_flags,
        }
        or set(exitrow)
        != {
            "pid",
            "monitor_pid",
            "started_unix",
            "finished_unix",
            "timeout_seconds",
            "config_sha256",
            "cublas_workspace_config",
            "returncode",
            "timed_out",
            "signals_received",
            "signals_sent",
            "child_reaped",
            *lifecycle_flags,
        }
        or set(run) != {"schema", "pid", "started_unix", "config_sha256"}
        or set(work)
        != {"schema", "pid", "completed_unix", "config_sha256", "result", "flags"}
        or dispatch.get("schema")
        != "olmo-granite-primary-capacity-feasibility-dispatch/v1"
        or monitor.get("schema")
        != "olmo-granite-primary-capacity-feasibility-monitor-launch/v1"
        or run.get("schema") != "olmo-granite-primary-capacity-feasibility-run/v1"
        or work.get("schema")
        != "olmo-granite-primary-capacity-feasibility-work-complete/v1"
        or type(child) is not int
        or child <= 0
        or type(monitor_pid) is not int
        or monitor_pid <= 0
        or child == monitor_pid
        or run.get("pid") != child
        or work.get("pid") != child
        or dispatch.get("monitor_pid") != monitor_pid
        or monitor.get("output") != dispatch.get("output")
        or monitor.get("unix") != dispatch.get("unix")
        or monitor.get("arguments")
        != [
            "/home/ubuntu/model-mesh-20260926/runtime/bin/python",
            str(REMOTE_CODE / "launch_feasibility.py"),
            "--config",
            str(REMOTE_CODE / "protocol-h100-v1.json"),
            "--config-sha256",
            config_sha,
            "--monitor",
        ]
        or dispatch.get("output") != str(ATTEMPT / "run-v1")
        or launch.get("monitor_pid") != monitor_pid
        or exitrow.get("pid") != child
        or exitrow.get("monitor_pid") != monitor_pid
        or exitrow.get("started_unix") != launch.get("started_unix")
        or exitrow.get("returncode") != 0
        or exitrow.get("child_reaped") is not True
        or exitrow.get("timed_out") is not False
        or exitrow.get("signals_received") != []
        or exitrow.get("signals_sent") != []
        or launch.get("timeout_seconds") != 900
        or exitrow.get("timeout_seconds") != 900
        or launch.get("cublas_workspace_config") != ":4096:8"
        or exitrow.get("cublas_workspace_config") != ":4096:8"
    ):
        raise ValueError("lifecycle changed")
    for row, label in (
        (dispatch, "dispatch"),
        (monitor, "monitor"),
        (launch, "launch"),
        (exitrow, "exit"),
    ):
        false_flags(row, label)
    times = [
        dispatch.get("unix"),
        launch.get("started_unix"),
        run.get("started_unix"),
        work.get("completed_unix"),
        exitrow.get("finished_unix"),
    ]
    if any(not finite(x) for x in times) or times != sorted(times):
        raise ValueError("lifecycle chronology changed")
    if any(
        x.get("config_sha256") != config_sha
        for x in (run, work, result, launch, monitor, dispatch, exitrow)
    ):
        raise ValueError("config lifecycle binding changed")
    false_flags(result, "result")
    false_flags(work.get("flags", {}), "work")
    expected_result = {
        "schema",
        "config_sha256",
        "probe_order",
        "probe_receipts",
        "cleanup_receipts",
        "resources",
        "admission",
        "runtime_controls",
        "probes",
        "forward_backward_passes",
        "optimizer_steps",
        "endpoints_written",
        "tensor_values_written",
        "strict_zero_cleanups",
        *FLAGS,
    }
    if (
        set(result) != expected_result
        or result.get("schema") != RESULT_SCHEMA
        or result.get("probe_order") != config["probes"]
        or [
            result.get(k)
            for k in (
                "probes",
                "forward_backward_passes",
                "optimizer_steps",
                "endpoints_written",
                "tensor_values_written",
                "strict_zero_cleanups",
            )
        ]
        != [4, 8, 4, 0, 0, 4]
    ):
        raise ValueError("result changed")
    probes = []
    for index, expected in enumerate(config["probes"], 1):
        name = f"run-v1/probes/probe-{index:02d}.json"
        probe = objs[name]
        validate_probe(
            probe,
            index,
            expected,
            targets[expected["case_id"]],
            child,
            artifact,
            base_inventory,
            probes[-1] if expected["arm"] == ARMS[1] else None,
        )
        probes.append(probe)
        validate_cleanup(objs[f"run-v1/probes/probe-{index:02d}-cleanup.json"])
    for key, names in (
        ("probe_receipts", [f"run-v1/probes/probe-{i:02d}.json" for i in range(1, 5)]),
        (
            "cleanup_receipts",
            [f"run-v1/probes/probe-{i:02d}-cleanup.json" for i in range(1, 5)],
        ),
    ):
        if result[key] != [
            binding(values[n], RUN / Path(n).relative_to("run-v1")) for n in names
        ]:
            raise ValueError(key + " bindings changed")
    for key, name in (
        ("resources", "run-v1/resources.jsonl"),
        ("admission", "run-v1/admission.json"),
        ("runtime_controls", "run-v1/runtime-controls.json"),
    ):
        if result[key] != binding(values[name], RUN / Path(name).relative_to("run-v1")):
            raise ValueError(key + " binding changed")
    if work.get("result") != binding(values["run-v1/result.json"], RUN / "result.json"):
        raise ValueError("work result binding changed")
    rows = [
        json.loads(line)
        for line in values["run-v1/resources.jsonl"].splitlines()
        if line
    ]
    gpu_total = validate_resources(
        rows, child, run["started_unix"], work["completed_unix"]
    )
    validate_admission(objs["run-v1/admission.json"], gpu_total)
    if not (
        run["started_unix"]
        <= objs["run-v1/admission.json"]["unix"]
        <= work["completed_unix"]
    ):
        raise ValueError("admission chronology changed")
    validate_runtime_controls(objs["run-v1/runtime-controls.json"], config)
    return {
        "result": result,
        "task_pids": [monitor_pid, child],
        "probe_source_stat_identities": [],
        "checkpoint_stat_identities": [],
    }


def _remote_script() -> str:
    return r"""
import base64,fcntl,hashlib,json,os,pathlib,stat,subprocess,sys,types
code=pathlib.Path(sys.argv[1]); expected=sys.argv[2]; attempt=pathlib.Path(sys.argv[3]); run=attempt/'run-v1'
snapshots={}
def snapshot_identity(s):return (s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns)
def raw(path):
 path=pathlib.Path(path)
 if path in snapshots:return snapshots[path][0]
 fd=os.open(path,os.O_RDONLY|getattr(os,'O_NOFOLLOW',0))
 try:
  a=os.fstat(fd); chunks=[]
  while True:
   c=os.read(fd,8<<20)
   if not c:break
   chunks.append(c)
  b=os.fstat(fd)
 finally:os.close(fd)
 now=os.lstat(path); data=b''.join(chunks)
 if not stat.S_ISREG(a.st_mode) or (a.st_dev,a.st_ino,a.st_size,a.st_mtime_ns)!=(b.st_dev,b.st_ino,b.st_size,b.st_mtime_ns) or (b.st_dev,b.st_ino,b.st_size,b.st_mtime_ns)!=(now.st_dev,now.st_ino,now.st_size,now.st_mtime_ns) or len(data)!=b.st_size:raise ValueError('remote metadata changed')
 snapshots[path]=(data,snapshot_identity(now))
 return data
def stat_identity(path):
 fd=os.open(path,os.O_RDONLY|getattr(os,'O_NOFOLLOW',0))
 try:
  a=os.fstat(fd); b=os.fstat(fd)
 finally:os.close(fd)
 now=os.lstat(path)
 if not stat.S_ISREG(a.st_mode) or (a.st_dev,a.st_ino,a.st_size,a.st_mtime_ns)!=(b.st_dev,b.st_ino,b.st_size,b.st_mtime_ns) or (b.st_dev,b.st_ino,b.st_size,b.st_mtime_ns)!=(now.st_dev,now.st_ino,now.st_size,now.st_mtime_ns):raise ValueError('historical stat identity changed')
 return {'path':str(path),'bytes':b.st_size,'device':b.st_dev,'inode':b.st_ino,'mtime_ns':b.st_mtime_ns}
def module(name,path):
 data=raw(path); m=types.ModuleType(name);m.__file__=str(path);sys.modules[name]=m;exec(compile(data,str(path),'exec'),m.__dict__);return m
collector=module('capacity_feasibility_collector',code/'collect_feasibility.py')
producer_raw=raw(code/'probe_phase.py')
if hashlib.sha256(producer_raw).hexdigest()!=collector.PRODUCER_SHA256:raise ValueError('reviewed producer changed')
phase=types.ModuleType('capacity_feasibility_phase');phase.__file__=str(code/'probe_phase.py');sys.modules[phase.__name__]=phase;exec(compile(producer_raw,str(code/'probe_phase.py'),'exec'),phase.__dict__)
if {path.name for path in code.iterdir()} != collector.EXPECTED_INSTALLED:raise ValueError('installed inventory changed')
installed={path.name:hashlib.sha256(raw(path)).hexdigest() for path in code.iterdir()}
config_path=code/'protocol-h100-v1.json'; config_raw=raw(config_path)
if hashlib.sha256(config_raw).hexdigest()!=expected:raise ValueError('config digest changed')
config=json.loads(config_raw); validated=phase.validate_config(config,config_path,expected)
values={}
for name in collector.ALL_FILES:
 path=attempt/name; values[name]=raw(path)
targets={case_id:validated['indexed'][case_id]['render_checks']['granite'] for case_id in dict.fromkeys(item['case_id'] for item in config['probes'])}
manifest_rows={row['name']:row['shape'] for row in validated['initialized_manifest']['tensors']}
base_inventory={name:manifest_rows[name] for name in collector.BASE_PARAMETER_NAMES}
proof=collector.validate_tree(values,config,expected,targets,config['models']['target']['artifact_manifest_sha256'],base_inventory)
source=[]
for case_id in dict.fromkeys(item['case_id'] for item in config['probes']):source.append(validated['source_rows'][case_id]['stat_identity'])
checkpoints=[validated['initialized_stat'],validated['seeded_stat']]
for identity in source+checkpoints:
 if stat_identity(pathlib.Path(identity['path']))!=identity:raise ValueError('historical stat identity changed')
for pid in proof['task_pids']:
 try:os.kill(pid,0)
 except ProcessLookupError:pass
 else:raise ValueError('task PID remains')
lock_fd=os.open(config['lock']['path'],os.O_RDWR|getattr(os,'O_NOFOLLOW',0))
try:
 lock_stat=os.fstat(lock_fd)
 if (lock_stat.st_dev,lock_stat.st_ino)!=(config['lock']['device'],config['lock']['inode']):raise ValueError('lock identity changed')
 fcntl.flock(lock_fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
finally:os.close(lock_fd)
owners=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,used_memory','--format=csv,noheader'],text=True).splitlines()
selected=[]
for line in owners:
 fields=[part.strip() for part in line.split(',')]
 if len(fields)!=3:raise ValueError('GPU ownership record changed')
 if fields[0]=='GPU-884d201e-f9b6-7c1f-7dce-0fed92e25b2e':
  if int(fields[1])!=collector.PROTECTED_PID or int(fields[2].split()[0])<0:raise ValueError('external GPU ownership changed')
  selected.append(int(fields[1]))
if selected!=[collector.PROTECTED_PID]:raise ValueError('protected GPU owner changed')
for path,(_,expected_identity) in snapshots.items():
 if snapshot_identity(os.lstat(path))!=expected_identity:raise ValueError('metadata changed after validation')
response={'schema':'olmo-granite-primary-capacity-feasibility-remote-collection/v1','config_sha256':expected,'installed':installed,'files':{name:{'sha256':hashlib.sha256(data).hexdigest(),'bytes':len(data),'base64':base64.b64encode(data).decode()} for name,data in values.items()},'probe_source_stat_identities':source,'checkpoint_stat_identities':checkpoints,'task_pids_absent':proof['task_pids'],'original_lock_released':True,'external_owner_baseline_preserved':True,'strict_zero_cleanup':True,'historical_tensor_files_rehashed':0,'tensor_values_loaded':0,'contains_tensors':False,**collector.FLAGS}
print(json.dumps(response,sort_keys=True))
"""


def decode_response(
    raw: bytes, config_sha: str
) -> tuple[dict[str, bytes], dict[str, Any]]:
    response = json.loads(raw)
    false_flags(response, "remote response")
    expected = {
        "schema",
        "config_sha256",
        "installed",
        "files",
        "probe_source_stat_identities",
        "checkpoint_stat_identities",
        "task_pids_absent",
        "original_lock_released",
        "external_owner_baseline_preserved",
        "strict_zero_cleanup",
        "historical_tensor_files_rehashed",
        "tensor_values_loaded",
        "contains_tensors",
        *FLAGS,
    }
    if (
        set(response) != expected
        or response.get("schema")
        != "olmo-granite-primary-capacity-feasibility-remote-collection/v1"
        or response.get("config_sha256") != config_sha
        or not isinstance(response.get("installed"), Mapping)
        or set(response["installed"]) != EXPECTED_INSTALLED
        or any(
            not isinstance(value, str) or len(value) != 64
            for value in response["installed"].values()
        )
        or set(response.get("files", {})) != set(ALL_FILES)
    ):
        raise ValueError("remote response contract changed")
    stat_rows = [
        *response.get("probe_source_stat_identities", []),
        *response.get("checkpoint_stat_identities", []),
    ]
    if (
        len(response.get("probe_source_stat_identities", [])) != 2
        or len(response.get("checkpoint_stat_identities", [])) != 2
        or len(response.get("task_pids_absent", [])) != 2
        or response.get("original_lock_released") is not True
        or response.get("external_owner_baseline_preserved") is not True
        or response.get("strict_zero_cleanup") is not True
        or response.get("historical_tensor_files_rehashed") != 0
        or response.get("tensor_values_loaded") != 0
        or response.get("contains_tensors") is not False
        or any(
            not isinstance(row, Mapping)
            or set(row) != {"path", "bytes", "device", "inode", "mtime_ns"}
            or not isinstance(row["path"], str)
            or any(
                type(row[key]) is not int or row[key] < 0
                for key in ("bytes", "device", "inode", "mtime_ns")
            )
            for row in stat_rows
        )
        or len({row["path"] for row in stat_rows}) != 4
        or any(
            type(pid) is not int or pid <= 0
            for pid in response.get("task_pids_absent", [])
        )
        or len(set(response.get("task_pids_absent", []))) != 2
    ):
        raise ValueError("remote physical proof changed")
    decoded = {}
    for name, item in response["files"].items():
        if not isinstance(item, Mapping) or set(item) != {"sha256", "bytes", "base64"}:
            raise ValueError("wire file shape changed")
        data = base64.b64decode(item["base64"], validate=True)
        if (
            len(data) != item["bytes"]
            or hashlib.sha256(data).hexdigest() != item["sha256"]
        ):
            raise ValueError("wire file binding changed")
        decoded[name] = data
    return decoded, response


def _content_binding(raw: bytes, value: Any) -> bool:
    return (
        isinstance(value, Mapping)
        and value.get("bytes") == len(raw)
        and value.get("sha256") == hashlib.sha256(raw).hexdigest()
    )


def validate_local_context(
    decoded: Mapping[str, bytes], response: Mapping[str, Any], config_sha: str
) -> None:
    """Replay the scientific and installed-byte checks without remote access."""
    manifest_raw = read_regular(ROOT / "upload-manifest-v1.json")
    manifest = json.loads(manifest_raw)
    files = manifest.get("files") if isinstance(manifest, Mapping) else None
    if (
        not isinstance(manifest, Mapping)
        or set(manifest)
        != {"schema", "remote_directory", "contains_tensors", "files", *FLAGS}
        or manifest.get("schema") != "selected-layer-upload/v1"
        or manifest.get("remote_directory") != str(REMOTE_CODE)
        or manifest.get("contains_tensors") is not False
        or not isinstance(files, Mapping)
        or set(files) != EXPECTED_INSTALLED
    ):
        raise ValueError("trusted upload manifest changed")
    false_flags(manifest, "upload manifest")
    installed_raw: dict[str, bytes] = {}
    for name in EXPECTED_INSTALLED:
        raw = read_regular(ROOT / "upload-v1" / name)
        expected = binding(raw, REMOTE_CODE / name)
        if (
            files.get(name) != expected
            or response["installed"].get(name) != expected["sha256"]
        ):
            raise ValueError("installed byte binding changed: " + name)
        installed_raw[name] = raw
    if hashlib.sha256(installed_raw["protocol-h100-v1.json"]).hexdigest() != config_sha:
        raise ValueError("trusted protocol digest changed")
    readiness_raw = read_regular(ROOT / "independent-readiness-v1.json")
    readiness = json.loads(readiness_raw)
    archive_raw = read_regular(ROOT / "code-config-data-v1.tar.gz")
    expected_readiness = {
        "schema": "olmo-granite-primary-capacity-feasibility-independent-readiness/v1",
        "verdict": "APPROVE_FIXED_PRIMARY_CAPACITY_FEASIBILITY_RUN",
        "approved": True,
        "config_sha256": config_sha,
        "manifest_sha256": hashlib.sha256(manifest_raw).hexdigest(),
        "archive_sha256": hashlib.sha256(archive_raw).hexdigest(),
        "driver_sha256": files["probe_phase.py"]["sha256"],
        "launcher_sha256": files["launch_feasibility.py"]["sha256"],
        "collector_sha256": files["collect_feasibility.py"]["sha256"],
        "code_review_sha256": files["code-review-v1.json"]["sha256"],
        "proposal_review_sha256": files["proposal-review.json"]["sha256"],
        "serialization_bound_review_sha256": files["serialization-bound-review.json"][
            "sha256"
        ],
        "adapter_review_sha256": files["adapter-review.json"]["sha256"],
        **FLAGS,
    }
    if readiness != expected_readiness:
        raise ValueError("trusted independent readiness changed")

    config = json.loads(installed_raw["protocol-h100-v1.json"])
    predecessor_raw = installed_raw["predecessor-config.json"]
    predecessor = json.loads(predecessor_raw)
    if not _content_binding(predecessor_raw, config.get("predecessor_config")):
        raise ValueError("predecessor config binding changed")
    data_raw = read_regular(TRAIN_DATA)
    source_raw = read_regular(SOURCE_MANIFEST)
    initialized_raw = read_regular(INITIALIZED_METADATA)
    physical_raw = read_regular(INITIALIZATION_PHYSICAL)
    if (
        not _content_binding(data_raw, predecessor.get("data"))
        or not _content_binding(source_raw, predecessor.get("source_manifest"))
        or not _content_binding(
            initialized_raw, predecessor.get("initialized_checkpoint_metadata")
        )
        or not _content_binding(
            physical_raw, predecessor.get("initialization_physical_closure")
        )
    ):
        raise ValueError("trusted predecessor metadata binding changed")
    data = json.loads(data_raw)
    indexed = {row["id"]: row for row in data["training_cases"]}
    source_manifest = json.loads(source_raw)
    source_rows = {row["case_id"]: row for row in source_manifest["records"]}
    initialized = json.loads(initialized_raw)
    physical = json.loads(physical_raw)
    expected_sources = [
        source_rows[case_id]["stat_identity"]
        for case_id in dict.fromkeys(item["case_id"] for item in config["probes"])
    ]
    checkpoint_rows = {
        row["path"]: {
            key: row[key] for key in ("path", "bytes", "device", "inode", "mtime_ns")
        }
        for row in physical["new_checkpoint_identities"]
    }
    expected_checkpoints = [
        checkpoint_rows[predecessor[name]["path"]]
        for name in ("initialized_checkpoint", "seeded_control_checkpoint")
    ]
    if (
        response["probe_source_stat_identities"] != expected_sources
        or response["checkpoint_stat_identities"] != expected_checkpoints
    ):
        raise ValueError("historical stat crosslink changed")
    targets = {
        case_id: indexed[case_id]["render_checks"]["granite"]
        for case_id in dict.fromkeys(item["case_id"] for item in config["probes"])
    }
    tensors = initialized.get("adapter_manifest", {}).get("tensors", [])
    inventory = {row["name"]: row["shape"] for row in tensors}
    base_inventory = {name: inventory[name] for name in BASE_PARAMETER_NAMES}
    proof = validate_tree(
        decoded,
        config,
        config_sha,
        targets,
        config["models"]["target"]["artifact_manifest_sha256"],
        base_inventory,
    )
    if proof["task_pids"] != response["task_pids_absent"]:
        raise ValueError("local lifecycle PID crosslink changed")


def fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def write_all(descriptor: int, raw: bytes) -> None:
    view = memoryview(raw)
    written = 0
    while written < len(view):
        count = os.write(descriptor, view[written:])
        if count <= 0:
            raise OSError("short write made no progress")
        written += count
    if os.fstat(descriptor).st_size != len(raw):
        raise OSError("written file length changed")


def _rename_noreplace(source: Path, destination: Path) -> None:
    libc = ctypes.CDLL(None, use_errno=True)
    a = os.fsencode(source)
    b = os.fsencode(destination)
    if sys.platform == "darwin":
        fn = getattr(libc, "renamex_np", None)
        result = -1 if fn is None else fn(a, b, 0x4)
    else:
        fn = getattr(libc, "renameat2", None)
        result = -1 if fn is None else fn(-100, a, -100, b, 1)
    if result != 0:
        code = ctypes.get_errno()
        if fn is None:
            raise RuntimeError("atomic no-replace unavailable")
        raise OSError(code, os.strerror(code), str(destination))


def publish(destination: Path, decoded: Mapping[str, bytes]) -> tuple[int, int]:
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(
        tempfile.mkdtemp(dir=destination.parent, prefix=".feasibility-metadata-")
    )
    published = False
    try:
        for name, data in decoded.items():
            path = staging / name
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb", buffering=0) as stream:
                write_all(stream.fileno(), data)
                stream.flush()
                os.fsync(stream.fileno())
            if read_regular(path) != data:
                raise OSError("staged metadata bytes changed")
        for directory in sorted(
            (p for p in staging.rglob("*") if p.is_dir()),
            key=lambda p: len(p.parts),
            reverse=True,
        ):
            fsync_directory(directory)
        fsync_directory(staging)
        before = staging.lstat()
        identity = (before.st_dev, before.st_ino)
        _rename_noreplace(staging, destination)
        published = True
        fsync_directory(destination.parent)
        after = destination.lstat()
        if (after.st_dev, after.st_ino) != identity:
            raise RuntimeError("published metadata replaced")
        return identity
    finally:
        if not published:
            shutil.rmtree(staging, ignore_errors=True)


def rollback_published_tree(destination: Path, identity: tuple[int, int]) -> None:
    quarantine = destination.with_name(
        f".{destination.name}.rollback-{os.getpid()}-{time.time_ns()}"
    )
    _rename_noreplace(destination, quarantine)
    current = quarantine.lstat()
    if (current.st_dev, current.st_ino) != identity:
        _rename_noreplace(quarantine, destination)
        raise RuntimeError("refusing to remove replaced metadata tree")
    shutil.rmtree(quarantine)
    fsync_directory(destination.parent)


def _finish(raw: bytes, config_sha: str) -> dict[str, Any]:
    decoded, response = decode_response(raw, config_sha)
    validate_local_context(decoded, response, config_sha)
    destination = ROOT / "retrieved-feasibility-v1"
    path = ROOT / "feasibility-v1-physical-closure-v1.json"
    if destination.exists() or path.exists():
        raise FileExistsError("canonical feasibility output already exists")
    closure = {
        "schema": PHYSICAL_SCHEMA,
        "verdict": VERDICT,
        "unix": time.time(),
        "config_sha256": config_sha,
        "result": binding(
            decoded["run-v1/result.json"], destination / "run-v1/result.json"
        ),
        "work": binding(
            decoded["run-v1/WORK-COMPLETE.json"],
            destination / "run-v1/WORK-COMPLETE.json",
        ),
        "exit": binding(decoded["exit.json"], destination / "exit.json"),
        "prehash_metadata_validated": True,
        "probe_source_files_statted": 2,
        "probe_source_stat_identities": response["probe_source_stat_identities"],
        "checkpoint_files_statted": 2,
        "checkpoint_stat_identities": response["checkpoint_stat_identities"],
        "delegated_predecessor_validation_passed": True,
        "historical_tensor_files_rehashed": 0,
        "tensor_values_loaded": 0,
        "task_pids_absent": response["task_pids_absent"],
        "original_lock_released": True,
        "external_owner_baseline_preserved": True,
        "strict_zero_cleanup": True,
        "contains_tensors": False,
        "files": {
            name: binding(data, destination / name) for name, data in decoded.items()
        },
        **FLAGS,
    }
    closure_raw = (json.dumps(closure, indent=2, sort_keys=True) + "\n").encode()
    descriptor, temporary_name = tempfile.mkstemp(
        dir=ROOT, prefix=".feasibility-closure-", suffix=".json"
    )
    temporary = Path(temporary_name)
    identity: tuple[int, int] | None = None
    try:
        write_all(descriptor, closure_raw)
        os.fsync(descriptor)
        os.close(descriptor)
        descriptor = -1
        temporary_identity = temporary.lstat()
        identity = publish(destination, decoded)
        try:
            os.link(temporary, path)
            fsync_directory(ROOT)
            closure_identity = path.lstat()
            if (closure_identity.st_dev, closure_identity.st_ino) != (
                temporary_identity.st_dev,
                temporary_identity.st_ino,
            ) or read_regular(path) != closure_raw:
                raise RuntimeError("published closure changed")
        except BaseException:
            try:
                closure_identity = path.lstat()
            except FileNotFoundError:
                pass
            else:
                if (closure_identity.st_dev, closure_identity.st_ino) == (
                    temporary_identity.st_dev,
                    temporary_identity.st_ino,
                ):
                    path.unlink()
            rollback_published_tree(destination, identity)
            raise
    finally:
        if descriptor >= 0:
            os.close(descriptor)
        temporary.unlink(missing_ok=True)
    return closure


def collect(config_sha: str) -> dict[str, Any]:
    claim = ROOT / "collector-once.claim"
    descriptor = os.open(
        claim,
        os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0),
        0o644,
    )
    try:
        payload = (
            json.dumps(
                {
                    "schema": "olmo-granite-primary-capacity-feasibility-collector-claim/v1",
                    "pid": os.getpid(),
                    "config_sha256": config_sha,
                    "started_unix": time.time(),
                },
                sort_keys=True,
            )
            + "\n"
        ).encode()
        write_all(descriptor, payload)
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
    command = [
        "ssh",
        "-o",
        "BatchMode=yes",
        f"ubuntu@{HOST}",
        "/home/ubuntu/model-mesh-20260926/runtime/bin/python",
        "-",
        str(REMOTE_CODE),
        config_sha,
        str(ATTEMPT),
    ]
    try:
        result = subprocess.run(
            command,
            input=_remote_script(),
            text=True,
            capture_output=True,
            timeout=600,
            check=False,
        )
    except subprocess.TimeoutExpired as error:
        with (ROOT / "collector-error-v1.json").open("x") as stream:
            json.dump(
                {
                    "schema": "olmo-granite-primary-capacity-feasibility-collector-error/v1",
                    "returncode": None,
                    "stdout": error.stdout or "",
                    "stderr": error.stderr or "",
                    "config_sha256": config_sha,
                    "timed_out": True,
                },
                stream,
                indent=2,
                sort_keys=True,
            )
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        raise
    if result.returncode != 0:
        error = ROOT / "collector-error-v1.json"
        with error.open("x") as stream:
            json.dump(
                {
                    "schema": "olmo-granite-primary-capacity-feasibility-collector-error/v1",
                    "returncode": result.returncode,
                    "stdout": result.stdout,
                    "stderr": result.stderr,
                    "config_sha256": config_sha,
                },
                stream,
                indent=2,
                sort_keys=True,
            )
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        raise subprocess.CalledProcessError(
            result.returncode, command, result.stdout, result.stderr
        )
    raw = result.stdout.encode()
    response_path = ROOT / "collector-response-v1.json"
    descriptor = os.open(
        response_path,
        os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0),
        0o644,
    )
    try:
        write_all(descriptor, raw)
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
    if read_regular(response_path) != raw:
        raise OSError("persisted collector response changed")
    return _finish(raw, config_sha)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config-sha256", required=True)
    parser.add_argument("--recover", action="store_true")
    args = parser.parse_args(argv)
    value = (
        _finish(read_regular(ROOT / "collector-response-v1.json"), args.config_sha256)
        if args.recover
        else collect(args.config_sha256)
    )
    print(json.dumps(value, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
