"""Collect paired-training metadata and physically close exactly two new endpoints."""

from __future__ import annotations

import hashlib
import tempfile
import stat
import shutil
import os
import ctypes
import base64
import json
import math
from pathlib import Path
import sys
import types
from typing import Any, Mapping


HERE = Path(__file__).resolve().parent
ROOT = HERE


FLAGS = {
    "quality_certified": False,
    "qualification_allowed": False,
    "route_qualified": False,
    "promotion_allowed": False,
    "winner_selected": False,
}
OBJECTIVES = {
    "pure_kl_control": {
        "label": "pure_kl_control",
        "ce_weight": 0.0,
        "kl_weight": 1.0,
        "normalized_prefix_cache_mse_weight": 0.0,
        "weight_sweep": False,
    },
    "kl_cache_0p02_treatment": {
        "label": "kl_cache_0p02_treatment",
        "ce_weight": 0.0,
        "kl_weight": 1.0,
        "normalized_prefix_cache_mse_weight": 0.02,
        "weight_sweep": False,
    },
}
CUDA = {
    "device": "cuda:0",
    "gpu_uuid": "GPU-6921986c-762e-7cca-b03f-abc354e13109",
    "external_owner_baseline": [],
    "minimum_free_bytes": 50 << 30,
    "allocator_limit_bytes": 44 << 30,
    "process_ceiling_bytes": 43 << 30,
    "minimum_host_available_bytes": 64 << 30,
    "process_rss_ceiling_bytes": 64 << 30,
    "disk_reserve_bytes": 30 << 30,
}
PRODUCER_SHA256 = "c041ee5b699e117536edbf6c7277b6ba9fd307a47aa601f7a214f57fd7d05172"
UPDATES = 960
PRIOR_UPDATES = 2496
CUMULATIVE_UPDATES = 3456
SCHEDULE_SHA256 = "c9c899cd0872f565dcf19badf05bf237f10f325ad7550ddb5584741501c77a32"
ARMS = ("pure_kl_control", "kl_cache_0p02_treatment")
PARAMETERS = {
    ARMS[0]: [
        ("encoder", [40, 4096, 256]),
        ("decoder", [40, 256, 2048]),
        ("bias", [40, 1, 2048]),
        ("residual_down", [40, 256, 64]),
        ("residual_up", [40, 64, 2048]),
        ("film_scale_weight", [40, 8, 256]),
        ("film_scale_bias", [40, 1, 256]),
        ("film_shift_weight", [40, 8, 256]),
        ("film_shift_bias", [40, 1, 256]),
    ],
}
PARAMETERS[ARMS[1]] = list(PARAMETERS[ARMS[0]])
FLOAT_STATE = [
    ("bias", [40, 1, 2048]),
    ("decoder", [40, 256, 2048]),
    ("encoder", [40, 4096, 256]),
    ("film_scale_bias", [40, 1, 256]),
    ("film_scale_weight", [40, 8, 256]),
    ("film_shift_bias", [40, 1, 256]),
    ("film_shift_weight", [40, 8, 256]),
    ("residual_down", [40, 256, 64]),
    ("residual_up", [40, 64, 2048]),
    ("x_mean", [40, 1, 4096]),
    ("x_scale", [40, 1, 4096]),
    ("y_mean", [40, 1, 2048]),
    ("y_scale", [40, 1, 2048]),
]
DIMENSIONS = {
    "source_layers": 36,
    "source_width": 2048,
    "target_layers": 40,
    "target_width": 2048,
    "rank": 256,
    "residual_rank": 64,
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def same_content(left: Mapping[str, Any], right: Mapping[str, Any]) -> bool:
    return (
        type(left.get("bytes")) is int
        and left.get("bytes") == right.get("bytes")
        and isinstance(left.get("sha256"), str)
        and len(left["sha256"]) == 64
        and left.get("sha256") == right.get("sha256")
    )


def validate_token_proof(
    row: Mapping[str, Any],
    event: Mapping[str, Any],
    proof: Mapping[str, Any],
    target: Mapping[str, Any],
    *,
    cached: bool,
) -> None:
    """Replay the helper's batched digests while binding flat frozen render IDs."""
    consumed = proof.get("consumed_input_ids")
    targets = proof.get("target_ids")
    prefix_count = target.get("prefix_ids", {}).get("count")
    if (
        not isinstance(consumed, list)
        or not isinstance(targets, list)
        or len(targets) != 64
        or any(type(value) is not int or value < 0 for value in [*consumed, *targets])
        or proof.get("target_ids_sha256") != canonical([targets])
        or proof.get("scored_tokens") != 64
        or canonical(targets) != target.get("target_ids", {}).get("sha256")
        or row.get("target_ids_sha256") != canonical(targets)
        or proof.get("input_ids_sha256") != canonical([consumed])
        or event.get("input_ids_sha256") != proof.get("input_ids_sha256")
    ):
        raise ValueError("training token digest changed")
    if cached:
        suffix = consumed
    else:
        if type(prefix_count) is not int or prefix_count <= 0:
            raise ValueError("training prefix contract changed")
        prefix = consumed[:prefix_count]
        suffix = consumed[prefix_count:]
        if (
            canonical(prefix) != target.get("prefix_ids", {}).get("sha256")
            or len(prefix) != prefix_count
        ):
            raise ValueError("training prefix IDs changed")
    if (
        len(suffix) != 64
        or suffix[1:] != targets[:-1]
        or canonical([*suffix, targets[-1]])
        != target.get("continuation_ids", {}).get("sha256")
    ):
        raise ValueError("training continuation IDs changed")


def validate_clip_evidence(row: Mapping[str, Any]) -> None:
    pre_clip = row.get("pre_clip_grad_norm")
    clip_norm = row.get("clip_norm")
    applied = row.get("clip_applied")
    scale = row.get("clip_scale")
    if (
        isinstance(pre_clip, bool)
        or not isinstance(pre_clip, (int, float))
        or pre_clip <= 0
        or isinstance(clip_norm, bool)
        or not isinstance(clip_norm, (int, float))
        or isinstance(scale, bool)
        or not isinstance(scale, (int, float))
    ):
        raise ValueError("training clip evidence changed")
    expected_applied = pre_clip > 1.0
    expected_scale = min(1.0, 1.0 / (pre_clip + 1e-6))
    if (
        clip_norm != 1.0
        or type(applied) is not bool
        or applied is not expected_applied
        or not math.isclose(scale, expected_scale, rel_tol=1e-7, abs_tol=1e-8)
    ):
        raise ValueError("training clip evidence changed")


def validate_training_update(
    row: Mapping[str, Any], expected: Mapping[str, Any]
) -> None:
    required = {
        "objective",
        "ce",
        "kl_native_to_mapped",
        "normalized_prefix_cache_mse",
        "cache_supervision_contribution",
        "objective_arithmetic_raw_equal",
        "loss",
        "pre_clip_grad_norm",
        "clip_norm",
        "clip_applied",
        "clip_scale",
        "input_cache_gradient_norm",
        "input_cache_gradient_tensors",
        "scored_tokens",
        "target_ids_sha256",
        "teacher_forward_trace",
        "teacher_full_prefix_proof",
        "mapped_forward_trace",
        "mapped_suffix_only_proof",
        "teacher_forward_calls",
        "mapped_forward_calls",
        "source_mappings",
        "optimizer_updates",
        "source_frozen",
        "recipient_frozen",
        "arm",
        "gradients",
        "phase_update",
        "prior_updates",
        "cumulative_update",
    }
    if set(row) != {"step", "epoch", "case_id", *required, *FLAGS}:
        raise ValueError("training row fields changed")
    if any(row.get(key) is not value for key, value in FLAGS.items()):
        raise ValueError("training row flags changed")
    if (row.get("step"), row.get("epoch"), row.get("case_id")) != (
        expected["step"],
        expected["epoch"],
        expected["case_id"],
    ):
        raise ValueError("training schedule changed")
    arm = expected.get("arm")
    if row.get("arm") != arm or arm not in ARMS:
        raise ValueError("training arm changed")
    if (
        row.get("objective") != OBJECTIVES[arm]
        or row.get("teacher_forward_calls") != 1
        or row.get("mapped_forward_calls") != 1
        or row.get("source_mappings") != 1
        or row.get("optimizer_updates") != 1
        or row.get("source_frozen") is not True
        or row.get("recipient_frozen") is not True
        or row.get("scored_tokens") != 64
    ):
        raise ValueError("training counters changed")
    if (
        row.get("phase_update") != expected["step"]
        or row.get("prior_updates") != PRIOR_UPDATES
        or row.get("cumulative_update") != PRIOR_UPDATES + expected["step"]
    ):
        raise ValueError("training cumulative schedule changed")
    numeric = (
        "ce",
        "kl_native_to_mapped",
        "normalized_prefix_cache_mse",
        "loss",
        "pre_clip_grad_norm",
        "clip_norm",
        "clip_scale",
        "input_cache_gradient_norm",
    )
    if any(
        isinstance(row.get(key), bool)
        or not isinstance(row.get(key), (int, float))
        or not __import__("math").isfinite(row[key])
        for key in numeric
    ):
        raise ValueError("training numeric evidence changed")
    if row["pre_clip_grad_norm"] <= 0 or row["input_cache_gradient_norm"] <= 0:
        raise ValueError("training gradients changed")
    validate_clip_evidence(row)
    expected_contribution = (
        0.02 * row["normalized_prefix_cache_mse"] if arm == ARMS[1] else 0.0
    )
    expected_loss = row["kl_native_to_mapped"] + expected_contribution
    if not __import__("math").isclose(
        row["loss"], expected_loss, rel_tol=1e-7, abs_tol=1e-8
    ) or not __import__("math").isclose(
        row["cache_supervision_contribution"],
        expected_contribution,
        rel_tol=1e-7,
        abs_tol=1e-8,
    ):
        raise ValueError("fixed objective arithmetic changed")
    if row.get("objective_arithmetic_raw_equal") is not True:
        raise ValueError("fixed objective raw arithmetic changed")
    if (
        type(row.get("input_cache_gradient_tensors")) is not int
        or row["input_cache_gradient_tensors"] <= 0
    ):
        raise ValueError("training gradient tensor count changed")
    gradients = row.get("gradients")
    expected_parameters = PARAMETERS[arm]
    gradient_rows = gradients.get("rows") if isinstance(gradients, Mapping) else None
    if (
        not isinstance(gradients, Mapping)
        or set(gradients) != {"parameters", "rows", "all_finite"}
        or gradients.get("parameters") != len(expected_parameters)
        or gradients.get("all_finite") is not True
        or not isinstance(gradient_rows, list)
        or len(gradient_rows) != len(expected_parameters)
    ):
        raise ValueError("training gradient inventory changed")
    for item, (name, shape) in zip(gradient_rows, expected_parameters, strict=True):
        if (
            not isinstance(item, Mapping)
            or set(item) != {"name", "shape", "norm", "sha256", "finite"}
            or item.get("name") != name
            or item.get("shape") != shape
            or item.get("finite") is not True
            or isinstance(item.get("norm"), bool)
            or not isinstance(item.get("norm"), (int, float))
            or not math.isfinite(item["norm"])
            or item["norm"] < 0
            or not isinstance(item.get("sha256"), str)
            or len(item["sha256"]) != 64
        ):
            raise ValueError("training gradient row changed")
    if not any(item["norm"] > 0 for item in gradient_rows):
        raise ValueError("adapter gradients are all zero")
    for trace_key, proof_key, cached in (
        ("teacher_forward_trace", "teacher_full_prefix_proof", False),
        ("mapped_forward_trace", "mapped_suffix_only_proof", True),
    ):
        trace = row.get(trace_key)
        proof = row.get(proof_key)
        if (
            not isinstance(trace, list)
            or len(trace) != 1
            or not isinstance(proof, Mapping)
        ):
            raise ValueError("training execution evidence changed")
        event = trace[0]
        target = expected.get("render_checks", {}).get("granite")
        if not isinstance(target, Mapping):
            raise ValueError("training frozen render evidence missing")
        validate_token_proof(row, event, proof, target, cached=cached)
        consumed = proof.get("consumed_input_ids")
        prefix_count = target.get("prefix_ids", {}).get("count")
        if (
            set(event)
            != {
                "model_id",
                "model_artifacts_sha256",
                "process_id",
                "purpose",
                "cache_present",
                "input_tokens",
                "input_ids_sha256",
                "prefix_tokens_forwarded",
                "used_native_prefix",
                "generated_native_prefix",
                "cache_seq_length",
            }
            or set(proof)
            != {
                "execution_kind",
                "input_tokens",
                "input_ids_sha256",
                "prefix_tokens",
                "cache_tokens_consumed",
                "scored_tokens",
                "target_ids",
                "target_ids_sha256",
                "consumed_input_ids",
            }
            or event.get("model_id") != "granite"
            or event.get("model_artifacts_sha256")
            != "696ec44a0e05f3f599c9157a9daa70e5d08fa2a5723a5bf69e08020f9b121e0a"
            or event.get("purpose")
            != (
                f"cache_supervision_{arm}_mapped"
                if cached
                else f"cache_supervision_{arm}_teacher"
            )
            or event.get("cache_present") is not cached
            or event.get("input_ids_sha256") != proof.get("input_ids_sha256")
            or type(event.get("process_id")) is not int
            or event["process_id"] <= 0
            or not isinstance(consumed, list)
            or event.get("input_tokens") != len(consumed)
            or proof.get("input_tokens") != len(consumed)
            or proof.get("prefix_tokens") != prefix_count
        ):
            raise ValueError("training trace changed")
        if cached:
            if (
                proof.get("execution_kind") != "cached_suffix"
                or proof.get("cache_tokens_consumed") != proof.get("prefix_tokens")
                or event.get("prefix_tokens_forwarded") != 0
                or event.get("used_native_prefix") is not False
                or event.get("generated_native_prefix") is not False
                or event.get("cache_seq_length") != prefix_count
                or len(consumed) != 64
            ):
                raise ValueError("mapped suffix proof changed")
        elif (
            proof.get("execution_kind") != "native_full"
            or proof.get("cache_tokens_consumed") != 0
            or event.get("used_native_prefix") is not True
            or event.get("generated_native_prefix") is not True
            or event.get("cache_seq_length") != 0
            or event.get("prefix_tokens_forwarded") != prefix_count
            or len(consumed) != prefix_count + 64
        ):
            raise ValueError("teacher full-prefix proof changed")


def validate_resource_row(row: Mapping[str, Any], child_pid: int) -> None:
    expected = {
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
    if set(row) != expected:
        raise ValueError("resource row fields changed")
    processes = row.get("processes")
    if not isinstance(processes, list) or any(
        not isinstance(item, Mapping)
        or set(item) != {"pid", "used_bytes"}
        or type(item["pid"]) is not int
        or type(item["used_bytes"]) is not int
        or item["used_bytes"] < 0
        for item in processes
    ):
        raise ValueError("resource process rows changed")
    if len(processes) != 1 or {item["pid"] for item in processes} != {child_pid}:
        raise ValueError("resource owners changed")
    own = sum(item["used_bytes"] for item in processes if item["pid"] == child_pid)
    if row.get("own_bytes") != own:
        raise ValueError("resource own-bytes changed")
    gpu = row.get("gpu")
    host = row.get("host_memory")
    integer_fields = (
        "own_bytes",
        "free_disk_bytes",
        "allocated_bytes",
        "reserved_bytes",
        "peak_allocated_bytes",
        "peak_reserved_bytes",
    )
    if (
        not isinstance(gpu, Mapping)
        or set(gpu) != {"uuid", "free_bytes", "total_bytes"}
        or not isinstance(host, Mapping)
        or set(host) != {"available_bytes", "process_rss_bytes"}
        or any(type(row.get(key)) is not int or row[key] < 0 for key in integer_fields)
        or any(
            type(gpu.get(key)) is not int or gpu[key] < 0
            for key in ("free_bytes", "total_bytes")
        )
        or any(
            type(host.get(key)) is not int or host[key] < 0
            for key in ("available_bytes", "process_rss_bytes")
        )
        or isinstance(row.get("unix"), bool)
        or not isinstance(row.get("unix"), (int, float))
        or not math.isfinite(row["unix"])
        or gpu.get("uuid") != CUDA["gpu_uuid"]
        or gpu["total_bytes"] <= 0
        or gpu["free_bytes"] > gpu["total_bytes"]
        or host["available_bytes"] < CUDA["minimum_host_available_bytes"]
        or host["process_rss_bytes"] > CUDA["process_rss_ceiling_bytes"]
        or row["free_disk_bytes"] < CUDA["disk_reserve_bytes"]
        or row["allocated_bytes"] > row["reserved_bytes"]
        or row["allocated_bytes"] > row["peak_allocated_bytes"]
        or row["reserved_bytes"] > row["peak_reserved_bytes"]
        or row["peak_allocated_bytes"] > CUDA["allocator_limit_bytes"]
        or row["peak_reserved_bytes"] > CUDA["allocator_limit_bytes"]
        or own > CUDA["process_ceiling_bytes"]
    ):
        raise ValueError("resource process ceiling exceeded")


def validate_admission(admission: Mapping[str, Any], child_pid: int) -> None:
    if set(admission) != {
        "schema",
        "gpu",
        "host_memory",
        "processes",
        "own_bytes",
        "free_disk_bytes",
        "unix",
        *FLAGS,
    } or any(admission.get(key) is not value for key, value in FLAGS.items()):
        raise ValueError("admission fields changed")
    gpu, host, processes = (
        admission.get("gpu"),
        admission.get("host_memory"),
        admission.get("processes"),
    )
    if (
        admission.get("schema")
        != "qwen-granite-cache-supervision-paired-training-admission/v1"
        or not isinstance(gpu, Mapping)
        or set(gpu) != {"uuid", "total_bytes", "free_bytes"}
        or not isinstance(host, Mapping)
        or set(host) != {"available_bytes", "process_rss_bytes"}
        or not isinstance(processes, list)
        or len({item.get("pid") for item in processes}) != len(processes)
        or any(
            not isinstance(item, Mapping)
            or set(item) != {"pid", "used_bytes"}
            or type(item["pid"]) is not int
            or item["pid"] <= 0
            or type(item["used_bytes"]) is not int
            or item["used_bytes"] < 0
            for item in processes
        )
    ):
        raise ValueError("admission structure changed")
    numeric = [
        admission.get("own_bytes"),
        admission.get("free_disk_bytes"),
        gpu.get("total_bytes"),
        gpu.get("free_bytes"),
        host.get("available_bytes"),
        host.get("process_rss_bytes"),
    ]
    if (
        any(type(value) is not int or value < 0 for value in numeric)
        or not isinstance(admission.get("unix"), (int, float))
        or isinstance(admission.get("unix"), bool)
        or not math.isfinite(admission["unix"])
        or gpu["uuid"] != CUDA["gpu_uuid"]
        or gpu["total_bytes"] <= 0
        or gpu["free_bytes"] > gpu["total_bytes"]
        or gpu["free_bytes"] < CUDA["minimum_free_bytes"]
        or host["available_bytes"] < CUDA["minimum_host_available_bytes"]
        or host["process_rss_bytes"] > CUDA["process_rss_ceiling_bytes"]
        or admission["free_disk_bytes"] < CUDA["disk_reserve_bytes"]
        or admission["own_bytes"] > CUDA["process_ceiling_bytes"]
    ):
        raise ValueError("admission capacity changed")
    if processes != CUDA["external_owner_baseline"] or admission["own_bytes"] != 0:
        raise ValueError("admission owners changed")


def validate_optimizer_state(value: Mapping[str, Any], arm: str, step: int) -> None:
    expected = PARAMETERS[arm]
    if (
        set(value) != {"schema", "parameters", "expected_step", "rows", "group", *FLAGS}
        or value.get("schema")
        != "qwen-granite-cache-supervision-paired-training-optimizer-state/v1"
        or value.get("parameters") != len(expected)
        or value.get("expected_step") != step
        or value.get("group")
        != {
            "lr": 1e-5,
            "eps": 1e-6,
            "weight_decay": 0.01,
            "foreach": False,
            "betas": [0.9, 0.999],
        }
        or any(value.get(key) is not flag for key, flag in FLAGS.items())
    ):
        raise ValueError("optimizer state changed")
    rows = value.get("rows")
    if not isinstance(rows, list) or len(rows) != len(expected):
        raise ValueError("optimizer rows changed")
    for row, (name, shape) in zip(rows, expected, strict=True):
        if (
            not isinstance(row, Mapping)
            or set(row) != {"name", "shape", "step"}
            or row.get("name") != name
            or row.get("shape") != shape
            or row.get("step") != float(step)
        ):
            raise ValueError("optimizer parameter inventory changed")


def validate_endpoint_manifest(value: Mapping[str, Any]) -> None:
    """Validate the producer's floating state manifest, excluding selected int64."""
    if (
        set(value) != {"tensor_count", "finite", "tensors", "manifest_sha256"}
        or value.get("tensor_count") != len(FLOAT_STATE)
        or value.get("finite") is not True
        or not isinstance(value.get("tensors"), list)
        or len(value["tensors"]) != len(FLOAT_STATE)
    ):
        raise ValueError("endpoint manifest changed")
    for row, (name, shape) in zip(value["tensors"], FLOAT_STATE, strict=True):
        if (
            not isinstance(row, Mapping)
            or set(row)
            != {
                "name",
                "shape",
                "count",
                "dtype",
                "device",
                "native_sha256",
                "finite",
            }
            or row.get("name") != name
            or row.get("shape") != shape
            or row.get("count") != math.prod(shape)
            or row.get("dtype") != "torch.float32"
            or row.get("device") != "cuda"
            or row.get("finite") is not True
            or not isinstance(row.get("native_sha256"), str)
            or len(row["native_sha256"]) != 64
        ):
            raise ValueError("endpoint manifest tensor changed")
    body = {key: value[key] for key in ("tensor_count", "finite", "tensors")}
    if value.get("manifest_sha256") != canonical(body):
        raise ValueError("endpoint manifest digest changed")


REMOTE_CHECK = r"""
import base64,fcntl,hashlib,json,math,os,pathlib,signal,subprocess,sys,time,types,stat as statmod
root=pathlib.Path(sys.argv[1]);installed=json.loads(sys.argv[2]);code=root/'code-v1';parent=root/'attempt-v1';run=parent/'run-v1';config_path=code/'protocol-gh200-v1.json'
claim=root/'collector-once.claim'
try:
 fd=os.open(claim,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600);payload=(json.dumps({'schema':'qwen-granite-cache-supervision-paired-training-collector-claim/v1','collector_sha256':installed.get('collect_training.py')},sort_keys=True)+'\n').encode();view=memoryview(payload)
 while view:
  count=os.write(fd,view)
  if count<=0:raise RuntimeError('collector claim short write')
  view=view[count:]
 os.fsync(fd);os.close(fd)
except FileExistsError:raise RuntimeError('remote collector claim already exists')
FLAGS={'quality_certified':False,'qualification_allowed':False,'route_qualified':False,'promotion_allowed':False,'winner_selected':False}
CUDA={'device':'cuda:0','gpu_uuid':'GPU-6921986c-762e-7cca-b03f-abc354e13109','external_owner_baseline':[],'minimum_free_bytes':50<<30,'allocator_limit_bytes':44<<30,'process_ceiling_bytes':43<<30,'minimum_host_available_bytes':64<<30,'process_rss_ceiling_bytes':64<<30,'disk_reserve_bytes':30<<30}
ARMS=['pure_kl_control','kl_cache_0p02_treatment'];UPDATES=960;PRIOR=2496;CUMULATIVE=3456;SCHEDULE_SHA='c9c899cd0872f565dcf19badf05bf237f10f325ad7550ddb5584741501c77a32'
def deadline(_s,_f):raise TimeoutError('training physical closure exceeded 600 seconds')
signal.signal(signal.SIGALRM,deadline);signal.alarm(600)
snapshots={}
def snapshot(path):
 key=str(path)
 if key in snapshots:return snapshots[key]
 fd=os.open(path,os.O_RDONLY|getattr(os,'O_NOFOLLOW',0))
 try:
  before=os.fstat(fd)
  if not statmod.S_ISREG(before.st_mode):raise RuntimeError('nonregular path: '+key)
  chunks=[]
  while True:
   block=os.read(fd,8<<20)
   if not block:break
   chunks.append(block)
  raw=b''.join(chunks);after=os.fstat(fd);current=path.lstat();identity=lambda v:(v.st_dev,v.st_ino,v.st_size,v.st_mtime_ns)
  if identity(before)!=identity(after) or identity(after)!=identity(current) or len(raw)!=after.st_size:raise RuntimeError('file changed during snapshot: '+key)
  snapshots[key]=raw;return raw
 finally:os.close(fd)
def sha(path):return hashlib.sha256(snapshot(path)).hexdigest()
def bind(path):
 raw=snapshot(path);return {'path':str(path),'bytes':len(raw),'sha256':hashlib.sha256(raw).hexdigest()}
def statrow(path):
 fd=os.open(path,os.O_RDONLY|getattr(os,'O_NOFOLLOW',0))
 try:
  before=os.fstat(fd);after=os.fstat(fd);current=path.lstat();identity=lambda v:(v.st_dev,v.st_ino,v.st_size,v.st_mtime_ns)
  if not statmod.S_ISREG(before.st_mode) or identity(before)!=identity(after) or identity(after)!=identity(current):raise RuntimeError('historical stat changed: '+str(path))
  return {'path':str(path),'bytes':before.st_size,'device':before.st_dev,'inode':before.st_ino,'mtime_ns':before.st_mtime_ns}
 finally:os.close(fd)
def read(path):
 value=json.loads(snapshot(path).decode());
 if not isinstance(value,dict):raise RuntimeError('metadata object changed: '+str(path))
 return value
def lines(path):return [json.loads(x) for x in snapshot(path).decode().splitlines() if x]
def exact(value,keys,label):
 if set(value)!=set(keys):raise RuntimeError(label+' keys changed')
def flags(value,label):
 if any(value.get(k) is not v for k,v in FLAGS.items()):raise RuntimeError(label+' flags changed')
def finite(value):return not isinstance(value,bool) and isinstance(value,(int,float)) and math.isfinite(value)
def check(value,path):
 if value!=bind(path):raise RuntimeError('binding changed: '+str(path))
def manifest(value,label):
 exact(value,{'tensor_count','finite','tensors','manifest_sha256'},label);body={k:value[k] for k in ('tensor_count','finite','tensors')}
 if value['finite'] is not True or value['tensor_count']!=len(value['tensors']) or value['manifest_sha256']!=hashlib.sha256(json.dumps(body,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest():raise RuntimeError(label+' digest changed')
 for row in value['tensors']:
  if set(row)!={'name','shape','count','dtype','device','native_sha256','finite'} or row['finite'] is not True or len(row['native_sha256'])!=64:raise RuntimeError(label+' tensor row changed')
if installed.get('training_phase.py')!='c041ee5b699e117536edbf6c7277b6ba9fd307a47aa601f7a214f57fd7d05172':raise RuntimeError('reviewed producer changed')
for name,want in installed.items():
 path=code/name
 if path.is_symlink() or not path.is_file() or sha(path)!=want:raise RuntimeError('installed file changed: '+name)
config=read(config_path);config_sha=sha(config_path)
driver_path=code/'training_phase.py';phase=types.ModuleType('phase');phase.__file__=str(driver_path);exec(compile(snapshot(driver_path),str(driver_path),'exec'),phase.__dict__)
collector_path=code/'collect_training.py';collector=types.ModuleType('collector');collector.__file__=str(collector_path);exec(compile(snapshot(collector_path),str(collector_path),'exec'),collector.__dict__)
validated=phase.validate_config(config,config_path,config_sha,snapshot(config_path))
if set(config)!=phase.TOP_KEYS or config['schema']!=phase.CONFIG_SCHEMA or config['cuda']!=CUDA or config['timeout_seconds']!=3600 or config['inner_timeout_seconds']!=3480:raise RuntimeError('config contract changed')
dispatch=read(parent/'dispatch.json');monitor=read(parent/'monitor-launch.json');launch=read(parent/'launch.json');end=read(parent/'exit.json');runrow=read(run/'RUN.json');work=read(run/'WORK-COMPLETE.json');result=read(run/'result.json')
for label,row in (('dispatch',dispatch),('monitor',monitor),('launch',launch),('exit',end)):flags(row,label)
exact(dispatch,{'schema','monitor_pid','unix','config_sha256','output',*FLAGS},'dispatch');exact(monitor,{*dispatch,'arguments'},'monitor');exact(launch,{'pid','monitor_pid','started_unix','timeout_seconds','config_sha256','cublas_workspace_config',*FLAGS},'launch');exact(end,{*launch,'finished_unix','returncode','timed_out','signals_received','signals_sent','child_reaped'},'exit');exact(runrow,{'schema','pid','started_unix','config_sha256','worker_id','arm_order'},'RUN');exact(work,{'schema','pid','completed_unix','config_sha256','result',*FLAGS},'WORK');flags(work,'WORK')
if dispatch.get('schema')!='qwen-granite-cache-supervision-paired-training-dispatch/v1' or monitor.get('schema')!='qwen-granite-cache-supervision-paired-training-monitor-launch/v1' or runrow.get('schema')!='qwen-granite-cache-supervision-paired-training-run/v1' or work.get('schema')!='qwen-granite-cache-supervision-paired-training-work-complete/v1':raise RuntimeError('lifecycle schema changed')
child=launch.get('pid');monitor_pid=launch.get('monitor_pid')
if type(child) is not int or child<=0 or type(monitor_pid) is not int or monitor_pid<=0 or child==monitor_pid:raise RuntimeError('lifecycle PID contract changed')
expected_monitor_args=['/home/ubuntu/model-mesh-20260926/venv/bin/python',str(code/'bounded_launcher.py'),'--config',str(config_path),'--config-sha256',config_sha,'--monitor']
if dispatch.get('output')!=str(run) or monitor.get('output')!=str(run) or monitor.get('arguments')!=expected_monitor_args or not dispatch.get('config_sha256')==monitor.get('config_sha256')==launch.get('config_sha256')==runrow.get('config_sha256')==work.get('config_sha256')==config_sha or not dispatch.get('monitor_pid')==monitor.get('monitor_pid')==monitor_pid or not child==end.get('pid')==runrow.get('pid')==work.get('pid') or any(end.get(key)!=launch.get(key) for key in ('pid','monitor_pid','started_unix','timeout_seconds','config_sha256','cublas_workspace_config')) or launch.get('timeout_seconds')!=3600 or launch.get('cublas_workspace_config')!=':4096:8' or end.get('returncode')!=0 or end.get('timed_out') is not False or end.get('signals_received')!=[] or end.get('signals_sent')!=[] or end.get('child_reaped') is not True or work.get('result')!=bind(run/'result.json') or runrow.get('arm_order')!=ARMS:raise RuntimeError('lifecycle changed')
times=[dispatch.get('unix'),monitor.get('unix'),launch.get('started_unix'),runrow.get('started_unix'),work.get('completed_unix'),end.get('finished_unix')]
if any(not finite(v) or v<=0 for v in times) or times[0]!=times[1] or times!=sorted(times):raise RuntimeError('lifecycle chronology changed')
for path in parent.rglob('*'):
 if path.is_symlink():raise RuntimeError('symlink in output')
for name in ('FAILED.json','primary-error.json','cleanup-error.json','cleanup-error-state.json'):
 if (run/name).exists():raise RuntimeError('failure marker present: '+name)
result_keys={'schema','config_sha256','arm_order','arms','endpoints','cleanups','updates_per_arm','optimizer_steps','prior_updates','cumulative_updates','fresh_optimizer_each_arm','optimizer_state_resumed','strict_zero_cleanups','training_performed','dev_source_values_loaded','dev_evaluation_performed','historical_tensor_files_hashed','new_endpoint_files_hashed','tensor_inventory','resources','proposal','runtime_serialization_amendment','runtime_serialization_review','feasibility_acceptance','cache_capture_acceptance','prior_training_acceptance','data','training_source_manifest',*FLAGS}
exact(result,result_keys,'result');flags(result,'result')
if result['schema']!='qwen-granite-cache-supervision-paired-training-result/v1' or result['config_sha256']!=config_sha or result['arm_order']!=ARMS or set(result['arms'])!=set(ARMS) or result['updates_per_arm']!=UPDATES or result['optimizer_steps']!=2*UPDATES or result['prior_updates']!=PRIOR or result['cumulative_updates']!=CUMULATIVE or result['fresh_optimizer_each_arm'] is not True or result['optimizer_state_resumed'] is not False or result['strict_zero_cleanups']!=2 or result['training_performed'] is not True or result['dev_source_values_loaded'] is not False or result['dev_evaluation_performed'] is not False or result['historical_tensor_files_hashed']!=0 or result['new_endpoint_files_hashed']!=2:raise RuntimeError('result changed')
check(result['resources'],run/'resources.jsonl');check(result['tensor_inventory'],run/'tensor-inventory.json')
for key in ('proposal','runtime_serialization_amendment','runtime_serialization_review','feasibility_acceptance','cache_capture_acceptance','prior_training_acceptance','data','training_source_manifest'):
 if result[key]!=config[key]:raise RuntimeError('result lineage changed: '+key)
data=validated['data'];cases=data['training_cases'];order=data['training_order'];indexed={str(row['id']):row for row in cases};schedule=[{'step':i,'epoch':1,'case_id':str(row['case_id'])} for i,row in enumerate(order,1)]
if len(cases)!=UPDATES or len(order)!=UPDATES or len(indexed)!=UPDATES or set(indexed)!={r['case_id'] for r in schedule}:raise RuntimeError('TRAIN schedule changed')
source_rows={str(r['case_id']):r for r in validated['source_manifest']['records']};endpoint_rows=[]
for arm in ARMS:
 armroot=run/arm;updates=lines(armroot/'updates.jsonl');summary=read(armroot/'summary.json');first=read(armroot/'optimizer-state-after-first-update.json');final=read(armroot/'optimizer-state-final.json');endpoint=read(armroot/f'adapter-endpoint-{arm}-03456.json');change=read(armroot/'endpoint-change-proof.json');historical=read(armroot/'historical-checkpoint-identities.json');frozen=read(armroot/'ENDPOINT-FROZEN.json');before=read(armroot/'model-before.json');after=read(armroot/'model-after.json');cleanup=read(armroot/'cleanup.json')
 if len(updates)!=UPDATES:raise RuntimeError('training update count changed')
 for expected,row in zip(schedule,updates):
  expected={**expected,'render_checks':indexed[expected['case_id']]['render_checks'],'arm':arm};collector.validate_training_update(row,expected)
  for trace_name in ('teacher_forward_trace','mapped_forward_trace'):
   if row[trace_name][0].get('process_id')!=child:raise RuntimeError('training trace PID changed')
 collector.validate_optimizer_state(first,arm,1);collector.validate_optimizer_state(final,arm,UPDATES)
 flags(summary,'summary');flags(endpoint,'endpoint');flags(change,'change');flags(historical,'historical');flags(frozen,'frozen')
 if summary.get('schema')!='qwen-granite-cache-supervision-paired-training-arm-summary/v1' or summary.get('arm')!=arm or summary.get('updates')!=UPDATES or summary.get('objective')!=arm or summary.get('schedule_sha256')!=SCHEDULE_SHA or summary.get('prior_updates')!=PRIOR or summary.get('cumulative_updates')!=CUMULATIVE or summary.get('fresh_optimizer') is not True or summary.get('optimizer_state_resumed') is not False or not finite(summary.get('training_seconds')) or summary['training_seconds']<=0:raise RuntimeError('arm summary changed')
 if endpoint.get('schema')!='qwen-granite-cache-supervision-paired-training-checkpoint/v1' or endpoint.get('label')!=f'{arm}_endpoint_03456' or endpoint.get('step')!=CUMULATIVE or endpoint.get('prior_updates')!=PRIOR or endpoint.get('added_updates')!=UPDATES or endpoint.get('cumulative_updates')!=CUMULATIVE or endpoint.get('optimizer_steps')!=UPDATES or endpoint.get('fresh_optimizer') is not True or endpoint.get('optimizer_state_resumed') is not False or endpoint.get('dimensions')!=phase.DIMENSIONS or endpoint.get('mapping')!='normalized_depth' or endpoint.get('seed')!=phase.SEED or endpoint.get('objective')!=arm:raise RuntimeError('endpoint metadata changed')
 manifest(endpoint['adapter_manifest'],'endpoint manifest');collector.validate_endpoint_manifest(endpoint['adapter_manifest'])
 expected_count=13
 if endpoint['adapter_manifest']['tensor_count']!=expected_count or endpoint.get('raw_tensor_bytes')!=278282560:raise RuntimeError('endpoint inventory changed')
 if endpoint.get('serialized_bytes_maximum')!=(config['tensor_budget']['control_endpoint_serialized_bytes_maximum'] if arm==ARMS[0] else config['tensor_budget']['treatment_endpoint_serialized_bytes_maximum']):raise RuntimeError('endpoint bound changed')
 if set(change)!={'schema','arm','starting_manifest_sha256','endpoint_manifest_sha256','base_tensors','added_tensors','changed_base_tensors',*FLAGS} or change.get('schema')!='qwen-granite-cache-supervision-paired-endpoint-change-proof/v1' or change.get('arm')!=arm or change.get('starting_manifest_sha256')!=validated['starting_manifest']['manifest_sha256'] or change.get('endpoint_manifest_sha256')!=endpoint['adapter_manifest']['manifest_sha256'] or change.get('base_tensors')!=13 or change.get('added_tensors')!=0 or type(change.get('changed_base_tensors')) is not int or change['changed_base_tensors']<=0:raise RuntimeError('endpoint change proof changed')
 if historical.get('schema')!='qwen-granite-cache-supervision-paired-historical-identities/v1' or historical.get('arm')!=arm or historical.get('starting',{}).get('before')!=validated['starting_accepted_stat'] or historical.get('starting',{}).get('after')!=validated['starting_accepted_stat'] or historical.get('seeded',{}).get('before')!=validated['seeded_accepted_stat'] or historical.get('seeded',{}).get('after')!=validated['seeded_accepted_stat'] or historical.get('historical_tensor_files_hashed')!=0:raise RuntimeError('historical checkpoint identity changed')
 if frozen.get('schema')!='qwen-granite-cache-supervision-paired-training-endpoint-frozen/v1' or frozen.get('arm')!=arm or frozen.get('endpoint')!=bind(armroot/f'adapter-endpoint-{arm}-03456.json') or frozen.get('summary')!=bind(armroot/'summary.json') or frozen.get('endpoint_change_proof')!=bind(armroot/'endpoint-change-proof.json') or frozen.get('final_optimizer_state')!=bind(armroot/'optimizer-state-final.json') or frozen.get('updates')!=UPDATES or frozen.get('cumulative_updates')!=CUMULATIVE or frozen.get('evaluation_observed') is not False:raise RuntimeError('endpoint freeze changed')
 if before!=after or before!=validated['accepted_target_model_manifest']:raise RuntimeError('recipient model changed')
 if cleanup!={'allocated_bytes':0,'reserved_bytes':0,'strict_zero':True}:raise RuntimeError('strict zero cleanup changed')
 expected_arm={'summary':'summary.json','endpoint':f'adapter-endpoint-{arm}-03456.json','endpoint_frozen':'ENDPOINT-FROZEN.json','endpoint_change_proof':'endpoint-change-proof.json','optimizer_state_after_first_update':'optimizer-state-after-first-update.json','optimizer_state_final':'optimizer-state-final.json','historical_checkpoint_identities':'historical-checkpoint-identities.json'}
 if set(result['arms'][arm])!=set(expected_arm) or any(result['arms'][arm][k]!=bind(armroot/v) for k,v in expected_arm.items()):raise RuntimeError('result arm binding changed')
 if result['cleanups'].get(arm)!=bind(armroot/'cleanup.json'):raise RuntimeError('result cleanup changed')
 if result['endpoints'][ARMS.index(arm)]!=bind(armroot/f'adapter-endpoint-{arm}-03456.json'):raise RuntimeError('result endpoint changed')
 endpoint_rows.append((arm,endpoint,armroot/f'adapter-endpoint-{arm}-03456.pt'))
controls=read(run/'runtime-controls.json');flags(controls,'controls');exact(controls,{'schema','seed','arm_order','cuda_visible_devices','cublas_workspace_config','deterministic_algorithms','matmul_allow_tf32','cudnn_allow_tf32','allocator_limit_bytes',*FLAGS},'controls')
if controls['schema']!='qwen-granite-cache-supervision-paired-training-runtime-controls/v1' or controls['seed']!=phase.SEED or controls['arm_order']!=ARMS or controls['cuda_visible_devices']!=CUDA['gpu_uuid'] or controls['cublas_workspace_config']!=':4096:8' or controls['deterministic_algorithms'] is not True or controls['matmul_allow_tf32'] is not False or controls['cudnn_allow_tf32'] is not False or controls['allocator_limit_bytes']!=CUDA['allocator_limit_bytes']:raise RuntimeError('runtime controls changed')
admission=read(run/'admission.json');collector.validate_admission(admission,child)
resources=lines(run/'resources.jsonl');stages=[*[x for arm in ARMS for x in ([f'{arm}-target-model-loaded']+[f'{arm}-update-{i}' for i in range(1,UPDATES+1)])],'completed']
if [r.get('stage') for r in resources]!=stages:raise RuntimeError('resource stages changed')
gpu_total=admission['gpu']['total_bytes'];resource_times=[]
for row in resources:
 collector.validate_resource_row(row,child);resource_times.append(row['unix'])
 if row['gpu']['total_bytes']!=gpu_total or row['gpu']['uuid']!=CUDA['gpu_uuid'] or row['gpu']['free_bytes']>gpu_total or row['host_memory']['available_bytes']<CUDA['minimum_host_available_bytes'] or row['host_memory']['process_rss_bytes']>CUDA['process_rss_ceiling_bytes'] or row['free_disk_bytes']<CUDA['disk_reserve_bytes'] or row['allocated_bytes']>row['reserved_bytes'] or row['allocated_bytes']>row['peak_allocated_bytes'] or row['reserved_bytes']>row['peak_reserved_bytes'] or row['peak_allocated_bytes']>CUDA['allocator_limit_bytes'] or row['peak_reserved_bytes']>CUDA['allocator_limit_bytes']:raise RuntimeError('resource cap changed')
if resource_times!=sorted(resource_times) or resource_times[0]<runrow['started_unix'] or resource_times[-1]>work['completed_unix']:raise RuntimeError('resource chronology changed')
tensor_inventory=read(run/'tensor-inventory.json');flags(tensor_inventory,'tensor inventory')
if tensor_inventory.get('schema')!='qwen-granite-cache-supervision-paired-training-tensor-inventory/v1' or tensor_inventory.get('records')!=result['endpoints'] or tensor_inventory.get('new_tensor_files')!=2 or tensor_inventory.get('historical_tensor_files_hashed')!=0:raise RuntimeError('tensor inventory changed')
pids={child,monitor_pid}
if any(pathlib.Path('/proc',str(pid)).exists() for pid in pids):raise RuntimeError('task still alive')
with pathlib.Path(config['lock']['path']).open('r') as lock:
 lock_identity=os.fstat(lock.fileno())
 if (lock_identity.st_dev,lock_identity.st_ino)!=(config['lock']['device'],config['lock']['inode']):raise RuntimeError('lock identity changed')
 fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB);fcntl.flock(lock.fileno(),fcntl.LOCK_UN)
raw=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,used_gpu_memory','--format=csv,noheader,nounits'],text=True,timeout=15)
owners={int(parts[1].strip()) for line in raw.splitlines() if line.strip() for parts in [line.split(',')] if parts[0].strip()==CUDA['gpu_uuid']}
if owners!=set():raise RuntimeError('GPU owner closure changed')
metadata={};metadata_bindings={}
for path in sorted(parent.rglob('*')):
 if path.is_symlink():raise RuntimeError('symlink in output')
 if path.is_file() and path.suffix!='.pt':
  if path.suffix not in {'.json','.jsonl','.log'}:raise RuntimeError('unexpected output file')
  name=str(path.relative_to(parent));raw=snapshot(path);metadata[name]=base64.b64encode(raw).decode();metadata_bindings[name]={'path':str(path),'bytes':len(raw),'sha256':hashlib.sha256(raw).hexdigest()}
expected={'dispatch.json','monitor-launch.json','monitor.log','launch.json','run.log','exit.json','run-v1/RUN.json','run-v1/admission.json','run-v1/runtime-controls.json','run-v1/resources.jsonl','run-v1/tensor-inventory.json','run-v1/result.json','run-v1/WORK-COMPLETE.json'}
for arm in ARMS:
 expected|={f'run-v1/{arm}/{name}' for name in ('updates.jsonl','summary.json','optimizer-state-after-first-update.json','optimizer-state-final.json','endpoint-change-proof.json',f'adapter-endpoint-{arm}-03456.json','historical-checkpoint-identities.json','ENDPOINT-FROZEN.json','model-before.json','model-after.json','cleanup.json')}
if set(metadata)!=expected or len(metadata)!=35 or sum(v['bytes'] for v in metadata_bindings.values())>512<<20:raise RuntimeError('metadata inventory changed')
tensor_files=sorted(path for path in parent.rglob('*.pt'));expected_tensors=sorted(path for _,_,path in endpoint_rows)
if tensor_files!=expected_tensors:raise RuntimeError('tensor inventory changed')
print(json.dumps({'phase':'prehash-metadata-validated'}),file=sys.stderr,flush=True)
source_stats=[]
for expected in schedule:
 row=source_rows[expected['case_id']];observed=statrow(pathlib.Path(row['file']['path']))
 if observed!=row['stat_identity']:raise RuntimeError('source stat changed')
 source_stats.append(observed)
if len({(r['device'],r['inode']) for r in source_stats})!=UPDATES:raise RuntimeError('source stat uniqueness changed')
starting_stat=statrow(pathlib.Path(config['starting_checkpoint']['path']));seeded_stat=statrow(pathlib.Path(config['seeded_control_checkpoint']['path']))
if starting_stat!=validated['starting_accepted_stat'] or seeded_stat!=validated['seeded_accepted_stat']:raise RuntimeError('historical checkpoint stat changed')
endpoint_bindings={};endpoint_stats={}
for arm,endpoint,path in endpoint_rows:
 before=statrow(path);binding=bind(path);after=statrow(path);maximum=endpoint['serialized_bytes_maximum']
 if before!=after or binding!=endpoint['checkpoint'] or binding['bytes']>maximum:raise RuntimeError('endpoint tensor changed')
 endpoint_bindings[arm]=binding;endpoint_stats[arm]=after
print(json.dumps({'phase':'endpoint-hash-complete','files':2}),file=sys.stderr,flush=True)
receipt={'schema':'qwen-granite-cache-supervision-paired-training-physical-closure/v1','verdict':'PASS_CACHE_SUPERVISION_PAIRED_TRAINING_PHYSICAL_CLOSURE','unix':time.time(),'config':bind(config_path),'result':bind(run/'result.json'),'work':bind(run/'WORK-COMPLETE.json'),'exit':bind(parent/'exit.json'),'installed':installed,'prehash_metadata_validated':True,'source_files_statted':UPDATES,'source_stat_identities':source_stats,'historical_source_files_rehashed':0,'starting_checkpoint_statted':True,'starting_checkpoint_stat':starting_stat,'starting_checkpoint_rehashed':False,'seeded_control_checkpoint_statted':True,'seeded_control_checkpoint_stat':seeded_stat,'seeded_control_checkpoint_rehashed':False,'new_endpoint_files_rehashed':2,'endpoints':endpoint_bindings,'endpoint_stats':endpoint_stats,'task_pids_absent':sorted(pids),'original_lock_released':True,'external_owner_baseline_preserved':True,'strict_zero_cleanups':2,'contains_tensors':False,'files':metadata_bindings,**FLAGS}
signal.alarm(0);print(json.dumps({'files':metadata,'closure':receipt},sort_keys=True))
"""


def read_regular_identity(path: Path) -> tuple[bytes, tuple[int, int, int, int]]:
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode):
            raise ValueError(f"regular file required: {path}")
        chunks: list[bytes] = []
        while True:
            block = os.read(descriptor, 8 << 20)
            if not block:
                break
            chunks.append(block)
        raw = b"".join(chunks)
        after = os.fstat(descriptor)
        current = path.lstat()

        def identity(value: os.stat_result) -> tuple[int, int, int, int]:
            return (value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns)

        if (
            identity(before) != identity(after)
            or identity(after) != identity(current)
            or len(raw) != after.st_size
        ):
            raise ValueError(f"file changed during read: {path}")
        return raw, identity(after)
    finally:
        os.close(descriptor)


def read_regular(path: Path) -> bytes:
    return read_regular_identity(path)[0]


def revalidate_identity(path: Path, expected: tuple[int, int, int, int]) -> None:
    current = path.lstat()
    observed = (current.st_dev, current.st_ino, current.st_size, current.st_mtime_ns)
    if not stat.S_ISREG(current.st_mode) or observed != expected:
        raise RuntimeError(f"trusted file identity changed: {path}")


def raw_binding(path: Path, raw: bytes) -> dict[str, Any]:
    return {
        "path": str(path),
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def publish_exclusive(path: Path, raw: bytes) -> None:
    temporary: Path | None = None
    staged_identity: tuple[int, int] | None = None
    linked = False
    try:
        with tempfile.NamedTemporaryFile("wb", dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            view = memoryview(raw)
            while view:
                written = os.write(stream.fileno(), view)
                if written <= 0:
                    raise OSError("zero-progress metadata write")
                view = view[written:]
            stream.flush()
            os.fsync(stream.fileno())
        if read_regular(temporary) != raw:
            raise OSError("metadata write verification failed")
        staged = temporary.lstat()
        staged_identity = (staged.st_dev, staged.st_ino)
        os.link(temporary, path)
        linked = True
        fsync_directory(path.parent)
        current = path.lstat()
        if (
            not stat.S_ISREG(current.st_mode)
            or (current.st_dev, current.st_ino) != staged_identity
            or read_regular(path) != raw
        ):
            raise RuntimeError("published metadata was replaced")
    except BaseException:
        if linked:
            try:
                current = path.lstat()
            except FileNotFoundError:
                current = None
            if (
                current is not None
                and staged_identity is not None
                and (current.st_dev, current.st_ino) == staged_identity
            ):
                path.unlink()
                fsync_directory(path.parent)
        raise
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def rename_directory_exclusive(source: Path, destination: Path) -> None:
    libc = ctypes.CDLL(None, use_errno=True)
    source_raw, destination_raw = os.fsencode(source), os.fsencode(destination)
    if sys.platform == "darwin":
        function = getattr(libc, "renamex_np", None)
        if function is None:
            raise RuntimeError("exclusive directory publication unsupported")
        result = function(source_raw, destination_raw, 4)
    elif sys.platform.startswith("linux"):
        function = getattr(libc, "renameat2", None)
        if function is None:
            raise RuntimeError("exclusive directory publication unsupported")
        result = function(-100, source_raw, -100, destination_raw, 1)
    else:
        raise RuntimeError("exclusive directory publication unsupported")
    if result != 0:
        code = ctypes.get_errno()
        raise OSError(code, os.strerror(code), str(destination))


def publish_metadata_tree(
    destination: Path, decoded: Mapping[str, bytes]
) -> tuple[int, int]:
    if destination.exists():
        raise FileExistsError(
            f"paired training metadata destination exists: {destination}"
        )
    staging = Path(
        tempfile.mkdtemp(dir=destination.parent, prefix=".evaluation-metadata-")
    )
    published = False
    try:
        for name, raw in decoded.items():
            relative = Path(name)
            if (
                relative.is_absolute()
                or ".." in relative.parts
                or str(relative) != name
            ):
                raise ValueError("metadata path escaped")
            path = staging / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            try:
                view = memoryview(raw)
                while view:
                    written = os.write(descriptor, view)
                    if written <= 0:
                        raise OSError("zero-progress staged metadata write")
                    view = view[written:]
                os.fsync(descriptor)
            finally:
                os.close(descriptor)
            if read_regular(path) != raw:
                raise OSError("staged metadata write verification failed")
        for directory in sorted(
            (item for item in staging.rglob("*") if item.is_dir()),
            key=lambda item: len(item.parts),
            reverse=True,
        ):
            fsync_directory(directory)
        fsync_directory(staging)
        value = staging.lstat()
        identity = (value.st_dev, value.st_ino)
        rename_directory_exclusive(staging, destination)
        published = True
        fsync_directory(destination.parent)
        current = destination.lstat()
        if (
            not stat.S_ISDIR(current.st_mode)
            or (current.st_dev, current.st_ino) != identity
        ):
            raise RuntimeError("published paired training metadata tree was replaced")
        return identity
    finally:
        if not published:
            shutil.rmtree(staging, ignore_errors=True)


def rollback_published_tree(destination: Path, identity: tuple[int, int]) -> None:
    if not destination.exists():
        return
    marker = tempfile.NamedTemporaryFile(dir=destination.parent, delete=False)
    quarantine = Path(marker.name)
    marker.close()
    quarantine.unlink()
    rename_directory_exclusive(destination, quarantine)
    current = quarantine.lstat()
    if (current.st_dev, current.st_ino) != identity:
        try:
            rename_directory_exclusive(quarantine, destination)
        finally:
            fsync_directory(destination.parent)
        raise RuntimeError("refusing to remove unowned paired training metadata tree")
    shutil.rmtree(quarantine)
    fsync_directory(destination.parent)


def _valid_stat(value: Any) -> bool:
    return (
        isinstance(value, Mapping)
        and set(value) == {"path", "bytes", "device", "inode", "mtime_ns"}
        and isinstance(value.get("path"), str)
        and bool(value["path"])
        and all(
            type(value.get(key)) is int and value[key] >= 0
            for key in ("bytes", "device", "inode", "mtime_ns")
        )
    )


def expected_metadata_inventory() -> set[str]:
    names = {
        "dispatch.json",
        "monitor-launch.json",
        "monitor.log",
        "launch.json",
        "run.log",
        "exit.json",
        "run-v1/RUN.json",
        "run-v1/admission.json",
        "run-v1/runtime-controls.json",
        "run-v1/resources.jsonl",
        "run-v1/tensor-inventory.json",
        "run-v1/result.json",
        "run-v1/WORK-COMPLETE.json",
    }
    for arm in ARMS:
        prefix = f"run-v1/{arm}"
        names |= {
            f"{prefix}/updates.jsonl",
            f"{prefix}/summary.json",
            f"{prefix}/optimizer-state-after-first-update.json",
            f"{prefix}/optimizer-state-final.json",
            f"{prefix}/endpoint-change-proof.json",
            f"{prefix}/adapter-endpoint-{arm}-03456.json",
            f"{prefix}/historical-checkpoint-identities.json",
            f"{prefix}/ENDPOINT-FROZEN.json",
            f"{prefix}/model-before.json",
            f"{prefix}/model-after.json",
            f"{prefix}/cleanup.json",
        }
    return names


def _json_object(raw: bytes, label: str) -> dict[str, Any]:
    value = json.loads(raw)
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be an object")
    return value


def validate_decoded_metadata(
    decoded: Mapping[str, bytes],
    config: Mapping[str, Any],
    remote_root: Path,
    config_raw: bytes,
) -> None:
    """Replay the scientific metadata contract without a remote call or tensors."""
    protocol_sha = hashlib.sha256(config_raw).hexdigest()

    def staged_json(key: str) -> dict[str, Any]:
        binding = config.get(key)
        if not isinstance(binding, Mapping):
            raise ValueError(f"missing staged binding: {key}")
        remote_path = Path(str(binding.get("path")))
        if remote_path.parent != remote_root / "code-v1" or not remote_path.name:
            raise ValueError(f"staged binding path changed: {key}")
        raw = read_regular(ROOT / "upload-v1" / remote_path.name)
        if raw_binding(remote_path, raw) != dict(binding):
            raise ValueError(f"staged binding changed: {key}")
        return _json_object(raw, key)

    dispatch = _json_object(decoded["dispatch.json"], "dispatch")
    monitor = _json_object(decoded["monitor-launch.json"], "monitor")
    launch = _json_object(decoded["launch.json"], "launch")
    end = _json_object(decoded["exit.json"], "exit")
    run_row = _json_object(decoded["run-v1/RUN.json"], "RUN")
    work = _json_object(decoded["run-v1/WORK-COMPLETE.json"], "WORK")
    lifecycle_fields = {
        "pid",
        "monitor_pid",
        "started_unix",
        "timeout_seconds",
        "config_sha256",
        "cublas_workspace_config",
    }
    child_pid = launch.get("pid")
    monitor_pid = launch.get("monitor_pid")
    expected_monitor_arguments = [
        "/home/ubuntu/model-mesh-20260926/venv/bin/python",
        str(remote_root / "code-v1/bounded_launcher.py"),
        "--config",
        str(remote_root / "code-v1/protocol-gh200-v1.json"),
        "--config-sha256",
        protocol_sha,
        "--monitor",
    ]
    if (
        set(dispatch)
        != {"schema", "monitor_pid", "unix", "config_sha256", "output", *FLAGS}
        or set(monitor) != {*dispatch, "arguments"}
        or set(launch) != {*lifecycle_fields, *FLAGS}
        or set(end)
        != {
            *lifecycle_fields,
            "finished_unix",
            "returncode",
            "timed_out",
            "signals_received",
            "signals_sent",
            "child_reaped",
            *FLAGS,
        }
        or set(run_row)
        != {"schema", "pid", "started_unix", "config_sha256", "worker_id", "arm_order"}
        or set(work)
        != {"schema", "pid", "completed_unix", "config_sha256", "result", *FLAGS}
        or any(
            row.get(key) is not value
            for row in (dispatch, monitor, launch, end, work)
            for key, value in FLAGS.items()
        )
        or type(child_pid) is not int
        or child_pid <= 0
        or type(monitor_pid) is not int
        or monitor_pid <= 0
        or child_pid == monitor_pid
        or dispatch.get("monitor_pid") != monitor_pid
        or monitor.get("monitor_pid") != monitor_pid
        or monitor.get("arguments") != expected_monitor_arguments
        or not child_pid == end.get("pid") == run_row.get("pid") == work.get("pid")
        or any(end.get(key) != launch.get(key) for key in lifecycle_fields)
        or not dispatch.get("config_sha256")
        == monitor.get("config_sha256")
        == launch.get("config_sha256")
        == run_row.get("config_sha256")
        == work.get("config_sha256")
        == protocol_sha
        or dispatch.get("output") != str(remote_root / "attempt-v1/run-v1")
        or monitor.get("output") != dispatch.get("output")
        or launch.get("timeout_seconds") != 3600
        or launch.get("cublas_workspace_config") != ":4096:8"
        or end.get("returncode") != 0
        or end.get("timed_out") is not False
        or end.get("signals_received") != []
        or end.get("signals_sent") != []
        or end.get("child_reaped") is not True
        or run_row.get("arm_order") != list(ARMS)
    ):
        raise ValueError("decoded lifecycle changed")
    raw_times = [
        dispatch.get("unix"),
        monitor.get("unix"),
        launch.get("started_unix"),
        run_row.get("started_unix"),
        work.get("completed_unix"),
        end.get("finished_unix"),
    ]
    if any(
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value <= 0
        for value in raw_times
    ):
        raise ValueError("decoded lifecycle chronology changed")
    times = [float(value) for value in raw_times if isinstance(value, (int, float))]
    if times[0] != times[1] or times != sorted(times):
        raise ValueError("decoded lifecycle chronology changed")
    admission = _json_object(decoded["run-v1/admission.json"], "admission")
    validate_admission(admission, child_pid)
    controls = _json_object(decoded["run-v1/runtime-controls.json"], "controls")
    if (
        set(controls)
        != {
            "schema",
            "seed",
            "arm_order",
            "cuda_visible_devices",
            "cublas_workspace_config",
            "deterministic_algorithms",
            "matmul_allow_tf32",
            "cudnn_allow_tf32",
            "allocator_limit_bytes",
            *FLAGS,
        }
        or controls.get("schema")
        != "qwen-granite-cache-supervision-paired-training-runtime-controls/v1"
        or controls.get("seed") != 2026100222
        or controls.get("arm_order") != list(ARMS)
        or controls.get("cuda_visible_devices") != CUDA["gpu_uuid"]
        or controls.get("cublas_workspace_config") != ":4096:8"
        or controls.get("deterministic_algorithms") is not True
        or controls.get("matmul_allow_tf32") is not False
        or controls.get("cudnn_allow_tf32") is not False
        or controls.get("allocator_limit_bytes") != CUDA["allocator_limit_bytes"]
        or any(controls.get(key) is not value for key, value in FLAGS.items())
    ):
        raise ValueError("decoded runtime controls changed")
    resource_rows = [
        json.loads(line)
        for line in decoded["run-v1/resources.jsonl"].decode().splitlines()
        if line
    ]
    expected_stages = []
    for arm in ARMS:
        expected_stages.append(f"{arm}-target-model-loaded")
        expected_stages.extend(f"{arm}-update-{step}" for step in range(1, UPDATES + 1))
    expected_stages.append("completed")
    if len(resource_rows) != len(expected_stages):
        raise ValueError("decoded resource count changed")
    resource_times: list[float] = []
    gpu_total: int | None = None
    for expected_stage, row in zip(expected_stages, resource_rows, strict=True):
        validate_resource_row(row, child_pid)
        if row.get("stage") != expected_stage:
            raise ValueError("decoded resource stage changed")
        current_total = row["gpu"]["total_bytes"]
        if gpu_total is None:
            gpu_total = current_total
        elif current_total != gpu_total:
            raise ValueError("decoded resource GPU total changed")
        resource_times.append(float(row["unix"]))
    if (
        resource_times != sorted(resource_times)
        or resource_times[0] < float(run_row["started_unix"])
        or resource_times[-1] > float(work["completed_unix"])
    ):
        raise ValueError("decoded resource chronology changed")
    result = _json_object(decoded["run-v1/result.json"], "result")
    result_keys = {
        "schema",
        "config_sha256",
        "arm_order",
        "arms",
        "endpoints",
        "cleanups",
        "updates_per_arm",
        "optimizer_steps",
        "prior_updates",
        "cumulative_updates",
        "fresh_optimizer_each_arm",
        "optimizer_state_resumed",
        "strict_zero_cleanups",
        "training_performed",
        "dev_source_values_loaded",
        "dev_evaluation_performed",
        "historical_tensor_files_hashed",
        "new_endpoint_files_hashed",
        "tensor_inventory",
        "resources",
        "proposal",
        "runtime_serialization_amendment",
        "runtime_serialization_review",
        "feasibility_acceptance",
        "cache_capture_acceptance",
        "prior_training_acceptance",
        "data",
        "training_source_manifest",
        *FLAGS,
    }
    if (
        set(result) != result_keys
        or result.get("schema")
        != "qwen-granite-cache-supervision-paired-training-result/v1"
        or result.get("config_sha256") != protocol_sha
        or result.get("arm_order") != list(ARMS)
        or set(result.get("arms", {})) != set(ARMS)
        or result.get("updates_per_arm") != UPDATES
        or result.get("optimizer_steps") != 2 * UPDATES
        or result.get("prior_updates") != PRIOR_UPDATES
        or result.get("cumulative_updates") != CUMULATIVE_UPDATES
        or result.get("fresh_optimizer_each_arm") is not True
        or result.get("optimizer_state_resumed") is not False
        or result.get("strict_zero_cleanups") != 2
        or result.get("training_performed") is not True
        or result.get("dev_source_values_loaded") is not False
        or result.get("dev_evaluation_performed") is not False
        or result.get("historical_tensor_files_hashed") != 0
        or result.get("new_endpoint_files_hashed") != 2
        or any(result.get(key) is not value for key, value in FLAGS.items())
    ):
        raise ValueError("decoded result changed")
    for key in (
        "proposal",
        "runtime_serialization_amendment",
        "runtime_serialization_review",
        "feasibility_acceptance",
        "cache_capture_acceptance",
        "prior_training_acceptance",
        "data",
        "training_source_manifest",
    ):
        if result.get(key) != config.get(key):
            raise ValueError(f"decoded result lineage changed: {key}")
    remote_run = remote_root / "attempt-v1/run-v1"
    if result.get("resources") != raw_binding(
        remote_run / "resources.jsonl", decoded["run-v1/resources.jsonl"]
    ) or result.get("tensor_inventory") != raw_binding(
        remote_run / "tensor-inventory.json", decoded["run-v1/tensor-inventory.json"]
    ):
        raise ValueError("decoded result binding changed")
    if work.get("result") != raw_binding(
        remote_run / "result.json", decoded["run-v1/result.json"]
    ):
        raise ValueError("decoded WORK result binding changed")

    data = staged_json("data")
    cases = data.get("training_cases")
    order = data.get("training_order")
    if (
        not isinstance(cases, list)
        or not isinstance(order, list)
        or len(cases) != UPDATES
        or len(order) != UPDATES
    ):
        raise ValueError("accepted TRAIN schedule changed")
    indexed = {str(row["id"]): row for row in cases}
    schedule = [
        {"step": index, "epoch": 1, "case_id": str(row["case_id"])}
        for index, row in enumerate(order, 1)
    ]
    if set(indexed) != {row["case_id"] for row in schedule}:
        raise ValueError("accepted TRAIN schedule changed")
    source_manifest = staged_json("training_source_manifest")
    source_records = source_manifest.get("records")
    if not isinstance(source_records, list) or len(source_records) != UPDATES:
        raise ValueError("accepted source manifest changed")
    source_by_case = {
        str(row.get("case_id")): row
        for row in source_records
        if isinstance(row, Mapping)
    }
    if set(source_by_case) != set(indexed):
        raise ValueError("accepted source manifest changed")
    starting_manifest = staged_json("starting_adapter_manifest")
    accepted_target = staged_json("accepted_target_model_manifest")
    prior_physical = staged_json("prior_training_physical_closure")
    accepted_starting_stat = prior_physical.get("endpoint_stat")
    accepted_seeded_stat = prior_physical.get("seeded_control_stat")
    if not _valid_stat(accepted_starting_stat) or not _valid_stat(accepted_seeded_stat):
        raise ValueError("accepted historical checkpoint identity changed")
    for arm in ARMS:
        prefix = f"run-v1/{arm}"
        update_rows = [
            json.loads(line)
            for line in decoded[f"{prefix}/updates.jsonl"].decode().splitlines()
            if line
        ]
        if len(update_rows) != UPDATES:
            raise ValueError("decoded training update count changed")
        for expected, row in zip(schedule, update_rows, strict=True):
            validate_training_update(
                row,
                {
                    **expected,
                    "arm": arm,
                    "render_checks": indexed[expected["case_id"]]["render_checks"],
                },
            )
        validate_optimizer_state(
            _json_object(
                decoded[f"{prefix}/optimizer-state-after-first-update.json"],
                "optimizer first",
            ),
            arm,
            1,
        )
        validate_optimizer_state(
            _json_object(
                decoded[f"{prefix}/optimizer-state-final.json"], "optimizer final"
            ),
            arm,
            UPDATES,
        )
        endpoint_name = f"{prefix}/adapter-endpoint-{arm}-03456.json"
        endpoint = _json_object(decoded[endpoint_name], "endpoint")
        validate_endpoint_manifest(endpoint.get("adapter_manifest", {}))
        expected_endpoint_keys = {
            "schema",
            "label",
            "step",
            "prior_updates",
            "added_updates",
            "cumulative_updates",
            "optimizer_steps",
            "fresh_optimizer",
            "optimizer_state_resumed",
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
        maximum_key = (
            "control_endpoint_serialized_bytes_maximum"
            if arm == ARMS[0]
            else "treatment_endpoint_serialized_bytes_maximum"
        )
        if (
            set(endpoint) != expected_endpoint_keys
            or endpoint.get("schema")
            != "qwen-granite-cache-supervision-paired-training-checkpoint/v1"
            or endpoint.get("label") != f"{arm}_endpoint_03456"
            or endpoint.get("step") != CUMULATIVE_UPDATES
            or endpoint.get("prior_updates") != PRIOR_UPDATES
            or endpoint.get("added_updates") != UPDATES
            or endpoint.get("cumulative_updates") != CUMULATIVE_UPDATES
            or endpoint.get("optimizer_steps") != UPDATES
            or endpoint.get("fresh_optimizer") is not True
            or endpoint.get("optimizer_state_resumed") is not False
            or endpoint.get("dimensions") != DIMENSIONS
            or endpoint.get("mapping") != "normalized_depth"
            or endpoint.get("seed") != 2026100222
            or endpoint.get("objective") != arm
            or endpoint.get("raw_tensor_bytes") != 278_282_560
            or endpoint.get("serialized_bytes_maximum")
            != config.get("tensor_budget", {}).get(maximum_key)
            or any(endpoint.get(key) is not value for key, value in FLAGS.items())
            or result["endpoints"][ARMS.index(arm)]
            != raw_binding(
                remote_run / arm / Path(endpoint_name).name, decoded[endpoint_name]
            )
            or result["cleanups"].get(arm)
            != raw_binding(
                remote_run / arm / "cleanup.json", decoded[f"{prefix}/cleanup.json"]
            )
        ):
            raise ValueError("decoded endpoint crosslink changed")
        expected_arm = {
            "summary": "summary.json",
            "endpoint": f"adapter-endpoint-{arm}-03456.json",
            "endpoint_frozen": "ENDPOINT-FROZEN.json",
            "endpoint_change_proof": "endpoint-change-proof.json",
            "optimizer_state_after_first_update": "optimizer-state-after-first-update.json",
            "optimizer_state_final": "optimizer-state-final.json",
            "historical_checkpoint_identities": "historical-checkpoint-identities.json",
        }
        arm_result = result["arms"].get(arm)
        if not isinstance(arm_result, Mapping) or set(arm_result) != set(expected_arm):
            raise ValueError("decoded result arm binding changed")
        for key, filename in expected_arm.items():
            if arm_result[key] != raw_binding(
                remote_run / arm / filename, decoded[f"{prefix}/{filename}"]
            ):
                raise ValueError("decoded result arm binding changed")
        summary = _json_object(decoded[f"{prefix}/summary.json"], "arm summary")
        change = _json_object(
            decoded[f"{prefix}/endpoint-change-proof.json"], "endpoint change"
        )
        frozen = _json_object(
            decoded[f"{prefix}/ENDPOINT-FROZEN.json"], "endpoint frozen"
        )
        cleanup = _json_object(decoded[f"{prefix}/cleanup.json"], "cleanup")
        historical = _json_object(
            decoded[f"{prefix}/historical-checkpoint-identities.json"],
            "historical identities",
        )
        before = _json_object(decoded[f"{prefix}/model-before.json"], "model before")
        after = _json_object(decoded[f"{prefix}/model-after.json"], "model after")
        if (
            set(summary)
            != {
                "schema",
                "arm",
                "updates",
                "objective",
                "schedule_sha256",
                "prior_updates",
                "cumulative_updates",
                "fresh_optimizer",
                "optimizer_state_resumed",
                "training_seconds",
                *FLAGS,
            }
            or summary.get("schema")
            != "qwen-granite-cache-supervision-paired-training-arm-summary/v1"
            or summary.get("arm") != arm
            or summary.get("updates") != UPDATES
            or summary.get("objective") != arm
            or summary.get("schedule_sha256") != SCHEDULE_SHA256
            or summary.get("prior_updates") != PRIOR_UPDATES
            or summary.get("cumulative_updates") != CUMULATIVE_UPDATES
            or summary.get("fresh_optimizer") is not True
            or summary.get("optimizer_state_resumed") is not False
            or isinstance(summary.get("training_seconds"), bool)
            or not isinstance(summary.get("training_seconds"), (int, float))
            or not math.isfinite(summary["training_seconds"])
            or summary["training_seconds"] <= 0
            or any(summary.get(key) is not value for key, value in FLAGS.items())
            or set(change)
            != {
                "schema",
                "arm",
                "starting_manifest_sha256",
                "endpoint_manifest_sha256",
                "base_tensors",
                "added_tensors",
                "changed_base_tensors",
                *FLAGS,
            }
            or change.get("schema")
            != "qwen-granite-cache-supervision-paired-endpoint-change-proof/v1"
            or change.get("arm") != arm
            or change.get("starting_manifest_sha256")
            != starting_manifest.get("manifest_sha256")
            or change.get("endpoint_manifest_sha256")
            != endpoint["adapter_manifest"]["manifest_sha256"]
            or change.get("base_tensors") != 13
            or change.get("added_tensors") != 0
            or type(change.get("changed_base_tensors")) is not int
            or change["changed_base_tensors"] <= 0
            or any(change.get(key) is not value for key, value in FLAGS.items())
            or frozen.get("schema")
            != "qwen-granite-cache-supervision-paired-training-endpoint-frozen/v1"
            or frozen.get("arm") != arm
            or frozen.get("endpoint")
            != raw_binding(
                remote_run / arm / Path(endpoint_name).name, decoded[endpoint_name]
            )
            or frozen.get("summary")
            != raw_binding(
                remote_run / arm / "summary.json", decoded[f"{prefix}/summary.json"]
            )
            or frozen.get("endpoint_change_proof")
            != raw_binding(
                remote_run / arm / "endpoint-change-proof.json",
                decoded[f"{prefix}/endpoint-change-proof.json"],
            )
            or frozen.get("final_optimizer_state")
            != raw_binding(
                remote_run / arm / "optimizer-state-final.json",
                decoded[f"{prefix}/optimizer-state-final.json"],
            )
            or frozen.get("updates") != UPDATES
            or frozen.get("cumulative_updates") != CUMULATIVE_UPDATES
            or frozen.get("evaluation_observed") is not False
            or any(frozen.get(key) is not value for key, value in FLAGS.items())
            or cleanup
            != {"allocated_bytes": 0, "reserved_bytes": 0, "strict_zero": True}
            or historical.get("schema")
            != "qwen-granite-cache-supervision-paired-historical-identities/v1"
            or historical.get("arm") != arm
            or historical.get("starting", {}).get("before") != accepted_starting_stat
            or historical.get("starting", {}).get("after") != accepted_starting_stat
            or historical.get("seeded", {}).get("before") != accepted_seeded_stat
            or historical.get("seeded", {}).get("after") != accepted_seeded_stat
            or historical.get("historical_tensor_files_hashed") != 0
            or before != accepted_target
            or after != accepted_target
        ):
            raise ValueError("decoded endpoint evidence changed")

    inventory = _json_object(decoded["run-v1/tensor-inventory.json"], "inventory")
    if (
        inventory.get("schema")
        != "qwen-granite-cache-supervision-paired-training-tensor-inventory/v1"
        or inventory.get("records") != result.get("endpoints")
        or inventory.get("new_tensor_files") != 2
        or inventory.get("historical_tensor_files_hashed") != 0
        or any(inventory.get(key) is not value for key, value in FLAGS.items())
    ):
        raise ValueError("decoded tensor inventory changed")


def validate_upload_manifest(
    raw: bytes, stage: Path, remote_code: Path, protocol_raw: bytes | None = None
) -> dict[str, str]:
    manifest = json.loads(raw)
    files = manifest.get("files")
    if protocol_raw is None:
        protocol_raw = read_regular(stage / "protocol-gh200-v1.json")
    protocol = _json_object(protocol_raw, "protocol")

    def bound_names(value: Any) -> set[str]:
        names: set[str] = set()
        if isinstance(value, Mapping):
            if set(value) == {"path", "bytes", "sha256"}:
                path = Path(str(value["path"]))
                if path.parent == remote_code and path.name:
                    names.add(path.name)
            else:
                for child in value.values():
                    names |= bound_names(child)
        elif isinstance(value, list):
            for child in value:
                names |= bound_names(child)
        return names

    expected_names = bound_names(protocol) | {
        "protocol-gh200-v1.json",
        "training-code-review-v1.json",
        "operate_training.py",
        "build_training_bundle.py",
    }
    if (
        set(manifest)
        != {"schema", "remote_directory", "contains_tensors", "files", *FLAGS}
        or manifest.get("schema") != "selected-layer-upload/v1"
        or manifest.get("remote_directory") != str(remote_code)
        or manifest.get("contains_tensors") is not False
        or any(manifest.get(key) is not value for key, value in FLAGS.items())
        or not isinstance(files, dict)
        or len(expected_names) != 49
        or set(files) != expected_names
    ):
        raise ValueError("upload manifest inventory changed")
    installed: dict[str, str] = {}
    for name, value in files.items():
        content = read_regular(stage / name)
        expected = raw_binding(remote_code / name, content)
        if (
            Path(name).name != name
            or not isinstance(value, Mapping)
            or value != expected
        ):
            raise ValueError("upload manifest member changed")
        installed[name] = expected["sha256"]
    if installed.get("training_phase.py") != PRODUCER_SHA256:
        raise ValueError("reviewed producer changed")
    if {path.name for path in stage.iterdir()} != set(files) or any(
        not path.is_file() or path.is_symlink() for path in stage.iterdir()
    ):
        raise ValueError("local staged inventory changed")
    return installed


def validate_protocol_contract(
    config: Mapping[str, Any],
    config_raw: bytes,
    installed: Mapping[str, str],
    remote_root: Path,
) -> None:
    """Replay fixed producer constants without opening historical tensors."""
    producer_path = ROOT / "upload-v1/training_phase.py"
    producer_raw = read_regular(producer_path)
    if hashlib.sha256(producer_raw).hexdigest() != PRODUCER_SHA256:
        raise ValueError("reviewed producer changed")
    phase = types.ModuleType("reviewed_cache_supervision_training_contract")
    phase.__file__ = str(producer_path)
    exec(compile(producer_raw, str(producer_path), "exec"), phase.__dict__)
    expected_training = {
        "updates": UPDATES,
        "epochs": 1,
        "cases": UPDATES,
        "objectives": {ARMS[0]: "pure_kl", ARMS[1]: ARMS[1]},
        "scored_tokens": 64,
        "prior_updates": PRIOR_UPDATES,
        "added_updates": UPDATES,
        "cumulative_updates": CUMULATIVE_UPDATES,
        "optimizer_steps": UPDATES,
        "total_optimizer_steps": 2 * UPDATES,
        "fresh_optimizer": True,
        "optimizer_state_resumed": False,
        "arm_order": list(ARMS),
        "endpoint_labels": [f"{arm}_endpoint_03456" for arm in ARMS],
    }
    expected_models = {
        "source": {
            "alias": "qwen3",
            "identity": phase.SOURCE_IDENTITY,
            "artifact_manifest_sha256": phase.SOURCE_ARTIFACT,
            "load_dtype": "float16",
            "execution_dtype": "float32",
        },
        "target": {
            "alias": "granite",
            "identity": phase.TARGET_IDENTITY,
            "artifact_manifest_sha256": phase.TARGET_ARTIFACT,
            "load_dtype": "bfloat16",
            "execution_dtype": "float32",
        },
    }
    tensor_budget = config.get("tensor_budget")
    if (
        set(config) != phase.TOP_KEYS
        or config.get("schema") != phase.CONFIG_SCHEMA
        or config.get("worker_id") != "gh200"
        or config.get("seed") != 2026100222
        or config.get("dimensions") != DIMENSIONS
        or config.get("training") != expected_training
        or config.get("models") != expected_models
        or config.get("flags") != FLAGS
        or config.get("timeout_seconds") != 3600
        or config.get("inner_timeout_seconds") != 3480
        or config.get("cuda") != CUDA
        or config.get("lock")
        != {
            "path": "/home/ubuntu/model-mesh-20260926/.counterfactual-cuda-fp32.lock",
            "device": 64769,
            "inode": 19190451,
        }
        or config.get("output_root") != str(remote_root / "attempt-v1")
        or set(config.get("helpers", {})) != phase.HELPERS
        or set(config.get("code", {})) != {"driver", "launcher", "collector"}
        or not isinstance(tensor_budget, Mapping)
        or set(tensor_budget)
        != {
            "endpoint_bytes_maximum",
            "control_endpoint_serialized_bytes_maximum",
            "treatment_endpoint_serialized_bytes_maximum",
            "pair_endpoint_serialized_bytes_maximum",
            "source_serialized_bytes_maximum",
            "study_serialized_bytes_maximum",
            "minimum_free_bytes",
            "disk_reserve_bytes",
        }
        or tensor_budget.get("endpoint_bytes_maximum") != 1 << 30
        or tensor_budget.get("source_serialized_bytes_maximum") != 140_397_055_533
        or tensor_budget.get("study_serialized_bytes_maximum") != 172_609_310_253
        or tensor_budget.get("minimum_free_bytes") != 172_609_310_253
        or tensor_budget.get("disk_reserve_bytes") != 30 << 30
        or config.get("helpers", {}).get("objective_switch")
        != config.get("objective_switch")
        or config.get("helpers", {}).get("feasibility_phase", {}).get("sha256")
        != phase.FEASIBILITY_PRODUCER_SHA256
        or set(config.get("serialization_sources", {}))
        != set(phase.SERIALIZATION_SOURCE_SHA256)
    ):
        raise ValueError("staged protocol scientific contract changed")
    for name, expected_sha in phase.SERIALIZATION_SOURCE_SHA256.items():
        if config["serialization_sources"][name].get("sha256") != expected_sha:
            raise ValueError("staged protocol serialization source changed")
    for section in ("helpers", "code"):
        for record in config[section].values():
            if not isinstance(record, Mapping) or set(record) != {
                "path",
                "bytes",
                "sha256",
            }:
                raise ValueError("staged protocol binding changed")
            path = Path(str(record["path"]))
            if path.parent != remote_root / "code-v1":
                raise ValueError("staged protocol binding path changed")
            if installed.get(path.name) != record["sha256"]:
                raise ValueError("staged protocol installed binding changed")
    if hashlib.sha256(config_raw).hexdigest() != installed.get(
        "protocol-gh200-v1.json"
    ):
        raise ValueError("staged protocol installed digest changed")


def decode_remote_payload(
    raw_response: bytes,
    installed: Mapping[str, str],
    remote_root: Path,
    config: Mapping[str, Any],
    config_raw: bytes,
) -> tuple[dict[str, bytes], dict[str, Any]]:
    validate_protocol_contract(config, config_raw, installed, remote_root)
    payload = json.loads(raw_response)
    transported, receipt = payload.get("files"), payload.get("closure")
    closure_keys = {
        "schema",
        "verdict",
        "unix",
        "config",
        "result",
        "work",
        "exit",
        "installed",
        "prehash_metadata_validated",
        "source_files_statted",
        "source_stat_identities",
        "historical_source_files_rehashed",
        "starting_checkpoint_statted",
        "starting_checkpoint_stat",
        "starting_checkpoint_rehashed",
        "seeded_control_checkpoint_statted",
        "seeded_control_checkpoint_stat",
        "seeded_control_checkpoint_rehashed",
        "new_endpoint_files_rehashed",
        "endpoints",
        "endpoint_stats",
        "task_pids_absent",
        "original_lock_released",
        "external_owner_baseline_preserved",
        "strict_zero_cleanups",
        "contains_tensors",
        "files",
        *FLAGS,
    }
    names = expected_metadata_inventory()
    if (
        not isinstance(transported, dict)
        or not isinstance(receipt, dict)
        or set(receipt) != closure_keys
        or set(transported) != names
        or set(receipt.get("files", {})) != names
        or receipt.get("schema")
        != "qwen-granite-cache-supervision-paired-training-physical-closure/v1"
        or receipt.get("verdict")
        != "PASS_CACHE_SUPERVISION_PAIRED_TRAINING_PHYSICAL_CLOSURE"
        or receipt.get("installed") != dict(installed)
        or receipt.get("prehash_metadata_validated") is not True
        or receipt.get("source_files_statted") != UPDATES
        or receipt.get("historical_source_files_rehashed") != 0
        or receipt.get("starting_checkpoint_statted") is not True
        or receipt.get("starting_checkpoint_rehashed") is not False
        or receipt.get("seeded_control_checkpoint_statted") is not True
        or receipt.get("seeded_control_checkpoint_rehashed") is not False
        or receipt.get("new_endpoint_files_rehashed") != 2
        or receipt.get("original_lock_released") is not True
        or receipt.get("external_owner_baseline_preserved") is not True
        or receipt.get("strict_zero_cleanups") != 2
        or receipt.get("contains_tensors") is not False
        or any(receipt.get(key) is not value for key, value in FLAGS.items())
    ):
        raise ValueError("physical closure contract changed")
    source_stats = receipt.get("source_stat_identities")
    endpoints, endpoint_stats = receipt.get("endpoints"), receipt.get("endpoint_stats")
    task_pids = receipt.get("task_pids_absent")
    if (
        isinstance(receipt.get("unix"), bool)
        or not isinstance(receipt.get("unix"), (int, float))
        or not math.isfinite(receipt["unix"])
        or receipt["unix"] <= 0
        or not isinstance(task_pids, list)
        or len(task_pids) != 2
        or len(set(task_pids)) != 2
        or any(type(pid) is not int or pid <= 0 for pid in task_pids)
        or not isinstance(source_stats, list)
        or len(source_stats) != UPDATES
        or not all(_valid_stat(item) for item in source_stats)
        or len({(item["device"], item["inode"]) for item in source_stats}) != UPDATES
        or not _valid_stat(receipt.get("starting_checkpoint_stat"))
        or not _valid_stat(receipt.get("seeded_control_checkpoint_stat"))
        or not isinstance(endpoints, dict)
        or set(endpoints) != set(ARMS)
        or not isinstance(endpoint_stats, dict)
        or set(endpoint_stats) != set(ARMS)
        or not all(_valid_stat(value) for value in endpoint_stats.values())
        or any(
            not isinstance(value, Mapping)
            or set(value) != {"path", "bytes", "sha256"}
            or type(value.get("bytes")) is not int
            or value["bytes"] <= 0
            or not isinstance(value.get("sha256"), str)
            or len(value["sha256"]) != 64
            for value in endpoints.values()
        )
    ):
        raise ValueError("physical stat closure changed")
    remote_attempt = remote_root / "attempt-v1"
    expected_bindings = {
        "config": remote_root / "code-v1/protocol-gh200-v1.json",
        "result": remote_attempt / "run-v1/result.json",
        "work": remote_attempt / "run-v1/WORK-COMPLETE.json",
        "exit": remote_attempt / "exit.json",
    }
    for key, path in expected_bindings.items():
        value = receipt.get(key)
        if (
            not isinstance(value, Mapping)
            or set(value) != {"path", "bytes", "sha256"}
            or value.get("path") != str(path)
            or type(value.get("bytes")) is not int
            or value["bytes"] <= 0
            or not isinstance(value.get("sha256"), str)
            or len(value["sha256"]) != 64
        ):
            raise ValueError("closure binding changed")
    if receipt["config"]["sha256"] != installed.get("protocol-gh200-v1.json"):
        raise ValueError("closure config binding changed")
    decoded: dict[str, bytes] = {}
    for name, encoded in transported.items():
        relative = Path(name)
        if (
            relative.is_absolute()
            or ".." in relative.parts
            or str(relative) != name
            or not isinstance(encoded, str)
        ):
            raise ValueError("metadata transport encoding changed")
        raw = base64.b64decode(encoded, validate=True)
        expected = receipt["files"].get(name)
        if not isinstance(expected, Mapping) or expected != raw_binding(
            remote_attempt / relative, raw
        ):
            raise ValueError("metadata transport changed")
        decoded[name] = raw
    for key, name in {
        "result": "run-v1/result.json",
        "work": "run-v1/WORK-COMPLETE.json",
        "exit": "exit.json",
    }.items():
        if receipt[key] != receipt["files"][name]:
            raise ValueError("closure metadata binding changed")
    launch = json.loads(decoded["launch.json"])
    monitor = json.loads(decoded["monitor-launch.json"])
    child_pid, monitor_pid = launch.get("pid"), launch.get("monitor_pid")
    if (
        type(child_pid) is not int
        or child_pid <= 0
        or type(monitor_pid) is not int
        or monitor_pid <= 0
        or child_pid == monitor_pid
        or monitor.get("monitor_pid") != monitor_pid
        or task_pids != sorted([child_pid, monitor_pid])
    ):
        raise ValueError("closure lifecycle PID crosslink changed")
    for arm in ARMS:
        name = f"run-v1/{arm}/adapter-endpoint-{arm}-03456.json"
        metadata = json.loads(decoded[name])
        if (
            metadata.get("checkpoint") != endpoints[arm]
            or endpoint_stats[arm]["path"] != endpoints[arm]["path"]
            or endpoint_stats[arm]["bytes"] != endpoints[arm]["bytes"]
        ):
            raise ValueError("endpoint physical crosslink changed")
    validate_decoded_metadata(decoded, config, remote_root, config_raw)

    def staged_json(key: str) -> dict[str, Any]:
        binding = config.get(key)
        if not isinstance(binding, Mapping):
            raise ValueError(f"missing staged binding: {key}")
        remote_path = Path(str(binding.get("path")))
        raw = read_regular(ROOT / "upload-v1" / remote_path.name)
        if raw_binding(remote_path, raw) != dict(binding):
            raise ValueError(f"staged binding changed: {key}")
        return _json_object(raw, key)

    source_manifest = staged_json("training_source_manifest")
    records = source_manifest.get("records")
    accepted_source_stats = (
        [row.get("stat_identity") for row in records if isinstance(row, Mapping)]
        if isinstance(records, list)
        else []
    )
    prior_physical = staged_json("prior_training_physical_closure")
    if (
        accepted_source_stats != source_stats
        or receipt.get("starting_checkpoint_stat")
        != prior_physical.get("endpoint_stat")
        or receipt.get("seeded_control_checkpoint_stat")
        != prior_physical.get("seeded_control_stat")
    ):
        raise ValueError("physical historical identity crosslink changed")
    return decoded, receipt


def record_failure(error_path: Path, failure: BaseException) -> None:
    raw = (
        json.dumps(
            {
                "schema": "qwen-granite-cache-supervision-paired-training-collector-error/v1",
                "error_type": type(failure).__name__,
                "returncode": getattr(failure, "returncode", None),
                "stdout_tail": str(getattr(failure, "stdout", ""))[-65536:],
                "stderr_tail": str(getattr(failure, "stderr", ""))[-65536:],
                "collector_sha256": sha256(Path(__file__)),
                **FLAGS,
            },
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
        + "\n"
    ).encode()
    publish_exclusive(error_path, raw)


def claim_payload(
    installed: Mapping[str, str], config_raw: bytes, remote_root: Path
) -> bytes:
    value = {
        "schema": "qwen-granite-cache-supervision-paired-training-local-collector-claim/v1",
        "collector_sha256": sha256(Path(__file__)),
        "producer_sha256": PRODUCER_SHA256,
        "config": raw_binding(
            remote_root / "code-v1/protocol-gh200-v1.json", config_raw
        ),
        "installed": dict(installed),
    }
    return (json.dumps(value, sort_keys=True) + "\n").encode()


def read_claim(path: Path, expected: bytes) -> tuple[int, int, int, int]:
    raw, identity = read_regular_identity(path)
    if raw != expected:
        raise RuntimeError("collector durable claim changed")
    return identity


def _collect() -> None:
    import operate_training  # pyright: ignore[reportMissingImports]

    destination = ROOT / "retrieved-paired-training-v1"
    receipt_path = ROOT / "paired-training-physical-closure-v1.json"
    error_path = ROOT / "paired-training-collector-error-v1.json"
    recovery_path = ROOT / "paired-training-collector-response-v1.json"
    claim_path = ROOT / "paired-training-collector-once.claim"
    if destination.exists() or receipt_path.exists() or error_path.exists():
        raise FileExistsError("paired training collection output already exists")
    if recovery_path.exists() and not claim_path.exists():
        raise RuntimeError("collector recovery exists without durable claim")
    remote_root = Path(str(operate_training.REMOTE))
    config_path = ROOT / "upload-v1/protocol-gh200-v1.json"
    config_raw, config_identity = read_regular_identity(config_path)
    config = _json_object(config_raw, "protocol")
    installed = validate_upload_manifest(
        read_regular(ROOT / "upload-manifest-v1.json"),
        ROOT / "upload-v1",
        remote_root / "code-v1",
        config_raw,
    )
    expected_claim = claim_payload(installed, config_raw, remote_root)
    if recovery_path.exists():
        if not claim_path.exists():
            raise RuntimeError("collector recovery exists without durable claim")
        claim_identity = read_claim(claim_path, expected_claim)
        raw_response = read_regular(recovery_path)
    else:
        if claim_path.exists():
            raise RuntimeError("collector claim exists without persisted response")
        publish_exclusive(claim_path, expected_claim)
        claim_identity = read_claim(claim_path, expected_claim)
        try:
            response = operate_training.transport()._remote_python(
                "gh200",
                REMOTE_CHECK,
                [str(remote_root), json.dumps(installed)],
                timeout=600,
            )
        except BaseException as failure:
            record_failure(error_path, failure)
            raise RuntimeError(
                f"paired training closure failed; see {error_path}"
            ) from None
        raw_response = response.stdout.encode()
        publish_exclusive(recovery_path, raw_response)
    decoded, receipt = decode_remote_payload(
        raw_response, installed, remote_root, config, config_raw
    )
    revalidate_identity(config_path, config_identity)
    revalidate_identity(claim_path, claim_identity)
    receipt_raw = (
        json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False) + "\n"
    ).encode()
    identity: tuple[int, int] | None = None
    receipt_published = False
    try:
        identity = publish_metadata_tree(destination, decoded)
        publish_exclusive(receipt_path, receipt_raw)
        receipt_published = True
    except BaseException:
        if identity is not None:
            rollback_published_tree(destination, identity)
        if receipt_published:
            receipt_path.unlink()
            fsync_directory(ROOT)
        raise
    print(
        json.dumps(
            {"verdict": receipt["verdict"], "files": len(receipt["files"])},
            sort_keys=True,
        )
    )


def main() -> None:
    _collect()


if __name__ == "__main__":
    main()
