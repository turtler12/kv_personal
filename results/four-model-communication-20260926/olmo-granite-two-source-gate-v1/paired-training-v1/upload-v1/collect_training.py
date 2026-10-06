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
OBJECTIVE = {
    "label": "pure_kl",
    "ce_weight": 0.0,
    "kl_weight": 1.0,
    "normalized_prefix_cache_mse_weight": 0.0,
    "weight_sweep": False,
}
CUDA = {
    "device": "cuda:0",
    "gpu_uuid": "GPU-884d201e-f9b6-7c1f-7dce-0fed92e25b2e",
    "protected_pid": 68068,
    "minimum_free_bytes": 50 << 30,
    "allocator_limit_bytes": 42 << 30,
    "process_ceiling_bytes": 43 << 30,
    "minimum_host_available_bytes": 64 << 30,
    "process_rss_ceiling_bytes": 64 << 30,
    "disk_reserve_bytes": 30 << 30,
}
DIMENSIONS = {
    "source_layers": 32,
    "source_width": 8192,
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
    expected_scale = min(1.0, 1.0 / pre_clip)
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
        "alpha_parameter_norm",
        "alpha_parameter_sha256",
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
    if (
        row.get("objective") != OBJECTIVE
        or row.get("teacher_forward_calls") != 1
        or row.get("mapped_forward_calls") != 1
        or row.get("source_mappings") != 1
        or row.get("optimizer_updates") != 1
        or row.get("source_frozen") is not True
        or row.get("recipient_frozen") is not True
        or row.get("scored_tokens") != 64
    ):
        raise ValueError("training counters changed")
    arm = expected.get("arm")
    if row.get("arm") != arm or arm not in {
        "contemporaneous_primary_pure_kl",
        "two_source_scalar_gate_pure_kl",
    }:
        raise ValueError("training arm changed")
    if arm == "contemporaneous_primary_pure_kl":
        if (
            row.get("alpha_parameter_norm") is not None
            or row.get("alpha_parameter_sha256") is not None
        ):
            raise ValueError("control alpha evidence changed")
    elif (
        isinstance(row.get("alpha_parameter_norm"), bool)
        or not isinstance(row.get("alpha_parameter_norm"), (int, float))
        or not math.isfinite(row["alpha_parameter_norm"])
        or row["alpha_parameter_norm"] <= 0
        or not isinstance(row.get("alpha_parameter_sha256"), str)
        or len(row["alpha_parameter_sha256"]) != 64
    ):
        raise ValueError("treatment alpha evidence changed")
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
    expected_loss = row["kl_native_to_mapped"]
    if not __import__("math").isclose(
        row["loss"], expected_loss, rel_tol=1e-7, abs_tol=1e-8
    ):
        raise ValueError("pure-KL loss arithmetic changed")
    if (
        type(row.get("input_cache_gradient_tensors")) is not int
        or row["input_cache_gradient_tensors"] <= 0
    ):
        raise ValueError("training gradient tensor count changed")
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
                "pure_kl_coverage_pure_kl_mapped"
                if cached
                else "pure_kl_coverage_pure_kl_teacher"
            )
            or event.get("cache_present") is not cached
            or event.get("input_ids_sha256") != proof.get("input_ids_sha256")
            or event.get("process_id") is None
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
    if {item["pid"] for item in processes} != {CUDA["protected_pid"], child_pid}:
        raise ValueError("resource owners changed")
    own = sum(item["used_bytes"] for item in processes if item["pid"] == child_pid)
    if row.get("own_bytes") != own:
        raise ValueError("resource own-bytes changed")
    if own > CUDA["process_ceiling_bytes"]:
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
        != "olmo-granite-two-source-gate-paired-training-admission/v1"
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
    owners = {item["pid"] for item in processes}
    own = sum(item["used_bytes"] for item in processes if item["pid"] == child_pid)
    if (
        CUDA["protected_pid"] not in owners
        or not owners.issubset({CUDA["protected_pid"], child_pid})
        or admission["own_bytes"] != own
    ):
        raise ValueError("admission owners changed")


def validate_acceptance_headers(
    capture: Mapping[str, Any],
    capture_acceptance: Mapping[str, Any],
    capture_physical: Mapping[str, Any],
    initialization_result: Mapping[str, Any],
    initialization_acceptance: Mapping[str, Any],
    initialization_physical: Mapping[str, Any],
    bindings: Mapping[str, Mapping[str, Any]],
) -> None:
    if (
        capture.get("schema") != "olmo-granite-route-source-capture-result/v1"
        or capture_acceptance.get("schema")
        != "olmo-granite-route-source-capture-independent-acceptance/v1"
        or capture_acceptance.get("verdict") != "ACCEPT_VALID_SOURCE_CAPTURE_PHASE"
        or capture_acceptance.get("approved") is not True
        or capture_acceptance.get("result", {}).get("sha256")
        != bindings["capture_result"]["sha256"]
        or capture_physical.get("schema")
        != "olmo-granite-route-source-capture-physical-closure/v1"
        or capture_physical.get("verdict") != "PASS_SOURCE_CAPTURE_PHYSICAL_CLOSURE"
        or initialization_acceptance.get("schema")
        != "olmo-granite-selected-layer-initialization-independent-acceptance/v1"
        or initialization_acceptance.get("verdict")
        != "ACCEPT_VALID_MAP_SPECIFIC_INITIALIZATION"
        or initialization_acceptance.get("approved") is not True
        or initialization_acceptance.get("result", {}).get("sha256")
        != bindings["initialization_result"]["sha256"]
        or initialization_acceptance.get("physical_closure", {}).get("sha256")
        != bindings["initialization_physical_closure"]["sha256"]
        or initialization_result.get("mapping") != "primary_monotone"
        or initialization_physical.get("verdict")
        != "PASS_SELECTED_LAYER_INITIALIZATION_PHYSICAL_CLOSURE"
        or initialization_physical.get("historical_tensor_files_rehashed") != 0
        or initialization_physical.get("new_checkpoint_files_hashed") != 2
    ):
        raise ValueError("accepted prerequisite lineage changed")
    for record in (
        capture,
        capture_acceptance,
        capture_physical,
        initialization_result,
        initialization_acceptance,
        initialization_physical,
    ):
        if any(record.get(key) is not value for key, value in FLAGS.items()):
            raise ValueError("accepted prerequisite flags changed")


REMOTE_CHECK = r"""
import base64,fcntl,hashlib,json,math,os,pathlib,signal,subprocess,sys,time
root=pathlib.Path(sys.argv[1]); installed=json.loads(sys.argv[2]); code=root/'code-v1'; parent=root/'attempt-v1'; run=parent/'run-v1'; config_path=code/'protocol-h100-v1.json'
FLAGS={'quality_certified':False,'qualification_allowed':False,'route_qualified':False,'promotion_allowed':False,'winner_selected':False}
CUDA={'device':'cuda:0','gpu_uuid':'GPU-884d201e-f9b6-7c1f-7dce-0fed92e25b2e','protected_pid':68068,'minimum_free_bytes':50<<30,'allocator_limit_bytes':42<<30,'process_ceiling_bytes':43<<30,'minimum_host_available_bytes':64<<30,'process_rss_ceiling_bytes':64<<30,'disk_reserve_bytes':30<<30}
DIM={'source_layers':32,'source_width':8192,'target_layers':40,'target_width':2048,'rank':256,'residual_rank':64}
def deadline(_s,_f): raise TimeoutError('training physical closure exceeded 600 seconds')
signal.signal(signal.SIGALRM,deadline);signal.alarm(600)
snapshots={}
def snapshot(path):
 key=str(path)
 if key in snapshots:return snapshots[key]
 fd=os.open(path,os.O_RDONLY|getattr(os,'O_NOFOLLOW',0))
 try:
  before=os.fstat(fd)
  if not __import__('stat').S_ISREG(before.st_mode):raise RuntimeError('nonregular path: '+key)
  chunks=[]
  while True:
   block=os.read(fd,8<<20)
   if not block:break
   chunks.append(block)
  raw=b''.join(chunks);after=os.fstat(fd);current=path.lstat()
  def identity(v):return (v.st_dev,v.st_ino,v.st_size,v.st_mtime_ns)
  if identity(before)!=identity(after) or identity(after)!=identity(current) or len(raw)!=after.st_size:raise RuntimeError('file changed during snapshot: '+key)
  snapshots[key]=raw;return raw
 finally:os.close(fd)
def sha(path):return hashlib.sha256(snapshot(path)).hexdigest()
def bind(path):
 raw=snapshot(path);return {'path':str(path),'bytes':len(raw),'sha256':hashlib.sha256(raw).hexdigest()}
def stat(path):
 value=path.lstat()
 if path.is_symlink() or not path.is_file(): raise RuntimeError('nonregular path: '+str(path))
 return {'path':str(path),'bytes':value.st_size,'device':value.st_dev,'inode':value.st_ino,'mtime_ns':value.st_mtime_ns}
def hash_new_endpoint(path,expected,maximum):
 before=stat(path);binding=bind(path);after=stat(path)
 if before!=after or binding!=expected or binding['bytes']!=after['bytes'] or binding['bytes']>maximum: raise RuntimeError('endpoint tensor changed')
 return binding,after
def read(path):
 value=json.loads(snapshot(path).decode('utf8'))
 if not isinstance(value,dict): raise RuntimeError('metadata object changed: '+str(path))
 return value
def lines(path):
 return [json.loads(line) for line in snapshot(path).decode('utf8').splitlines() if line]
def exact(value,keys,label):
 if set(value)!=set(keys): raise RuntimeError(label+' keys changed')
def flags(value,label):
 if any(value.get(k) is not v for k,v in FLAGS.items()): raise RuntimeError(label+' flags changed')
def finite(value): return not isinstance(value,bool) and isinstance(value,(int,float)) and math.isfinite(value)
def clipproof(row):
 pre=row.get('pre_clip_grad_norm');applied=row.get('clip_applied')
 if row.get('clip_norm')!=1.0 or type(applied) is not bool or applied is not (pre>1.0) or not math.isclose(row.get('clip_scale'),min(1.0,1.0/pre),rel_tol=1e-7,abs_tol=1e-8): raise RuntimeError('training clip evidence changed')
def canonical(value): return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def tokenproof(row,event,proof,target,cached):
 consumed=proof.get('consumed_input_ids');targets=proof.get('target_ids');prefix_count=target.get('prefix_ids',{}).get('count')
 if not isinstance(consumed,list) or not isinstance(targets,list) or len(targets)!=64 or any(type(v) is not int or v<0 for v in consumed+targets) or proof.get('target_ids_sha256')!=canonical([targets]) or canonical(targets)!=target.get('target_ids',{}).get('sha256') or row.get('target_ids_sha256')!=canonical(targets) or proof.get('input_ids_sha256')!=canonical([consumed]) or event.get('input_ids_sha256')!=proof.get('input_ids_sha256'): raise RuntimeError('training token digest changed')
 if cached:suffix=consumed
 else:
  if type(prefix_count) is not int or prefix_count<=0: raise RuntimeError('training prefix contract changed')
  prefix_ids=consumed[:prefix_count];suffix=consumed[prefix_count:]
  if len(prefix_ids)!=prefix_count or canonical(prefix_ids)!=target.get('prefix_ids',{}).get('sha256'): raise RuntimeError('training prefix IDs changed')
 if len(suffix)!=64 or suffix[1:]!=targets[:-1] or canonical(suffix+[targets[-1]])!=target.get('continuation_ids',{}).get('sha256'): raise RuntimeError('training continuation IDs changed')
def same(left,right): return isinstance(left,dict) and isinstance(right,dict) and left.get('bytes')==right.get('bytes') and left.get('sha256')==right.get('sha256') and type(left.get('bytes')) is int and isinstance(left.get('sha256'),str) and len(left['sha256'])==64
def check(value,path):
 if value!=bind(path): raise RuntimeError('binding changed: '+str(path))
def manifest(value,label):
 exact(value,{'tensor_count','finite','tensors','manifest_sha256'},label); body={k:value[k] for k in ('tensor_count','finite','tensors')}
 if value['finite'] is not True or value['tensor_count']!=len(value['tensors']) or value['manifest_sha256']!=canonical(body): raise RuntimeError(label+' digest changed')
 for row in value['tensors']:
  if set(row)!={'name','shape','count','dtype','device','native_sha256','finite'} or row['finite'] is not True or len(row['native_sha256'])!=64: raise RuntimeError(label+' tensor row changed')
for name,want in installed.items():
 path=code/name
 if path.is_symlink() or not path.is_file() or sha(path)!=want: raise RuntimeError('installed file changed: '+name)
config=read(config_path);config_sha=sha(config_path)
driver_path=code/'training_phase.py'
driver_raw=snapshot(driver_path)
import types
phase=types.ModuleType('paired_training_phase');phase.__file__=str(driver_path);exec(compile(driver_raw,str(driver_path),'exec'),phase.__dict__)
validated=phase.validate_config(config,config_path,config_sha,snapshot(config_path))
collector_path=code/'collect_training.py';collector_raw=snapshot(collector_path)
collector=types.ModuleType('paired_training_collector');collector.__file__=str(collector_path);exec(compile(collector_raw,str(collector_path),'exec'),collector.__dict__)
if set(config)!=phase.TOP_KEYS or config['schema']!=phase.CONFIG_SCHEMA or config['cuda']!=CUDA or config['timeout_seconds']!=7200 or config['inner_timeout_seconds']!=6960: raise RuntimeError('config contract changed')
dispatch=read(parent/'dispatch.json');monitor=read(parent/'monitor-launch.json');launch=read(parent/'launch.json');end=read(parent/'exit.json');runrow=read(run/'RUN.json');work=read(run/'WORK-COMPLETE.json');result=read(run/'result.json')
for label,row in (('dispatch',dispatch),('monitor',monitor),('launch',launch),('exit',end)): flags(row,label)
exact(dispatch,{'schema','monitor_pid','unix','config_sha256','output',*FLAGS},'dispatch');exact(monitor,{*dispatch,'arguments'},'monitor');exact(launch,{'pid','monitor_pid','started_unix','timeout_seconds','config_sha256','cublas_workspace_config',*FLAGS},'launch');exact(end,{*launch,'finished_unix','returncode','timed_out','signals_received','signals_sent','child_reaped'},'exit');exact(runrow,{'schema','pid','started_unix','config_sha256','worker_id'},'RUN');exact(work,{'schema','pid','completed_unix','config_sha256','result',*FLAGS},'WORK');flags(work,'WORK')
if dispatch.get('schema')!='olmo-granite-two-source-gate-paired-training-dispatch/v1' or monitor.get('schema')!='olmo-granite-two-source-gate-paired-training-monitor-launch/v1' or runrow.get('schema')!='olmo-granite-two-source-gate-paired-training-run/v1' or work.get('schema')!='olmo-granite-two-source-gate-paired-training-work-complete/v1': raise RuntimeError('lifecycle schema changed')
if type(launch.get('pid')) is not int or launch['pid']<=0 or type(launch.get('monitor_pid')) is not int or launch['monitor_pid']<=0 or launch['pid']==launch['monitor_pid']:raise RuntimeError('lifecycle PID contract changed')
if dispatch.get('output')!=str(run) or monitor.get('output')!=str(run) or not dispatch.get('config_sha256')==monitor.get('config_sha256')==launch.get('config_sha256')==runrow.get('config_sha256')==work.get('config_sha256')==config_sha or not dispatch.get('monitor_pid')==monitor.get('monitor_pid')==launch.get('monitor_pid') or not launch.get('pid')==end.get('pid')==runrow.get('pid')==work.get('pid') or launch.get('timeout_seconds')!=7200 or launch.get('cublas_workspace_config')!=':4096:8' or end.get('returncode')!=0 or end.get('timed_out') is not False or end.get('signals_received')!=[] or end.get('signals_sent')!=[] or end.get('child_reaped') is not True or work.get('result')!=bind(run/'result.json') or any(work.get(k) is not v for k,v in FLAGS.items()): raise RuntimeError('lifecycle changed')
times=[dispatch.get('unix'),monitor.get('unix'),launch.get('started_unix'),runrow.get('started_unix'),work.get('completed_unix'),end.get('finished_unix')]
if any(not finite(v) or v<=0 for v in times) or times[0]!=times[1] or times!=sorted(times): raise RuntimeError('lifecycle chronology changed')
for name in ('FAILED.json','primary-error.json','cleanup-error.json','cleanup-error-state.json'):
 if (run/name).exists(): raise RuntimeError('failure marker present: '+name)
arms=['contemporaneous_primary_pure_kl','two_source_scalar_gate_pure_kl']
exact(result,{'schema','config_sha256','arm_order','arms','endpoints','initialized_checkpoint_identity','resources','model_before','model_after','cleanups','strict_zero_each_arm','updates_per_arm','total_updates','training_performed','evaluation_performed','source_capture_reused','fresh_optimizer_each_arm','dev_tensor_values_loaded',*FLAGS},'result');flags(result,'result')
if result['schema']!='olmo-granite-two-source-gate-paired-training-result/v1' or result['config_sha256']!=config_sha or result['arm_order']!=arms or list(result['arms'])!=arms or result['strict_zero_each_arm'] is not True or result['updates_per_arm']!=2048 or result['total_updates']!=4096 or result['training_performed'] is not True or result['evaluation_performed'] is not False or result['source_capture_reused'] is not True or result['fresh_optimizer_each_arm'] is not True or result['dev_tensor_values_loaded']!=0: raise RuntimeError('result changed')
check(result['resources'],run/'resources.jsonl');check(result['model_before'],run/'model-before.json');check(result['model_after'],run/'model-after.json');check(result['initialized_checkpoint_identity'],run/'training/initialized-checkpoint-identity.json')
if result['cleanups']!={arm:bind(run/f'cleanup-{arm}.json') for arm in arms}: raise RuntimeError('cleanup bindings changed')
if result['endpoints']!=[bind(run/'training'/arm/f'adapter-endpoint-{arm}-02048.json') for arm in arms]: raise RuntimeError('endpoint order changed')
data=read(pathlib.Path(config['data']['path']));cases=data['training_cases'];order=data['training_order'];indexed={str(row['id']):row for row in cases};schedule=[{'step':i,'epoch':1,'case_id':str(row['case_id'])} for i,row in enumerate(order,1)]
if len(cases)!=2048 or len(order)!=2048 or len(indexed)!=2048 or len({r['case_id'] for r in schedule})!=2048 or set(indexed)!={r['case_id'] for r in schedule}: raise RuntimeError('TRAIN schedule changed')
source_rows=validated['source_records'];init_manifest=validated['initialized_manifest']
endpoint_rows=[]
for arm_index,arm in enumerate(arms,1):
 armroot=run/'training'/arm
 updates=lines(armroot/'updates.jsonl');summary=read(armroot/'summary.json');optimizer=read(armroot/'optimizer-state-after-first-update.json');optimizer_final=read(armroot/'optimizer-state-final.json');endpoint=read(armroot/f'adapter-endpoint-{arm}-02048.json');change=read(armroot/'endpoint-change-proof.json');frozen=read(armroot/'ENDPOINT-FROZEN.json')
 if len(updates)!=2048 or [(r.get('step'),r.get('epoch'),r.get('case_id')) for r in updates]!=[(r['step'],r['epoch'],r['case_id']) for r in schedule]: raise RuntimeError('training schedule evidence changed')
 for expected,row in zip(schedule,updates):
  flags(row,'training row')
  required={'step','epoch','case_id','objective','ce','kl_native_to_mapped','normalized_prefix_cache_mse','loss','pre_clip_grad_norm','clip_norm','clip_applied','clip_scale','input_cache_gradient_norm','input_cache_gradient_tensors','scored_tokens','target_ids_sha256','teacher_forward_trace','teacher_full_prefix_proof','mapped_forward_trace','mapped_suffix_only_proof','teacher_forward_calls','mapped_forward_calls','source_mappings','optimizer_updates','source_frozen','recipient_frozen','arm','alpha_parameter_norm','alpha_parameter_sha256',*FLAGS}
  if set(row)!=required or row.get('arm')!=arm or row.get('objective')!={'label':'pure_kl','ce_weight':0.0,'kl_weight':1.0,'normalized_prefix_cache_mse_weight':0.0,'weight_sweep':False} or row.get('teacher_forward_calls')!=1 or row.get('mapped_forward_calls')!=1 or row.get('source_mappings')!=1 or row.get('optimizer_updates')!=1 or row.get('source_frozen') is not True or row.get('recipient_frozen') is not True or row.get('scored_tokens')!=64: raise RuntimeError('training evidence changed')
  if any(not finite(row.get(k)) for k in ('ce','kl_native_to_mapped','normalized_prefix_cache_mse','loss','pre_clip_grad_norm','clip_norm','clip_scale','input_cache_gradient_norm')) or row['pre_clip_grad_norm']<=0 or row['input_cache_gradient_norm']<=0 or not math.isclose(row['loss'],row['kl_native_to_mapped'],rel_tol=1e-7,abs_tol=1e-8): raise RuntimeError('training numerical evidence changed')
  clipproof(row)
  if arm_index==1 and (row.get('alpha_parameter_norm') is not None or row.get('alpha_parameter_sha256') is not None): raise RuntimeError('control alpha evidence changed')
  if arm_index==2 and (not finite(row.get('alpha_parameter_norm')) or row['alpha_parameter_norm']<=0 or not isinstance(row.get('alpha_parameter_sha256'),str) or len(row['alpha_parameter_sha256'])!=64): raise RuntimeError('treatment alpha evidence changed')
  case=indexed[row['case_id']];target=case['render_checks']['granite'];prefix=target['prefix_ids']['count']
  for tkey,pkey,cached in (('teacher_forward_trace','teacher_full_prefix_proof',False),('mapped_forward_trace','mapped_suffix_only_proof',True)):
   trace=row[tkey];proof=row[pkey]
   if not isinstance(trace,list) or len(trace)!=1 or not isinstance(proof,dict):raise RuntimeError('training trace missing')
   event=trace[0];tokenproof(row,event,proof,target,cached)
   consumed=proof.get('consumed_input_ids')
   if set(event)!={'model_id','model_artifacts_sha256','process_id','purpose','cache_present','input_tokens','input_ids_sha256','prefix_tokens_forwarded','used_native_prefix','generated_native_prefix','cache_seq_length'} or event.get('model_id')!='granite' or event.get('model_artifacts_sha256')!='696ec44a0e05f3f599c9157a9daa70e5d08fa2a5723a5bf69e08020f9b121e0a' or event.get('process_id')!=launch['pid'] or event.get('purpose')!=('pure_kl_coverage_pure_kl_mapped' if cached else 'pure_kl_coverage_pure_kl_teacher') or event.get('cache_present') is not cached or event.get('input_tokens')!=len(consumed):raise RuntimeError('training trace changed')
   if set(proof)!={'execution_kind','input_tokens','input_ids_sha256','prefix_tokens','cache_tokens_consumed','scored_tokens','target_ids','target_ids_sha256','consumed_input_ids'} or proof.get('input_tokens')!=len(consumed) or proof.get('scored_tokens')!=64 or proof.get('prefix_tokens')!=prefix:raise RuntimeError('training proof changed')
   if cached and (len(consumed)!=64 or proof.get('execution_kind')!='cached_suffix' or proof.get('cache_tokens_consumed')!=prefix or event.get('cache_seq_length')!=prefix or event.get('prefix_tokens_forwarded')!=0 or event.get('used_native_prefix') is not False or event.get('generated_native_prefix') is not False):raise RuntimeError('mapped suffix proof changed')
   if not cached and (len(consumed)!=prefix+64 or proof.get('execution_kind')!='native_full' or proof.get('cache_tokens_consumed')!=0 or event.get('cache_seq_length')!=0 or event.get('prefix_tokens_forwarded')!=prefix or event.get('used_native_prefix') is not True or event.get('generated_native_prefix') is not True):raise RuntimeError('teacher full proof changed')
 for label,value,step,count in (('optimizer step1',optimizer,1,9 if arm_index==1 else 10),('optimizer final',optimizer_final,2048,9 if arm_index==1 else 10)):
  exact(value,{'schema','parameters','expected_step','rows',*FLAGS},label);flags(value,label)
  if value['schema']!='olmo-granite-route-optimizer-state/v1' or value['expected_step']!=step or value['parameters']!=count or len(value['rows'])!=count or len({r.get('name') for r in value['rows']})!=count or any(set(r)!={'name','shape','step'} or not isinstance(r['name'],str) or not r['name'] or not isinstance(r['shape'],list) or not r['shape'] or any(type(x) is not int or x<=0 for x in r['shape']) or r['step']!=float(step) for r in value['rows']): raise RuntimeError(label+' changed')
 expected_parameters=[('encoder',[40,16384,256]),('decoder',[40,256,2048]),('bias',[40,1,2048]),('residual_down',[40,256,64]),('residual_up',[40,64,2048]),('film_scale_weight',[40,8,256]),('film_scale_bias',[40,1,256]),('film_shift_weight',[40,8,256]),('film_shift_bias',[40,1,256])]+([('alpha',[40])] if arm_index==2 else [])
 if [(r['name'],r['shape']) for r in value['rows']]!=expected_parameters:raise RuntimeError(label+' parameter inventory changed')
 if [(r['name'],r['shape']) for r in optimizer['rows']]!=[(r['name'],r['shape']) for r in optimizer_final['rows']]: raise RuntimeError('optimizer parameter inventory changed')
 flags(summary,'summary');flags(endpoint,'endpoint');flags(change,'change');flags(frozen,'frozen')
 if summary.get('schema')!='olmo-granite-two-source-gate-paired-training-arm-summary/v1' or summary.get('arm')!=arm or summary.get('updates')!=2048 or summary.get('cases')!=2048 or summary.get('epochs')!=1 or summary.get('objective')!='pure_kl' or summary.get('schedule_sha256')!=canonical(schedule) or summary.get('updates_file')!=bind(armroot/'updates.jsonl') or not finite(summary.get('training_seconds')) or summary['training_seconds']<=0 or summary.get('fresh_optimizer') is not True or summary.get('seed_reset')!=2026100222: raise RuntimeError('arm summary changed')
 if endpoint.get('schema')!='olmo-granite-two-source-gate-paired-training-checkpoint/v1' or endpoint.get('label')!=f'{arm}_endpoint_02048' or endpoint.get('arm')!=arm or endpoint.get('step')!=2048 or endpoint.get('dimensions')!=DIM or endpoint.get('mapping')!='primary_monotone' or endpoint.get('seed')!=2026100222 or endpoint.get('objective')!='pure_kl': raise RuntimeError('endpoint metadata changed')
 manifest(endpoint['adapter_manifest'],'endpoint adapter manifest')
 expected_count=init_manifest['tensor_count']+(2 if arm_index==2 else 0)
 if endpoint['adapter_manifest']['tensor_count']!=expected_count: raise RuntimeError('endpoint tensor inventory changed')
 initial_structure=[(r['name'],r['shape'],r['count'],r['dtype']) for r in init_manifest['tensors']]
 endpoint_structure=[(r['name'],r['shape'],r['count'],r['dtype']) for r in endpoint['adapter_manifest']['tensors']]
 if arm_index==1 and endpoint_structure!=initial_structure:raise RuntimeError('control endpoint structure changed')
 if arm_index==2 and [row for row in endpoint_structure if row[0] not in {'alpha','secondary_selected'}]!=initial_structure:raise RuntimeError('treatment endpoint base structure changed')
 expected_added=[] if arm_index==1 else ['alpha','secondary_selected']
 if set(change)!={'schema','arm','initialized_manifest_sha256','endpoint_manifest_sha256','changed_base_tensors','added_gate_state',*FLAGS} or change.get('schema')!='olmo-granite-two-source-gate-paired-endpoint-change-proof/v1' or change.get('arm')!=arm or change.get('initialized_manifest_sha256')!=init_manifest['manifest_sha256'] or change.get('endpoint_manifest_sha256')!=endpoint['adapter_manifest']['manifest_sha256'] or type(change.get('changed_base_tensors')) is not int or change['changed_base_tensors']<=0 or change.get('added_gate_state')!=expected_added: raise RuntimeError('endpoint change proof changed')
 if frozen.get('schema')!='olmo-granite-two-source-gate-paired-training-endpoint-frozen/v1' or frozen.get('arm')!=arm or frozen.get('endpoint')!=bind(armroot/f'adapter-endpoint-{arm}-02048.json') or frozen.get('training_summary')!=bind(armroot/'summary.json') or frozen.get('endpoint_change_proof')!=bind(armroot/'endpoint-change-proof.json') or frozen.get('final_optimizer_state')!=bind(armroot/'optimizer-state-final.json') or frozen.get('updates')!=2048 or frozen.get('evaluation_observed') is not False: raise RuntimeError('endpoint freeze changed')
 for key,name in {'summary':'summary.json','endpoint':f'adapter-endpoint-{arm}-02048.json','endpoint_frozen':'ENDPOINT-FROZEN.json','endpoint_change_proof':'endpoint-change-proof.json','optimizer_state_final':'optimizer-state-final.json','optimizer_state_after_first_update':'optimizer-state-after-first-update.json'}.items(): check(result['arms'][arm][key],armroot/name)
 endpoint_rows.append((arm,endpoint,armroot/f'adapter-endpoint-{arm}-02048.pt'))
cleanup_rows=[read(run/f'cleanup-{arm}.json') for arm in arms]
if any(row!={'allocated_bytes':0,'reserved_bytes':0,'strict_zero':True} for row in cleanup_rows): raise RuntimeError('strict zero cleanup changed')
identity=read(run/'training/initialized-checkpoint-identity.json');flags(identity,'identity')
if identity.get('schema')!='olmo-granite-two-source-gate-paired-checkpoint-identity/v1' or identity.get('initialized')!=validated['checkpoint_identities'][config['initialized_checkpoint']['path']] or identity.get('seeded_control')!=validated['checkpoint_identities'][config['seeded_control_checkpoint']['path']] or identity.get('arms')!=arms or identity.get('unchanged') is not True: raise RuntimeError('historical checkpoint identity changed')
before=read(run/'model-before.json');after=read(run/'model-after.json');manifest(before,'model before');manifest(after,'model after')
if before!=after: raise RuntimeError('Granite model changed')
controls=read(run/'runtime-controls.json');flags(controls,'runtime controls')
exact(controls,{'schema','seed','cuda_visible_devices','cublas_workspace_config','deterministic_algorithms','matmul_allow_tf32','cudnn_allow_tf32','allocator_limit_bytes','arm_order',*FLAGS},'runtime controls')
if controls['schema']!='olmo-granite-two-source-gate-paired-training-runtime-controls/v1' or controls['seed']!=2026100222 or controls['cuda_visible_devices']!=CUDA['gpu_uuid'] or controls['cublas_workspace_config']!=':4096:8' or controls['deterministic_algorithms'] is not True or controls['matmul_allow_tf32'] is not False or controls['cudnn_allow_tf32'] is not False or controls['allocator_limit_bytes']!=CUDA['allocator_limit_bytes'] or controls['arm_order']!=arms: raise RuntimeError('runtime controls changed')
admission=read(run/'admission.json')
collector.validate_admission(admission,launch['pid'])
exact(admission,{'schema','gpu','host_memory','processes','own_bytes','free_disk_bytes','unix',*FLAGS},'admission');flags(admission,'admission')
admission_processes=admission.get('processes');admission_gpu=admission.get('gpu',{});admission_host=admission.get('host_memory',{})
admission_numeric=[admission.get('own_bytes'),admission.get('free_disk_bytes'),admission_gpu.get('total_bytes'),admission_gpu.get('free_bytes'),admission_host.get('available_bytes'),admission_host.get('process_rss_bytes')]
if set(admission_gpu)!={'uuid','total_bytes','free_bytes'} or set(admission_host)!={'available_bytes','process_rss_bytes'} or not isinstance(admission_processes,list) or len({item.get('pid') for item in admission_processes})!=len(admission_processes) or any(not isinstance(item,dict) or set(item)!={'pid','used_bytes'} or type(item['pid']) is not int or item['pid']<=0 or type(item['used_bytes']) is not int or item['used_bytes']<0 for item in admission_processes) or any(type(v) is not int or v<0 for v in admission_numeric) or admission.get('schema')!='olmo-granite-two-source-gate-paired-training-admission/v1' or admission_gpu['uuid']!=CUDA['gpu_uuid'] or admission_gpu['total_bytes']<=0 or admission_gpu['free_bytes']>admission_gpu['total_bytes'] or admission_gpu['free_bytes']<CUDA['minimum_free_bytes'] or admission_host['available_bytes']<CUDA['minimum_host_available_bytes'] or admission_host['process_rss_bytes']>CUDA['process_rss_ceiling_bytes'] or admission['free_disk_bytes']<CUDA['disk_reserve_bytes'] or admission['own_bytes']>CUDA['process_ceiling_bytes'] or not finite(admission.get('unix')): raise RuntimeError('admission changed')
owners={r.get('pid') for r in admission.get('processes',[])}
if CUDA['protected_pid'] not in owners or not owners.issubset({CUDA['protected_pid'],launch['pid']}) or admission.get('own_bytes')!=sum(r.get('used_bytes',0) for r in admission_processes if r.get('pid')==launch['pid']): raise RuntimeError('admission owners changed')
resources=lines(run/'resources.jsonl');stages=[*[x for a in (1,2) for x in ([f'arm-{a}-target-model-loaded']+[f'arm-{a}-update-{i}-before-barrier' for i in range(1,2049)])],'completed']
if [r.get('stage') for r in resources]!=stages: raise RuntimeError('resource stages changed')
resource_times=[];gpu_total=admission['gpu'].get('total_bytes')
for row in resources:
 exact(row,{'stage','gpu','host_memory','processes','own_bytes','free_disk_bytes','unix','allocated_bytes','reserved_bytes','peak_allocated_bytes','peak_reserved_bytes'},'resource row')
 if set(row.get('gpu',{}))!={'uuid','total_bytes','free_bytes'} or set(row.get('host_memory',{}))!={'available_bytes','process_rss_bytes'}:raise RuntimeError('resource nested evidence changed')
 processes=row['processes']
 if not isinstance(processes,list) or len({item.get('pid') for item in processes})!=len(processes) or any(not isinstance(item,dict) or set(item)!={'pid','used_bytes'} or type(item['pid']) is not int or item['pid']<=0 or type(item['used_bytes']) is not int or item['used_bytes']<0 for item in processes): raise RuntimeError('resource process row changed')
 if {item['pid'] for item in processes}!={CUDA['protected_pid'],launch['pid']} or row['own_bytes']!=sum(item['used_bytes'] for item in processes if item['pid']==launch['pid']): raise RuntimeError('resource owner isolation changed')
 numeric=[row.get(k) for k in ('own_bytes','free_disk_bytes','allocated_bytes','reserved_bytes','peak_allocated_bytes','peak_reserved_bytes')]+[row.get('host_memory',{}).get(k) for k in ('available_bytes','process_rss_bytes')]+[row.get('gpu',{}).get(k) for k in ('total_bytes','free_bytes')]
 if any(type(v) is not int or v<0 for v in numeric) or not finite(row.get('unix')):raise RuntimeError('resource numeric evidence changed')
 resource_times.append(row['unix'])
 if row['gpu']['uuid']!=CUDA['gpu_uuid'] or row['gpu']['total_bytes']!=gpu_total or row['gpu']['free_bytes']>gpu_total or row['host_memory']['available_bytes']<CUDA['minimum_host_available_bytes'] or row['host_memory']['process_rss_bytes']>CUDA['process_rss_ceiling_bytes'] or row['free_disk_bytes']<CUDA['disk_reserve_bytes'] or row['allocated_bytes']>row['reserved_bytes'] or row['allocated_bytes']>row['peak_allocated_bytes'] or row['reserved_bytes']>row['peak_reserved_bytes'] or row['peak_allocated_bytes']>CUDA['allocator_limit_bytes'] or row['peak_reserved_bytes']>CUDA['allocator_limit_bytes'] or row['own_bytes']>CUDA['process_ceiling_bytes']: raise RuntimeError('resource cap changed')
if resource_times!=sorted(resource_times) or resource_times[0]<runrow['started_unix'] or resource_times[-1]>work['completed_unix']:raise RuntimeError('resource chronology changed')
pids={launch['pid'],launch['monitor_pid']}
if any(pathlib.Path('/proc',str(pid)).exists() for pid in pids): raise RuntimeError('task still alive')
with pathlib.Path(config['lock']['path']).open('r') as lock:
 lock_identity=os.fstat(lock.fileno())
 if (lock_identity.st_dev,lock_identity.st_ino)!=(config['lock']['device'],config['lock']['inode']): raise RuntimeError('lock identity changed')
 fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB);fcntl.flock(lock.fileno(),fcntl.LOCK_UN)
raw=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,used_gpu_memory','--format=csv,noheader,nounits'],text=True,timeout=15)
gpu_owners={int(parts[1].strip()) for line in raw.splitlines() if line.strip() for parts in [line.split(',')] if parts[0].strip()==CUDA['gpu_uuid']}
if gpu_owners!={CUDA['protected_pid']}: raise RuntimeError('GPU owner closure changed')
metadata={};metadata_bindings={}
for path in sorted(parent.rglob('*')):
 if path.is_symlink(): raise RuntimeError('symlink in output')
 if path.is_file() and path.suffix!='.pt':
  if path.suffix not in {'.json','.jsonl','.log'}: raise RuntimeError('unexpected output file')
  name=str(path.relative_to(parent));raw=snapshot(path);metadata[name]=base64.b64encode(raw).decode('ascii');metadata_bindings[name]={'path':str(path),'bytes':len(raw),'sha256':hashlib.sha256(raw).hexdigest()}
expected={'dispatch.json','monitor-launch.json','monitor.log','launch.json','run.log','exit.json','run-v1/RUN.json','run-v1/admission.json','run-v1/runtime-controls.json','run-v1/resources.jsonl','run-v1/model-before.json','run-v1/model-after.json','run-v1/cleanup-contemporaneous_primary_pure_kl.json','run-v1/cleanup-two_source_scalar_gate_pure_kl.json','run-v1/result.json','run-v1/WORK-COMPLETE.json','run-v1/training/initialized-checkpoint-identity.json'}
for arm in arms:
 expected|={f'run-v1/training/{arm}/updates.jsonl',f'run-v1/training/{arm}/summary.json',f'run-v1/training/{arm}/optimizer-state-after-first-update.json',f'run-v1/training/{arm}/optimizer-state-final.json',f'run-v1/training/{arm}/endpoint-change-proof.json',f'run-v1/training/{arm}/adapter-endpoint-{arm}-02048.json',f'run-v1/training/{arm}/ENDPOINT-FROZEN.json'}
if set(metadata)!=expected or len(metadata)!=31 or sum(v['bytes'] for v in metadata_bindings.values())>512*1024*1024: raise RuntimeError('metadata inventory changed')
tensor_files=sorted(path for path in parent.rglob('*.pt'));expected_tensors=sorted(path for _,_,path in endpoint_rows)
if tensor_files!=expected_tensors: raise RuntimeError('tensor inventory changed')
print(json.dumps({'phase':'prehash-metadata-validated'}),file=sys.stderr,flush=True)
source_stats=[]
for case_id in [r['case_id'] for r in schedule]:
 row=source_rows[case_id];path=pathlib.Path(row['file']['path']);observed=stat(path)
 if observed!=row['stat_identity']: raise RuntimeError('source capture stat changed')
 source_stats.append(observed)
if len({(r['device'],r['inode']) for r in source_stats})!=2048: raise RuntimeError('source stat uniqueness changed')
init_stat=stat(pathlib.Path(config['initialized_checkpoint']['path']));seed_stat=stat(pathlib.Path(config['seeded_control_checkpoint']['path']))
if init_stat!=identity['initialized'] or seed_stat!=identity['seeded_control']: raise RuntimeError('historical checkpoint stat changed')
endpoint_bindings={};endpoint_stats={}
for arm,endpoint,path in endpoint_rows:
 endpoint_bindings[arm],endpoint_stats[arm]=hash_new_endpoint(path,endpoint['checkpoint'],config['tensor_budget']['endpoint_bytes_maximum'])
print(json.dumps({'phase':'endpoint-hash-complete','files':2}),file=sys.stderr,flush=True)
receipt={'schema':'olmo-granite-two-source-gate-paired-training-physical-closure/v1','verdict':'PASS_TWO_SOURCE_GATE_PAIRED_TRAINING_PHYSICAL_CLOSURE','unix':time.time(),'config':bind(config_path),'result':bind(run/'result.json'),'work':bind(run/'WORK-COMPLETE.json'),'exit':bind(parent/'exit.json'),'installed':installed,'prehash_metadata_validated':True,'source_files_statted':2048,'source_stat_identities':source_stats,'historical_source_files_rehashed':0,'initialized_checkpoint_statted':True,'initialized_checkpoint_stat':init_stat,'initialized_checkpoint_rehashed':False,'seeded_control_checkpoint_statted':True,'seeded_control_checkpoint_stat':seed_stat,'seeded_control_checkpoint_rehashed':False,'new_endpoint_files_rehashed':2,'endpoints':endpoint_bindings,'endpoint_stats':endpoint_stats,'task_pids_absent':sorted(pids),'original_lock_released':True,'protected_pid_present':CUDA['protected_pid'],'strict_zero_cleanups':2,'contains_tensors':False,'files':metadata_bindings,**FLAGS}
signal.alarm(0);print(json.dumps({'files':metadata,'closure':receipt},sort_keys=True))
"""


def read_regular(path: Path) -> bytes:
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
        return raw
    finally:
        os.close(descriptor)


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
    linked = False
    try:
        with tempfile.NamedTemporaryFile("wb", dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, path)
        linked = True
        fsync_directory(path.parent)
    except BaseException:
        if linked:
            path.unlink(missing_ok=True)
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
            with path.open("xb") as stream:
                stream.write(raw)
                stream.flush()
                os.fsync(stream.fileno())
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


ARMS = ("contemporaneous_primary_pure_kl", "two_source_scalar_gate_pure_kl")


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
        "run-v1/model-before.json",
        "run-v1/model-after.json",
        "run-v1/cleanup-contemporaneous_primary_pure_kl.json",
        "run-v1/cleanup-two_source_scalar_gate_pure_kl.json",
        "run-v1/result.json",
        "run-v1/WORK-COMPLETE.json",
        "run-v1/training/initialized-checkpoint-identity.json",
    }
    for arm in ARMS:
        prefix = f"run-v1/training/{arm}"
        names |= {
            f"{prefix}/updates.jsonl",
            f"{prefix}/summary.json",
            f"{prefix}/optimizer-state-after-first-update.json",
            f"{prefix}/optimizer-state-final.json",
            f"{prefix}/endpoint-change-proof.json",
            f"{prefix}/adapter-endpoint-{arm}-02048.json",
            f"{prefix}/ENDPOINT-FROZEN.json",
        }
    return names


def validate_upload_manifest(
    raw: bytes, stage: Path, remote_code: Path
) -> dict[str, str]:
    manifest = json.loads(raw)
    files = manifest.get("files")
    if (
        set(manifest) != {"schema", "remote_directory", "contains_tensors", "files"}
        or manifest.get("schema") != "selected-layer-upload/v1"
        or manifest.get("remote_directory") != str(remote_code)
        or manifest.get("contains_tensors") is not False
        or not isinstance(files, dict)
        or not files
        or {"training_phase.py", "collect_training.py", "protocol-h100-v1.json"}
        - set(files)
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
    if {path.name for path in stage.iterdir()} != set(files) or any(
        not path.is_file() or path.is_symlink() for path in stage.iterdir()
    ):
        raise ValueError("local staged inventory changed")
    return installed


def decode_remote_payload(
    raw_response: bytes, installed: Mapping[str, str], remote_root: Path
) -> tuple[dict[str, bytes], dict[str, Any]]:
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
        "initialized_checkpoint_statted",
        "initialized_checkpoint_stat",
        "initialized_checkpoint_rehashed",
        "seeded_control_checkpoint_statted",
        "seeded_control_checkpoint_stat",
        "seeded_control_checkpoint_rehashed",
        "new_endpoint_files_rehashed",
        "endpoints",
        "endpoint_stats",
        "task_pids_absent",
        "original_lock_released",
        "protected_pid_present",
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
        != "olmo-granite-two-source-gate-paired-training-physical-closure/v1"
        or receipt.get("verdict")
        != "PASS_TWO_SOURCE_GATE_PAIRED_TRAINING_PHYSICAL_CLOSURE"
        or receipt.get("installed") != dict(installed)
        or receipt.get("prehash_metadata_validated") is not True
        or receipt.get("source_files_statted") != 2048
        or receipt.get("historical_source_files_rehashed") != 0
        or receipt.get("initialized_checkpoint_statted") is not True
        or receipt.get("initialized_checkpoint_rehashed") is not False
        or receipt.get("seeded_control_checkpoint_statted") is not True
        or receipt.get("seeded_control_checkpoint_rehashed") is not False
        or receipt.get("new_endpoint_files_rehashed") != 2
        or receipt.get("original_lock_released") is not True
        or receipt.get("protected_pid_present") != 68068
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
        or len(source_stats) != 2048
        or not all(_valid_stat(item) for item in source_stats)
        or len({(item["device"], item["inode"]) for item in source_stats}) != 2048
        or not _valid_stat(receipt.get("initialized_checkpoint_stat"))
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
        "config": remote_root / "code-v1/protocol-h100-v1.json",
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
    if receipt["config"]["sha256"] != installed.get("protocol-h100-v1.json"):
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
        name = f"run-v1/training/{arm}/adapter-endpoint-{arm}-02048.json"
        metadata = json.loads(decoded[name])
        if (
            metadata.get("checkpoint") != endpoints[arm]
            or endpoint_stats[arm]["path"] != endpoints[arm]["path"]
            or endpoint_stats[arm]["bytes"] != endpoints[arm]["bytes"]
        ):
            raise ValueError("endpoint physical crosslink changed")
    return decoded, receipt


def record_failure(error_path: Path, failure: BaseException) -> None:
    raw = (
        json.dumps(
            {
                "schema": "olmo-granite-two-source-gate-paired-training-collector-error/v1",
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


def _collect() -> None:
    import operate_training  # pyright: ignore[reportMissingImports]

    destination = ROOT / "retrieved-paired-training-v1"
    receipt_path = ROOT / "paired-training-physical-closure-v1.json"
    error_path = ROOT / "paired-training-collector-error-v1.json"
    recovery_path = ROOT / "paired-training-collector-response-v1.json"
    if destination.exists() or receipt_path.exists() or error_path.exists():
        raise FileExistsError("paired training collection output already exists")
    remote_root = Path(str(operate_training.REMOTE))
    installed = validate_upload_manifest(
        read_regular(ROOT / "upload-manifest-v1.json"),
        ROOT / "upload-v1",
        remote_root / "code-v1",
    )
    if recovery_path.exists():
        raw_response = read_regular(recovery_path)
    else:
        try:
            response = operate_training.transport()._remote_python(
                "h100",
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
    decoded, receipt = decode_remote_payload(raw_response, installed, remote_root)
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
