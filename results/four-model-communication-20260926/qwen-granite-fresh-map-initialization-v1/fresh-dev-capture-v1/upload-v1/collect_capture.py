"""Collect fresh-map-initialization capture metadata and close all 64 new DEV tensors."""

from __future__ import annotations

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
import ctypes
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import stat
import sys
import tempfile
import time
from typing import Any, Callable, Mapping, Sequence


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import operate_capture as operate  # pyright: ignore[reportMissingImports]  # noqa: E402

ROOT = operate.ROOT
HOST = "192.222.58.253"
REMOTE = operate.REMOTE
ATTEMPT = REMOTE / "attempt-v1"
RUN = ATTEMPT / "run-v1"
RAW_RESPONSE = ROOT / "capture-collector-response-v1.json"
CLAIM = ROOT / "capture-collector-once.claim"
DESTINATION = ROOT / "retrieved-capture-v1"
PHYSICAL = ROOT / "capture-physical-closure-v1.json"
ERROR = ROOT / "capture-collector-error-v1.json"
LOCAL_ERROR = ROOT / "capture-collector-local-error-v1.json"
EXPECTED_INSTALLED = {
    "operate_capture.py",
    "continuation_scoring.py",
    "mesh_architectures.py",
    "mesh_rendering.py",
    "resource_guard.py",
    "roster_runtime.py",
    "transfer_runtime.py",
    "PROPOSAL.md",
    "capture_phase.py",
    "collect_capture.py",
    "code-review-v1.json",
    "training-config.json",
    "training-independent-acceptance-v1.json",
    "training-physical-closure-v1.json",
    "training-result-v1.json",
    "fresh-dev-cases-v1.json",
    "fresh-dev-independent-acceptance-v1.json",
    "launch_capture.py",
    "proposal-independent-review-v1.json",
    "protocol-gh200-v1.json",
}
EXPECTED_METADATA = {
    "dispatch.json",
    "monitor-launch.json",
    "monitor.log",
    "launch.json",
    "run.log",
    "exit.json",
    "run-v1/RUN.json",
    "run-v1/admission.json",
    "run-v1/storage-admission.json",
    "run-v1/runtime-controls.json",
    "run-v1/resources.jsonl",
    "run-v1/parameter-before.json",
    "run-v1/parameter-after.json",
    "run-v1/source-cleanup.json",
    "run-v1/tensor-inventory.json",
    "run-v1/result.json",
    "run-v1/WORK-COMPLETE.json",
    "run-v1/source/new-captures.jsonl",
    "run-v1/source/combined-manifest.json",
    "run-v1/source/SOURCE-CAPTURES-FROZEN.json",
    "run-v1/source/timings.json",
}


FLAGS = {
    "quality_certified": False,
    "qualification_allowed": False,
    "route_qualified": False,
    "promotion_allowed": False,
    "winner_selected": False,
}
CUDA_CONTRACT = {
    "gpu_uuid": "GPU-6921986c-762e-7cca-b03f-abc354e13109",
    "device": "cuda:0",
    "external_owner_baseline": [],
    "minimum_free_bytes": 50 << 30,
    "allocator_limit_bytes": 44 << 30,
    "process_ceiling_bytes": 43 << 30,
    "minimum_host_available_bytes": 64 << 30,
    "process_rss_ceiling_bytes": 64 << 30,
    "disk_reserve_bytes": 30 << 30,
}


def validate_cuda_contract(value: Mapping[str, Any]) -> None:
    if dict(value) != CUDA_CONTRACT:
        raise ValueError("capture CUDA contract changed")


def validate_parameter_manifest(value: Any) -> None:
    if not isinstance(value, Mapping) or set(value) != {
        "tensor_count",
        "finite",
        "tensors",
        "manifest_sha256",
    }:
        raise ValueError("transported parameter manifest changed")
    tensors = value.get("tensors")
    body = {key: value[key] for key in ("tensor_count", "finite", "tensors")}
    if (
        value.get("finite") is not True
        or not isinstance(tensors, list)
        or value.get("tensor_count") != len(tensors)
        or value.get("manifest_sha256") != canonical(body)
    ):
        raise ValueError("transported parameter manifest changed")
    for row in tensors:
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
            or row.get("finite") is not True
            or not isinstance(row.get("native_sha256"), str)
            or len(row["native_sha256"]) != 64
        ):
            raise ValueError("transported parameter manifest changed")


def same_content_binding(left: Mapping[str, Any], right: Mapping[str, Any]) -> bool:
    """Compare relocatable file bindings by immutable content identity."""

    return (
        type(left.get("bytes")) is int
        and left.get("bytes") == right.get("bytes")
        and isinstance(left.get("sha256"), str)
        and len(left["sha256"]) == 64
        and left.get("sha256") == right.get("sha256")
    )


def validate_training_evidence_local(
    accepted: Mapping[str, Any],
    result: Mapping[str, Any],
    physical: Mapping[str, Any],
    config: Mapping[str, Any],
    *,
    stat_endpoints: bool = False,
) -> list[Mapping[str, Any]]:
    arms = [
        "fresh_normalized_depth",
        "fresh_evaluated_direct_primary_monotone_2ff7d727",
    ]
    stats = physical.get("endpoint_stat_identities")
    if (
        accepted.get("schema")
        != "qwen-granite-fresh-map-initialization-paired-training-independent-acceptance/v1"
        or accepted.get("verdict")
        != "ACCEPT_VALID_FRESH_MAP_INITIALIZATION_PAIRED_TRAINING"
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
        or result.get("schema")
        != "qwen-granite-fresh-map-initialization-paired-training-result/v1"
        or result.get("config_sha256") != config["training_config"]["sha256"]
        or result.get("arms") != arms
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
        or set(result.get("arm_results", {})) != set(arms)
        or physical.get("schema")
        != "qwen-granite-fresh-map-initialization-paired-training-physical-closure/v1"
        or physical.get("verdict")
        != "PASS_FRESH_MAP_INITIALIZATION_PAIRED_TRAINING_PHYSICAL_CLOSURE"
        or not same_content_binding(
            accepted.get("config", {}), config["training_config"]
        )
        or not same_content_binding(
            accepted.get("result", {}), config["training_result"]
        )
        or not same_content_binding(
            accepted.get("physical_closure", {}), config["training_physical_closure"]
        )
        or not same_content_binding(
            physical.get("config", {}), config["training_config"]
        )
        or not isinstance(stats, list)
        or len(stats) != 2
        or physical.get("new_endpoint_files_statted") != 2
        or physical.get("new_endpoint_files_hashed_by_collector") != 0
        or physical.get("producer_endpoint_hash_receipts") != 2
        or physical.get("historical_tensor_files_statted") != 992
        or physical.get("historical_tensor_files_hashed") != 0
        or physical.get("tensor_files_transported") != 0
        or physical.get("contains_tensors") is not False
    ):
        raise ValueError("trusted training evidence changed")
    for index, arm in enumerate(arms):
        row = result["arm_results"][arm]
        endpoint = row.get("endpoint", {})
        if (
            row.get("updates") != 960
            or row.get("optimizer_steps") != 960
            or row.get("strict_zero_cleanup") is not True
            or endpoint.get("checkpoint_stat_identity") != stats[index]
            or not endpoint.get("checkpoint", {})
            .get("path", "")
            .endswith(f"/{arm}/adapter-endpoint-{arm}-00960.pt")
        ):
            raise ValueError("trusted training arm changed")
        if stat_endpoints and stat_identity(Path(stats[index]["path"])) != stats[index]:
            raise ValueError("training endpoint stat changed")
    return stats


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


def validate_source_trace_hashes(
    trace_row: Mapping[str, Any],
    proof: Mapping[str, Any],
    expected_flat_prefix_sha256: str,
) -> None:
    """Close the batched runtime digest and flat frozen-data digest together."""

    consumed = proof.get("consumed_input_ids")
    if (
        not isinstance(consumed, list)
        or trace_row.get("input_ids_sha256") != canonical([consumed])
        or proof.get("input_ids_sha256") != canonical([consumed])
        or canonical(consumed) != expected_flat_prefix_sha256
    ):
        raise ValueError("source-only trace digest changed")


def stat_identity(path: Path) -> dict[str, Any]:
    value = path.lstat()
    if not stat.S_ISREG(value.st_mode):
        raise ValueError("regular endpoint required")
    return {
        "path": str(path),
        "bytes": value.st_size,
        "device": value.st_dev,
        "inode": value.st_ino,
        "mtime_ns": value.st_mtime_ns,
        "mode": value.st_mode,
    }


def binding(path: Path) -> dict[str, Any]:
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": sha256(path)}


def validate_combined_manifest(
    combined: Mapping[str, Any], ordered_ids: Sequence[str]
) -> list[Mapping[str, Any]]:
    if (
        set(combined)
        != {
            "schema",
            "records",
            "case_ids_sha256",
            "total_cases",
            "training_cases",
            "dev_cases",
            "reused_cases",
            "new_cases",
            "new_bytes",
            "historical_files_rehashed",
            "new_file_hashes_computed_once",
            "source_model",
            "content_dtype",
            "source_only",
            "dev_continuation_or_target_forward_performed",
            "recipient_forward_performed",
            *FLAGS,
        }
        or combined.get("schema")
        != "qwen-granite-fresh-map-initialization-source-combined-manifest/v1"
        or combined.get("case_ids_sha256") != canonical(list(ordered_ids))
        or combined.get("total_cases") != 64
        or combined.get("training_cases") != 0
        or combined.get("dev_cases") != 64
        or combined.get("reused_cases") != 0
        or combined.get("new_cases") != 64
        or combined.get("historical_files_rehashed") != 0
        or combined.get("new_file_hashes_computed_once") != 64
        or combined.get("content_dtype") != "float32"
        or combined.get("source_only") is not True
        or combined.get("dev_continuation_or_target_forward_performed") is not False
        or combined.get("recipient_forward_performed") is not False
        or any(combined.get(key) is not value for key, value in FLAGS.items())
    ):
        raise ValueError("combined capture manifest changed")
    records = combined.get("records")
    if not isinstance(records, list) or [row.get("case_id") for row in records] != list(
        ordered_ids
    ):
        raise ValueError("combined capture order changed")
    new = [
        row
        for row in records
        if row.get("provenance") == "fresh_map_initialization_fresh_dev_source_capture"
    ]
    if (
        len(new) != 64
        or any(row.get("order_index") != index for index, row in enumerate(records))
        or any(
            row.get("content_hash_computed_once_at_finalization") is not True
            for row in new
        )
    ):
        raise ValueError("combined capture provenance changed")
    return new


def hash_new_files(
    records: Sequence[Mapping[str, Any]], *, maximum_workers: int = 4
) -> list[dict[str, Any]]:
    """Hash new tensors once with bounded parallelism, preserving record order."""

    if maximum_workers != 4:
        raise ValueError("physical hash worker bound changed")

    def observe(record: Mapping[str, Any]) -> dict[str, Any]:
        expected = record.get("file")
        if not isinstance(expected, Mapping) or set(expected) != {
            "path",
            "bytes",
            "sha256",
        }:
            raise ValueError("new tensor binding changed")
        path = Path(str(expected["path"]))
        if path.is_symlink() or not path.is_file():
            raise ValueError("new tensor is not regular")
        observed = binding(path)
        if observed != expected:
            raise ValueError("new tensor content changed")
        return observed

    with ThreadPoolExecutor(max_workers=maximum_workers) as executor:
        return list(executor.map(observe, records))


REMOTE_CHECK = r"""
import base64
from concurrent.futures import ThreadPoolExecutor
import fcntl,hashlib,json,math,os,pathlib,signal,stat,subprocess,sys,time
root=pathlib.Path(sys.argv[1]); installed=json.loads(sys.argv[2]); code=root/'code-v1'; parent=root/'attempt-v1'; run=parent/'run-v1'
config_path=code/'protocol-gh200-v1.json'; FLAGS={'quality_certified':False,'qualification_allowed':False,'route_qualified':False,'promotion_allowed':False,'winner_selected':False}
snapshots={}
def deadline(_signum,_frame): raise TimeoutError('physical closure exceeded 900 seconds')
signal.signal(signal.SIGALRM,deadline); signal.alarm(900)
def raw(path):
 key=str(path)
 if key in snapshots:
  data,expected=snapshots[key]; current=os.lstat(path); identity=(current.st_dev,current.st_ino,current.st_size,current.st_mtime_ns)
  if identity!=expected or not stat.S_ISREG(current.st_mode): raise RuntimeError('remote metadata replaced after snapshot: '+str(path))
  return data
 fd=os.open(path,os.O_RDONLY|getattr(os,'O_NOFOLLOW',0))
 try:
  before=os.fstat(fd); chunks=[]
  while True:
   chunk=os.read(fd,8<<20)
   if not chunk: break
   chunks.append(chunk)
  after=os.fstat(fd)
 finally: os.close(fd)
 current=os.lstat(path); data=b''.join(chunks)
 identity=lambda value:(value.st_dev,value.st_ino,value.st_size,value.st_mtime_ns)
 if not stat.S_ISREG(before.st_mode) or identity(before)!=identity(after) or identity(after)!=identity(current) or len(data)!=after.st_size: raise RuntimeError('remote metadata changed: '+str(path))
 snapshots[key]=(data,identity(after))
 return data
def bind_raw(path,data): return {'path':str(path),'bytes':len(data),'sha256':hashlib.sha256(data).hexdigest()}
def bind(path):
 data=raw(path); return bind_raw(path,data)
def stat_identity(path):
 fd=os.open(path,os.O_RDONLY|getattr(os,'O_NOFOLLOW',0))
 try: before=os.fstat(fd); after=os.fstat(fd)
 finally: os.close(fd)
 current=os.lstat(path); identity=lambda value:(value.st_dev,value.st_ino,value.st_size,value.st_mtime_ns)
 if not stat.S_ISREG(before.st_mode) or identity(before)!=identity(after) or identity(after)!=identity(current): raise RuntimeError('nonregular or replaced path: '+str(path))
 return {'path':str(path),'bytes':after.st_size,'device':after.st_dev,'inode':after.st_ino,'mtime_ns':after.st_mtime_ns,'mode':after.st_mode}
def read_bytes(path): return raw(path)
def read(path):
 value=json.loads(raw(path).decode('utf8'))
 if not isinstance(value,dict): raise RuntimeError('metadata object changed: '+str(path))
 return value
def lines(path):
 return [json.loads(line) for line in raw(path).decode('utf8').splitlines() if line]
def exact(value,keys,label):
 if set(value)!=set(keys): raise RuntimeError(label+' keys changed')
def flags(value,label):
 if any(value.get(key) is not expected for key,expected in FLAGS.items()): raise RuntimeError(label+' flags changed')
def finite(value): return not isinstance(value,bool) and isinstance(value,(int,float)) and math.isfinite(value)
def canonical(value): return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def check_binding(value,path):
 if value!=bind(path): raise RuntimeError('binding changed: '+str(path))
def same_content(left,right):
 return (isinstance(left,dict) and isinstance(right,dict) and type(left.get('bytes')) is int and left.get('bytes')==right.get('bytes')
  and isinstance(left.get('sha256'),str) and len(left['sha256'])==64 and left.get('sha256')==right.get('sha256'))
def validate_training_evidence_remote(accepted,train,physical,config):
 arms=['fresh_normalized_depth','fresh_evaluated_direct_primary_monotone_2ff7d727']
 stats=physical.get('endpoint_stat_identities')
 if (accepted.get('schema')!='qwen-granite-fresh-map-initialization-paired-training-independent-acceptance/v1' or accepted.get('verdict')!='ACCEPT_VALID_FRESH_MAP_INITIALIZATION_PAIRED_TRAINING' or accepted.get('approved') is not True or accepted.get('reviewed_by')!='/root/local_probe_review' or accepted.get('metadata_files')!=39 or accepted.get('historical_tensor_files_statted')!=992 or accepted.get('historical_tensor_files_hashed')!=0 or accepted.get('endpoints_written')!=2 or accepted.get('total_updates')!=1920 or accepted.get('strict_zero_cleanup') is not True or set(accepted.get('raw_response',{}))!={'path','bytes','sha256'} or set(accepted.get('collector',{}))!={'path','bytes','sha256'} or train.get('schema')!='qwen-granite-fresh-map-initialization-paired-training-result/v1' or train.get('config_sha256')!=config['training_config']['sha256'] or train.get('arms')!=arms or [train.get(k) for k in ('updates_per_arm','total_updates','endpoints_written','new_endpoint_hashes','historical_tensor_files_hashed','strict_zero_arm_cleanups')]!=[960,1920,2,2,0,2] or train.get('strict_zero_initialization_cleanup') is not True or train.get('teacher_use_cache') is not False or train.get('native_prefix_content_used') is not False or train.get('cache_mse_computed') is not False or set(train.get('arm_results',{}))!=set(arms) or physical.get('schema')!='qwen-granite-fresh-map-initialization-paired-training-physical-closure/v1' or physical.get('verdict')!='PASS_FRESH_MAP_INITIALIZATION_PAIRED_TRAINING_PHYSICAL_CLOSURE' or not same_content(accepted.get('config'),config['training_config']) or not same_content(accepted.get('result'),config['training_result']) or not same_content(accepted.get('physical_closure'),config['training_physical_closure']) or not same_content(physical.get('config'),config['training_config']) or not isinstance(stats,list) or len(stats)!=2 or physical.get('new_endpoint_files_statted')!=2 or physical.get('new_endpoint_files_hashed_by_collector')!=0 or physical.get('producer_endpoint_hash_receipts')!=2 or physical.get('historical_tensor_files_statted')!=992 or physical.get('historical_tensor_files_hashed')!=0 or physical.get('tensor_files_transported')!=0 or physical.get('contains_tensors') is not False): raise RuntimeError('training acceptance changed')
 for index,arm in enumerate(arms):
  row=train['arm_results'][arm]; endpoint=row.get('endpoint',{})
  if (row.get('updates')!=960 or row.get('optimizer_steps')!=960 or row.get('strict_zero_cleanup') is not True or endpoint.get('checkpoint_stat_identity')!=stats[index] or not endpoint.get('checkpoint',{}).get('path','').endswith('/'+arm+'/adapter-endpoint-'+arm+'-00960.pt')): raise RuntimeError('training arm changed')
  current=stat_identity(pathlib.Path(stats[index]['path']))
  if current!=stats[index]: raise RuntimeError('training endpoint stat changed')
def manifest(value,label):
 exact(value,{'tensor_count','finite','tensors','manifest_sha256'},label); body={key:value[key] for key in ('tensor_count','finite','tensors')}
 if value['finite'] is not True or value['tensor_count']!=len(value['tensors']) or value['manifest_sha256']!=canonical(body): raise RuntimeError(label+' digest changed')
 for row in value['tensors']:
  if set(row)!={'name','shape','count','dtype','device','native_sha256','finite'} or row['finite'] is not True or len(row['native_sha256'])!=64: raise RuntimeError(label+' tensor changed')
if set(installed)!={path.name for path in code.iterdir()}: raise RuntimeError('installed inventory changed')
for name,want in installed.items():
 path=code/name
 data=raw(path)
 if hashlib.sha256(data).hexdigest()!=want: raise RuntimeError('installed file changed: '+name)
config_raw=raw(config_path); config=json.loads(config_raw); config_sha=hashlib.sha256(config_raw).hexdigest()
top={'schema','worker_id','seed','helpers','code','manifest','proposal','proposal_review','training_config','fresh_dev_cases','fresh_dev_acceptance','training_acceptance','training_result','training_physical_closure','model','capture','tensor_budget','cuda','lock','output_root','timeout_seconds','inner_timeout_seconds','flags'}
if (set(config)!=top or config['schema']!='qwen-granite-fresh-map-initialization-source-capture-config/v1' or config['worker_id']!='gh200' or config['seed']!=2026100222 or config['timeout_seconds']!=900 or config['inner_timeout_seconds']!=780 or config['flags']!=FLAGS): raise RuntimeError('config contract changed')
cuda=config['cuda']; capture=config['capture']
if (config['output_root']!=str(parent) or config['model']!={'alias':'qwen3','identity':'Qwen/Qwen3-4B-Instruct-2507@cdbee75f17c01a7cc42f958dc650907174af0554','artifact_manifest_sha256':'52d0a66a307d90bb89140cf33f967debafade77164c925e0b3bf69ddc8f9d553','load_dtype':'float16','execution_dtype':'float32'}
 or set(capture)!={'total_cases','training_cases','dev_cases','reused_cases','new_cases','content_dtype','source_only','scored_tokens','total_source_tokens','total_raw_bytes','new_source_tokens','new_raw_bytes','dev_prefix_preprocessing_allowed','dev_continuation_or_target_forward_allowed','recipient_forward_allowed'}
 or any(capture.get(key)!=value for key,value in {'total_cases':64,'training_cases':0,'dev_cases':64,'reused_cases':0,'new_cases':64,'content_dtype':'float32','source_only':True,'scored_tokens':64,'dev_prefix_preprocessing_allowed':True,'dev_continuation_or_target_forward_allowed':False,'recipient_forward_allowed':False}.items())
 or capture.get('total_source_tokens')!=capture.get('new_source_tokens') or capture.get('total_source_tokens')!=26117 or capture.get('total_raw_bytes')!=capture.get('new_raw_bytes') or capture.get('total_raw_bytes')!=7702216704
 or set(config['tensor_budget'])!={'new_files','new_bytes_maximum','serialized_bytes_maximum','disk_reserve_bytes'} or config['tensor_budget']['new_files']!=64 or config['tensor_budget']['new_bytes_maximum']!=64<<30 or config['tensor_budget']['serialized_bytes_maximum']!=8606656103 or config['tensor_budget']['disk_reserve_bytes']!=30<<30
 or config['lock']!={'path':'/home/ubuntu/model-mesh-20260926/.counterfactual-cuda-fp32.lock','device':64769,'inode':19190451}
 or cuda!={'gpu_uuid':'GPU-6921986c-762e-7cca-b03f-abc354e13109','device':'cuda:0','external_owner_baseline':[],'minimum_free_bytes':50<<30,'allocator_limit_bytes':44<<30,'process_ceiling_bytes':43<<30,'minimum_host_available_bytes':64<<30,'process_rss_ceiling_bytes':64<<30,'disk_reserve_bytes':30<<30}): raise RuntimeError('fixed capture contract changed')
for key in ('fresh_dev_cases','fresh_dev_acceptance','training_acceptance','training_result','training_physical_closure','manifest','proposal','proposal_review','training_config'): check_binding(config[key],pathlib.Path(config[key]['path']))
for group in ('helpers','code'):
 for value in config[group].values(): check_binding(value,pathlib.Path(value['path']))
dispatch=read(parent/'dispatch.json'); monitor=read(parent/'monitor-launch.json'); launch=read(parent/'launch.json'); end=read(parent/'exit.json'); runrow=read(run/'RUN.json'); work=read(run/'WORK-COMPLETE.json'); result=read(run/'result.json')
for label,row in (('dispatch',dispatch),('monitor',monitor),('launch',launch),('exit',end),('run',runrow),('work',work),('result',result)): flags(row,label)
exact(dispatch,{'schema','monitor_pid','unix','config_sha256','output',*FLAGS},'dispatch'); exact(monitor,{*dispatch,'arguments'},'monitor')
exact(launch,{'pid','monitor_pid','started_unix','timeout_seconds','config_sha256','cublas_workspace_config',*FLAGS},'launch'); exact(end,{*launch,'finished_unix','returncode','timed_out','signals_received','signals_sent','child_reaped'},'exit')
exact(runrow,{'schema','pid','started_unix','config_sha256',*FLAGS},'RUN'); exact(work,{'schema','pid','completed_unix','config_sha256','result',*FLAGS},'WORK')
if (dispatch['schema']!='qwen-granite-fresh-map-initialization-source-capture-dispatch/v1' or monitor['schema']!='qwen-granite-fresh-map-initialization-source-capture-monitor-launch/v1' or runrow['schema']!='qwen-granite-fresh-map-initialization-source-capture-run/v1' or work['schema']!='qwen-granite-fresh-map-initialization-source-capture-work-complete/v1'
 or dispatch['output']!=str(run) or monitor['output']!=str(run) or not dispatch['config_sha256']==monitor['config_sha256']==launch['config_sha256']==runrow['config_sha256']==work['config_sha256']==config_sha
 or monitor['arguments']!=['/home/ubuntu/model-mesh-20260926/runtime/bin/python',str(code/'launch_capture.py'),'--config',str(config_path),'--config-sha256',config_sha,'--monitor']
 or type(launch['pid']) is not int or type(launch['monitor_pid']) is not int or launch['pid']<=0 or launch['monitor_pid']<=0 or launch['pid']==launch['monitor_pid']
 or not dispatch['monitor_pid']==monitor['monitor_pid']==launch['monitor_pid'] or not launch['pid']==end['pid']==runrow['pid']==work['pid']
 or any(end.get(key)!=launch.get(key) for key in ('pid','monitor_pid','started_unix','timeout_seconds','config_sha256','cublas_workspace_config',*FLAGS))
 or launch['timeout_seconds']!=900 or launch['cublas_workspace_config']!=':4096:8' or end['returncode']!=0 or end['timed_out'] is not False or end['signals_received']!=[] or end['signals_sent']!=[] or end['child_reaped'] is not True or work['result']!=bind(run/'result.json')): raise RuntimeError('lifecycle changed')
times=[dispatch['unix'],monitor['unix'],launch['started_unix'],runrow['started_unix'],work['completed_unix'],end['finished_unix']]
if any(not finite(value) or value<=0 for value in times) or dispatch['unix']!=monitor['unix'] or dispatch['unix']>launch['started_unix'] or launch['started_unix']>runrow['started_unix'] or runrow['started_unix']>work['completed_unix'] or work['completed_unix']>end['finished_unix']: raise RuntimeError('lifecycle chronology changed')
for name in ('FAILED.json','primary-error.json','cleanup-error.json'):
 if (run/name).exists(): raise RuntimeError('failure marker present: '+name)
if (parent/'error.json').exists(): raise RuntimeError('launcher failure marker present')
input_keys=('fresh_dev_cases','fresh_dev_acceptance','training_acceptance','training_result','training_physical_closure','proposal','proposal_review','training_config')
result_keys={'schema','config_sha256','total_cases','training_cases','dev_cases','reused_cases','new_cases','new_bytes','runtime_seconds','source_only','source_model_loaded_then_cleaned','target_model_loaded','training_performed','dev_continuation_or_target_forward_performed','recipient_forward_performed','model_frozen',*input_keys,'admission','storage_admission','runtime_controls','parameter_before','parameter_after','resources','timings','new_captures','combined_manifest','captures_frozen','tensor_inventory','cleanup','strict_zero',*FLAGS}
exact(result,result_keys,'result')
if (result['schema']!='qwen-granite-fresh-map-initialization-source-capture-result/v1' or result['config_sha256']!=config_sha or result['total_cases']!=64 or result['training_cases']!=0 or result['dev_cases']!=64 or result['reused_cases']!=0 or result['new_cases']!=64 or not finite(result['runtime_seconds']) or result['runtime_seconds']<=0 or result['source_only'] is not True or result['source_model_loaded_then_cleaned'] is not True or result['target_model_loaded'] is not False or result['training_performed'] is not False or result['dev_continuation_or_target_forward_performed'] is not False or result['recipient_forward_performed'] is not False or result['model_frozen'] is not True or result['strict_zero'] is not True): raise RuntimeError('result contract changed')
for key in input_keys:
 if result[key]!=config[key]: raise RuntimeError('result input binding changed: '+key)
bound={'admission':'admission.json','storage_admission':'storage-admission.json','runtime_controls':'runtime-controls.json','parameter_before':'parameter-before.json','parameter_after':'parameter-after.json','resources':'resources.jsonl','timings':'source/timings.json','new_captures':'source/new-captures.jsonl','combined_manifest':'source/combined-manifest.json','captures_frozen':'source/SOURCE-CAPTURES-FROZEN.json','tensor_inventory':'tensor-inventory.json','cleanup':'source-cleanup.json'}
for key,name in bound.items(): check_binding(result[key],run/name)
data=read(pathlib.Path(config['fresh_dev_cases']['path'])); ordered=data.get('validation_ids'); rows=data.get('validation_cases'); indexed={row.get('id'):row for row in rows or []}
if (data.get('schema')!='qwen-granite-fresh-map-initialization-cases/v1' or not isinstance(ordered,list) or not isinstance(rows,list) or len(ordered)!=64 or len(rows)!=64 or len(set(ordered))!=64 or set(ordered)!=set(indexed) or data.get('validation_order_sha256')!='5545e6657e266b7d8da2e3a1f22017b1efb1e0c164218cb47a74552499dc8ec2' or data.get('validation_order_sha256')!=canonical(ordered) or data.get('source_prefix_tokens_total')!=26117 or data.get('projected_source_capture_raw_bytes')!=7702216704 or data.get('storage_projection',{}).get('source_serialized_bytes_maximum')!=8606656103 or any(row.get('study_split')!='candidate_validation' for row in rows) or len({row.get('article_sha256') for row in rows})!=64): raise RuntimeError('frozen fresh-map DEV data changed')
for bucket in ('approximately-256','approximately-512'):
 for quartile in ('q1','q2','q3','q4'):
  if sum(row.get('prefix_bucket')==bucket and row.get('granite_prefix_quantile_stratum')==quartile for row in rows)!=8: raise RuntimeError('fresh DEV bucket/quartile balance changed')
total_tokens=sum(indexed[case]['render_checks']['qwen3']['prefix_tokens'] for case in ordered)
if (capture['total_source_tokens']!=total_tokens or capture['total_raw_bytes']!=total_tokens*36*2048*4): raise RuntimeError('capture capacity arithmetic changed')
fresh=read(pathlib.Path(config['fresh_dev_acceptance']['path'])); accepted=read(pathlib.Path(config['training_acceptance']['path'])); train=read(pathlib.Path(config['training_result']['path'])); physical=read(pathlib.Path(config['training_physical_closure']['path']))
approval=read(pathlib.Path(config['proposal_review']['path'])); training_config=read(pathlib.Path(config['training_config']['path']))
if (approval.get('schema')!='fresh-map-initialization-proposal-independent-review/v1' or approval.get('verdict')!='APPROVE_BOUNDED_PROSPECTIVE_PROPOSAL' or approval.get('approved') is not True or approval.get('reviewed_by')!='/root/direct_map_init' or approval.get('payload_created') is not False or approval.get('gpu_launched') is not False or not same_content(approval.get('proposal'),config['proposal'])): raise RuntimeError('proposal review changed')
if (fresh.get('schema')!='qwen-granite-fresh-map-initialization-cohort-independent-acceptance/v1' or fresh.get('verdict')!='ACCEPT_FROZEN_OUTCOME_BLIND_DEV64' or fresh.get('approved') is not True or fresh.get('reviewed_by')!='/root/local_probe_review' or fresh.get('cases')!=64 or fresh.get('fresh_dev') is not True or fresh.get('frozen_before_screen_results') is not True or not same_content(fresh.get('cohort'),config['fresh_dev_cases'])): raise RuntimeError('fresh DEV acceptance changed')
validate_training_evidence_remote(accepted,train,physical,config)
for label,row in (('fresh acceptance',fresh),('training acceptance',accepted),('training result',train),('training physical',physical)): flags(row,label)
combined=read(run/'source/combined-manifest.json'); flags(combined,'combined manifest'); records=combined.get('records')
exact(combined,{'schema','records','case_ids_sha256','total_cases','training_cases','dev_cases','reused_cases','new_cases','new_bytes','historical_files_rehashed','new_file_hashes_computed_once','source_model','content_dtype','source_only','dev_continuation_or_target_forward_performed','recipient_forward_performed',*FLAGS},'combined manifest')
if (combined['schema']!='qwen-granite-fresh-map-initialization-source-combined-manifest/v1' or combined['case_ids_sha256']!=canonical(ordered) or combined['total_cases']!=64 or combined['training_cases']!=0 or combined['dev_cases']!=64
 or combined['reused_cases']!=0 or combined['new_cases']!=64 or combined['historical_files_rehashed']!=0 or combined['new_file_hashes_computed_once']!=64
 or combined['source_model']!=config['model'] or combined['content_dtype']!='float32' or combined['source_only'] is not True or combined['dev_continuation_or_target_forward_performed'] is not False or combined['recipient_forward_performed'] is not False
 or not isinstance(records,list) or [row.get('case_id') for row in records]!=ordered): raise RuntimeError('combined manifest changed')
new=[]
for order_index,(case_id,row) in enumerate(zip(ordered,records)):
 flags(row,'capture row'); case=indexed[case_id]
 keys={'case_id','order_index','study_split','provenance','file','stat_identity','shape','dtype','article_sha256','source_model_identity','source_artifact_manifest_sha256','source_geometry','render_check','prefix_ids_sha256','source_only_trace','prefill_proof','content_hash_computed_once_at_finalization',*FLAGS}
 if set(row)!=keys: raise RuntimeError('capture row keys changed')
 expected_render=case['render_checks']['qwen3']; trace=row.get('source_only_trace'); proof=row.get('prefill_proof'); geometry=row.get('source_geometry'); regions=None if not isinstance(geometry,dict) else geometry.get('regions')
 if (row.get('case_id')!=case_id or row.get('order_index')!=order_index or row.get('study_split')!=case['study_split'] or row.get('article_sha256')!=case['article_sha256']
  or row.get('shape')!=[36,expected_render['prefix_tokens'],2048] or row.get('dtype')!='torch.float32' or row.get('render_check')!=expected_render
  or row.get('prefix_ids_sha256')!=expected_render['prefix_ids']['sha256'] or row.get('source_model_identity')!=config['model']['identity']
  or row.get('source_artifact_manifest_sha256')!=config['model']['artifact_manifest_sha256'] or row.get('provenance')!='fresh_map_initialization_fresh_dev_source_capture'
  or row.get('content_hash_computed_once_at_finalization') is not True or not isinstance(trace,list) or len(trace)!=1 or not isinstance(proof,dict)): raise RuntimeError('capture row geometry changed')
 if (set(geometry or {})!={'schema_version','token_count','character_count','region_count','regions'} or geometry['schema_version']!='mesh-render-geometry/v1'
  or geometry['token_count']!=expected_render['prefix_tokens'] or geometry['region_count']!=1 or not isinstance(regions,list) or len(regions)!=1
  or regions[0].get('kind')!='semantic' or regions[0].get('name')!='document' or regions[0].get('char_start')!=0 or regions[0].get('char_end')!=geometry['character_count']
  or regions[0].get('added_points')!=[] or not isinstance(regions[0].get('token_pieces'),list) or len(regions[0]['token_pieces'])!=expected_render['prefix_tokens']
  or [piece.get('token') for piece in regions[0]['token_pieces']]!=list(range(expected_render['prefix_tokens']))): raise RuntimeError('source geometry changed')
 trace_row=trace[0]; trace_keys={'model_id','purpose','process_id','input_tokens','input_ids_sha256','cache_present','cache_seq_length','prefix_tokens_forwarded','generated_native_prefix','used_native_prefix','model_artifacts_sha256'}
 if (set(trace_row)!=trace_keys or trace_row['model_id']!='qwen3' or trace_row['purpose']!='source-prefix-capture' or trace_row['process_id']!=launch['pid']
  or trace_row['input_tokens']!=expected_render['prefix_tokens'] or trace_row['input_ids_sha256']!=proof.get('input_ids_sha256') or trace_row['cache_present'] is not False
  or trace_row['cache_seq_length']!=0 or trace_row['prefix_tokens_forwarded']!=expected_render['prefix_tokens'] or trace_row['generated_native_prefix'] is not True or trace_row['used_native_prefix'] is not True
  or trace_row['model_artifacts_sha256']!=config['model']['artifact_manifest_sha256'] or set(proof)!={'consumed_input_ids','input_ids_sha256','input_tokens','resulting_cache_tokens'}
  or proof['input_ids_sha256']!=canonical([proof['consumed_input_ids']]) or canonical(proof['consumed_input_ids'])!=expected_render['prefix_ids']['sha256']
  or proof['input_tokens']!=expected_render['prefix_tokens'] or proof['resulting_cache_tokens']!=expected_render['prefix_tokens']): raise RuntimeError('source-only trace changed')
 expected=run/f'source/new/{order_index:04d}.pt'; value=row.get('file')
 if (not isinstance(value,dict) or set(value)!={'path','bytes','sha256'} or value['path']!=str(expected)
  or row.get('stat_identity',{}).get('path')!=str(expected) or row.get('stat_identity',{}).get('bytes')!=value['bytes']): raise RuntimeError('new capture identity changed')
 new.append(row)
if len(new)!=64: raise RuntimeError('capture counts changed')
new_rows=lines(run/'source/new-captures.jsonl')
if new_rows!=new: raise RuntimeError('new capture journal changed')
frozen=read(run/'source/SOURCE-CAPTURES-FROZEN.json'); flags(frozen,'capture freeze')
exact(frozen,{'schema','manifest','new_manifest','new_files','new_bytes','source_only','target_model_loaded','training_performed','dev_continuation_or_target_forward_performed','recipient_forward_performed','frozen_unix',*FLAGS},'capture freeze')
if (frozen['schema']!='qwen-granite-fresh-map-initialization-source-captures-frozen/v1' or frozen['manifest']!=bind(run/'source/combined-manifest.json') or frozen['new_manifest']!=bind(run/'source/new-captures.jsonl')
 or frozen['new_files']!=64 or frozen['new_bytes']!=combined['new_bytes'] or frozen['source_only'] is not True or frozen['target_model_loaded'] is not False or frozen['training_performed'] is not False
 or frozen['dev_continuation_or_target_forward_performed'] is not False or frozen['recipient_forward_performed'] is not False or not finite(frozen['frozen_unix']) or frozen['frozen_unix']<=0): raise RuntimeError('capture freeze changed')
inventory=read(run/'tensor-inventory.json'); flags(inventory,'tensor inventory')
if (inventory['schema']!='qwen-granite-fresh-map-initialization-source-tensor-inventory/v1' or inventory['records']!=[{'case_id':row['case_id'],'file':row['file']} for row in new]
 or inventory['files']!=64 or inventory['bytes']!=sum(row['file']['bytes'] for row in new) or inventory['new_content_hashes_computed_once_at_finalization'] is not True
 or inventory['historical_content_rehashed'] is not False or inventory['bytes']!=combined['new_bytes'] or result['new_bytes']!=inventory['bytes']
 or inventory['bytes']>config['tensor_budget']['serialized_bytes_maximum'] or inventory['bytes']>config['tensor_budget']['new_bytes_maximum']): raise RuntimeError('tensor inventory changed')
before=read(run/'parameter-before.json'); after=read(run/'parameter-after.json'); manifest(before,'model before'); manifest(after,'model after')
if before!=after: raise RuntimeError('source model changed')
cleanup=read(run/'source-cleanup.json')
if set(cleanup)!={'allocated_bytes','reserved_bytes','strict_zero'} or cleanup.get('strict_zero') is not True or cleanup.get('allocated_bytes')!=0 or cleanup.get('reserved_bytes')!=0: raise RuntimeError('strict cleanup changed')
controls=read(run/'runtime-controls.json'); flags(controls,'runtime controls')
exact(controls,{'schema','seed','cuda_seeded','cublas_workspace_config','cuda_visible_devices','deterministic_algorithms','matmul_allow_tf32','cudnn_allow_tf32','allocator_limit_bytes','device_total_memory',*FLAGS},'runtime controls')
if (controls['schema']!='qwen-granite-fresh-map-initialization-source-runtime-controls/v1' or controls['seed']!=2026100222 or controls['cuda_seeded'] is not True
 or controls['cublas_workspace_config']!=':4096:8' or controls['cuda_visible_devices']!=config['cuda']['gpu_uuid'] or controls['deterministic_algorithms'] is not True
 or controls['matmul_allow_tf32'] is not False or controls['cudnn_allow_tf32'] is not False or controls['allocator_limit_bytes']!=config['cuda']['allocator_limit_bytes']
 or type(controls['device_total_memory']) is not int or controls['device_total_memory']<config['cuda']['allocator_limit_bytes']): raise RuntimeError('runtime controls changed')
cuda=config['cuda']; admission=read(run/'admission.json')
exact(admission,{'schema','gpu','host_memory','processes','own_bytes','free_disk_bytes','unix'},'admission')
owners={row['pid'] for row in admission['processes']}
if (set(admission['gpu'])!={'uuid','free_bytes','total_bytes'} or set(admission['host_memory'])!={'available_bytes','process_rss_bytes'}
 or any(type(admission['gpu'].get(key)) is not int or admission['gpu'][key]<0 for key in ('free_bytes','total_bytes')) or admission['gpu']['total_bytes']<=0 or admission['gpu']['free_bytes']>admission['gpu']['total_bytes']
 or any(type(admission['host_memory'].get(key)) is not int or admission['host_memory'][key]<0 for key in ('available_bytes','process_rss_bytes'))
 or type(admission['own_bytes']) is not int or admission['own_bytes']<0 or type(admission['free_disk_bytes']) is not int or admission['free_disk_bytes']<0
 or any(set(row)!={'pid','used_bytes'} or type(row['pid']) is not int or row['pid']<=0 or type(row['used_bytes']) is not int or row['used_bytes']<0 for row in admission['processes']) or len({row['pid'] for row in admission['processes']})!=len(admission['processes'])
 or admission['schema']!='qwen-granite-fresh-map-initialization-source-capture-admission/v1' or owners!=set()
 or admission['own_bytes']!=sum(row['used_bytes'] for row in admission['processes'] if row['pid']==launch['pid']) or admission['gpu']['uuid']!=cuda['gpu_uuid']
 or admission['gpu']['free_bytes']<cuda['minimum_free_bytes'] or admission['host_memory']['available_bytes']<cuda['minimum_host_available_bytes']
 or admission['host_memory']['process_rss_bytes']>cuda['process_rss_ceiling_bytes'] or admission['free_disk_bytes']<cuda['disk_reserve_bytes']
 or admission['gpu']['total_bytes']<cuda['allocator_limit_bytes'] or not finite(admission['unix']) or admission['unix']<runrow['started_unix'] or admission['unix']>work['completed_unix']): raise RuntimeError('admission changed')
storage=read(run/'storage-admission.json'); flags(storage,'storage admission')
exact(storage,{'schema','new_bytes_maximum','reserve_bytes','free_bytes','passed',*FLAGS},'storage admission')
if (storage['schema']!='qwen-granite-fresh-map-initialization-source-capture-storage-admission/v1' or storage['new_bytes_maximum']!=config['tensor_budget']['serialized_bytes_maximum']
 or storage['reserve_bytes']!=config['tensor_budget']['disk_reserve_bytes'] or storage['free_bytes']<storage['new_bytes_maximum']+storage['reserve_bytes'] or storage['passed'] is not True): raise RuntimeError('storage admission changed')
resources=lines(run/'resources.jsonl'); expected=['source-model-loaded',*[f'source-{value}-before-write' for value in range(1,65)],'source-captures-frozen']
if [row.get('stage') for row in resources]!=expected: raise RuntimeError('resource stages changed')
last_unix=admission['unix']
for row in resources:
 exact(row,{'stage','gpu','host_memory','processes','own_bytes','free_disk_bytes','unix','allocated_bytes','reserved_bytes','peak_allocated_bytes','peak_reserved_bytes'},'resource row')
 if (set(row['gpu'])!={'uuid','free_bytes','total_bytes'} or set(row['host_memory'])!={'available_bytes','process_rss_bytes'}
  or any(type(row['gpu'].get(key)) is not int or row['gpu'][key]<0 for key in ('free_bytes','total_bytes')) or row['gpu']['total_bytes']<=0 or row['gpu']['free_bytes']>row['gpu']['total_bytes'] or row['gpu']['total_bytes']!=admission['gpu']['total_bytes']
  or any(type(row['host_memory'].get(key)) is not int or row['host_memory'][key]<0 for key in ('available_bytes','process_rss_bytes'))
  or any(set(item)!={'pid','used_bytes'} or type(item['pid']) is not int or item['pid']<=0 or type(item['used_bytes']) is not int or item['used_bytes']<0 for item in row['processes']) or len({item['pid'] for item in row['processes']})!=len(row['processes'])
  or {item['pid'] for item in row['processes']}!={launch['pid']} or row['own_bytes']>cuda['process_ceiling_bytes'] or row['host_memory']['process_rss_bytes']>cuda['process_rss_ceiling_bytes']
  or row['host_memory']['available_bytes']<cuda['minimum_host_available_bytes'] or row['free_disk_bytes']<cuda['disk_reserve_bytes'] or row['gpu']['uuid']!=cuda['gpu_uuid']
  or any(type(row[key]) is not int or row[key]<0 for key in ('own_bytes','free_disk_bytes','allocated_bytes','reserved_bytes','peak_allocated_bytes','peak_reserved_bytes'))
  or row['allocated_bytes']>row['reserved_bytes'] or row['allocated_bytes']>row['peak_allocated_bytes'] or row['reserved_bytes']>row['peak_reserved_bytes'] or row['peak_allocated_bytes']>row['peak_reserved_bytes']
  or row['allocated_bytes']>cuda['allocator_limit_bytes'] or row['reserved_bytes']>cuda['allocator_limit_bytes'] or row['peak_allocated_bytes']>cuda['allocator_limit_bytes']
  or row['peak_reserved_bytes']>cuda['allocator_limit_bytes'] or row['own_bytes']!=sum(item['used_bytes'] for item in row['processes'] if item['pid']==launch['pid'])
  or not finite(row['unix']) or row['unix']<last_unix or row['unix']>work['completed_unix']): raise RuntimeError('resource cap changed')
 last_unix=row['unix']
timings=read(run/'source/timings.json'); flags(timings,'timings')
exact(timings,{'schema','model_load_seconds','parameter_manifest_before_seconds','capture_seconds','parameter_manifest_after_seconds','total_seconds',*FLAGS},'timings')
if timings.get('schema')!='qwen-granite-fresh-map-initialization-source-capture-timings/v1' or any(not finite(timings.get(key)) or timings[key]<=0 for key in ('model_load_seconds','capture_seconds','total_seconds')) or any(not finite(timings.get(key)) or timings[key]<0 for key in ('parameter_manifest_before_seconds','parameter_manifest_after_seconds')) or timings['total_seconds']<timings['model_load_seconds']+timings['capture_seconds']: raise RuntimeError('timings changed')
pids={launch['pid'],launch['monitor_pid']}
if len(pids)!=2 or any(pathlib.Path('/proc',str(pid)).exists() for pid in pids): raise RuntimeError('task still alive')
with pathlib.Path(config['lock']['path']).open('r') as lock:
 identity=os.fstat(lock.fileno())
 if (identity.st_dev,identity.st_ino)!=(config['lock']['device'],config['lock']['inode']): raise RuntimeError('lock changed')
 fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB); fcntl.flock(lock.fileno(),fcntl.LOCK_UN)
owner_text=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,used_gpu_memory','--format=csv,noheader,nounits'],text=True,timeout=15)
gpu_owners={int(parts[1].strip()) for line in owner_text.splitlines() if line.strip() for parts in [line.split(',')] if parts[0].strip()==cuda['gpu_uuid']}
if gpu_owners!=set(): raise RuntimeError('GPU owner closure changed')
expected_tensor_paths={pathlib.Path(row['file']['path']) for row in new}
observed_tensor_paths={path for path in parent.rglob('*.pt') if path.is_file() and not path.is_symlink()}
if len(expected_tensor_paths)!=64 or observed_tensor_paths!=expected_tensor_paths: raise RuntimeError('physical tensor inventory changed')
metadata={};metadata_bindings={}
for path in sorted(parent.rglob('*')):
 if path.is_symlink(): raise RuntimeError('symlink in output')
 if path.is_file() and path.suffix!='.pt':
  if path.suffix not in {'.json','.jsonl','.log'}: raise RuntimeError('unexpected output file')
  name=str(path.relative_to(parent)); data=raw(path); metadata[name]=base64.b64encode(data).decode(); metadata_bindings[name]=bind_raw(path,data)
expected_metadata={'dispatch.json','monitor-launch.json','monitor.log','launch.json','run.log','exit.json','run-v1/RUN.json','run-v1/admission.json','run-v1/storage-admission.json','run-v1/runtime-controls.json','run-v1/resources.jsonl','run-v1/parameter-before.json','run-v1/parameter-after.json','run-v1/source-cleanup.json','run-v1/tensor-inventory.json','run-v1/result.json','run-v1/WORK-COMPLETE.json','run-v1/source/new-captures.jsonl','run-v1/source/combined-manifest.json','run-v1/source/SOURCE-CAPTURES-FROZEN.json','run-v1/source/timings.json'}
if set(metadata)!=expected_metadata or sum(value['bytes'] for value in metadata_bindings.values())>256*1024*1024: raise RuntimeError('metadata inventory changed')
print(json.dumps({'phase':'prehash-metadata-validated'}),file=sys.stderr,flush=True)
def observe(row):
 path=pathlib.Path(row['file']['path'])
 fd=os.open(path,os.O_RDONLY|getattr(os,'O_NOFOLLOW',0)); digest=hashlib.sha256()
 try:
  before=os.fstat(fd)
  if not stat.S_ISREG(before.st_mode): raise RuntimeError('new source tensor is not regular: '+str(path))
  while True:
   chunk=os.read(fd,8<<20)
   if not chunk: break
   digest.update(chunk)
  after=os.fstat(fd)
 finally: os.close(fd)
 current=os.lstat(path); identity=lambda item:(item.st_dev,item.st_ino,item.st_size,item.st_mtime_ns)
 if identity(before)!=identity(after) or identity(after)!=identity(current): raise RuntimeError('new source tensor changed during hash: '+str(path))
 observed_stat={'path':str(path),'bytes':after.st_size,'device':after.st_dev,'inode':after.st_ino,'mtime_ns':after.st_mtime_ns}
 observed_stat_with_mode={**observed_stat,'mode':after.st_mode}
 if observed_stat!=row['stat_identity']: raise RuntimeError('new source tensor stat changed: '+str(path))
 value={'path':str(path),'bytes':after.st_size,'sha256':digest.hexdigest()}
 if value!=row['file']: raise RuntimeError('new source tensor changed: '+str(path))
 return value,observed_stat_with_mode
executor=ThreadPoolExecutor(max_workers=4)
try:
 new_bindings=[];new_stat_identities=[]
 for value,observed_stat in executor.map(observe,new):
  new_bindings.append(value);new_stat_identities.append(observed_stat)
  if len(new_bindings)%64==0 or len(new_bindings)==64:
   print(json.dumps({'phase':'new-tensor-hash-progress','verified_files':len(new_bindings),'total_files':64}),file=sys.stderr,flush=True)
except BaseException:
 executor.shutdown(wait=False,cancel_futures=True)
 raise
else:
 executor.shutdown(wait=True,cancel_futures=True)
if sum(value['bytes'] for value in new_bindings)!=inventory['bytes']: raise RuntimeError('new tensor total changed')
print(json.dumps({'phase':'new-tensor-hashes-complete','files':64}),file=sys.stderr,flush=True)
receipt={'schema':'qwen-granite-fresh-map-initialization-source-capture-physical-closure/v1','verdict':'PASS_FRESH_MAP_INITIALIZATION_SOURCE_CAPTURE_PHYSICAL_CLOSURE','unix':time.time(),'config':bind(config_path),'result':bind(run/'result.json'),'work':bind(run/'WORK-COMPLETE.json'),'exit':bind(parent/'exit.json'),'installed':installed,'prehash_metadata_validated':True,'new_tensor_files_rehashed':64,'new_tensor_bytes_rehashed':inventory['bytes'],'new_tensor_bindings':new_bindings,'new_tensor_stat_identities':new_stat_identities,'training_evidence_bound':True,'training_endpoint_files_statted':2,'training_endpoint_files_hashed':0,'training_endpoint_stat_identities':physical['endpoint_stat_identities'],'historical_files_rehashed':0,'task_pids_absent':sorted(pids),'original_lock_released':True,'external_owner_baseline':cuda['external_owner_baseline'],'strict_zero_cleanup':True,'contains_tensors':False,'files':metadata_bindings,**FLAGS}
for key,(data,expected) in snapshots.items():
 current=os.lstat(key); observed=(current.st_dev,current.st_ino,current.st_size,current.st_mtime_ns)
 if observed!=expected or not stat.S_ISREG(current.st_mode): raise RuntimeError('remote metadata replaced before response: '+key)
signal.alarm(0)
print(json.dumps({'files':metadata,'closure':receipt},sort_keys=True))
"""


Identity = tuple[int, int, int, int]


def read_regular_with_identity(path: Path) -> tuple[bytes, Identity]:
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        before = os.fstat(descriptor)
        chunks = []
        while True:
            chunk = os.read(descriptor, 8 << 20)
            if not chunk:
                break
            chunks.append(chunk)
        after = os.fstat(descriptor)
    finally:
        os.close(descriptor)
    current = path.lstat()

    def identity(value: os.stat_result) -> tuple[int, int, int, int]:
        return value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns

    raw = b"".join(chunks)
    if (
        not stat.S_ISREG(before.st_mode)
        or identity(before) != identity(after)
        or identity(after) != identity(current)
        or len(raw) != after.st_size
    ):
        raise ValueError("local metadata changed during read")
    return raw, identity(after)


def read_regular(path: Path) -> bytes:
    return read_regular_with_identity(path)[0]


def revalidate_identity(path: Path, expected: Identity) -> None:
    current = path.lstat()
    observed = (
        current.st_dev,
        current.st_ino,
        current.st_size,
        current.st_mtime_ns,
    )
    if stat.S_ISLNK(current.st_mode) or observed != expected:
        raise ValueError(f"reviewed input changed before collection: {path.name}")


def validate_claim(
    raw: bytes, *, collector_sha256: str, config_sha256: str
) -> dict[str, Any]:
    value = json.loads(raw)
    if (
        not isinstance(value, Mapping)
        or set(value)
        != {
            "schema",
            "pid",
            "started_unix",
            "collector_sha256",
            "config_sha256",
            *FLAGS,
        }
        or value.get("schema")
        != "qwen-granite-fresh-map-initialization-source-capture-collector-claim/v1"
        or type(value.get("pid")) is not int
        or value["pid"] <= 0
        or not isinstance(value.get("started_unix"), (int, float))
        or isinstance(value["started_unix"], bool)
        or not math.isfinite(value["started_unix"])
        or value["started_unix"] <= 0
        or value.get("collector_sha256") != collector_sha256
        or value.get("config_sha256") != config_sha256
        or any(value.get(key) is not expected for key, expected in FLAGS.items())
    ):
        raise ValueError("capture collector claim changed")
    return dict(value)


def validate_upload_manifest(raw: bytes) -> dict[str, str]:
    value = json.loads(raw)
    if (
        not isinstance(value, Mapping)
        or set(value) != {"schema", "remote_directory", "contains_tensors", "files"}
        or value.get("schema") != "selected-layer-upload/v1"
        or value.get("remote_directory") != str(REMOTE / "code-v1")
        or value.get("contains_tensors") is not False
        or not isinstance(value.get("files"), Mapping)
    ):
        raise ValueError("upload manifest contract changed")
    installed: dict[str, str] = {}
    for name, record in value["files"].items():
        if (
            not isinstance(name, str)
            or "/" in name
            or not isinstance(record, Mapping)
            or set(record) != {"path", "bytes", "sha256"}
            or record.get("path") != str(REMOTE / "code-v1" / name)
            or type(record.get("bytes")) is not int
            or record["bytes"] < 0
            or not isinstance(record.get("sha256"), str)
            or len(record["sha256"]) != 64
        ):
            raise ValueError("upload manifest file changed")
        installed[name] = record["sha256"]
    if set(installed) != EXPECTED_INSTALLED:
        raise ValueError("upload manifest installed inventory changed")
    return installed


def snapshot_local_stage(
    installed: Mapping[str, str],
) -> tuple[dict[Path, Identity], dict[str, bytes]]:
    stage = ROOT / "upload-v1"
    snapshots: dict[Path, Identity] = {}
    payloads: dict[str, bytes] = {}
    if not stage.is_dir() or stage.is_symlink():
        raise ValueError("local upload stage changed")
    observed = {path.name for path in stage.iterdir() if path.is_file()}
    if observed != set(installed):
        raise ValueError("local upload inventory changed")
    for name, expected_sha in installed.items():
        path = stage / name
        raw, identity = read_regular_with_identity(path)
        if hashlib.sha256(raw).hexdigest() != expected_sha:
            raise ValueError(f"local upload member changed: {name}")
        snapshots[path] = identity
        payloads[name] = raw
    return snapshots, payloads


def revalidate_identities(snapshots: Mapping[Path, Identity]) -> None:
    for path, identity in snapshots.items():
        revalidate_identity(path, identity)


def validate_staged_config(
    config: Mapping[str, Any], payloads: Mapping[str, bytes]
) -> tuple[list[Mapping[str, Any]], Mapping[str, Any]]:
    top = {
        "schema",
        "worker_id",
        "seed",
        "helpers",
        "code",
        "manifest",
        "proposal",
        "proposal_review",
        "training_config",
        "fresh_dev_cases",
        "fresh_dev_acceptance",
        "training_acceptance",
        "training_result",
        "training_physical_closure",
        "model",
        "capture",
        "tensor_budget",
        "cuda",
        "lock",
        "output_root",
        "timeout_seconds",
        "inner_timeout_seconds",
        "flags",
    }
    if (
        set(config) != top
        or config.get("schema")
        != "qwen-granite-fresh-map-initialization-source-capture-config/v1"
        or config.get("worker_id") != "gh200"
        or config.get("seed") != 2026100222
        or config.get("timeout_seconds") != 900
        or config.get("inner_timeout_seconds") != 780
        or config.get("output_root") != str(ATTEMPT)
        or config.get("flags") != FLAGS
        or config.get("model")
        != {
            "alias": "qwen3",
            "identity": "Qwen/Qwen3-4B-Instruct-2507@cdbee75f17c01a7cc42f958dc650907174af0554",
            "artifact_manifest_sha256": "52d0a66a307d90bb89140cf33f967debafade77164c925e0b3bf69ddc8f9d553",
            "load_dtype": "float16",
            "execution_dtype": "float32",
        }
        or config.get("lock")
        != {
            "path": "/home/ubuntu/model-mesh-20260926/.counterfactual-cuda-fp32.lock",
            "device": 64769,
            "inode": 19190451,
        }
    ):
        raise ValueError("trusted staged config changed")
    validate_cuda_contract(config["cuda"])
    expected_capture = {
        "total_cases": 64,
        "training_cases": 0,
        "dev_cases": 64,
        "reused_cases": 0,
        "new_cases": 64,
        "content_dtype": "float32",
        "source_only": True,
        "scored_tokens": 64,
        "total_source_tokens": 26117,
        "total_raw_bytes": 7702216704,
        "new_source_tokens": 26117,
        "new_raw_bytes": 7702216704,
        "dev_prefix_preprocessing_allowed": True,
        "dev_continuation_or_target_forward_allowed": False,
        "recipient_forward_allowed": False,
    }
    if config.get("capture") != expected_capture or config.get("tensor_budget") != {
        "new_files": 64,
        "new_bytes_maximum": 64 << 30,
        "serialized_bytes_maximum": 8606656103,
        "disk_reserve_bytes": 30 << 30,
    }:
        raise ValueError("trusted staged capture budget changed")

    def bound(key: str) -> bytes:
        record = config.get(key)
        if not isinstance(record, Mapping) or set(record) != {
            "path",
            "bytes",
            "sha256",
        }:
            raise ValueError("trusted staged binding changed: " + key)
        name = Path(str(record["path"])).name
        data = payloads.get(name)
        if (
            data is None
            or record["path"] != str(REMOTE / "code-v1" / name)
            or record["bytes"] != len(data)
            or record["sha256"] != hashlib.sha256(data).hexdigest()
        ):
            raise ValueError("trusted staged binding changed: " + key)
        return data

    for key in (
        "fresh_dev_cases",
        "fresh_dev_acceptance",
        "training_config",
        "training_acceptance",
        "training_result",
        "training_physical_closure",
        "proposal",
        "proposal_review",
    ):
        bound(key)
    for group in ("helpers", "code"):
        values = config.get(group)
        if not isinstance(values, Mapping):
            raise ValueError("trusted staged inventory changed")
        for key in values:
            record = values[key]
            name = Path(str(record.get("path"))).name
            data = payloads.get(name)
            if (
                data is None
                or record.get("path") != str(REMOTE / "code-v1" / name)
                or record.get("bytes") != len(data)
                or record.get("sha256") != hashlib.sha256(data).hexdigest()
            ):
                raise ValueError("trusted staged inventory changed")
    cases = json.loads(bound("fresh_dev_cases"))
    accepted = json.loads(bound("fresh_dev_acceptance"))
    training_acceptance = json.loads(bound("training_acceptance"))
    training_result = json.loads(bound("training_result"))
    training_physical = json.loads(bound("training_physical_closure"))
    proposal_review = json.loads(bound("proposal_review"))
    rows = cases.get("validation_cases")
    ordered = cases.get("validation_ids")
    if (
        cases.get("schema") != "qwen-granite-fresh-map-initialization-cases/v1"
        or not isinstance(rows, list)
        or not isinstance(ordered, list)
        or len(rows) != 64
        or ordered != [row.get("id") for row in rows]
        or len(set(ordered)) != 64
        or cases.get("validation_order_sha256")
        != "5545e6657e266b7d8da2e3a1f22017b1efb1e0c164218cb47a74552499dc8ec2"
        or cases.get("source_prefix_tokens_total") != 26117
        or accepted.get("schema")
        != "qwen-granite-fresh-map-initialization-cohort-independent-acceptance/v1"
        or accepted.get("verdict") != "ACCEPT_FROZEN_OUTCOME_BLIND_DEV64"
        or accepted.get("approved") is not True
        or accepted.get("reviewed_by") != "/root/local_probe_review"
        or accepted.get("cases") != 64
        or accepted.get("fresh_dev") is not True
        or accepted.get("frozen_before_screen_results") is not True
        or not same_content_binding(
            accepted.get("cohort", {}), config["fresh_dev_cases"]
        )
        or any(accepted.get(key) is not value for key, value in FLAGS.items())
    ):
        raise ValueError("trusted fresh DEV cohort changed")
    if (
        proposal_review.get("schema")
        != "fresh-map-initialization-proposal-independent-review/v1"
        or proposal_review.get("verdict") != "APPROVE_BOUNDED_PROSPECTIVE_PROPOSAL"
        or proposal_review.get("approved") is not True
        or proposal_review.get("reviewed_by") != "/root/direct_map_init"
        or proposal_review.get("payload_created") is not False
        or proposal_review.get("gpu_launched") is not False
        or not same_content_binding(
            proposal_review.get("proposal", {}), config["proposal"]
        )
    ):
        raise ValueError("trusted proposal review changed")
    validate_training_evidence_local(
        training_acceptance, training_result, training_physical, config
    )
    return rows, accepted


def replay_remote_resource_validation(
    resources: Sequence[Mapping[str, Any]],
    admission: Mapping[str, Any],
    launch: Mapping[str, Any],
    work: Mapping[str, Any],
    cuda: Mapping[str, Any],
) -> None:
    """Replay the exact deployed resource checks over cached, decoded metadata.

    Only the reviewed constant supplies executable code; response bytes supply
    ordinary data. Selecting the same block prevents recovery from accepting a
    resource row that the deployed collector rejects.
    """
    start_marker = "resources=lines(run/'resources.jsonl'); "
    end_marker = "timings=read(run/'source/timings.json'); "
    if REMOTE_CHECK.count(start_marker) != 1 or REMOTE_CHECK.count(end_marker) != 1:
        raise ValueError("reviewed resource validation boundary changed")
    start = REMOTE_CHECK.index(start_marker) + len(start_marker)
    stop = REMOTE_CHECK.index(end_marker, start)

    def exact(value: Mapping[str, Any], keys: set[str], label: str) -> None:
        if set(value) != set(keys):
            raise ValueError(label + " keys changed")

    def finite(value: Any) -> bool:
        return (
            not isinstance(value, bool)
            and isinstance(value, (int, float))
            and math.isfinite(value)
        )

    namespace = {
        "resources": resources,
        "admission": admission,
        "launch": launch,
        "work": work,
        "cuda": cuda,
        "exact": exact,
        "finite": finite,
    }
    try:
        exec(
            compile(REMOTE_CHECK[start:stop], "<reviewed-resource-validation>", "exec"),
            namespace,
        )
    except (RuntimeError, ValueError, TypeError, KeyError, AttributeError) as error:
        raise ValueError("transported resource row changed: " + str(error)) from error


def decode_response(
    raw: bytes,
    installed: Mapping[str, str],
    config_raw: bytes | None = None,
    staged_payloads: Mapping[str, bytes] | None = None,
) -> tuple[dict[str, bytes], dict[str, Any]]:
    payload = json.loads(raw)
    if not isinstance(payload, Mapping) or set(payload) != {"files", "closure"}:
        raise ValueError("remote response contract changed")
    closure = payload["closure"]
    expected_closure = {
        "schema",
        "verdict",
        "unix",
        "config",
        "result",
        "work",
        "exit",
        "installed",
        "prehash_metadata_validated",
        "new_tensor_files_rehashed",
        "new_tensor_bytes_rehashed",
        "new_tensor_bindings",
        "new_tensor_stat_identities",
        "training_evidence_bound",
        "training_endpoint_files_statted",
        "training_endpoint_files_hashed",
        "training_endpoint_stat_identities",
        "historical_files_rehashed",
        "task_pids_absent",
        "original_lock_released",
        "external_owner_baseline",
        "strict_zero_cleanup",
        "contains_tensors",
        "files",
        *FLAGS,
    }
    if (
        not isinstance(closure, Mapping)
        or set(closure) != expected_closure
        or closure.get("schema")
        != "qwen-granite-fresh-map-initialization-source-capture-physical-closure/v1"
        or closure.get("verdict")
        != "PASS_FRESH_MAP_INITIALIZATION_SOURCE_CAPTURE_PHYSICAL_CLOSURE"
        or not isinstance(closure.get("unix"), (int, float))
        or isinstance(closure["unix"], bool)
        or not math.isfinite(closure["unix"])
        or closure["unix"] <= 0
        or closure.get("prehash_metadata_validated") is not True
        or closure.get("new_tensor_files_rehashed") != 64
        or type(closure.get("new_tensor_bytes_rehashed")) is not int
        or closure["new_tensor_bytes_rehashed"] <= 0
        or not isinstance(closure.get("new_tensor_bindings"), list)
        or len(closure["new_tensor_bindings"]) != 64
        or not isinstance(closure.get("new_tensor_stat_identities"), list)
        or len(closure["new_tensor_stat_identities"]) != 64
        or closure.get("training_evidence_bound") is not True
        or closure.get("training_endpoint_files_statted") != 2
        or closure.get("training_endpoint_files_hashed") != 0
        or not isinstance(closure.get("training_endpoint_stat_identities"), list)
        or len(closure["training_endpoint_stat_identities"]) != 2
        or closure.get("historical_files_rehashed") != 0
        or closure.get("original_lock_released") is not True
        or closure.get("external_owner_baseline") != []
        or closure.get("strict_zero_cleanup") is not True
        or closure.get("contains_tensors") is not False
        or closure.get("installed") != dict(installed)
        or any(closure.get(key) is not value for key, value in FLAGS.items())
        or not isinstance(closure.get("task_pids_absent"), list)
        or len(closure["task_pids_absent"]) != 2
        or any(type(pid) is not int or pid <= 0 for pid in closure["task_pids_absent"])
        or len(set(closure["task_pids_absent"])) != 2
        or set(payload["files"]) != EXPECTED_METADATA
        or set(closure.get("files", {})) != EXPECTED_METADATA
    ):
        raise ValueError("remote physical closure changed")
    tensor_bindings = closure["new_tensor_bindings"]
    tensor_stats = closure["new_tensor_stat_identities"]
    if (
        any(
            not isinstance(record, Mapping)
            or set(record) != {"path", "bytes", "device", "inode", "mtime_ns", "mode"}
            or not isinstance(record["path"], str)
            or any(
                type(record[key]) is not int
                for key in ("bytes", "device", "inode", "mtime_ns", "mode")
            )
            or record["bytes"] <= 0
            or not stat.S_ISREG(record["mode"])
            for record in tensor_stats
        )
        or [record["path"] for record in tensor_stats]
        != [record["path"] for record in tensor_bindings]
        or [record["bytes"] for record in tensor_stats]
        != [record["bytes"] for record in tensor_bindings]
    ):
        raise ValueError("remote tensor stat closure changed")
    if (
        any(
            not isinstance(record, Mapping)
            or set(record) != {"path", "bytes", "sha256"}
            or not isinstance(record["path"], str)
            or type(record["bytes"]) is not int
            or record["bytes"] <= 0
            or not isinstance(record["sha256"], str)
            or len(record["sha256"]) != 64
            for record in tensor_bindings
        )
        or len({record["path"] for record in tensor_bindings}) != 64
        or sum(record["bytes"] for record in tensor_bindings)
        != closure["new_tensor_bytes_rehashed"]
    ):
        raise ValueError("remote tensor closure changed")
    for binding_name in ("config", "result", "work", "exit"):
        record = closure[binding_name]
        if (
            not isinstance(record, Mapping)
            or set(record) != {"path", "bytes", "sha256"}
            or type(record["bytes"]) is not int
            or record["bytes"] < 0
            or not isinstance(record["sha256"], str)
            or len(record["sha256"]) != 64
        ):
            raise ValueError("remote closure binding changed")
    decoded: dict[str, bytes] = {}
    for name, encoded in payload["files"].items():
        if not isinstance(encoded, str):
            raise ValueError("wire file changed")
        data = base64.b64decode(encoded, validate=True)
        expected = closure["files"][name]
        if (
            not isinstance(expected, Mapping)
            or set(expected) != {"path", "bytes", "sha256"}
            or expected.get("path") != str(ATTEMPT / name)
            or len(data) != expected["bytes"]
            or hashlib.sha256(data).hexdigest() != expected["sha256"]
        ):
            raise ValueError("wire file binding changed")
        decoded[name] = data
    crosslinks = {
        "result": "run-v1/result.json",
        "work": "run-v1/WORK-COMPLETE.json",
        "exit": "exit.json",
    }
    for key, name in crosslinks.items():
        if (
            closure[key]["path"] != str(ATTEMPT / name)
            or closure[key]["bytes"] != len(decoded[name])
            or closure[key]["sha256"] != hashlib.sha256(decoded[name]).hexdigest()
        ):
            raise ValueError("remote closure detached from transported metadata")
    rows = {
        name: json.loads(decoded[name])
        for name in (
            "dispatch.json",
            "monitor-launch.json",
            "launch.json",
            "exit.json",
            "run-v1/RUN.json",
            "run-v1/result.json",
            "run-v1/WORK-COMPLETE.json",
        )
    }
    dispatch, monitor, launch, end, run, result, work = (
        rows[name]
        for name in (
            "dispatch.json",
            "monitor-launch.json",
            "launch.json",
            "exit.json",
            "run-v1/RUN.json",
            "run-v1/result.json",
            "run-v1/WORK-COMPLETE.json",
        )
    )
    combined = json.loads(decoded["run-v1/source/combined-manifest.json"])
    inventory = json.loads(decoded["run-v1/tensor-inventory.json"])
    combined_records = combined.get("records")
    inventory_records = inventory.get("records")
    exact_tensor_bindings = (
        [record.get("file") for record in combined_records]
        if isinstance(combined_records, list)
        else None
    )
    pids = [launch.get("pid"), launch.get("monitor_pid")]
    times = [
        dispatch.get("unix"),
        monitor.get("unix"),
        launch.get("started_unix"),
        run.get("started_unix"),
        work.get("completed_unix"),
        end.get("finished_unix"),
    ]
    config_sha = closure["config"]["sha256"]
    if (
        any(type(pid) is not int or pid <= 0 for pid in pids)
        or len(set(pids)) != 2
        or closure["task_pids_absent"] != sorted(pids)
        or dispatch.get("monitor_pid") != pids[1]
        or monitor.get("monitor_pid") != pids[1]
        or dispatch.get("schema")
        != "qwen-granite-fresh-map-initialization-source-capture-dispatch/v1"
        or monitor.get("schema")
        != "qwen-granite-fresh-map-initialization-source-capture-monitor-launch/v1"
        or dispatch.get("output") != str(RUN)
        or monitor.get("output") != str(RUN)
        or monitor.get("arguments")
        != [
            "/home/ubuntu/model-mesh-20260926/runtime/bin/python",
            str(REMOTE / "code-v1/launch_capture.py"),
            "--config",
            str(REMOTE / "code-v1/protocol-gh200-v1.json"),
            "--config-sha256",
            config_sha,
            "--monitor",
        ]
        or run.get("pid") != pids[0]
        or work.get("pid") != pids[0]
        or end.get("pid") != pids[0]
        or any(
            row.get("config_sha256") != config_sha
            for row in (dispatch, monitor, launch, run, result, work, end)
        )
        or closure["config"].get("path")
        != str(REMOTE / "code-v1" / "protocol-gh200-v1.json")
        or closure["config"].get("sha256") != installed.get("protocol-gh200-v1.json")
        or any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value <= 0
            for value in times
        )
        or times != sorted(times)
        or dispatch.get("unix") != monitor.get("unix")
        or launch.get("timeout_seconds") != 900
        or launch.get("cublas_workspace_config") != ":4096:8"
        or any(end.get(key) != value for key, value in launch.items())
        or end.get("returncode") != 0
        or end.get("timed_out") is not False
        or end.get("signals_received") != []
        or end.get("signals_sent") != []
        or end.get("child_reaped") is not True
        or result.get("schema")
        != "qwen-granite-fresh-map-initialization-source-capture-result/v1"
        or [
            result.get(key)
            for key in (
                "total_cases",
                "training_cases",
                "dev_cases",
                "reused_cases",
                "new_cases",
            )
        ]
        != [64, 0, 64, 0, 64]
        or result.get("source_only") is not True
        or result.get("training_performed") is not False
        or result.get("target_model_loaded") is not False
        or result.get("strict_zero") is not True
        or not isinstance(combined_records, list)
        or len(combined_records) != 64
        or [record.get("order_index") for record in combined_records] != list(range(64))
        or exact_tensor_bindings != closure["new_tensor_bindings"]
        or any(
            binding.get("path") != str(RUN / f"source/new/{index:04d}.pt")
            for index, binding in enumerate(exact_tensor_bindings or [])
        )
        or inventory_records
        != [
            {"case_id": record.get("case_id"), "file": record.get("file")}
            for record in combined_records
        ]
        or inventory.get("files") != 64
        or inventory.get("bytes") != closure["new_tensor_bytes_rehashed"]
        or inventory.get("bytes") != combined.get("new_bytes")
        or inventory.get("bytes") != result.get("new_bytes")
        or work.get("result", {}).get("bytes") != len(decoded["run-v1/result.json"])
        or work.get("result", {}).get("sha256")
        != hashlib.sha256(decoded["run-v1/result.json"]).hexdigest()
        or any(
            row.get(key) is not expected
            for row in rows.values()
            for key, expected in FLAGS.items()
        )
    ):
        raise ValueError("transported execution closure changed")
    controls = json.loads(decoded["run-v1/runtime-controls.json"])
    admission = json.loads(decoded["run-v1/admission.json"])
    storage = json.loads(decoded["run-v1/storage-admission.json"])
    timings = json.loads(decoded["run-v1/source/timings.json"])
    frozen = json.loads(decoded["run-v1/source/SOURCE-CAPTURES-FROZEN.json"])
    cleanup = json.loads(decoded["run-v1/source-cleanup.json"])
    before = json.loads(decoded["run-v1/parameter-before.json"])
    after = json.loads(decoded["run-v1/parameter-after.json"])
    resource_rows = [
        json.loads(line)
        for line in decoded["run-v1/resources.jsonl"].splitlines()
        if line.strip()
    ]
    new_rows = [
        json.loads(line)
        for line in decoded["run-v1/source/new-captures.jsonl"].splitlines()
        if line.strip()
    ]
    config = json.loads(config_raw) if config_raw is not None else None
    trusted_cases: list[Mapping[str, Any]] | None = None
    if config is not None:
        if staged_payloads is None:
            raise ValueError("trusted staged payloads are required")
        trusted_cases, _ = validate_staged_config(config, staged_payloads)
        training_physical = json.loads(
            staged_payloads["training-physical-closure-v1.json"]
        )
        if closure["training_endpoint_stat_identities"] != training_physical.get(
            "endpoint_stat_identities"
        ):
            raise ValueError("remote training endpoint stat receipt changed")
        endpoint_paths = {
            row["path"] for row in closure["training_endpoint_stat_identities"]
        }
        if endpoint_paths & {row["path"] for row in tensor_bindings}:
            raise ValueError("training endpoint entered capture hash domain")
    cuda = CUDA_CONTRACT if config is None else config.get("cuda")
    if not isinstance(cuda, Mapping):
        raise ValueError("transported CUDA contract changed")
    validate_cuda_contract(cuda)
    expected_stages = [
        "source-model-loaded",
        *[f"source-{index}-before-write" for index in range(1, 65)],
        "source-captures-frozen",
    ]
    previous_unix = admission.get("unix")
    host = admission.get("host_memory")
    admission_processes = admission.get("processes")
    if (
        controls.get("schema")
        != "qwen-granite-fresh-map-initialization-source-runtime-controls/v1"
        or controls.get("seed") != 2026100222
        or controls.get("cuda_seeded") is not True
        or controls.get("cublas_workspace_config") != ":4096:8"
        or controls.get("cuda_visible_devices") != cuda["gpu_uuid"]
        or controls.get("deterministic_algorithms") is not True
        or controls.get("matmul_allow_tf32") is not False
        or controls.get("cudnn_allow_tf32") is not False
        or controls.get("allocator_limit_bytes") != cuda["allocator_limit_bytes"]
        or type(controls.get("device_total_memory")) is not int
        or controls["device_total_memory"] < cuda["allocator_limit_bytes"]
        or admission.get("schema")
        != "qwen-granite-fresh-map-initialization-source-capture-admission/v1"
        or not isinstance(admission.get("gpu"), Mapping)
        or admission["gpu"].get("uuid") != cuda["gpu_uuid"]
        or type(admission["gpu"].get("total_bytes")) is not int
        or admission["gpu"]["total_bytes"] < cuda["allocator_limit_bytes"]
        or type(admission["gpu"].get("free_bytes")) is not int
        or not 0 <= admission["gpu"]["free_bytes"] <= admission["gpu"]["total_bytes"]
        or admission["gpu"]["free_bytes"] < cuda["minimum_free_bytes"]
        or not isinstance(host, Mapping)
        or set(host) != {"available_bytes", "process_rss_bytes"}
        or type(host.get("available_bytes")) is not int
        or host["available_bytes"] < cuda["minimum_host_available_bytes"]
        or type(host.get("process_rss_bytes")) is not int
        or not 0 <= host["process_rss_bytes"] <= cuda["process_rss_ceiling_bytes"]
        or admission_processes != []
        or admission.get("own_bytes") != 0
        or type(admission.get("free_disk_bytes")) is not int
        or admission["free_disk_bytes"] < cuda["disk_reserve_bytes"]
        or storage.get("schema")
        != "qwen-granite-fresh-map-initialization-source-capture-storage-admission/v1"
        or storage.get("passed") is not True
        or storage.get("reserve_bytes") != cuda["disk_reserve_bytes"]
        or type(storage.get("new_bytes_maximum")) is not int
        or type(storage.get("free_bytes")) is not int
        or storage["free_bytes"]
        < storage["new_bytes_maximum"] + storage["reserve_bytes"]
        or not isinstance(previous_unix, (int, float))
        or isinstance(previous_unix, bool)
        or not math.isfinite(previous_unix)
        or [row.get("stage") for row in resource_rows] != expected_stages
    ):
        raise ValueError("transported resource admission changed")
    replay_remote_resource_validation(resource_rows, admission, launch, work, cuda)
    if (
        timings.get("schema")
        != "qwen-granite-fresh-map-initialization-source-capture-timings/v1"
        or any(
            not isinstance(timings.get(key), (int, float))
            or isinstance(timings[key], bool)
            or not math.isfinite(timings[key])
            or timings[key] <= 0
            for key in ("model_load_seconds", "capture_seconds", "total_seconds")
        )
        or timings["total_seconds"]
        < timings["model_load_seconds"] + timings["capture_seconds"]
        or cleanup != {"allocated_bytes": 0, "reserved_bytes": 0, "strict_zero": True}
        or before != after
        or new_rows != combined_records
        or frozen.get("schema")
        != "qwen-granite-fresh-map-initialization-source-captures-frozen/v1"
        or frozen.get("new_files") != 64
        or frozen.get("new_bytes") != closure["new_tensor_bytes_rehashed"]
        or frozen.get("source_only") is not True
        or frozen.get("target_model_loaded") is not False
        or frozen.get("training_performed") is not False
        or frozen.get("dev_continuation_or_target_forward_performed") is not False
        or frozen.get("recipient_forward_performed") is not False
        or combined.get("historical_files_rehashed") != 0
        or combined.get("new_file_hashes_computed_once") != 64
        or combined.get("source_only") is not True
        or any(
            record.get("provenance")
            != "fresh_map_initialization_fresh_dev_source_capture"
            for record in combined_records
        )
        or any(
            value.get(key) is not expected
            for value in (controls, storage, timings, frozen, combined)
            for key, expected in FLAGS.items()
        )
    ):
        raise ValueError("transported source-only evidence changed")
    for record in combined_records:
        trace = record.get("source_only_trace")
        proof = record.get("prefill_proof")
        shape = record.get("shape")
        if (
            not isinstance(shape, list)
            or len(shape) != 3
            or shape[0] != 36
            or shape[2] != 2048
            or type(shape[1]) is not int
            or shape[1] <= 0
            or record.get("dtype") != "torch.float32"
            or record.get("source_model_identity")
            != "Qwen/Qwen3-4B-Instruct-2507@cdbee75f17c01a7cc42f958dc650907174af0554"
            or record.get("source_artifact_manifest_sha256")
            != "52d0a66a307d90bb89140cf33f967debafade77164c925e0b3bf69ddc8f9d553"
            or not isinstance(trace, list)
            or len(trace) != 1
            or not isinstance(proof, Mapping)
        ):
            raise ValueError("transported source-only trace changed")
        trace_row = trace[0]
        consumed = proof.get("consumed_input_ids")
        if (
            not isinstance(trace_row, Mapping)
            or trace_row.get("model_id") != "qwen3"
            or trace_row.get("purpose") != "source-prefix-capture"
            or trace_row.get("process_id") != launch["pid"]
            or trace_row.get("input_tokens") != shape[1]
            or trace_row.get("cache_present") is not False
            or trace_row.get("cache_seq_length") != 0
            or trace_row.get("prefix_tokens_forwarded") != shape[1]
            or trace_row.get("generated_native_prefix") is not True
            or trace_row.get("used_native_prefix") is not True
            or trace_row.get("model_artifacts_sha256")
            != record["source_artifact_manifest_sha256"]
            or not isinstance(consumed, list)
            or len(consumed) != shape[1]
            or proof.get("input_tokens") != shape[1]
            or proof.get("resulting_cache_tokens") != shape[1]
            or proof.get("input_ids_sha256") != canonical([consumed])
            or trace_row.get("input_ids_sha256") != proof["input_ids_sha256"]
            or record.get("prefix_ids_sha256") != canonical(consumed)
        ):
            raise ValueError("transported source-only trace changed")
    if trusted_cases is not None:
        for record, case in zip(combined_records, trusted_cases, strict=True):
            expected_render = case.get("render_checks", {}).get("qwen3")
            if (
                record.get("case_id") != case.get("id")
                or record.get("study_split") != case.get("study_split")
                or record.get("article_sha256") != case.get("article_sha256")
                or record.get("render_check") != expected_render
                or not isinstance(expected_render, Mapping)
                or record.get("shape")
                != [36, expected_render.get("prefix_tokens"), 2048]
                or record.get("prefix_ids_sha256")
                != expected_render.get("prefix_ids", {}).get("sha256")
            ):
                raise ValueError("transported capture detached from trusted cohort")
    validate_parameter_manifest(before)
    validate_parameter_manifest(after)
    manifest_binding = {
        "path": str(RUN / "source/combined-manifest.json"),
        "bytes": len(decoded["run-v1/source/combined-manifest.json"]),
        "sha256": hashlib.sha256(
            decoded["run-v1/source/combined-manifest.json"]
        ).hexdigest(),
    }
    journal_binding = {
        "path": str(RUN / "source/new-captures.jsonl"),
        "bytes": len(decoded["run-v1/source/new-captures.jsonl"]),
        "sha256": hashlib.sha256(
            decoded["run-v1/source/new-captures.jsonl"]
        ).hexdigest(),
    }
    if (
        frozen.get("manifest") != manifest_binding
        or frozen.get("new_manifest") != journal_binding
    ):
        raise ValueError("transported source manifest binding changed")
    result_bindings = {
        "admission": "run-v1/admission.json",
        "storage_admission": "run-v1/storage-admission.json",
        "runtime_controls": "run-v1/runtime-controls.json",
        "parameter_before": "run-v1/parameter-before.json",
        "parameter_after": "run-v1/parameter-after.json",
        "resources": "run-v1/resources.jsonl",
        "timings": "run-v1/source/timings.json",
        "new_captures": "run-v1/source/new-captures.jsonl",
        "combined_manifest": "run-v1/source/combined-manifest.json",
        "captures_frozen": "run-v1/source/SOURCE-CAPTURES-FROZEN.json",
        "tensor_inventory": "run-v1/tensor-inventory.json",
        "cleanup": "run-v1/source-cleanup.json",
    }
    for key, name in result_bindings.items():
        expected = {
            "path": str(ATTEMPT / name),
            "bytes": len(decoded[name]),
            "sha256": hashlib.sha256(decoded[name]).hexdigest(),
        }
        if result.get(key) != expected:
            raise ValueError("transported result binding changed")
    return decoded, dict(closure)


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
    source_raw, destination_raw = os.fsencode(source), os.fsencode(destination)
    if sys.platform == "darwin":
        function = getattr(libc, "renamex_np", None)
        result = -1 if function is None else function(source_raw, destination_raw, 0x4)
    else:
        function = getattr(libc, "renameat2", None)
        result = (
            -1
            if function is None
            else function(-100, source_raw, -100, destination_raw, 1)
        )
    if result != 0:
        code = ctypes.get_errno()
        if function is None:
            raise RuntimeError("atomic no-replace unavailable")
        raise OSError(code, os.strerror(code), str(destination))


def publish(decoded: Mapping[str, bytes]) -> tuple[int, int]:
    DESTINATION.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(
        tempfile.mkdtemp(dir=DESTINATION.parent, prefix=".capture-metadata-")
    )
    published = False
    try:
        for name, data in decoded.items():
            path = staging / name
            path.parent.mkdir(parents=True, exist_ok=True)
            descriptor = os.open(
                path,
                os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0),
                0o644,
            )
            try:
                write_all(descriptor, data)
                os.fsync(descriptor)
                observed = os.fstat(descriptor)
                if observed.st_size != len(data):
                    raise RuntimeError("staged metadata short write")
            finally:
                os.close(descriptor)
            if read_regular(path) != data:
                raise RuntimeError("staged metadata changed after write")
        for directory in sorted(
            (path for path in staging.rglob("*") if path.is_dir()),
            key=lambda path: len(path.parts),
            reverse=True,
        ):
            fsync_directory(directory)
        fsync_directory(staging)
        before = staging.lstat()
        identity = (before.st_dev, before.st_ino)
        _rename_noreplace(staging, DESTINATION)
        published = True
        fsync_directory(DESTINATION.parent)
        after = DESTINATION.lstat()
        if (after.st_dev, after.st_ino) != identity:
            raise RuntimeError("published metadata replaced")
        return identity
    finally:
        if not published:
            shutil.rmtree(staging, ignore_errors=True)


def rollback(identity: tuple[int, int]) -> None:
    quarantine = DESTINATION.with_name(
        f".{DESTINATION.name}.rollback-{os.getpid()}-{time.time_ns()}"
    )
    _rename_noreplace(DESTINATION, quarantine)
    current = quarantine.lstat()
    if (current.st_dev, current.st_ino) != identity:
        _rename_noreplace(quarantine, DESTINATION)
        raise RuntimeError("refusing to remove replaced metadata tree")
    shutil.rmtree(quarantine)
    fsync_directory(DESTINATION.parent)


def finish(
    raw: bytes,
    installed: Mapping[str, str],
    *,
    config_raw: bytes | None = None,
    staged_payloads: Mapping[str, bytes] | None = None,
    collector_sha256: str | None = None,
    before_publish: Callable[[], None] | None = None,
    after_physical_link: Callable[[], None] | None = None,
) -> dict[str, Any]:
    decoded, remote = decode_response(raw, installed, config_raw, staged_payloads)
    if DESTINATION.exists() or PHYSICAL.exists():
        raise FileExistsError("canonical capture output already exists")
    closure = {
        **remote,
        "unix": time.time(),
        "collector_sha256": collector_sha256 or sha256(Path(__file__)),
    }
    # Bindings above are computed from bytes before publication, not filesystem reads.
    closure["result"] = {
        "path": str(DESTINATION / "run-v1/result.json"),
        "bytes": len(decoded["run-v1/result.json"]),
        "sha256": hashlib.sha256(decoded["run-v1/result.json"]).hexdigest(),
    }
    closure["work"] = {
        "path": str(DESTINATION / "run-v1/WORK-COMPLETE.json"),
        "bytes": len(decoded["run-v1/WORK-COMPLETE.json"]),
        "sha256": hashlib.sha256(decoded["run-v1/WORK-COMPLETE.json"]).hexdigest(),
    }
    closure["exit"] = {
        "path": str(DESTINATION / "exit.json"),
        "bytes": len(decoded["exit.json"]),
        "sha256": hashlib.sha256(decoded["exit.json"]).hexdigest(),
    }
    closure["files"] = {
        name: {
            "path": str(DESTINATION / name),
            "bytes": len(data),
            "sha256": hashlib.sha256(data).hexdigest(),
        }
        for name, data in decoded.items()
    }
    raw_closure = (json.dumps(closure, indent=2, sort_keys=True) + "\n").encode()
    descriptor, temporary_name = tempfile.mkstemp(
        dir=ROOT, prefix=".capture-closure-", suffix=".json"
    )
    temporary = Path(temporary_name)
    identity: tuple[int, int] | None = None
    try:
        write_all(descriptor, raw_closure)
        os.fsync(descriptor)
        os.close(descriptor)
        descriptor = -1
        temporary_identity = temporary.lstat()
        if before_publish is not None:
            before_publish()
        identity = publish(decoded)
        try:
            os.link(temporary, PHYSICAL)
            fsync_directory(ROOT)
            if after_physical_link is not None:
                after_physical_link()
            published_raw, published_identity = read_regular_with_identity(PHYSICAL)
            if published_raw != raw_closure or published_identity[:2] != (
                temporary_identity.st_dev,
                temporary_identity.st_ino,
            ):
                raise RuntimeError("published physical closure changed after link")
        except BaseException:
            try:
                current = PHYSICAL.lstat()
            except FileNotFoundError:
                pass
            else:
                if (current.st_dev, current.st_ino) == (
                    temporary_identity.st_dev,
                    temporary_identity.st_ino,
                ):
                    PHYSICAL.unlink()
            rollback(identity)
            raise
    finally:
        if descriptor >= 0:
            os.close(descriptor)
        temporary.unlink(missing_ok=True)
    return closure


def write_error(path: Path, error: BaseException) -> None:
    value = {
        "schema": "qwen-granite-fresh-map-initialization-source-capture-collector-error/v1",
        "error_type": type(error).__name__,
        "returncode": getattr(error, "returncode", None),
        "stdout_tail": str(getattr(error, "stdout", ""))[-65536:],
        "stderr_tail": str(getattr(error, "stderr", ""))[-65536:],
        "collector_sha256": sha256(Path(__file__)),
        **FLAGS,
    }
    raw = (json.dumps(value, indent=2, sort_keys=True) + "\n").encode()
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    try:
        write_all(descriptor, raw)
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def collect() -> dict[str, Any]:
    if any(
        path.exists() for path in (CLAIM, RAW_RESPONSE, DESTINATION, PHYSICAL, ERROR)
    ):
        raise FileExistsError("capture collection output already exists")
    collector_path = Path(__file__).resolve()
    collector_raw, collector_identity = read_regular_with_identity(collector_path)
    collector_sha = hashlib.sha256(collector_raw).hexdigest()
    manifest_path = ROOT / "upload-manifest-v1.json"
    manifest_raw, manifest_identity = read_regular_with_identity(manifest_path)
    installed = validate_upload_manifest(manifest_raw)
    stage_snapshots, staged_payloads = snapshot_local_stage(installed)
    config_raw = staged_payloads["protocol-gh200-v1.json"]
    if installed["collect_capture.py"] != collector_sha:
        raise ValueError("installed collector binding changed")
    config_sha = installed["protocol-gh200-v1.json"]
    descriptor = os.open(
        CLAIM,
        os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0),
        0o644,
    )
    try:
        claim_raw = (
            json.dumps(
                {
                    "schema": "qwen-granite-fresh-map-initialization-source-capture-collector-claim/v1",
                    "pid": os.getpid(),
                    "started_unix": time.time(),
                    "collector_sha256": collector_sha,
                    "config_sha256": config_sha,
                    **FLAGS,
                },
                sort_keys=True,
            )
            + "\n"
        ).encode()
        write_all(descriptor, claim_raw)
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
    fsync_directory(ROOT)
    claim_raw, claim_identity = read_regular_with_identity(CLAIM)
    validate_claim(claim_raw, collector_sha256=collector_sha, config_sha256=config_sha)

    def final_revalidation() -> None:
        revalidate_identity(collector_path, collector_identity)
        revalidate_identity(manifest_path, manifest_identity)
        revalidate_identity(CLAIM, claim_identity)
        revalidate_identities(stage_snapshots)

    final_revalidation()
    try:
        response = operate.transport()._remote_python(
            "gh200",
            REMOTE_CHECK,
            [str(REMOTE), json.dumps(installed)],
            timeout=900,
        )
    except BaseException as error:
        write_error(ERROR, error)
        raise RuntimeError(f"remote closure failed; see {ERROR}") from None
    response_raw = response.stdout.encode()
    descriptor = os.open(
        RAW_RESPONSE,
        os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0),
        0o644,
    )
    try:
        write_all(descriptor, response_raw)
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
    fsync_directory(ROOT)
    response_identity = read_regular_with_identity(RAW_RESPONSE)[1]

    def final_publication_revalidation() -> None:
        final_revalidation()
        revalidate_identity(RAW_RESPONSE, response_identity)

    try:
        return finish(
            response_raw,
            installed,
            config_raw=config_raw,
            staged_payloads=staged_payloads,
            collector_sha256=collector_sha,
            before_publish=final_publication_revalidation,
        )
    except BaseException as error:
        write_error(LOCAL_ERROR, error)
        raise


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--recover", action="store_true")
    args = parser.parse_args(argv)
    if args.recover:
        collector_path = Path(__file__).resolve()
        collector_raw, collector_identity = read_regular_with_identity(collector_path)
        collector_sha = hashlib.sha256(collector_raw).hexdigest()
        manifest_path = ROOT / "upload-manifest-v1.json"
        manifest_raw, manifest_identity = read_regular_with_identity(manifest_path)
        installed = validate_upload_manifest(manifest_raw)
        stage_snapshots, staged_payloads = snapshot_local_stage(installed)
        config_raw = staged_payloads["protocol-gh200-v1.json"]
        if installed["collect_capture.py"] != collector_sha:
            raise ValueError("installed collector binding changed")
        config_sha = installed["protocol-gh200-v1.json"]
        claim_raw, claim_identity = read_regular_with_identity(CLAIM)
        validate_claim(
            claim_raw, collector_sha256=collector_sha, config_sha256=config_sha
        )
        response_raw, response_identity = read_regular_with_identity(RAW_RESPONSE)

        def final_revalidation() -> None:
            revalidate_identity(collector_path, collector_identity)
            revalidate_identity(manifest_path, manifest_identity)
            revalidate_identity(CLAIM, claim_identity)
            revalidate_identity(RAW_RESPONSE, response_identity)
            revalidate_identities(stage_snapshots)

        final_revalidation()
        receipt = finish(
            response_raw,
            installed,
            config_raw=config_raw,
            staged_payloads=staged_payloads,
            collector_sha256=collector_sha,
            before_publish=final_revalidation,
        )
    else:
        receipt = collect()
    print(json.dumps({"verdict": receipt["verdict"], "files": len(receipt["files"])}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
