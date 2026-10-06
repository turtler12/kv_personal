"""Collect latent-capacity capture metadata and close all 64 new DEV tensors."""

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
from typing import Any, Mapping, Sequence


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import operate_capture as operate  # pyright: ignore[reportMissingImports]  # noqa: E402

ROOT = operate.ROOT
HOST = "192.222.58.253"
REMOTE = operate.REMOTE
ATTEMPT = REMOTE / "attempt-v1"
RUN = ATTEMPT / "run-v1"
RAW_RESPONSE = ROOT / "capture-device-total-collector-response-v1.json"
CLAIM = ROOT / "capture-device-total-collector-once.claim"
DESTINATION = ROOT / "retrieved-capture-v1"
PHYSICAL = ROOT / "capture-physical-closure-v1.json"
ERROR = ROOT / "capture-device-total-collector-error-v1.json"
LOCAL_ERROR = ROOT / "capture-device-total-collector-local-error-v1.json"
PREHASH_RESPONSE = ROOT / "capture-device-total-prehash-response-v1.json"
PREHASH_RECEIPT = ROOT / "capture-device-total-prehash-receipt-v1.json"
PREHASH_CLAIM = ROOT / "capture-device-total-prehash-once.claim"
PREHASH_ERROR = ROOT / "capture-device-total-prehash-error-v1.json"
PREHASH_REVIEW = ROOT / "capture-device-total-prehash-independent-review-v1.json"
EXPECTED_INSTALLED = {
    "PROPOSAL.md",
    "capture_phase.py",
    "code-review-v1.json",
    "feasibility-config.json",
    "feasibility-independent-acceptance-v1.json",
    "feasibility-physical-closure-v1.json",
    "feasibility-result.json",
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


def same_content_binding(left: Mapping[str, Any], right: Mapping[str, Any]) -> bool:
    """Compare relocatable file bindings by immutable content identity."""

    return (
        type(left.get("bytes")) is int
        and left.get("bytes") == right.get("bytes")
        and isinstance(left.get("sha256"), str)
        and len(left["sha256"]) == 64
        and left.get("sha256") == right.get("sha256")
    )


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
    value = path.stat()
    return {
        "path": str(path),
        "bytes": value.st_size,
        "device": value.st_dev,
        "inode": value.st_ino,
        "mtime_ns": value.st_mtime_ns,
    }


def binding(path: Path) -> dict[str, Any]:
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": sha256(path)}


def bytes_binding(raw: bytes, path: Path) -> dict[str, Any]:
    return {
        "path": str(path),
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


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
        != "qwen-granite-latent-capacity-source-combined-manifest/v1"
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
        if row.get("provenance") == "latent_capacity_fresh_dev_source_capture"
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
root=pathlib.Path(sys.argv[1]); installed=json.loads(sys.argv[2]); mode=sys.argv[3]; code=root/'code-v1'; parent=root/'attempt-v1'; run=parent/'run-v1'
if mode not in {'prehash','collect'}: raise RuntimeError('collector mode changed')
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
 return {'path':str(path),'bytes':after.st_size,'device':after.st_dev,'inode':after.st_ino,'mtime_ns':after.st_mtime_ns}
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
def validate_feasibility_evidence_remote(accepted,train,physical,config):
 if (accepted.get('schema')!='qwen-granite-latent-capacity-feasibility-independent-acceptance/v1' or accepted.get('verdict')!='ACCEPT_VALID_LATENT_CAPACITY_FEASIBILITY' or accepted.get('approved') is not True or train.get('schema')!='qwen-granite-latent-capacity-feasibility-result/v1' or physical.get('schema')!='qwen-granite-latent-capacity-feasibility-physical-closure/v1' or physical.get('verdict')!='PASS_LATENT_CAPACITY_FEASIBILITY_PHYSICAL_CLOSURE' or train.get('config_sha256')!=config['feasibility_config']['sha256'] or accepted.get('config_sha256')!=config['feasibility_config']['sha256'] or physical.get('config_sha256')!=config['feasibility_config']['sha256'] or not same_content(accepted.get('config'),config['feasibility_config']) or not same_content(accepted.get('result'),config['feasibility_result']) or not same_content(accepted.get('physical_closure'),config['feasibility_physical_closure']) or not same_content(physical.get('result'),config['feasibility_result']) or accepted.get('probes')!=4 or accepted.get('forward_backward_passes')!=8 or accepted.get('optimizer_steps')!=4 or accepted.get('strict_zero_cleanups')!=4 or [train.get(key) for key in ('probes','forward_backward_passes','optimizer_steps','endpoints_written','tensor_values_written','strict_zero_cleanups')]!=[4,8,4,0,0,4] or physical.get('prehash_metadata_validated') is not True or physical.get('probe_source_files_statted')!=2 or physical.get('checkpoint_files_statted')!=2 or physical.get('delegated_predecessor_validation_passed') is not True or physical.get('historical_tensor_files_rehashed')!=0 or physical.get('tensor_values_loaded')!=0 or physical.get('strict_zero_cleanup') is not True or not isinstance(physical.get('task_pids_absent'),list) or len(physical['task_pids_absent'])!=2 or any(type(pid) is not int or pid<=0 for pid in physical['task_pids_absent']) or len(set(physical['task_pids_absent']))!=2 or physical.get('original_lock_released') is not True or physical.get('external_owner_baseline_preserved') is not True or physical.get('contains_tensors') is not False): raise RuntimeError('feasibility acceptance changed')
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
top={'schema','worker_id','seed','helpers','code','manifest','proposal','proposal_review','feasibility_config','fresh_dev_cases','fresh_dev_acceptance','feasibility_acceptance','feasibility_result','feasibility_physical_closure','model','capture','tensor_budget','cuda','lock','output_root','timeout_seconds','inner_timeout_seconds','flags'}
if (set(config)!=top or config['schema']!='qwen-granite-latent-capacity-source-capture-config/v1' or config['worker_id']!='gh200' or config['seed']!=2026100222 or config['timeout_seconds']!=900 or config['inner_timeout_seconds']!=780 or config['flags']!=FLAGS): raise RuntimeError('config contract changed')
cuda=config['cuda']; capture=config['capture']
if (config['output_root']!=str(parent) or config['model']!={'alias':'qwen3','identity':'Qwen/Qwen3-4B-Instruct-2507@cdbee75f17c01a7cc42f958dc650907174af0554','artifact_manifest_sha256':'52d0a66a307d90bb89140cf33f967debafade77164c925e0b3bf69ddc8f9d553','load_dtype':'float16','execution_dtype':'float32'}
 or set(capture)!={'total_cases','training_cases','dev_cases','reused_cases','new_cases','content_dtype','source_only','scored_tokens','total_source_tokens','total_raw_bytes','new_source_tokens','new_raw_bytes','dev_prefix_preprocessing_allowed','dev_continuation_or_target_forward_allowed','recipient_forward_allowed'}
 or any(capture.get(key)!=value for key,value in {'total_cases':64,'training_cases':0,'dev_cases':64,'reused_cases':0,'new_cases':64,'content_dtype':'float32','source_only':True,'scored_tokens':64,'dev_prefix_preprocessing_allowed':True,'dev_continuation_or_target_forward_allowed':False,'recipient_forward_allowed':False}.items())
 or capture.get('total_source_tokens')!=capture.get('new_source_tokens') or capture.get('total_source_tokens')!=25949 or capture.get('total_raw_bytes')!=capture.get('new_raw_bytes') or capture.get('total_raw_bytes')!=7652671488
 or set(config['tensor_budget'])!={'new_files','new_bytes_maximum','serialized_bytes_maximum','disk_reserve_bytes'} or config['tensor_budget']['new_files']!=64 or config['tensor_budget']['new_bytes_maximum']!=64<<30 or config['tensor_budget']['serialized_bytes_maximum']!=8552156365 or config['tensor_budget']['disk_reserve_bytes']!=30<<30
 or config['lock']!={'path':'/home/ubuntu/model-mesh-20260926/.counterfactual-cuda-fp32.lock','device':64769,'inode':19190451}
 or cuda!={'gpu_uuid':'GPU-6921986c-762e-7cca-b03f-abc354e13109','device':'cuda:0','external_owner_baseline':[],'minimum_free_bytes':50<<30,'allocator_limit_bytes':44<<30,'process_ceiling_bytes':43<<30,'minimum_host_available_bytes':64<<30,'process_rss_ceiling_bytes':64<<30,'disk_reserve_bytes':30<<30}): raise RuntimeError('fixed capture contract changed')
for key in ('fresh_dev_cases','fresh_dev_acceptance','feasibility_acceptance','feasibility_result','feasibility_physical_closure','manifest','proposal','proposal_review','feasibility_config'): check_binding(config[key],pathlib.Path(config[key]['path']))
for group in ('helpers','code'):
 for value in config[group].values(): check_binding(value,pathlib.Path(value['path']))
dispatch=read(parent/'dispatch.json'); monitor=read(parent/'monitor-launch.json'); launch=read(parent/'launch.json'); end=read(parent/'exit.json'); runrow=read(run/'RUN.json'); work=read(run/'WORK-COMPLETE.json'); result=read(run/'result.json')
for label,row in (('dispatch',dispatch),('monitor',monitor),('launch',launch),('exit',end),('run',runrow),('work',work),('result',result)): flags(row,label)
exact(dispatch,{'schema','monitor_pid','unix','config_sha256','output',*FLAGS},'dispatch'); exact(monitor,{*dispatch,'arguments'},'monitor')
exact(launch,{'pid','monitor_pid','started_unix','timeout_seconds','config_sha256','cublas_workspace_config',*FLAGS},'launch'); exact(end,{*launch,'finished_unix','returncode','timed_out','signals_received','signals_sent','child_reaped'},'exit')
exact(runrow,{'schema','pid','started_unix','config_sha256',*FLAGS},'RUN'); exact(work,{'schema','pid','completed_unix','config_sha256','result',*FLAGS},'WORK')
if (dispatch['schema']!='qwen-granite-latent-capacity-source-capture-dispatch/v1' or monitor['schema']!='qwen-granite-latent-capacity-source-capture-monitor-launch/v1' or runrow['schema']!='qwen-granite-latent-capacity-source-capture-run/v1' or work['schema']!='qwen-granite-latent-capacity-source-capture-work-complete/v1'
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
input_keys=('fresh_dev_cases','fresh_dev_acceptance','feasibility_acceptance','feasibility_result','feasibility_physical_closure','proposal','proposal_review','feasibility_config')
result_keys={'schema','config_sha256','total_cases','training_cases','dev_cases','reused_cases','new_cases','new_bytes','runtime_seconds','source_only','source_model_loaded_then_cleaned','target_model_loaded','training_performed','dev_continuation_or_target_forward_performed','recipient_forward_performed','model_frozen',*input_keys,'admission','storage_admission','runtime_controls','parameter_before','parameter_after','resources','timings','new_captures','combined_manifest','captures_frozen','tensor_inventory','cleanup','strict_zero',*FLAGS}
exact(result,result_keys,'result')
if (result['schema']!='qwen-granite-latent-capacity-source-capture-result/v1' or result['config_sha256']!=config_sha or result['total_cases']!=64 or result['training_cases']!=0 or result['dev_cases']!=64 or result['reused_cases']!=0 or result['new_cases']!=64 or not finite(result['runtime_seconds']) or result['runtime_seconds']<=0 or result['source_only'] is not True or result['source_model_loaded_then_cleaned'] is not True or result['target_model_loaded'] is not False or result['training_performed'] is not False or result['dev_continuation_or_target_forward_performed'] is not False or result['recipient_forward_performed'] is not False or result['model_frozen'] is not True or result['strict_zero'] is not True): raise RuntimeError('result contract changed')
for key in input_keys:
 if result[key]!=config[key]: raise RuntimeError('result input binding changed: '+key)
bound={'admission':'admission.json','storage_admission':'storage-admission.json','runtime_controls':'runtime-controls.json','parameter_before':'parameter-before.json','parameter_after':'parameter-after.json','resources':'resources.jsonl','timings':'source/timings.json','new_captures':'source/new-captures.jsonl','combined_manifest':'source/combined-manifest.json','captures_frozen':'source/SOURCE-CAPTURES-FROZEN.json','tensor_inventory':'tensor-inventory.json','cleanup':'source-cleanup.json'}
for key,name in bound.items(): check_binding(result[key],run/name)
data=read(pathlib.Path(config['fresh_dev_cases']['path'])); ordered=data.get('validation_ids'); rows=data.get('validation_cases'); indexed={row.get('id'):row for row in rows or []}
if (data.get('schema')!='qwen-granite-latent-capacity-cases/v1' or not isinstance(ordered,list) or not isinstance(rows,list) or len(ordered)!=64 or len(rows)!=64 or len(set(ordered))!=64 or set(ordered)!=set(indexed) or data.get('validation_order_sha256')!='2bf09f61fd4f01396cdd93a65e6096e7d6e73ea4237b9af75dbab7b009ca3050' or data.get('validation_order_sha256')!=canonical(ordered) or data.get('source_prefix_tokens_total')!=25949 or data.get('projected_source_capture_raw_bytes')!=7652671488 or data.get('storage_projection',{}).get('source_serialized_bytes_maximum')!=8552156365 or any(row.get('study_split')!='candidate_validation' for row in rows) or len({row.get('article_sha256') for row in rows})!=64): raise RuntimeError('frozen latent-capacity DEV data changed')
for bucket in ('approximately-256','approximately-512'):
 for quartile in ('q1','q2','q3','q4'):
  if sum(row.get('prefix_bucket')==bucket and row.get('granite_prefix_quantile_stratum')==quartile for row in rows)!=8: raise RuntimeError('fresh DEV bucket/quartile balance changed')
total_tokens=sum(indexed[case]['render_checks']['qwen3']['prefix_tokens'] for case in ordered)
if (capture['total_source_tokens']!=total_tokens or capture['total_raw_bytes']!=total_tokens*36*2048*4): raise RuntimeError('capture capacity arithmetic changed')
fresh=read(pathlib.Path(config['fresh_dev_acceptance']['path'])); accepted=read(pathlib.Path(config['feasibility_acceptance']['path'])); train=read(pathlib.Path(config['feasibility_result']['path'])); physical=read(pathlib.Path(config['feasibility_physical_closure']['path']))
approval=read(pathlib.Path(config['proposal_review']['path'])); feasibility_config=read(pathlib.Path(config['feasibility_config']['path']))
if (approval.get('schema')!='qwen-granite-latent-capacity-proposal-independent-review/v1' or approval.get('verdict')!='APPROVE_PROSPECTIVE_LATENT_CAPACITY_PROPOSAL_ONLY' or approval.get('approved') is not True or not same_content(approval.get('proposal'),config['proposal']) or config['feasibility_config'].get('sha256')!='c3f6ab2cf3533d33572630d271f995247b2ce2ae56e4d3aad54f98d5ed8942b4' or feasibility_config.get('schema')!='qwen-granite-latent-capacity-feasibility-config/v1'): raise RuntimeError('proposal or feasibility config changed')
if (fresh.get('schema')!='qwen-granite-latent-capacity-cohort-independent-acceptance/v1' or fresh.get('verdict')!='ACCEPT_FROZEN_LATENT_CAPACITY_DEV64_COHORT' or fresh.get('approved') is not True or fresh.get('unique_cases')!=64 or fresh.get('unique_articles')!=64 or fresh.get('wrong_source_donors_verified')!=64 or fresh.get('order_sha256')!=data['validation_order_sha256'] or fresh.get('source_prefix_tokens_total')!=25949 or fresh.get('source_raw_bytes')!=7652671488 or fresh.get('source_serialized_maximum')!=8552156365 or not same_content(fresh.get('data'),config['fresh_dev_cases'])): raise RuntimeError('fresh DEV acceptance changed')
validate_feasibility_evidence_remote(accepted,train,physical,config)
for label,row in (('proposal review',approval),('fresh acceptance',fresh),('feasibility acceptance',accepted),('feasibility result',train),('feasibility physical',physical)): flags(row,label)
combined=read(run/'source/combined-manifest.json'); flags(combined,'combined manifest'); records=combined.get('records')
exact(combined,{'schema','records','case_ids_sha256','total_cases','training_cases','dev_cases','reused_cases','new_cases','new_bytes','historical_files_rehashed','new_file_hashes_computed_once','source_model','content_dtype','source_only','dev_continuation_or_target_forward_performed','recipient_forward_performed',*FLAGS},'combined manifest')
if (combined['schema']!='qwen-granite-latent-capacity-source-combined-manifest/v1' or combined['case_ids_sha256']!=canonical(ordered) or combined['total_cases']!=64 or combined['training_cases']!=0 or combined['dev_cases']!=64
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
  or row.get('source_artifact_manifest_sha256')!=config['model']['artifact_manifest_sha256'] or row.get('provenance')!='latent_capacity_fresh_dev_source_capture'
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
if (frozen['schema']!='qwen-granite-latent-capacity-source-captures-frozen/v1' or frozen['manifest']!=bind(run/'source/combined-manifest.json') or frozen['new_manifest']!=bind(run/'source/new-captures.jsonl')
 or frozen['new_files']!=64 or frozen['new_bytes']!=combined['new_bytes'] or frozen['source_only'] is not True or frozen['target_model_loaded'] is not False or frozen['training_performed'] is not False
 or frozen['dev_continuation_or_target_forward_performed'] is not False or frozen['recipient_forward_performed'] is not False or not finite(frozen['frozen_unix']) or frozen['frozen_unix']<=0): raise RuntimeError('capture freeze changed')
inventory=read(run/'tensor-inventory.json'); flags(inventory,'tensor inventory')
if (inventory['schema']!='qwen-granite-latent-capacity-source-tensor-inventory/v1' or inventory['records']!=[{'case_id':row['case_id'],'file':row['file']} for row in new]
 or inventory['files']!=64 or inventory['bytes']!=sum(row['file']['bytes'] for row in new) or inventory['new_content_hashes_computed_once_at_finalization'] is not True
 or inventory['historical_content_rehashed'] is not False or inventory['bytes']!=combined['new_bytes'] or result['new_bytes']!=inventory['bytes']
 or inventory['bytes']>config['tensor_budget']['serialized_bytes_maximum'] or inventory['bytes']>config['tensor_budget']['new_bytes_maximum']): raise RuntimeError('tensor inventory changed')
before=read(run/'parameter-before.json'); after=read(run/'parameter-after.json'); manifest(before,'model before'); manifest(after,'model after')
if before!=after: raise RuntimeError('source model changed')
cleanup=read(run/'source-cleanup.json')
if set(cleanup)!={'allocated_bytes','reserved_bytes','strict_zero'} or cleanup.get('strict_zero') is not True or cleanup.get('allocated_bytes')!=0 or cleanup.get('reserved_bytes')!=0: raise RuntimeError('strict cleanup changed')
controls=read(run/'runtime-controls.json'); flags(controls,'runtime controls')
exact(controls,{'schema','seed','cuda_seeded','cublas_workspace_config','cuda_visible_devices','deterministic_algorithms','matmul_allow_tf32','cudnn_allow_tf32','allocator_limit_bytes','device_total_memory',*FLAGS},'runtime controls')
if (controls['schema']!='qwen-granite-latent-capacity-source-runtime-controls/v1' or controls['seed']!=2026100222 or controls['cuda_seeded'] is not True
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
 or admission['schema']!='qwen-granite-latent-capacity-source-capture-admission/v1' or owners!=set()
 or admission['own_bytes']!=sum(row['used_bytes'] for row in admission['processes'] if row['pid']==launch['pid']) or admission['gpu']['uuid']!=cuda['gpu_uuid']
 or admission['gpu']['free_bytes']<cuda['minimum_free_bytes'] or admission['host_memory']['available_bytes']<cuda['minimum_host_available_bytes']
 or admission['host_memory']['process_rss_bytes']>cuda['process_rss_ceiling_bytes'] or admission['free_disk_bytes']<cuda['disk_reserve_bytes']
 or admission['gpu']['total_bytes']<cuda['allocator_limit_bytes'] or not finite(admission['unix']) or admission['unix']<runrow['started_unix'] or admission['unix']>work['completed_unix']): raise RuntimeError('admission changed')
storage=read(run/'storage-admission.json'); flags(storage,'storage admission')
exact(storage,{'schema','new_bytes_maximum','reserve_bytes','free_bytes','passed',*FLAGS},'storage admission')
if (storage['schema']!='qwen-granite-latent-capacity-source-capture-storage-admission/v1' or storage['new_bytes_maximum']!=config['tensor_budget']['serialized_bytes_maximum']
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
if timings.get('schema')!='qwen-granite-latent-capacity-source-capture-timings/v1' or any(not finite(timings.get(key)) or timings[key]<=0 for key in ('model_load_seconds','capture_seconds','total_seconds')) or any(not finite(timings.get(key)) or timings[key]<0 for key in ('parameter_manifest_before_seconds','parameter_manifest_after_seconds')) or timings['total_seconds']<timings['model_load_seconds']+timings['capture_seconds']: raise RuntimeError('timings changed')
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
if mode=='prehash':
 receipt={'schema':'qwen-granite-latent-capacity-source-capture-prehash-validation/v1','verdict':'PASS_METADATA_ONLY_PREHASH_VALIDATION','unix':time.time(),'config':bind(config_path),'installed':installed,'prehash_metadata_validated':True,'physical_tensor_files_observed':64,'declared_tensor_bytes':inventory['bytes'],'nvml_total_bytes':admission['gpu']['total_bytes'],'torch_device_total_memory':controls['device_total_memory'],'allocator_limit_bytes':cuda['allocator_limit_bytes'],'historical_files_rehashed':0,'new_tensor_files_rehashed':0,'tensor_values_loaded':0,'files':metadata_bindings,**FLAGS}
 for key,(data,expected) in snapshots.items():
  current=os.lstat(key); observed=(current.st_dev,current.st_ino,current.st_size,current.st_mtime_ns)
  if observed!=expected or not stat.S_ISREG(current.st_mode): raise RuntimeError('remote metadata replaced before prehash response: '+key)
 signal.alarm(0)
 print(json.dumps({'prehash':receipt},sort_keys=True))
 raise SystemExit(0)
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
 if observed_stat!=row['stat_identity']: raise RuntimeError('new source tensor stat changed: '+str(path))
 value={'path':str(path),'bytes':after.st_size,'sha256':digest.hexdigest()}
 if value!=row['file']: raise RuntimeError('new source tensor changed: '+str(path))
 return value
executor=ThreadPoolExecutor(max_workers=4)
try:
 new_bindings=[]
 for value in executor.map(observe,new):
  new_bindings.append(value)
  if len(new_bindings)%64==0 or len(new_bindings)==64:
   print(json.dumps({'phase':'new-tensor-hash-progress','verified_files':len(new_bindings),'total_files':64}),file=sys.stderr,flush=True)
except BaseException:
 executor.shutdown(wait=False,cancel_futures=True)
 raise
else:
 executor.shutdown(wait=True,cancel_futures=True)
if sum(value['bytes'] for value in new_bindings)!=inventory['bytes']: raise RuntimeError('new tensor total changed')
print(json.dumps({'phase':'new-tensor-hashes-complete','files':64}),file=sys.stderr,flush=True)
receipt={'schema':'qwen-granite-latent-capacity-source-capture-physical-closure/v1','verdict':'PASS_LATENT_CAPACITY_SOURCE_CAPTURE_PHYSICAL_CLOSURE','unix':time.time(),'config':bind(config_path),'result':bind(run/'result.json'),'work':bind(run/'WORK-COMPLETE.json'),'exit':bind(parent/'exit.json'),'installed':installed,'prehash_metadata_validated':True,'new_tensor_files_rehashed':64,'new_tensor_bytes_rehashed':inventory['bytes'],'new_tensor_bindings':new_bindings,'feasibility_evidence_bound':True,'historical_files_rehashed':0,'task_pids_absent':sorted(pids),'original_lock_released':True,'external_owner_baseline':cuda['external_owner_baseline'],'strict_zero_cleanup':True,'contains_tensors':False,'files':metadata_bindings,**FLAGS}
for key,(data,expected) in snapshots.items():
 current=os.lstat(key); observed=(current.st_dev,current.st_ino,current.st_size,current.st_mtime_ns)
 if observed!=expected or not stat.S_ISREG(current.st_mode): raise RuntimeError('remote metadata replaced before response: '+key)
signal.alarm(0)
print(json.dumps({'files':metadata,'closure':receipt},sort_keys=True))
"""


def read_regular(
    path: Path, snapshots: dict[Path, tuple[int, int, int, int]] | None = None
) -> bytes:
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
    if snapshots is not None:
        snapshots[path] = identity(after)
    return raw


def revalidate_snapshots(snapshots: Mapping[Path, tuple[int, int, int, int]]) -> None:
    for path, expected in snapshots.items():
        current = path.lstat()
        observed = (
            current.st_dev,
            current.st_ino,
            current.st_size,
            current.st_mtime_ns,
        )
        if stat.S_ISLNK(current.st_mode) or observed != expected:
            raise ValueError(
                f"reviewed artifact changed before collection: {path.name}"
            )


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


def decode_response(
    raw: bytes, installed: Mapping[str, str]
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
        "feasibility_evidence_bound",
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
        != "qwen-granite-latent-capacity-source-capture-physical-closure/v1"
        or closure.get("verdict")
        != "PASS_LATENT_CAPACITY_SOURCE_CAPTURE_PHYSICAL_CLOSURE"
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
        or closure.get("feasibility_evidence_bound") is not True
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
            closure[key]["bytes"] != len(decoded[name])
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
        or end.get("returncode") != 0
        or end.get("timed_out") is not False
        or end.get("signals_received") != []
        or end.get("signals_sent") != []
        or end.get("child_reaped") is not True
        or result.get("schema")
        != "qwen-granite-latent-capacity-source-capture-result/v1"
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


def finish(raw: bytes, installed: Mapping[str, str]) -> dict[str, Any]:
    decoded, remote = decode_response(raw, installed)
    if DESTINATION.exists() or PHYSICAL.exists():
        raise FileExistsError("canonical capture output already exists")
    closure = {
        **remote,
        "unix": time.time(),
        "collector_sha256": sha256(Path(__file__)),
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
        identity = publish(decoded)
        try:
            os.link(temporary, PHYSICAL)
            fsync_directory(ROOT)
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
        "schema": "qwen-granite-latent-capacity-source-capture-collector-error/v1",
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


def decode_prehash_response(raw: bytes, installed: Mapping[str, str]) -> dict[str, Any]:
    payload = json.loads(raw)
    receipt = payload.get("prehash") if isinstance(payload, Mapping) else None
    expected = {
        "schema",
        "verdict",
        "unix",
        "config",
        "installed",
        "prehash_metadata_validated",
        "physical_tensor_files_observed",
        "declared_tensor_bytes",
        "nvml_total_bytes",
        "torch_device_total_memory",
        "allocator_limit_bytes",
        "historical_files_rehashed",
        "new_tensor_files_rehashed",
        "tensor_values_loaded",
        "files",
        *FLAGS,
    }
    if (
        not isinstance(payload, Mapping)
        or set(payload) != {"prehash"}
        or not isinstance(receipt, Mapping)
        or set(receipt) != expected
        or receipt.get("schema")
        != "qwen-granite-latent-capacity-source-capture-prehash-validation/v1"
        or receipt.get("verdict") != "PASS_METADATA_ONLY_PREHASH_VALIDATION"
        or not isinstance(receipt.get("unix"), (int, float))
        or isinstance(receipt["unix"], bool)
        or not math.isfinite(receipt["unix"])
        or receipt["unix"] <= 0
        or receipt.get("installed") != dict(installed)
        or receipt.get("prehash_metadata_validated") is not True
        or receipt.get("physical_tensor_files_observed") != 64
        or type(receipt.get("declared_tensor_bytes")) is not int
        or receipt["declared_tensor_bytes"] <= 0
        or receipt.get("historical_files_rehashed") != 0
        or receipt.get("new_tensor_files_rehashed") != 0
        or receipt.get("tensor_values_loaded") != 0
        or any(receipt.get(key) is not value for key, value in FLAGS.items())
    ):
        raise ValueError("prehash validation receipt changed")
    for key in ("nvml_total_bytes", "torch_device_total_memory"):
        if (
            type(receipt.get(key)) is not int
            or receipt[key] < CUDA_CONTRACT["allocator_limit_bytes"]
        ):
            raise ValueError("prehash device capacity changed")
    if receipt.get("allocator_limit_bytes") != CUDA_CONTRACT["allocator_limit_bytes"]:
        raise ValueError("prehash allocator limit changed")
    config = receipt.get("config")
    if (
        not isinstance(config, Mapping)
        or set(config) != {"path", "bytes", "sha256"}
        or config.get("path") != str(REMOTE / "code-v1" / "protocol-gh200-v1.json")
        or config.get("sha256") != installed.get("protocol-gh200-v1.json")
        or type(config.get("bytes")) is not int
        or config["bytes"] <= 0
    ):
        raise ValueError("prehash config binding changed")
    files = receipt.get("files")
    if not isinstance(files, Mapping) or set(files) != EXPECTED_METADATA:
        raise ValueError("prehash metadata inventory changed")
    for name, binding in files.items():
        if (
            not isinstance(binding, Mapping)
            or set(binding) != {"path", "bytes", "sha256"}
            or binding.get("path") != str(ATTEMPT / name)
            or type(binding.get("bytes")) is not int
            or binding["bytes"] < 0
            or not isinstance(binding.get("sha256"), str)
            or len(binding["sha256"]) != 64
        ):
            raise ValueError("prehash metadata binding changed")
    return dict(receipt)


def _persist_exclusive(path: Path, raw: bytes) -> None:
    descriptor = os.open(
        path,
        os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0),
        0o644,
    )
    try:
        write_all(descriptor, raw)
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def prehash() -> dict[str, Any]:
    if any(
        path.exists()
        for path in (PREHASH_RESPONSE, PREHASH_RECEIPT, PREHASH_CLAIM, PREHASH_ERROR)
    ):
        raise FileExistsError("capture prehash output already exists")
    installed = validate_upload_manifest(read_regular(ROOT / "upload-manifest-v1.json"))
    claim = (
        json.dumps(
            {
                "schema": "qwen-granite-latent-capacity-source-capture-prehash-claim/v1",
                "pid": os.getpid(),
                "started_unix": time.time(),
                "collector_sha256": sha256(Path(__file__)),
            },
            sort_keys=True,
        )
        + "\n"
    ).encode()
    _persist_exclusive(PREHASH_CLAIM, claim)
    try:
        response = operate.transport()._remote_python(
            "gh200",
            REMOTE_CHECK,
            [str(REMOTE), json.dumps(installed), "prehash"],
            timeout=900,
        )
    except BaseException as error:
        write_error(PREHASH_ERROR, error)
        raise RuntimeError(f"remote prehash failed; see {PREHASH_ERROR}") from None
    response_raw = response.stdout.encode()
    _persist_exclusive(PREHASH_RESPONSE, response_raw)
    try:
        receipt = decode_prehash_response(response_raw, installed)
        receipt_raw = (json.dumps(receipt, indent=2, sort_keys=True) + "\n").encode()
        _persist_exclusive(PREHASH_RECEIPT, receipt_raw)
        return receipt
    except BaseException as error:
        write_error(PREHASH_ERROR, error)
        raise


def validate_prehash_review() -> tuple[
    dict[str, bytes], dict[Path, tuple[int, int, int, int]]
]:
    paths = {
        "amendment": ROOT / "DEVICE-TOTAL-CONTRACT-AMENDMENT.md",
        "original_collector": ROOT / "collect_capture.py",
        "original_test": ROOT / "test_collect_capture.py",
        "path_contract_collector": ROOT / "collect_capture_path_contract.py",
        "path_contract_test": ROOT / "test_collect_capture_path_contract.py",
        "failure": ROOT / "capture-collector-error-v1.json",
        "prehash_claim": PREHASH_CLAIM,
        "prehash_response": PREHASH_RESPONSE,
        "prehash_receipt": PREHASH_RECEIPT,
        "collector": Path(__file__).resolve(),
        "test": ROOT / "test_collect_capture_device_total_contract.py",
    }
    snapshots: dict[Path, tuple[int, int, int, int]] = {}
    review_raw = read_regular(PREHASH_REVIEW, snapshots)
    artifacts = {name: read_regular(path, snapshots) for name, path in paths.items()}
    review = json.loads(review_raw)
    expected = {
        "schema",
        "verdict",
        "approved",
        "reviewed_by",
        *paths,
        *FLAGS,
    }
    if (
        not isinstance(review, Mapping)
        or set(review) != expected
        or review.get("schema")
        != "qwen-granite-latent-capacity-source-capture-prehash-independent-review/v1"
        or review.get("verdict")
        != "APPROVE_METADATA_ONLY_PREHASH_FOR_SINGLE_PHYSICAL_VERIFICATION"
        or review.get("approved") is not True
        or not isinstance(review.get("reviewed_by"), str)
        or not review["reviewed_by"]
        or any(review.get(key) is not value for key, value in FLAGS.items())
        or any(
            review.get(name) != bytes_binding(artifacts[name], path)
            for name, path in paths.items()
        )
    ):
        raise ValueError("prehash independent review changed")
    return artifacts, snapshots


def collect() -> dict[str, Any]:
    if any(path.exists() for path in (RAW_RESPONSE, DESTINATION, PHYSICAL, ERROR)):
        raise FileExistsError("capture collection output already exists")
    manifest_raw = read_regular(ROOT / "upload-manifest-v1.json")
    installed = validate_upload_manifest(manifest_raw)
    reviewed, snapshots = validate_prehash_review()
    prehash_receipt = json.loads(reviewed["prehash_receipt"])
    decoded_prehash = decode_prehash_response(reviewed["prehash_response"], installed)
    if prehash_receipt != decoded_prehash:
        raise ValueError("reviewed prehash receipt differs from persisted response")
    revalidate_snapshots(snapshots)
    descriptor = os.open(
        CLAIM,
        os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0),
        0o644,
    )
    try:
        claim_raw = (
            json.dumps(
                {
                    "schema": "qwen-granite-latent-capacity-source-capture-collector-claim/v1",
                    "pid": os.getpid(),
                    "started_unix": time.time(),
                    "collector_sha256": sha256(Path(__file__)),
                },
                sort_keys=True,
            )
            + "\n"
        ).encode()
        write_all(descriptor, claim_raw)
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
    try:
        response = operate.transport()._remote_python(
            "gh200",
            REMOTE_CHECK,
            [str(REMOTE), json.dumps(installed), "collect"],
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
    try:
        return finish(response_raw, installed)
    except BaseException as error:
        write_error(LOCAL_ERROR, error)
        raise


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--recover", action="store_true")
    parser.add_argument("--prehash-only", action="store_true")
    args = parser.parse_args(argv)
    if args.recover and args.prehash_only:
        parser.error("--recover and --prehash-only are mutually exclusive")
    if args.prehash_only:
        receipt = prehash()
        print(
            json.dumps({"verdict": receipt["verdict"], "files": len(receipt["files"])})
        )
        return 0
    receipt = (
        finish(
            read_regular(RAW_RESPONSE),
            validate_upload_manifest(read_regular(ROOT / "upload-manifest-v1.json")),
        )
        if args.recover
        else collect()
    )
    print(json.dumps({"verdict": receipt["verdict"], "files": len(receipt["files"])}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
