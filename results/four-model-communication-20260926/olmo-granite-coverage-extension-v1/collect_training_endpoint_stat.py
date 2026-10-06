"""Collect training metadata and physically close the single new endpoint."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
from typing import Any, Mapping


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import operate_training as operate  # pyright: ignore[reportMissingImports]  # noqa: E402

ROOT = Path(operate.ROOT)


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
    "allocator_limit_bytes": 44 << 30,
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


def validate_endpoint_stat_closure(
    before: Mapping[str, Any],
    after: Mapping[str, Any],
    declared: Mapping[str, Any],
    observed: Mapping[str, Any],
) -> dict[str, Any]:
    """Bind the one endpoint hash to an unchanged regular-file identity."""
    stat_keys = {"path", "bytes", "device", "inode", "mtime_ns"}
    if (
        set(before) != stat_keys
        or set(after) != stat_keys
        or before != after
        or not same_content(declared, observed)
        or before.get("path") != observed.get("path")
        or before.get("bytes") != observed.get("bytes")
    ):
        raise ValueError("endpoint identity changed during closure")
    return dict(after)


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
    }
    if set(row) != {
        "step",
        "epoch",
        "case_id",
        "phase_update",
        "prior_updates",
        "cumulative_update",
        *required,
        *FLAGS,
    }:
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
        or row.get("phase_update") != expected["step"]
        or row.get("prior_updates") != 2048
        or row.get("cumulative_update") != 2048 + expected["step"]
        or row.get("teacher_forward_calls") != 1
        or row.get("mapped_forward_calls") != 1
        or row.get("source_mappings") != 1
        or row.get("optimizer_updates") != 1
        or row.get("source_frozen") is not True
        or row.get("recipient_frozen") is not True
        or row.get("scored_tokens") != 64
    ):
        raise ValueError("training counters changed")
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
        if (
            event.get("model_id") != "granite"
            or event.get("cache_present") is not cached
            or event.get("input_ids_sha256") != proof.get("input_ids_sha256")
            or event.get("process_id") is None
        ):
            raise ValueError("training trace changed")
        if cached:
            if (
                proof.get("execution_kind") != "cached_suffix"
                or proof.get("cache_tokens_consumed") != proof.get("prefix_tokens")
                or event.get("prefix_tokens_forwarded") != 0
                or event.get("used_native_prefix") is not False
            ):
                raise ValueError("mapped suffix proof changed")
        elif (
            proof.get("execution_kind") != "native_full"
            or proof.get("cache_tokens_consumed") != 0
            or event.get("used_native_prefix") is not True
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


def validate_training_source_view(
    operative: Mapping[str, Any],
    full_records: list[Mapping[str, Any]],
    train_ids: list[str],
    dev_ids: list[str],
    source_manifest_binding: Mapping[str, Any],
) -> None:
    """Validate the metadata-only TRAIN view without touching any tensor path."""
    by_id = {str(row.get("case_id")): row for row in full_records}
    if len(by_id) != 2112 or len(train_ids) != 2048 or len(dev_ids) != 64:
        raise ValueError("source case inventory changed")
    expected = [by_id[case_id] for case_id in train_ids]
    dev = [by_id[case_id] for case_id in dev_ids]
    keys = {
        "schema",
        "source_manifest",
        "records",
        "case_ids",
        "cases",
        "dev_case_ids_excluded",
        "dev_paths_excluded",
        "source_only",
        *FLAGS,
    }
    if (
        set(operative) != keys
        or operative.get("schema")
        != "olmo-granite-coverage-extension-training-source-manifest/v1"
        or not same_content(operative.get("source_manifest", {}), source_manifest_binding)
        or operative.get("records") != expected
        or operative.get("case_ids") != train_ids
        or operative.get("cases") != 2048
        or operative.get("dev_case_ids_excluded") != dev_ids
        or operative.get("dev_paths_excluded")
        != [row["file"]["path"] for row in dev]
        or operative.get("source_only") is not True
        or any(row.get("study_split") != "training" for row in expected)
        or any(operative.get(key) is not value for key, value in FLAGS.items())
    ):
        raise ValueError("operative TRAIN source manifest changed")
    train_paths = {row["file"]["path"] for row in expected}
    if train_paths & set(operative["dev_paths_excluded"]):
        raise ValueError("DEV source path entered the TRAIN view")


REMOTE_CHECK = r"""
import fcntl,hashlib,json,math,os,pathlib,signal,subprocess,sys,time
root=pathlib.Path(sys.argv[1]); installed=json.loads(sys.argv[2]); code=root/'code-v1'; parent=root/'attempt-v1'; run=parent/'run-v1'; config_path=code/'protocol-h100-v1.json'
FLAGS={'quality_certified':False,'qualification_allowed':False,'route_qualified':False,'promotion_allowed':False,'winner_selected':False}
CUDA={'device':'cuda:0','gpu_uuid':'GPU-884d201e-f9b6-7c1f-7dce-0fed92e25b2e','protected_pid':68068,'minimum_free_bytes':50<<30,'allocator_limit_bytes':44<<30,'process_ceiling_bytes':43<<30,'minimum_host_available_bytes':64<<30,'process_rss_ceiling_bytes':64<<30,'disk_reserve_bytes':30<<30}
DIM={'source_layers':32,'source_width':8192,'target_layers':40,'target_width':2048,'rank':256,'residual_rank':64}
def deadline(_s,_f): raise TimeoutError('training physical closure exceeded 600 seconds')
signal.signal(signal.SIGALRM,deadline);signal.alarm(600)
def sha(path):
 h=hashlib.sha256()
 with path.open('rb') as stream:
  for block in iter(lambda:stream.read(8<<20),b''): h.update(block)
 return h.hexdigest()
def bind(path): return {'path':str(path),'bytes':path.stat().st_size,'sha256':sha(path)}
def stat(path):
 value=path.lstat()
 if path.is_symlink() or not path.is_file(): raise RuntimeError('nonregular path: '+str(path))
 return {'path':str(path),'bytes':value.st_size,'device':value.st_dev,'inode':value.st_ino,'mtime_ns':value.st_mtime_ns}
def read(path):
 if path.is_symlink() or not path.is_file(): raise RuntimeError('nonregular metadata: '+str(path))
 value=json.loads(path.read_bytes().decode('utf8'))
 if not isinstance(value,dict): raise RuntimeError('metadata object changed: '+str(path))
 return value
def lines(path):
 if path.is_symlink() or not path.is_file(): raise RuntimeError('nonregular JSONL: '+str(path))
 return [json.loads(line) for line in path.read_bytes().decode('utf8').splitlines() if line]
def exact(value,keys,label):
 if set(value)!=set(keys): raise RuntimeError(label+' keys changed')
def flags(value,label):
 if any(value.get(k) is not v for k,v in FLAGS.items()): raise RuntimeError(label+' flags changed')
def finite(value): return not isinstance(value,bool) and isinstance(value,(int,float)) and math.isfinite(value)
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
top={'schema','worker_id','seed','helpers','data','data_readiness','capture_acceptance','capture_result','capture_physical_closure','source_manifest','training_source_manifest','prior_training_acceptance','prior_training_result','prior_training_physical_closure','prior_evaluation_acceptance','prior_evaluation_physical_closure','starting_checkpoint','starting_checkpoint_metadata','starting_adapter_manifest','accepted_target_model_manifest','manifest','plan','plan_approval','code','cuda','lock','output_root','timeout_seconds','inner_timeout_seconds','models','dimensions','training','tensor_budget','flags'}
if set(config)!=top or config['schema']!='olmo-granite-coverage-extension-training-config/v1' or config['worker_id']!='h100' or config['seed']!=2026100222 or config['timeout_seconds']!=5400 or config['inner_timeout_seconds']!=5280 or config['flags']!=FLAGS: raise RuntimeError('config contract changed')
if set(config['helpers'])!={'resource_guard','roster_runtime','mesh_adapter','mesh_architectures','mesh_rendering','continuation_scoring','transfer_runtime','selected_layer_training','objective_switch','train_core','fit_probe'} or set(config['code'])!={'driver','launcher'}: raise RuntimeError('helper/code inventory changed')
if config['cuda']!=CUDA or config['lock']!={'path':'/home/ubuntu/model-mesh-20260926/.counterfactual-cuda-fp32.lock','device':64769,'inode':30718008} or config['output_root']!=str(parent): raise RuntimeError('resource contract changed')
training_contract={'updates':2048,'epochs':1,'cases':2048,'objective':'pure_kl','scored_tokens':64,'prior_updates':2048,'added_updates':2048,'cumulative_updates':4096,'optimizer_steps':2048,'fresh_optimizer':True,'optimizer_state_resumed':False}
if config['models']!={'source':{'identity':'allenai/OLMo-2-1124-7B-Instruct@470b1fba1ae01581f270116362ee4aa1b97f4c84','load_dtype':'float16','execution_dtype':'float32'},'target':{'identity':'ibm-granite/granite-3.3-8b-instruct@51dd4bc2ade4059a6bd87649d68aa11e4fb2529b','artifact_manifest_sha256':'696ec44a0e05f3f599c9157a9daa70e5d08fa2a5723a5bf69e08020f9b121e0a','load_dtype':'bfloat16','execution_dtype':'float32'}} or config['dimensions']!={"source_layers":32,"source_width":8192,"target_layers":40,"target_width":2048,"rank":256,"residual_rank":64} or config['training']!=training_contract or config['tensor_budget']!={'endpoint_bytes_maximum':1<<30,'disk_reserve_bytes':30<<30}: raise RuntimeError('training contract changed')
for key in ('data','data_readiness','capture_acceptance','capture_result','capture_physical_closure','source_manifest','training_source_manifest','prior_training_acceptance','prior_training_result','prior_training_physical_closure','prior_evaluation_acceptance','prior_evaluation_physical_closure','starting_checkpoint_metadata','starting_adapter_manifest','accepted_target_model_manifest','manifest','plan','plan_approval'):
 check(config[key],pathlib.Path(config[key]['path']))
for group in ('helpers','code'):
 for value in config[group].values(): check(value,pathlib.Path(value['path']))
dispatch=read(parent/'dispatch.json');monitor=read(parent/'monitor-launch.json');launch=read(parent/'launch.json');end=read(parent/'exit.json');runrow=read(run/'RUN.json');work=read(run/'WORK-COMPLETE.json');result=read(run/'result.json')
for label,row in (('dispatch',dispatch),('monitor',monitor),('launch',launch),('exit',end)): flags(row,label)
exact(dispatch,{'schema','monitor_pid','unix','config_sha256','output',*FLAGS},'dispatch');exact(monitor,{*dispatch,'arguments'},'monitor');exact(launch,{'pid','monitor_pid','started_unix','timeout_seconds','config_sha256','cublas_workspace_config',*FLAGS},'launch');exact(end,{*launch,'finished_unix','returncode','timed_out','signals_received','signals_sent','child_reaped'},'exit')
exact(runrow,{'schema','pid','started_unix','config_sha256','worker_id'},'RUN');exact(work,{'schema','pid','completed_unix','config_sha256','result','flags'},'WORK')
if dispatch['schema']!='olmo-granite-coverage-extension-training-dispatch/v1' or monitor['schema']!='olmo-granite-coverage-extension-training-monitor-launch/v1' or work['flags']!=FLAGS or runrow['worker_id']!='h100' or runrow['schema']!='olmo-granite-coverage-extension-training-run/v1' or work['schema']!='olmo-granite-coverage-extension-training-work-complete/v1': raise RuntimeError('terminal schema changed')
if dispatch['output']!=str(run) or monitor['output']!=str(run) or not dispatch['config_sha256']==monitor['config_sha256']==launch['config_sha256']==runrow['config_sha256']==work['config_sha256']==config_sha or not dispatch['monitor_pid']==monitor['monitor_pid']==launch['monitor_pid'] or not launch['pid']==end['pid']==runrow['pid']==work['pid'] or launch['timeout_seconds']!=5400 or launch['cublas_workspace_config']!=':4096:8' or end['returncode']!=0 or end['timed_out'] is not False or end['signals_received']!=[] or end['signals_sent']!=[] or end['child_reaped'] is not True or work['result']!=bind(run/'result.json'): raise RuntimeError('lifecycle changed')
times=[dispatch['unix'],monitor['unix'],launch['started_unix'],runrow['started_unix'],work['completed_unix'],end['finished_unix']]
if any(not finite(v) or v<=0 for v in times) or dispatch['unix']!=monitor['unix'] or launch['started_unix']>runrow['started_unix'] or runrow['started_unix']>work['completed_unix'] or work['completed_unix']>end['finished_unix']: raise RuntimeError('lifecycle chronology changed')
for name in ('FAILED.json','primary-error.json','cleanup-error.json','cleanup-error-state.json'):
 if (run/name).exists(): raise RuntimeError('failure marker present: '+name)
result_keys={'schema','config_sha256','prior_evaluation_acceptance','prior_evaluation_physical_closure','training_summary','endpoint','endpoint_frozen','optimizer_state_after_first_update','optimizer_state_final','endpoint_change_proof','starting_checkpoint_identity','resources','model_before','model_after','cleanup','strict_zero','updates','prior_updates','added_updates','cumulative_updates','optimizer_steps','training_performed','evaluation_performed','dev_source_values_loaded','operative_source_cases','accepted_source_capture_consumed','fresh_optimizer','optimizer_state_resumed',*FLAGS}
exact(result,result_keys,'result');flags(result,'result')
if result['schema']!='olmo-granite-coverage-extension-training-result/v1' or result['config_sha256']!=config_sha or result['strict_zero'] is not True or [result[k] for k in ('updates','prior_updates','added_updates','cumulative_updates','optimizer_steps','operative_source_cases')]!=[2048,2048,2048,4096,2048,2048] or result['training_performed'] is not True or result['evaluation_performed'] is not False or result['dev_source_values_loaded'] is not False or result['accepted_source_capture_consumed'] is not True or result['fresh_optimizer'] is not True or result['optimizer_state_resumed'] is not False: raise RuntimeError('result changed')
if result['prior_evaluation_acceptance']!=config['prior_evaluation_acceptance'] or result['prior_evaluation_physical_closure']!=config['prior_evaluation_physical_closure']: raise RuntimeError('prior evaluation result lineage changed')
bound={'training_summary':'training/summary.json','endpoint':'training/adapter-endpoint-04096.json','endpoint_frozen':'training/ENDPOINT-FROZEN.json','optimizer_state_after_first_update':'training/optimizer-state-after-first-update.json','optimizer_state_final':'training/optimizer-state-final.json','endpoint_change_proof':'training/endpoint-change-proof.json','starting_checkpoint_identity':'training/starting-checkpoint-identity.json','resources':'resources.jsonl','model_before':'model-before.json','model_after':'model-after.json','cleanup':'cleanup.json'}
for key,name in bound.items(): check(result[key],run/name)
data=read(pathlib.Path(config['data']['path']));cases=data['training_cases'];dev_cases=data['validation_cases'];order=data['training_order'];indexed={str(row['id']):row for row in cases};dev_ids=[str(row['id']) for row in dev_cases];schedule=[{'step':i,'epoch':1,'case_id':str(row['case_id'])} for i,row in enumerate(order,1)]
if data.get('schema')!='olmo-granite-coverage-extension-cases/v1' or len(cases)!=2048 or len(dev_cases)!=64 or len(order)!=2048 or len(indexed)!=2048 or len({r['case_id'] for r in schedule})!=2048 or set(indexed)!={r['case_id'] for r in schedule} or set(indexed)&set(dev_ids) or any(r.get('study_split')!='training' for r in cases) or any(r.get('study_split')!='candidate_validation' for r in dev_cases) or data.get('training_order_sha256')!=canonical(order): raise RuntimeError('TRAIN schedule changed')
readiness=read(pathlib.Path(config['data_readiness']['path']));approval=read(pathlib.Path(config['plan_approval']['path']))
if readiness.get('schema')!='olmo-granite-coverage-extension-data-readiness/v1' or readiness.get('verdict')!='PASS_FROZEN_COVERAGE_EXTENSION_DATA' or readiness.get('cases_sha256')!=canonical(data) or readiness.get('launch_approved') is not False or approval.get('schema')!='olmo-granite-coverage-extension-training-plan-approval/v1' or approval.get('verdict')!='APPROVE_FROZEN_COVERAGE_EXTENSION_TRAINING' or approval.get('approved') is not True or approval.get('launch_approved') is not False or approval.get('plan_sha256')!=config['plan']['sha256'] or approval.get('data_sha256')!=config['data']['sha256'] or approval.get('readiness_sha256')!=config['data_readiness']['sha256']: raise RuntimeError('data or plan readiness changed')
capture=read(pathlib.Path(config['capture_result']['path']));capture_accept=read(pathlib.Path(config['capture_acceptance']['path']));capture_physical=read(pathlib.Path(config['capture_physical_closure']['path']));source_manifest=read(pathlib.Path(config['source_manifest']['path']))
if capture.get('schema')!='olmo-granite-coverage-extension-source-capture-result/v1' or capture.get('training_cases')!=2048 or capture.get('dev_cases')!=64 or capture.get('combined_manifest',{}).get('sha256')!=config['source_manifest']['sha256'] or capture.get('dev_continuation_or_target_forward_performed') is not False or capture.get('recipient_forward_performed') is not False or capture_accept.get('schema')!='olmo-granite-coverage-extension-source-capture-independent-acceptance/v1' or capture_accept.get('verdict')!='ACCEPT_VALID_SOURCE_CAPTURE_PHASE' or capture_accept.get('approved') is not True or capture_accept.get('config_sha256')!=capture.get('config_sha256') or capture_accept.get('result',{}).get('sha256')!=config['capture_result']['sha256'] or capture_accept.get('physical_closure',{}).get('sha256')!=config['capture_physical_closure']['sha256'] or capture_physical.get('schema')!='olmo-granite-coverage-extension-source-capture-physical-closure/v1' or capture_physical.get('verdict')!='PASS_SOURCE_CAPTURE_PHYSICAL_CLOSURE' or capture_physical.get('config',{}).get('sha256')!=capture.get('config_sha256') or capture_physical.get('result',{}).get('sha256')!=config['capture_result']['sha256'] or capture_physical.get('new_tensor_files_rehashed')!=2112 or capture_physical.get('historical_files_rehashed')!=0 or capture_physical.get('strict_zero_cleanup') is not True or source_manifest.get('schema')!='olmo-granite-coverage-extension-source-combined-manifest/v1' or source_manifest.get('total_cases')!=2112 or source_manifest.get('training_cases')!=2048 or source_manifest.get('dev_cases')!=64 or len(source_manifest.get('records',[]))!=2112 or capture_physical.get('new_tensor_bindings')!=[r.get('file') for r in source_manifest['records']]: raise RuntimeError('accepted source lineage changed')
for label,value in (('capture result',capture),('capture acceptance',capture_accept),('capture physical closure',capture_physical)): flags(value,label)
operative=read(pathlib.Path(config['training_source_manifest']['path']));full_by_id={str(r.get('case_id')):r for r in source_manifest['records']};expected_records=[full_by_id[r['case_id']] for r in schedule];dev_records=[full_by_id[c] for c in dev_ids]
operative_keys={'schema','source_manifest','records','case_ids','cases','dev_case_ids_excluded','dev_paths_excluded','source_only',*FLAGS}
if set(operative)!=operative_keys or operative.get('schema')!='olmo-granite-coverage-extension-training-source-manifest/v1' or not same(operative.get('source_manifest'),config['source_manifest']) or operative.get('records')!=expected_records or operative.get('case_ids')!=[r['case_id'] for r in schedule] or operative.get('cases')!=2048 or operative.get('dev_case_ids_excluded')!=dev_ids or operative.get('dev_paths_excluded')!=[r['file']['path'] for r in dev_records] or operative.get('source_only') is not True or any(r.get('study_split')!='training' for r in expected_records): raise RuntimeError('operative TRAIN source manifest changed')
flags(operative,'operative source manifest');source_rows={str(r['case_id']):r for r in operative['records']};dev_paths=set(operative['dev_paths_excluded'])
if set(source_rows)!=set(indexed) or {r['file']['path'] for r in operative['records']}&dev_paths: raise RuntimeError('TRAIN capture inventory changed')
prior_accept=read(pathlib.Path(config['prior_training_acceptance']['path']));prior_result=read(pathlib.Path(config['prior_training_result']['path']));prior_physical=read(pathlib.Path(config['prior_training_physical_closure']['path']));eval_accept=read(pathlib.Path(config['prior_evaluation_acceptance']['path']));eval_physical=read(pathlib.Path(config['prior_evaluation_physical_closure']['path']));start_meta=read(pathlib.Path(config['starting_checkpoint_metadata']['path']));start_manifest=read(pathlib.Path(config['starting_adapter_manifest']['path']));accepted_target=read(pathlib.Path(config['accepted_target_model_manifest']['path']))
if prior_accept.get('schema')!='olmo-granite-route-training-independent-acceptance/v1' or prior_accept.get('verdict')!='ACCEPT_VALID_ROUTE_TRAINING_PHASE' or prior_accept.get('approved') is not True or prior_accept.get('config_sha256')!=prior_result.get('config_sha256') or prior_accept.get('result',{}).get('sha256')!=config['prior_training_result']['sha256'] or prior_accept.get('physical_closure',{}).get('sha256')!=config['prior_training_physical_closure']['sha256'] or prior_result.get('schema')!='olmo-granite-route-training-result/v1' or prior_result.get('training_performed') is not True or prior_result.get('evaluation_performed') is not False or prior_result.get('updates')!=2048 or prior_physical.get('schema')!='olmo-granite-route-training-physical-closure/v1' or prior_physical.get('verdict')!='PASS_ROUTE_TRAINING_PHYSICAL_CLOSURE' or prior_physical.get('config',{}).get('sha256')!=prior_result.get('config_sha256') or prior_physical.get('result',{}).get('sha256')!=config['prior_training_result']['sha256'] or prior_physical.get('endpoint')!=config['starting_checkpoint'] or prior_physical.get('new_endpoint_files_rehashed')!=1 or prior_physical.get('strict_zero_cleanup') is not True: raise RuntimeError('prior training lineage changed')
for label,value in (('prior result',prior_result),('prior acceptance',prior_accept),('prior physical closure',prior_physical)): flags(value,label)
if eval_accept.get('schema')!='olmo-granite-route-evaluation-independent-acceptance/v1' or eval_accept.get('verdict')!='ACCEPT_VALID_ROUTE_EVALUATION_PHASE' or eval_accept.get('approved') is not True or eval_accept.get('physical_closure',{}).get('sha256')!=config['prior_evaluation_physical_closure']['sha256'] or eval_physical.get('schema')!='olmo-granite-route-evaluation-physical-closure/v1' or eval_physical.get('verdict')!='PASS_ROUTE_EVALUATION_PHYSICAL_CLOSURE' or eval_physical.get('historical_checkpoint_files_rehashed')!=0: raise RuntimeError('prior evaluation physical lineage changed')
for label,value in (('prior evaluation acceptance',eval_accept),('prior evaluation physical closure',eval_physical)): flags(value,label)
accepted_stats=[row for row in eval_physical.get('checkpoint_stat_identities',[]) if row.get('path')==config['starting_checkpoint']['path'] and row.get('bytes')==config['starting_checkpoint']['bytes']]
if len(accepted_stats)!=1: raise RuntimeError('accepted starting checkpoint stat identity changed')
accepted_start_stat=accepted_stats[0]
if start_meta.get('schema')!='olmo-granite-route-training-checkpoint/v1' or start_meta.get('label')!='endpoint-02048' or start_meta.get('step')!=2048 or start_meta.get('checkpoint')!=config['starting_checkpoint'] or start_meta.get('adapter_manifest')!=start_manifest or start_meta.get('dimensions')!=DIM or start_meta.get('mapping')!='normalized_depth' or config['starting_checkpoint'].get('sha256')!='4c307b4d074703e8c5eff1571e59e10a7fbf35c6b22dd6fa3ae202226eb6683d': raise RuntimeError('starting checkpoint lineage changed')
manifest(start_manifest,'starting adapter manifest');manifest(accepted_target,'accepted target model')
if not same(prior_result.get('model_before'),config['accepted_target_model_manifest']): raise RuntimeError('accepted target model binding changed')
updates=lines(run/'training/updates.jsonl');summary=read(run/'training/summary.json');optimizer=read(run/'training/optimizer-state-after-first-update.json');optimizer_final=read(run/'training/optimizer-state-final.json');endpoint=read(run/'training/adapter-endpoint-04096.json');change=read(run/'training/endpoint-change-proof.json');identity=read(run/'training/starting-checkpoint-identity.json');frozen=read(run/'training/ENDPOINT-FROZEN.json')
if len(updates)!=2048 or [(r.get('step'),r.get('epoch'),r.get('case_id')) for r in updates]!=[(r['step'],r['epoch'],r['case_id']) for r in schedule]: raise RuntimeError('training schedule evidence changed')
required={'objective','ce','kl_native_to_mapped','normalized_prefix_cache_mse','loss','pre_clip_grad_norm','clip_norm','clip_applied','clip_scale','input_cache_gradient_norm','input_cache_gradient_tensors','scored_tokens','target_ids_sha256','teacher_forward_trace','teacher_full_prefix_proof','mapped_forward_trace','mapped_suffix_only_proof','teacher_forward_calls','mapped_forward_calls','source_mappings','optimizer_updates','source_frozen','recipient_frozen'}
for expected,row in zip(schedule,updates):
 flags(row,'training row')
 if set(row)!={'step','epoch','case_id','phase_update','prior_updates','cumulative_update',*required,*FLAGS} or row['phase_update']!=expected['step'] or row['prior_updates']!=2048 or row['cumulative_update']!=2048+expected['step'] or row['objective']!={'label':'pure_kl','ce_weight':0.0,'kl_weight':1.0,'normalized_prefix_cache_mse_weight':0.0,'weight_sweep':False} or row['teacher_forward_calls']!=1 or row['mapped_forward_calls']!=1 or row['source_mappings']!=1 or row['optimizer_updates']!=1 or row['source_frozen'] is not True or row['recipient_frozen'] is not True or row['scored_tokens']!=64: raise RuntimeError('training evidence changed')
 if any(not finite(row[k]) for k in ('ce','kl_native_to_mapped','normalized_prefix_cache_mse','loss','pre_clip_grad_norm','clip_norm','clip_scale','input_cache_gradient_norm')) or row['pre_clip_grad_norm']<=0 or row['input_cache_gradient_norm']<=0 or type(row['input_cache_gradient_tensors']) is not int or row['input_cache_gradient_tensors']<=0: raise RuntimeError('training numerical evidence changed')
 case=indexed[row['case_id']];target=case['render_checks']['granite'];prefix=target['prefix_ids']['count']
 for tkey,pkey,cached in (('teacher_forward_trace','teacher_full_prefix_proof',False),('mapped_forward_trace','mapped_suffix_only_proof',True)):
  trace=row[tkey];proof=row[pkey]
  if not isinstance(trace,list) or len(trace)!=1 or not isinstance(proof,dict): raise RuntimeError('training trace missing')
  event=trace[0]
  tokenproof(row,event,proof,target,cached)
  if row.get('target_ids_sha256')!=target['target_ids']['sha256'] or event.get('model_id')!='granite' or event.get('model_artifacts_sha256')!='696ec44a0e05f3f599c9157a9daa70e5d08fa2a5723a5bf69e08020f9b121e0a' or event.get('process_id')!=launch['pid'] or event.get('purpose')!=('pure_kl_coverage_pure_kl_mapped' if cached else 'pure_kl_coverage_pure_kl_teacher') or event.get('cache_present') is not cached or event.get('input_ids_sha256')!=proof.get('input_ids_sha256') or proof.get('scored_tokens')!=64 or canonical(proof.get('target_ids'))!=target['target_ids']['sha256'] or proof.get('target_ids_sha256')!=canonical([proof.get('target_ids')]): raise RuntimeError('training trace changed')
  if cached:
   if proof.get('execution_kind')!='cached_suffix' or proof.get('prefix_tokens')!=prefix or proof.get('cache_tokens_consumed')!=prefix or event.get('prefix_tokens_forwarded')!=0 or event.get('used_native_prefix') is not False: raise RuntimeError('mapped suffix proof changed')
  elif proof.get('execution_kind')!='native_full' or proof.get('cache_tokens_consumed')!=0 or event.get('used_native_prefix') is not True: raise RuntimeError('teacher full proof changed')
for label,value,step in (('optimizer step1',optimizer,1),('optimizer final',optimizer_final,2048)):
 exact(value,{'schema','parameters','expected_step','rows',*FLAGS},label);flags(value,label)
 if value['schema']!='olmo-granite-coverage-extension-optimizer-state/v1' or value['expected_step']!=step or value['parameters']!=len(value['rows']) or value['parameters']<=0 or len({r.get('name') for r in value['rows']})!=value['parameters'] or any(set(r)!={'name','shape','step'} or r['step']!=float(step) for r in value['rows']): raise RuntimeError(label+' changed')
if [(r['name'],r['shape']) for r in optimizer['rows']]!=[(r['name'],r['shape']) for r in optimizer_final['rows']]: raise RuntimeError('optimizer parameter inventory changed')
exact(summary,{'schema','updates','epochs','cases','objective','schedule_sha256','updates_file','training_seconds','fresh_optimizer','optimizer_state_resumed','prior_updates','added_updates','cumulative_updates','optimizer_steps','starting_checkpoint',*FLAGS},'summary');flags(summary,'summary')
if summary['schema']!='olmo-granite-coverage-extension-training-summary/v1' or [summary[k] for k in ('updates','epochs','cases','prior_updates','added_updates','cumulative_updates','optimizer_steps')]!=[2048,1,2048,2048,2048,4096,2048] or summary['objective']!='pure_kl' or summary['schedule_sha256']!=canonical(schedule) or summary['updates_file']!=bind(run/'training/updates.jsonl') or not finite(summary['training_seconds']) or summary['training_seconds']<=0 or summary['fresh_optimizer'] is not True or summary['optimizer_state_resumed'] is not False or summary['starting_checkpoint']!=config['starting_checkpoint']: raise RuntimeError('training summary changed')
exact(endpoint,{'schema','label','step','prior_updates','added_updates','cumulative_updates','optimizer_steps','fresh_optimizer','optimizer_state_resumed','dimensions','mapping','seed','objective','checkpoint','adapter_manifest',*FLAGS},'endpoint');flags(endpoint,'endpoint')
if endpoint['schema']!='olmo-granite-coverage-extension-training-checkpoint/v1' or endpoint['label']!='endpoint-04096' or [endpoint[k] for k in ('step','prior_updates','added_updates','cumulative_updates','optimizer_steps')]!=[4096,2048,2048,4096,2048] or endpoint['fresh_optimizer'] is not True or endpoint['optimizer_state_resumed'] is not False or endpoint['dimensions']!=DIM or endpoint['mapping']!='normalized_depth' or endpoint['seed']!=2026100222 or endpoint['objective']!='pure_kl': raise RuntimeError('endpoint metadata changed')
manifest(endpoint['adapter_manifest'],'endpoint adapter manifest')
if [(r['name'],r['shape'],r['count'],r['dtype']) for r in endpoint['adapter_manifest']['tensors']]!=[(r['name'],r['shape'],r['count'],r['dtype']) for r in start_manifest['tensors']]: raise RuntimeError('endpoint adapter inventory changed')
exact(change,{'schema','starting_manifest_sha256','endpoint_manifest_sha256','tensor_count','changed_tensors',*FLAGS},'endpoint change');flags(change,'endpoint change')
if change['schema']!='olmo-granite-coverage-extension-training-endpoint-change-proof/v1' or change['starting_manifest_sha256']!=start_manifest['manifest_sha256'] or change['endpoint_manifest_sha256']!=endpoint['adapter_manifest']['manifest_sha256'] or change['tensor_count']!=endpoint['adapter_manifest']['tensor_count'] or type(change['changed_tensors']) is not int or change['changed_tensors']<=0 or change['changed_tensors']>change['tensor_count']: raise RuntimeError('endpoint change proof changed')
expected_changed=sum(a['native_sha256']!=b['native_sha256'] for a,b in zip(start_manifest['tensors'],endpoint['adapter_manifest']['tensors']))
if change['changed_tensors']!=expected_changed: raise RuntimeError('endpoint change arithmetic changed')
exact(identity,{'schema','binding','accepted','before','after','unchanged',*FLAGS},'starting identity');flags(identity,'starting identity')
if identity['schema']!='olmo-granite-coverage-extension-starting-checkpoint-identity/v1' or identity['binding']!=config['starting_checkpoint'] or identity['accepted']!=accepted_start_stat or identity['before']!=accepted_start_stat or identity['after']!=accepted_start_stat or identity['unchanged'] is not True: raise RuntimeError('starting checkpoint identity changed')
exact(frozen,{'schema','endpoint','training_summary','endpoint_change_proof','final_optimizer_state','starting_checkpoint_identity','updates','prior_updates','added_updates','cumulative_updates','optimizer_steps','fresh_optimizer','optimizer_state_resumed','evaluation_observed',*FLAGS},'freeze');flags(frozen,'freeze')
if frozen['schema']!='olmo-granite-coverage-extension-training-endpoint-frozen/v1' or frozen['endpoint']!=bind(run/'training/adapter-endpoint-04096.json') or frozen['training_summary']!=bind(run/'training/summary.json') or frozen['endpoint_change_proof']!=bind(run/'training/endpoint-change-proof.json') or frozen['final_optimizer_state']!=bind(run/'training/optimizer-state-final.json') or frozen['starting_checkpoint_identity']!=bind(run/'training/starting-checkpoint-identity.json') or [frozen[k] for k in ('updates','prior_updates','added_updates','cumulative_updates','optimizer_steps')]!=[2048,2048,2048,4096,2048] or frozen['fresh_optimizer'] is not True or frozen['optimizer_state_resumed'] is not False or frozen['evaluation_observed'] is not False: raise RuntimeError('endpoint freeze changed')
before=read(run/'model-before.json');after=read(run/'model-after.json');manifest(before,'model before');manifest(after,'model after')
if before!=after or before!=accepted_target: raise RuntimeError('Granite model changed')
cleanup=read(run/'cleanup.json');exact(cleanup,{'allocated_bytes','reserved_bytes','strict_zero'},'cleanup')
if cleanup!={'allocated_bytes':0,'reserved_bytes':0,'strict_zero':True}: raise RuntimeError('cleanup changed')
controls=read(run/'runtime-controls.json');flags(controls,'runtime controls')
exact(controls,{'schema','seed','cuda_visible_devices','cublas_workspace_config','deterministic_algorithms','matmul_allow_tf32','cudnn_allow_tf32','allocator_limit_bytes',*FLAGS},'runtime controls')
if controls['schema']!='olmo-granite-coverage-extension-training-runtime-controls/v1' or controls['seed']!=2026100222 or controls['cuda_visible_devices']!=CUDA['gpu_uuid'] or controls['cublas_workspace_config']!=':4096:8' or controls['deterministic_algorithms'] is not True or controls['matmul_allow_tf32'] is not False or controls['cudnn_allow_tf32'] is not False or controls['allocator_limit_bytes']!=CUDA['allocator_limit_bytes']: raise RuntimeError('runtime controls changed')
admission=read(run/'admission.json')
if admission.get('schema')!='olmo-granite-coverage-extension-training-admission/v1' or admission.get('gpu',{}).get('uuid')!=CUDA['gpu_uuid'] or admission.get('gpu',{}).get('free_bytes',0)<CUDA['minimum_free_bytes'] or admission.get('host_memory',{}).get('available_bytes',0)<CUDA['minimum_host_available_bytes']: raise RuntimeError('admission changed')
owners={r.get('pid') for r in admission.get('processes',[])}
if CUDA['protected_pid'] not in owners or not owners.issubset({CUDA['protected_pid'],launch['pid']}) or admission.get('own_bytes')!=sum(r.get('used_bytes',0) for r in admission.get('processes',[]) if r.get('pid')==launch['pid']): raise RuntimeError('admission owners changed')
resources=lines(run/'resources.jsonl');stages=['target-model-loaded',*[f'update-{i}-before-barrier' for i in range(1,2049)],'completed']
if [r.get('stage') for r in resources]!=stages: raise RuntimeError('resource stages changed')
for row in resources:
 exact(row,{'stage','gpu','host_memory','processes','own_bytes','free_disk_bytes','unix','allocated_bytes','reserved_bytes','peak_allocated_bytes','peak_reserved_bytes'},'resource row')
 processes=row['processes']
 if not isinstance(processes,list) or any(not isinstance(item,dict) or set(item)!={'pid','used_bytes'} or type(item['pid']) is not int or type(item['used_bytes']) is not int or item['used_bytes']<0 for item in processes): raise RuntimeError('resource process row changed')
 if {item['pid'] for item in processes}!={CUDA['protected_pid'],launch['pid']} or row['own_bytes']!=sum(item['used_bytes'] for item in processes if item['pid']==launch['pid']): raise RuntimeError('resource owner isolation changed')
 if row.get('gpu',{}).get('uuid')!=CUDA['gpu_uuid'] or row.get('host_memory',{}).get('available_bytes',0)<CUDA['minimum_host_available_bytes'] or row.get('host_memory',{}).get('process_rss_bytes',CUDA['process_rss_ceiling_bytes']+1)>CUDA['process_rss_ceiling_bytes'] or row.get('free_disk_bytes',0)<CUDA['disk_reserve_bytes'] or any(row.get(k,CUDA['allocator_limit_bytes']+1)>CUDA['allocator_limit_bytes'] for k in ('allocated_bytes','reserved_bytes','peak_allocated_bytes','peak_reserved_bytes')) or row['own_bytes']>CUDA['process_ceiling_bytes']: raise RuntimeError('resource cap changed')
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
tensor_paths=[]
for path in sorted(parent.rglob('*')):
 if path.is_symlink(): raise RuntimeError('symlink in output')
 if path.is_file() and path.suffix=='.pt': tensor_paths.append(path)
 if path.is_file() and path.suffix!='.pt':
  if path.suffix not in {'.json','.jsonl','.log'}: raise RuntimeError('unexpected output file')
  name=str(path.relative_to(parent));raw=path.read_bytes();metadata[name]=raw.decode('utf8');metadata_bindings[name]={'path':str(path),'bytes':len(raw),'sha256':hashlib.sha256(raw).hexdigest()}
expected={'dispatch.json','monitor-launch.json','monitor.log','launch.json','run.log','exit.json','run-v1/RUN.json','run-v1/admission.json','run-v1/runtime-controls.json','run-v1/resources.jsonl','run-v1/model-before.json','run-v1/model-after.json','run-v1/cleanup.json','run-v1/result.json','run-v1/WORK-COMPLETE.json','run-v1/training/optimizer-state-after-first-update.json','run-v1/training/optimizer-state-final.json','run-v1/training/endpoint-change-proof.json','run-v1/training/starting-checkpoint-identity.json','run-v1/training/updates.jsonl','run-v1/training/summary.json','run-v1/training/adapter-endpoint-04096.json','run-v1/training/ENDPOINT-FROZEN.json'}
if tensor_paths!=[run/'training/adapter-endpoint-04096.pt'] or set(metadata)!=expected or sum(v['bytes'] for v in metadata_bindings.values())>256*1024*1024: raise RuntimeError('output inventory changed')
print(json.dumps({'phase':'prehash-metadata-validated'}),file=sys.stderr,flush=True)
source_stats=[]
for case_id in [r['case_id'] for r in schedule]:
 row=source_rows[case_id];path=pathlib.Path(row['file']['path']);observed=stat(path)
 if str(path) in dev_paths or observed!=row['stat_identity']: raise RuntimeError('source capture stat changed')
 source_stats.append(observed)
init_path=pathlib.Path(config['starting_checkpoint']['path']);init_stat=stat(init_path)
if init_stat!=accepted_start_stat or identity['accepted']!=init_stat or identity['before']!=init_stat or identity['after']!=init_stat: raise RuntimeError('starting checkpoint stat changed')
endpoint_path=run/'training/adapter-endpoint-04096.pt'
if endpoint_path.is_symlink() or not endpoint_path.is_file() or endpoint_path.parent!=run/'training': raise RuntimeError('endpoint path changed')
endpoint_stat_before=stat(endpoint_path)
endpoint_binding=bind(endpoint_path)
endpoint_stat_after=stat(endpoint_path)
if endpoint_stat_before!=endpoint_stat_after or endpoint_binding!=endpoint['checkpoint'] or endpoint_binding['bytes']>config['tensor_budget']['endpoint_bytes_maximum'] or endpoint_stat_after['path']!=endpoint_binding['path'] or endpoint_stat_after['bytes']!=endpoint_binding['bytes']: raise RuntimeError('endpoint tensor changed')
print(json.dumps({'phase':'endpoint-hash-complete','files':1}),file=sys.stderr,flush=True)
receipt={'schema':'olmo-granite-coverage-extension-training-physical-closure/v1','verdict':'PASS_COVERAGE_EXTENSION_TRAINING_PHYSICAL_CLOSURE','unix':time.time(),'config':bind(config_path),'result':bind(run/'result.json'),'work':bind(run/'WORK-COMPLETE.json'),'exit':bind(parent/'exit.json'),'installed':installed,'prehash_metadata_validated':True,'source_files_statted':2048,'dev_source_files_statted':0,'source_stat_identities':source_stats,'source_files_rehashed':0,'starting_checkpoint_statted':True,'starting_checkpoint_stat':init_stat,'starting_checkpoint_rehashed':False,'new_endpoint_files_rehashed':1,'endpoint':endpoint_binding,'endpoint_stat':endpoint_stat_after,'task_pids_absent':sorted(pids),'original_lock_released':True,'protected_pid_present':CUDA['protected_pid'],'strict_zero_cleanup':True,'contains_tensors':False,'files':metadata_bindings,**FLAGS}
signal.alarm(0);print(json.dumps({'files':metadata,'closure':receipt},sort_keys=True))
"""


def main() -> None:
    destination = ROOT / "retrieved-training-v1"
    receipt_path = ROOT / "training-physical-closure-v1.json"
    error_path = ROOT / "training-collector-error-v2.json"
    if destination.exists() or receipt_path.exists() or error_path.exists():
        raise FileExistsError("training collection output already exists")
    manifest = json.loads((ROOT / "upload-manifest-v1.json").read_bytes())
    files = manifest.get("files")
    if not isinstance(files, dict):
        raise ValueError("upload manifest inventory changed")
    installed = {name: value["sha256"] for name, value in files.items()}
    try:
        response = operate.transport()._remote_python(
            "h100",
            REMOTE_CHECK,
            [str(operate.REMOTE), json.dumps(installed)],
            timeout=600,
        )
    except BaseException as error:
        failure = error

        def bounded(name: str) -> str | None:
            value = getattr(failure, name, None)
            if value is None:
                return None
            if isinstance(value, bytes):
                value = value.decode("utf8", errors="replace")
            return str(value)[-65536:]

        with error_path.open("x") as stream:
            json.dump(
                {
                    "schema": "olmo-granite-coverage-extension-training-collector-error/v2",
                    "error_type": type(failure).__name__,
                    "returncode": getattr(failure, "returncode", None),
                    "stdout_tail": bounded("stdout"),
                    "stderr_tail": bounded("stderr"),
                    "collector_sha256": sha256(Path(__file__)),
                    **FLAGS,
                },
                stream,
                indent=2,
                sort_keys=True,
                allow_nan=False,
            )
            stream.write("\n")
        raise RuntimeError(f"remote closure failed; see {error_path}") from None
    payload = json.loads(response.stdout)
    if set(payload) != {"files", "closure"} or set(payload["files"]) != set(
        payload["closure"]["files"]
    ):
        raise ValueError("remote closure transport inventory changed")
    destination.mkdir()
    for name, content in payload["files"].items():
        path = destination / name
        if not path.resolve().is_relative_to(destination.resolve()):
            raise ValueError("metadata path escaped")
        path.parent.mkdir(parents=True, exist_ok=True)
        raw = content.encode("utf8")
        expected = payload["closure"]["files"][name]
        if (
            len(raw) != expected["bytes"]
            or hashlib.sha256(raw).hexdigest() != expected["sha256"]
        ):
            raise ValueError("metadata transport changed")
        with path.open("xb") as stream:
            stream.write(raw)
    receipt = payload["closure"]
    receipt["collector_sha256"] = sha256(Path(__file__))
    with receipt_path.open("x") as stream:
        json.dump(receipt, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    print(
        json.dumps(
            {"verdict": receipt["verdict"], "files": len(receipt["files"])},
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
