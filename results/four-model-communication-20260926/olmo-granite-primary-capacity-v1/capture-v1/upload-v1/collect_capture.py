"""Collect primary-capacity capture metadata and close all 64 new H DEV tensors."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import base64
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
from typing import Any, Mapping, Sequence


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import operate_capture as operate  # pyright: ignore[reportMissingImports]  # noqa: E402

ROOT = operate.ROOT
CLAIM = ROOT / "capture-collector-once.claim"


FLAGS = {
    "quality_certified": False,
    "qualification_allowed": False,
    "route_qualified": False,
    "promotion_allowed": False,
    "winner_selected": False,
}
CUDA_CONTRACT = {
    "gpu_uuid": "GPU-884d201e-f9b6-7c1f-7dce-0fed92e25b2e",
    "device": "cuda:0",
    "protected_pid": 68068,
    "minimum_free_bytes": 50 << 30,
    "allocator_limit_bytes": 42 << 30,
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


def validate_endpoint_stat_anchor(
    endpoint: Mapping[str, Any],
    accepted: Mapping[str, Any],
    observed: Mapping[str, Any],
) -> None:
    if (
        set(endpoint) != {"path", "bytes", "sha256"}
        or set(accepted) != {"path", "bytes", "device", "inode", "mtime_ns"}
        or set(observed) != {"path", "bytes", "device", "inode", "mtime_ns"}
        or accepted != observed
        or accepted["path"] != endpoint["path"]
        or accepted["bytes"] != endpoint["bytes"]
    ):
        raise ValueError("accepted training endpoint stat changed")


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
        != "olmo-granite-primary-capacity-source-combined-manifest/v1"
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
        if row.get("provenance") == "primary_capacity_fresh_dev_source_capture"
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
from concurrent.futures import ThreadPoolExecutor
import base64,fcntl,hashlib,json,math,os,pathlib,signal,subprocess,sys,time,types
root=pathlib.Path(sys.argv[1]); installed=json.loads(sys.argv[2]); code=root/'code-v1'; parent=root/'attempt-v1'; run=parent/'run-v1'
config_path=code/'protocol-h100-v1.json'; FLAGS={'quality_certified':False,'qualification_allowed':False,'route_qualified':False,'promotion_allowed':False,'winner_selected':False}
def deadline(_signum,_frame): raise TimeoutError('physical closure exceeded 600 seconds')
signal.signal(signal.SIGALRM,deadline); signal.alarm(600)
snapshots={}
def snapshot(path):
 path=pathlib.Path(path)
 if path in snapshots:return snapshots[path]
 descriptor=os.open(path,os.O_RDONLY|getattr(os,'O_NOFOLLOW',0))
 try:
  before=os.fstat(descriptor)
  if not __import__('stat').S_ISREG(before.st_mode):raise RuntimeError('nonregular path: '+str(path))
  chunks=[]
  while True:
   block=os.read(descriptor,8<<20)
   if not block:break
   chunks.append(block)
  raw=b''.join(chunks);after=os.fstat(descriptor);current=path.lstat();identity=lambda value:(value.st_dev,value.st_ino,value.st_size,value.st_mtime_ns)
  if identity(before)!=identity(after) or identity(after)!=identity(current) or len(raw)!=after.st_size:raise RuntimeError('file changed: '+str(path))
  snapshots[path]=raw;return raw
 finally:os.close(descriptor)
def sha(path):return hashlib.sha256(snapshot(path)).hexdigest()
def bind(path):
 raw=snapshot(path);return {'path':str(path),'bytes':len(raw),'sha256':hashlib.sha256(raw).hexdigest()}
def stat(path):
 value=path.lstat()
 if path.is_symlink() or not path.is_file(): raise RuntimeError('nonregular path: '+str(path))
 return {'path':str(path),'bytes':value.st_size,'device':value.st_dev,'inode':value.st_ino,'mtime_ns':value.st_mtime_ns}
def bind_live(path):
 descriptor=os.open(path,os.O_RDONLY|getattr(os,'O_NOFOLLOW',0))
 try:
  before=os.fstat(descriptor);h=hashlib.sha256()
  if not __import__('stat').S_ISREG(before.st_mode):raise RuntimeError('nonregular tensor: '+str(path))
  while True:
   block=os.read(descriptor,8<<20)
   if not block:break
   h.update(block)
  after=os.fstat(descriptor);current=path.lstat();identity=lambda value:(value.st_dev,value.st_ino,value.st_size,value.st_mtime_ns)
  if identity(before)!=identity(after) or identity(after)!=identity(current):raise RuntimeError('tensor changed during hash: '+str(path))
  return {'path':str(path),'bytes':after.st_size,'sha256':h.hexdigest()}
 finally:os.close(descriptor)
def read(path):
 value=json.loads(snapshot(path))
 if not isinstance(value,dict): raise RuntimeError('metadata object changed: '+str(path))
 return value
def lines(path):return [json.loads(line) for line in snapshot(path).splitlines() if line]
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
def manifest(value,label):
 exact(value,{'tensor_count','finite','tensors','manifest_sha256'},label); body={key:value[key] for key in ('tensor_count','finite','tensors')}
 if value['finite'] is not True or value['tensor_count']!=len(value['tensors']) or value['manifest_sha256']!=canonical(body): raise RuntimeError(label+' digest changed')
 for row in value['tensors']:
  if set(row)!={'name','shape','count','dtype','device','native_sha256','finite'} or row['finite'] is not True or len(row['native_sha256'])!=64: raise RuntimeError(label+' tensor changed')
for name,want in installed.items():
 path=code/name
 if path.is_symlink() or not path.is_file() or sha(path)!=want: raise RuntimeError('installed file changed: '+name)
config=read(config_path); config_sha=sha(config_path)
phase_path=code/'capture_phase.py';phase=types.ModuleType('primary_capacity_capture_phase_collector');phase.__file__=str(phase_path);sys.modules[phase.__name__]=phase;exec(compile(snapshot(phase_path),str(phase_path),'exec'),phase.__dict__);phase.validate_config(config);phase_inputs=phase.load_inputs(config)
top={'schema','worker_id','seed','helpers','code','manifest','proposal','proposal_review','fresh_dev_cases','fresh_dev_acceptance','training_config','training_acceptance','training_result','training_physical_closure','model','capture','tensor_budget','cuda','lock','output_root','timeout_seconds','inner_timeout_seconds','flags'}
if (set(config)!=top or config['schema']!='olmo-granite-primary-capacity-source-capture-config/v1' or config['worker_id']!='h100' or config['seed']!=2026100222 or config['timeout_seconds']!=600 or config['inner_timeout_seconds']!=480 or config['flags']!=FLAGS): raise RuntimeError('config contract changed')
cuda=config['cuda']; capture=config['capture']
if (config['output_root']!=str(parent) or config['model']!={'alias':'olmo2','identity':'allenai/OLMo-2-1124-7B-Instruct@470b1fba1ae01581f270116362ee4aa1b97f4c84','artifact_manifest_sha256':'450cd11eddc2eaf4285a0b89c58f5588bd348bef68ea0c53aef4c8f69e023400','load_dtype':'float16','execution_dtype':'float32'}
 or set(capture)!={'total_cases','training_cases','dev_cases','reused_cases','new_cases','content_dtype','source_only','scored_tokens','total_source_tokens','total_raw_bytes','new_source_tokens','new_raw_bytes','dev_prefix_preprocessing_allowed','dev_continuation_or_target_forward_allowed','recipient_forward_allowed'}
 or any(capture.get(key)!=value for key,value in {'total_cases':64,'training_cases':0,'dev_cases':64,'reused_cases':0,'new_cases':64,'content_dtype':'float32','source_only':True,'scored_tokens':64,'dev_prefix_preprocessing_allowed':True,'dev_continuation_or_target_forward_allowed':False,'recipient_forward_allowed':False}.items())
 or capture.get('total_source_tokens')!=25331 or capture.get('new_source_tokens')!=25331 or capture.get('total_raw_bytes')!=26561478656 or capture.get('new_raw_bytes')!=26561478656 or type(capture.get('total_source_tokens')) is not int or capture['total_source_tokens']<=0 or type(capture.get('total_raw_bytes')) is not int or capture['total_raw_bytes']<=0
 or set(config['tensor_budget'])!={'new_files','new_bytes_maximum','serialized_bytes_maximum','disk_reserve_bytes'} or config['tensor_budget']['new_files']!=64 or config['tensor_budget']['new_bytes_maximum']!=64<<30 or config['tensor_budget']['serialized_bytes_maximum']!=29351844250 or config['tensor_budget']['disk_reserve_bytes']!=30<<30
 or config['lock']!={'path':'/home/ubuntu/model-mesh-20260926/.counterfactual-cuda-fp32.lock','device':64769,'inode':30718008}
 or cuda!={'gpu_uuid':'GPU-884d201e-f9b6-7c1f-7dce-0fed92e25b2e','device':'cuda:0','protected_pid':68068,'minimum_free_bytes':50<<30,'allocator_limit_bytes':42<<30,'process_ceiling_bytes':43<<30,'minimum_host_available_bytes':64<<30,'process_rss_ceiling_bytes':64<<30,'disk_reserve_bytes':30<<30}): raise RuntimeError('fixed capture contract changed')
for key in ('fresh_dev_cases','fresh_dev_acceptance','training_config','training_acceptance','training_result','training_physical_closure','manifest','proposal','proposal_review'): check_binding(config[key],pathlib.Path(config[key]['path']))
for group in ('helpers','code'):
 for value in config[group].values(): check_binding(value,pathlib.Path(value['path']))
dispatch=read(parent/'dispatch.json'); monitor=read(parent/'monitor-launch.json'); launch=read(parent/'launch.json'); end=read(parent/'exit.json'); runrow=read(run/'RUN.json'); work=read(run/'WORK-COMPLETE.json'); result=read(run/'result.json')
for label,row in (('dispatch',dispatch),('monitor',monitor),('launch',launch),('exit',end),('run',runrow),('work',work),('result',result)): flags(row,label)
exact(dispatch,{'schema','monitor_pid','unix','config_sha256','output',*FLAGS},'dispatch'); exact(monitor,{*dispatch,'arguments'},'monitor')
exact(launch,{'pid','monitor_pid','started_unix','timeout_seconds','config_sha256','cublas_workspace_config',*FLAGS},'launch'); exact(end,{*launch,'finished_unix','returncode','timed_out','signals_received','signals_sent','child_reaped'},'exit')
exact(runrow,{'schema','pid','started_unix','config_sha256',*FLAGS},'RUN'); exact(work,{'schema','pid','completed_unix','config_sha256','result',*FLAGS},'WORK')
if (dispatch['schema']!='olmo-granite-primary-capacity-source-capture-dispatch/v1' or monitor['schema']!='olmo-granite-primary-capacity-source-capture-monitor-launch/v1' or runrow['schema']!='olmo-granite-primary-capacity-source-capture-run/v1' or work['schema']!='olmo-granite-primary-capacity-source-capture-work-complete/v1'
 or dispatch['output']!=str(run) or monitor['output']!=str(run) or not dispatch['config_sha256']==monitor['config_sha256']==launch['config_sha256']==runrow['config_sha256']==work['config_sha256']==config_sha
 or type(launch['pid']) is not int or type(launch['monitor_pid']) is not int or launch['pid']<=0 or launch['monitor_pid']<=0 or launch['pid']==launch['monitor_pid'] or not dispatch['monitor_pid']==monitor['monitor_pid']==launch['monitor_pid'] or not launch['pid']==end['pid']==runrow['pid']==work['pid'] or any(end.get(key)!=value for key,value in launch.items()) or launch['timeout_seconds']!=600 or launch['cublas_workspace_config']!=':4096:8' or end['returncode']!=0 or end['timed_out'] is not False or end['signals_received']!=[] or end['signals_sent']!=[] or end['child_reaped'] is not True or work['result']!=bind(run/'result.json')): raise RuntimeError('lifecycle changed')
times=[dispatch['unix'],monitor['unix'],launch['started_unix'],runrow['started_unix'],work['completed_unix'],end['finished_unix']]
if any(not finite(value) or value<=0 for value in times) or dispatch['unix']!=monitor['unix'] or dispatch['unix']>launch['started_unix'] or launch['started_unix']>runrow['started_unix'] or runrow['started_unix']>work['completed_unix'] or work['completed_unix']>end['finished_unix']: raise RuntimeError('lifecycle chronology changed')
for name in ('FAILED.json','primary-error.json','cleanup-error.json'):
 if (run/name).exists(): raise RuntimeError('failure marker present: '+name)
if (parent/'error.json').exists(): raise RuntimeError('launcher failure marker present')
input_keys=('fresh_dev_cases','fresh_dev_acceptance','training_config','training_acceptance','training_result','training_physical_closure','proposal','proposal_review')
result_keys={'schema','config_sha256','total_cases','training_cases','dev_cases','reused_cases','new_cases','new_bytes','runtime_seconds','source_only','source_model_loaded_then_cleaned','target_model_loaded','training_performed','dev_continuation_or_target_forward_performed','recipient_forward_performed','model_frozen',*input_keys,'admission','storage_admission','runtime_controls','parameter_before','parameter_after','resources','timings','new_captures','combined_manifest','captures_frozen','tensor_inventory','cleanup','strict_zero',*FLAGS}
exact(result,result_keys,'result')
if (result['schema']!='olmo-granite-primary-capacity-source-capture-result/v1' or result['config_sha256']!=config_sha or result['total_cases']!=64 or result['training_cases']!=0 or result['dev_cases']!=64 or result['reused_cases']!=0 or result['new_cases']!=64 or not finite(result['runtime_seconds']) or result['runtime_seconds']<=0 or result['source_only'] is not True or result['source_model_loaded_then_cleaned'] is not True or result['target_model_loaded'] is not False or result['training_performed'] is not False or result['dev_continuation_or_target_forward_performed'] is not False or result['recipient_forward_performed'] is not False or result['model_frozen'] is not True or result['strict_zero'] is not True): raise RuntimeError('result contract changed')
for key in input_keys:
 if result[key]!=config[key]: raise RuntimeError('result input binding changed: '+key)
bound={'admission':'admission.json','storage_admission':'storage-admission.json','runtime_controls':'runtime-controls.json','parameter_before':'parameter-before.json','parameter_after':'parameter-after.json','resources':'resources.jsonl','timings':'source/timings.json','new_captures':'source/new-captures.jsonl','combined_manifest':'source/combined-manifest.json','captures_frozen':'source/SOURCE-CAPTURES-FROZEN.json','tensor_inventory':'tensor-inventory.json','cleanup':'source-cleanup.json'}
for key,name in bound.items(): check_binding(result[key],run/name)
data=phase_inputs['fresh_dev_cases']; ordered=data.get('validation_ids'); rows=data.get('validation_cases'); indexed={row.get('id'):row for row in rows or []}
if (data.get('schema')!='olmo-granite-primary-capacity-cases/v1' or not isinstance(ordered,list) or not isinstance(rows,list) or len(ordered)!=64 or len(rows)!=64 or len(set(ordered))!=64 or set(ordered)!=set(indexed) or data.get('validation_order_sha256')!=canonical(ordered) or any(row.get('study_split')!='candidate_validation' for row in rows) or len({row.get('article_sha256') for row in rows})!=64): raise RuntimeError('frozen H DEV data changed')
for bucket in ('approximately-256','approximately-512'):
 for quartile in ('q1','q2','q3','q4'):
  if sum(row.get('prefix_bucket')==bucket and row.get('granite_prefix_quantile_stratum')==quartile for row in rows)!=8: raise RuntimeError('fresh DEV bucket/quartile balance changed')
total_tokens=sum(indexed[case]['render_checks']['olmo2']['prefix_tokens'] for case in ordered)
if (capture['total_source_tokens']!=total_tokens or capture['total_raw_bytes']!=total_tokens*32*8192*4 or config['tensor_budget']['serialized_bytes_maximum']!=data.get('storage_projection',{}).get('source_serialized_bytes_maximum') or data.get('storage_projection',{}).get('source_capture_files')!=64 or data.get('source_prefix_tokens_total')!=25331 or data.get('projected_source_capture_raw_bytes')!=26561478656): raise RuntimeError('capture capacity arithmetic changed')
fresh=phase_inputs['fresh_dev_acceptance']; accepted=phase_inputs['training_acceptance']; train=phase_inputs['training_result']; physical=phase_inputs['training_physical_closure']
for label,row in (('fresh acceptance',fresh),('training acceptance',accepted),('training result',train),('training physical',physical)): flags(row,label)
combined=read(run/'source/combined-manifest.json'); flags(combined,'combined manifest'); records=combined.get('records')
exact(combined,{'schema','records','case_ids_sha256','total_cases','training_cases','dev_cases','reused_cases','new_cases','new_bytes','historical_files_rehashed','new_file_hashes_computed_once','source_model','content_dtype','source_only','dev_continuation_or_target_forward_performed','recipient_forward_performed',*FLAGS},'combined manifest')
if (combined['schema']!='olmo-granite-primary-capacity-source-combined-manifest/v1' or combined['case_ids_sha256']!=canonical(ordered) or combined['total_cases']!=64 or combined['training_cases']!=0 or combined['dev_cases']!=64
 or combined['reused_cases']!=0 or combined['new_cases']!=64 or combined['historical_files_rehashed']!=0 or combined['new_file_hashes_computed_once']!=64
 or combined['source_model']!=config['model'] or combined['content_dtype']!='float32' or combined['source_only'] is not True or combined['dev_continuation_or_target_forward_performed'] is not False or combined['recipient_forward_performed'] is not False
 or not isinstance(records,list) or [row.get('case_id') for row in records]!=ordered): raise RuntimeError('combined manifest changed')
new=[]
for order_index,(case_id,row) in enumerate(zip(ordered,records)):
 flags(row,'capture row'); case=indexed[case_id]
 keys={'case_id','order_index','study_split','provenance','file','stat_identity','shape','dtype','article_sha256','source_model_identity','source_artifact_manifest_sha256','source_geometry','render_check','prefix_ids_sha256','source_only_trace','prefill_proof','content_hash_computed_once_at_finalization',*FLAGS}
 if set(row)!=keys: raise RuntimeError('capture row keys changed')
 expected_render=case['render_checks']['olmo2']; trace=row.get('source_only_trace'); proof=row.get('prefill_proof'); geometry=row.get('source_geometry'); regions=None if not isinstance(geometry,dict) else geometry.get('regions')
 if (row.get('case_id')!=case_id or row.get('order_index')!=order_index or row.get('study_split')!=case['study_split'] or row.get('article_sha256')!=case['article_sha256']
  or row.get('shape')!=[32,expected_render['prefix_tokens'],8192] or row.get('dtype')!='torch.float32' or row.get('render_check')!=expected_render
  or row.get('prefix_ids_sha256')!=expected_render['prefix_ids']['sha256'] or row.get('source_model_identity')!=config['model']['identity']
  or row.get('source_artifact_manifest_sha256')!=config['model']['artifact_manifest_sha256'] or row.get('provenance')!='primary_capacity_fresh_dev_source_capture'
  or row.get('content_hash_computed_once_at_finalization') is not True or not isinstance(trace,list) or len(trace)!=1 or not isinstance(proof,dict)): raise RuntimeError('capture row geometry changed')
 if (set(geometry or {})!={'schema_version','token_count','character_count','region_count','regions'} or geometry['schema_version']!='mesh-render-geometry/v1'
  or geometry['token_count']!=expected_render['prefix_tokens'] or geometry['region_count']!=1 or not isinstance(regions,list) or len(regions)!=1
  or regions[0].get('kind')!='semantic' or regions[0].get('name')!='document' or regions[0].get('char_start')!=0 or regions[0].get('char_end')!=geometry['character_count']
  or regions[0].get('added_points')!=[] or not isinstance(regions[0].get('token_pieces'),list) or len(regions[0]['token_pieces'])!=expected_render['prefix_tokens']
  or [piece.get('token') for piece in regions[0]['token_pieces']]!=list(range(expected_render['prefix_tokens']))): raise RuntimeError('source geometry changed')
 trace_row=trace[0]; trace_keys={'model_id','purpose','process_id','input_tokens','input_ids_sha256','cache_present','cache_seq_length','prefix_tokens_forwarded','generated_native_prefix','used_native_prefix','model_artifacts_sha256'}
 if (set(trace_row)!=trace_keys or trace_row['model_id']!='olmo2' or trace_row['purpose']!='source-prefix-capture' or trace_row['process_id']!=launch['pid']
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
if (frozen['schema']!='olmo-granite-primary-capacity-source-captures-frozen/v1' or frozen['manifest']!=bind(run/'source/combined-manifest.json') or frozen['new_manifest']!=bind(run/'source/new-captures.jsonl')
 or frozen['new_files']!=64 or frozen['new_bytes']!=combined['new_bytes'] or frozen['source_only'] is not True or frozen['target_model_loaded'] is not False or frozen['training_performed'] is not False
 or frozen['dev_continuation_or_target_forward_performed'] is not False or frozen['recipient_forward_performed'] is not False or not finite(frozen['frozen_unix']) or frozen['frozen_unix']<=0): raise RuntimeError('capture freeze changed')
inventory=read(run/'tensor-inventory.json'); flags(inventory,'tensor inventory')
if (inventory['schema']!='olmo-granite-primary-capacity-source-tensor-inventory/v1' or inventory['records']!=[{'case_id':row['case_id'],'file':row['file']} for row in new]
 or inventory['files']!=64 or inventory['bytes']!=sum(row['file']['bytes'] for row in new) or inventory['new_content_hashes_computed_once_at_finalization'] is not True
 or inventory['historical_content_rehashed'] is not False or inventory['bytes']!=combined['new_bytes'] or result['new_bytes']!=inventory['bytes']
 or inventory['bytes']>config['tensor_budget']['serialized_bytes_maximum'] or inventory['bytes']>config['tensor_budget']['new_bytes_maximum']): raise RuntimeError('tensor inventory changed')
before=read(run/'parameter-before.json'); after=read(run/'parameter-after.json'); manifest(before,'model before'); manifest(after,'model after')
if before!=after: raise RuntimeError('source model changed')
cleanup=read(run/'source-cleanup.json')
if set(cleanup)!={'allocated_bytes','reserved_bytes','strict_zero'} or cleanup.get('strict_zero') is not True or cleanup.get('allocated_bytes')!=0 or cleanup.get('reserved_bytes')!=0: raise RuntimeError('strict cleanup changed')
controls=read(run/'runtime-controls.json'); flags(controls,'runtime controls')
exact(controls,{'schema','seed','cuda_seeded','cublas_workspace_config','cuda_visible_devices','deterministic_algorithms','matmul_allow_tf32','cudnn_allow_tf32','allocator_limit_bytes','device_total_memory',*FLAGS},'runtime controls')
if (controls['schema']!='olmo-granite-primary-capacity-source-runtime-controls/v1' or controls['seed']!=2026100222 or controls['cuda_seeded'] is not True
 or controls['cublas_workspace_config']!=':4096:8' or controls['cuda_visible_devices']!=config['cuda']['gpu_uuid'] or controls['deterministic_algorithms'] is not True
 or controls['matmul_allow_tf32'] is not False or controls['cudnn_allow_tf32'] is not False or controls['allocator_limit_bytes']!=config['cuda']['allocator_limit_bytes']
 or type(controls['device_total_memory']) is not int or controls['device_total_memory']<=config['cuda']['allocator_limit_bytes']): raise RuntimeError('runtime controls changed')
cuda=config['cuda']; admission=read(run/'admission.json')
exact(admission,{'schema','gpu','host_memory','processes','own_bytes','free_disk_bytes','unix'},'admission')
owners={row['pid'] for row in admission['processes']}
if (set(admission['gpu'])!={'uuid','free_bytes','total_bytes'} or set(admission['host_memory'])!={'available_bytes','process_rss_bytes'}
 or any(set(row)!={'pid','used_bytes'} or type(row['pid']) is not int or type(row['used_bytes']) is not int or row['used_bytes']<0 for row in admission['processes'])
 or admission['schema']!='olmo-granite-primary-capacity-source-capture-admission/v1' or cuda['protected_pid'] not in owners or not owners<={cuda['protected_pid'],launch['pid']}
 or len(owners)!=len(admission['processes']) or any(row['pid']<=0 for row in admission['processes']) or type(admission['own_bytes']) is not int or admission['own_bytes']<0 or admission['own_bytes']>cuda['process_ceiling_bytes'] or admission['own_bytes']!=sum(row['used_bytes'] for row in admission['processes'] if row['pid']==launch['pid']) or admission['gpu']['uuid']!=cuda['gpu_uuid'] or any(type(admission['gpu'].get(key)) is not int or admission['gpu'][key]<0 for key in ('free_bytes','total_bytes')) or admission['gpu']['total_bytes']<=0 or admission['gpu']['free_bytes']>admission['gpu']['total_bytes'] or any(type(admission['host_memory'].get(key)) is not int or admission['host_memory'][key]<0 for key in ('available_bytes','process_rss_bytes')) or type(admission['free_disk_bytes']) is not int or admission['free_disk_bytes']<0
 or admission['gpu']['free_bytes']<cuda['minimum_free_bytes'] or admission['host_memory']['available_bytes']<cuda['minimum_host_available_bytes']
 or admission['host_memory']['process_rss_bytes']>cuda['process_rss_ceiling_bytes'] or admission['free_disk_bytes']<cuda['disk_reserve_bytes']
 or not finite(admission['unix']) or admission['unix']<runrow['started_unix']): raise RuntimeError('admission changed')
storage=read(run/'storage-admission.json'); flags(storage,'storage admission')
exact(storage,{'schema','new_bytes_maximum','reserve_bytes','free_bytes','passed',*FLAGS},'storage admission')
if (storage['schema']!='olmo-granite-primary-capacity-source-capture-storage-admission/v1' or storage['new_bytes_maximum']!=config['tensor_budget']['serialized_bytes_maximum']
 or storage['reserve_bytes']!=config['tensor_budget']['disk_reserve_bytes'] or storage['free_bytes']<storage['new_bytes_maximum']+storage['reserve_bytes'] or storage['passed'] is not True): raise RuntimeError('storage admission changed')
resources=lines(run/'resources.jsonl'); previous_resource_unix=admission['unix']; expected=['source-model-loaded',*[f'source-{value}-before-write' for value in range(1,65)],'source-captures-frozen']
if [row.get('stage') for row in resources]!=expected: raise RuntimeError('resource stages changed')
for row in resources:
 exact(row,{'stage','gpu','host_memory','processes','own_bytes','free_disk_bytes','unix','allocated_bytes','reserved_bytes','peak_allocated_bytes','peak_reserved_bytes'},'resource row')
 if (set(row['gpu'])!={'uuid','free_bytes','total_bytes'} or set(row['host_memory'])!={'available_bytes','process_rss_bytes'}
  or any(set(item)!={'pid','used_bytes'} or type(item['pid']) is not int or type(item['used_bytes']) is not int or item['used_bytes']<0 for item in row['processes'])
  or {item['pid'] for item in row['processes']}!={cuda['protected_pid'],launch['pid']} or row['own_bytes']>cuda['process_ceiling_bytes'] or row['host_memory']['process_rss_bytes']>cuda['process_rss_ceiling_bytes']
  or row['host_memory']['available_bytes']<cuda['minimum_host_available_bytes'] or row['free_disk_bytes']<cuda['disk_reserve_bytes'] or row['gpu']['uuid']!=cuda['gpu_uuid']
  or row['allocated_bytes']>cuda['allocator_limit_bytes'] or row['reserved_bytes']>cuda['allocator_limit_bytes'] or row['peak_allocated_bytes']>cuda['allocator_limit_bytes']
  or row['peak_reserved_bytes']>cuda['allocator_limit_bytes'] or any(type(row.get(key)) is not int or row[key]<0 for key in ('own_bytes','free_disk_bytes','allocated_bytes','reserved_bytes','peak_allocated_bytes','peak_reserved_bytes')) or not row['allocated_bytes']<=row['reserved_bytes']<=row['peak_reserved_bytes'] or row['allocated_bytes']>row['peak_allocated_bytes'] or not finite(row.get('unix')) or not runrow['started_unix']<=row['unix']<=work['completed_unix'] or row['unix']<previous_resource_unix or row['gpu']['total_bytes']!=admission['gpu']['total_bytes'] or row['gpu']['free_bytes']<0 or row['gpu']['free_bytes']>row['gpu']['total_bytes'] or row['own_bytes']!=sum(item['used_bytes'] for item in row['processes'] if item['pid']==launch['pid'])): raise RuntimeError('resource cap changed')
 previous_resource_unix=row['unix']
timings=read(run/'source/timings.json'); flags(timings,'timings')
exact(timings,{'schema','model_load_seconds','parameter_manifest_before_seconds','capture_seconds','parameter_manifest_after_seconds','total_seconds',*FLAGS},'timings')
if timings.get('schema')!='olmo-granite-primary-capacity-source-capture-timings/v1' or any(not finite(timings.get(key)) or timings[key]<=0 for key in ('model_load_seconds','capture_seconds','total_seconds')) or any(not finite(timings.get(key)) or timings[key]<0 for key in ('parameter_manifest_before_seconds','parameter_manifest_after_seconds')) or timings['total_seconds']<timings['model_load_seconds']+timings['capture_seconds']: raise RuntimeError('timings changed')
pids={launch['pid'],launch['monitor_pid']}
if len(pids)!=2 or any(pathlib.Path('/proc',str(pid)).exists() for pid in pids): raise RuntimeError('task still alive')
with pathlib.Path(config['lock']['path']).open('r') as lock:
 identity=os.fstat(lock.fileno())
 if (identity.st_dev,identity.st_ino)!=(config['lock']['device'],config['lock']['inode']): raise RuntimeError('lock changed')
 fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB); fcntl.flock(lock.fileno(),fcntl.LOCK_UN)
raw=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,used_gpu_memory','--format=csv,noheader,nounits'],text=True,timeout=15)
gpu_owners={int(parts[1].strip()) for line in raw.splitlines() if line.strip() for parts in [line.split(',')] if parts[0].strip()==cuda['gpu_uuid']}
if gpu_owners!={cuda['protected_pid']}: raise RuntimeError('GPU owner closure changed')
metadata={};metadata_bindings={}
for path in sorted(parent.rglob('*')):
 if path.is_symlink(): raise RuntimeError('symlink in output')
 if path.is_file() and path.suffix!='.pt':
  if path.suffix not in {'.json','.jsonl','.log'}: raise RuntimeError('unexpected output file')
  name=str(path.relative_to(parent)); raw=snapshot(path); metadata[name]=base64.b64encode(raw).decode('ascii'); metadata_bindings[name]={'path':str(path),'bytes':len(raw),'sha256':hashlib.sha256(raw).hexdigest()}
expected_metadata={'dispatch.json','monitor-launch.json','monitor.log','launch.json','run.log','exit.json','run-v1/RUN.json','run-v1/admission.json','run-v1/storage-admission.json','run-v1/runtime-controls.json','run-v1/resources.jsonl','run-v1/parameter-before.json','run-v1/parameter-after.json','run-v1/source-cleanup.json','run-v1/tensor-inventory.json','run-v1/result.json','run-v1/WORK-COMPLETE.json','run-v1/source/new-captures.jsonl','run-v1/source/combined-manifest.json','run-v1/source/SOURCE-CAPTURES-FROZEN.json','run-v1/source/timings.json'}
if set(metadata)!=expected_metadata or sum(value['bytes'] for value in metadata_bindings.values())>256*1024*1024: raise RuntimeError('metadata inventory changed')
expected_tensors={pathlib.Path(row['file']['path']).resolve() for row in new}; observed_tensors={path.resolve() for path in parent.rglob('*.pt') if path.is_file() and not path.is_symlink()}
if len(expected_tensors)!=64 or observed_tensors!=expected_tensors: raise RuntimeError('physical tensor inventory changed')
arms=('fixed_primary_control','independent_rank64_treatment'); endpoints=physical.get('endpoints'); accepted_endpoint_stats=physical.get('endpoint_stats')
if (not isinstance(endpoints,dict) or set(endpoints)!=set(arms) or not isinstance(accepted_endpoint_stats,dict) or set(accepted_endpoint_stats)!=set(arms)): raise RuntimeError('accepted training endpoint inventory changed')
endpoint_stats={}
for arm in arms:
 endpoint=endpoints[arm]; accepted_endpoint_stat=accepted_endpoint_stats[arm]; endpoint_path=pathlib.Path(endpoint.get('path','')) if isinstance(endpoint,dict) else pathlib.Path('')
 if (not isinstance(endpoint,dict) or set(endpoint)!={'path','bytes','sha256'} or len(endpoint.get('sha256',''))!=64 or not isinstance(accepted_endpoint_stat,dict) or set(accepted_endpoint_stat)!={'path','bytes','device','inode','mtime_ns'} or endpoint_path.is_symlink() or not endpoint_path.is_file()): raise RuntimeError('accepted training endpoint binding changed')
 observed=stat(endpoint_path)
 if observed!=accepted_endpoint_stat or observed['path']!=endpoint['path'] or observed['bytes']!=endpoint['bytes']: raise RuntimeError('accepted training endpoint stat changed')
 endpoint_stats[arm]=observed
claim_path=root/'capture-collector-once.claim'
claim_descriptor=os.open(claim_path,os.O_WRONLY|os.O_CREAT|os.O_EXCL|getattr(os,'O_NOFOLLOW',0),0o644)
try:
 claim_raw=(json.dumps({'schema':'olmo-granite-primary-capacity-source-capture-remote-collector-claim/v1','config_sha256':config_sha,'collector_sha256':installed['collect_capture.py'],'started_unix':time.time(),**FLAGS},sort_keys=True)+'\n').encode();view=memoryview(claim_raw);offset=0
 while offset<len(view):
  count=os.write(claim_descriptor,view[offset:])
  if count<=0:raise RuntimeError('remote claim write made no progress')
  offset+=count
 os.fsync(claim_descriptor)
finally:os.close(claim_descriptor)
remote_claim=bind(claim_path)
print(json.dumps({'phase':'prehash-metadata-validated'}),file=sys.stderr,flush=True)
def observe(row):
 path=pathlib.Path(row['file']['path'])
 if path.is_symlink() or not path.is_file(): raise RuntimeError('new source tensor is not regular: '+str(path))
 if stat(path)!=row['stat_identity']: raise RuntimeError('new source tensor stat changed: '+str(path))
 value=bind_live(path)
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
if {arm:stat(pathlib.Path(endpoints[arm]['path'])) for arm in arms}!=endpoint_stats: raise RuntimeError('training endpoint changed during closure')
receipt={'schema':'olmo-granite-primary-capacity-source-capture-physical-closure/v1','verdict':'PASS_PRIMARY_CAPACITY_SOURCE_CAPTURE_PHYSICAL_CLOSURE','unix':time.time(),'config':bind(config_path),'result':bind(run/'result.json'),'work':bind(run/'WORK-COMPLETE.json'),'exit':bind(parent/'exit.json'),'installed':installed,'collection_claim':remote_claim,'prehash_metadata_validated':True,'new_tensor_files_rehashed':64,'new_tensor_bytes_rehashed':inventory['bytes'],'new_tensor_bindings':new_bindings,'new_tensor_stat_identities':[row['stat_identity'] for row in new],'training_endpoints_statted':2,'training_endpoint_stats':endpoint_stats,'training_endpoints_rehashed':0,'historical_files_rehashed':0,'historical_files_copied':0,'historical_files_transported':0,'task_pids_absent':sorted(pids),'original_lock_released':True,'protected_pid_present':cuda['protected_pid'],'strict_zero_cleanup':True,'contains_tensors':False,'files':metadata_bindings,**FLAGS}
signal.alarm(0)
print(json.dumps({'files':metadata,'closure':receipt},sort_keys=True))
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


def write_all(descriptor: int, raw: bytes) -> None:
    view = memoryview(raw)
    written = 0
    while written < len(view):
        count = os.write(descriptor, view[written:])
        if count <= 0:
            raise OSError("metadata write made no progress")
        written += count
    os.fsync(descriptor)
    if os.fstat(descriptor).st_size != len(raw):
        raise OSError("metadata write length changed")


def validate_local_claim(raw: bytes) -> None:
    value = json.loads(raw)
    if (
        not isinstance(value, Mapping)
        or set(value) != {"schema", "pid", "started_unix", "collector_sha256", *FLAGS}
        or value.get("schema")
        != "olmo-granite-primary-capacity-source-capture-collector-claim/v1"
        or type(value.get("pid")) is not int
        or value["pid"] <= 0
        or not isinstance(value.get("started_unix"), (int, float))
        or isinstance(value["started_unix"], bool)
        or not math.isfinite(value["started_unix"])
        or value["started_unix"] <= 0
        or value.get("collector_sha256") != sha256(Path(__file__))
        or any(value.get(key) is not expected for key, expected in FLAGS.items())
    ):
        raise ValueError("capture collector claim changed")


def publish_exclusive(path: Path, raw: bytes) -> None:
    temporary: Path | None = None
    linked = False
    try:
        with tempfile.NamedTemporaryFile("wb", dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            write_all(stream.fileno(), raw)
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
        raise FileExistsError(f"capture metadata destination exists: {destination}")
    staging = Path(
        tempfile.mkdtemp(dir=destination.parent, prefix=".capture-metadata-")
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
                write_all(descriptor, raw)
            finally:
                os.close(descriptor)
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
            raise RuntimeError("published capture metadata tree was replaced")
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
        rename_directory_exclusive(quarantine, destination)
        fsync_directory(destination.parent)
        raise RuntimeError("refusing to remove unowned capture metadata tree")
    shutil.rmtree(quarantine)
    fsync_directory(destination.parent)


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
        or {"capture_phase.py", "launch_capture.py", "protocol-h100-v1.json"}
        - set(files)
    ):
        raise ValueError("upload manifest inventory changed")
    installed: dict[str, str] = {}
    for name, value in files.items():
        path = stage / name
        content = read_regular(path)
        expected = raw_binding(remote_code / name, content)
        if (
            Path(name).name != name
            or not isinstance(value, Mapping)
            or dict(value) != expected
        ):
            raise ValueError("upload manifest member changed")
        installed[name] = expected["sha256"]
    if {path.name for path in stage.iterdir()} != set(files) or any(
        not path.is_file() or path.is_symlink() for path in stage.iterdir()
    ):
        raise ValueError("local staged inventory changed")
    return installed


def expected_metadata_inventory() -> set[str]:
    return {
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


def valid_stat(value: Any) -> bool:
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
        "collection_claim",
        "prehash_metadata_validated",
        "new_tensor_files_rehashed",
        "new_tensor_bytes_rehashed",
        "new_tensor_bindings",
        "new_tensor_stat_identities",
        "training_endpoints_statted",
        "training_endpoint_stats",
        "training_endpoints_rehashed",
        "historical_files_rehashed",
        "historical_files_copied",
        "historical_files_transported",
        "task_pids_absent",
        "original_lock_released",
        "protected_pid_present",
        "strict_zero_cleanup",
        "contains_tensors",
        "files",
        *FLAGS,
    }
    if (
        not isinstance(transported, dict)
        or not isinstance(receipt, dict)
        or set(receipt) != closure_keys
        or set(transported) != expected_metadata_inventory()
        or set(receipt.get("files", {})) != expected_metadata_inventory()
        or receipt.get("schema")
        != "olmo-granite-primary-capacity-source-capture-physical-closure/v1"
        or receipt.get("verdict")
        != "PASS_PRIMARY_CAPACITY_SOURCE_CAPTURE_PHYSICAL_CLOSURE"
        or receipt.get("installed") != dict(installed)
        or receipt.get("prehash_metadata_validated") is not True
        or receipt.get("new_tensor_files_rehashed") != 64
        or receipt.get("training_endpoints_statted") != 2
        or receipt.get("training_endpoints_rehashed") != 0
        or receipt.get("historical_files_rehashed") != 0
        or receipt.get("historical_files_copied") != 0
        or receipt.get("historical_files_transported") != 0
        or receipt.get("original_lock_released") is not True
        or receipt.get("protected_pid_present") != 68068
        or receipt.get("strict_zero_cleanup") is not True
        or receipt.get("contains_tensors") is not False
        or any(receipt.get(key) is not value for key, value in FLAGS.items())
    ):
        raise ValueError("capture physical closure changed")
    claim = receipt.get("collection_claim")
    if (
        not isinstance(claim, Mapping)
        or set(claim) != {"path", "bytes", "sha256"}
        or claim.get("path") != str(remote_root / "capture-collector-once.claim")
        or type(claim.get("bytes")) is not int
        or claim["bytes"] <= 0
        or not isinstance(claim.get("sha256"), str)
        or len(claim["sha256"]) != 64
    ):
        raise ValueError("capture collection claim changed")
    if (
        not isinstance(receipt.get("unix"), (int, float))
        or isinstance(receipt["unix"], bool)
        or not math.isfinite(receipt["unix"])
        or receipt["unix"] <= 0
    ):
        raise ValueError("capture closure time changed")
    pids = receipt.get("task_pids_absent")
    if (
        not isinstance(pids, list)
        or len(pids) != 2
        or any(type(pid) is not int or pid <= 0 for pid in pids)
        or len(set(pids)) != 2
    ):
        raise ValueError("capture task PID closure changed")
    arms = {"fixed_primary_control", "independent_rank64_treatment"}
    endpoint_stats = receipt.get("training_endpoint_stats")
    if (
        not isinstance(endpoint_stats, Mapping)
        or set(endpoint_stats) != arms
        or not all(valid_stat(value) for value in endpoint_stats.values())
    ):
        raise ValueError("training endpoint stat closure changed")
    bindings = receipt.get("new_tensor_bindings")
    tensor_stats = receipt.get("new_tensor_stat_identities")
    if (
        not isinstance(bindings, list)
        or len(bindings) != 64
        or any(
            not isinstance(value, Mapping)
            or set(value) != {"path", "bytes", "sha256"}
            or type(value["bytes"]) is not int
            or value["bytes"] <= 0
            or not isinstance(value["sha256"], str)
            or len(value["sha256"]) != 64
            for value in bindings
        )
        or receipt.get("new_tensor_bytes_rehashed")
        != sum(value["bytes"] for value in bindings)
        or not isinstance(tensor_stats, list)
        or len(tensor_stats) != 64
        or any(not valid_stat(value) for value in tensor_stats)
        or any(
            stat["path"] != binding["path"] or stat["bytes"] != binding["bytes"]
            for stat, binding in zip(tensor_stats, bindings, strict=True)
        )
    ):
        raise ValueError("new source tensor closure changed")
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
            raise ValueError("capture closure binding changed")
    if receipt["config"]["sha256"] != installed.get("protocol-h100-v1.json"):
        raise ValueError("capture config closure changed")
    decoded: dict[str, bytes] = {}
    for name, encoded in transported.items():
        relative = Path(name)
        if (
            relative.is_absolute()
            or ".." in relative.parts
            or str(relative) != name
            or not isinstance(encoded, str)
        ):
            raise ValueError("capture metadata encoding changed")
        raw = base64.b64decode(encoded, validate=True)
        expected = receipt["files"].get(name)
        if not isinstance(expected, Mapping) or expected != raw_binding(
            remote_attempt / relative, raw
        ):
            raise ValueError("capture metadata transport changed")
        decoded[name] = raw
    for key, name in {
        "result": "run-v1/result.json",
        "work": "run-v1/WORK-COMPLETE.json",
        "exit": "exit.json",
    }.items():
        if receipt[key] != receipt["files"][name]:
            raise ValueError("capture closure metadata binding changed")

    def object_at(name: str) -> Mapping[str, Any]:
        try:
            value = json.loads(decoded[name])
        except (KeyError, UnicodeDecodeError, json.JSONDecodeError) as error:
            raise ValueError("capture transported JSON changed") from error
        if not isinstance(value, Mapping):
            raise ValueError("capture transported JSON changed")
        return value

    for name in expected_metadata_inventory():
        if name.endswith(".json"):
            object_at(name)
    try:
        new_rows = [
            json.loads(line)
            for line in decoded["run-v1/source/new-captures.jsonl"].splitlines()
            if line
        ]
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError("capture transported JSONL changed") from error
    combined = object_at("run-v1/source/combined-manifest.json")
    inventory = object_at("run-v1/tensor-inventory.json")
    result = object_at("run-v1/result.json")
    frozen = object_at("run-v1/source/SOURCE-CAPTURES-FROZEN.json")
    cleanup = object_at("run-v1/source-cleanup.json")
    launch = object_at("launch.json")
    exit_row = object_at("exit.json")
    records = combined.get("records")
    inventory_records = inventory.get("records")
    launch_pid = launch.get("pid")
    monitor_pid = launch.get("monitor_pid")
    ordered_ids = [row.get("case_id") for row in records or []]
    if (
        not isinstance(records, list)
        or len(records) != 64
        or new_rows != records
        or not isinstance(inventory_records, list)
        or inventory_records
        != [{"case_id": row.get("case_id"), "file": row.get("file")} for row in records]
        or [row.get("file") for row in records] != bindings
        or [row.get("stat_identity") for row in records] != tensor_stats
        or combined.get("new_cases") != 64
        or combined.get("new_bytes") != receipt["new_tensor_bytes_rehashed"]
        or inventory.get("files") != 64
        or inventory.get("bytes") != receipt["new_tensor_bytes_rehashed"]
        or type(launch_pid) is not int
        or type(monitor_pid) is not int
        or launch_pid <= 0
        or monitor_pid <= 0
        or launch_pid == monitor_pid
        or launch_pid != exit_row.get("pid")
        or monitor_pid != exit_row.get("monitor_pid")
        or sorted((launch_pid, monitor_pid)) != pids
    ):
        raise ValueError("capture transported evidence crosslink changed")
    validated = validate_combined_manifest(combined, ordered_ids)
    if validated != records:
        raise ValueError("capture transported manifest semantics changed")
    for row in records:
        trace = row.get("source_only_trace")
        proof = row.get("prefill_proof")
        render = row.get("render_check")
        if (
            not isinstance(trace, list)
            or len(trace) != 1
            or not isinstance(proof, Mapping)
            or not isinstance(render, Mapping)
            or trace[0].get("purpose") != "source-prefix-capture"
            or trace[0].get("process_id") != launch_pid
            or trace[0].get("cache_present") is not False
            or trace[0].get("generated_native_prefix") is not True
            or trace[0].get("used_native_prefix") is not True
            or proof.get("input_tokens") != render.get("prefix_tokens")
            or proof.get("resulting_cache_tokens") != render.get("prefix_tokens")
            or row.get("prefix_ids_sha256")
            != render.get("prefix_ids", {}).get("sha256")
        ):
            raise ValueError("capture transported source-only proof changed")
        validate_source_trace_hashes(trace[0], proof, str(row["prefix_ids_sha256"]))
    if (
        result.get("schema") != "olmo-granite-primary-capacity-source-capture-result/v1"
        or result.get("total_cases") != 64
        or result.get("training_cases") != 0
        or result.get("dev_cases") != 64
        or result.get("reused_cases") != 0
        or result.get("new_cases") != 64
        or result.get("source_only") is not True
        or result.get("training_performed") is not False
        or result.get("dev_continuation_or_target_forward_performed") is not False
        or result.get("recipient_forward_performed") is not False
        or result.get("strict_zero") is not True
        or frozen.get("new_files") != 64
        or frozen.get("new_bytes") != receipt["new_tensor_bytes_rehashed"]
        or frozen.get("source_only") is not True
        or cleanup != {"allocated_bytes": 0, "reserved_bytes": 0, "strict_zero": True}
        or any(result.get(key) is not value for key, value in FLAGS.items())
        or any(frozen.get(key) is not value for key, value in FLAGS.items())
    ):
        raise ValueError("capture transported result semantics changed")
    return decoded, receipt


def validate_decoded_metadata(
    decoded: Mapping[str, bytes], config_raw: bytes, stage: Path, remote_root: Path
) -> None:
    """Replay the deployed metadata contract from cached transported bytes."""

    config = json.loads(config_raw)
    if not isinstance(config, dict):
        raise ValueError("capture config changed")

    def staged_object(key: str) -> Mapping[str, Any]:
        value = config.get(key)
        if not isinstance(value, Mapping) or not isinstance(value.get("path"), str):
            raise ValueError(f"capture input binding changed: {key}")
        raw = read_regular(stage / Path(value["path"]).name)
        if raw_binding(Path(value["path"]), raw) != dict(value):
            raise ValueError(f"capture staged input changed: {key}")
        parsed = json.loads(raw)
        if not isinstance(parsed, Mapping):
            raise ValueError(f"capture staged input object changed: {key}")
        return parsed

    phase_inputs = {
        key: staged_object(key)
        for key in (
            "fresh_dev_cases",
            "fresh_dev_acceptance",
            "training_acceptance",
            "training_result",
            "training_physical_closure",
        )
    }
    parent = remote_root / "attempt-v1"
    run = parent / "run-v1"

    def relative(path: Path) -> str:
        try:
            return str(path.relative_to(parent))
        except ValueError as error:
            raise ValueError("capture decoded path escaped") from error

    def read(path: Path) -> Mapping[str, Any]:
        try:
            value = json.loads(decoded[relative(path)])
        except (KeyError, UnicodeDecodeError, json.JSONDecodeError) as error:
            raise ValueError("capture decoded JSON changed") from error
        if not isinstance(value, Mapping):
            raise ValueError("capture decoded JSON changed")
        return value

    def lines(path: Path) -> list[Any]:
        try:
            return [
                json.loads(line)
                for line in decoded[relative(path)].splitlines()
                if line
            ]
        except (KeyError, UnicodeDecodeError, json.JSONDecodeError) as error:
            raise ValueError("capture decoded JSONL changed") from error

    def bind(path: Path) -> dict[str, Any]:
        raw = decoded[relative(path)]
        return raw_binding(path, raw)

    def exact(value: Mapping[str, Any], keys: set[str], label: str) -> None:
        if set(value) != set(keys):
            raise RuntimeError(label + " keys changed")

    def flags(value: Mapping[str, Any], label: str) -> None:
        if any(value.get(key) is not expected for key, expected in FLAGS.items()):
            raise RuntimeError(label + " flags changed")

    def finite(value: Any) -> bool:
        return (
            not isinstance(value, bool)
            and isinstance(value, (int, float))
            and math.isfinite(value)
        )

    def check_binding(value: Any, path: Path) -> None:
        if value != bind(path):
            raise RuntimeError("binding changed: " + str(path))

    def manifest(value: Mapping[str, Any], label: str) -> None:
        exact(value, {"tensor_count", "finite", "tensors", "manifest_sha256"}, label)
        body = {key: value[key] for key in ("tensor_count", "finite", "tensors")}
        if (
            value["finite"] is not True
            or value["tensor_count"] != len(value["tensors"])
            or value["manifest_sha256"] != canonical(body)
        ):
            raise RuntimeError(label + " digest changed")
        for row in value["tensors"]:
            if (
                set(row)
                != {
                    "name",
                    "shape",
                    "count",
                    "dtype",
                    "device",
                    "native_sha256",
                    "finite",
                }
                or row["finite"] is not True
                or len(row["native_sha256"]) != 64
            ):
                raise RuntimeError(label + " tensor changed")

    source = REMOTE_CHECK
    block = source[
        source.index("dispatch=read(parent/'dispatch.json')") : source.index(
            "pids={launch['pid'],launch['monitor_pid']}"
        )
    ]
    namespace = {
        "parent": parent,
        "run": run,
        "config": config,
        "capture": config["capture"],
        "config_sha": hashlib.sha256(config_raw).hexdigest(),
        "phase_inputs": phase_inputs,
        "FLAGS": FLAGS,
        "read": read,
        "lines": lines,
        "bind": bind,
        "exact": exact,
        "flags": flags,
        "finite": finite,
        "canonical": canonical,
        "check_binding": check_binding,
        "manifest": manifest,
    }
    try:
        exec(compile(block, "<capture-decoded-semantic-replay>", "exec"), namespace)
    except (RuntimeError, KeyError, TypeError, ValueError) as error:
        raise ValueError(f"capture decoded semantic replay failed: {error}") from error


def record_failure(error_path: Path, failure: BaseException) -> None:
    def bounded(name: str) -> str | None:
        value = getattr(failure, name, None)
        if value is None:
            return None
        if isinstance(value, bytes):
            value = value.decode("utf8", errors="replace")
        return str(value)[-65536:]

    raw = (
        json.dumps(
            {
                "schema": "olmo-granite-primary-capacity-source-capture-collector-error/v1",
                "error_type": type(failure).__name__,
                "returncode": getattr(failure, "returncode", None),
                "stdout_tail": bounded("stdout"),
                "stderr_tail": bounded("stderr"),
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
    destination = ROOT / "retrieved-capture-v1"
    receipt_path = ROOT / "capture-physical-closure-v1.json"
    error_path = ROOT / "capture-collector-error-v1.json"
    recovery_path = ROOT / "capture-collector-response-v1.json"
    if destination.exists() or receipt_path.exists() or error_path.exists():
        raise FileExistsError("capture collection output already exists")
    remote_root = Path(str(operate.REMOTE))
    manifest_raw = read_regular(ROOT / "upload-manifest-v1.json")
    installed = validate_upload_manifest(
        manifest_raw, ROOT / "upload-v1", remote_root / "code-v1"
    )
    if CLAIM.exists():
        validate_local_claim(read_regular(CLAIM))
        if not recovery_path.exists():
            raise RuntimeError(
                "collector claim exists without durable response; refusing remote retry"
            )
        raw_response = read_regular(recovery_path)
    else:
        claim_descriptor = os.open(
            CLAIM,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0),
            0o644,
        )
        try:
            claim_raw = (
                json.dumps(
                    {
                        "schema": "olmo-granite-primary-capacity-source-capture-collector-claim/v1",
                        "pid": os.getpid(),
                        "started_unix": __import__("time").time(),
                        "collector_sha256": sha256(Path(__file__)),
                        **FLAGS,
                    },
                    sort_keys=True,
                )
                + "\n"
            ).encode()
            write_all(claim_descriptor, claim_raw)
        finally:
            os.close(claim_descriptor)
        fsync_directory(ROOT)
        try:
            response = operate.transport()._remote_python(
                "h100",
                REMOTE_CHECK,
                [str(remote_root), json.dumps(installed)],
                timeout=600,
            )
        except BaseException as failure:
            record_failure(error_path, failure)
            raise RuntimeError(f"capture closure failed; see {error_path}") from None
        raw_response = response.stdout.encode()
        publish_exclusive(recovery_path, raw_response)
    decoded, receipt = decode_remote_payload(raw_response, installed, remote_root)
    validate_decoded_metadata(
        decoded,
        read_regular(ROOT / "upload-v1/protocol-h100-v1.json"),
        ROOT / "upload-v1",
        remote_root,
    )
    receipt_raw = (
        json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False) + "\n"
    ).encode()
    destination_identity: tuple[int, int] | None = None
    receipt_published = False
    try:
        destination_identity = publish_metadata_tree(destination, decoded)
        publish_exclusive(receipt_path, receipt_raw)
        receipt_published = True
    except BaseException:
        if destination_identity is not None:
            rollback_published_tree(destination, destination_identity)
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
