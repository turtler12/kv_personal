"""Collect route-capture metadata and physically close only new source tensors."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import operate  # pyright: ignore[reportMissingImports]  # noqa: E402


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
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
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


def binding(path: Path) -> dict[str, Any]:
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": sha256(path)}


def validate_combined_manifest(
    combined: Mapping[str, Any], ordered_ids: Sequence[str], reuse_ids: set[str]
) -> tuple[list[Mapping[str, Any]], list[Mapping[str, Any]]]:
    if (
        set(combined)
        != {
            "schema",
            "records",
            "case_ids_sha256",
            "total_cases",
            "reused_cases",
            "new_cases",
            "new_bytes",
            "historical_files_rehashed",
            "new_file_hashes_computed_once",
            "source_model",
            "content_dtype",
            "source_only",
            *FLAGS,
        }
        or
        combined.get("schema") != "olmo-granite-route-source-combined-manifest/v1"
        or combined.get("case_ids_sha256") != canonical(list(ordered_ids))
        or combined.get("total_cases") != 2112
        or combined.get("reused_cases") != 20
        or combined.get("new_cases") != 2092
        or combined.get("historical_files_rehashed") != 0
        or combined.get("new_file_hashes_computed_once") != 2092
        or combined.get("content_dtype") != "float32"
        or combined.get("source_only") is not True
        or any(combined.get(key) is not value for key, value in FLAGS.items())
    ):
        raise ValueError("combined capture manifest changed")
    records = combined.get("records")
    if not isinstance(records, list) or [row.get("case_id") for row in records] != list(ordered_ids):
        raise ValueError("combined capture order changed")
    reused = [row for row in records if row.get("provenance") == "accepted_fit_reuse"]
    new = [row for row in records if row.get("provenance") == "new_source_capture"]
    if (
        len(reused) != 20
        or len(new) != 2092
        or {row.get("case_id") for row in reused} != reuse_ids
        or any(row.get("order_index") != index for index, row in enumerate(records))
        or any(row.get("historical_content_rehashed") is not False for row in reused)
        or any(row.get("content_hash_computed_once_at_finalization") is not True for row in new)
    ):
        raise ValueError("combined capture provenance changed")
    return reused, new


def hash_new_files(
    records: Sequence[Mapping[str, Any]], *, maximum_workers: int = 4
) -> list[dict[str, Any]]:
    """Hash new tensors once with bounded parallelism, preserving record order."""

    if maximum_workers != 4:
        raise ValueError("physical hash worker bound changed")

    def observe(record: Mapping[str, Any]) -> dict[str, Any]:
        expected = record.get("file")
        if not isinstance(expected, Mapping) or set(expected) != {"path", "bytes", "sha256"}:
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


REMOTE_CHECK = r'''
from concurrent.futures import ThreadPoolExecutor
import fcntl,hashlib,json,math,os,pathlib,signal,subprocess,sys,time
root=pathlib.Path(sys.argv[1]); installed=json.loads(sys.argv[2]); code=root/'code-v1'; parent=root/'attempt-v1'; run=parent/'run-v1'
config_path=code/'protocol-h100-v1.json'; FLAGS={'quality_certified':False,'qualification_allowed':False,'route_qualified':False,'promotion_allowed':False,'winner_selected':False}
def deadline(_signum,_frame): raise TimeoutError('physical closure exceeded 3600 seconds')
signal.signal(signal.SIGALRM,deadline); signal.alarm(3600)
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
top={'schema','worker_id','seed','helpers','data','data_readiness','data_construction','exclusions','fit_acceptance','fit_config','fit_result','fit_source_manifest','fit_physical_closure','manifest','plan','plan_approval','code','cuda','lock','output_root','timeout_seconds','inner_timeout_seconds','model','capture','tensor_budget','flags'}
if (set(config)!=top or config['schema']!='olmo-granite-route-source-capture-config/v1' or config['worker_id']!='h100' or config['seed']!=2026100222
 or config['timeout_seconds']!=7200 or config['inner_timeout_seconds']!=7080 or config['flags']!=FLAGS): raise RuntimeError('config contract changed')
cuda=config['cuda']
if (config['output_root']!=str(parent) or config['model']!={'alias':'olmo2','identity':'allenai/OLMo-2-1124-7B-Instruct@470b1fba1ae01581f270116362ee4aa1b97f4c84','artifact_manifest_sha256':'450cd11eddc2eaf4285a0b89c58f5588bd348bef68ea0c53aef4c8f69e023400','load_dtype':'float16','execution_dtype':'float32'}
 or set(config['capture'])!={'total_cases','reused_cases','new_cases','content_dtype','source_only','scored_tokens','total_source_tokens','total_raw_bytes','new_source_tokens','new_raw_bytes'}
 or any(config['capture'][key]!=value for key,value in {'total_cases':2112,'reused_cases':20,'new_cases':2092,'content_dtype':'float32','source_only':True,'scored_tokens':64}.items())
 or config['tensor_budget']!={'new_files':2092,'new_bytes_maximum':1<<40,'disk_reserve_bytes':30<<30}
 or config['lock']!={'path':'/home/ubuntu/model-mesh-20260926/.counterfactual-cuda-fp32.lock','device':64769,'inode':30718008}
 or cuda!={'gpu_uuid':'GPU-884d201e-f9b6-7c1f-7dce-0fed92e25b2e','device':'cuda:0','protected_pid':68068,'minimum_free_bytes':50<<30,'allocator_limit_bytes':44<<30,'process_ceiling_bytes':43<<30,'minimum_host_available_bytes':64<<30,'process_rss_ceiling_bytes':64<<30,'disk_reserve_bytes':30<<30}): raise RuntimeError('fixed capture contract changed')
for key in ('data','data_readiness','data_construction','exclusions','fit_acceptance','fit_config','fit_result','fit_source_manifest','fit_physical_closure','manifest','plan','plan_approval'):
 check_binding(config[key],pathlib.Path(config[key]['path']))
for group in ('helpers','code'):
 for value in config[group].values(): check_binding(value,pathlib.Path(value['path']))
dispatch=read(parent/'dispatch.json'); monitor=read(parent/'monitor-launch.json'); launch=read(parent/'launch.json'); end=read(parent/'exit.json'); runrow=read(run/'RUN.json'); work=read(run/'WORK-COMPLETE.json'); result=read(run/'result.json')
for label,row in (('dispatch',dispatch),('monitor',monitor),('launch',launch),('exit',end),('run',runrow),('work',work),('result',result)): flags(row,label)
exact(dispatch,{'schema','monitor_pid','unix','config_sha256','output',*FLAGS},'dispatch'); exact(monitor,{*dispatch,'arguments'},'monitor')
exact(launch,{'pid','monitor_pid','started_unix','timeout_seconds','config_sha256','cublas_workspace_config',*FLAGS},'launch'); exact(end,{*launch,'finished_unix','returncode','timed_out','signals_received','signals_sent','child_reaped'},'exit')
exact(runrow,{'schema','pid','started_unix','config_sha256',*FLAGS},'RUN'); exact(work,{'schema','pid','completed_unix','config_sha256','result',*FLAGS},'WORK')
if (dispatch['schema']!='olmo-granite-route-source-capture-dispatch/v1' or monitor['schema']!='olmo-granite-route-source-capture-monitor-launch/v1'
 or runrow['schema']!='olmo-granite-route-source-capture-run/v1' or work['schema']!='olmo-granite-route-source-capture-work-complete/v1'
 or dispatch['output']!=str(run) or monitor['output']!=str(run) or not dispatch['config_sha256']==monitor['config_sha256']==launch['config_sha256']==runrow['config_sha256']==work['config_sha256']==config_sha
 or not dispatch['monitor_pid']==monitor['monitor_pid']==launch['monitor_pid'] or not launch['pid']==end['pid']==runrow['pid']==work['pid']
 or launch['timeout_seconds']!=7200 or launch['cublas_workspace_config']!=':4096:8' or end['returncode']!=0 or end['timed_out'] is not False
 or end['signals_received']!=[] or end['signals_sent']!=[] or end['child_reaped'] is not True or work['result']!=bind(run/'result.json')): raise RuntimeError('lifecycle changed')
times=[dispatch['unix'],monitor['unix'],launch['started_unix'],runrow['started_unix'],work['completed_unix'],end['finished_unix']]
if any(not finite(value) or value<=0 for value in times) or dispatch['unix']!=monitor['unix'] or launch['started_unix']>runrow['started_unix'] or runrow['started_unix']>work['completed_unix'] or work['completed_unix']>end['finished_unix']: raise RuntimeError('lifecycle chronology changed')
for name in ('FAILED.json','primary-error.json','cleanup-error.json'):
 if (run/name).exists(): raise RuntimeError('failure marker present: '+name)
if (parent/'error.json').exists(): raise RuntimeError('launcher failure marker present')
input_keys=('data','data_readiness','data_construction','exclusions','fit_acceptance','fit_config','fit_result','fit_physical_closure','plan','plan_approval')
result_keys={'schema','config_sha256','total_cases','reused_cases','new_cases','new_bytes','runtime_seconds','source_only','source_model_loaded_then_cleaned','target_model_loaded','training_performed','model_frozen',*input_keys,'admission','storage_admission','runtime_controls','parameter_before','parameter_after','resources','timings','new_captures','combined_manifest','captures_frozen','tensor_inventory','cleanup','strict_zero',*FLAGS}
exact(result,result_keys,'result')
if (result['schema']!='olmo-granite-route-source-capture-result/v1' or result['config_sha256']!=config_sha or result['total_cases']!=2112 or result['reused_cases']!=20
 or result['new_cases']!=2092 or not finite(result['runtime_seconds']) or result['runtime_seconds']<=0 or result['source_only'] is not True or result['source_model_loaded_then_cleaned'] is not True
 or result['target_model_loaded'] is not False or result['training_performed'] is not False or result['model_frozen'] is not True or result['strict_zero'] is not True): raise RuntimeError('result contract changed')
for key in input_keys:
 if result[key]!=config[key]: raise RuntimeError('result input binding changed: '+key)
bound={'admission':'admission.json','storage_admission':'storage-admission.json','runtime_controls':'runtime-controls.json','parameter_before':'parameter-before.json','parameter_after':'parameter-after.json','resources':'resources.jsonl','timings':'source/timings.json','new_captures':'source/new-captures.jsonl','combined_manifest':'source/combined-manifest.json','captures_frozen':'source/SOURCE-CAPTURES-FROZEN.json','tensor_inventory':'tensor-inventory.json','cleanup':'source-cleanup.json'}
for key,name in bound.items(): check_binding(result[key],run/name)
data=read(pathlib.Path(config['data']['path'])); training=data['training_cases']; validation=data['validation_cases']; order=data['training_order']; ordered=[row['case_id'] for row in order]+[row['id'] for row in validation]; indexed={row['id']:row for row in [*training,*validation]}
if data.get('schema')!='olmo-granite-route-cases/v1' or len(training)!=2048 or len(validation)!=64 or len(ordered)!=2112 or len(set(ordered))!=2112 or set(ordered)!=set(indexed) or canonical(order)!=data['training_order_sha256']: raise RuntimeError('route data changed')
total_tokens=sum(indexed[case]['render_checks']['olmo2']['prefix_tokens'] for case in ordered)
readiness=read(pathlib.Path(config['data_readiness']['path'])); construction=read(pathlib.Path(config['data_construction']['path'])); exclusions=read(pathlib.Path(config['exclusions']['path']))
if (readiness.get('schema')!='olmo-granite-route-data-readiness/v1' or readiness.get('verdict')!='PASS_POSITIVE_FIT_GATED_DATA_FREEZE'
 or readiness.get('cases_sha256')!=canonical(data) or readiness.get('construction_sha256')!=canonical(construction) or readiness.get('exclusions_sha256')!=canonical(exclusions)
 or not same_content(readiness.get('fit_acceptance'),config['fit_acceptance']) or not same_content(readiness.get('fit_config'),config['fit_config']) or readiness.get('positive_fit_classification')!='FIT_IMPROVED'
 or readiness.get('exact_training_order_preserved') is not True or readiness.get('exact_candidate_order_preserved') is not True or readiness.get('candidate_selection_reperformed') is not False
 or readiness.get('launch_approved') is not False): raise RuntimeError('route readiness changed')
flags(readiness,'route readiness'); flags(construction,'data construction'); flags(exclusions,'exclusions')
if (construction.get('schema')!='olmo-granite-route-data-construction/v1' or not same_content(construction.get('fit_acceptance'),config['fit_acceptance']) or not same_content(construction.get('fit_config'),config['fit_config'])
 or construction.get('fit_classification')!='FIT_IMPROVED' or construction.get('selection_reperformed') is not False or construction.get('gpu_used') is not False
 or construction.get('model_forward_performed') is not False or construction.get('network_used') is not False): raise RuntimeError('data construction changed')
if exclusions.get('schema')!='olmo-granite-route-exclusions/v1' or exclusions.get('validation_historical_overlap')!=[]: raise RuntimeError('exclusions changed')
fit_config=read(pathlib.Path(config['fit_config']['path'])); fit_selection=read(pathlib.Path(fit_config['selection']['path'])); reuse=list(data['initialization_ids']); reuse.extend(case for case in fit_selection['fit_ids'] if case not in set(reuse))
if len(reuse)!=20 or len(set(reuse))!=20: raise RuntimeError('reuse cohort changed')
new_tokens=sum(indexed[case]['render_checks']['olmo2']['prefix_tokens'] for case in ordered if case not in set(reuse))
if (config['capture']['total_source_tokens']!=total_tokens or config['capture']['total_raw_bytes']!=total_tokens*32*8192*4
 or config['capture']['new_source_tokens']!=new_tokens or config['capture']['new_raw_bytes']!=new_tokens*32*8192*4): raise RuntimeError('capture capacity arithmetic changed')
fit_acceptance=read(pathlib.Path(config['fit_acceptance']['path'])); fit_result=read(pathlib.Path(config['fit_result']['path'])); fit_manifest=read(pathlib.Path(config['fit_source_manifest']['path'])); fit_physical=read(pathlib.Path(config['fit_physical_closure']['path'])); approval=read(pathlib.Path(config['plan_approval']['path']))
if (fit_acceptance.get('schema')!='olmo-granite-adapter-fit-independent-acceptance/v1' or fit_acceptance.get('verdict')!='ACCEPT_VALID_BOUNDED_TRAIN_FIT' or fit_acceptance.get('approved') is not True
 or fit_acceptance.get('config_sha256')!=config['fit_config']['sha256'] or fit_acceptance.get('classification')!='FIT_IMPROVED'
 or fit_acceptance.get('result',{}).get('sha256')!=config['fit_result']['sha256'] or fit_acceptance.get('physical_closure',{}).get('sha256')!=config['fit_physical_closure']['sha256']): raise RuntimeError('fit acceptance changed')
flags(fit_acceptance,'fit acceptance')
if (fit_result.get('schema')!='olmo-granite-adapter-fit-result/v1' or fit_result.get('config_sha256')!=config['fit_config']['sha256'] or fit_result.get('fit_gate',{}).get('passed') is not True
 or fit_result.get('fit_gate',{}).get('classification')!=fit_acceptance['classification'] or fit_result.get('source_captures',{}).get('sha256')!=config['fit_source_manifest']['sha256']): raise RuntimeError('fit result changed')
flags(fit_result,'fit result')
if (fit_physical.get('schema')!='olmo-granite-adapter-fit-physical-closure/v1' or fit_physical.get('verdict')!='PASS_ADAPTER_FIT_PHYSICAL_CLOSURE'
 or fit_physical.get('classification')!=fit_acceptance['classification'] or fit_physical.get('config',{}).get('sha256')!=config['fit_config']['sha256']
 or fit_physical.get('result',{}).get('sha256')!=config['fit_result']['sha256']): raise RuntimeError('fit physical closure changed')
flags(fit_physical,'fit physical closure')
fit_tensor_bindings=fit_physical.get('tensor_bindings')
if not isinstance(fit_tensor_bindings,dict) or len(fit_tensor_bindings)!=43 or any(key!=value.get('path') for key,value in fit_tensor_bindings.items()): raise RuntimeError('fit physical tensor bindings changed')
if approval.get('approved') is not True or approval.get('plan',{}).get('sha256')!=config['plan']['sha256']: raise RuntimeError('plan approval changed')
combined=read(run/'source/combined-manifest.json'); flags(combined,'combined manifest'); records=combined.get('records')
exact(combined,{'schema','records','case_ids_sha256','total_cases','reused_cases','new_cases','new_bytes','historical_files_rehashed','new_file_hashes_computed_once','source_model','content_dtype','source_only',*FLAGS},'combined manifest')
if (combined['schema']!='olmo-granite-route-source-combined-manifest/v1' or combined['case_ids_sha256']!=canonical(ordered) or combined['total_cases']!=2112
 or combined['reused_cases']!=20 or combined['new_cases']!=2092 or combined['historical_files_rehashed']!=0 or combined['new_file_hashes_computed_once']!=2092
 or combined['source_model']!=config['model'] or combined['content_dtype']!='float32' or combined['source_only'] is not True
 or not isinstance(records,list) or [row.get('case_id') for row in records]!=ordered): raise RuntimeError('combined manifest changed')
new=[]; reused=[]; new_index=0
for order_index,(case_id,row) in enumerate(zip(ordered,records)):
 flags(row,'capture row'); case=indexed[case_id]
 common={'case_id','order_index','study_split','provenance','file','stat_identity','shape','dtype','article_sha256','source_model_identity','source_artifact_manifest_sha256','source_geometry','render_check','prefix_ids_sha256','source_only_trace','prefill_proof',*FLAGS}
 if set(row) not in (common|{'historical_content_rehashed'},common|{'content_hash_computed_once_at_finalization'}): raise RuntimeError('capture row keys changed')
 expected_render=case['render_checks']['olmo2']; trace=row.get('source_only_trace'); proof=row.get('prefill_proof')
 geometry=row.get('source_geometry'); regions=None if not isinstance(geometry,dict) else geometry.get('regions')
 if (row.get('order_index')!=order_index or row.get('study_split')!=case['study_split'] or row.get('article_sha256')!=case['article_sha256']
  or row.get('shape')!=[32,expected_render['prefix_tokens'],8192] or row.get('dtype')!='torch.float32' or row.get('render_check')!=expected_render
  or row.get('prefix_ids_sha256')!=expected_render['prefix_ids']['sha256'] or row.get('source_model_identity')!=config['model']['identity']
  or row.get('source_artifact_manifest_sha256')!=config['model']['artifact_manifest_sha256'] or not isinstance(trace,list) or len(trace)!=1
  or not isinstance(proof,dict)): raise RuntimeError('capture row geometry changed')
 if (set(geometry or {})!={'schema_version','token_count','character_count','region_count','regions'} or geometry['schema_version']!='mesh-render-geometry/v1'
  or geometry['token_count']!=expected_render['prefix_tokens'] or geometry['region_count']!=1 or not isinstance(regions,list) or len(regions)!=1
  or regions[0].get('kind')!='semantic' or regions[0].get('name')!='document' or regions[0].get('char_start')!=0 or regions[0].get('char_end')!=geometry['character_count']
  or regions[0].get('added_points')!=[] or not isinstance(regions[0].get('token_pieces'),list) or len(regions[0]['token_pieces'])!=expected_render['prefix_tokens']
  or [piece.get('token') for piece in regions[0]['token_pieces']]!=list(range(expected_render['prefix_tokens']))): raise RuntimeError('source geometry changed')
 trace_row=trace[0]
 trace_keys={'model_id','purpose','process_id','input_tokens','input_ids_sha256','cache_present','cache_seq_length','prefix_tokens_forwarded','generated_native_prefix','used_native_prefix','model_artifacts_sha256'}
 if (set(trace_row)!=trace_keys or trace_row['model_id']!='olmo2' or trace_row['purpose']!='source-prefix-capture' or type(trace_row['process_id']) is not int or trace_row['process_id']<=0
  or trace_row['input_tokens']!=expected_render['prefix_tokens'] or trace_row['input_ids_sha256']!=proof.get('input_ids_sha256') or trace_row['cache_present'] is not False
  or trace_row['cache_seq_length']!=0 or trace_row['prefix_tokens_forwarded']!=expected_render['prefix_tokens'] or trace_row['generated_native_prefix'] is not True
  or trace_row['used_native_prefix'] is not True or trace_row['model_artifacts_sha256']!=config['model']['artifact_manifest_sha256']
  or set(proof)!={'consumed_input_ids','input_ids_sha256','input_tokens','resulting_cache_tokens'} or proof['input_ids_sha256']!=canonical([proof['consumed_input_ids']])
  or canonical(proof['consumed_input_ids'])!=expected_render['prefix_ids']['sha256'] or proof['input_tokens']!=expected_render['prefix_tokens']
  or proof['resulting_cache_tokens']!=expected_render['prefix_tokens']): raise RuntimeError('source-only trace changed')
 if row['provenance']=='accepted_fit_reuse':
  if (case_id not in reuse or row.get('historical_content_rehashed') is not False or row.get('file')!=fit_manifest[case_id]['file']
   or row.get('stat_identity',{}).get('path')!=row['file']['path'] or row.get('stat_identity',{}).get('bytes')!=row['file']['bytes']
   or row['file'] not in fit_tensor_bindings.values()
   or any(row[key]!=fit_manifest[case_id][key] for key in ('shape','dtype','article_sha256','source_model_identity','source_artifact_manifest_sha256','source_geometry','prefix_ids_sha256','source_only_trace','prefill_proof'))): raise RuntimeError('reused capture changed')
  reused.append(row)
 elif row['provenance']=='new_source_capture':
  expected=run/f'source/new/{new_index:04d}.pt'; value=row.get('file')
  if (case_id in reuse or row.get('order_index')!=order_index or row.get('content_hash_computed_once_at_finalization') is not True
   or trace_row['process_id']!=launch['pid'] or not isinstance(value,dict) or set(value)!={'path','bytes','sha256'} or value['path']!=str(expected)): raise RuntimeError('new capture identity changed')
  new.append(row); new_index+=1
 else: raise RuntimeError('capture provenance changed')
if len(reused)!=20 or len(new)!=2092 or {row['case_id'] for row in reused}!=set(reuse): raise RuntimeError('capture counts changed')
new_rows=lines(run/'source/new-captures.jsonl')
if new_rows!=new: raise RuntimeError('new capture journal changed')
frozen=read(run/'source/SOURCE-CAPTURES-FROZEN.json'); flags(frozen,'capture freeze')
exact(frozen,{'schema','manifest','new_manifest','new_files','new_bytes','source_only','target_model_loaded','training_performed','frozen_unix',*FLAGS},'capture freeze')
if (frozen['schema']!='olmo-granite-route-source-captures-frozen/v1' or frozen['manifest']!=bind(run/'source/combined-manifest.json') or frozen['new_manifest']!=bind(run/'source/new-captures.jsonl')
 or frozen['new_files']!=2092 or frozen['new_bytes']!=combined['new_bytes'] or frozen['source_only'] is not True or frozen['target_model_loaded'] is not False or frozen['training_performed'] is not False
 or not finite(frozen['frozen_unix']) or frozen['frozen_unix']<=0): raise RuntimeError('capture freeze changed')
inventory=read(run/'tensor-inventory.json'); flags(inventory,'tensor inventory')
if (inventory['schema']!='olmo-granite-route-source-tensor-inventory/v1' or inventory['records']!=[{'case_id':row['case_id'],'file':row['file']} for row in new]
 or inventory['files']!=2092 or inventory['bytes']!=sum(row['file']['bytes'] for row in new) or inventory['new_content_hashes_computed_once_at_finalization'] is not True
 or inventory['historical_content_rehashed'] is not False or inventory['bytes']!=combined['new_bytes'] or result['new_bytes']!=inventory['bytes']): raise RuntimeError('tensor inventory changed')
before=read(run/'parameter-before.json'); after=read(run/'parameter-after.json'); manifest(before,'model before'); manifest(after,'model after')
if before!=after: raise RuntimeError('source model changed')
cleanup=read(run/'source-cleanup.json')
if set(cleanup)!={'allocated_bytes','reserved_bytes','strict_zero'} or cleanup.get('strict_zero') is not True or cleanup.get('allocated_bytes')!=0 or cleanup.get('reserved_bytes')!=0: raise RuntimeError('strict cleanup changed')
controls=read(run/'runtime-controls.json'); flags(controls,'runtime controls')
exact(controls,{'schema','seed','cuda_seeded','cublas_workspace_config','cuda_visible_devices','deterministic_algorithms','matmul_allow_tf32','cudnn_allow_tf32','allocator_limit_bytes','device_total_memory',*FLAGS},'runtime controls')
if (controls['schema']!='olmo-granite-route-source-runtime-controls/v1' or controls['seed']!=2026100222 or controls['cuda_seeded'] is not True
 or controls['cublas_workspace_config']!=':4096:8' or controls['cuda_visible_devices']!=config['cuda']['gpu_uuid'] or controls['deterministic_algorithms'] is not True
 or controls['matmul_allow_tf32'] is not False or controls['cudnn_allow_tf32'] is not False or controls['allocator_limit_bytes']!=config['cuda']['allocator_limit_bytes']
 or type(controls['device_total_memory']) is not int or controls['device_total_memory']<=config['cuda']['allocator_limit_bytes']): raise RuntimeError('runtime controls changed')
cuda=config['cuda']; admission=read(run/'admission.json')
exact(admission,{'schema','gpu','host_memory','processes','own_bytes','free_disk_bytes','unix'},'admission')
owners={row['pid'] for row in admission['processes']}
if (set(admission['gpu'])!={'uuid','free_bytes','total_bytes'} or set(admission['host_memory'])!={'available_bytes','process_rss_bytes'}
 or any(set(row)!={'pid','used_bytes'} or type(row['pid']) is not int or type(row['used_bytes']) is not int or row['used_bytes']<0 for row in admission['processes'])
 or admission['schema']!='olmo-granite-route-source-capture-admission/v1' or cuda['protected_pid'] not in owners or not owners<={cuda['protected_pid'],launch['pid']}
 or admission['own_bytes']!=sum(row['used_bytes'] for row in admission['processes'] if row['pid']==launch['pid']) or admission['gpu']['uuid']!=cuda['gpu_uuid']
 or admission['gpu']['free_bytes']<cuda['minimum_free_bytes'] or admission['host_memory']['available_bytes']<cuda['minimum_host_available_bytes']
 or admission['host_memory']['process_rss_bytes']>cuda['process_rss_ceiling_bytes'] or admission['free_disk_bytes']<cuda['disk_reserve_bytes']
 or not finite(admission['unix']) or admission['unix']<runrow['started_unix']): raise RuntimeError('admission changed')
storage=read(run/'storage-admission.json'); flags(storage,'storage admission')
exact(storage,{'schema','new_bytes_maximum','reserve_bytes','free_bytes','passed',*FLAGS},'storage admission')
if (storage['schema']!='olmo-granite-route-source-capture-storage-admission/v1' or storage['new_bytes_maximum']!=config['tensor_budget']['new_bytes_maximum']
 or storage['reserve_bytes']!=config['tensor_budget']['disk_reserve_bytes'] or storage['free_bytes']<storage['new_bytes_maximum']+storage['reserve_bytes'] or storage['passed'] is not True): raise RuntimeError('storage admission changed')
resources=lines(run/'resources.jsonl'); expected=['source-model-loaded',*[f'source-{value}-before-write' for value in range(1,2093)],'source-captures-frozen']
if [row.get('stage') for row in resources]!=expected: raise RuntimeError('resource stages changed')
for row in resources:
 exact(row,{'stage','gpu','host_memory','processes','own_bytes','free_disk_bytes','unix','allocated_bytes','reserved_bytes','peak_allocated_bytes','peak_reserved_bytes'},'resource row')
 if (set(row['gpu'])!={'uuid','free_bytes','total_bytes'} or set(row['host_memory'])!={'available_bytes','process_rss_bytes'}
  or any(set(item)!={'pid','used_bytes'} or type(item['pid']) is not int or type(item['used_bytes']) is not int or item['used_bytes']<0 for item in row['processes'])
  or {item['pid'] for item in row['processes']}!={cuda['protected_pid'],launch['pid']} or row['own_bytes']>cuda['process_ceiling_bytes'] or row['host_memory']['process_rss_bytes']>cuda['process_rss_ceiling_bytes']
  or row['host_memory']['available_bytes']<cuda['minimum_host_available_bytes'] or row['free_disk_bytes']<cuda['disk_reserve_bytes'] or row['gpu']['uuid']!=cuda['gpu_uuid']
  or row['allocated_bytes']>cuda['allocator_limit_bytes'] or row['reserved_bytes']>cuda['allocator_limit_bytes'] or row['peak_allocated_bytes']>cuda['allocator_limit_bytes']
  or row['peak_reserved_bytes']>cuda['allocator_limit_bytes'] or row['own_bytes']!=sum(item['used_bytes'] for item in row['processes'] if item['pid']==launch['pid'])): raise RuntimeError('resource cap changed')
timings=read(run/'source/timings.json'); flags(timings,'timings')
exact(timings,{'schema','model_load_seconds','parameter_manifest_before_seconds','capture_seconds','parameter_manifest_after_seconds','total_seconds',*FLAGS},'timings')
if timings.get('schema')!='olmo-granite-route-source-capture-timings/v1' or any(not finite(timings.get(key)) or timings[key]<=0 for key in ('model_load_seconds','capture_seconds','total_seconds')) or any(not finite(timings.get(key)) or timings[key]<0 for key in ('parameter_manifest_before_seconds','parameter_manifest_after_seconds')) or timings['total_seconds']<timings['model_load_seconds']+timings['capture_seconds']: raise RuntimeError('timings changed')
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
  name=str(path.relative_to(parent)); raw=path.read_bytes(); metadata[name]=raw.decode('utf8'); metadata_bindings[name]={'path':str(path),'bytes':len(raw),'sha256':hashlib.sha256(raw).hexdigest()}
expected_metadata={'dispatch.json','monitor-launch.json','monitor.log','launch.json','run.log','exit.json','run-v1/RUN.json','run-v1/admission.json','run-v1/storage-admission.json','run-v1/runtime-controls.json','run-v1/resources.jsonl','run-v1/parameter-before.json','run-v1/parameter-after.json','run-v1/source-cleanup.json','run-v1/tensor-inventory.json','run-v1/result.json','run-v1/WORK-COMPLETE.json','run-v1/source/new-captures.jsonl','run-v1/source/combined-manifest.json','run-v1/source/SOURCE-CAPTURES-FROZEN.json','run-v1/source/timings.json'}
if set(metadata)!=expected_metadata or sum(value['bytes'] for value in metadata_bindings.values())>256*1024*1024: raise RuntimeError('metadata inventory changed')
print(json.dumps({'phase':'prehash-metadata-validated'}),file=sys.stderr,flush=True)
# Stat accepted files only; their content hashes are inherited from the accepted fit closure.
reused_stats=[]
for row in reused:
 observed=stat(pathlib.Path(row['file']['path']))
 if observed!=row['stat_identity']: raise RuntimeError('reused source stat changed')
 reused_stats.append(observed)
def observe(row):
 path=pathlib.Path(row['file']['path'])
 if path.is_symlink() or not path.is_file(): raise RuntimeError('new source tensor is not regular: '+str(path))
 if stat(path)!=row['stat_identity']: raise RuntimeError('new source tensor stat changed: '+str(path))
 value=bind(path)
 if value!=row['file']: raise RuntimeError('new source tensor changed: '+str(path))
 return value
executor=ThreadPoolExecutor(max_workers=4)
try:
 new_bindings=list(executor.map(observe,new))
except BaseException:
 executor.shutdown(wait=False,cancel_futures=True)
 raise
else:
 executor.shutdown(wait=True,cancel_futures=True)
if sum(value['bytes'] for value in new_bindings)!=inventory['bytes']: raise RuntimeError('new tensor total changed')
print(json.dumps({'phase':'new-tensor-hashes-complete','files':2092}),file=sys.stderr,flush=True)
receipt={'schema':'olmo-granite-route-source-capture-physical-closure/v1','verdict':'PASS_SOURCE_CAPTURE_PHYSICAL_CLOSURE','unix':time.time(),'config':bind(config_path),'result':bind(run/'result.json'),'work':bind(run/'WORK-COMPLETE.json'),'exit':bind(parent/'exit.json'),'installed':installed,'prehash_metadata_validated':True,'new_tensor_files_rehashed':2092,'new_tensor_bytes_rehashed':inventory['bytes'],'new_tensor_bindings':new_bindings,'reused_files_statted':20,'reused_stat_identities':reused_stats,'historical_files_rehashed':0,'task_pids_absent':sorted(pids),'original_lock_released':True,'protected_pid_present':cuda['protected_pid'],'strict_zero_cleanup':True,'contains_tensors':False,'files':metadata_bindings,**FLAGS}
signal.alarm(0)
print(json.dumps({'files':metadata,'closure':receipt},sort_keys=True))
'''


def main() -> None:
    destination = ROOT / "retrieved-capture-v1"
    receipt_path = ROOT / "capture-physical-closure-v1.json"
    error_path = ROOT / "capture-collector-error-v2.json"
    if destination.exists() or receipt_path.exists() or error_path.exists():
        raise FileExistsError("capture collection output already exists")
    manifest = json.loads((ROOT / "upload-manifest-v1.json").read_bytes())
    files = manifest.get("files")
    if not isinstance(files, dict):
        raise ValueError("upload manifest inventory changed")
    installed = {name: value["sha256"] for name, value in files.items()}
    try:
        response = operate.transport()._remote_python(
            "h100", REMOTE_CHECK, [str(operate.REMOTE), json.dumps(installed)], timeout=3600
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
                    "schema": "olmo-granite-route-source-capture-collector-error/v2",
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
    destination.mkdir()
    for name, content in payload["files"].items():
        path = destination / name
        if not path.resolve().is_relative_to(destination.resolve()):
            raise ValueError("metadata path escaped")
        path.parent.mkdir(parents=True, exist_ok=True)
        raw = content.encode("utf8")
        expected = payload["closure"]["files"][name]
        if len(raw) != expected["bytes"] or hashlib.sha256(raw).hexdigest() != expected["sha256"]:
            raise ValueError("metadata transport changed")
        with path.open("xb") as stream:
            stream.write(raw)
    receipt = payload["closure"]
    receipt["collector_sha256"] = sha256(Path(__file__))
    with receipt_path.open("x") as stream:
        json.dump(receipt, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"verdict": receipt["verdict"], "files": len(receipt["files"])}, sort_keys=True))


if __name__ == "__main__":
    main()
