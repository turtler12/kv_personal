"""Collect Qwen coverage-960 metadata and close all 1024 new tensors."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import operate_capture as operate  # pyright: ignore[reportMissingImports]  # noqa: E402

ROOT = operate.ROOT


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
        != "qwen-granite-coverage-960-source-combined-manifest/v1"
        or combined.get("case_ids_sha256") != canonical(list(ordered_ids))
        or combined.get("total_cases") != 1024
        or combined.get("training_cases") != 960
        or combined.get("dev_cases") != 64
        or combined.get("reused_cases") != 0
        or combined.get("new_cases") != 1024
        or combined.get("historical_files_rehashed") != 0
        or combined.get("new_file_hashes_computed_once") != 1024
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
        if row.get("provenance") == "coverage_960_new_source_capture"
    ]
    if (
        len(new) != 1024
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
import fcntl,hashlib,json,math,os,pathlib,signal,subprocess,sys,time
root=pathlib.Path(sys.argv[1]); installed=json.loads(sys.argv[2]); code=root/'code-v1'; parent=root/'attempt-v1'; run=parent/'run-v1'
config_path=code/'protocol-gh200-v1.json'; FLAGS={'quality_certified':False,'qualification_allowed':False,'route_qualified':False,'promotion_allowed':False,'winner_selected':False}
def deadline(_signum,_frame): raise TimeoutError('physical closure exceeded 600 seconds')
signal.signal(signal.SIGALRM,deadline); signal.alarm(600)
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
def integer(value,minimum=0): return type(value) is int and value>=minimum
def owners(value,run_pid,allow_empty=False):
 if (not isinstance(value,list) or any(not isinstance(row,dict) or set(row)!={'pid','used_bytes'} or type(row['pid']) is not int or type(row['used_bytes']) is not int or row['used_bytes']<0 for row in value)
  or len({row['pid'] for row in value})!=len(value)): raise RuntimeError('GPU process evidence changed')
 pids={row['pid'] for row in value}
 if pids!={run_pid} and not (allow_empty and not pids): raise RuntimeError('GPU owner set changed')
 return sum(row['used_bytes'] for row in value if row['pid']==run_pid)
def exit_inherits_launch(launch,end):
 if any(end.get(key)!=value for key,value in launch.items()): raise RuntimeError('exit launch inheritance changed')
def tensor_capacity(inventory,budget):
 value=inventory.get('bytes'); cap=budget.get('source_serialized_bytes_maximum')
 if type(value) is not int or value<0 or type(cap) is not int or cap<=0 or value>cap: raise RuntimeError('serialized tensor capacity changed')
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
top={'schema','worker_id','seed','base_driver','base_config','data','data_readiness','data_construction','exclusions','quartile_clarification','exclusion_registry','data_audit','data_audit_acceptance','preparer_review','dependency_bindings','plan','prospective_inputs','plan_approval','code','cuda','lock','output_root','timeout_seconds','inner_timeout_seconds','model','capture','tensor_budget','flags'}
if (set(config)!=top or config['schema']!='qwen-granite-coverage-960-source-capture-config/v1' or config['worker_id']!='gh200' or config['seed']!=2026100222
 or config['timeout_seconds']!=3600 or config['inner_timeout_seconds']!=3480 or config['flags']!=FLAGS): raise RuntimeError('config contract changed')
cuda=config['cuda']; capture=config['capture']
if (config['output_root']!=str(parent) or config['model']!={'alias':'qwen3','identity':'Qwen/Qwen3-4B-Instruct-2507@cdbee75f17c01a7cc42f958dc650907174af0554','artifact_manifest_sha256':'52d0a66a307d90bb89140cf33f967debafade77164c925e0b3bf69ddc8f9d553','load_dtype':'float16','execution_dtype':'float32'}
 or set(capture)!={'total_cases','training_cases','dev_cases','reused_cases','new_cases','content_dtype','source_only','scored_tokens','total_source_tokens','total_raw_bytes','new_source_tokens','new_raw_bytes','dev_prefix_preprocessing_allowed','dev_continuation_or_target_forward_allowed','recipient_forward_allowed'}
 or any(capture[key]!=value for key,value in {'total_cases':1024,'training_cases':960,'dev_cases':64,'reused_cases':0,'new_cases':1024,'content_dtype':'float32','source_only':True,'scored_tokens':64,'dev_prefix_preprocessing_allowed':True,'dev_continuation_or_target_forward_allowed':False,'recipient_forward_allowed':False}.items())
 or type(capture['total_source_tokens']) is not int or capture['total_source_tokens']<=0 or capture['new_source_tokens']!=capture['total_source_tokens']
 or capture['total_raw_bytes']!=capture['total_source_tokens']*36*2048*4 or capture['new_raw_bytes']!=capture['total_raw_bytes']
 or set(config['tensor_budget'])!={'source_files','source_raw_bytes','source_serialized_bytes_maximum','study_serialized_bytes_maximum','minimum_free_bytes','disk_reserve_bytes'}
 or config['tensor_budget']['source_files']!=1024 or config['tensor_budget']['source_raw_bytes']!=capture['total_raw_bytes']
 or type(config['tensor_budget']['source_serialized_bytes_maximum']) is not int or config['tensor_budget']['source_serialized_bytes_maximum']<=capture['total_raw_bytes'] or config['tensor_budget']['source_serialized_bytes_maximum']>768<<30
 or config['tensor_budget']['study_serialized_bytes_maximum']<config['tensor_budget']['source_serialized_bytes_maximum'] or config['tensor_budget']['minimum_free_bytes']!=config['tensor_budget']['study_serialized_bytes_maximum']+(30<<30) or config['tensor_budget']['disk_reserve_bytes']!=30<<30
 or config['lock']!={'path':'/home/ubuntu/model-mesh-20260926/.counterfactual-cuda-fp32.lock','device':64769,'inode':19190451}
 or cuda!={'gpu_uuid':'GPU-6921986c-762e-7cca-b03f-abc354e13109','device':'cuda:0','external_owner_baseline':[],'minimum_free_bytes':50<<30,'allocator_limit_bytes':44<<30,'process_ceiling_bytes':43<<30,'minimum_host_available_bytes':64<<30,'process_rss_ceiling_bytes':64<<30,'disk_reserve_bytes':30<<30}): raise RuntimeError('fixed capture contract changed')
for key in ('base_driver','base_config','data','data_readiness','data_construction','exclusions','quartile_clarification','exclusion_registry','data_audit','data_audit_acceptance','preparer_review','dependency_bindings','plan','prospective_inputs','plan_approval'):
 check_binding(config[key],pathlib.Path(config[key]['path']))
for value in config['code'].values(): check_binding(value,pathlib.Path(value['path']))
dispatch=read(parent/'dispatch.json'); monitor=read(parent/'monitor-launch.json'); launch=read(parent/'launch.json'); end=read(parent/'exit.json'); runrow=read(run/'RUN.json'); work=read(run/'WORK-COMPLETE.json'); result=read(run/'result.json')
for label,row in (('dispatch',dispatch),('monitor',monitor),('launch',launch),('exit',end),('run',runrow),('work',work),('result',result)): flags(row,label)
exact(dispatch,{'schema','monitor_pid','unix','config_sha256','output',*FLAGS},'dispatch'); exact(monitor,{*dispatch,'arguments'},'monitor')
exact(launch,{'pid','monitor_pid','started_unix','timeout_seconds','config_sha256','cublas_workspace_config',*FLAGS},'launch'); exact(end,{*launch,'finished_unix','returncode','timed_out','signals_received','signals_sent','child_reaped'},'exit')
exit_inherits_launch(launch,end)
exact(runrow,{'schema','pid','started_unix','config_sha256',*FLAGS},'RUN'); exact(work,{'schema','pid','completed_unix','config_sha256','result',*FLAGS},'WORK')
if (dispatch['schema']!='qwen-granite-coverage-960-source-capture-dispatch/v1' or monitor['schema']!='qwen-granite-coverage-960-source-capture-monitor-launch/v1'
 or runrow['schema']!='qwen-granite-coverage-960-source-capture-run/v1' or work['schema']!='qwen-granite-coverage-960-source-capture-work-complete/v1'
 or dispatch['output']!=str(run) or monitor['output']!=str(run) or not dispatch['config_sha256']==monitor['config_sha256']==launch['config_sha256']==runrow['config_sha256']==work['config_sha256']==config_sha
 or not dispatch['monitor_pid']==monitor['monitor_pid']==launch['monitor_pid'] or not launch['pid']==end['pid']==runrow['pid']==work['pid']
 or launch['timeout_seconds']!=3600 or launch['cublas_workspace_config']!=':4096:8' or end['returncode']!=0 or end['timed_out'] is not False
 or end['signals_received']!=[] or end['signals_sent']!=[] or end['child_reaped'] is not True or work['result']!=bind(run/'result.json')): raise RuntimeError('lifecycle changed')
times=[dispatch['unix'],monitor['unix'],launch['started_unix'],runrow['started_unix'],work['completed_unix'],end['finished_unix']]
if any(not finite(value) or value<=0 for value in times) or dispatch['unix']!=monitor['unix'] or launch['started_unix']>runrow['started_unix'] or runrow['started_unix']>work['completed_unix'] or work['completed_unix']>end['finished_unix']: raise RuntimeError('lifecycle chronology changed')
for name in ('FAILED.json','primary-error.json','cleanup-error.json'):
 if (run/name).exists(): raise RuntimeError('failure marker present: '+name)
if (parent/'error.json').exists(): raise RuntimeError('launcher failure marker present')
input_keys=('base_driver','base_config','data','data_readiness','data_construction','exclusions','quartile_clarification','data_audit','data_audit_acceptance','preparer_review','dependency_bindings','exclusion_registry','plan','prospective_inputs','plan_approval')
result_keys={'schema','config_sha256','total_cases','training_cases','dev_cases','reused_cases','new_cases','new_bytes','runtime_seconds','source_only','source_model_loaded_then_cleaned','target_model_loaded','training_performed','dev_continuation_or_target_forward_performed','recipient_forward_performed','model_frozen',*input_keys,'admission','storage_admission','runtime_controls','parameter_before','parameter_after','resources','timings','new_captures','combined_manifest','captures_frozen','tensor_inventory','cleanup','strict_zero',*FLAGS}
exact(result,result_keys,'result')
if (result['schema']!='qwen-granite-coverage-960-source-capture-result/v1' or result['config_sha256']!=config_sha or result['total_cases']!=1024 or result['training_cases']!=960 or result['dev_cases']!=64 or result['reused_cases']!=0
 or result['new_cases']!=1024 or not finite(result['runtime_seconds']) or result['runtime_seconds']<=0 or result['source_only'] is not True or result['source_model_loaded_then_cleaned'] is not True
 or result['target_model_loaded'] is not False or result['training_performed'] is not False or result['dev_continuation_or_target_forward_performed'] is not False or result['recipient_forward_performed'] is not False or result['model_frozen'] is not True or result['strict_zero'] is not True): raise RuntimeError('result contract changed')
for key in input_keys:
 if result[key]!=config[key]: raise RuntimeError('result input binding changed: '+key)
bound={'admission':'admission.json','storage_admission':'storage-admission.json','runtime_controls':'runtime-controls.json','parameter_before':'parameter-before.json','parameter_after':'parameter-after.json','resources':'resources.jsonl','timings':'source/timings.json','new_captures':'source/new-captures.jsonl','combined_manifest':'source/combined-manifest.json','captures_frozen':'source/SOURCE-CAPTURES-FROZEN.json','tensor_inventory':'tensor-inventory.json','cleanup':'source-cleanup.json'}
for key,name in bound.items(): check_binding(result[key],run/name)
data=read(pathlib.Path(config['data']['path'])); training=data['training_cases']; validation=data['validation_cases']; order=data['training_order']; ordered=[row['case_id'] for row in order]+[row['id'] for row in validation]; indexed={row['id']:row for row in [*training,*validation]}
if (data.get('schema')!='qwen-granite-coverage-960-cases/v1' or len(training)!=960 or len(validation)!=64 or len(order)!=960 or len(ordered)!=1024 or len(set(ordered))!=1024 or set(ordered)!=set(indexed) or canonical(order)!=data['training_order_sha256']
 or any(row.get('study_split')!='training' for row in training) or any(row.get('study_split')!='candidate_validation' for row in validation) or len({row.get('article_sha256') for row in [*training,*validation]})!=1024): raise RuntimeError('coverage-960 data changed')
total_tokens=sum(indexed[case]['render_checks']['qwen3']['prefix_tokens'] for case in ordered)
if (capture['total_source_tokens']!=total_tokens or capture['new_source_tokens']!=total_tokens or capture['total_raw_bytes']!=total_tokens*36*2048*4 or capture['new_raw_bytes']!=total_tokens*36*2048*4): raise RuntimeError('capture capacity arithmetic changed')
readiness=read(pathlib.Path(config['data_readiness']['path'])); construction=read(pathlib.Path(config['data_construction']['path'])); exclusions=read(pathlib.Path(config['exclusions']['path'])); clarification=read(pathlib.Path(config['quartile_clarification']['path'])); registry=read(pathlib.Path(config['exclusion_registry']['path'])); audit=read(pathlib.Path(config['data_audit']['path'])); acceptance=read(pathlib.Path(config['data_audit_acceptance']['path'])); preparer_review=read(pathlib.Path(config['preparer_review']['path'])); dependencies=read(pathlib.Path(config['dependency_bindings']['path'])); approval=read(pathlib.Path(config['plan_approval']['path']))
lineage=dependencies.get('selected_row_reservation_lineage'); retry=data.get('selected_row_reservation'); semantics='reserve_selected_rows_only_after_balanced_bucket_pass'; lineage_keys={'predecessor_preparer','predecessor_tests','predecessor_review','predecessor_failure','original_failure','repair_note'}; retry_keys={'preparer','tests','preparer_review','audit','dependencies','exclusion_registry','audit_acceptance','lineage','reservation_semantics','scientific_selection_criteria_changed','previous_per_stratum','required_per_stratum'}
if (not isinstance(lineage,dict) or set(lineage)!=lineage_keys or audit.get('selected_row_reservation_lineage')!=lineage or acceptance.get('selected_row_reservation_lineage')!=lineage
 or not isinstance(retry,dict) or set(retry)!=retry_keys or retry.get('lineage')!=lineage or retry.get('reservation_semantics')!=semantics or retry.get('scientific_selection_criteria_changed') is not True or retry.get('previous_per_stratum')!=240 or retry.get('required_per_stratum')!=120
 or not same_content(retry.get('preparer_review'),config['preparer_review']) or not same_content(retry.get('audit'),config['data_audit']) or not same_content(retry.get('dependencies'),config['dependency_bindings'])
 or not same_content(retry.get('exclusion_registry'),config['exclusion_registry']) or not same_content(retry.get('audit_acceptance'),config['data_audit_acceptance'])
 or any(row.get('selected_row_reservation')!=retry for row in (readiness,construction,exclusions))): raise RuntimeError('selected-row reservation lineage changed')
if (readiness.get('schema')!='qwen-granite-coverage-960-data-readiness/v1' or readiness.get('verdict')!='PASS_FROZEN_QWEN_GRANITE_COVERAGE_960_DATA' or readiness.get('cases_sha256')!=canonical(data)
 or readiness.get('construction_sha256')!=canonical(construction) or readiness.get('exclusions_sha256')!=canonical(exclusions) or not same_content(readiness.get('data_audit'),config['data_audit']) or not same_content(readiness.get('audit_acceptance'),config['data_audit_acceptance']) or not same_content(readiness.get('preparer_review'),config['preparer_review'])
 or not same_content(readiness.get('dependency_bindings'),config['dependency_bindings']) or readiness.get('launch_approved') is not False): raise RuntimeError('data readiness changed')
if (construction.get('schema')!='qwen-granite-coverage-960-data-construction/v1' or exclusions.get('schema')!='qwen-granite-coverage-960-exclusions/v1'
 or registry.get('schema')!='qwen-granite-coverage-960-exclusion-registry/v1' or not same_content(exclusions.get('audit_exclusion_registry'),config['exclusion_registry'])): raise RuntimeError('data construction or exclusions changed')
if (audit.get('schema')!='qwen-granite-coverage-960-data-availability-audit/v1' or audit.get('selection_seed')!=2026100301 or audit.get('runtime_seed')!=2026100222
 or audit.get('candidate_training_cases')!=training or audit.get('candidate_validation_cases')!=validation or audit.get('source_prefix_tokens_total')!=total_tokens or audit.get('storage_projection',{}).get('source_capture_raw_bytes')!=capture['total_raw_bytes']
 or audit.get('training_candidate_availability',{}).get('predecessor_algorithm_reused') is not True or audit.get('training_candidate_availability',{}).get('selection_algorithm_changed') is not False or audit.get('training_candidate_availability',{}).get('fixed_per_stratum_changed_from_predecessor') is not True or audit.get('training_candidate_availability',{}).get('previous_per_stratum')!=240 or audit.get('training_candidate_availability',{}).get('required_per_stratum')!=120 or audit.get('training_candidate_availability',{}).get('scientific_selection_criteria_changed') is not True
 or audit.get('training_candidate_availability',{}).get('candidate_reservation_semantics')!=semantics): raise RuntimeError('availability audit changed')
quartile_keys={'schema','data_audit','historical_reference_helper_metadata','reference_quartile_definitions','selected_counts','case_ids_sha256','training_order_sha256','historical_count_semantics','selection_reperformed','cohort_changed',*FLAGS}; buckets=('approximately-256','approximately-512'); strata=('q1','q2','q3','q4'); reference=audit.get('granite_prefix_quartile_matching')
definitions={bucket:{key:reference[bucket][key] for key in ('cut_prefix_token_article_tuples','reference_order_sha256','reference_train_cases')} for bucket in buckets} if isinstance(reference,dict) and set(reference)==set(buckets) else None
counts={split:{bucket:{label:sum(row.get('prefix_bucket')==bucket and row.get('granite_prefix_quantile_stratum')==label for row in data[split+'_cases']) for label in strata} for bucket in buckets} for split in ('training','validation')}
normalized={bucket:{**definitions[bucket],'selected_train_per_stratum':counts['training'][bucket],'selected_dev_per_stratum':counts['validation'][bucket]} for bucket in buckets} if definitions is not None else None
raw_ids=[row.get('id') for row in [*audit.get('candidate_training_cases',[]),*audit.get('candidate_validation_cases',[])]]
if (set(clarification)!=quartile_keys or clarification.get('schema')!='qwen-granite-coverage-960-quartile-clarification/v1' or not same_content(clarification.get('data_audit'),config['data_audit'])
 or clarification.get('historical_reference_helper_metadata')!=reference or clarification.get('reference_quartile_definitions')!=definitions or clarification.get('selected_counts')!=counts
 or clarification.get('case_ids_sha256')!=canonical(raw_ids) or clarification.get('training_order_sha256')!=audit.get('training_order_sha256') or clarification.get('selection_reperformed') is not False or clarification.get('cohort_changed') is not False
 or not isinstance(clarification.get('historical_count_semantics'),str) or 'historical helper metadata' not in clarification['historical_count_semantics'] or data.get('granite_prefix_quartile_matching')!=normalized
 or any(counts['training'][bucket][label]!=120 or counts['validation'][bucket][label]!=8 for bucket in buckets for label in strata)): raise RuntimeError('quartile clarification changed')
if (any(not same_content(row.get('quartile_clarification'),config['quartile_clarification']) for row in (data,readiness,construction,exclusions))): raise RuntimeError('quartile clarification binding changed')
if (set(acceptance)!={'schema','verdict','approved','candidate_historical_overlap_count','selection_outcome_blind','model_forward_performed','tensor_values_read','gpu_used','network_used','data_audit','exclusion_registry','dependency_bindings','preparer_review','quartile_clarification','selected_row_reservation_lineage',*FLAGS} or acceptance.get('schema')!='qwen-granite-coverage-960-data-audit-independent-acceptance/v1' or acceptance.get('verdict')!='ACCEPT_FRESH_BALANCED_960_TRAIN_64_DEV' or acceptance.get('approved') is not True or acceptance.get('candidate_historical_overlap_count')!=0 or acceptance.get('selection_outcome_blind') is not True or any(acceptance.get(name) is not False for name in ('model_forward_performed','tensor_values_read','gpu_used','network_used'))
 or not same_content(acceptance.get('data_audit'),config['data_audit']) or not same_content(acceptance.get('exclusion_registry'),config['exclusion_registry']) or not same_content(acceptance.get('dependency_bindings'),config['dependency_bindings']) or not same_content(acceptance.get('preparer_review'),config['preparer_review']) or not same_content(acceptance.get('quartile_clarification'),config['quartile_clarification'])): raise RuntimeError('data audit acceptance changed')
if (set(preparer_review)!={'schema','verdict','approved','preparer','tests','plan','prospective_inputs','prospective_plan_review','h_fresh_dev_acceptance','h_fresh_dev_candidate','initial_availability_failure','exact_pool_availability_failure','dependencies','tokenizers','parquet_files','candidate_pool_availability',*lineage_keys,*FLAGS} or preparer_review.get('schema')!='qwen-granite-coverage-960-data-preparer-review/v1'
 or preparer_review.get('verdict')!='APPROVE_METADATA_ONLY_COVERAGE_960_PREPARER' or preparer_review.get('approved') is not True
 or any(preparer_review.get(name)!=row for name,row in lineage.items())): raise RuntimeError('preparer review changed')
if dependencies.get('schema')!='qwen-granite-coverage-960-data-audit-dependencies/v1': raise RuntimeError('dependency bindings changed')
if (approval.get('schema')!='qwen-granite-coverage-960-prospective-plan-review/v1' or approval.get('verdict')!='APPROVE_FIXED_COVERAGE_960_PLAN' or approval.get('approved') is not True
 or approval.get('scope')!='prospective_plan_only' or approval.get('gpu_execution_approved') is not False
 or approval.get('inputs',{}).get('plan',{}).get('sha256')!=config['plan']['sha256']
 or approval.get('inputs',{}).get('prospective_inputs',{}).get('sha256')!=config['prospective_inputs']['sha256']): raise RuntimeError('plan approval changed')
for label,row in (('readiness',readiness),('construction',construction),('exclusions',exclusions),('quartile clarification',clarification),('availability audit',audit),('audit acceptance',acceptance),('preparer review',preparer_review),('plan approval',approval)): flags(row,label)
combined=read(run/'source/combined-manifest.json'); flags(combined,'combined manifest'); records=combined.get('records')
exact(combined,{'schema','records','case_ids_sha256','total_cases','training_cases','dev_cases','reused_cases','new_cases','new_bytes','historical_files_rehashed','new_file_hashes_computed_once','source_model','content_dtype','source_only','dev_continuation_or_target_forward_performed','recipient_forward_performed',*FLAGS},'combined manifest')
if (combined['schema']!='qwen-granite-coverage-960-source-combined-manifest/v1' or combined['case_ids_sha256']!=canonical(ordered) or combined['total_cases']!=1024 or combined['training_cases']!=960 or combined['dev_cases']!=64
 or combined['reused_cases']!=0 or combined['new_cases']!=1024 or combined['historical_files_rehashed']!=0 or combined['new_file_hashes_computed_once']!=1024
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
  or row.get('source_artifact_manifest_sha256')!=config['model']['artifact_manifest_sha256'] or row.get('provenance')!='coverage_960_new_source_capture'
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
 statrow=row.get('stat_identity')
 if (not isinstance(value,dict) or set(value)!={'path','bytes','sha256'} or value['path']!=str(expected)
  or not isinstance(statrow,dict) or set(statrow)!={'path','bytes','device','inode','mtime_ns'} or statrow.get('path')!=str(expected) or statrow.get('bytes')!=value['bytes']
  or any(not integer(statrow.get(key)) for key in ('bytes','device','inode','mtime_ns'))): raise RuntimeError('new capture identity changed')
 new.append(row)
if len(new)!=1024: raise RuntimeError('capture counts changed')
new_rows=lines(run/'source/new-captures.jsonl')
if new_rows!=new: raise RuntimeError('new capture journal changed')
frozen=read(run/'source/SOURCE-CAPTURES-FROZEN.json'); flags(frozen,'capture freeze')
exact(frozen,{'schema','manifest','new_manifest','new_files','new_bytes','source_only','target_model_loaded','training_performed','dev_continuation_or_target_forward_performed','recipient_forward_performed','frozen_unix',*FLAGS},'capture freeze')
if (frozen['schema']!='qwen-granite-coverage-960-source-captures-frozen/v1' or frozen['manifest']!=bind(run/'source/combined-manifest.json') or frozen['new_manifest']!=bind(run/'source/new-captures.jsonl')
 or frozen['new_files']!=1024 or frozen['new_bytes']!=combined['new_bytes'] or frozen['source_only'] is not True or frozen['target_model_loaded'] is not False or frozen['training_performed'] is not False
 or frozen['dev_continuation_or_target_forward_performed'] is not False or frozen['recipient_forward_performed'] is not False or not finite(frozen['frozen_unix']) or frozen['frozen_unix']<=0): raise RuntimeError('capture freeze changed')
inventory=read(run/'tensor-inventory.json'); flags(inventory,'tensor inventory')
exact(inventory,{'schema','records','files','bytes','new_content_hashes_computed_once_at_finalization','historical_content_rehashed',*FLAGS},'tensor inventory')
tensor_capacity(inventory,config['tensor_budget'])
if (inventory['schema']!='qwen-granite-coverage-960-source-tensor-inventory/v1' or inventory['records']!=[{'case_id':row['case_id'],'file':row['file']} for row in new]
 or inventory['files']!=1024 or inventory['bytes']!=sum(row['file']['bytes'] for row in new) or inventory['new_content_hashes_computed_once_at_finalization'] is not True
 or inventory['historical_content_rehashed'] is not False or inventory['bytes']!=combined['new_bytes'] or result['new_bytes']!=inventory['bytes']): raise RuntimeError('tensor inventory changed')
before=read(run/'parameter-before.json'); after=read(run/'parameter-after.json'); manifest(before,'model before'); manifest(after,'model after')
if before!=after: raise RuntimeError('source model changed')
cleanup=read(run/'source-cleanup.json')
if set(cleanup)!={'allocated_bytes','reserved_bytes','strict_zero'} or cleanup.get('strict_zero') is not True or cleanup.get('allocated_bytes')!=0 or cleanup.get('reserved_bytes')!=0: raise RuntimeError('strict cleanup changed')
controls=read(run/'runtime-controls.json'); flags(controls,'runtime controls')
exact(controls,{'schema','seed','cuda_seeded','cublas_workspace_config','cuda_visible_devices','deterministic_algorithms','matmul_allow_tf32','cudnn_allow_tf32','allocator_limit_bytes','device_total_memory',*FLAGS},'runtime controls')
if (controls['schema']!='qwen-granite-coverage-960-source-runtime-controls/v1' or controls['seed']!=2026100222 or controls['cuda_seeded'] is not True
 or controls['cublas_workspace_config']!=':4096:8' or controls['cuda_visible_devices']!=config['cuda']['gpu_uuid'] or controls['deterministic_algorithms'] is not True
 or controls['matmul_allow_tf32'] is not False or controls['cudnn_allow_tf32'] is not False or controls['allocator_limit_bytes']!=config['cuda']['allocator_limit_bytes']
 or type(controls['device_total_memory']) is not int or controls['device_total_memory']<=config['cuda']['allocator_limit_bytes']): raise RuntimeError('runtime controls changed')
cuda=config['cuda']; admission=read(run/'admission.json')
exact(admission,{'schema','gpu','host_memory','processes','own_bytes','free_disk_bytes','unix'},'admission')
if (set(admission['gpu'])!={'uuid','free_bytes','total_bytes'} or set(admission['host_memory'])!={'available_bytes','process_rss_bytes'}
 or admission['schema']!='qwen-granite-coverage-960-source-capture-admission/v1'
 or admission['processes']!=cuda['external_owner_baseline'] or admission['own_bytes']!=0 or admission['gpu']['uuid']!=cuda['gpu_uuid']
 or not all(integer(admission['gpu'][key]) for key in ('free_bytes','total_bytes')) or not all(integer(admission['host_memory'][key]) for key in ('available_bytes','process_rss_bytes')) or not integer(admission['free_disk_bytes'])
 or admission['gpu']['free_bytes']<cuda['minimum_free_bytes'] or admission['host_memory']['available_bytes']<cuda['minimum_host_available_bytes']
 or admission['host_memory']['process_rss_bytes']>cuda['process_rss_ceiling_bytes'] or admission['free_disk_bytes']<cuda['disk_reserve_bytes']
 or not finite(admission['unix']) or admission['unix']<runrow['started_unix']): raise RuntimeError('admission changed')
storage=read(run/'storage-admission.json'); flags(storage,'storage admission')
exact(storage,{'schema','source_serialized_bytes_maximum','study_serialized_bytes_maximum','minimum_free_bytes','reserve_bytes','free_bytes','passed',*FLAGS},'storage admission')
if (storage['schema']!='qwen-granite-coverage-960-source-capture-storage-admission/v1' or storage['source_serialized_bytes_maximum']!=config['tensor_budget']['source_serialized_bytes_maximum']
 or storage['study_serialized_bytes_maximum']!=config['tensor_budget']['study_serialized_bytes_maximum'] or storage['minimum_free_bytes']!=config['tensor_budget']['minimum_free_bytes']
 or storage['reserve_bytes']!=config['tensor_budget']['disk_reserve_bytes'] or storage['free_bytes']<config['tensor_budget']['minimum_free_bytes'] or storage['passed'] is not True): raise RuntimeError('storage admission changed')
resources=lines(run/'resources.jsonl'); expected=['source-model-loaded',*[f'source-{value}-before-write' for value in range(1,capture['total_cases']+1)],'source-captures-frozen']
if [row.get('stage') for row in resources]!=expected: raise RuntimeError('resource stages changed')
for row in resources:
 exact(row,{'stage','gpu','host_memory','processes','own_bytes','free_disk_bytes','unix','allocated_bytes','reserved_bytes','peak_allocated_bytes','peak_reserved_bytes'},'resource row')
 if (set(row['gpu'])!={'uuid','free_bytes','total_bytes'} or set(row['host_memory'])!={'available_bytes','process_rss_bytes'}
  or not all(integer(row['gpu'][key]) for key in ('free_bytes','total_bytes')) or not all(integer(row['host_memory'][key]) for key in ('available_bytes','process_rss_bytes'))
  or not all(integer(row[key]) for key in ('own_bytes','free_disk_bytes','allocated_bytes','reserved_bytes','peak_allocated_bytes','peak_reserved_bytes'))
  or not finite(row['unix']) or row['unix']<runrow['started_unix'] or row['unix']>work['completed_unix']
  or row['own_bytes']!=owners(row['processes'],launch['pid']) or row['own_bytes']>cuda['process_ceiling_bytes'] or row['host_memory']['process_rss_bytes']>cuda['process_rss_ceiling_bytes']
  or row['host_memory']['available_bytes']<cuda['minimum_host_available_bytes'] or row['free_disk_bytes']<cuda['disk_reserve_bytes'] or row['gpu']['uuid']!=cuda['gpu_uuid']
  or row['allocated_bytes']>cuda['allocator_limit_bytes'] or row['reserved_bytes']>cuda['allocator_limit_bytes'] or row['peak_allocated_bytes']>cuda['allocator_limit_bytes']
  or row['peak_reserved_bytes']>cuda['allocator_limit_bytes']): raise RuntimeError('resource cap changed')
timings=read(run/'source/timings.json'); flags(timings,'timings')
exact(timings,{'schema','model_load_seconds','parameter_manifest_before_seconds','capture_seconds','parameter_manifest_after_seconds','total_seconds',*FLAGS},'timings')
if timings.get('schema')!='qwen-granite-coverage-960-source-capture-timings/v1' or any(not finite(timings.get(key)) or timings[key]<=0 for key in ('model_load_seconds','capture_seconds','total_seconds')) or any(not finite(timings.get(key)) or timings[key]<0 for key in ('parameter_manifest_before_seconds','parameter_manifest_after_seconds')) or timings['total_seconds']<timings['model_load_seconds']+timings['capture_seconds']: raise RuntimeError('timings changed')
pids={launch['pid'],launch['monitor_pid']}
if len(pids)!=2 or any(pathlib.Path('/proc',str(pid)).exists() for pid in pids): raise RuntimeError('task still alive')
with pathlib.Path(config['lock']['path']).open('r') as lock:
 identity=os.fstat(lock.fileno())
 if (identity.st_dev,identity.st_ino)!=(config['lock']['device'],config['lock']['inode']): raise RuntimeError('lock changed')
 fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB); fcntl.flock(lock.fileno(),fcntl.LOCK_UN)
raw=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,used_gpu_memory','--format=csv,noheader,nounits'],text=True,timeout=15)
gpu_owners={int(parts[1].strip()) for line in raw.splitlines() if line.strip() for parts in [line.split(',')] if parts[0].strip()==cuda['gpu_uuid']}
if gpu_owners!=set(cuda['external_owner_baseline']): raise RuntimeError('GPU owner closure changed')
metadata={};metadata_bindings={}
for path in sorted(parent.rglob('*')):
 if path.is_symlink(): raise RuntimeError('symlink in output')
 if path.is_file() and path.suffix!='.pt':
  if path.suffix not in {'.json','.jsonl','.log'}: raise RuntimeError('unexpected output file')
  name=str(path.relative_to(parent)); raw=path.read_bytes(); metadata[name]=raw.decode('utf8'); metadata_bindings[name]={'path':str(path),'bytes':len(raw),'sha256':hashlib.sha256(raw).hexdigest()}
expected_metadata={'dispatch.json','monitor-launch.json','monitor.log','launch.json','run.log','exit.json','run-v1/RUN.json','run-v1/admission.json','run-v1/storage-admission.json','run-v1/runtime-controls.json','run-v1/resources.jsonl','run-v1/parameter-before.json','run-v1/parameter-after.json','run-v1/source-cleanup.json','run-v1/tensor-inventory.json','run-v1/result.json','run-v1/WORK-COMPLETE.json','run-v1/source/new-captures.jsonl','run-v1/source/combined-manifest.json','run-v1/source/SOURCE-CAPTURES-FROZEN.json','run-v1/source/timings.json'}
if set(metadata)!=expected_metadata or sum(value['bytes'] for value in metadata_bindings.values())>256*1024*1024: raise RuntimeError('metadata inventory changed')
expected_tensors={run/f'source/new/{index:04d}.pt' for index in range(1024)}
observed_tensors={path for path in parent.rglob('*.pt')}
if observed_tensors!=expected_tensors: raise RuntimeError('tensor physical inventory changed')
print(json.dumps({'phase':'prehash-metadata-validated'}),file=sys.stderr,flush=True)
def observe(row):
 path=pathlib.Path(row['file']['path'])
 if path.is_symlink() or not path.is_file(): raise RuntimeError('new source tensor is not regular: '+str(path))
 if stat(path)!=row['stat_identity']: raise RuntimeError('new source tensor stat changed: '+str(path))
 value=bind(path)
 if value!=row['file']: raise RuntimeError('new source tensor changed: '+str(path))
 if stat(path)!=row['stat_identity']: raise RuntimeError('new source tensor stat changed during hash: '+str(path))
 return value
executor=ThreadPoolExecutor(max_workers=4)
try:
 new_bindings=[]
 for value in executor.map(observe,new):
  new_bindings.append(value)
  if len(new_bindings)%64==0 or len(new_bindings)==1024:
   print(json.dumps({'phase':'new-tensor-hash-progress','verified_files':len(new_bindings),'total_files':1024}),file=sys.stderr,flush=True)
except BaseException:
 executor.shutdown(wait=False,cancel_futures=True)
 raise
else:
 executor.shutdown(wait=True,cancel_futures=True)
if sum(value['bytes'] for value in new_bindings)!=inventory['bytes']: raise RuntimeError('new tensor total changed')
print(json.dumps({'phase':'new-tensor-hashes-complete','files':1024}),file=sys.stderr,flush=True)
receipt={'schema':'qwen-granite-coverage-960-source-capture-physical-closure/v1','verdict':'PASS_SOURCE_CAPTURE_PHYSICAL_CLOSURE','unix':time.time(),'config':bind(config_path),'result':bind(run/'result.json'),'work':bind(run/'WORK-COMPLETE.json'),'exit':bind(parent/'exit.json'),'installed':installed,'prehash_metadata_validated':True,'new_tensor_files_rehashed':1024,'new_tensor_bytes_rehashed':inventory['bytes'],'new_tensor_bindings':new_bindings,'reused_files_statted':0,'reused_stat_identities':[],'historical_files_rehashed':0,'task_pids_absent':sorted(pids),'original_lock_released':True,'external_owner_baseline':cuda['external_owner_baseline'],'strict_zero_cleanup':True,'contains_tensors':False,'files':metadata_bindings,**FLAGS}
signal.alarm(0)
print(json.dumps({'files':metadata,'closure':receipt},sort_keys=True))
"""


def record_failure(error_path: Path, failure: BaseException) -> None:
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
                "schema": "qwen-granite-coverage-960-source-capture-collector-error/v1",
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


def main() -> None:
    destination = ROOT / "retrieved-capture-v1"
    receipt_path = ROOT / "capture-physical-closure-v1.json"
    error_path = ROOT / "capture-collector-error-v1.json"
    if destination.exists() or receipt_path.exists() or error_path.exists():
        raise FileExistsError("capture collection output already exists")
    try:
        manifest = json.loads((ROOT / "upload-manifest-v1.json").read_bytes())
        files = manifest.get("files")
        if not isinstance(files, dict) or any(
            not isinstance(name, str)
            or not isinstance(value, Mapping)
            or set(value) != {"path", "bytes", "sha256"}
            or not isinstance(value["sha256"], str)
            or len(value["sha256"]) != 64
            for name, value in files.items()
        ):
            raise ValueError("upload manifest inventory changed")
        installed = {name: value["sha256"] for name, value in files.items()}
        response = operate.transport()._remote_python(
            "gh200",
            REMOTE_CHECK,
            [str(operate.REMOTE), json.dumps(installed)],
            timeout=600,
        )
        payload = json.loads(response.stdout)
        receipt = payload.get("closure")
        transported = payload.get("files")
        if (
            not isinstance(receipt, dict)
            or receipt.get("schema")
            != "qwen-granite-coverage-960-source-capture-physical-closure/v1"
            or receipt.get("verdict") != "PASS_SOURCE_CAPTURE_PHYSICAL_CLOSURE"
            or receipt.get("contains_tensors") is not False
            or any(receipt.get(key) is not value for key, value in FLAGS.items())
            or not isinstance(transported, dict)
            or set(transported) != set(receipt.get("files", {}))
            or any(Path(name).suffix == ".pt" for name in transported)
        ):
            raise ValueError("metadata transport inventory changed")
        destination.mkdir()
        for name, content in transported.items():
            if not isinstance(content, str):
                raise ValueError("metadata transport content changed")
            path = destination / name
            if not path.resolve().is_relative_to(destination.resolve()):
                raise ValueError("metadata path escaped")
            path.parent.mkdir(parents=True, exist_ok=True)
            raw = content.encode("utf8")
            expected = receipt["files"][name]
            if (
                len(raw) != expected["bytes"]
                or hashlib.sha256(raw).hexdigest() != expected["sha256"]
            ):
                raise ValueError("metadata transport changed")
            with path.open("xb") as stream:
                stream.write(raw)
        receipt["collector_sha256"] = sha256(Path(__file__))
        with receipt_path.open("x") as stream:
            json.dump(receipt, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
    except BaseException as failure:
        if not error_path.exists():
            record_failure(error_path, failure)
        raise RuntimeError(f"capture closure failed; see {error_path}") from None
    print(
        json.dumps(
            {"verdict": receipt["verdict"], "files": len(receipt["files"])},
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
