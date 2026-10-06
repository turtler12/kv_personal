"""Collect metadata once and physically close the bounded adapter-fit probe."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import operate  # noqa: E402


FLAGS = {
    name: False
    for name in (
        "quality_certified",
        "qualification_allowed",
        "route_qualified",
        "promotion_allowed",
        "winner_selected",
    )
}
FLOOR = 1e-7


def replay_fit_gate(start: Sequence[float], end: Sequence[float]) -> dict[str, Any]:
    values = [float(value) for value in [*start, *end]]
    if (
        len(start) != 4
        or len(end) != 4
        or any(not math.isfinite(value) or value < -1e-5 for value in values)
    ):
        raise ValueError("fit KL evidence changed")
    start_mean = sum(map(float, start)) / 4
    end_mean = sum(map(float, end)) / 4
    positive = sum(float(before) > float(after) for before, after in zip(start, end, strict=True))
    at_floor = all(abs(float(value)) <= FLOOR for value in [*start, *end])
    improved = start_mean > FLOOR and end_mean <= 0.90 * start_mean and positive >= 3
    return {
        "baseline_assessable": start_mean > FLOOR,
        "mean_kl_start": start_mean,
        "mean_kl_end": end_mean,
        "mean_kl_reduction": start_mean - end_mean,
        "endpoint_to_start_ratio": None if start_mean == 0 else end_mean / start_mean,
        "positive_cases": positive,
        "passed": at_floor or improved,
        "classification": (
            "FIT_AT_NUMERICAL_FLOOR"
            if at_floor
            else "FIT_IMPROVED"
            if improved
            else "FIT_NOT_DEMONSTRATED"
        ),
    }


def validate_tensor_inventory(
    inventory: Mapping[str, Any], observed: Mapping[str, Mapping[str, Any]]
) -> None:
    if (
        inventory.get("schema") != "qwen-granite-adapter-fit-tensor-inventory/v1"
        or inventory.get("content_hashes_computed_once_at_finalization") is not True
        or any(inventory.get(name) != value for name, value in FLAGS.items())
    ):
        raise ValueError("tensor inventory scope changed")
    records = inventory.get("records")
    if not isinstance(records, list) or len(records) != 43:
        raise ValueError("tensor inventory count changed")
    paths: list[str] = []
    counts: dict[str, int] = {}
    total = 0
    for record in records:
        if not isinstance(record, Mapping) or set(record) not in (
            {"kind", "case_id", "file"},
            {"kind", "label", "file"},
        ):
            raise ValueError("tensor inventory row changed")
        kind = record["kind"]
        counts[kind] = counts.get(kind, 0) + 1
        binding = record["file"]
        if not isinstance(binding, Mapping) or set(binding) != {"path", "bytes", "sha256"}:
            raise ValueError("tensor binding changed")
        path = str(binding["path"])
        paths.append(path)
        if observed.get(path) != binding:
            raise ValueError("physical tensor binding changed")
        total += int(binding["bytes"])
    if len(set(paths)) != 43 or counts != {
        "source_capture": 20,
        "target_capture": 16,
        "native_logits": 4,
        "adapter_checkpoint": 3,
    }:
        raise ValueError("tensor inventory kinds changed")
    if inventory.get("files") != 43 or inventory.get("bytes") != total:
        raise ValueError("tensor inventory totals changed")


def validate_capture_index(
    records: Mapping[str, Mapping[str, Any]],
    ordered_ids: Sequence[str],
    expected_paths: Sequence[str],
) -> None:
    """Validate identity/path order without relying on JSON object key order."""

    if len(records) != len(ordered_ids) or set(records) != set(ordered_ids):
        raise ValueError("capture identity inventory changed")
    if len(expected_paths) != len(ordered_ids):
        raise ValueError("capture path inventory changed")
    for case_id, expected_path in zip(ordered_ids, expected_paths, strict=True):
        binding = records[case_id].get("file")
        if (
            not isinstance(binding, Mapping)
            or set(binding) != {"path", "bytes", "sha256"}
            or binding["path"] != expected_path
            or not isinstance(binding["bytes"], int)
            or binding["bytes"] <= 0
            or not isinstance(binding["sha256"], str)
            or len(binding["sha256"]) != 64
        ):
            raise ValueError("capture path binding changed")


def validate_checkpoint_labels(records: Sequence[Mapping[str, Any]]) -> None:
    """Validate the producer's emitted checkpoint labels and steps exactly."""

    if [record.get("label") for record in records] != [
        "seeded-untrained",
        "initialized-start",
        "fit-endpoint",
    ] or [record.get("step") for record in records] != [0, 0, 64]:
        raise ValueError("checkpoint inventory changed")


def _canonical(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def validate_parameter_manifest(value: Mapping[str, Any]) -> None:
    """Validate a roster parameter manifest and its canonical body digest."""

    if set(value) != {"tensor_count", "finite", "tensors", "manifest_sha256"}:
        raise ValueError("parameter manifest schema changed")
    tensors = value["tensors"]
    if (
        value["finite"] is not True
        or not isinstance(tensors, list)
        or value["tensor_count"] != len(tensors)
        or value["manifest_sha256"]
        != _canonical(
            {
                "tensor_count": value["tensor_count"],
                "finite": value["finite"],
                "tensors": tensors,
            }
        )
    ):
        raise ValueError("parameter manifest digest changed")
    expected = {"name", "shape", "count", "dtype", "device", "native_sha256", "finite"}
    names: list[str] = []
    for row in tensors:
        if (
            not isinstance(row, Mapping)
            or set(row) != expected
            or row["finite"] is not True
            or not isinstance(row["name"], str)
            or not isinstance(row["shape"], list)
            or not isinstance(row["count"], int)
            or row["count"] < 0
            or not isinstance(row["native_sha256"], str)
            or len(row["native_sha256"]) != 64
        ):
            raise ValueError("parameter manifest tensor changed")
        names.append(row["name"])
    if names != sorted(names) or len(names) != len(set(names)):
        raise ValueError("parameter manifest inventory changed")


def validate_evaluation_rows(
    rows: Sequence[Mapping[str, Any]],
    fit_ids: Sequence[str],
    cases: Mapping[str, Mapping[str, Any]],
    captures: Mapping[str, Mapping[str, Any]],
    parity: Mapping[str, Any],
) -> list[float]:
    """Replay the producer's actual cached-arm evidence without model execution."""

    arms = {
        "native_cached",
        "mapped_correct_source",
        "physical_source_zero",
        "within_bucket_wrong_source",
        "seeded_untrained",
    }
    score_keys = {
        "native_nll",
        "arm_nll",
        "nll_delta",
        "kl_native_to_arm",
        "scored_tokens",
        "vocab_size",
        "target_ids_sha256",
    }
    if len(rows) != 4 or [row.get("case_id") for row in rows] != list(fit_ids):
        raise ValueError("evaluation order changed")
    mapped: list[float] = []
    for index, row in enumerate(rows):
        if any(row.get(key) is not value for key, value in FLAGS.items()):
            raise ValueError("evaluation flags changed")
        if set(row.get("arms", {})) != arms:
            raise ValueError("evaluation arm inventory changed")
        case_id = str(row["case_id"])
        case = cases[case_id]
        check = case["render_checks"]["granite"]
        prefix_tokens = check["prefix_ids"]["count"]

        def suffix(name: str, arm: Mapping[str, Any]) -> None:
            proof = arm.get("suffix_proof")
            trace = arm.get("suffix_trace")
            if not isinstance(proof, Mapping) or not isinstance(trace, list) or len(trace) != 1:
                raise ValueError("suffix evidence changed")
            if (
                proof.get("execution_kind") != "cached_suffix"
                or proof.get("prefix_tokens") != prefix_tokens
                or proof.get("cache_tokens_consumed") != prefix_tokens
                or proof.get("input_tokens") != 64
                or proof.get("scored_tokens") != 64
                or _canonical(proof.get("target_ids")) != check["target_ids"]["sha256"]
                or proof.get("target_ids_sha256") != _canonical([proof.get("target_ids")])
            ):
                raise ValueError("suffix proof changed")
            raw = trace[0]
            if (
                raw.get("model_id") != "granite"
                or raw.get("purpose") != name
                or raw.get("cache_present") is not True
                or raw.get("cache_seq_length") != prefix_tokens
                or raw.get("prefix_tokens_forwarded") != 0
            ):
                raise ValueError("suffix trace changed")

        for name, arm in row["arms"].items():
            metrics = arm.get("metrics")
            if not isinstance(metrics, Mapping) or set(metrics) != score_keys:
                raise ValueError("score schema changed")
            if any(
                not math.isfinite(float(metrics[key]))
                for key in ("native_nll", "arm_nll", "nll_delta", "kl_native_to_arm")
            ) or float(metrics["kl_native_to_arm"]) < -1e-5:
                raise ValueError("score values changed")
        native = row["arms"]["native_cached"]
        observed_parity = native.get("parity", {})
        if (
            observed_parity.get("passed") is not True
            or abs(float(observed_parity.get("kl"))) > parity["kl_maximum"]
            or abs(float(observed_parity.get("nll_delta"))) > parity["nll_delta_maximum"]
            or observed_parity.get("argmax_matches") != 64
        ):
            raise ValueError("native parity changed")
        suffix("native_cached", native)
        for name in arms - {"native_cached"}:
            suffix(name, row["arms"][name])
        correct = row["arms"]["mapped_correct_source"]
        untrained = row["arms"]["seeded_untrained"]
        expected_identity = {
            "control": "correct_source",
            "source_case_id": case_id,
            "recipient_case_id": case_id,
        }
        if correct.get("control_proof") != expected_identity or untrained.get("control_proof") != expected_identity:
            raise ValueError("correct-source identity changed")
        zero = row["arms"]["physical_source_zero"]
        zero_proof = zero.get("control_proof", {})
        if (
            zero_proof.get("control") != "physical_pre_adapter_source_zero"
            or zero_proof.get("shape") != captures[case_id]["shape"]
            or zero_proof.get("nonzero_values") != 0
            or zero_proof.get("applied_before_adapter") is not True
            or zero_proof.get("input_mutated") is not False
        ):
            raise ValueError("physical-zero proof changed")
        expected_wrong = fit_ids[index ^ 1]
        wrong = row["arms"]["within_bucket_wrong_source"]
        wrong_proof = wrong.get("control_proof", {})
        if (
            wrong.get("source_case_id") != expected_wrong
            or wrong_proof.get("wrong_source_case_id") != expected_wrong
            or wrong_proof.get("alignment_geometry_case_id") != case_id
            or cases[expected_wrong]["prefix_bucket"] != case["prefix_bucket"]
            or wrong_proof.get("source_shape") != captures[expected_wrong]["shape"]
            or wrong_proof.get("result_shape") != captures[case_id]["shape"]
        ):
            raise ValueError("wrong-source proof changed")
        mapped.append(float(correct["metrics"]["kl_native_to_arm"]))
    return mapped


REMOTE_CHECK = r'''
import fcntl,hashlib,json,math,os,pathlib,subprocess,sys,time
root=pathlib.Path(sys.argv[1]); installed=json.loads(sys.argv[2]); code=root/'code-v1'
parent=root/'attempt-v1'; run=parent/'run-v1'; config_path=code/'protocol-gh200-v1.json'
FLAGS={'quality_certified':False,'qualification_allowed':False,'route_qualified':False,
       'promotion_allowed':False,'winner_selected':False}; FLOOR=1e-7
def sha(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for block in iter(lambda:f.read(8<<20),b''): h.update(block)
 return h.hexdigest()
def bind(path): return {'path':str(path),'bytes':path.stat().st_size,'sha256':sha(path)}
def read(path):
 if path.is_symlink() or not path.is_file(): raise RuntimeError('not regular metadata: '+str(path))
 value=json.loads(path.read_bytes().decode('utf8'))
 if not isinstance(value,dict): raise RuntimeError('metadata object changed: '+str(path))
 return value
def lines(path):
 if path.is_symlink() or not path.is_file(): raise RuntimeError('not regular JSONL: '+str(path))
 return [json.loads(row) for row in path.read_bytes().decode('utf8').splitlines()]
def exact(value,keys,label):
 if set(value)!=set(keys): raise RuntimeError(label+' keys changed')
def flags(value,label):
 if any(value.get(k) is not v for k,v in FLAGS.items()): raise RuntimeError(label+' flags changed')
def finite(value): return not isinstance(value,bool) and isinstance(value,(int,float)) and math.isfinite(value)
def same(a,b,tol=1e-12): return finite(a) and finite(b) and math.isclose(float(a),float(b),rel_tol=0,abs_tol=tol)
def canonical(value): return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def check_binding(value,path):
 if value!=bind(path): raise RuntimeError('binding changed: '+str(path))
def manifest(value,label):
 exact(value,{'tensor_count','finite','tensors','manifest_sha256'},label)
 rows=value['tensors']; body={'tensor_count':value['tensor_count'],'finite':value['finite'],'tensors':rows}
 if value['finite'] is not True or not isinstance(rows,list) or value['tensor_count']!=len(rows) or value['manifest_sha256']!=canonical(body):
  raise RuntimeError(label+' digest changed')
 names=[]
 for row in rows:
  if (not isinstance(row,dict) or set(row)!={'name','shape','count','dtype','device','native_sha256','finite'} or row['finite'] is not True
   or not isinstance(row['name'],str) or not isinstance(row['shape'],list) or not isinstance(row['count'],int) or row['count']<0
   or not isinstance(row['native_sha256'],str) or len(row['native_sha256'])!=64): raise RuntimeError(label+' tensor changed')
  names.append(row['name'])
 if names!=sorted(names) or len(names)!=len(set(names)): raise RuntimeError(label+' inventory changed')
 return rows
for name,want in installed.items():
 path=code/name
 if path.is_symlink() or not path.is_file() or sha(path)!=want: raise RuntimeError('installed code changed: '+name)
config=read(config_path); config_sha=sha(config_path)
if config.get('schema')!='qwen-granite-adapter-fit-config/v1' or config.get('worker_id')!='gh200' or config.get('timeout_seconds')!=1200 or config.get('flags')!=FLAGS:
 raise RuntimeError('config identity changed')
if (config.get('output_root')!='/home/ubuntu/model-mesh-20260926/qwen-granite-adapter-fit-map-retry-v1/attempt-v1'
 or config.get('dimensions')!={'source_layers':36,'source_width':2048,'target_layers':40,'target_width':2048,'rank':256,'residual_rank':64}
 or config.get('lock')!={'path':'/home/ubuntu/model-mesh-20260926/.counterfactual-cuda-fp32.lock','device':64769,'inode':19190451}
 or config.get('cuda',{}).get('gpu_uuid')!='GPU-6921986c-762e-7cca-b03f-abc354e13109'
 or config.get('cuda',{}).get('protected_pid')!=25085
 or config.get('models',{}).get('source')!={'alias':'qwen3','identity':'Qwen/Qwen3-4B-Instruct-2507@cdbee75f17c01a7cc42f958dc650907174af0554','artifact_manifest_sha256':'52d0a66a307d90bb89140cf33f967debafade77164c925e0b3bf69ddc8f9d553','load_dtype':'float16','execution_dtype':'float32'}):
 raise RuntimeError('fixed Qwen/GH200 contract changed')
for key in ('data','selection','manifest','plan','plan_approval','storage_plan','source_feasibility_acceptance','precision_acceptance'):
 check_binding(config[key],pathlib.Path(config[key]['path']))
for group in ('helpers','code'):
 for value in config[group].values(): check_binding(value,pathlib.Path(value['path']))
dispatch=read(parent/'dispatch.json'); monitor=read(parent/'monitor-launch.json'); launch=read(parent/'launch.json'); end=read(parent/'exit.json')
runrow=read(run/'RUN.json'); work=read(run/'WORK-COMPLETE.json'); result=read(run/'result.json')
for label,row in (('dispatch',dispatch),('monitor',monitor),('launch',launch),('exit',end),('result',result)):
 flags(row,label)
if work.get('flags')!=FLAGS: raise RuntimeError('WORK flags changed')
exact(dispatch,{'schema','monitor_pid','unix','config_sha256','output',*FLAGS},'dispatch')
exact(monitor,{*dispatch,'arguments'},'monitor')
exact(launch,{'pid','monitor_pid','started_unix','timeout_seconds','config_sha256','cublas_workspace_config',*FLAGS},'launch')
exact(end,{*launch,'finished_unix','returncode','timed_out','signals_received','signals_sent','child_reaped'},'exit')
exact(runrow,{'schema','pid','started_unix','config_sha256','worker_id'},'RUN')
exact(work,{'schema','pid','completed_unix','config_sha256','result','flags'},'WORK')
remote_run=str(run)
if (dispatch['schema']!='qwen-granite-adapter-fit-dispatch/v1' or monitor['schema']!='qwen-granite-adapter-fit-monitor-launch/v1'
 or runrow['schema']!='qwen-granite-adapter-fit-run/v1' or work['schema']!='qwen-granite-adapter-fit-work-complete/v1'
 or dispatch['output']!=remote_run or monitor['output']!=remote_run
 or not dispatch['config_sha256']==monitor['config_sha256']==launch['config_sha256']==runrow['config_sha256']==work['config_sha256']==config_sha
 or not dispatch['monitor_pid']==monitor['monitor_pid']==launch['monitor_pid']
 or not launch['pid']==end['pid']==runrow['pid']==work['pid'] or launch['timeout_seconds']!=1200
 or launch['cublas_workspace_config']!=':4096:8' or end['returncode']!=0 or end['timed_out'] is not False
 or end['signals_received']!=[] or end['signals_sent']!=[] or end['child_reaped'] is not True
 or work['result']!=bind(run/'result.json')): raise RuntimeError('lifecycle changed')
times=[dispatch['unix'],monitor['unix'],launch['started_unix'],runrow['started_unix'],work['completed_unix'],end['finished_unix']]
if any(not finite(v) or v<=0 for v in times) or launch['started_unix']>runrow['started_unix'] or runrow['started_unix']>work['completed_unix'] or work['completed_unix']>end['finished_unix']:
 raise RuntimeError('lifecycle chronology changed')
for name in ('FAILED.json','primary-error.json','cleanup-error.json'):
 if (run/name).exists(): raise RuntimeError('failure marker present: '+name)
if (parent/'error.json').exists(): raise RuntimeError('launcher error present')
required={'schema','config_sha256','source_captures','target_captures','native_logits','initialization','checkpoint_inventory','endpoints_frozen','optimizer_state_after_first_update','training_summary','captures_frozen','tensor_inventory','admission','storage_admission','runtime_controls','resources','model_before','model_after','cleanup','strict_zero','evaluations','fit_gate','model_frozen','source_model_loaded_then_cleaned','training_performed','dev_evaluation_performed',*FLAGS}
exact(result,required,'result')
if (result['schema']!='qwen-granite-adapter-fit-result/v1' or result['config_sha256']!=config_sha
 or result['strict_zero'] is not True or result['model_frozen'] is not True or result['source_model_loaded_then_cleaned'] is not True
 or result['training_performed'] is not True or result['dev_evaluation_performed'] is not False): raise RuntimeError('result scope changed')
bindings={'source_captures':run/'source/captures.json','target_captures':run/'initialization/target-captures.json',
 'native_logits':run/'initialization/native-logits.json','initialization':run/'initialization/report.json',
 'checkpoint_inventory':run/'training/checkpoint-inventory.json','endpoints_frozen':run/'training/ENDPOINTS-FROZEN.json',
 'optimizer_state_after_first_update':run/'training/optimizer-state-after-first-update.json','training_summary':run/'training/summary.json',
 'captures_frozen':run/'initialization/CAPTURES-FROZEN.json','tensor_inventory':run/'tensor-inventory.json','admission':run/'admission.json',
 'storage_admission':run/'storage-admission.json','runtime_controls':run/'runtime-controls.json','resources':run/'resources.jsonl',
 'model_before':run/'model-before.json','model_after':run/'model-after.json','cleanup':run/'cleanup.json'}
for key,path in bindings.items(): check_binding(result[key],path)
selection=read(pathlib.Path(config['selection']['path'])); init_ids=selection['initialization_ids']; fit_ids=selection['fit_ids']
if (selection.get('schema')!='qwen-granite-adapter-fit-selection/v1' or len(init_ids)!=16 or len(set(init_ids))!=16
 or len(fit_ids)!=4 or len(set(fit_ids))!=4 or set(init_ids)&set(fit_ids)
 or selection.get('ordered_union_ids')!=init_ids+fit_ids or selection.get('schedule')!=[fit_ids[i%4] for i in range(64)]
 or selection.get('dataset',{}).get('sha256')!=config['data']['sha256']): raise RuntimeError('selection changed')
payload=read(pathlib.Path(config['data']['path'])); indexed={row['id']:row for row in payload['cases']}
if (payload.get('schema')!='qwen-granite-adapter-fit-data/v1' or payload.get('source_alias')!='qwen3' or payload.get('target_alias')!='granite'
 or payload.get('scored_tokens')!=64 or len(payload.get('cases',[]))!=20 or len(indexed)!=20 or set(indexed)!=set(init_ids+fit_ids)
 or any(indexed[case_id].get('study_split')!='training' for case_id in init_ids+fit_ids)): raise RuntimeError('data identity changed')
roster=read(pathlib.Path(config['manifest']['path'])); source_spec=roster['models']['qwen3']; target_spec=roster['models']['granite']
captures=read(run/'source/captures.json'); targets=read(run/'initialization/target-captures.json'); native_refs=read(run/'initialization/native-logits.json')
def declared_files(records,ordered,paths,label):
 if len(records)!=len(ordered) or set(records)!=set(ordered) or len(paths)!=len(ordered): raise RuntimeError(label+' identity inventory changed')
 for case_id,path in zip(ordered,paths):
  value=records[case_id].get('file')
  if (not isinstance(value,dict) or set(value)!={'path','bytes','sha256'} or value['path']!=str(path)
   or not isinstance(value['bytes'],int) or value['bytes']<=0 or not isinstance(value['sha256'],str) or len(value['sha256'])!=64):
   raise RuntimeError(label+' path binding changed')
declared_files(captures,selection['ordered_union_ids'],[run/f'source/{i:02d}.pt' for i in range(20)],'source capture')
declared_files(targets,init_ids,[run/f'initialization/target-{i:02d}.pt' for i in range(16)],'target capture')
declared_files(native_refs,fit_ids,[run/f'initialization/native-logits-{i:02d}.pt' for i in range(4)],'native logits')
for case_id,row in captures.items():
 case=indexed[case_id]; check=case['render_checks']['qwen3']; trace=row.get('source_only_trace'); proof=row.get('prefill_proof')
 if (row.get('article_sha256')!=case['article_sha256'] or row.get('shape',[None,None,None])[0:1]!=[36] or row.get('shape',[None,None,None])[2]!=2048
  or row.get('shape',[None,None,None])[1]!=check['prefix_ids']['count'] or row.get('dtype')!='torch.float32'
  or row.get('source_model_identity')!=source_spec['identity'] or row.get('source_artifact_manifest_sha256')!=source_spec['artifact_manifest']['manifest_sha256']
  or row.get('prefix_ids_sha256')!=check['prefix_ids']['sha256'] or not isinstance(trace,list) or len(trace)!=1 or not isinstance(proof,dict)
  or proof.get('input_tokens')!=check['prefix_ids']['count'] or canonical(proof.get('consumed_input_ids'))!=check['prefix_ids']['sha256']
  or proof.get('input_ids_sha256')!=canonical([proof.get('consumed_input_ids')]) or proof.get('resulting_cache_tokens')!=check['prefix_ids']['count']): raise RuntimeError('source capture provenance changed')
 raw=trace[0]
 if (raw.get('model_id')!='qwen3' or raw.get('model_artifacts_sha256')!=source_spec['artifact_manifest']['manifest_sha256'] or raw.get('purpose')!='source-prefix-capture'
  or raw.get('input_tokens')!=check['prefix_ids']['count'] or raw.get('input_ids_sha256')!=proof['input_ids_sha256'] or raw.get('cache_present') is not False
  or raw.get('cache_seq_length')!=0 or raw.get('prefix_tokens_forwarded')!=check['prefix_ids']['count'] or raw.get('used_native_prefix') is not True or raw.get('generated_native_prefix') is not True): raise RuntimeError('source capture trace changed')
for case_id,row in targets.items():
 case=indexed[case_id]; check=case['render_checks']['granite']; trace=row.get('source_trace'); proof=row.get('prefill_proof')
 if (row.get('article_sha256')!=case['article_sha256'] or row.get('shape',[None,None,None])[0]!=40 or row.get('shape',[None,None,None])[1]!=check['prefix_ids']['count'] or row.get('shape',[None,None,None])[2]!=2048 or row.get('dtype')!='torch.float32'
  or row.get('prefix_ids_sha256')!=check['prefix_ids']['sha256'] or not isinstance(trace,list) or len(trace)!=1 or not isinstance(proof,dict)
  or canonical(proof.get('consumed_input_ids'))!=check['prefix_ids']['sha256'] or proof.get('input_ids_sha256')!=canonical([proof.get('consumed_input_ids')])): raise RuntimeError('target capture provenance changed')
 raw=trace[0]
 if raw.get('model_id')!='granite' or raw.get('model_artifacts_sha256')!=target_spec['artifact_manifest']['manifest_sha256'] or raw.get('purpose')!='initialization_native_prefix' or raw.get('cache_present') is not False or raw.get('used_native_prefix') is not True: raise RuntimeError('target capture trace changed')
for case_id,row in native_refs.items():
 case=indexed[case_id]; check=case['render_checks']['granite']; trace=row.get('trace'); proof=row.get('execution_proof')
 if (row.get('article_sha256')!=case['article_sha256'] or row.get('shape',[None,None,None])[0:2]!=[1,64] or row.get('dtype')!='torch.float32' or not isinstance(trace,list) or len(trace)!=1 or not isinstance(proof,dict)
  or proof.get('execution_kind')!='native_full' or proof.get('prefix_tokens')!=check['prefix_ids']['count'] or canonical(proof.get('target_ids'))!=check['target_ids']['sha256']
  or proof.get('target_ids_sha256')!=canonical([proof.get('target_ids')]) or proof.get('scored_tokens')!=64): raise RuntimeError('native reference provenance changed')
 raw=trace[0]
 if (raw.get('model_id')!='granite' or raw.get('model_artifacts_sha256')!=target_spec['artifact_manifest']['manifest_sha256'] or raw.get('purpose')!='frozen_native_full'
  or raw.get('cache_present') is not False or raw.get('cache_seq_length')!=0 or raw.get('prefix_tokens_forwarded')!=check['prefix_ids']['count']
  or raw.get('used_native_prefix') is not True or raw.get('generated_native_prefix') is not True): raise RuntimeError('native reference trace changed')
frozen=read(run/'initialization/CAPTURES-FROZEN.json'); flags(frozen,'captures freeze')
exact(frozen,{'schema','source_captures','target_captures','native_logits','source_cases','target_cases','native_logit_cases','initialization_observed','training_observed',*FLAGS},'captures freeze')
if (frozen['schema']!='qwen-granite-adapter-fit-captures-frozen/v1' or frozen['source_captures']!=bind(run/'source/captures.json')
 or frozen['target_captures']!=bind(run/'initialization/target-captures.json') or frozen['native_logits']!=bind(run/'initialization/native-logits.json')
 or frozen['source_cases']!=20 or frozen['target_cases']!=16 or frozen['native_logit_cases']!=4
 or frozen['initialization_observed'] is not False or frozen['training_observed'] is not False): raise RuntimeError('capture freeze changed')
mapping=[0,1,2,3,4,4,5,6,7,8,9,10,11,12,13,13,14,15,16,17,18,19,20,21,22,22,23,24,25,26,27,28,29,30,31,31,32,33,34,35]
init=read(run/'initialization/report.json'); flags(init,'initialization')
if (init.get('schema')!='qwen-granite-adapter-fit-initialization/v1' or init.get('case_ids')!=init_ids or init.get('layers')!=40 or init.get('mapping')!=mapping
 or len(init.get('declarations',[]))!=16 or len(init.get('reports',[]))!=40): raise RuntimeError('initialization report changed')
seeded_proof=read(run/'initialization/seeded-control-proof.json'); flags(seeded_proof,'seeded control proof')
exact(seeded_proof,{'schema','adapter_class','dimensions','mapping','seed','state_rows','pre_initialization_state_equal','storage_aliased','original_normalization_preserved',*FLAGS},'seeded control proof')
if (seeded_proof['schema']!='qwen-granite-adapter-fit-seeded-control-proof/v1' or seeded_proof['dimensions']!=config['dimensions']
 or seeded_proof['mapping']!='normalized_depth' or seeded_proof['seed']!=2026100222 or not isinstance(seeded_proof['state_rows'],int) or seeded_proof['state_rows']<=0
 or seeded_proof['pre_initialization_state_equal'] is not True or seeded_proof['storage_aliased'] is not False
 or seeded_proof['original_normalization_preserved'] is not True): raise RuntimeError('seeded control proof changed')
if init.get('seeded_control_proof')!=bind(run/'initialization/seeded-control-proof.json') or init.get('pre_initialization_adapter')!=bind(run/'initialization/pre-initialization-adapter.json'):
 raise RuntimeError('initialization proof binding changed')
pre_init=read(run/'initialization/pre-initialization-adapter.json'); manifest(pre_init,'pre-initialization manifest')
for declaration,case_id in zip(init['declarations'],init_ids):
 case=indexed[case_id]; source=captures[case_id]; target=targets[case_id]
 if (set(declaration)!={'case_id','article_sha256','source_tokens','target_tokens','alignment_edges'} or declaration['case_id']!=case_id
  or declaration['article_sha256']!=case['article_sha256'] or declaration['source_tokens']!=source['shape'][1]
  or declaration['target_tokens']!=target['shape'][1] or not isinstance(declaration['alignment_edges'],int) or declaration['alignment_edges']<=0):
  raise RuntimeError('initialization declaration changed')
timings=init.get('timings')
if (not isinstance(timings,dict) or set(timings)!={'target_model_load_seconds','target_capture_seconds','native_logits_seconds','initialization_seconds'}
 or any(not finite(value) or value<=0 for value in timings.values())): raise RuntimeError('initialization timings changed')
precision=init.get('load_precision_evidence',{})
if (precision.get('requested_load_dtype')!='torch.bfloat16' or precision.get('execution_dtype')!='torch.float32'
 or precision.get('all_implicated_values_preserved_exactly') is not True or len(precision.get('implicated_coefficients',[]))!=12
 or any(row.get('load_nonzero',0)<=0 or row.get('execution_nonzero',0)<=0 or row.get('exact_load_value_preservation') is not True for row in precision['implicated_coefficients'])): raise RuntimeError('Granite precision evidence changed')
layer_rows=lines(run/'initialization/layer-evidence.jsonl')
if len(layer_rows)!=40: raise RuntimeError('initializer evidence count changed')
for layer,(row,source_layer) in enumerate(zip(layer_rows,mapping)):
 report=init['reports'][layer]
 if (set(row)!={'arm','mapping_sha256','layer','source_layer','rows','ridge','ridge_diagonal','gram_float32_sha256','rhs_float32_sha256','coefficient_float32_sha256','backward_error','backward_error_maximum','postcast_normalized_mse','regularized_training_objective','zero_coefficient_training_objective','objective_no_worse_than_zero_with_1e_10_tolerance','finite'}
  or report!={'layer':layer,'rows':row.get('rows'),'normalized_mse':row.get('postcast_normalized_mse')}
  or row.get('arm')!='normalized_depth' or row.get('mapping_sha256')!=canonical(mapping) or row.get('layer')!=layer or row.get('source_layer')!=source_layer or row.get('ridge')!=.01
  or not isinstance(row.get('rows'),int) or row['rows']<2 or not finite(row.get('ridge_diagonal')) or row['ridge_diagonal']!=.01*row['rows']
  or any(not isinstance(row.get(key),str) or len(row[key])!=64 for key in ('gram_float32_sha256','rhs_float32_sha256','coefficient_float32_sha256'))
  or row.get('backward_error_maximum')!=1e-10 or not finite(row.get('backward_error')) or row['backward_error']>1e-10
  or any(not finite(row.get(key)) or row[key]<0 for key in ('postcast_normalized_mse','regularized_training_objective','zero_coefficient_training_objective'))
  or row['regularized_training_objective']>row['zero_coefficient_training_objective']+1e-10*max(1.0,row['zero_coefficient_training_objective'])
  or row.get('finite') is not True or row.get('objective_no_worse_than_zero_with_1e_10_tolerance') is not True): raise RuntimeError('initializer numerical evidence changed')
checkpoints=read(run/'training/checkpoint-inventory.json'); endpoints=read(run/'training/ENDPOINTS-FROZEN.json')
if checkpoints.get('schema')!='qwen-granite-adapter-fit-checkpoint-inventory/v1' or [r.get('label') for r in checkpoints.get('records',[])]!=['seeded-untrained','initialized-start','fit-endpoint'] or [r.get('step') for r in checkpoints['records']]!=[0,0,64]: raise RuntimeError('checkpoint inventory changed')
checkpoint_manifests={}
for record in checkpoints['records']:
 metadata=read(run/f"training/adapter-{record['label']}.json")
 if record!={'label':record['label'],**metadata}: raise RuntimeError('checkpoint metadata crosslink changed')
 rows=manifest(metadata.get('adapter_manifest',{}),'checkpoint manifest')
 expected_counts={'bias':81920,'decoder':20971520,'encoder':41943040,'film_scale_bias':10240,'film_scale_weight':81920,
  'film_shift_bias':10240,'film_shift_weight':81920,'residual_down':655360,'residual_up':5242880,
  'x_mean':163840,'x_scale':163840,'y_mean':81920,'y_scale':81920}
 observed_counts={row['name']:row['count'] for row in rows}
 trainable_names={'bias','decoder','encoder','film_scale_bias','film_scale_weight','film_shift_bias','film_shift_weight','residual_down','residual_up'}
 if (observed_counts!=expected_counts or any(row['dtype']!='torch.float32' for row in rows)
  or sum(observed_counts[name] for name in trainable_names)!=69079040
  or sum(observed_counts.values())*4+40*8!=278282560): raise RuntimeError('adapter parameter or checkpoint state changed')
 checkpoint_manifests[record['label']]=metadata['adapter_manifest']
 if (metadata.get('schema')!='qwen-granite-adapter-fit-checkpoint/v1' or metadata.get('dimensions')!=config['dimensions'] or metadata.get('mapping')!='normalized_depth'
  or metadata.get('seed')!=config['seed'] or metadata.get('objective')!='pure_kl'): raise RuntimeError('checkpoint lineage changed')
 flags(metadata,'checkpoint metadata')
if checkpoint_manifests['seeded-untrained']!=pre_init or checkpoint_manifests['initialized-start']!=init.get('adapter_manifest'):
 raise RuntimeError('initializer checkpoint state changed')
signatures=[]
for label in ('seeded-untrained','initialized-start','fit-endpoint'):
 signatures.append([(row['name'],row['shape'],row['count'],row['dtype']) for row in checkpoint_manifests[label]['tensors']])
if not signatures[0]==signatures[1]==signatures[2]: raise RuntimeError('adapter checkpoint inventory changed')
flags(endpoints,'endpoint freeze')
if (endpoints.get('schema')!='qwen-granite-adapter-fit-endpoints-frozen/v1' or endpoints.get('checkpoint_inventory')!=bind(run/'training/checkpoint-inventory.json')
 or endpoints.get('start_evaluation_observed') is not True or endpoints.get('endpoint_evaluation_observed') is not False): raise RuntimeError('endpoint freeze changed')
optimizer=read(run/'training/optimizer-state-after-first-update.json'); flags(optimizer,'optimizer proof')
if (optimizer.get('schema')!='qwen-granite-adapter-fit-optimizer-state/v1' or optimizer.get('step')!=1 or optimizer.get('finite') is not True
 or optimizer.get('state_entries')!=optimizer.get('trainable_parameters') or optimizer.get('hyperparameters')!={'lr':1e-5,'eps':1e-6,'weight_decay':.01,'foreach':False,'betas':[.9,.999]}): raise RuntimeError('optimizer proof changed')
schedule=[{'step':i+1,'epoch':i//4+1,'case_id':fit_ids[i%4]} for i in range(64)]
updates=lines(run/'training/updates.jsonl'); summary=read(run/'training/summary.json')
if len(updates)!=64 or [(r.get('step'),r.get('epoch'),r.get('case_id')) for r in updates]!=[(r['step'],r['epoch'],r['case_id']) for r in schedule]:
 raise RuntimeError('training schedule changed')
train_required={'objective','ce','kl_native_to_mapped','normalized_prefix_cache_mse','loss','pre_clip_grad_norm','clip_norm','clip_applied','clip_scale','input_cache_gradient_norm','input_cache_gradient_tensors','scored_tokens','target_ids_sha256','teacher_forward_trace','teacher_full_prefix_proof','mapped_forward_trace','mapped_suffix_only_proof','teacher_forward_calls','mapped_forward_calls','source_mappings','optimizer_updates','source_frozen','recipient_frozen'}
for row in updates:
 flags(row,'training row')
 if set(row)!={'step','epoch','case_id',*train_required,*FLAGS}: raise RuntimeError('training row fields changed')
 if (row['optimizer_updates']!=1 or row['teacher_forward_calls']!=1 or row['mapped_forward_calls']!=1 or row['source_mappings']!=1
  or row['source_frozen'] is not True or row['recipient_frozen'] is not True or row['scored_tokens']!=64
  or any(not finite(row[k]) for k in ('ce','kl_native_to_mapped','normalized_prefix_cache_mse','loss','pre_clip_grad_norm','clip_norm','clip_scale','input_cache_gradient_norm'))
  or row['pre_clip_grad_norm']<=0 or row['input_cache_gradient_norm']<=0 or row['input_cache_gradient_tensors']<=0): raise RuntimeError('training evidence changed')
exact(summary,{'schema','updates','epochs','fit_cases','objective','schedule_sha256','updates_file','training_seconds',*FLAGS},'training summary'); flags(summary,'training summary')
if (summary.get('schema')!='qwen-granite-adapter-fit-training-summary/v1' or summary.get('updates')!=64 or summary.get('epochs')!=16
 or summary.get('fit_cases')!=4 or summary.get('objective')!='pure_kl' or summary.get('updates_file')!=bind(run/'training/updates.jsonl')): raise RuntimeError('training summary changed')
if not finite(summary['training_seconds']) or summary['training_seconds']<=0: raise RuntimeError('training duration changed')
score_keys={'native_nll','arm_nll','nll_delta','kl_native_to_arm','scored_tokens','vocab_size','target_ids_sha256'}
arm_names={'native_cached','mapped_correct_source','physical_source_zero','within_bucket_wrong_source','seeded_untrained'}
mapped={}
for label in ('start','end'):
 evidence=result['evaluations'][label]; path=run/f'evaluation/{label}-measurements.jsonl'; check_binding(evidence['measurements'],path)
 rows=lines(path)
 if (set(evidence)!={'label','rows','measurements','evaluation_seconds','mapped_kl'} or evidence.get('label')!=label or evidence.get('rows')!=4
  or not finite(evidence.get('evaluation_seconds')) or evidence['evaluation_seconds']<=0 or [r.get('case_id') for r in rows]!=fit_ids): raise RuntimeError('evaluation order changed')
 values=[]
 for row in rows:
  flags(row,'evaluation row')
  if set(row)!={'case_id','article_sha256','prefix_bucket','arms',*FLAGS} or set(row['arms'])!=arm_names: raise RuntimeError('evaluation row changed')
  case=indexed[row['case_id']]; target_check=case['render_checks']['granite']; prefix_tokens=target_check['prefix_ids']['count']
  def suffix(arm_name,arm):
   proof=arm.get('suffix_proof'); trace=arm.get('suffix_trace')
   if (not isinstance(proof,dict) or set(proof)!={'execution_kind','prefix_tokens','cache_tokens_consumed','input_tokens','consumed_input_ids','input_ids_sha256','target_ids','target_ids_sha256','scored_tokens'}
    or proof['execution_kind']!='cached_suffix' or proof['prefix_tokens']!=prefix_tokens or proof['cache_tokens_consumed']!=prefix_tokens or proof['input_tokens']!=64 or proof['scored_tokens']!=64
    or canonical(proof['target_ids'])!=target_check['target_ids']['sha256'] or proof['target_ids_sha256']!=canonical([proof['target_ids']])
    or proof['input_ids_sha256']!=canonical([proof['consumed_input_ids']]) or not isinstance(trace,list) or len(trace)!=1): raise RuntimeError('suffix-only proof changed')
   raw=trace[0]
   if (raw.get('model_id')!='granite' or raw.get('purpose')!=arm_name or raw.get('cache_present') is not True
    or raw.get('cache_seq_length')!=prefix_tokens or raw.get('prefix_tokens_forwarded')!=0 or raw.get('used_native_prefix') is not False
    or raw.get('generated_native_prefix') is not False or raw.get('input_tokens')!=64 or raw.get('input_ids_sha256')!=proof['input_ids_sha256']): raise RuntimeError('suffix trace changed')
  for arm_name,arm in row['arms'].items():
   if 'metrics' not in arm or set(arm['metrics'])!=score_keys or any(not finite(arm['metrics'][k]) for k in ('native_nll','arm_nll','nll_delta','kl_native_to_arm')) or arm['metrics']['scored_tokens']!=64:
    raise RuntimeError('evaluation metrics changed')
   if arm['metrics']['kl_native_to_arm'] < -1e-5: raise RuntimeError('materially negative KL')
  native=row['arms']['native_cached']
  if native.get('parity',{}).get('passed') is not True or abs(native['parity']['kl'])>config['parity']['kl_maximum'] or abs(native['parity']['nll_delta'])>config['parity']['nll_delta_maximum'] or native['parity']['argmax_matches']!=64:
   raise RuntimeError('native parity changed')
  prefix_proof=native.get('prefix_proof'); prefix_trace=native.get('prefix_trace')
  if (not isinstance(prefix_proof,dict) or set(prefix_proof)!={'input_tokens','consumed_input_ids','input_ids_sha256','resulting_cache_tokens'}
   or prefix_proof['input_tokens']!=prefix_tokens or prefix_proof['resulting_cache_tokens']!=prefix_tokens or canonical(prefix_proof['consumed_input_ids'])!=target_check['prefix_ids']['sha256']
   or prefix_proof['input_ids_sha256']!=canonical([prefix_proof['consumed_input_ids']]) or not isinstance(prefix_trace,list) or len(prefix_trace)!=1): raise RuntimeError('native prefix proof changed')
  raw_prefix=prefix_trace[0]
  if (raw_prefix.get('model_id')!='granite' or raw_prefix.get('purpose')!='native_prefix' or raw_prefix.get('cache_present') is not False
   or raw_prefix.get('cache_seq_length')!=0 or raw_prefix.get('prefix_tokens_forwarded')!=prefix_tokens or raw_prefix.get('used_native_prefix') is not True
   or raw_prefix.get('generated_native_prefix') is not True): raise RuntimeError('native prefix trace changed')
  suffix('native_cached',native)
  correct=row['arms']['mapped_correct_source']; zero=row['arms']['physical_source_zero']; wrong=row['arms']['within_bucket_wrong_source']; untrained=row['arms']['seeded_untrained']
  for arm_name,arm in (('mapped_correct_source',correct),('physical_source_zero',zero),('within_bucket_wrong_source',wrong),('seeded_untrained',untrained)): suffix(arm_name,arm)
  if (correct.get('source_case_id')!=row['case_id'] or correct.get('control_proof')!={'control':'correct_source','source_case_id':row['case_id'],'recipient_case_id':row['case_id']}
   or untrained.get('source_case_id')!=row['case_id'] or untrained.get('control_proof')!={'control':'correct_source','source_case_id':row['case_id'],'recipient_case_id':row['case_id']}): raise RuntimeError('correct/untrained source identity changed')
  zero_proof=zero.get('control_proof',{}); source_shape=captures[row['case_id']]['shape']
  if (zero.get('source_case_id')!=row['case_id'] or zero_proof.get('control')!='physical_pre_adapter_source_zero' or zero_proof.get('method')!='zeros_like_float32'
   or zero_proof.get('shape')!=source_shape or zero_proof.get('dtype')!='float32' or zero_proof.get('nonzero_values')!=0
   or zero_proof.get('applied_before_adapter') is not True or zero_proof.get('input_mutated') is not False
   or zero_proof.get('source_case_id')!=row['case_id'] or zero_proof.get('recipient_case_id')!=row['case_id']): raise RuntimeError('physical-zero proof changed')
  proof=wrong.get('control_proof')
  row_index=fit_ids.index(row['case_id']); expected_wrong=fit_ids[row_index^1]
  if (not isinstance(proof,dict) or proof.get('control')!='mismatched_shuffled_source'
   or proof.get('method') not in {'identity_clone','linear_interpolate_align_corners_false'}
   or proof.get('dtype')!='float32' or proof.get('input_mutated') is not False
   or wrong.get('source_case_id')!=expected_wrong or proof.get('source_case_id')!=expected_wrong or proof.get('wrong_source_case_id')!=expected_wrong
   or indexed[expected_wrong]['prefix_bucket']!=row['prefix_bucket']
   or proof.get('alignment_geometry_case_id')!=row['case_id']
   or proof.get('source_shape')!=captures[expected_wrong]['shape'] or proof.get('result_shape')!=source_shape
   or proof.get('source_tokens')!=captures[expected_wrong]['shape'][1] or proof.get('target_source_tokens')!=source_shape[1]
   or proof.get('target_source_tokens')!=proof.get('result_shape',[None,None])[1]):
   raise RuntimeError('wrong-source resampling proof changed')
  values.append(float(row['arms']['mapped_correct_source']['metrics']['kl_native_to_arm']))
 if evidence.get('mapped_kl')!=values: raise RuntimeError('mapped KL summary changed')
 mapped[label]=values
s=sum(mapped['start'])/4; e=sum(mapped['end'])/4; positive=sum(a>b for a,b in zip(mapped['start'],mapped['end']))
floor=all(abs(x)<=FLOOR for x in [*mapped['start'],*mapped['end']]); improved=s>FLOOR and e<=.90*s and positive>=3
gate={'baseline_assessable':s>FLOOR,'mean_kl_start':s,'mean_kl_end':e,'mean_kl_reduction':s-e,'endpoint_to_start_ratio':None if s==0 else e/s,'positive_cases':positive,'passed':floor or improved,'classification':'FIT_AT_NUMERICAL_FLOOR' if floor else 'FIT_IMPROVED' if improved else 'FIT_NOT_DEMONSTRATED'}
if result['fit_gate']!=gate: raise RuntimeError('fit gate replay changed')
source_before=read(run/'source/parameter-before.json'); source_after=read(run/'source/parameter-after.json')
target_before=read(run/'model-before.json'); target_after=read(run/'model-after.json'); init_before=read(run/'initialization/model-before.json'); init_after=read(run/'initialization/model-after.json')
for value,label in ((source_before,'source before'),(source_after,'source after'),(target_before,'target before'),(target_after,'target after'),(init_before,'initialization model before'),(init_after,'initialization model after')): manifest(value,label)
if source_before!=source_after: raise RuntimeError('source model changed')
if target_before!=target_after or init_before!=init_after or target_before!=init_before: raise RuntimeError('target model changed')
source_timings=read(run/'source/timings.json'); flags(source_timings,'source timings')
exact(source_timings,{'schema','model_load_seconds','capture_seconds',*FLAGS},'source timings')
if (source_timings['schema']!='qwen-granite-adapter-fit-source-timings/v1' or not finite(source_timings['model_load_seconds'])
 or source_timings['model_load_seconds']<=0 or not finite(source_timings['capture_seconds']) or source_timings['capture_seconds']<=0
 or not same(source_timings['capture_seconds'],sum(float(row['source_prefill_seconds']) for row in captures.values()))): raise RuntimeError('source timings changed')
for path in (run/'source/cleanup.json',run/'cleanup.json'):
 cleanup=read(path)
 if cleanup.get('strict_zero') is not True or cleanup.get('allocated_bytes')!=0 or cleanup.get('reserved_bytes')!=0: raise RuntimeError('strict cleanup changed')
inventory=read(run/'tensor-inventory.json'); records=inventory.get('records')
if inventory.get('schema')!='qwen-granite-adapter-fit-tensor-inventory/v1' or len(records)!=43 or inventory.get('content_hashes_computed_once_at_finalization') is not True: raise RuntimeError('tensor inventory changed')
expected_tensor_rows=[]
for i,case_id in enumerate(selection['ordered_union_ids']): expected_tensor_rows.append(('source_capture','case_id',case_id,run/f'source/{i:02d}.pt'))
for i,case_id in enumerate(init_ids): expected_tensor_rows.append(('target_capture','case_id',case_id,run/f'initialization/target-{i:02d}.pt'))
for i,case_id in enumerate(fit_ids): expected_tensor_rows.append(('native_logits','case_id',case_id,run/f'initialization/native-logits-{i:02d}.pt'))
for label in ('seeded-untrained','initialized-start','fit-endpoint'): expected_tensor_rows.append(('adapter_checkpoint','label',label,run/f"training/adapter-{label}.pt"))
observed={}; kinds={}; total=0; tensor_entries=[]; declared_paths=set()
for record,expected in zip(records,expected_tensor_rows):
 kind,identity_key,identity,path_expected=expected
 value=record.get('file')
 if (record.get('kind')!=kind or record.get(identity_key)!=identity or not isinstance(value,dict) or set(value)!={'path','bytes','sha256'}
  or pathlib.Path(value['path'])!=path_expected or not isinstance(value['bytes'],int) or value['bytes']<=0
  or not isinstance(value['sha256'],str) or len(value['sha256'])!=64): raise RuntimeError('tensor path or identity changed')
 path=pathlib.Path(record['file']['path'])
 if path.is_symlink() or not path.is_file() or run not in path.parents or str(path) in declared_paths: raise RuntimeError('unsafe or duplicate tensor inventory path')
 declared_paths.add(str(path)); tensor_entries.append((record,path))
 kinds[record['kind']]=kinds.get(record['kind'],0)+1; total+=value['bytes']
storage_plan=read(pathlib.Path(config['storage_plan']['path']))
if (storage_plan.get('schema')!='qwen-granite-adapter-fit-storage-admission-plan/v1'
 or storage_plan.get('checkpoint_state_bytes')!=278282560
 or storage_plan.get('three_checkpoint_bytes')!=834847680
 or storage_plan.get('adapter_parameter_gradient_two_moment_gpu_bytes')!=1105264640
 or storage_plan.get('new_tensor_budget_bytes')!=30<<30
 or storage_plan.get('separate_disk_reserve_bytes')!=30<<30): raise RuntimeError('storage arithmetic changed')
if (kinds!={'source_capture':20,'target_capture':16,'native_logits':4,'adapter_checkpoint':3} or inventory.get('files')!=43 or inventory.get('bytes')!=total
 or total>config['tensor_budget']['new_tensor_bytes_maximum'] or total>storage_plan['serialized_tensor_bytes_upper_estimate']): raise RuntimeError('tensor inventory totals changed')
admission=read(run/'admission.json'); storage=read(run/'storage-admission.json'); controls=read(run/'runtime-controls.json'); cuda=config['cuda']
exact(admission,{'schema','gpu','host_memory','processes','own_bytes','free_disk_bytes','unix'},'admission')
if (admission['schema']!='qwen-granite-adapter-fit-admission/v1' or admission['gpu']['uuid']!=cuda['gpu_uuid']
 or admission['gpu']['free_bytes']<cuda['minimum_free_bytes'] or admission['host_memory']['available_bytes']<cuda['minimum_host_available_bytes']
 or admission['host_memory']['process_rss_bytes']>cuda['process_rss_ceiling_bytes'] or admission['own_bytes']>cuda['process_ceiling_bytes']
 or admission['free_disk_bytes']<cuda['disk_reserve_bytes'] or cuda['protected_pid'] not in {p['pid'] for p in admission['processes']}
 or bool({p['pid'] for p in admission['processes']}-{cuda['protected_pid'],launch['pid']})
 or admission['own_bytes']!=sum(p['used_bytes'] for p in admission['processes'] if p['pid']==launch['pid'])): raise RuntimeError('admission changed')
exact(storage,{'schema','storage_plan','projected_tensor_bytes','free_bytes','reserve_bytes','passed',*FLAGS},'storage admission'); flags(storage,'storage admission')
if (storage['schema']!='qwen-granite-adapter-fit-storage-admission/v1' or storage['storage_plan']!=config['storage_plan']
 or storage['projected_tensor_bytes']+storage['reserve_bytes']>storage['free_bytes'] or storage['reserve_bytes']!=config['tensor_budget']['disk_reserve_bytes'] or storage['passed'] is not True): raise RuntimeError('storage admission changed')
exact(controls,{'schema','seed','cuda_seeded','cuda_visible_devices','cublas_workspace_config','deterministic_algorithms','matmul_allow_tf32','cudnn_allow_tf32','allocator_limit_bytes','device_total_memory'},'runtime controls')
if (controls['schema']!='qwen-granite-adapter-fit-runtime-controls/v1' or controls['seed']!=config['seed'] or controls['cuda_seeded'] is not True
 or controls['cuda_visible_devices']!=cuda['gpu_uuid'] or controls['cublas_workspace_config']!=':4096:8' or controls['deterministic_algorithms'] is not True
 or controls['matmul_allow_tf32'] is not False or controls['cudnn_allow_tf32'] is not False or controls['allocator_limit_bytes']!=cuda['allocator_limit_bytes']): raise RuntimeError('runtime controls changed')
resources=lines(run/'resources.jsonl')
expected_stages=['source-model-loaded',*[f'source-capture-{i}' for i in range(1,21)],'source-clean','target-model-loaded','initialized-start',*[f'update-{i}-before-barrier' for i in range(1,65)],'evaluation-complete','completed']
if [row.get('stage') for row in resources]!=expected_stages: raise RuntimeError('resource stages changed')
for row in resources:
 exact(row,{'stage','gpu','host_memory','processes','own_bytes','free_disk_bytes','unix','allocated_bytes','reserved_bytes','peak_allocated_bytes','peak_reserved_bytes'},'resource row')
 numeric=('own_bytes','free_disk_bytes','unix','allocated_bytes','reserved_bytes','peak_allocated_bytes','peak_reserved_bytes')
 if (any(not finite(row[k]) or row[k]<0 for k in numeric) or row['gpu']['uuid']!=cuda['gpu_uuid']
  or row['host_memory']['process_rss_bytes']>cuda['process_rss_ceiling_bytes'] or row['free_disk_bytes']<cuda['disk_reserve_bytes']
  or row['own_bytes']!=sum(p['used_bytes'] for p in row['processes'] if p['pid']==launch['pid'])
  or {p['pid'] for p in row['processes']}!={cuda['protected_pid'],launch['pid']}
  or row.get('own_bytes',0)>cuda['process_ceiling_bytes'] or row.get('allocated_bytes',0)>cuda['allocator_limit_bytes'] or row.get('reserved_bytes',0)>cuda['allocator_limit_bytes'] or row.get('peak_allocated_bytes',0)>cuda['allocator_limit_bytes'] or row.get('peak_reserved_bytes',0)>cuda['allocator_limit_bytes']):
  raise RuntimeError('resource cap exceeded')
pids={launch['pid'],launch['monitor_pid']}
if len(pids)!=2 or any(pathlib.Path('/proc',str(pid)).exists() for pid in pids): raise RuntimeError('task still alive')
with pathlib.Path(config['lock']['path']).open('r') as lock:
 identity=os.fstat(lock.fileno())
 if (identity.st_dev,identity.st_ino)!=(config['lock']['device'],config['lock']['inode']): raise RuntimeError('lock changed')
 fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB); fcntl.flock(lock.fileno(),fcntl.LOCK_UN)
raw=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,used_gpu_memory','--format=csv,noheader,nounits'],text=True,timeout=15)
owners={int(parts[1].strip()) for line in raw.splitlines() if line.strip() for parts in [line.split(',')] if parts[0].strip()==cuda['gpu_uuid']}
if owners!={cuda['protected_pid']}: raise RuntimeError('GPU owner closure changed')
physical_tensor_paths=set()
for path in sorted(parent.rglob('*.pt')):
 if path.is_symlink() or not path.is_file() or run not in path.parents: raise RuntimeError('unsafe physical tensor path')
 physical_tensor_paths.add(str(path))
if physical_tensor_paths!=declared_paths or len(physical_tensor_paths)!=43: raise RuntimeError('physical tensor namespace changed')
files={};bindings={}
for path in sorted(parent.rglob('*')):
 if path.is_symlink(): raise RuntimeError('symlink in output')
 if path.is_file() and path.suffix!='.pt':
  if path.suffix not in {'.json','.jsonl','.log'}: raise RuntimeError('unexpected output file')
  name=str(path.relative_to(parent)); raw=path.read_bytes(); files[name]=raw.decode('utf8'); bindings[name]={'path':str(path),'bytes':len(raw),'sha256':hashlib.sha256(raw).hexdigest()}
expected_metadata={'dispatch.json','monitor-launch.json','monitor.log','launch.json','run.log','exit.json',
 'run-v1/storage-admission.json','run-v1/RUN.json','run-v1/admission.json','run-v1/runtime-controls.json','run-v1/resources.jsonl',
 'run-v1/model-before.json','run-v1/model-after.json','run-v1/cleanup.json','run-v1/tensor-inventory.json','run-v1/result.json','run-v1/WORK-COMPLETE.json',
 'run-v1/source/parameter-before.json','run-v1/source/parameter-after.json','run-v1/source/captures.json','run-v1/source/timings.json','run-v1/source/cleanup.json',
 'run-v1/initialization/model-before.json','run-v1/initialization/model-after.json','run-v1/initialization/target-captures.json','run-v1/initialization/native-logits.json',
 'run-v1/initialization/CAPTURES-FROZEN.json','run-v1/initialization/seeded-control-proof.json','run-v1/initialization/pre-initialization-adapter.json',
 'run-v1/initialization/layer-evidence.jsonl','run-v1/initialization/report.json',
 'run-v1/training/adapter-seeded-untrained.json','run-v1/training/adapter-initialized-start.json','run-v1/training/adapter-fit-endpoint.json',
 'run-v1/training/optimizer-state-after-first-update.json','run-v1/training/updates.jsonl','run-v1/training/checkpoint-inventory.json',
 'run-v1/training/ENDPOINTS-FROZEN.json','run-v1/training/summary.json','run-v1/evaluation/start-measurements.jsonl','run-v1/evaluation/end-measurements.jsonl'}
if set(files)!=expected_metadata or sum(item['bytes'] for item in bindings.values())>128*1024*1024: raise RuntimeError('metadata inventory changed')
print(json.dumps({'phase':'prehash-metadata-validated'}),file=sys.stderr,flush=True)
physical_total=0
for record,path in tensor_entries:
 value=bind(path); observed[str(path)]=value; physical_total+=value['bytes']
 if value!=record['file']: raise RuntimeError('new tensor changed: '+str(path))
if physical_total!=total: raise RuntimeError('physical tensor total changed')
print(json.dumps({'phase':'tensor-hashes-complete','files':43}),file=sys.stderr,flush=True)
receipt={'schema':'qwen-granite-adapter-fit-physical-closure/v1','verdict':'PASS_ADAPTER_FIT_PHYSICAL_CLOSURE','unix':time.time(),'config':bind(config_path),'result':bind(run/'result.json'),'work':bind(run/'WORK-COMPLETE.json'),'exit':bind(parent/'exit.json'),'installed':installed,'updates_verified':64,'evaluation_rows_verified':8,'prehash_metadata_validated':True,'tensor_hash_phase_completed':True,'new_tensor_files_rehashed':43,'new_tensor_bytes_rehashed':total,'tensor_bindings':observed,'task_pids_absent':sorted(pids),'original_lock_released':True,'protected_pid_present':cuda['protected_pid'],'strict_zero_cleanup':True,'classification':gate['classification'],'independent_acceptance_required':True,'contains_tensors':False,'files':bindings,**FLAGS}
print(json.dumps({'files':files,'closure':receipt},sort_keys=True))
'''


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    destination = ROOT / "retrieved-v1"
    receipt_path = ROOT / "physical-closure-v1.json"
    error_path = ROOT / "collector-error-v1.json"
    if destination.exists() or receipt_path.exists() or error_path.exists():
        raise FileExistsError("probe metadata or closure already exists")
    manifest = json.loads((ROOT / "upload-manifest-v1.json").read_bytes())
    files = manifest.get("files")
    if not isinstance(files, dict):
        raise ValueError("upload manifest inventory changed")
    installed = {name: value["sha256"] for name, value in files.items()}
    try:
        response = operate.transport()._remote_python(
            "gh200",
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
                value = value.decode("utf-8", errors="replace")
            return str(value)[-65536:]

        with error_path.open("x") as stream:
            json.dump(
                {
                    "schema": "qwen-granite-adapter-fit-collector-error/v1",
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
        data = content.encode("utf8")
        expected = payload["closure"]["files"][name]
        if len(data) != expected["bytes"] or hashlib.sha256(data).hexdigest() != expected["sha256"]:
            raise ValueError("metadata transport changed")
        with path.open("xb") as stream:
            stream.write(data)
    receipt = payload["closure"]
    receipt["collector_sha256"] = sha256(Path(__file__))
    with receipt_path.open("x") as stream:
        json.dump(receipt, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"verdict": receipt["verdict"], "files": len(receipt["files"])}, sort_keys=True))


if __name__ == "__main__":
    main()
