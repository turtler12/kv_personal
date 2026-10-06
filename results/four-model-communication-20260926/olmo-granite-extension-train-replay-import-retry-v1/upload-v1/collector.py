"""Collect metadata and stat-close the fixed extension TRAIN replay."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import sys
from typing import Any, Mapping


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import operate  # pyright: ignore[reportMissingImports]  # noqa: E402


ROOT = Path(operate.ROOT)
FLAGS = {
    key: False
    for key in (
        "quality_certified",
        "qualification_allowed",
        "route_qualified",
        "promotion_allowed",
        "winner_selected",
    )
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_measurement_row(
    row: Mapping[str, Any],
    case: Mapping[str, Any],
    donor_id: str,
    selection: Mapping[str, Any],
    encounter: Mapping[str, Any],
) -> None:
    arms = {
        "native_cached",
        "mapped_correct_source",
        "physical_source_zero",
        "within_bucket_wrong_source",
        "seeded_untrained",
    }
    if set(row) != {
        "schema",
        "case_id",
        "article_sha256",
        "bucket",
        "parity",
        "arms",
        "scope",
        "selection",
        "original_encounter",
        "comparison_is_descriptive_only",
        *FLAGS,
    }:
        raise ValueError("measurement row fields changed")
    if any(row.get(key) is not value for key, value in FLAGS.items()):
        raise ValueError("measurement flags changed")
    if (
        row.get("schema") != "olmo-granite-train-replay-measurement/v1"
        or row.get("scope") != "training_replay"
        or row.get("selection") != selection
        or row.get("original_encounter") != encounter
        or row.get("comparison_is_descriptive_only") is not True
        or row.get("case_id") != case.get("id")
        or row.get("article_sha256") != case.get("article_sha256")
        or row.get("bucket") != case.get("prefix_bucket")
        or set(row.get("arms", {})) != arms
    ):
        raise ValueError("measurement identity changed")
    parity = row.get("parity", {})
    if (
        set(parity) != {"passed", "kl", "nll_delta", "argmax_matches"}
        or parity.get("passed") is not True
        or any(
            isinstance(parity.get(key), bool)
            or not isinstance(parity.get(key), (int, float))
            or not math.isfinite(parity[key])
            for key in ("kl", "nll_delta")
        )
        or abs(parity["kl"]) > 1e-5
        or abs(parity["nll_delta"]) > 1e-4
        or type(parity.get("argmax_matches")) is not int
        or parity["argmax_matches"] != 64
    ):
        raise ValueError("measurement parity changed")
    for name, arm in row["arms"].items():
        if set(arm) != {"kl", "nll_delta", "evidence"}:
            raise ValueError("measurement arm fields changed")
        if any(
            isinstance(arm[key], bool)
            or not isinstance(arm[key], (int, float))
            or not math.isfinite(arm[key])
            for key in ("kl", "nll_delta")
        ) or arm["kl"] < -1e-5:
            raise ValueError("measurement score changed")
        evidence = arm["evidence"]
        proof = evidence.get("suffix_proof")
        trace = evidence.get("suffix_trace")
        if (
            not isinstance(proof, Mapping)
            or proof.get("execution_kind") != "cached_suffix"
            or proof.get("scored_tokens") != 64
            or not isinstance(trace, list)
            or len(trace) != 1
            or trace[0].get("cache_present") is not True
            or trace[0].get("prefix_tokens_forwarded") != 0
        ):
            raise ValueError("measurement suffix proof changed")
        if name == "native_cached":
            prefix = evidence.get("prefix_proof", {})
            prefix_trace = evidence.get("prefix_trace", [])
            if (
                prefix.get("resulting_cache_tokens") != prefix.get("input_tokens")
                or not isinstance(prefix_trace, list)
                or len(prefix_trace) != 1
                or prefix_trace[0].get("purpose") != "native_prefix"
                or prefix_trace[0].get("cache_present") is not False
                or prefix_trace[0].get("used_native_prefix") is not True
                or not isinstance(evidence.get("frozen_native_reference"), Mapping)
            ):
                raise ValueError("native cached proof changed")
        if name == "mapped_correct_source" and evidence.get("source_case_id") != case["id"]:
            raise ValueError("correct source changed")
        if name == "physical_source_zero" and evidence.get("control_proof", {}).get(
            "nonzero_values"
        ) != 0:
            raise ValueError("physical zero changed")
        if name == "within_bucket_wrong_source" and evidence.get(
            "source_case_id"
        ) != donor_id:
            raise ValueError("wrong source changed")
        if name == "seeded_untrained" and evidence.get("source_case_id") != case["id"]:
            raise ValueError("seeded source changed")


REMOTE_CHECK = r'''
import fcntl,hashlib,importlib.util,json,math,os,pathlib,signal,subprocess,sys,time
root=pathlib.Path(sys.argv[1]);installed=json.loads(sys.argv[2]);code=root/'code-v1';parent=root/'attempt-v1';run=parent/'run-v1';config_path=code/'protocol-h100-v1.json'
FLAGS={'quality_certified':False,'qualification_allowed':False,'route_qualified':False,'promotion_allowed':False,'winner_selected':False};GPU='GPU-884d201e-f9b6-7c1f-7dce-0fed92e25b2e';PROTECTED=68068
def deadline(_s,_f):raise TimeoutError('extension TRAIN replay closure exceeded 600 seconds')
signal.signal(signal.SIGALRM,deadline);signal.alarm(600)
def sha(path):
 h=hashlib.sha256()
 with path.open('rb') as stream:
  for block in iter(lambda:stream.read(8<<20),b''):h.update(block)
 return h.hexdigest()
def bind(path):return {'path':str(path),'bytes':path.stat().st_size,'sha256':sha(path)}
def stat(path):
 value=path.lstat()
 if path.is_symlink() or not path.is_file():raise RuntimeError('nonregular historical tensor: '+str(path))
 return {'path':str(path),'bytes':value.st_size,'device':value.st_dev,'inode':value.st_ino,'mtime_ns':value.st_mtime_ns}
def read(path):
 if path.is_symlink() or not path.is_file():raise RuntimeError('nonregular metadata: '+str(path))
 value=json.loads(path.read_bytes().decode('utf8'))
 if not isinstance(value,dict):raise RuntimeError('metadata object changed')
 return value
def lines(path):return [json.loads(x) for x in path.read_bytes().decode('utf8').splitlines() if x]
def exact(value,keys,label):
 if set(value)!=set(keys):raise RuntimeError(label+' keys changed')
def flags(value,label):
 if any(value.get(k) is not v for k,v in FLAGS.items()):raise RuntimeError(label+' flags changed')
def finite(value):return not isinstance(value,bool) and isinstance(value,(int,float)) and math.isfinite(value)
def canonical(value):return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def check(value,path):
 if value!=bind(path):raise RuntimeError('metadata binding changed: '+str(path))
for name,want in installed.items():
 path=code/name
 if path.is_symlink() or not path.is_file() or sha(path)!=want:raise RuntimeError('installed file changed: '+name)
config=read(config_path);config_sha=sha(config_path)
spec=importlib.util.spec_from_file_location('physical_extension_train_replay',code/'replay_phase.py')
if spec is None or spec.loader is None:raise RuntimeError('producer unavailable')
producer=importlib.util.module_from_spec(spec);sys.modules[spec.name]=producer;spec.loader.exec_module(producer)
validated=producer.validate_config(config,config_path,config_sha);inputs=validated['inputs'];base=validated['prior_config'];extension=validated['extension'];extension_config=validated['extension_config'];anchors=read(pathlib.Path(config['tensor_stat_anchors']['path']));manifest=read(pathlib.Path(config['native_manifest']['path']))
extended_metadata=read(pathlib.Path(extension_config['extended_endpoint_metadata']['path']));seeded_metadata=read(pathlib.Path(extension_config['seeded_untrained_metadata']['path']))
ids=[c['id'] for c in inputs['dev']];cases={c['id']:c for c in inputs['dev']};donors=inputs['donor'];source_by=inputs['source_by_id'];encounters=inputs['encounters'];selection=read(pathlib.Path(config['prior_replay_config']['path']));selection=read(pathlib.Path(selection['selection']['path']));selected={r['case_id']:r for r in selection['records']}
if len(ids)!=64 or len(set(ids))!=64 or list(selected)!=ids or len(anchors['sources'])!=64 or len(anchors['native_references'])!=64 or len(anchors['checkpoints'])!=2 or anchors.get('historical_tensor_files_rehashed')!=0:raise RuntimeError('historical inventory changed')
dispatch=read(parent/'dispatch.json');monitor=read(parent/'monitor-launch.json');launch=read(parent/'launch.json');end=read(parent/'exit.json');runrow=read(run/'RUN.json');work=read(run/'WORK-COMPLETE.json');result=read(run/'result.json')
for label,row in (('dispatch',dispatch),('monitor',monitor),('launch',launch),('exit',end)):flags(row,label)
exact(runrow,{'schema','pid','started_unix','config_sha256','worker_id'},'RUN');exact(work,{'schema','pid','completed_unix','config_sha256','result','flags'},'WORK')
if dispatch['schema']!='olmo-granite-extension-train-replay-dispatch/v1' or monitor['schema']!='olmo-granite-extension-train-replay-monitor-launch/v1' or runrow['schema']!='olmo-granite-extension-train-replay-run/v1' or work['schema']!='olmo-granite-extension-train-replay-work-complete/v1' or work['flags']!=FLAGS or dispatch['output']!=str(run) or monitor['output']!=str(run) or not dispatch['config_sha256']==monitor['config_sha256']==launch['config_sha256']==end['config_sha256']==runrow['config_sha256']==work['config_sha256']==config_sha or not dispatch['monitor_pid']==monitor['monitor_pid']==launch['monitor_pid']==end['monitor_pid'] or not launch['pid']==end['pid']==runrow['pid']==work['pid'] or launch['timeout_seconds']!=1800 or launch['cublas_workspace_config']!=':4096:8' or end['returncode']!=0 or end['timed_out'] is not False or end['signals_received']!=[] or end['signals_sent']!=[] or end['child_reaped'] is not True or work['result']!=bind(run/'result.json'):raise RuntimeError('lifecycle changed')
if launch['started_unix']>runrow['started_unix'] or runrow['started_unix']>work['completed_unix'] or work['completed_unix']>end['finished_unix']:raise RuntimeError('chronology changed')
for name in ('FAILED.json','primary-error.json','cleanup-error.json','cleanup-error-state.json'):
 if (run/name).exists():raise RuntimeError('failure marker present')
result_keys={'schema','config_sha256','evaluations','historical_identities','tensor_inventory','checkpoint_identities','seeded_untrained_before','seeded_untrained_after','seeded_untrained_frozen','prior_result','prior_physical','native_manifest','tensor_stat_anchors','resources','model_before','model_after','cleanup','strict_zero','replay_rows','replay_cases','training_performed','train_replay_performed','dev_evaluation_performed','classification',*FLAGS}
exact(result,result_keys,'result');flags(result,'result')
if result['schema']!='olmo-granite-extension-train-replay-result/v1' or result['config_sha256']!=config_sha or result['strict_zero'] is not True or result['replay_rows']!=64 or result['replay_cases']!=64 or result['training_performed'] is not False or result['train_replay_performed'] is not True or result['dev_evaluation_performed'] is not False or result['classification']!='EXTENSION_TRAIN_REPLAY_COMPLETE_UNQUALIFIED' or result['seeded_untrained_frozen'] is not True or result['prior_result']!=config['prior_result'] or result['prior_physical']!=config['prior_physical'] or result['native_manifest']!=config['native_manifest'] or result['tensor_stat_anchors']!=config['tensor_stat_anchors']:raise RuntimeError('result changed')
bound={'historical_identities':'historical-identities.json','tensor_inventory':'tensor-inventory.json','checkpoint_identities':'checkpoint-identities.json','seeded_untrained_before':'replay/seeded-untrained-before.json','seeded_untrained_after':'replay/seeded-untrained-after.json','resources':'resources.jsonl','model_before':'model-before.json','model_after':'model-after.json','cleanup':'cleanup.json'}
for key,name in bound.items():check(result[key],run/name)
if set(result['evaluations'])!={'extended_endpoint'}:raise RuntimeError('evaluation inventory changed')
evidence=result['evaluations']['extended_endpoint'];measurements=run/'replay/extended_endpoint-measurements.jsonl';rows=lines(measurements);flags(evidence,'evaluation')
exact(evidence,{'label','rows','measurements','adapter_before','adapter_after','adapter_frozen','evaluation_seconds','case_ids',*FLAGS},'evaluation')
if evidence['label']!='extended_endpoint' or evidence['rows']!=64 or evidence['measurements']!=bind(measurements) or evidence['case_ids']!=ids or evidence['adapter_frozen'] is not True or not finite(evidence['evaluation_seconds']) or evidence['evaluation_seconds']<=0 or [r.get('case_id') for r in rows]!=ids:raise RuntimeError('evaluation evidence changed')
for row in rows:
 flags(row,'measurement');cid=row['case_id'];case=cases[cid]
 if set(row)!={'schema','case_id','article_sha256','bucket','parity','arms','scope','selection','original_encounter','comparison_is_descriptive_only',*FLAGS} or row.get('schema')!='olmo-granite-train-replay-measurement/v1' or row.get('scope')!='training_replay' or row.get('selection')!=selected[cid] or row.get('original_encounter')!=encounters[cid] or row.get('comparison_is_descriptive_only') is not True or row.get('article_sha256')!=case['article_sha256'] or row.get('bucket')!=case['prefix_bucket'] or set(row.get('arms',{}))!={'native_cached','mapped_correct_source','physical_source_zero','within_bucket_wrong_source','seeded_untrained'}:raise RuntimeError('measurement identity changed')
 parity=row.get('parity',{})
 if set(parity)!={'passed','kl','nll_delta','argmax_matches'} or parity.get('passed') is not True or not finite(parity.get('kl')) or not finite(parity.get('nll_delta')) or abs(parity['kl'])>1e-5 or abs(parity['nll_delta'])>1e-4 or type(parity.get('argmax_matches')) is not int or parity.get('argmax_matches')!=64:raise RuntimeError('native parity changed')
 for name,arm in row['arms'].items():
  if set(arm)!={'kl','nll_delta','evidence'} or not finite(arm['kl']) or not finite(arm['nll_delta']) or arm['kl']< -1e-5:raise RuntimeError('arm score changed')
  ev=arm['evidence'];proof=ev.get('suffix_proof');trace=ev.get('suffix_trace');target=case['render_checks']['granite'];consumed=proof.get('consumed_input_ids') if isinstance(proof,dict) else None;targets=proof.get('target_ids') if isinstance(proof,dict) else None
  if not isinstance(consumed,list) or not isinstance(targets,list) or len(consumed)!=64 or len(targets)!=64 or consumed[1:]!=targets[:-1] or canonical(consumed+[targets[-1]])!=target['continuation_ids']['sha256'] or proof.get('input_ids_sha256')!=canonical([consumed]) or proof.get('target_ids_sha256')!=canonical([targets]) or canonical(targets)!=target['target_ids']['sha256'] or proof.get('execution_kind')!='cached_suffix' or proof.get('scored_tokens')!=64 or not isinstance(trace,list) or len(trace)!=1 or trace[0].get('input_ids_sha256')!=proof.get('input_ids_sha256') or trace[0].get('process_id')!=launch['pid'] or trace[0].get('cache_present') is not True or trace[0].get('prefix_tokens_forwarded')!=0 or trace[0].get('model_id')!='granite' or trace[0].get('model_artifacts_sha256')!='696ec44a0e05f3f599c9157a9daa70e5d08fa2a5723a5bf69e08020f9b121e0a' or trace[0].get('purpose')!=name:raise RuntimeError('suffix proof changed')
  control=ev.get('control_proof',{})
  if name=='native_cached':
   prefix=ev.get('prefix_proof');prefix_trace=ev.get('prefix_trace');prefix_consumed=prefix.get('consumed_input_ids') if isinstance(prefix,dict) else None;reference=manifest['records'][ids.index(cid)];prefix_check=target['prefix_ids']
   if ev.get('frozen_native_reference')!=reference['file'] or set(prefix or {})!={'input_tokens','consumed_input_ids','input_ids_sha256','resulting_cache_tokens'} or not isinstance(prefix_consumed,list) or prefix.get('input_tokens')!=prefix_check['count'] or prefix.get('resulting_cache_tokens')!=prefix_check['count'] or canonical(prefix_consumed)!=prefix_check['sha256'] or prefix.get('input_ids_sha256')!=canonical([prefix_consumed]) or not isinstance(prefix_trace,list) or len(prefix_trace)!=1 or prefix_trace[0].get('process_id')!=launch['pid'] or prefix_trace[0].get('model_id')!='granite' or prefix_trace[0].get('purpose')!='native_prefix' or prefix_trace[0].get('cache_present') is not False or prefix_trace[0].get('used_native_prefix') is not True or prefix_trace[0].get('generated_native_prefix') is not True or prefix_trace[0].get('input_ids_sha256')!=prefix.get('input_ids_sha256'):raise RuntimeError('native cached proof changed')
  if name=='mapped_correct_source' and (ev.get('source_case_id')!=cid or control.get('control')!='correct_source' or control.get('source_case_id')!=cid or control.get('recipient_case_id')!=cid):raise RuntimeError('correct source changed')
  if name=='physical_source_zero' and (ev.get('source_case_id')!=cid or control.get('control')!='physical_pre_adapter_source_zero' or control.get('source_case_id')!=cid or control.get('recipient_case_id')!=cid or control.get('method')!='zeros_like_float32' or control.get('shape')!=source_by[cid]['shape'] or control.get('nonzero_values')!=0 or control.get('dtype')!='float32' or control.get('applied_before_adapter') is not True or control.get('input_mutated') is not False):raise RuntimeError('physical zero changed')
  if name=='within_bucket_wrong_source':
   source=source_by[donors[cid]];correct=source_by[cid];method='identity_clone' if source['shape'][1]==correct['shape'][1] else 'linear_interpolate_align_corners_false'
   if ev.get('source_case_id')!=donors[cid] or control.get('control')!='mismatched_shuffled_source' or control.get('source_case_id')!=donors[cid] or control.get('recipient_case_id')!=cid or control.get('wrong_source_case_id')!=donors[cid] or control.get('alignment_geometry_case_id')!=cid or control.get('source_shape')!=source['shape'] or control.get('result_shape')!=[source['shape'][0],correct['shape'][1],source['shape'][2]] or control.get('source_tokens')!=source['shape'][1] or control.get('target_source_tokens')!=correct['shape'][1] or control.get('dtype')!='float32' or control.get('method')!=method or control.get('align_corners')!=(False if method.startswith('linear_') else None) or control.get('input_mutated') is not False:raise RuntimeError('wrong source changed')
  if name=='seeded_untrained' and (ev.get('source_case_id')!=cid or control.get('control')!='correct_source' or control.get('source_case_id')!=cid or control.get('recipient_case_id')!=cid):raise RuntimeError('seeded control changed')
candidate_before=read(run/'replay/extended_endpoint-adapter-before.json');candidate_after=read(run/'replay/extended_endpoint-adapter-after.json');seeded_before=read(run/'replay/seeded-untrained-before.json');seeded_after=read(run/'replay/seeded-untrained-after.json')
if candidate_before!=candidate_after or candidate_before!=extended_metadata['adapter_manifest'] or seeded_before!=seeded_after or not extension.same_manifest_after_cpu_to_cuda(seeded_metadata['adapter_manifest'],seeded_before):raise RuntimeError('adapter changed')
if evidence['adapter_before']!=bind(run/'replay/extended_endpoint-adapter-before.json') or evidence['adapter_after']!=bind(run/'replay/extended_endpoint-adapter-after.json'):raise RuntimeError('adapter binding changed')
if read(run/'model-before.json')!=inputs['accepted_model_manifest'] or read(run/'model-before.json')!=read(run/'model-after.json') or read(run/'cleanup.json')!={'allocated_bytes':0,'reserved_bytes':0,'strict_zero':True}:raise RuntimeError('model or cleanup changed')
inventory=read(run/'tensor-inventory.json');flags(inventory,'tensor inventory')
if inventory!={'schema':'olmo-granite-extension-train-replay-tensor-inventory/v1','new_tensor_files':0,'new_tensor_bytes':0,'historical_source_files':64,'historical_native_reference_files':64,'historical_checkpoint_files':2,'historical_files_rehashed':0,**FLAGS}:raise RuntimeError('tensor inventory changed')
identities=read(run/'historical-identities.json');flags(identities,'historical identities')
if identities.get('schema')!='olmo-granite-extension-train-replay-historical-identities/v1' or identities.get('before')!=identities.get('after') or identities.get('unchanged') is not True or identities.get('before')!={'sources':anchors['sources'],'native_references':anchors['native_references'],'checkpoints':anchors['checkpoints']}:raise RuntimeError('historical identities changed')
checkpoints=read(run/'checkpoint-identities.json');flags(checkpoints,'checkpoint identities')
if checkpoints.get('schema')!='olmo-granite-extension-train-replay-checkpoint-identities/v1' or checkpoints.get('before')!=checkpoints.get('after') or checkpoints.get('unchanged') is not True or set(checkpoints.get('before',{}))!={'extended_endpoint_checkpoint','seeded_untrained_checkpoint'} or list(checkpoints['before'].values())!=anchors['checkpoints']:raise RuntimeError('checkpoint identities changed')
controls=read(run/'runtime-controls.json');flags(controls,'runtime controls')
if controls!={'schema':'olmo-granite-extension-train-replay-runtime-controls/v1','seed':2026100222,'deterministic_algorithms':True,'cuda_visible_devices':GPU,'cublas_workspace_config':':4096:8','matmul_allow_tf32':False,'cudnn_allow_tf32':False,**FLAGS}:raise RuntimeError('runtime controls changed')
admission=read(run/'admission.json');processes=admission.get('processes',[])
if admission.get('schema')!='olmo-granite-extension-train-replay-admission/v1' or admission.get('gpu',{}).get('uuid')!=GPU or admission.get('gpu',{}).get('free_bytes',0)<50<<30 or admission.get('host_memory',{}).get('available_bytes',0)<64<<30 or admission.get('host_memory',{}).get('process_rss_bytes',(64<<30)+1)>64<<30 or admission.get('free_disk_bytes',0)<30<<30 or not isinstance(processes,list) or {x.get('pid') for x in processes}!={PROTECTED} or admission.get('own_bytes')!=0:raise RuntimeError('admission changed')
resources=lines(run/'resources.jsonl');stages=['target-model-loaded','native-references-loaded','replay-extended_endpoint-loaded',*[f'replay-extended_endpoint-{i}' for i in range(1,65)],'replay-extended_endpoint-complete','completed']
if [r.get('stage') for r in resources]!=stages:raise RuntimeError('resource stages changed')
for row in resources:
 exact(row,{'stage','gpu','host_memory','processes','own_bytes','free_disk_bytes','unix','allocated_bytes','reserved_bytes','peak_allocated_bytes','peak_reserved_bytes'},'resource row');processes=row['processes']
 if not isinstance(processes,list) or any(not isinstance(x,dict) or set(x)!={'pid','used_bytes'} or type(x['pid']) is not int or type(x['used_bytes']) is not int or x['used_bytes']<0 for x in processes):raise RuntimeError('resource process row changed')
 if {x['pid'] for x in processes}!={PROTECTED,launch['pid']} or row['own_bytes']!=sum(x['used_bytes'] for x in processes if x['pid']==launch['pid']) or row.get('gpu',{}).get('uuid')!=GPU or row['own_bytes']>43<<30 or row.get('host_memory',{}).get('available_bytes',0)<64<<30 or row.get('host_memory',{}).get('process_rss_bytes',(64<<30)+1)>64<<30 or row.get('free_disk_bytes',0)<30<<30 or any(row.get(k,(44<<30)+1)>44<<30 for k in ('allocated_bytes','reserved_bytes','peak_allocated_bytes','peak_reserved_bytes')):raise RuntimeError('resource evidence changed')
pids={launch['pid'],launch['monitor_pid']}
if any(pathlib.Path('/proc',str(pid)).exists() for pid in pids):raise RuntimeError('task still alive')
with pathlib.Path(config['lock']['path']).open('r') as lock:
 identity=os.fstat(lock.fileno())
 if (identity.st_dev,identity.st_ino)!=(config['lock']['device'],config['lock']['inode']):raise RuntimeError('lock changed')
 fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB);fcntl.flock(lock.fileno(),fcntl.LOCK_UN)
raw=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,used_gpu_memory','--format=csv,noheader,nounits'],text=True,timeout=15);owners={int(p[1].strip()) for line in raw.splitlines() if line.strip() for p in [line.split(',')] if p[0].strip()==GPU}
if owners!={PROTECTED}:raise RuntimeError('GPU owner closure changed')
physical=[]
for path in parent.rglob('*.pt'):
 if path.is_symlink() or not path.is_file():raise RuntimeError('nonregular new tensor path')
 physical.append(path)
if physical:raise RuntimeError('new tensor file present')
metadata={};metadata_bindings={}
for path in sorted(parent.rglob('*')):
 if path.is_symlink():raise RuntimeError('symlink in output')
 if path.is_file():
  name=str(path.relative_to(parent));raw=path.read_bytes();metadata[name]=raw.decode('utf8');metadata_bindings[name]={'path':str(path),'bytes':len(raw),'sha256':hashlib.sha256(raw).hexdigest()}
expected={'dispatch.json','monitor-launch.json','monitor.log','launch.json','run.log','exit.json','run-v1/RUN.json','run-v1/admission.json','run-v1/runtime-controls.json','run-v1/resources.jsonl','run-v1/model-before.json','run-v1/model-after.json','run-v1/cleanup.json','run-v1/result.json','run-v1/WORK-COMPLETE.json','run-v1/historical-identities.json','run-v1/tensor-inventory.json','run-v1/checkpoint-identities.json','run-v1/replay/seeded-untrained-before.json','run-v1/replay/seeded-untrained-after.json','run-v1/replay/extended_endpoint-adapter-before.json','run-v1/replay/extended_endpoint-adapter-after.json','run-v1/replay/extended_endpoint-measurements.jsonl'}
if set(metadata)!=expected or sum(x['bytes'] for x in metadata_bindings.values())>256*1024*1024:raise RuntimeError('metadata inventory changed')
print(json.dumps({'phase':'prehash-metadata-validated'}),file=sys.stderr,flush=True)
source_stats=[]
for cid,want in zip(ids,anchors['sources'],strict=True):
 observed=stat(pathlib.Path(source_by[cid]['file']['path']))
 if observed!=want or observed!=source_by[cid]['stat_identity']:raise RuntimeError('historical source stat changed')
 source_stats.append(observed)
native_stats=[]
for row,want in zip(manifest['records'],anchors['native_references'],strict=True):
 observed=stat(pathlib.Path(row['file']['path']))
 if observed!=want:raise RuntimeError('historical native stat changed')
 native_stats.append(observed)
checkpoint_stats=[]
for want in anchors['checkpoints']:
 observed=stat(pathlib.Path(want['path']))
 if observed!=want:raise RuntimeError('historical checkpoint stat changed')
 checkpoint_stats.append(observed)
print(json.dumps({'phase':'historical-stats-complete','sources':64,'native_references':64,'checkpoints':2,'tensor_hashes':0}),file=sys.stderr,flush=True)
receipt={'schema':'olmo-granite-extension-train-replay-physical-closure/v1','verdict':'PASS_EXTENSION_TRAIN_REPLAY_PHYSICAL_CLOSURE','unix':time.time(),'config':bind(config_path),'result':bind(run/'result.json'),'work':bind(run/'WORK-COMPLETE.json'),'exit':bind(parent/'exit.json'),'installed':installed,'prehash_metadata_validated':True,'source_files_statted':64,'source_stat_identities':source_stats,'native_reference_files_statted':64,'native_reference_stat_identities':native_stats,'checkpoint_files_statted':2,'checkpoint_stat_identities':checkpoint_stats,'new_tensor_files':0,'historical_tensor_files_rehashed':0,'task_pids_absent':sorted(pids),'original_lock_released':True,'protected_pid_present':PROTECTED,'strict_zero_cleanup':True,'contains_tensors':False,'files':metadata_bindings,**FLAGS}
signal.alarm(0);print(json.dumps({'files':metadata,'closure':receipt},sort_keys=True))
'''


def main() -> None:
    destination = ROOT / "retrieved-replay-v1"
    receipt_path = ROOT / "replay-physical-closure-v1.json"
    error_path = ROOT / "replay-collector-error-v1.json"
    if destination.exists() or receipt_path.exists() or error_path.exists():
        raise FileExistsError("extension TRAIN replay collection output already exists")
    manifest = json.loads((ROOT / "upload-manifest-v1.json").read_bytes())
    files = manifest.get("files")
    if not isinstance(files, dict):
        raise ValueError("upload manifest inventory changed")
    installed = {name: value["sha256"] for name, value in files.items()}
    try:
        response = operate.transport()._remote_python(
            "h100", REMOTE_CHECK, [str(operate.REMOTE), json.dumps(installed)], timeout=600
        )
    except BaseException as error:
        with error_path.open("x") as stream:
            json.dump(
                {
                    "schema": "olmo-granite-extension-train-replay-collector-error/v1",
                    "error_type": type(error).__name__,
                    "returncode": getattr(error, "returncode", None),
                    "stdout_tail": str(getattr(error, "stdout", ""))[-65536:],
                    "stderr_tail": str(getattr(error, "stderr", ""))[-65536:],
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
        raise ValueError("metadata transport inventory changed")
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
