"""Collect evaluation metadata and physically close the 64 new native references."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
from typing import Any, Mapping


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import operate_evaluation_manifest_device_retry as operate  # pyright: ignore[reportMissingImports]  # noqa: E402

ROOT = Path(operate.ROOT)


FLAGS = {
    "quality_certified": False,
    "qualification_allowed": False,
    "route_qualified": False,
    "promotion_allowed": False,
    "winner_selected": False,
}
def validate_measurement_row(
    row: Mapping[str, Any], case: Mapping[str, Any], donor_id: str
) -> None:
    arms = {
        "native_cached", "mapped_correct_source", "physical_source_zero",
        "within_bucket_wrong_source", "seeded_untrained",
    }
    if set(row) != {"case_id", "article_sha256", "bucket", "parity", "arms", *FLAGS}:
        raise ValueError("measurement row fields changed")
    if any(row.get(key) is not value for key, value in FLAGS.items()):
        raise ValueError("measurement flags changed")
    if (
        row.get("case_id") != case.get("id")
        or row.get("article_sha256") != case.get("article_sha256")
        or row.get("bucket") != case.get("prefix_bucket")
        or set(row.get("arms", {})) != arms
    ):
        raise ValueError("measurement identity changed")
    parity = row.get("parity", {})
    if (
        set(parity) != {"passed", "kl", "nll_delta", "argmax_matches"}
        or
        parity.get("passed") is not True
        or any(isinstance(parity.get(key), bool) or not isinstance(parity.get(key), (int, float)) or not __import__("math").isfinite(parity[key]) for key in ("kl", "nll_delta"))
        or abs(parity["kl"]) > 1e-5
        or abs(parity["nll_delta"]) > 1e-4
        or type(parity.get("argmax_matches")) is not int
        or parity["argmax_matches"] != 64
    ):
        raise ValueError("measurement parity changed")
    for name, arm in row["arms"].items():
        if set(arm) != {"kl", "nll_delta", "evidence"}:
            raise ValueError("measurement arm fields changed")
        for key in ("kl", "nll_delta"):
            value = arm[key]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not __import__("math").isfinite(value):
                raise ValueError("measurement score changed")
        if arm["kl"] < -1e-5:
            raise ValueError("measurement KL changed")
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
        if name == "physical_source_zero" and evidence.get("control_proof", {}).get("nonzero_values") != 0:
            raise ValueError("physical zero changed")
        if name == "within_bucket_wrong_source" and evidence.get("source_case_id") != donor_id:
            raise ValueError("wrong source changed")
        if name == "seeded_untrained" and evidence.get("source_case_id") != case["id"]:
            raise ValueError("seeded source changed")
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


REMOTE_CHECK = r'''
import fcntl,hashlib,json,math,os,pathlib,signal,subprocess,sys,time
root=pathlib.Path(sys.argv[1]);installed=json.loads(sys.argv[2]);code=root/'code-v1';parent=root/'attempt-v1';run=parent/'run-v1';config_path=code/'protocol-h100-v1.json'
FLAGS={'quality_certified':False,'qualification_allowed':False,'route_qualified':False,'promotion_allowed':False,'winner_selected':False};CUDA={'device':'cuda:0','gpu_uuid':'GPU-884d201e-f9b6-7c1f-7dce-0fed92e25b2e','protected_pid':68068,'minimum_free_bytes':50<<30,'allocator_limit_bytes':44<<30,'process_ceiling_bytes':43<<30,'minimum_host_available_bytes':64<<30,'process_rss_ceiling_bytes':64<<30,'disk_reserve_bytes':30<<30};DIM={'source_layers':32,'source_width':8192,'target_layers':40,'target_width':2048,'rank':256,'residual_rank':64}
def deadline(_s,_f):raise TimeoutError('evaluation physical closure exceeded 600 seconds')
signal.signal(signal.SIGALRM,deadline);signal.alarm(600)
def sha(path):
 h=hashlib.sha256()
 with path.open('rb') as stream:
  for block in iter(lambda:stream.read(8<<20),b''):h.update(block)
 return h.hexdigest()
def bind(path):return {'path':str(path),'bytes':path.stat().st_size,'sha256':sha(path)}
def stat(path):
 value=path.lstat()
 if path.is_symlink() or not path.is_file():raise RuntimeError('nonregular path: '+str(path))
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
 if value!=bind(path):raise RuntimeError('binding changed: '+str(path))
def manifest(value,label):
 exact(value,{'tensor_count','finite','tensors','manifest_sha256'},label);body={k:value[k] for k in ('tensor_count','finite','tensors')}
 if value['finite'] is not True or value['tensor_count']!=len(value['tensors']) or value['manifest_sha256']!=canonical(body):raise RuntimeError(label+' changed')
def manifest_content(value,label,device):
 manifest(value,label);rows=[]
 for row in value['tensors']:
  exact(row,{'name','shape','dtype','device','finite','count','native_sha256'},label+' tensor')
  if row['device']!=device or row['finite'] is not True:raise RuntimeError(label+' device or finiteness changed')
  rows.append({k:row[k] for k in ('name','shape','dtype','finite','count','native_sha256')})
 return {'tensor_count':value['tensor_count'],'finite':value['finite'],'tensors':rows}
for name,want in installed.items():
 path=code/name
 if path.is_symlink() or not path.is_file() or sha(path)!=want:raise RuntimeError('installed file changed: '+name)
config=read(config_path);config_sha=sha(config_path)
top={'schema','worker_id','seed','helpers','data','data_readiness','capture_acceptance','capture_result','capture_physical_closure','source_manifest','training_acceptance','training_result','training_physical_closure','fit_acceptance','fit_result','fit_physical_closure','initialized_checkpoint','initialized_checkpoint_metadata','initialized_adapter_manifest','initialization_report','endpoint_checkpoint','endpoint_checkpoint_metadata','seeded_untrained_checkpoint','seeded_untrained_metadata','seeded_control_proof','wrong_source_plan','manifest','plan','plan_approval','code','cuda','lock','output_root','timeout_seconds','inner_timeout_seconds','models','dimensions','parity','tensor_budget','flags'}
if set(config)!=top or config['schema']!='olmo-granite-route-evaluation-config/v1' or config['worker_id']!='h100' or config['seed']!=2026100222 or config['timeout_seconds']!=1800 or config['inner_timeout_seconds']!=1680 or config['flags']!=FLAGS:raise RuntimeError('config changed')
if config['cuda']!=CUDA or config['lock']!={'path':'/home/ubuntu/model-mesh-20260926/.counterfactual-cuda-fp32.lock','device':64769,'inode':30718008} or config['output_root']!=str(parent) or config['dimensions']!=DIM or config['parity']!={'kl_maximum':1e-5,'nll_delta_maximum':1e-4,'argmax_matches':64} or config['tensor_budget']!={'native_reference_bytes_maximum':1<<30,'disk_reserve_bytes':30<<30}:raise RuntimeError('fixed evaluation contract changed')
for key in top-{'schema','worker_id','seed','helpers','code','cuda','lock','output_root','timeout_seconds','inner_timeout_seconds','models','dimensions','parity','tensor_budget','flags','initialized_checkpoint','endpoint_checkpoint','seeded_untrained_checkpoint'}:
 check(config[key],pathlib.Path(config[key]['path']))
for group in ('helpers','code'):
 for value in config[group].values():check(value,pathlib.Path(value['path']))
dispatch=read(parent/'dispatch.json');monitor=read(parent/'monitor-launch.json');launch=read(parent/'launch.json');end=read(parent/'exit.json');runrow=read(run/'RUN.json');work=read(run/'WORK-COMPLETE.json');result=read(run/'result.json')
for label,row in (('dispatch',dispatch),('monitor',monitor),('launch',launch),('exit',end)):flags(row,label)
exact(runrow,{'schema','pid','started_unix','config_sha256','worker_id'},'RUN');exact(work,{'schema','pid','completed_unix','config_sha256','result','flags'},'WORK')
if dispatch['schema']!='olmo-granite-route-evaluation-dispatch/v1' or monitor['schema']!='olmo-granite-route-evaluation-monitor-launch/v1' or runrow['schema']!='olmo-granite-route-evaluation-run/v1' or work['schema']!='olmo-granite-route-evaluation-work-complete/v1' or work['flags']!=FLAGS or dispatch['output']!=str(run) or monitor['output']!=str(run) or not dispatch['config_sha256']==monitor['config_sha256']==launch['config_sha256']==runrow['config_sha256']==work['config_sha256']==config_sha or not dispatch['monitor_pid']==monitor['monitor_pid']==launch['monitor_pid'] or not launch['pid']==end['pid']==runrow['pid']==work['pid'] or launch['timeout_seconds']!=1800 or launch['cublas_workspace_config']!=':4096:8' or end['returncode']!=0 or end['timed_out'] is not False or end['signals_received']!=[] or end['signals_sent']!=[] or end['child_reaped'] is not True or work['result']!=bind(run/'result.json'):raise RuntimeError('lifecycle changed')
if launch['started_unix']>runrow['started_unix'] or runrow['started_unix']>work['completed_unix'] or work['completed_unix']>end['finished_unix']:raise RuntimeError('chronology changed')
for name in ('FAILED.json','primary-error.json','cleanup-error.json','cleanup-error-state.json'):
 if (run/name).exists():raise RuntimeError('failure marker present')
result_keys={'schema','config_sha256','native_references','native_references_frozen','tensor_inventory','checkpoint_identities','seeded_untrained_before','seeded_untrained_after','seeded_untrained_frozen','evaluations','resources','model_before','model_after','cleanup','strict_zero','evaluation_rows','training_performed','dev_evaluation_performed',*FLAGS}
exact(result,result_keys,'result');flags(result,'result')
if result['schema']!='olmo-granite-route-evaluation-result/v1' or result['config_sha256']!=config_sha or result['strict_zero'] is not True or result['evaluation_rows']!=128 or result['training_performed'] is not False or result['dev_evaluation_performed'] is not True or result['seeded_untrained_frozen'] is not True or set(result.get('evaluations',{}))!={'initialized_start','endpoint'}:raise RuntimeError('result changed')
bound={'native_references':'native/references.json','native_references_frozen':'native/NATIVE-REFERENCES-FROZEN.json','tensor_inventory':'tensor-inventory.json','checkpoint_identities':'checkpoint-identities.json','seeded_untrained_before':'evaluation/seeded-untrained-before.json','seeded_untrained_after':'evaluation/seeded-untrained-after.json','resources':'resources.jsonl','model_before':'model-before.json','model_after':'model-after.json','cleanup':'cleanup.json'}
for key,name in bound.items():check(result[key],run/name)
data=read(pathlib.Path(config['data']['path']));dev=data['validation_cases'];ids=[r['id'] for r in dev];indexed={r['id']:r for r in dev}
if len(dev)!=64 or len(set(ids))!=64 or data.get('validation_order_sha256')!=canonical(ids) or [r.get('prefix_bucket') for r in dev].count('approximately-256')!=32 or [r.get('prefix_bucket') for r in dev].count('approximately-512')!=32:raise RuntimeError('DEV cohort changed')
source_manifest=read(pathlib.Path(config['source_manifest']['path']));source_by={r['case_id']:r for r in source_manifest['records']};wrong=read(pathlib.Path(config['wrong_source_plan']['path']));permutation=wrong['permutation'];donor={r['case_id']:r['donor_id'] for r in permutation}
if wrong.get('schema')!='olmo-granite-route-wrong-source-plan/v1' or wrong.get('data_sha256')!=config['data']['sha256'] or wrong.get('algorithm')!='cyclic-next-within-bucket-in-frozen-validation-order' or wrong.get('same_donor_at_both_endpoints') is not True or [r['case_id'] for r in permutation]!=ids or len(set(donor.values()))!=64:raise RuntimeError('wrong-source plan changed')
expected_donor={}
for bucket in ('approximately-256','approximately-512'):
 bucket_ids=[r['id'] for r in dev if r['prefix_bucket']==bucket]
 expected_donor.update({cid:bucket_ids[(i+1)%len(bucket_ids)] for i,cid in enumerate(bucket_ids)})
for row in permutation:
 case=indexed[row['case_id']];other=indexed.get(row['donor_id'])
 if other is None or row['donor_id']!=expected_donor[row['case_id']] or row['donor_id']==row['case_id'] or row['prefix_bucket']!=case['prefix_bucket'] or other['prefix_bucket']!=case['prefix_bucket'] or row['case_article_sha256']!=case['article_sha256'] or row['donor_article_sha256']!=other['article_sha256'] or row['case_article_sha256']==row['donor_article_sha256'] or row['correct_source_prefix_tokens']!=source_by[row['case_id']]['shape'][1] or row['donor_source_prefix_tokens']!=source_by[row['donor_id']]['shape'][1]:raise RuntimeError('wrong-source permutation semantics changed')
capture=read(pathlib.Path(config['capture_result']['path']));capture_accept=read(pathlib.Path(config['capture_acceptance']['path']));capture_physical=read(pathlib.Path(config['capture_physical_closure']['path']))
training=read(pathlib.Path(config['training_result']['path']));training_accept=read(pathlib.Path(config['training_acceptance']['path']));training_physical=read(pathlib.Path(config['training_physical_closure']['path']))
fit=read(pathlib.Path(config['fit_result']['path']));fit_accept=read(pathlib.Path(config['fit_acceptance']['path']));fit_physical=read(pathlib.Path(config['fit_physical_closure']['path']))
for label,value in (('capture result',capture),('capture acceptance',capture_accept),('capture physical',capture_physical),('training result',training),('training acceptance',training_accept),('training physical',training_physical),('fit result',fit),('fit acceptance',fit_accept),('fit physical',fit_physical)):flags(value,label)
if capture.get('combined_manifest',{}).get('sha256')!=config['source_manifest']['sha256'] or capture_accept.get('schema')!='olmo-granite-route-source-capture-independent-acceptance/v1' or capture_accept.get('verdict')!='ACCEPT_VALID_SOURCE_CAPTURE_PHASE' or capture_accept.get('approved') is not True or capture_accept.get('config_sha256')!=capture.get('config_sha256') or capture_accept.get('result',{}).get('sha256')!=config['capture_result']['sha256'] or capture_accept.get('physical_closure',{}).get('sha256')!=config['capture_physical_closure']['sha256'] or capture_physical.get('schema')!='olmo-granite-route-source-capture-physical-closure/v1' or capture_physical.get('verdict')!='PASS_SOURCE_CAPTURE_PHYSICAL_CLOSURE' or capture_physical.get('result',{}).get('sha256')!=config['capture_result']['sha256'] or capture_physical.get('config',{}).get('sha256')!=capture.get('config_sha256'):raise RuntimeError('capture acceptance changed')
if training_accept.get('schema')!='olmo-granite-route-training-independent-acceptance/v1' or training_accept.get('verdict')!='ACCEPT_VALID_ROUTE_TRAINING_PHASE' or training_accept.get('approved') is not True or training_accept.get('config_sha256')!=training.get('config_sha256') or training_accept.get('result',{}).get('sha256')!=config['training_result']['sha256'] or training_accept.get('physical_closure',{}).get('sha256')!=config['training_physical_closure']['sha256'] or training_physical.get('schema')!='olmo-granite-route-training-physical-closure/v1' or training_physical.get('verdict')!='PASS_ROUTE_TRAINING_PHYSICAL_CLOSURE' or training_physical.get('result',{}).get('sha256')!=config['training_result']['sha256'] or training_physical.get('config',{}).get('sha256')!=training.get('config_sha256'):raise RuntimeError('training acceptance changed')
if fit_accept.get('schema')!='olmo-granite-adapter-fit-independent-acceptance/v1' or fit_accept.get('verdict')!='ACCEPT_VALID_BOUNDED_TRAIN_FIT' or fit_accept.get('approved') is not True or fit_accept.get('classification')!='FIT_IMPROVED' or fit_accept.get('result',{}).get('sha256')!=config['fit_result']['sha256'] or fit_accept.get('physical_closure',{}).get('sha256')!=config['fit_physical_closure']['sha256'] or fit_physical.get('schema')!='olmo-granite-adapter-fit-physical-closure/v1' or fit_physical.get('verdict')!='PASS_ADAPTER_FIT_PHYSICAL_CLOSURE' or fit_physical.get('result',{}).get('sha256')!=config['fit_result']['sha256'] or fit_physical.get('config',{}).get('sha256')!=fit.get('config_sha256'):raise RuntimeError('fit acceptance changed')
refs=read(run/'native/references.json');flags(refs,'native manifest');exact(refs,{'schema','records','files','bytes',*FLAGS},'native manifest')
if refs['schema']!='olmo-granite-route-native-reference-manifest/v1' or refs['files']!=64 or [r.get('case_id') for r in refs['records']]!=ids or refs['bytes']!=sum(r['file']['bytes'] for r in refs['records']):raise RuntimeError('native manifest changed')
native_width=None
for native_index,row in enumerate(refs['records']):
 case=indexed[row['case_id']];target=case['render_checks']['granite'];proof=row.get('execution_proof');trace=row.get('trace')
 if set(row)!={'case_id','file','target_ids_sha256','trace','execution_proof','shape','dtype'} or row['file']['path']!=str(run/f'native/{native_index:02d}.pt') or row['target_ids_sha256']!=target['target_ids']['sha256'] or row['dtype']!='torch.float32' or row['shape']!=[1,64,49159] or (native_width is not None and row['shape'][2]!=native_width) or not isinstance(trace,list) or len(trace)!=1 or not isinstance(proof,dict):raise RuntimeError('native reference row changed')
 native_width=row['shape'][2]
 event=trace[0]
 consumed=proof.get('consumed_input_ids');targets=proof.get('target_ids');prefix_count=target['prefix_ids']['count']
 if not isinstance(consumed,list) or not isinstance(targets,list) or len(consumed)!=prefix_count+64 or len(targets)!=64 or consumed[prefix_count+1:]!=targets[:-1] or canonical(consumed[:prefix_count])!=target['prefix_ids']['sha256'] or canonical(consumed[prefix_count:]+[targets[-1]])!=target['continuation_ids']['sha256'] or proof.get('input_ids_sha256')!=canonical([consumed]) or event.get('input_ids_sha256')!=proof.get('input_ids_sha256') or proof.get('target_ids_sha256')!=canonical([targets]) or canonical(targets)!=target['target_ids']['sha256']:raise RuntimeError('native reference digest changed')
 if event.get('model_id')!='granite' or event.get('model_artifacts_sha256')!='696ec44a0e05f3f599c9157a9daa70e5d08fa2a5723a5bf69e08020f9b121e0a' or event.get('process_id')!=launch['pid'] or event.get('purpose')!='frozen_native_full' or event.get('cache_present') is not False or event.get('used_native_prefix') is not True or proof.get('execution_kind')!='native_full':raise RuntimeError('native reference trace changed')
freeze=read(run/'native/NATIVE-REFERENCES-FROZEN.json');flags(freeze,'native freeze')
if freeze!={'schema':'olmo-granite-route-native-references-frozen/v1','manifest':bind(run/'native/references.json'),'cases':64,'bytes':refs['bytes'],'candidate_evaluation_observed':False,**FLAGS}:raise RuntimeError('native freeze changed')
inventory=read(run/'tensor-inventory.json');flags(inventory,'tensor inventory')
if inventory.get('schema')!='olmo-granite-route-evaluation-tensor-inventory/v1' or inventory.get('files')!=64 or inventory.get('bytes')!=refs['bytes'] or inventory.get('records')!=[{'case_id':r['case_id'],'file':r['file']} for r in refs['records']]:raise RuntimeError('tensor inventory changed')
score_arms={'native_cached','mapped_correct_source','physical_source_zero','within_bucket_wrong_source','seeded_untrained'}
for label in ('initialized_start','endpoint'):
 evidence=result['evaluations'][label];path=run/f'evaluation/{label}-measurements.jsonl';rows=lines(path);flags(evidence,label+' evidence')
 if set(evidence)!={'label','rows','measurements','adapter_before','adapter_after','adapter_frozen','evaluation_seconds','case_ids',*FLAGS} or evidence['label']!=label or evidence['rows']!=64 or evidence['measurements']!=bind(path) or evidence['case_ids']!=ids or evidence['adapter_frozen'] is not True or not finite(evidence['evaluation_seconds']) or evidence['evaluation_seconds']<=0 or [r.get('case_id') for r in rows]!=ids:raise RuntimeError(label+' evaluation changed')
 before=read(run/f'evaluation/{label}-adapter-before.json');after=read(run/f'evaluation/{label}-adapter-after.json');manifest(before,label+' before');manifest(after,label+' after')
 if before!=after or evidence['adapter_before']!=bind(run/f'evaluation/{label}-adapter-before.json') or evidence['adapter_after']!=bind(run/f'evaluation/{label}-adapter-after.json'):raise RuntimeError(label+' adapter changed')
 for row in rows:
  flags(row,'measurement');case=indexed[row['case_id']]
  if set(row)!={'case_id','article_sha256','bucket','parity','arms',*FLAGS} or row['article_sha256']!=case['article_sha256'] or row['bucket']!=case['prefix_bucket'] or set(row['arms'])!=score_arms:raise RuntimeError('measurement row changed')
  parity=row['parity']
  if set(parity)!={'passed','kl','nll_delta','argmax_matches'} or parity.get('passed') is not True or any(isinstance(parity.get(k),bool) or not finite(parity.get(k)) for k in ('kl','nll_delta')) or abs(parity['kl'])>config['parity']['kl_maximum'] or abs(parity['nll_delta'])>config['parity']['nll_delta_maximum'] or type(parity.get('argmax_matches')) is not int or parity['argmax_matches']!=64:raise RuntimeError('native parity changed')
  for arm_name,arm in row['arms'].items():
   if set(arm)!={'kl','nll_delta','evidence'} or not finite(arm['kl']) or not finite(arm['nll_delta']) or arm['kl']< -1e-5:raise RuntimeError('arm score changed')
   ev=arm['evidence'];proof=ev.get('suffix_proof');trace=ev.get('suffix_trace')
   target_check=case['render_checks']['granite'];consumed=proof.get('consumed_input_ids') if isinstance(proof,dict) else None;targets=proof.get('target_ids') if isinstance(proof,dict) else None
   if not isinstance(proof,dict) or not isinstance(consumed,list) or not isinstance(targets,list) or len(consumed)!=64 or len(targets)!=64 or consumed[1:]!=targets[:-1] or canonical(consumed+[targets[-1]])!=target_check['continuation_ids']['sha256'] or proof.get('input_ids_sha256')!=canonical([consumed]) or proof.get('target_ids_sha256')!=canonical([targets]) or canonical(targets)!=target_check['target_ids']['sha256'] or proof.get('execution_kind')!='cached_suffix' or proof.get('scored_tokens')!=64 or not isinstance(trace,list) or len(trace)!=1 or trace[0].get('input_ids_sha256')!=proof.get('input_ids_sha256') or trace[0].get('process_id')!=launch['pid'] or trace[0].get('cache_present') is not True or trace[0].get('prefix_tokens_forwarded')!=0:raise RuntimeError('cached suffix proof changed')
   if trace[0].get('model_id')!='granite' or trace[0].get('model_artifacts_sha256')!='696ec44a0e05f3f599c9157a9daa70e5d08fa2a5723a5bf69e08020f9b121e0a' or trace[0].get('purpose')!=arm_name:raise RuntimeError('cached suffix trace changed')
   if arm_name=='native_cached':
    prefix=ev.get('prefix_proof');prefix_trace=ev.get('prefix_trace');reference=next(x for x in refs['records'] if x['case_id']==row['case_id'])
    prefix_check=case['render_checks']['granite']['prefix_ids'];prefix_consumed=prefix.get('consumed_input_ids')
    if ev.get('frozen_native_reference')!=reference['file'] or set(prefix)!={'input_tokens','consumed_input_ids','input_ids_sha256','resulting_cache_tokens'} or not isinstance(prefix_consumed,list) or prefix.get('input_tokens')!=prefix_check['count'] or prefix.get('resulting_cache_tokens')!=prefix_check['count'] or canonical(prefix_consumed)!=prefix_check['sha256'] or prefix.get('input_ids_sha256')!=canonical([prefix_consumed]) or not isinstance(prefix_trace,list) or len(prefix_trace)!=1 or prefix_trace[0].get('process_id')!=launch['pid'] or prefix_trace[0].get('model_id')!='granite' or prefix_trace[0].get('purpose')!='native_prefix' or prefix_trace[0].get('cache_present') is not False or prefix_trace[0].get('used_native_prefix') is not True or prefix_trace[0].get('generated_native_prefix') is not True or prefix_trace[0].get('input_ids_sha256')!=prefix.get('input_ids_sha256'):raise RuntimeError('native cached proof changed')
   if arm_name=='mapped_correct_source' and (ev.get('source_case_id')!=row['case_id'] or ev.get('control_proof',{}).get('control')!='correct_source'):raise RuntimeError('correct-source proof changed')
   if arm_name=='mapped_correct_source' and (ev['control_proof'].get('source_case_id')!=row['case_id'] or ev['control_proof'].get('recipient_case_id')!=row['case_id']):raise RuntimeError('correct-source identity changed')
   if arm_name=='physical_source_zero':
    zero=ev.get('control_proof',{})
    if ev.get('source_case_id')!=row['case_id'] or zero.get('control')!='physical_pre_adapter_source_zero' or zero.get('source_case_id')!=row['case_id'] or zero.get('recipient_case_id')!=row['case_id'] or zero.get('method')!='zeros_like_float32' or zero.get('shape')!=source_by[row['case_id']]['shape'] or zero.get('nonzero_values')!=0 or zero.get('dtype')!='float32' or zero.get('applied_before_adapter') is not True or zero.get('input_mutated') is not False:raise RuntimeError('zero proof changed')
   if arm_name=='within_bucket_wrong_source':
    resample=ev.get('control_proof',{});source=source_by[donor[row['case_id']]];correct=source_by[row['case_id']]
    method='identity_clone' if source['shape'][1]==correct['shape'][1] else 'linear_interpolate_align_corners_false'
    if ev.get('source_case_id')!=donor[row['case_id']] or resample.get('control')!='mismatched_shuffled_source' or resample.get('source_case_id')!=donor[row['case_id']] or resample.get('recipient_case_id')!=row['case_id'] or resample.get('wrong_source_case_id')!=donor[row['case_id']] or resample.get('alignment_geometry_case_id')!=row['case_id'] or resample.get('source_shape')!=source['shape'] or resample.get('result_shape')!=[source['shape'][0],correct['shape'][1],source['shape'][2]] or resample.get('source_tokens')!=source['shape'][1] or resample.get('target_source_tokens')!=correct['shape'][1] or resample.get('dtype')!='float32' or resample.get('method')!=method or resample.get('align_corners')!=(False if method.startswith('linear_') else None) or resample.get('input_mutated') is not False:raise RuntimeError('wrong-source proof changed')
   if arm_name=='seeded_untrained' and (ev.get('source_case_id')!=row['case_id'] or ev.get('control_proof',{}).get('control')!='correct_source' or ev.get('control_proof',{}).get('source_case_id')!=row['case_id'] or ev.get('control_proof',{}).get('recipient_case_id')!=row['case_id']):raise RuntimeError('seeded proof changed')
checkpoint=read(run/'checkpoint-identities.json');flags(checkpoint,'checkpoint identities')
if checkpoint.get('schema')!='olmo-granite-route-evaluation-checkpoint-identities/v1' or checkpoint.get('before')!=checkpoint.get('after') or checkpoint.get('unchanged') is not True or set(checkpoint.get('before',{}))!={'initialized_checkpoint','endpoint_checkpoint','seeded_untrained_checkpoint'}:raise RuntimeError('checkpoint identities changed')
for name,value in checkpoint['before'].items():
 if value['path']!=config[name]['path'] or value['bytes']!=config[name]['bytes']:raise RuntimeError('checkpoint binding changed')
checkpoint_metadata={'initialized_start':read(pathlib.Path(config['initialized_checkpoint_metadata']['path'])),'endpoint':read(pathlib.Path(config['endpoint_checkpoint_metadata']['path'])),'seeded_untrained':read(pathlib.Path(config['seeded_untrained_metadata']['path']))}
for label in ('initialized_start','endpoint'):
 before=read(run/f'evaluation/{label}-adapter-before.json');after=read(run/f'evaluation/{label}-adapter-after.json')
 if before!=after or before!=checkpoint_metadata[label].get('adapter_manifest'):raise RuntimeError(label+' accepted adapter manifest changed')
untrained_before=read(run/'evaluation/seeded-untrained-before.json');untrained_after=read(run/'evaluation/seeded-untrained-after.json');accepted_untrained=checkpoint_metadata['seeded_untrained'].get('adapter_manifest')
if untrained_before!=untrained_after or manifest_content(untrained_before,'untrained before','cuda')!=manifest_content(accepted_untrained,'accepted untrained','cpu'):raise RuntimeError('seeded control changed')
model_before=read(run/'model-before.json');model_after=read(run/'model-after.json');manifest(model_before,'model before');manifest(model_after,'model after')
check(training['model_before'],pathlib.Path(training['model_before']['path']));accepted_model=read(pathlib.Path(training['model_before']['path']))
if model_before!=model_after or model_before!=accepted_model:raise RuntimeError('model changed')
cleanup=read(run/'cleanup.json')
if cleanup!={'allocated_bytes':0,'reserved_bytes':0,'strict_zero':True}:raise RuntimeError('cleanup changed')
controls=read(run/'runtime-controls.json');flags(controls,'runtime controls')
exact(controls,{'schema','seed','deterministic_algorithms','cuda_visible_devices','cublas_workspace_config','matmul_allow_tf32','cudnn_allow_tf32',*FLAGS},'runtime controls')
if controls['schema']!='olmo-granite-route-evaluation-runtime-controls/v1' or controls['seed']!=2026100222 or controls['cuda_visible_devices']!=CUDA['gpu_uuid'] or controls['cublas_workspace_config']!=':4096:8' or controls['deterministic_algorithms'] is not True or controls['matmul_allow_tf32'] is not False or controls['cudnn_allow_tf32'] is not False:raise RuntimeError('runtime controls changed')
admission=read(run/'admission.json')
if admission.get('schema')!='olmo-granite-route-evaluation-admission/v1' or admission.get('gpu',{}).get('uuid')!=CUDA['gpu_uuid'] or admission.get('gpu',{}).get('free_bytes',0)<CUDA['minimum_free_bytes'] or admission.get('host_memory',{}).get('available_bytes',0)<CUDA['minimum_host_available_bytes'] or admission.get('host_memory',{}).get('process_rss_bytes',CUDA['process_rss_ceiling_bytes']+1)>CUDA['process_rss_ceiling_bytes'] or admission.get('free_disk_bytes',0)<CUDA['disk_reserve_bytes']:raise RuntimeError('admission changed')
admission_processes=admission.get('processes',[])
if not isinstance(admission_processes,list) or any(not isinstance(item,dict) or set(item)!={'pid','used_bytes'} or type(item['pid']) is not int or type(item['used_bytes']) is not int or item['used_bytes']<0 for item in admission_processes):raise RuntimeError('admission process row changed')
admission_owners={item['pid'] for item in admission_processes}
if CUDA['protected_pid'] not in admission_owners or not admission_owners.issubset({CUDA['protected_pid'],launch['pid']}) or admission.get('own_bytes')!=sum(item['used_bytes'] for item in admission_processes if item['pid']==launch['pid']) or admission.get('own_bytes',CUDA['process_ceiling_bytes']+1)>CUDA['process_ceiling_bytes']:raise RuntimeError('admission owners changed')
resources=lines(run/'resources.jsonl');stages=['target-model-loaded',*[f'native-reference-{i}' for i in range(1,65)],'native-references-frozen','candidate-initialized_start-loaded',*[f'case-initialized_start-{i}' for i in range(1,65)],'candidate-initialized_start-complete','candidate-endpoint-loaded',*[f'case-endpoint-{i}' for i in range(1,65)],'candidate-endpoint-complete','completed']
if [r.get('stage') for r in resources]!=stages:raise RuntimeError('resource stages changed')
for row in resources:
 exact(row,{'stage','gpu','host_memory','processes','own_bytes','free_disk_bytes','unix','allocated_bytes','reserved_bytes','peak_allocated_bytes','peak_reserved_bytes'},'resource row')
 processes=row['processes']
 if not isinstance(processes,list) or any(not isinstance(item,dict) or set(item)!={'pid','used_bytes'} or type(item['pid']) is not int or type(item['used_bytes']) is not int or item['used_bytes']<0 for item in processes):raise RuntimeError('resource process row changed')
 if {item['pid'] for item in processes}!={CUDA['protected_pid'],launch['pid']} or row['own_bytes']!=sum(item['used_bytes'] for item in processes if item['pid']==launch['pid']):raise RuntimeError('resource owner isolation changed')
 if row.get('gpu',{}).get('uuid')!=CUDA['gpu_uuid'] or row['own_bytes']>CUDA['process_ceiling_bytes'] or row.get('host_memory',{}).get('available_bytes',0)<CUDA['minimum_host_available_bytes'] or row.get('host_memory',{}).get('process_rss_bytes',CUDA['process_rss_ceiling_bytes']+1)>CUDA['process_rss_ceiling_bytes'] or row.get('free_disk_bytes',0)<CUDA['disk_reserve_bytes'] or any(row.get(k,CUDA['allocator_limit_bytes']+1)>CUDA['allocator_limit_bytes'] for k in ('allocated_bytes','reserved_bytes','peak_allocated_bytes','peak_reserved_bytes')):raise RuntimeError('resource evidence changed')
pids={launch['pid'],launch['monitor_pid']}
if any(pathlib.Path('/proc',str(pid)).exists() for pid in pids):raise RuntimeError('task still alive')
with pathlib.Path(config['lock']['path']).open('r') as lock:
 identity=os.fstat(lock.fileno())
 if (identity.st_dev,identity.st_ino)!=(config['lock']['device'],config['lock']['inode']):raise RuntimeError('lock changed')
 fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB);fcntl.flock(lock.fileno(),fcntl.LOCK_UN)
raw=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,used_gpu_memory','--format=csv,noheader,nounits'],text=True,timeout=15);owners={int(p[1].strip()) for line in raw.splitlines() if line.strip() for p in [line.split(',')] if p[0].strip()==CUDA['gpu_uuid']}
if owners!={CUDA['protected_pid']}:raise RuntimeError('GPU owner closure changed')
metadata={};metadata_bindings={}
for path in sorted(parent.rglob('*')):
 if path.is_symlink():raise RuntimeError('symlink in output')
 if path.is_file() and path.suffix!='.pt':
  name=str(path.relative_to(parent));raw=path.read_bytes();metadata[name]=raw.decode('utf8');metadata_bindings[name]={'path':str(path),'bytes':len(raw),'sha256':hashlib.sha256(raw).hexdigest()}
expected={'dispatch.json','monitor-launch.json','monitor.log','launch.json','run.log','exit.json','run-v1/RUN.json','run-v1/admission.json','run-v1/runtime-controls.json','run-v1/resources.jsonl','run-v1/model-before.json','run-v1/model-after.json','run-v1/cleanup.json','run-v1/result.json','run-v1/WORK-COMPLETE.json','run-v1/checkpoint-identities.json','run-v1/tensor-inventory.json','run-v1/native/references.json','run-v1/native/NATIVE-REFERENCES-FROZEN.json','run-v1/evaluation/seeded-untrained-before.json','run-v1/evaluation/seeded-untrained-after.json',*[f'run-v1/evaluation/{label}-{name}.json' for label in ('initialized_start','endpoint') for name in ('adapter-before','adapter-after')],*[f'run-v1/evaluation/{label}-measurements.jsonl' for label in ('initialized_start','endpoint')]}
if set(metadata)!=expected or sum(v['bytes'] for v in metadata_bindings.values())>256*1024*1024:raise RuntimeError('metadata inventory changed')
print(json.dumps({'phase':'prehash-metadata-validated'}),file=sys.stderr,flush=True)
source_stats=[]
for cid in ids:
 observed=stat(pathlib.Path(source_by[cid]['file']['path']))
 if observed!=source_by[cid]['stat_identity']:raise RuntimeError('DEV source stat changed')
 source_stats.append(observed)
checkpoint_stats=[]
for name in ('initialized_checkpoint','endpoint_checkpoint','seeded_untrained_checkpoint'):
 observed=stat(pathlib.Path(config[name]['path']))
 if observed!=checkpoint['before'][name]:raise RuntimeError('checkpoint stat changed')
 checkpoint_stats.append(observed)
native_bindings=[]
for row in refs['records']:
 observed=bind(pathlib.Path(row['file']['path']))
 if observed!=row['file']:raise RuntimeError('native tensor changed')
 native_bindings.append(observed)
if sum(x['bytes'] for x in native_bindings)!=refs['bytes'] or refs['bytes']>config['tensor_budget']['native_reference_bytes_maximum']:raise RuntimeError('native tensor bytes changed')
print(json.dumps({'phase':'native-reference-hashes-complete','files':64}),file=sys.stderr,flush=True)
receipt={'schema':'olmo-granite-route-evaluation-physical-closure/v1','verdict':'PASS_ROUTE_EVALUATION_PHYSICAL_CLOSURE','unix':time.time(),'config':bind(config_path),'result':bind(run/'result.json'),'work':bind(run/'WORK-COMPLETE.json'),'exit':bind(parent/'exit.json'),'installed':installed,'prehash_metadata_validated':True,'source_files_statted':64,'source_stat_identities':source_stats,'historical_source_files_rehashed':0,'checkpoint_files_statted':3,'checkpoint_stat_identities':checkpoint_stats,'historical_checkpoint_files_rehashed':0,'new_native_reference_files_rehashed':64,'new_native_reference_bytes_rehashed':refs['bytes'],'native_reference_bindings':native_bindings,'task_pids_absent':sorted(pids),'original_lock_released':True,'protected_pid_present':CUDA['protected_pid'],'strict_zero_cleanup':True,'contains_tensors':False,'files':metadata_bindings,**FLAGS}
signal.alarm(0);print(json.dumps({'files':metadata,'closure':receipt},sort_keys=True))
'''


def main() -> None:
    destination = ROOT / "retrieved-evaluation-v1"
    receipt_path = ROOT / "evaluation-physical-closure-v1.json"
    error_path = ROOT / "evaluation-collector-error-v2.json"
    if destination.exists() or receipt_path.exists() or error_path.exists():
        raise FileExistsError("evaluation collection output already exists")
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
                    "schema": "olmo-granite-route-evaluation-collector-error/v2",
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
    if set(payload.get("files", {})) != set(payload.get("closure", {}).get("files", {})):
        raise ValueError("metadata transport inventory changed")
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
