"""Metadata-only collection and physical closure of 128 new evaluation tensors."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import operate  # pyright: ignore[reportMissingImports]  # noqa: E402

ROOT = HERE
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


REMOTE_CHECK = r"""
import fcntl,hashlib,json,math,os,pathlib,signal,subprocess,sys,time
root=pathlib.Path(sys.argv[1]);installed=json.loads(sys.argv[2]);code=root/'code-v1';parent=root/'attempt-v1';run=parent/'run-v1';config_path=code/'protocol-gh200-v1.json'
FLAGS={'quality_certified':False,'qualification_allowed':False,'route_qualified':False,'promotion_allowed':False,'winner_selected':False}
def deadline(_s,_f):raise TimeoutError('generalization physical closure exceeded 600 seconds')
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
 value=json.loads(path.read_text())
 if not isinstance(value,dict):raise RuntimeError('metadata object changed')
 return value
def lines(path):return [json.loads(x) for x in path.read_text().splitlines() if x]
def flags(value,label):
 if any(value.get(k) is not v for k,v in FLAGS.items()):raise RuntimeError(label+' flags changed')
def resource(row,config,run_pid):
 expected={'stage','gpu','host_memory','processes','own_bytes','free_disk_bytes','unix','allocated_bytes','reserved_bytes','peak_allocated_bytes','peak_reserved_bytes'}
 if set(row)!=expected or not isinstance(row['stage'],str) or not row['stage'] or type(row['unix']) not in (int,float) or not math.isfinite(row['unix']):raise RuntimeError('resource record shape changed')
 gpu=row['gpu'];host=row['host_memory'];processes=row['processes']
 if not isinstance(gpu,dict) or set(gpu)!={'uuid','free_bytes','total_bytes'} or gpu['uuid']!=config['cuda']['gpu_uuid']:raise RuntimeError('resource GPU shape changed')
 if not isinstance(host,dict) or set(host)!={'available_bytes','process_rss_bytes'}:raise RuntimeError('resource host shape changed')
 if not isinstance(processes,list) or any(not isinstance(x,dict) or set(x)!={'pid','used_bytes'} for x in processes):raise RuntimeError('resource process shape changed')
 integers=[gpu['free_bytes'],gpu['total_bytes'],host['available_bytes'],host['process_rss_bytes'],row['own_bytes'],row['free_disk_bytes'],row['allocated_bytes'],row['reserved_bytes'],row['peak_allocated_bytes'],row['peak_reserved_bytes']]+[v for x in processes for v in (x['pid'],x['used_bytes'])]
 if any(type(x) is not int or x<0 for x in integers):raise RuntimeError('resource numeric field changed')
 pids=[x['pid'] for x in processes]
 if row['stage'] in {'source-clean','completed'}:
  empty_owner=not pids and row['own_bytes']==0
  retained_context=bool(pids) and set(pids)=={run_pid} and len(pids)==len(set(pids)) and row['own_bytes']==sum(x['used_bytes'] for x in processes)
  if not (empty_owner or retained_context) or row['allocated_bytes']!=0 or row['reserved_bytes']!=0:raise RuntimeError('cleanup-stage ownership evidence changed')
 elif not pids or set(pids)!={run_pid} or len(pids)!=len(set(pids)) or row['own_bytes']!=sum(x['used_bytes'] for x in processes):raise RuntimeError('resource ownership evidence changed')
 if row['own_bytes']>config['cuda']['process_ceiling_bytes'] or host['available_bytes']<config['cuda']['minimum_host_available_bytes'] or host['process_rss_bytes']>config['cuda']['process_rss_ceiling_bytes'] or max(row[k] for k in ('allocated_bytes','reserved_bytes','peak_allocated_bytes','peak_reserved_bytes'))>config['cuda']['allocator_limit_bytes'] or row['free_disk_bytes']<config['cuda']['disk_reserve_bytes']:raise RuntimeError('resource ceiling changed')
def admission(value,config):
 expected={'schema','gpu','host_memory','processes','own_bytes','free_disk_bytes','unix'}
 if not isinstance(value,dict) or set(value)!=expected or value['schema']!='qwen-granite-generalization-admission/v1' or type(value['unix']) not in (int,float) or not math.isfinite(value['unix']):raise RuntimeError('admission shape changed')
 gpu=value['gpu'];host=value['host_memory'];processes=value['processes']
 if not isinstance(gpu,dict) or set(gpu)!={'uuid','free_bytes','total_bytes'} or gpu['uuid']!=config['cuda']['gpu_uuid']:raise RuntimeError('admission GPU changed')
 if not isinstance(host,dict) or set(host)!={'available_bytes','process_rss_bytes'}:raise RuntimeError('admission host changed')
 if processes!=[] or type(value['own_bytes']) is not int or value['own_bytes']!=0:raise RuntimeError('admission ownership changed')
 integers=[gpu['free_bytes'],gpu['total_bytes'],host['available_bytes'],host['process_rss_bytes'],value['free_disk_bytes']]
 if any(type(x) is not int or x<0 for x in integers):raise RuntimeError('admission numeric field changed')
 if gpu['free_bytes']<config['cuda']['minimum_free_bytes'] or host['available_bytes']<config['cuda']['minimum_host_available_bytes'] or host['process_rss_bytes']>config['cuda']['process_rss_ceiling_bytes'] or value['free_disk_bytes']<config['cuda']['disk_reserve_bytes']+config['tensor_budget']['serialized_bytes_maximum']:raise RuntimeError('admission capacity changed')
for name,want in installed.items():
 path=code/name
 if path.is_symlink() or not path.is_file() or sha(path)!=want:raise RuntimeError('installed file changed: '+name)
config=read(config_path);config_sha=sha(config_path)
if config.get('schema')!='qwen-granite-generalization-config/v1' or config.get('seed')!=2026100222 or config.get('timeout_seconds')!=1800 or config.get('inner_timeout_seconds')!=1680 or config.get('flags')!=FLAGS:raise RuntimeError('config changed')
dispatch=read(parent/'dispatch.json');monitor=read(parent/'monitor-launch.json');launch=read(parent/'launch.json');end=read(parent/'exit.json');runrow=read(run/'RUN.json');work=read(run/'WORK-COMPLETE.json');result=read(run/'result.json')
for value in (dispatch,monitor,launch,end):flags(value,'lifecycle')
if dispatch.get('schema')!='qwen-granite-generalization-dispatch/v1' or monitor.get('schema')!='qwen-granite-generalization-monitor-launch/v1' or runrow.get('schema')!='qwen-granite-generalization-run/v1' or work.get('schema')!='qwen-granite-generalization-work-complete/v1':raise RuntimeError('lifecycle schema changed')
if not dispatch['config_sha256']==monitor['config_sha256']==launch['config_sha256']==end['config_sha256']==runrow['config_sha256']==work['config_sha256']==config_sha:raise RuntimeError('lifecycle config changed')
if launch['pid']!=end['pid'] or launch['monitor_pid']!=end['monitor_pid'] or dispatch['monitor_pid']!=launch['monitor_pid'] or end['returncode']!=0 or end['timed_out'] is not False or end['signals_received']!=[] or end['signals_sent']!=[] or end['child_reaped'] is not True:raise RuntimeError('lifecycle result changed')
if launch['started_unix']>runrow['started_unix'] or runrow['started_unix']>work['completed_unix'] or work['completed_unix']>end['finished_unix']:raise RuntimeError('chronology changed')
admission(read(run/'admission.json'),config)
controls=read(run/'runtime-controls.json');flags(controls,'runtime controls')
if set(controls)!={'schema','seed','cuda_visible_devices','cublas_workspace_config','deterministic_algorithms','matmul_allow_tf32','cudnn_allow_tf32','external_owner_baseline',*FLAGS} or controls.get('schema')!='qwen-granite-generalization-runtime-controls/v1' or controls.get('seed')!=2026100222 or controls.get('cuda_visible_devices')!=config['cuda']['gpu_uuid'] or controls.get('cublas_workspace_config')!=':4096:8' or controls.get('deterministic_algorithms') is not True or controls.get('matmul_allow_tf32') is not False or controls.get('cudnn_allow_tf32') is not False or controls.get('external_owner_baseline')!=[]:raise RuntimeError('runtime controls changed')
for name in ('FAILED.json','primary-error.json','cleanup-error.json','cleanup-error-state.json'):
 if (run/name).exists():raise RuntimeError('failure marker present')
flags(result,'result')
if result.get('schema')!='qwen-granite-generalization-result/v1' or result.get('config_sha256')!=config_sha or result.get('evaluation_rows')!=128 or result.get('training_performed') is not False or result.get('dev_evaluation_performed') is not True or result.get('strict_zero') is not True or set(result.get('evaluations',{}))!={'initialized_start','fit_endpoint'}:raise RuntimeError('result changed')
data=read(pathlib.Path(config['data']['path']));dev=data['validation_cases'];ids=data['validation_ids'];indexed={x['id']:x for x in dev};donors=data['wrong_source_ids']
if len(dev)!=64 or [x['id'] for x in dev]!=ids or len(set(ids))!=64 or set(donors)!=set(ids):raise RuntimeError('DEV order changed')
captures=read(run/'source/captures.json')
if set(captures)!=set(ids):raise RuntimeError('source captures changed')
for i,cid in enumerate(ids):
 row=captures[cid];case=indexed[cid];trace=row.get('source_only_trace');proof=row.get('prefill_proof');expected=case['render_checks']['qwen3']
 if row.get('file',{}).get('path')!=str(run/f'source/{i:02d}.pt') or row.get('shape')!=[36,expected['prefix_tokens'],2048] or row.get('dtype')!='torch.float32' or row.get('article_sha256')!=case['article_sha256'] or row.get('prefix_ids_sha256')!=expected['prefix_ids']['sha256'] or not isinstance(trace,list) or len(trace)!=1 or trace[0].get('purpose')!='source-prefix-capture' or trace[0].get('model_id')!='qwen3' or trace[0].get('cache_present') is not False or trace[0].get('prefix_tokens_forwarded')!=expected['prefix_tokens'] or proof.get('input_tokens')!=expected['prefix_tokens'] or proof.get('resulting_cache_tokens')!=expected['prefix_tokens']:raise RuntimeError('source-only capture changed')
refs=read(run/'native/references.json');flags(refs,'native manifest')
if refs.get('schema')!='qwen-granite-generalization-native-reference-manifest/v1' or refs.get('files')!=64 or [x.get('case_id') for x in refs.get('records',[])]!=ids:raise RuntimeError('native manifest changed')
for i,row in enumerate(refs['records']):
 case=indexed[row['case_id']];proof=row.get('execution_proof');trace=row.get('trace')
 if row.get('file',{}).get('path')!=str(run/f'native/{i:02d}.pt') or row.get('shape')!=[1,64,49159] or row.get('dtype')!='torch.float32' or row.get('target_ids_sha256')!=case['render_checks']['granite']['target_ids']['sha256'] or not isinstance(trace,list) or len(trace)!=1 or trace[0].get('purpose')!='frozen_native_full' or trace[0].get('cache_present') is not False or proof.get('execution_kind')!='native_full':raise RuntimeError('native reference changed')
freeze=read(run/'native/NATIVE-REFERENCES-FROZEN.json');flags(freeze,'native freeze')
if freeze.get('manifest')!=bind(run/'native/references.json') or freeze.get('cases')!=64 or freeze.get('candidate_evaluation_observed') is not False:raise RuntimeError('native freeze changed')
baseline=read(run/'BASELINE-FROZEN.json');flags(baseline,'baseline freeze')
if baseline.get('schema')!='qwen-granite-generalization-baseline-frozen/v1' or baseline.get('native_references')!=bind(run/'native/references.json') or baseline.get('candidate_evaluation_observed') is not False:raise RuntimeError('baseline freeze changed')
arms={'native_cached','mapped_correct_source','physical_source_zero','within_bucket_wrong_source','seeded_untrained'}
for label in ('initialized_start','fit_endpoint'):
 evidence=result['evaluations'][label];path=run/f'evaluation/{label}-measurements.jsonl';rows=lines(path);flags(evidence,label)
 if evidence.get('rows')!=64 or evidence.get('measurements')!=bind(path) or evidence.get('case_ids')!=ids or evidence.get('adapter_frozen') is not True or [x.get('case_id') for x in rows]!=ids:raise RuntimeError(label+' evidence changed')
 if read(run/f'evaluation/{label}-adapter-before.json')!=read(run/f'evaluation/{label}-adapter-after.json'):raise RuntimeError(label+' adapter changed')
 for row in rows:
  flags(row,'measurement');case=indexed[row['case_id']]
  if row.get('article_sha256')!=case['article_sha256'] or row.get('bucket')!=case['prefix_bucket'] or set(row.get('arms',{}))!=arms:raise RuntimeError('measurement identity changed')
  parity=row.get('parity',{})
  if parity.get('passed') is not True or abs(parity.get('kl',99))>1e-5 or abs(parity.get('nll_delta',99))>1e-4 or parity.get('argmax_matches')!=64:raise RuntimeError('native parity changed')
  for name,arm in row['arms'].items():
   if set(arm)!={'kl','nll_delta','evidence'} or isinstance(arm['kl'],bool) or not math.isfinite(arm['kl']) or not math.isfinite(arm['nll_delta']) or arm['kl']< -1e-5:raise RuntimeError('arm score changed')
   ev=arm['evidence'];proof=ev.get('suffix_proof');trace=ev.get('suffix_trace')
   if not isinstance(proof,dict) or proof.get('execution_kind')!='cached_suffix' or proof.get('scored_tokens')!=64 or not isinstance(trace,list) or len(trace)!=1 or trace[0].get('cache_present') is not True or trace[0].get('prefix_tokens_forwarded')!=0:raise RuntimeError('suffix proof changed')
   if name=='physical_source_zero' and ev.get('control_proof',{}).get('nonzero_values')!=0:raise RuntimeError('physical zero changed')
   if name=='within_bucket_wrong_source' and ev.get('source_case_id')!=donors[row['case_id']]:raise RuntimeError('wrong source changed')
checkpoint=read(run/'checkpoint-identities.json');flags(checkpoint,'checkpoint identities')
accepted=read(pathlib.Path(config['checkpoint_stat_identities']['path']));accepted_by={x['path']:x for x in accepted['files']}
if checkpoint.get('before')!=checkpoint.get('after') or checkpoint.get('unchanged') is not True or set(checkpoint.get('before',{}))!={'initialized_start','fit_endpoint','seeded_untrained'}:raise RuntimeError('checkpoint identities changed')
current_checkpoint_stats={}
for label,key in [('initialized_start','initialized_checkpoint'),('fit_endpoint','endpoint_checkpoint'),('seeded_untrained','seeded_checkpoint')]:
 current=stat(pathlib.Path(config[key]['path']));current_checkpoint_stats[label]=current
 if checkpoint['before'][label]!=accepted_by[config[key]['path']] or current!=accepted_by[config[key]['path']]:raise RuntimeError('accepted checkpoint stat changed')
if read(run/'model-before.json')!=read(run/'model-after.json'):raise RuntimeError('target model changed')
if read(run/'cleanup.json')!={'allocated_bytes':0,'reserved_bytes':0,'strict_zero':True}:raise RuntimeError('cleanup changed')
if read(run/'source/parameter-before.json')!=read(run/'source/parameter-after.json'):raise RuntimeError('source model changed')
if read(run/'source/cleanup.json')!={'allocated_bytes':0,'reserved_bytes':0,'strict_zero':True}:raise RuntimeError('source cleanup changed')
seeded_before=read(run/'evaluation/seeded-untrained-adapter-before.json');seeded_after=read(run/'evaluation/seeded-untrained-adapter-after.json')
if seeded_before!=seeded_after or result.get('seeded_untrained_control',{}).get('adapter_frozen') is not True or result['seeded_untrained_control'].get('adapter_before')!=bind(run/'evaluation/seeded-untrained-adapter-before.json') or result['seeded_untrained_control'].get('adapter_after')!=bind(run/'evaluation/seeded-untrained-adapter-after.json'):raise RuntimeError('seeded-untrained adapter changed')
inventory=read(run/'tensor-inventory.json');flags(inventory,'inventory')
declared=[pathlib.Path(x['file']['path']) for x in inventory.get('records',[])]
expected=[run/f'source/{i:02d}.pt' for i in range(64)]+[run/f'native/{i:02d}.pt' for i in range(64)]
if inventory.get('source_files')!=64 or inventory.get('native_files')!=64 or inventory.get('files')!=128 or declared!=expected:raise RuntimeError('tensor inventory changed')
resource_rows=lines(run/'resources.jsonl')
resource_stages=(['source-model-loaded']+[f'source-capture-{i}' for i in range(1,65)]+['source-clean','target-model-loaded']+[f'native-reference-{i}' for i in range(1,65)]+['native-references-frozen']+[f'case-initialized_start-{i}' for i in range(1,65)]+['candidate-initialized_start-complete']+[f'case-fit_endpoint-{i}' for i in range(1,65)]+['candidate-fit_endpoint-complete','completed'])
if [x.get('stage') for x in resource_rows]!=resource_stages:raise RuntimeError('resource stage sequence changed')
for row in resource_rows:
 resource(row,config,runrow['pid'])
physical=[]
for path in parent.rglob('*.pt'):
 if path.is_symlink() or not path.is_file():raise RuntimeError('nonregular tensor path')
 physical.append(path)
if sorted(physical)!=sorted(expected):raise RuntimeError('extra or missing tensor file')
metadata={};metadata_bindings={}
for path in sorted(parent.rglob('*')):
 if path.is_symlink():raise RuntimeError('symlink in output')
 if path.is_file() and path.suffix!='.pt':
  name=str(path.relative_to(parent));raw=path.read_bytes();metadata[name]=raw.decode();metadata_bindings[name]={'path':str(path),'bytes':len(raw),'sha256':hashlib.sha256(raw).hexdigest()}
expected_metadata={'dispatch.json','monitor-launch.json','monitor.log','launch.json','run.log','exit.json','run-v1/RUN.json','run-v1/admission.json','run-v1/runtime-controls.json','run-v1/resources.jsonl','run-v1/model-before.json','run-v1/model-after.json','run-v1/BASELINE-FROZEN.json','run-v1/cleanup.json','run-v1/checkpoint-identities.json','run-v1/tensor-inventory.json','run-v1/result.json','run-v1/WORK-COMPLETE.json','run-v1/source/parameter-before.json','run-v1/source/parameter-after.json','run-v1/source/captures.json','run-v1/source/timings.json','run-v1/source/cleanup.json','run-v1/native/references.json','run-v1/native/NATIVE-REFERENCES-FROZEN.json','run-v1/evaluation/seeded-untrained-adapter-before.json','run-v1/evaluation/seeded-untrained-adapter-after.json','run-v1/evaluation/initialized_start-adapter-before.json','run-v1/evaluation/initialized_start-adapter-after.json','run-v1/evaluation/initialized_start-measurements.jsonl','run-v1/evaluation/fit_endpoint-adapter-before.json','run-v1/evaluation/fit_endpoint-adapter-after.json','run-v1/evaluation/fit_endpoint-measurements.jsonl'}
if set(metadata)!=expected_metadata:raise RuntimeError('metadata inventory changed')
print(json.dumps({'phase':'prehash-metadata-validated'}),file=sys.stderr,flush=True)
new=[]
for path,want in zip(expected,[x['file'] for x in inventory['records']]):
 observed=bind(path)
 if observed!=want:raise RuntimeError('new tensor binding changed')
 new.append(observed)
print(json.dumps({'phase':'new-tensor-hashes-complete','files':128}),file=sys.stderr,flush=True)
pids={launch['pid'],launch['monitor_pid']}
if any(pathlib.Path('/proc',str(pid)).exists() for pid in pids):raise RuntimeError('task still alive')
with pathlib.Path(config['lock']['path']).open('r') as lock:
 identity=os.fstat(lock.fileno())
 if (identity.st_dev,identity.st_ino)!=(config['lock']['device'],config['lock']['inode']):raise RuntimeError('lock changed')
 fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB);fcntl.flock(lock.fileno(),fcntl.LOCK_UN)
raw=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,used_memory','--format=csv,noheader,nounits'],text=True,timeout=15)
owners=[int(x.split(',')[1]) for x in raw.splitlines() if x.strip() and x.split(',')[0].strip()==config['cuda']['gpu_uuid']]
if owners:raise RuntimeError('GH200 owner closure is not empty')
receipt={'schema':'qwen-granite-generalization-physical-closure/v1','verdict':'PASS_QWEN_GENERALIZATION_PHYSICAL_CLOSURE','unix':time.time(),'config':bind(config_path),'result':bind(run/'result.json'),'work':bind(run/'WORK-COMPLETE.json'),'exit':bind(parent/'exit.json'),'installed':installed,'prehash_metadata_validated':True,'new_tensor_files_rehashed':128,'new_tensor_bytes_rehashed':sum(x['bytes'] for x in new),'new_tensor_bindings':new,'checkpoint_files_statted':3,'checkpoint_stat_identities':[current_checkpoint_stats[x] for x in ('initialized_start','fit_endpoint','seeded_untrained')],'historical_checkpoint_files_rehashed':0,'task_pids_absent':sorted(pids),'original_lock_released':True,'external_gpu_owners_after':[],'strict_zero_cleanup':True,'source_strict_zero_cleanup':True,'source_model_unchanged':True,'seeded_untrained_adapter_frozen':True,'contains_tensors':False,'files':metadata_bindings,**FLAGS}
signal.alarm(0);print(json.dumps({'files':metadata,'closure':receipt},sort_keys=True))
"""


def main() -> None:
    destination = ROOT / "retrieved-evaluation-v1"
    receipt_path = ROOT / "physical-closure-v1.json"
    error_path = ROOT / "collector-error-v1.json"
    if destination.exists() or receipt_path.exists() or error_path.exists():
        raise FileExistsError("collection output already exists")
    manifest = json.loads((ROOT / "upload-manifest-v1.json").read_text())
    installed = {name: value["sha256"] for name, value in manifest["files"].items()}
    try:
        response = operate.transport()._remote_python(
            "gh200",
            REMOTE_CHECK,
            [str(operate.REMOTE), json.dumps(installed)],
            timeout=600,
        )
    except BaseException as error:
        with error_path.open("x") as stream:
            json.dump(
                {
                    "schema": "qwen-granite-generalization-collector-error/v1",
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
            )
            stream.write("\n")
        raise RuntimeError(f"remote closure failed; see {error_path}") from None
    payload = json.loads(response.stdout)
    if set(payload) != {"files", "closure"} or set(payload["files"]) != set(
        payload["closure"]["files"]
    ):
        raise ValueError("closure transport inventory changed")
    destination.mkdir()
    for name, content in payload["files"].items():
        path = destination / name
        if not path.resolve().is_relative_to(destination.resolve()):
            raise ValueError("metadata path escaped")
        path.parent.mkdir(parents=True, exist_ok=True)
        raw = content.encode()
        expected = payload["closure"]["files"][name]
        if (
            len(raw) != expected["bytes"]
            or hashlib.sha256(raw).hexdigest() != expected["sha256"]
        ):
            raise ValueError("metadata transport changed")
        path.write_bytes(raw)
    receipt = payload["closure"]
    receipt["collector_sha256"] = sha256(Path(__file__))
    receipt_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"verdict": receipt["verdict"], "files": len(receipt["files"])}))


if __name__ == "__main__":
    main()
