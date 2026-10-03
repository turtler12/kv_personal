"""Verify remote lifecycle closure for the completed TRAIN-only fit diagnostic."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shlex
import subprocess


ROOT = Path(__file__).resolve().parent
REMOTE = "ubuntu@192.222.52.111"
PROTOCOL_SHA = "1668e46d06ba36c2222eace73719704526675ed5f149423d2e13b48bfd64e217"
ARCHIVE_SHA = "d3f6f0343c7e42daf40cacf2a71e3042ff1317e5072263676928d7a519c81ebe"
REMOTE_ROOT = Path(
    "/home/ubuntu/model-mesh-20260926/phi-granite-training-fit-diagnostic-v1/retry-v2"
)
PYTHON = "/home/ubuntu/model-mesh-20260926/runtime/bin/python"
ARMS = ("ce_kl_cache", "kl_cache", "pure_kl")
CANDIDATES = ("starting_checkpoint", *ARMS)
STRICT_ZERO = {"allocated_bytes": 0, "reserved_bytes": 0, "strict_zero": True}
OPTS = [
    "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", "-o",
    "StrictHostKeyChecking=yes", "-o", "ServerAliveInterval=15", "-o",
    "ServerAliveCountMax=2",
]


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    protocol_path = ROOT / "protocol-h100-v1.json"
    archive_path = ROOT / "code-config-data-v1.tar.gz"
    if sha(protocol_path) != PROTOCOL_SHA or sha(archive_path) != ARCHIVE_SHA:
        raise ValueError("final diagnostic protocol or archive changed")
    protocol = json.loads(protocol_path.read_text())
    expected_command = [
        PYTHON,
        "-u",
        protocol["code"]["driver"]["path"],
        "--protocol",
        str(Path(protocol["code"]["driver"]["path"]).parent / "protocol-h100-v1.json"),
        "--protocol-sha256",
        PROTOCOL_SHA,
    ]
    code = r'''import fcntl,hashlib,json,os,pathlib,subprocess,time
p=json.loads(__PROTOCOL__);digest=__PROTOCOL_SHA__
root=pathlib.Path(p['output_root']);run=root/'run-v1'
arms=('ce_kl_cache','kl_cache','pure_kl')
candidates=('starting_checkpoint',*arms)
strict_zero={'allocated_bytes':0,'reserved_bytes':0,'strict_zero':True}
def obj(path):
 assert path.is_file() and not path.is_symlink(),str(path)
 value=json.loads(path.read_text());assert isinstance(value,dict),str(path);return value
def array(path):
 assert path.is_file() and not path.is_symlink(),str(path)
 value=json.loads(path.read_text());assert isinstance(value,list),str(path);return value
def jsonl(path):
 assert path.is_file() and not path.is_symlink(),str(path)
 values=[json.loads(line) for line in path.read_text().splitlines() if line.strip()]
 assert all(isinstance(value,dict) for value in values),str(path);return values
def sha(path):
 h=hashlib.sha256()
 with path.open('rb') as stream:
  for block in iter(lambda:stream.read(8<<20),b''):h.update(block)
 return h.hexdigest()
def check(record,path=None):
 assert set(record)=={'path','bytes','sha256'},record
 actual=pathlib.Path(record['path']) if path is None else path
 assert record['path']==str(actual) and actual.is_file() and not actual.is_symlink(),str(actual)
 assert actual.stat().st_size==record['bytes'] and sha(actual)==record['sha256'],str(actual)
 return {'path':str(actual),'bytes':record['bytes'],'sha256':record['sha256']}
remote_protocol=pathlib.Path(p['code']['driver']['path']).parent/'protocol-h100-v1.json'
assert sha(remote_protocol)==digest
for record in p['code'].values():check(record)
archive=pathlib.Path(REMOTE_ROOT)/'code-config-data-v1.tar.gz'
assert archive.is_file() and not archive.is_symlink() and sha(archive)==__ARCHIVE_SHA__
launch=obj(root/'run-v1.launch.json');ex=obj(root/'run-v1.exit.json')
assert launch['protocol_sha256']==ex['protocol_sha256']==digest
assert launch['command']==ex['command']==__EXPECTED_COMMAND__
assert launch['pid']==ex['pid'] and launch['monitor_pid']==ex['monitor_pid']
assert launch['started_unix']==ex['started_unix']<=ex['finished_unix']
assert ex['returncode']==0 and ex['error'] is None and ex['timed_out'] is False
assert ex['driver_running'] is False and ex['quality_certified'] is False
assert not (run/'FAILED.json').exists() and not (run/'failure-final-cleanup.json').exists()
assert not (run/'recipient/stage-error.json').exists()
work=obj(run/'WORK-COMPLETE.json');result=obj(run/'result.json');run_record=obj(run/'RUN.json')
assert work['protocol_sha256']==result['protocol_sha256']==run_record['protocol_sha256']==digest
assert work['pid']==run_record['pid']==launch['pid']
assert launch['started_unix']<=run_record['unix']<=work['unix']<=ex['finished_unix']
assert work['result_sha256']==sha(run/'result.json')
assert result=={'schema':'phi-granite-training-fit-diagnostic-retry-v2-result/v1','source_captures':16,
 'updates_per_arm':512,'training_arms':3,'train_cases_per_candidate':16,
 'evaluation_candidates':4,'protocol_sha256':digest,'training_only':True,
 'fresh_optimizer_restart_per_arm':True,'optimizer_state_inherited':False,
 'winner_selected':False,'fit_diagnostic_only':True,'qualification_allowed':False,
 'quality_certified':False,'route_qualified':False,'promotion_allowed':False}
for key in ('training_only','fit_diagnostic_only','fresh_optimizer_restart_per_arm'):
 assert work[key] is True
assert work['optimizer_state_inherited'] is False
for key in ('qualification_allowed','winner_selected','quality_certified','route_qualified','promotion_allowed'):
 assert work[key] is False
source=run/'source'
assert obj(source/'cleanup.json')==strict_zero
assert obj(source/'parameter-before.json')==obj(source/'parameter-after.json')
captures=obj(source/'captures.json');assert len(captures)==16
source_hashes={case_id:check(record['file']) for case_id,record in captures.items()}
recipient=run/'recipient';recipient_result=obj(recipient/'result.json')
assert obj(recipient/'cleanup.json')==strict_zero
assert obj(recipient/'parameter-before.json')==obj(recipient/'parameter-after.json')
assert recipient_result['models_frozen'] is True and recipient_result['source_files_unchanged'] is True
assert recipient_result['updates_per_arm']==512 and recipient_result['training_only'] is True
assert recipient_result['fit_diagnostic_only'] is True
assert recipient_result['fresh_optimizer_restart_per_arm'] is True
assert recipient_result['optimizer_state_inherited'] is False
for key in ('qualification_allowed','winner_selected','quality_certified','route_qualified','promotion_allowed'):
 assert recipient_result[key] is False
start=check(p['starting_checkpoint'])
checkpoints={}
endpoints={}
start_manifests=[]
for arm in arms:
 training=recipient/'training'/arm
 assert obj(training/'cleanup.json')==strict_zero
 assert obj(training/'model-before.json')==obj(training/'model-after.json')
 before=obj(training/'adapter-before.json');after=obj(training/'adapter-after.json')
 assert before['manifest_sha256']!=after['manifest_sha256'] and after['finite'] is True
 start_manifests.append(before['manifest_sha256'])
 assert obj(training/'step-00000.json')==p['starting_checkpoint']
 reset=obj(training/'arm-reset.json')
 assert reset=={'seed':p['seed'],'starting_checkpoint':p['starting_checkpoint'],
  'starting_manifest_sha256':before['manifest_sha256'],
  'schedule_sha256':p['training_schedule_sha256'],'optimizer_fresh':True,
  'optimizer_state_inherited':False,'restart_kind':'fresh_optimizer_from_fixed_step_128_endpoint',
  'rng_initial_seed':p['seed'],'objective':p['objectives'][arm]}
 updates=jsonl(training/'updates.jsonl');assert len(updates)==512
 assert [row['step'] for row in updates]==list(range(1,513))
 assert all(row['optimizer_updates']==1 for row in updates)
 summary=obj(training/'training-summary.json');complete=obj(training/'ARM-COMPLETE.json')
 assert summary['updates']==512 and summary['optimizer_updates']==512
 assert summary['fresh_optimizer_restart'] is True and summary['optimizer_state_inherited'] is False
 assert complete['optimizer_state_inherited'] is False
 assert summary['teacher_forward_calls']==summary['mapped_forward_calls']==512
 assert summary['source_mappings']==512 and summary['epochs']==32
 assert summary['cases_per_epoch']==summary['unique_cases']==16
 assert complete['arm']==arm and complete['updates']==512 and complete['optimizer_deallocated'] is True
 for step in (128,512):
  record=obj(training/f'step-{step:05d}.json');check(record,training/f'step-{step:05d}.pt')
  checkpoints[f'{arm}:{step}']=record
 assert summary['checkpoint']==complete['checkpoint']==checkpoints[f'{arm}:512']
 endpoints[arm]=checkpoints[f'{arm}:512']
assert len(set(start_manifests))==1
barrier=obj(recipient/'ENDPOINTS-FROZEN.json')
assert barrier['starting_checkpoint']==p['starting_checkpoint'] and barrier['endpoints']==endpoints
assert barrier['starting_manifest_sha256']==start_manifests[0]
assert barrier['train_evaluation_observed'] is False and barrier['quality_certified'] is False
assert recipient_result['training_endpoints']==endpoints
result_rows=recipient_result['results'];assert set(result_rows)==set(candidates)
candidate_checkpoints={'starting_checkpoint':p['starting_checkpoint'],**endpoints}
for candidate in candidates:
 evaluation=recipient/'evaluation'/candidate
 before=array(evaluation/'adapter-before.json');after=array(evaluation/'adapter-after.json')
 assert before==after and isinstance(before,list) and len(before)==2
 rows=jsonl(evaluation/'measurements.jsonl');assert len(rows)==16
 checkpoint=candidate_checkpoints[candidate]
 assert all(row['candidate']==candidate and row['checkpoint_sha256']==checkpoint['sha256']
            and row['optimizer_updates']==0 for row in rows)
 receipt=result_rows[candidate]
 assert receipt['rows']==16 and receipt['checkpoint']==checkpoint
 check(receipt['measurements'],evaluation/'measurements.jsonl')
 check(receipt['memory_observations'],evaluation/'memory-observations.jsonl')
 memory=jsonl(evaluation/'memory-observations.jsonl');assert len(memory)==16
 for index,(row,observed) in enumerate(zip(rows,memory),1):
  assert set(observed)=={'candidate','case_index','case_id','barrier'}
  assert observed['candidate']==candidate and observed['case_index']==index
  assert observed['case_id']==row['case_id']
  barrier=observed['barrier']
  assert barrier['sequence']==['gc.collect','cuda.synchronize','cuda.empty_cache','cuda.synchronize']
  expected={'sequence','before','after','observed_peak_allocated','observed_peak_reserved'}
  assert set(barrier)==expected
  for phase in ('before','after'):
   assert set(barrier[phase])=={'allocated','reserved'}
   assert all(isinstance(value,int) and value>=0 for value in barrier[phase].values())
   assert barrier[phase]['reserved']>=barrier[phase]['allocated']
  for key in ('observed_peak_allocated','observed_peak_reserved'):
   assert isinstance(barrier[key],int) and barrier[key]>=0
  assert barrier['observed_peak_reserved']>=barrier['observed_peak_allocated']
 assert receipt['candidate_manifest_sha256']==before[0]['manifest_sha256']
source_after=obj(recipient/'source-files-after.json')
assert source_after['source_files_unchanged'] is True and source_after['files']=={
 case_id:record['file'] for case_id,record in captures.items()}
source_after_record=recipient_result['source_files_after']
assert source_after_record=={'rows':16,'bytes':(recipient/'source-files-after.json').stat().st_size,
 'sha256':sha(recipient/'source-files-after.json')}
owned={key:{'pid':launch[key],'absent':not pathlib.Path('/proc/'+str(launch[key])).exists()}
       for key in ('pid','monitor_pid')}
assert all(row['absent'] for row in owned.values())
lock=pathlib.Path(p['lock']['path']).open('r+');st=os.fstat(lock.fileno())
assert (st.st_dev,st.st_ino)==(p['lock']['device'],p['lock']['inode'])
fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB);lock.close()
processes=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,used_gpu_memory',
 ' --format=csv,noheader'.strip()],text=True)
protected=p['cuda']['protected_pid']
assert protected==68068 and pathlib.Path('/proc/'+str(protected)).exists()
assert protected in {int(line.split(',')[0]) for line in processes.splitlines() if line.strip()}
print(json.dumps({'unix':time.time(),'protocol_sha256':digest,'archive_sha256':__ARCHIVE_SHA__,
 'exit':ex,'owned_processes':owned,
 'persistent_lock':{'device':st.st_dev,'inode':st.st_ino,'free':True,'unlinked':False},
 'strict_zero_cleanups':['source',*[f'training/{arm}' for arm in arms],'recipient'],
 'frozen_models':['source',*[f'training/{arm}' for arm in arms],'recipient'],
 'unchanged_evaluation_adapters':list(candidates),'starting_checkpoint':start,
 'new_checkpoints':checkpoints,'updates_per_arm':512,'evaluation_rows_per_candidate':16,
 'source_capture_hashes':source_hashes,'protected_service_present_on_gpu':True,
 'gpu_processes':processes,'result_sha256':sha(run/'result.json'),
 'quality_certified':False,'qualification_allowed':False,'promotion_allowed':False}))
'''
    replacements = {
        "__PROTOCOL__": repr(protocol_path.read_text()),
        "__PROTOCOL_SHA__": repr(PROTOCOL_SHA),
        "__ARCHIVE_SHA__": repr(ARCHIVE_SHA),
        "REMOTE_ROOT": repr(str(REMOTE_ROOT)),
        "__EXPECTED_COMMAND__": repr(expected_command),
    }
    for key, value in replacements.items():
        code = code.replace(key, value)
    result = subprocess.run(
        ["ssh", *OPTS, REMOTE, "python3 -c " + shlex.quote(code)],
        check=True,
        capture_output=True,
        text=True,
        timeout=360,
    )
    observed = json.loads(result.stdout)
    with (ROOT / "completion-observations-v1.json").open("x") as stream:
        json.dump(observed, stream, indent=2, sort_keys=True)
        stream.write("\n")
    print(json.dumps(observed, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
