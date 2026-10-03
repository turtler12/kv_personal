"""Verify remote closure for the TRAIN-only pure-KL continuation."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shlex
import subprocess

ROOT = Path(__file__).resolve().parent
REMOTE = "ubuntu@192.222.52.111"
PROTOCOL_SHA = "40cef36c0080add402322f7075204a7e1d0c2f6468be87cca8c240140137774a"
ARCHIVE_SHA = "608f4b9013d0611b6c4904668a7ab6f8ba62e316031e59d6ae962190677d656d"
REMOTE_ROOT = Path("/home/ubuntu/model-mesh-20260926/phi-granite-training-fit-continuation-v1")
PYTHON = "/home/ubuntu/model-mesh-20260926/runtime/bin/python"
OPTS = ["-o", "BatchMode=yes", "-o", "ConnectTimeout=8", "-o",
        "StrictHostKeyChecking=yes", "-o", "ServerAliveInterval=15", "-o",
        "ServerAliveCountMax=2"]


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
        raise ValueError("final continuation protocol or archive changed")
    protocol = json.loads(protocol_path.read_text())
    expected_command = [PYTHON, "-u", protocol["code"]["driver"]["path"], "--protocol",
        str(Path(protocol["code"]["driver"]["path"]).parent / "protocol-h100-v1.json"),
        "--protocol-sha256", PROTOCOL_SHA]
    code = r'''import fcntl,hashlib,json,os,pathlib,subprocess,time
p=json.loads(__PROTOCOL__);digest=__PROTOCOL_SHA__
root=pathlib.Path(p['output_root']);run=root/'run-v1';recipient=run/'recipient'
strict_zero={'allocated_bytes':0,'reserved_bytes':0,'strict_zero':True}
candidates=('starting_checkpoint','continued_pure_kl')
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
 assert isinstance(record,dict) and set(record)=={'path','bytes','sha256'},record
 actual=pathlib.Path(record['path']) if path is None else path
 assert record['path']==str(actual) and actual.is_file() and not actual.is_symlink(),str(actual)
 assert actual.stat().st_size==record['bytes'] and sha(actual)==record['sha256'],str(actual)
 return {'path':str(actual),'bytes':record['bytes'],'sha256':record['sha256']}
def valid_barrier(value):
 assert isinstance(value,dict) and set(value)=={'sequence','before','after','observed_peak_allocated','observed_peak_reserved'}
 assert value['sequence']==['gc.collect','cuda.synchronize','cuda.empty_cache','cuda.synchronize']
 for phase in ('before','after'):
  row=value[phase];assert set(row)=={'allocated','reserved'}
  assert all(isinstance(item,int) and not isinstance(item,bool) and item>=0 for item in row.values())
  assert row['reserved']>=row['allocated']
 assert value['after']['allocated']<=value['before']['allocated']
 assert value['after']['reserved']<=value['before']['reserved']
 return value
def resources(value,run_pid):
 assert isinstance(value,dict) and isinstance(value['own_bytes'],int)
 assert 0<=value['own_bytes']<=p['cuda']['process_ceiling_bytes']
 assert value['free_disk_bytes']>=p['cuda']['disk_reserve_bytes']
 assert value['gpu']['uuid']==p['cuda']['gpu_uuid']
 assert value['host_memory']['process_rss_bytes']<=p['cuda']['process_rss_ceiling_bytes']
 allowed={run_pid,p['cuda']['protected_pid']}
 assert all(row['pid'] in allowed and isinstance(row['used_bytes'],int) and row['used_bytes']>=0
            for row in value['processes'])
remote_protocol=pathlib.Path(p['code']['driver']['path']).parent/'protocol-h100-v1.json'
assert sha(remote_protocol)==digest
for record in p['code'].values():check(record)
for key in ('manifest','data','plan','source_fit_protocol','source_capture_index','source_completion_observations',
            'source_independent_acceptance','source_comparison'):
 check(p[key])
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
assert not (recipient/'stage-error.json').exists()
work=obj(run/'WORK-COMPLETE.json');result=obj(run/'result.json');run_record=obj(run/'RUN.json')
assert work['protocol_sha256']==result['protocol_sha256']==run_record['protocol_sha256']==digest
assert work['pid']==run_record['pid']==launch['pid']
assert launch['started_unix']<=run_record['unix']<=work['unix']<=ex['finished_unix']
assert work['result_sha256']==sha(run/'result.json')
assert result=={'schema':'phi-granite-training-fit-continuation-result/v1','source_captures_reused':16,
 'updates_per_arm':1536,'training_arms':1,'train_cases_per_candidate':16,
 'evaluation_candidates':2,'protocol_sha256':digest,'training_only':True,
 'winner_selected':False,'fit_diagnostic_only':True,'qualification_allowed':False,
 'quality_certified':False,'route_qualified':False,'promotion_allowed':False}
for key in ('training_only','fit_diagnostic_only'):assert work[key] is True
for key in ('qualification_allowed','winner_selected','quality_certified','route_qualified','promotion_allowed'):
 assert work[key] is False
payload=obj(pathlib.Path(p['data']['path']));case_ids=payload['case_ids'];assert len(case_ids)==16
captures=obj(pathlib.Path(p['source_capture_index']['path']));assert set(captures)==set(case_ids)
source_hashes={case_id:check(captures[case_id]['file']) for case_id in case_ids}
source_before=obj(run/'source-files-before.json')
expected_sources={'case_ids':case_ids,'files':source_hashes,'source_files_unchanged':True}
assert source_before==expected_sources
start=check(p['starting_checkpoint'])
assert obj(recipient/'cleanup.json')==strict_zero
assert obj(recipient/'parameter-before.json')==obj(recipient/'parameter-after.json')
recipient_result=obj(recipient/'result.json')
assert recipient_result['models_frozen'] is True and recipient_result['source_files_unchanged'] is True
assert recipient_result['updates_per_arm']==1536 and recipient_result['training_only'] is True
assert recipient_result['fit_diagnostic_only'] is True
for key in ('qualification_allowed','winner_selected','quality_certified','route_qualified','promotion_allowed'):
 assert recipient_result[key] is False
training=recipient/'training/pure_kl'
assert obj(training/'cleanup.json')==strict_zero
assert obj(training/'model-before.json')==obj(training/'model-after.json')
before=obj(training/'adapter-before.json');after=obj(training/'adapter-after.json')
assert before['manifest_sha256']!=after['manifest_sha256'] and before['finite'] is True and after['finite'] is True
assert obj(training/'step-00512.json')==p['starting_checkpoint']
reset=obj(training/'arm-reset.json')
assert reset=={'seed':p['seed'],'starting_checkpoint':p['starting_checkpoint'],
 'starting_manifest_sha256':before['manifest_sha256'],'schedule_sha256':p['training_schedule_sha256'],
 'optimizer_fresh':True,'optimizer_state_resumed':False,'rng_initial_seed':p['seed'],
 'objective':p['objectives']['pure_kl']}
updates=jsonl(training/'updates.jsonl');assert len(updates)==1536
for step,row in enumerate(updates,1):
 assert row['continuation_step']==step and row['cumulative_step']==512+step
 assert row['epoch']==33+(step-1)//16 and row['case_id']==case_ids[(step-1)%16]
 assert row['optimizer_updates']==1 and row['source_frozen'] is True and row['recipient_frozen'] is True
 assert row['source_file']==captures[row['case_id']]['file']
summary=obj(training/'training-summary.json');complete=obj(training/'ARM-COMPLETE.json')
assert summary['updates']==summary['optimizer_updates']==1536
assert summary['continuation_epochs']==96 and summary['starting_epoch']==32 and summary['cumulative_epochs']==128
assert summary['starting_cumulative_step']==512 and summary['cumulative_endpoint_step']==2048
assert summary['cases_per_epoch']==summary['unique_cases']==16
assert summary['teacher_forward_calls']==summary['mapped_forward_calls']==summary['source_mappings']==1536
assert complete['arm']=='pure_kl' and complete['updates']==1536 and complete['optimizer_deallocated'] is True
endpoint=obj(training/'step-02048.json');check(endpoint,training/'step-02048.pt')
assert endpoint['sha256']!=start['sha256'] and endpoint['path']!=start['path']
assert summary['checkpoint']==complete['checkpoint']==endpoint
assert summary['starting_manifest_sha256']==before['manifest_sha256']
assert summary['endpoint_manifest_sha256']==after['manifest_sha256']
barrier=obj(recipient/'ENDPOINTS-FROZEN.json')
assert barrier=={'unix':barrier['unix'],'starting_checkpoint':p['starting_checkpoint'],
 'endpoints':{'pure_kl':endpoint},'starting_manifest_sha256':before['manifest_sha256'],
 'train_evaluation_observed':False,'quality_certified':False}
assert isinstance(barrier['unix'],(int,float)) and not isinstance(barrier['unix'],bool) and barrier['unix']>0
assert recipient_result['training_endpoints']=={'pure_kl':endpoint}
result_rows=recipient_result['results'];assert set(result_rows)==set(candidates)
checks={'starting_checkpoint':p['starting_checkpoint'],'continued_pure_kl':endpoint}
for candidate in candidates:
 evaluation=recipient/'evaluation'/candidate
 manifests_before=array(evaluation/'adapter-before.json');manifests_after=array(evaluation/'adapter-after.json')
 assert manifests_before==manifests_after and len(manifests_before)==2
 assert all(isinstance(value,dict) for value in manifests_before)
 rows=jsonl(evaluation/'measurements.jsonl');assert len(rows)==16
 assert [row['case_id'] for row in rows]==case_ids
 checkpoint=checks[candidate]
 assert all(row['candidate']==candidate and row['checkpoint_sha256']==checkpoint['sha256']
            and row['optimizer_updates']==0 for row in rows)
 receipt=result_rows[candidate]
 assert set(receipt)=={'rows','checkpoint','measurements','memory_observations','candidate_manifest_sha256'}
 assert receipt['rows']==16 and receipt['checkpoint']==checkpoint
 check(receipt['measurements'],evaluation/'measurements.jsonl')
 check(receipt['memory_observations'],evaluation/'memory-observations.jsonl')
 memory_rows=jsonl(evaluation/'memory-observations.jsonl');assert len(memory_rows)==16
 assert [row['case_id'] for row in memory_rows]==case_ids
 assert [row['case_index'] for row in memory_rows]==list(range(1,17))
 assert all(row['candidate']==candidate and valid_barrier(row['barrier']) for row in memory_rows)
 assert receipt['candidate_manifest_sha256']==manifests_before[0]['manifest_sha256']
source_after=obj(recipient/'source-files-after.json');assert source_after==expected_sources
source_after_record=recipient_result['source_files_after']
assert source_after_record=={'rows':16,'bytes':(recipient/'source-files-after.json').stat().st_size,
 'sha256':sha(recipient/'source-files-after.json')}
progress=jsonl(run/'resource-observations.jsonl');assert len(progress)==1568
run_pid=run_record['pid']
for step,row in enumerate(progress[:1536],1):
 resources(row['resources'],run_pid)
 item=row['progress'];assert item['stage']=='training' and item['arm']=='pure_kl'
 assert item['completed']==step and item['total']==1536
 valid_barrier(item['post_update_memory_barrier'])
for offset,row in enumerate(progress[1536:]):
 resources(row['resources'],run_pid)
 candidate=candidates[offset//16];index=offset%16+1;item=row['progress']
 assert item['stage']=='evaluation' and item['candidate']==candidate
 assert item['completed']==index and item['total']==16
 valid_barrier(item['post_case_memory_barrier'])
 assert row['unix']>=barrier['unix']
owned={key:{'pid':launch[key],'absent':not pathlib.Path('/proc/'+str(launch[key])).exists()}
       for key in ('pid','monitor_pid')}
assert all(row['absent'] for row in owned.values())
lock=pathlib.Path(p['lock']['path']).open('r+');st=os.fstat(lock.fileno())
assert (st.st_dev,st.st_ino)==(p['lock']['device'],p['lock']['inode'])
fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB);lock.close()
processes=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,used_gpu_memory',
 '--format=csv,noheader'],text=True)
protected=p['cuda']['protected_pid'];assert protected==68068 and pathlib.Path('/proc/'+str(protected)).exists()
assert protected in {int(line.split(',')[0]) for line in processes.splitlines() if line.strip()}
print(json.dumps({'unix':time.time(),'protocol_sha256':digest,'archive_sha256':__ARCHIVE_SHA__,
 'exit':ex,'owned_processes':owned,
 'persistent_lock':{'device':st.st_dev,'inode':st.st_ino,'free':True,'unlinked':False},
 'strict_zero_cleanups':['training/pure_kl','recipient'],
 'frozen_models':['training/pure_kl','recipient'],
 'unchanged_evaluation_adapters':list(candidates),'starting_checkpoint':start,
 'new_endpoint':endpoint,'updates':1536,'evaluation_rows':32,
 'reused_source_capture_hashes':source_hashes,'protected_service_present_on_gpu':True,
 'gpu_processes':processes,'result_sha256':sha(run/'result.json'),
 'quality_certified':False,'qualification_allowed':False,'promotion_allowed':False}))
'''
    replacements = {"__PROTOCOL__": repr(protocol_path.read_text()),
        "__PROTOCOL_SHA__": repr(PROTOCOL_SHA), "__ARCHIVE_SHA__": repr(ARCHIVE_SHA),
        "REMOTE_ROOT": repr(str(REMOTE_ROOT)), "__EXPECTED_COMMAND__": repr(expected_command)}
    for key, value in replacements.items():
        code = code.replace(key, value)
    result = subprocess.run(["ssh", *OPTS, REMOTE, "python3 -c " + shlex.quote(code)],
        check=True, capture_output=True, text=True, timeout=360)
    observed = json.loads(result.stdout)
    with (ROOT / "completion-observations-v1.json").open("x") as stream:
        json.dump(observed, stream, indent=2, sort_keys=True)
        stream.write("\n")
    print(json.dumps(observed, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
