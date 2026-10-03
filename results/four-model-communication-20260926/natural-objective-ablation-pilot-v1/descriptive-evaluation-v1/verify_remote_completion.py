"""Verify successful descriptive execution and physical remote bindings, not quality."""
from pathlib import Path
import hashlib
import json
import shlex
import subprocess

ROOT = Path(__file__).resolve().parent
PROTOCOL_SHA = '94da619279e390183c88c1d2a8a52d65409f292f8be6ba3929b6758b0450c44a'
OPTS = ['-o', 'BatchMode=yes', '-o', 'ConnectTimeout=8', '-o', 'StrictHostKeyChecking=yes',
        '-o', 'ServerAliveInterval=15', '-o', 'ServerAliveCountMax=2']


def main():
    raw = (ROOT / 'descriptive-protocol-v1.json').read_bytes()
    assert hashlib.sha256(raw).hexdigest() == PROTOCOL_SHA
    protocol = json.loads(raw)
    code = '''import fcntl,hashlib,json,os,pathlib,subprocess,time
p=json.loads(PROTOCOL)
protocol_sha=PROTOCOL_SHA
root=pathlib.Path(p['output_root']);run=root/'run-v1'
def sha(path):
 digest=hashlib.sha256()
 with path.open('rb') as stream:
  for block in iter(lambda:stream.read(8<<20),b''):digest.update(block)
 return digest.hexdigest()
def obj(path):
 assert path.is_file() and not path.is_symlink(),str(path)
 value=json.loads(path.read_text());assert isinstance(value,dict)
 return value
def check(record,expected):
 assert set(record)=={'path','bytes','sha256'} and record['path']==str(expected)
 assert expected.is_file() and not expected.is_symlink()
 assert expected.stat().st_size==record['bytes'] and sha(expected)==record['sha256']
remote_protocol=pathlib.Path(p['code']['driver']['path']).parent/'descriptive-protocol-v1.json'
assert sha(remote_protocol)==protocol_sha
launch=obj(root/'run-v1.launch.json');exit_record=obj(root/'run-v1.exit.json')
assert set(launch)=={'pid','monitor_pid','started_unix','protocol_sha256','command'}
assert set(exit_record)=={'pid','monitor_pid','started_unix','finished_unix','protocol_sha256','command','returncode','timed_out','error','driver_running','quality_certified'}
assert exit_record['returncode']==0 and exit_record['error'] is None
assert exit_record['timed_out'] is False and exit_record['driver_running'] is False and exit_record['quality_certified'] is False
assert exit_record['protocol_sha256']==launch['protocol_sha256']==protocol_sha
for name in ['pid','monitor_pid']:
 assert isinstance(launch[name],int) and not isinstance(launch[name],bool) and launch[name]>0
 assert exit_record[name]==launch[name]
assert exit_record['started_unix']==launch['started_unix']<=exit_record['finished_unix']
command=['/home/ubuntu/model-mesh-20260926/runtime/bin/python','-u',p['code']['driver']['path'],'--protocol',str(remote_protocol),'--protocol-sha256',protocol_sha]
assert launch['command']==exit_record['command']==command
assert not (run/'FAILED.json').exists() and not (run/'cleanup-error.json').exists()
run_record=obj(run/'RUN.json');assert run_record['pid']==launch['pid'] and run_record['protocol_sha256']==protocol_sha
assert launch['started_unix']<=run_record['unix']<=exit_record['finished_unix']
result=obj(run/'result.json');work=obj(run/'WORK-COMPLETE.json')
assert result['schema']=='natural-objective-ablation-descriptive-evaluation-result/v1'
assert result['protocol_sha256']==work['protocol_sha256']==protocol_sha
for row in [result,work]:
 assert row['descriptive_only'] is True and row['qualification_allowed'] is False
 assert row['quality_certified'] is False and row['promotion_allowed'] is False
assert result['training_performed'] is False and result['cohort_exposed'] is True
assert result['cases_per_candidate']==64 and result['candidates']==p['candidates']
assert result['source_captures_verified']==576 and work['strict_zero_cleanup'] is True
check(work['result'],run/'result.json')
assert obj(run/'cleanup.json')=={'allocated_bytes':0,'reserved_bytes':0,'strict_zero':True}
assert obj(run/'model-before.json')==obj(run/'model-after.json')
assert result['model_manifest_sha256']==obj(run/'model-before.json')['manifest_sha256']
assert set(result['results'])==set(result['parity_failures'])==set(p['candidates'])
for label in p['candidates']:
 row=result['results'][label];destination=run/'evaluation'/label
 assert row['rows']==64 and row['checkpoint']==p['checkpoints'][label]
 check(row['checkpoint'],pathlib.Path(row['checkpoint']['path']))
 check(row['measurements'],destination/'measurements.jsonl')
 measurements=[json.loads(line) for line in (destination/'measurements.jsonl').read_text().splitlines() if line.strip()]
 assert len(measurements)==64 and len({m['case_id'] for m in measurements})==64
 for m in measurements:
  assert m['candidate']==label and m['checkpoint_sha256']==row['checkpoint']['sha256']
  assert m['optimizer_updates']==0 and m['descriptive_only'] is True
  assert m['qualification_allowed'] is False and m['quality_certified'] is False and m['promotion_allowed'] is False
 before=json.loads((destination/'adapter-before.json').read_text())
 after=json.loads((destination/'adapter-after.json').read_text())
 assert before==after and row['candidate_manifest_sha256']==before[0]['manifest_sha256']
 failures=[m['case_id'] for m in measurements if m['arms']['native_cached']['parity']['passed'] is not True]
 assert failures==row['original_strict_parity_failure_case_ids']==result['parity_failures'][label]
 assert row['original_strict_parity_gate_passed']==(not failures)
assert result['original_strict_parity_gate_passed']==(not any(result['parity_failures'].values()))
out={'unix':time.time(),'protocol_sha256':protocol_sha,'exit':exit_record,'owned_processes':{}}
for name in ['pid','monitor_pid']:
 pid=launch[name];out['owned_processes'][name]={'pid':pid,'absent':not pathlib.Path('/proc/'+str(pid)).exists()}
assert all(row['absent'] for row in out['owned_processes'].values())
lock=pathlib.Path(p['lock']['path']).open('r+');stat=os.fstat(lock.fileno())
assert (stat.st_dev,stat.st_ino)==(p['lock']['device'],p['lock']['inode'])
fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
out['persistent_lock']={'device':stat.st_dev,'inode':stat.st_ino,'free':True,'unlinked':False};lock.close()
out['gpu_processes']=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,used_gpu_memory','--format=csv,noheader'],text=True)
assert pathlib.Path('/proc/'+str(p['cuda']['protected_pid'])).exists()
assert p['cuda']['protected_pid'] in {int(line.split(',')[0].strip()) for line in out['gpu_processes'].splitlines() if line.strip()}
out.update({'protected_service_present_on_gpu':True,'execution_closed':True,'strict_zero_cleanup':True,'checkpoints_unchanged':True,'measurement_counts':{label:64 for label in p['candidates']},'result_sha256':sha(run/'result.json'),'original_strict_parity_gate_passed':result['original_strict_parity_gate_passed'],'quality_certified':False,'promotion_allowed':False})
print(json.dumps(out))
'''.replace('PROTOCOL_SHA', repr(PROTOCOL_SHA)).replace('PROTOCOL', repr(json.dumps(protocol)))
    result = subprocess.run(['ssh', *OPTS, 'ubuntu@192.222.58.253',
                             'python3 -c ' + shlex.quote(code)],
                            check=True, capture_output=True, text=True, timeout=180)
    observed = json.loads(result.stdout)
    with (ROOT / 'completion-observations-v1.json').open('x') as stream:
        json.dump(observed, stream, indent=2, sort_keys=True)
        stream.write('\n')
    print(json.dumps(observed, indent=2))


if __name__ == '__main__':
    main()
