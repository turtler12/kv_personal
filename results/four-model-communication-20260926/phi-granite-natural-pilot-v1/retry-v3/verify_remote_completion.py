"""Require successful lifecycle, strict cleanup, and physical endpoint bindings."""
from pathlib import Path
import hashlib
import json
import shlex
import subprocess

ROOT = Path(__file__).resolve().parent
PROTOCOL_SHA = '947255dac3ad5fbb9eed0d5b20a54a962b4a4143b247da20143535ade9a02817'
OPTS = ['-o', 'BatchMode=yes', '-o', 'ConnectTimeout=8', '-o', 'StrictHostKeyChecking=yes',
        '-o', 'ServerAliveInterval=15', '-o', 'ServerAliveCountMax=2']


def main():
    protocol_bytes = (ROOT / 'protocol-h100-v3.json').read_bytes()
    assert hashlib.sha256(protocol_bytes).hexdigest() == PROTOCOL_SHA
    protocol = json.loads(protocol_bytes)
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
remote_protocol=pathlib.Path(p['code']['driver']['path']).parent/'protocol-h100-v3.json'
assert sha(remote_protocol)==protocol_sha
exit_record=obj(root/'run-v1.exit.json')
launch=obj(root/'run-v1.launch.json')
assert set(launch)=={'pid','monitor_pid','unix','command','protocol_sha256'}
assert set(exit_record)=={'pid','monitor_pid','started_unix','finished_unix','returncode','error','driver_running','protocol_sha256','quality_certified'}
assert all(isinstance(launch[name],int) and not isinstance(launch[name],bool) and launch[name]>0 for name in ['pid','monitor_pid'])
assert isinstance(launch['unix'],(int,float)) and not isinstance(launch['unix'],bool) and launch['unix']>0
assert launch['command']==['/home/ubuntu/model-mesh-20260926/runtime/bin/python','-u',p['code']['driver']['path'],'--protocol',str(remote_protocol),'--protocol-sha256',protocol_sha]
assert exit_record['returncode']==0 and exit_record['error'] is None and exit_record['driver_running'] is False
assert exit_record['protocol_sha256']==launch['protocol_sha256']==protocol_sha
assert exit_record['pid']==launch['pid'] and exit_record['monitor_pid']==launch['monitor_pid']
assert exit_record['quality_certified'] is False
assert exit_record['started_unix']==launch['unix'] and exit_record['started_unix']<=exit_record['finished_unix']
assert not any((run/name).exists() for name in ['FAILED.json','source/stage-error.json','recipient/stage-error.json','initialization_scratch/stage-error.json'])
result=obj(run/'result.json');work=obj(run/'WORK-COMPLETE.json');done=obj(run/'DONE.json')
assert set(result)=={'schema','updates','source_captures','initialization_cases','scratch_updates','validation_cases_per_endpoint','post_update_lifetime_barriers','post_update_lifetime_barrier','memory_lifetime_probe_acceptance_sha256','protocol_sha256','quality_certified','promotion_allowed'}
assert result['schema']=='phi-granite-natural-pilot-result/v3'
assert set(work)=={'unix','pid','result_sha256','protocol_sha256','quality_certified','promotion_allowed'}
assert set(done)=={'result_sha256','protocol_sha256','driver_pid','exit_code','lock_released','quality_certified'}
assert work['pid']==launch['pid']
assert result['promotion_allowed'] is False and work['promotion_allowed'] is False
assert isinstance(work['unix'],(int,float)) and not isinstance(work['unix'],bool) and launch['unix']<=work['unix']<=exit_record['finished_unix']
result_sha=sha(run/'result.json')
for row in [result,work,done]:
 assert row['protocol_sha256']==protocol_sha and row['quality_certified'] is False
assert work['result_sha256']==done['result_sha256']==result_sha
assert done['exit_code']==0 and done['lock_released'] is True and done['driver_pid']==launch['pid']
assert result['source_captures']==160 and result['updates']==128
assert result['post_update_lifetime_barriers']==128
assert result['post_update_lifetime_barrier']==p['post_update_lifetime_barrier']['sequence']
assert result['memory_lifetime_probe_acceptance_sha256']==p['memory_lifetime_probe_acceptance']['sha256']
assert result['initialization_cases']==16 and result['scratch_updates']==1 and result['validation_cases_per_endpoint']==32
strict={'allocated_bytes':0,'reserved_bytes':0,'strict_zero':True}
cleanup_names=['source/cleanup.json','initialization_scratch/cleanup.json','recipient/cleanup.json']
for name in cleanup_names:assert obj(run/name)==strict,name
out={'unix':time.time(),'protocol_sha256':protocol_sha,'exit':exit_record,'owned_processes':{},'cleanup_verified':cleanup_names}
for name in ['pid','monitor_pid']:
 pid=launch[name]
 out['owned_processes'][name]={'pid':pid,'absent':not pathlib.Path('/proc/'+str(pid)).exists()}
assert all(row['absent'] for row in out['owned_processes'].values())
lock=pathlib.Path(p['lock']['path']).open('r+')
stat=os.fstat(lock.fileno())
assert (stat.st_dev,stat.st_ino)==(p['lock']['device'],p['lock']['inode'])
fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
out['persistent_lock']={'device':stat.st_dev,'inode':stat.st_ino,'free':True,'unlinked':False}
lock.close()
out['checkpoints']=[]
directory=run/'recipient/training'
assert {path.name for path in directory.glob('step-*.pt')}=={'step-00000.pt','step-00128.pt'}
assert {path.name for path in directory.glob('step-*.json')}=={'step-00000.json','step-00128.json'}
for step in [0,128]:
 directory=run/'recipient/training'
 stem='step-%05d'%step
 record=obj(directory/(stem+'.json'))
 path=directory/(stem+'.pt')
 assert set(record)=={'path','bytes','sha256'} and record['path']==str(path)
 assert path.is_file() and not path.is_symlink()
 assert path.stat().st_size==record['bytes'] and sha(path)==record['sha256']
 out['checkpoints'].append(record)
assert len(out['checkpoints'])==2
checkpoints={'0':out['checkpoints'][0],'128':out['checkpoints'][1]}
summary=obj(directory/'training-summary.json')
assert summary['checkpoints']==checkpoints and summary['sole_evaluation_step']==128
assert summary['quality_certified'] is False and summary['promotion_allowed'] is False
barrier=obj(directory/'ENDPOINT-FROZEN.json')
assert set(barrier)=={'unix','checkpoint','quality_certified','validation_outcomes_observed'}
assert barrier['checkpoint']==checkpoints['128'] and barrier['quality_certified'] is False
assert barrier['validation_outcomes_observed'] is False
assert isinstance(barrier['unix'],(int,float)) and not isinstance(barrier['unix'],bool) and launch['unix']<=barrier['unix']<=work['unix']
recipient=obj(run/'recipient/result.json')
assert set(recipient)=={'models_frozen','source_files_unchanged','results','quality_certified','promotion_allowed'}
assert recipient['models_frozen'] is True and recipient['source_files_unchanged'] is True
assert recipient['quality_certified'] is False and recipient['promotion_allowed'] is False
assert set(recipient['results'])=={'parent','endpoint'}
for label,step in [('parent','0'),('endpoint','128')]:
 evaluation=recipient['results'][label]
 assert set(evaluation)=={'rows','checkpoint','measurements'} and evaluation['rows']==32
 assert evaluation['checkpoint']==checkpoints[step]
 measurement=evaluation['measurements'];measurement_path=pathlib.Path(measurement['path'])
 assert set(measurement)=={'path','bytes','sha256'} and measurement_path.is_file() and not measurement_path.is_symlink()
 assert measurement_path.stat().st_size==measurement['bytes'] and sha(measurement_path)==measurement['sha256']
out['gpu_processes']=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,used_gpu_memory','--format=csv,noheader'],text=True)
out['protected_service_present']=pathlib.Path('/proc/'+str(p['cuda']['protected_pid'])).exists()
assert out['protected_service_present']
gpu_pids={int(line.split(',')[0].strip()) for line in out['gpu_processes'].splitlines() if line.strip()}
assert p['cuda']['protected_pid'] in gpu_pids
out['protected_service_present_on_gpu']=True
out['execution_closed']=True
out['quality_certified']=False
print(json.dumps(out))
'''.replace('PROTOCOL_SHA', repr(PROTOCOL_SHA)).replace('PROTOCOL', repr(json.dumps(protocol)))
    result = subprocess.run(['ssh', *OPTS, 'ubuntu@192.222.52.111', 'python3 -c ' + shlex.quote(code)],
                            check=True, capture_output=True, text=True, timeout=180)
    observed = json.loads(result.stdout)
    with (ROOT / 'completion-observations-v1.json').open('x') as stream:
        json.dump(observed, stream, indent=2, sort_keys=True)
        stream.write('\n')
    print(json.dumps(observed, indent=2))


if __name__ == '__main__':
    main()
