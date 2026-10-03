"""Require successful lifecycle, strict cleanup, and physical endpoint bindings."""
from pathlib import Path
import hashlib
import json
import shlex
import subprocess

ROOT = Path(__file__).resolve().parent
PROTOCOL_SHA = '42825802ad9bf54b7319ec4c20f4f7f478a624997f15ecabbf2201e669760a48'
OPTS = ['-o', 'BatchMode=yes', '-o', 'ConnectTimeout=8', '-o', 'StrictHostKeyChecking=yes',
        '-o', 'ServerAliveInterval=15', '-o', 'ServerAliveCountMax=2']


def main():
    protocol_bytes = (ROOT / 'protocol-gh200-v1.json').read_bytes()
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
remote_protocol=pathlib.Path(p['code']['driver']['path']).parent/'protocol-gh200-v1.json'
assert sha(remote_protocol)==protocol_sha
exit_record=obj(root/'run-v1.exit.json')
launch=obj(root/'run-v1.launch.json')
assert exit_record['returncode']==0 and exit_record['error'] is None and exit_record['driver_running'] is False
assert exit_record['protocol_sha256']==launch['protocol_sha256']==protocol_sha
assert exit_record['pid']==launch['pid'] and exit_record['monitor_pid']==launch['monitor_pid']
assert not (run/'FAILED.json').exists() and not (run/'recipient/stage-error.json').exists()
result=obj(run/'result.json');work=obj(run/'WORK-COMPLETE.json');done=obj(run/'DONE.json')
result_sha=sha(run/'result.json')
for row in [result,work,done]:
 assert row['protocol_sha256']==protocol_sha and row['quality_certified'] is False
assert work['result_sha256']==done['result_sha256']==result_sha
assert done['exit_code']==0 and done['lock_released'] is True and done['driver_pid']==launch['pid']
assert result['source_captures']==576 and result['updates_per_arm']==512 and result['training_arms']==2
assert result['dev_cases_per_candidate']==64 and result['evaluation_candidates']==3
strict={'allocated_bytes':0,'reserved_bytes':0,'strict_zero':True}
cleanup_names=['source/cleanup.json','recipient/cleanup.json']
cleanup_names += ['recipient/training/'+label+'/cleanup.json' for label in p['training_arms']]
for name in cleanup_names:assert obj(run/name)==strict,name
frozen=obj(run/'recipient/ENDPOINTS-FROZEN.json')
assert set(frozen['endpoints'])==set(p['training_arms']) and frozen['dev_outcomes_observed'] is False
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
for label in p['training_arms']:
 directory=run/'recipient/training'/label
 record=obj(directory/'step-00512.json')
 path=directory/'step-00512.pt'
 assert set(record)=={'path','bytes','sha256'} and record['path']==str(path)
 assert path.is_file() and not path.is_symlink()
 assert path.stat().st_size==record['bytes'] and sha(path)==record['sha256']
 assert frozen['endpoints'][label]==record
 arm=obj(directory/'ARM-COMPLETE.json')
 assert arm['arm']==label and arm['updates']==512 and arm['optimizer_deallocated'] is True
 assert arm['checkpoint']==record and arm['quality_certified'] is False and arm['promotion_allowed'] is False
 out['checkpoints'].append(record)
assert len(out['checkpoints'])==2
out['gpu_processes']=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,used_gpu_memory','--format=csv,noheader'],text=True)
out['protected_service_present']=pathlib.Path('/proc/'+str(p['cuda']['protected_pid'])).exists()
assert out['protected_service_present']
out['execution_closed']=True
out['quality_certified']=False
print(json.dumps(out))
'''.replace('PROTOCOL_SHA', repr(PROTOCOL_SHA)).replace('PROTOCOL', repr(json.dumps(protocol)))
    result = subprocess.run(['ssh', *OPTS, 'ubuntu@192.222.58.253', 'python3 -c ' + shlex.quote(code)],
                            check=True, capture_output=True, text=True, timeout=180)
    observed = json.loads(result.stdout)
    with (ROOT / 'completion-observations-v1.json').open('x') as stream:
        json.dump(observed, stream, indent=2, sort_keys=True)
        stream.write('\n')
    print(json.dumps(observed, indent=2))


if __name__ == '__main__':
    main()
