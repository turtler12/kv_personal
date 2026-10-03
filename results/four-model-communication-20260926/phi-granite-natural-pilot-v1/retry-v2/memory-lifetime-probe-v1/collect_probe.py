"""Retrieve diagnostic metadata and verify owned-process/lock closure."""
from pathlib import Path
import hashlib
import json
import shlex
import subprocess

HERE = Path(__file__).resolve().parent
REMOTE_ROOT = '/home/ubuntu/model-mesh-20260926/phi-granite-natural-pilot-v1/retry-v2/memory-lifetime-probe-v1/attempt-v1/h100'
OPTS = ['-o', 'BatchMode=yes', '-o', 'ConnectTimeout=8', '-o', 'StrictHostKeyChecking=yes', '-o', 'ServerAliveInterval=15', '-o', 'ServerAliveCountMax=2']
CODE = '''import fcntl,hashlib,json,os,pathlib,subprocess,time
root=pathlib.Path(REMOTE_ROOT)
exit_path=root/'run-v1.exit.json'
if not exit_path.is_file():raise RuntimeError('diagnostic still running')
launch=json.loads((root/'run-v1.launch.json').read_text())
owned={k:{'pid':launch[k],'absent':not pathlib.Path('/proc/'+str(launch[k])).exists()} for k in ['pid','monitor_pid']}
assert all(r['absent'] for r in owned.values()), 'owned process remains'
protocol=json.loads((root.parent.parent/'code-v1/memory-protocol-v1.json').read_text())
lock=pathlib.Path(protocol['lock']['path']).open('r+')
stat=os.fstat(lock.fileno())
assert (stat.st_dev,stat.st_ino)==(protocol['lock']['device'],protocol['lock']['inode'])
fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
lock.close()
assert pathlib.Path('/proc/68068').exists(), 'protected service absent'
files=[]
names=['run-v1.launch.json','run-v1.exit.json','run-v1.log']
names.extend(p.relative_to(root).as_posix() for p in sorted((root/'run-v1').rglob('*')) if p.is_file() and not p.is_symlink() and p.suffix in ('.json','.jsonl'))
for name in names:
 p=root/name
 if p.exists():
  assert p.is_file() and not p.is_symlink()
  data=p.read_bytes();files.append({'path':name,'bytes':len(data),'sha256':hashlib.sha256(data).hexdigest(),'text':data.decode()})
print(json.dumps({'unix':time.time(),'owned_processes':owned,'persistent_lock':{'free':True,'device':stat.st_dev,'inode':stat.st_ino,'unlinked':False},'protected_service_present':True,'gpu_processes':subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,used_gpu_memory','--format=csv,noheader'],text=True),'files':files}))
'''.replace('REMOTE_ROOT', repr(REMOTE_ROOT))


def main():
    result = subprocess.run(['ssh', *OPTS, 'ubuntu@192.222.52.111',
                             'python3 -c ' + shlex.quote(CODE)],
                            check=True, capture_output=True, text=True, timeout=180)
    response = json.loads(result.stdout)
    destination = HERE / 'retrieved-v1'
    destination.mkdir(exist_ok=False)
    for row in response['files']:
        data = row.pop('text').encode()
        path = Path(row['path'])
        assert not path.is_absolute() and '..' not in path.parts
        assert len(data) == row['bytes'] and hashlib.sha256(data).hexdigest() == row['sha256']
        local = destination / path
        local.parent.mkdir(parents=True, exist_ok=True)
        with local.open('xb') as stream:
            stream.write(data)
    with (HERE / 'completion-retrieval-v1.json').open('x') as stream:
        json.dump(response, stream, indent=2, sort_keys=True)
        stream.write('\n')
    print(json.dumps(response))


if __name__ == '__main__':
    main()
