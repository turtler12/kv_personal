"""Check exited owned processes, released persistent lock, and endpoint bytes."""
from pathlib import Path
import json
import shlex
import subprocess

ROOT = Path(__file__).resolve().parent
OPTS = ['-o', 'BatchMode=yes', '-o', 'ConnectTimeout=8', '-o', 'StrictHostKeyChecking=yes']


def main():
    protocol = json.loads((ROOT / 'protocol-gh200-v1.json').read_text())
    code = '''import fcntl,hashlib,json,os,pathlib,subprocess,time
p=json.loads(PROTOCOL)
root=pathlib.Path(p['output_root']);run=root/'run-v1'
exit_record=json.loads((root/'run-v1.exit.json').read_text())
launch=json.loads((root/'run-v1.launch.json').read_text())
out={'unix':time.time(),'exit':exit_record,'owned_processes':{}}
for name in ['pid','monitor_pid']:
 pid=launch[name]
 out['owned_processes'][name]={'pid':pid,'absent':not pathlib.Path('/proc/'+str(pid)).exists()}
lock=pathlib.Path(p['lock']['path']).open('r+')
stat=os.fstat(lock.fileno())
assert (stat.st_dev,stat.st_ino)==(p['lock']['device'],p['lock']['inode'])
fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
out['persistent_lock']={'device':stat.st_dev,'inode':stat.st_ino,'free':True,'unlinked':False}
lock.close()
out['checkpoints']=[]
for step in [0,1024,2048]:
 record_path=run/'recipient'/'training'/('step-%05d.json'%step)
 if not record_path.exists():continue
 record=json.loads(record_path.read_text());path=pathlib.Path(record['path'])
 digest=hashlib.sha256()
 with path.open('rb') as stream:
  for block in iter(lambda:stream.read(8<<20),b''):digest.update(block)
 assert path.stat().st_size==record['bytes'] and digest.hexdigest()==record['sha256']
 out['checkpoints'].append(record)
out['gpu_processes']=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,used_gpu_memory','--format=csv,noheader'],text=True)
out['protected_service_present']=pathlib.Path('/proc/'+str(p['cuda']['protected_pid'])).exists()
assert out['protected_service_present'] and all(row['absent'] for row in out['owned_processes'].values())
print(json.dumps(out))
'''.replace('PROTOCOL', repr(json.dumps(protocol)))
    result = subprocess.run(['ssh', *OPTS, 'ubuntu@192.222.58.253', 'python3 -c ' + shlex.quote(code)],
                            check=True, capture_output=True, text=True)
    observed = json.loads(result.stdout)
    with (ROOT / 'completion-observations-v1.json').open('x') as stream:
        json.dump(observed, stream, indent=2, sort_keys=True)
        stream.write('\n')
    print(json.dumps(observed, indent=2))


if __name__ == '__main__':
    main()
