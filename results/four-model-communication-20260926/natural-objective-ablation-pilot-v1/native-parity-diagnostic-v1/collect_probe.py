"""Collect the diagnostic's metadata and six raw-logit tensors with exact hashes."""
from pathlib import Path
import hashlib
import json
import shlex
import shutil
import subprocess

HERE = Path(__file__).resolve().parent
REMOTE_ROOT = '/home/ubuntu/model-mesh-20260926/natural-objective-ablation-pilot-v1/native-parity-diagnostic-v1'
REMOTE = 'ubuntu@192.222.58.253'
OPTS = ['-o', 'BatchMode=yes', '-o', 'ConnectTimeout=8', '-o', 'StrictHostKeyChecking=yes',
        '-o', 'ServerAliveInterval=15', '-o', 'ServerAliveCountMax=2']
CODE = '''import fcntl,hashlib,json,os,pathlib,subprocess,time
root=pathlib.Path(REMOTE_ROOT)
assert (root/'run-v1.exit.json').is_file(), 'diagnostic still running'
launch=json.loads((root/'run-v1.launch.json').read_text())
exit_record=json.loads((root/'run-v1.exit.json').read_text())
protocol_bytes=(root/'code-v1/protocol-gh200-v1.json').read_bytes()
protocol=json.loads(protocol_bytes)
assert launch['protocol_sha256']==exit_record['protocol_sha256']==hashlib.sha256(protocol_bytes).hexdigest()
execution_successful=(exit_record.get('returncode')==0 and exit_record.get('error') is None and exit_record.get('timed_out') is False and exit_record.get('driver_running') is False)
owned={k:{'pid':launch[k],'absent':not pathlib.Path('/proc/'+str(launch[k])).exists()} for k in ['pid','monitor_pid']}
assert all(r['absent'] for r in owned.values()), 'owned process remains'
lock=pathlib.Path(protocol['lock']['path']).open('r+')
stat=os.fstat(lock.fileno())
assert (stat.st_dev,stat.st_ino)==(protocol['lock']['device'],protocol['lock']['inode'])
fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB);lock.close()
assert pathlib.Path('/proc/25085').exists(), 'protected service absent'
gpu_processes=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,used_gpu_memory','--format=csv,noheader'],text=True)
assert 25085 in {int(line.split(',')[0]) for line in gpu_processes.splitlines() if line.strip()}
files=[]
names=['run-v1.launch.json','run-v1.exit.json','run-v1.log']
names.extend(p.relative_to(root).as_posix() for p in sorted((root/'run-v1').rglob('*')) if p.is_file() and not p.is_symlink())
expected_tensors={'run-v1/repeat-%02d-%s.pt'%(i,kind) for i in range(1,4) for kind in ['full','cached']}
observed_tensors={name for name in names if pathlib.Path(name).suffix=='.pt'}
assert observed_tensors<=expected_tensors, 'unexpected raw tensor artifact'
if execution_successful:
 assert observed_tensors==expected_tensors, 'successful diagnostic lacks six raw logits'
 assert not (root/'run-v1/FAILED.json').exists() and not (root/'run-v1/stage-error.json').exists()
 result_path=root/'run-v1/result.json';work_path=root/'run-v1/WORK-COMPLETE.json';cleanup_path=root/'run-v1/cleanup.json'
 result=json.loads(result_path.read_text());work=json.loads(work_path.read_text());cleanup=json.loads(cleanup_path.read_text())
 result_binding=work.get('result',{})
 assert result_binding=={'path':str(result_path),'bytes':result_path.stat().st_size,'sha256':hashlib.sha256(result_path.read_bytes()).hexdigest()}
 assert work.get('strict_zero_cleanup') is True and work.get('quality_certified') is False and work.get('promotion_allowed') is False
 assert cleanup=={'allocated_bytes':0,'reserved_bytes':0,'strict_zero':True}
for name in names:
 p=root/name
 assert p.is_file() and not p.is_symlink()
 if p.suffix=='.pt':
  assert p.parent==root/'run-v1' and p.name in {'repeat-%02d-%s.pt'%(i,kind) for i in range(1,4) for kind in ['full','cached']}
 else:assert p.suffix in ('.json','.jsonl','.log')
 data=p.read_bytes();row={'path':name,'bytes':len(data),'sha256':hashlib.sha256(data).hexdigest()}
 if p.suffix!='.pt':row['text']=data.decode()
 files.append(row)
assert sum(row['bytes'] for row in files)<100*1024*1024
print(json.dumps({'unix':time.time(),'protocol_sha256':hashlib.sha256(protocol_bytes).hexdigest(),'exit':exit_record,'execution_successful':execution_successful,'raw_tensor_inventory_complete':observed_tensors==expected_tensors,'collection_only':True,'scientific_acceptance_pending':True,'owned_processes':owned,'persistent_lock':{'free':True,'device':stat.st_dev,'inode':stat.st_ino,'unlinked':False},'protected_service_present':True,'gpu_processes':gpu_processes,'files':files}))
'''.replace('REMOTE_ROOT', repr(REMOTE_ROOT))


def main():
    result = subprocess.run(['ssh', *OPTS, REMOTE, 'python3 -c ' + shlex.quote(CODE)],
                            check=True, capture_output=True, text=True, timeout=180)
    response = json.loads(result.stdout)
    assert response['protocol_sha256'] == hashlib.sha256((HERE / 'protocol-gh200-v1.json').read_bytes()).hexdigest()
    assert shutil.disk_usage(HERE).free > 2 * 1024**3
    destination = HERE / 'retrieved-v1'
    destination.mkdir(exist_ok=False)
    for row in response['files']:
        path = Path(row['path'])
        assert not path.is_absolute() and '..' not in path.parts
        local = destination / path
        local.parent.mkdir(parents=True, exist_ok=True)
        if 'text' in row:
            data = row.pop('text').encode()
            with local.open('xb') as stream:
                stream.write(data)
        else:
            partial = local.with_suffix('.partial')
            assert not partial.exists() and not local.exists()
            subprocess.run(['scp', *OPTS, REMOTE + ':' + REMOTE_ROOT + '/' + path.as_posix(), str(partial)],
                           check=True, timeout=180)
            data = partial.read_bytes()
            assert len(data) == row['bytes'] and hashlib.sha256(data).hexdigest() == row['sha256']
            partial.rename(local)
        assert local.stat().st_size == row['bytes']
        assert hashlib.sha256(local.read_bytes()).hexdigest() == row['sha256']
    with (HERE / 'completion-retrieval-v1.json').open('x') as stream:
        json.dump(response, stream, indent=2, sort_keys=True)
        stream.write('\n')
    print(json.dumps(response), flush=True)


if __name__ == '__main__':
    main()
