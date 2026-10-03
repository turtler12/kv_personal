"""Verify the failed first fitting attempt and preserve its zero-update evidence."""
from pathlib import Path
import hashlib
import json
import shlex
import subprocess

HERE = Path(__file__).resolve().parent
EXPECTED = '3e3680b043a02f7a9ebcc5185efdc47f12f6997fe97382f54685cd68dd3820ce'


def main():
    data = (HERE / 'protocol-h100-v1.json').read_bytes()
    assert hashlib.sha256(data).hexdigest() == EXPECTED
    code = '''import fcntl,hashlib,json,os,pathlib,subprocess,time
p=json.loads(PROTOCOL);expected=EXPECTED
root=pathlib.Path(p['output_root']);run=root/'run-v1'
def obj(path):
 assert path.is_file() and not path.is_symlink(),str(path)
 return json.loads(path.read_text())
def sha(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def check(record):
 assert set(record)=={'path','bytes','sha256'}
 f=pathlib.Path(record['path']);assert f.is_file() and not f.is_symlink()
 assert f.stat().st_size==record['bytes'] and sha(f)==record['sha256']
 return record
launch=obj(root/'run-v1.launch.json');ex=obj(root/'run-v1.exit.json');failure=obj(run/'FAILED.json')
assert ex['returncode']==1 and ex['driver_running'] is False and ex['quality_certified'] is False
assert launch['protocol_sha256']==ex['protocol_sha256']==expected
assert launch['pid']==ex['pid'] and launch['monitor_pid']==ex['monitor_pid']
assert launch['command']==ex['command'] and launch['started_unix']==ex['started_unix']
assert ex['started_unix']<=failure['unix']<=ex['finished_unix']
wrong=run/'recipient/training/ce_kl_cache/training/ce_kl_cache/adapter-before.json'
assert failure['error']=="[Errno 2] No such file or directory: '"+str(wrong)+"'"
assert failure['cleanup_error'] is None
assert not (run/'WORK-COMPLETE.json').exists() and not (run/'result.json').exists()
assert not list((run/'recipient').rglob('updates.jsonl'))
assert not list((run/'recipient').rglob('measurements.jsonl'))
assert not list((run/'recipient').rglob('step-*.pt'))
strict={'allocated_bytes':0,'reserved_bytes':0,'strict_zero':True}
cleanups=['source/cleanup.json','recipient/training/ce_kl_cache/cleanup.json',
 'recipient/cleanup.json','failure-final-cleanup.json']
for name in cleanups:assert obj(run/name)==strict,name
assert obj(run/'source/parameter-before.json')==obj(run/'source/parameter-after.json')
captures=obj(run/'source/captures.json');assert len(captures)==16
source_files={case_id:check(record['file']) for case_id,record in captures.items()}
check(p['starting_checkpoint'])
owned={k:{'pid':launch[k],'absent':not pathlib.Path('/proc/'+str(launch[k])).exists()} for k in ['pid','monitor_pid']}
assert all(r['absent'] for r in owned.values())
f=pathlib.Path(p['lock']['path']).open('r+');st=os.fstat(f.fileno())
assert (st.st_dev,st.st_ino)==(p['lock']['device'],p['lock']['inode'])
fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);f.close()
processes=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,used_gpu_memory','--format=csv,noheader'],text=True)
protected=p['cuda']['protected_pid'];assert pathlib.Path('/proc/'+str(protected)).exists()
assert protected in {int(line.split(',')[0]) for line in processes.splitlines() if line.strip()}
print(json.dumps({'unix':time.time(),'protocol_sha256':expected,'exit':ex,'failure':failure,
 'owned_processes':owned,'persistent_lock':{'device':st.st_dev,'inode':st.st_ino,'free':True,'unlinked':False},
 'strict_zero_cleanup_verified':cleanups,'source_captures':source_files,
 'starting_checkpoint_preserved':p['starting_checkpoint'],'training_updates':0,'evaluation_rows':0,
 'protected_service_present_on_gpu':True,'gpu_processes':processes,'quality_certified':False,
 'recipient_final_weight_manifest_available':False}))
'''.replace('PROTOCOL', repr(data.decode())).replace('EXPECTED', repr(EXPECTED))
    options = ['-o', 'BatchMode=yes', '-o', 'ConnectTimeout=8', '-o', 'StrictHostKeyChecking=yes',
               '-o', 'ServerAliveInterval=15', '-o', 'ServerAliveCountMax=2']
    result = subprocess.run(['ssh', *options, 'ubuntu@192.222.52.111',
                             'python3 -c ' + shlex.quote(code)],
                            check=True, capture_output=True, text=True, timeout=180)
    observed = json.loads(result.stdout)
    with (HERE / 'failure-completion-observations-v1.json').open('x') as stream:
        json.dump(observed, stream, indent=2, sort_keys=True)
        stream.write('\n')
    print(json.dumps({k: v for k, v in observed.items() if k not in ('failure', 'source_captures')}))


if __name__ == '__main__':
    main()
