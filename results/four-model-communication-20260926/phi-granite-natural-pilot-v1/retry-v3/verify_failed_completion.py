"""Verify the failed memory-guard run is closed and both frozen checkpoints intact."""
from pathlib import Path
import hashlib
import json
import shlex
import subprocess

HERE = Path(__file__).resolve().parent
EXPECTED = '947255dac3ad5fbb9eed0d5b20a54a962b4a4143b247da20143535ade9a02817'


def main():
    data = (HERE / 'protocol-h100-v3.json').read_bytes()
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
launch=obj(root/'run-v1.launch.json');ex=obj(root/'run-v1.exit.json');failure=obj(run/'FAILED.json')
assert ex['returncode']==1 and ex['driver_running'] is False and ex['quality_certified'] is False
assert launch['protocol_sha256']==ex['protocol_sha256']==expected
assert failure['error']=='native process exceeded its memory ceiling'
assert not (run/'DONE.json').exists() and not (run/'WORK-COMPLETE.json').exists()
assert not (run/'recipient/endpoint/measurements.jsonl').exists()
assert not (run/'recipient/parameter-after.json').exists()
owned={k:{'pid':launch[k],'absent':not pathlib.Path('/proc/'+str(launch[k])).exists()} for k in ['pid','monitor_pid']}
assert all(r['absent'] for r in owned.values())
f=pathlib.Path(p['lock']['path']).open('r+');st=os.fstat(f.fileno())
assert (st.st_dev,st.st_ino)==(p['lock']['device'],p['lock']['inode'])
fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);f.close()
strict={'allocated_bytes':0,'reserved_bytes':0,'strict_zero':True}
cleanups=['source/cleanup.json','initialization_scratch/cleanup.json','recipient/cleanup.json']
for name in cleanups:assert obj(run/name)==strict,name
d=run/'recipient/training';checkpoints={}
assert {x.name for x in d.glob('step-*.pt')}=={'step-00000.pt','step-00128.pt'}
assert {x.name for x in d.glob('step-*.json')}=={'step-00000.json','step-00128.json'}
for step in [0,128]:
 stem='step-%05d'%step;record=obj(d/(stem+'.json'));pt=d/(stem+'.pt')
 assert record['path']==str(pt) and pt.is_file() and not pt.is_symlink()
 assert record['bytes']==pt.stat().st_size and record['sha256']==sha(pt)
 checkpoints[str(step)]=record
updates=[json.loads(line) for line in (d/'updates.jsonl').read_text().splitlines()]
assert len(updates)==128 and [r['step'] for r in updates]==list(range(1,129))
summary=obj(d/'training-summary.json');barrier=obj(d/'ENDPOINT-FROZEN.json')
assert summary['checkpoints']==checkpoints and summary['sole_evaluation_step']==128
assert summary['post_update_lifetime_barriers']==128
assert summary['post_update_lifetime_barrier']==p['post_update_lifetime_barrier']['sequence']
assert barrier['checkpoint']==checkpoints['128'] and barrier['validation_outcomes_observed'] is False
assert summary['quality_certified'] is False and summary['promotion_allowed'] is False and barrier['quality_certified'] is False
parent=[json.loads(line) for line in (run/'recipient/parent/measurements.jsonl').read_text().splitlines()]
assert len(parent)==21 and all(row['endpoint']=='parent' and row['checkpoint_sha256']==checkpoints['0']['sha256'] for row in parent)
processes=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,used_gpu_memory','--format=csv,noheader'],text=True)
assert pathlib.Path('/proc/'+str(p['cuda']['protected_pid'])).exists()
assert p['cuda']['protected_pid'] in {int(line.split(',')[0]) for line in processes.splitlines() if line.strip()}
print(json.dumps({'unix':time.time(),'exit':ex,'failure':failure,'owned_processes':owned,'persistent_lock':{'device':st.st_dev,'inode':st.st_ino,'free':True,'unlinked':False},'strict_zero_cleanup_verified':cleanups,'checkpoints':checkpoints,'endpoint_frozen':barrier,'updates_preserved':128,'parent_evaluation_rows':21,'endpoint_evaluation_rows':0,'protected_service_present_on_gpu':True,'gpu_processes':processes,'quality_certified':False,'training_complete':True,'evaluation_started':True,'cohort_exposed':True,'recipient_final_weight_manifest_available':(run/'recipient/parameter-after.json').exists()}))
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
    print(json.dumps({key: value for key, value in observed.items() if key != 'failure'}))


if __name__ == '__main__':
    main()
