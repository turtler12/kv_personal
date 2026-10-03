"""Preserve failed evaluation closure and the two already-frozen training endpoints."""
from pathlib import Path
import hashlib
import json
import shlex
import subprocess

HERE = Path(__file__).resolve().parent
EXPECTED = '42825802ad9bf54b7319ec4c20f4f7f478a624997f15ecabbf2201e669760a48'


def main():
    data = (HERE / 'protocol-gh200-v1.json').read_bytes()
    assert hashlib.sha256(data).hexdigest() == EXPECTED
    protocol = json.loads(data)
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
assert ex['returncode']==1 and ex['driver_running'] is False
assert launch['protocol_sha256']==ex['protocol_sha256']==expected
assert 'native cached parity failed' in failure['error'] and not (run/'DONE.json').exists()
owned={k:{'pid':launch[k],'absent':not pathlib.Path('/proc/'+str(launch[k])).exists()} for k in ['pid','monitor_pid']}
assert all(r['absent'] for r in owned.values())
f=pathlib.Path(p['lock']['path']).open('r+');st=os.fstat(f.fileno())
assert (st.st_dev,st.st_ino)==(p['lock']['device'],p['lock']['inode'])
fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);f.close()
strict={'allocated_bytes':0,'reserved_bytes':0,'strict_zero':True}
cleanups=['source/cleanup.json','recipient/cleanup.json']+['recipient/training/'+a+'/cleanup.json' for a in p['training_arms']]
for name in cleanups:assert obj(run/name)==strict,name
frozen=obj(run/'recipient/ENDPOINTS-FROZEN.json');assert frozen['dev_outcomes_observed'] is False
endpoints={}
for label in p['training_arms']:
 d=run/'recipient/training'/label;r=obj(d/'step-00512.json');pt=d/'step-00512.pt'
 assert r==frozen['endpoints'][label] and r['path']==str(pt) and pt.is_file() and not pt.is_symlink()
 assert r['bytes']==pt.stat().st_size and r['sha256']==sha(pt)
 assert len((d/'updates.jsonl').read_text().splitlines())==512
 done=obj(d/'ARM-COMPLETE.json');assert done['checkpoint']==r and done['optimizer_deallocated'] is True
 endpoints[label]=r
processes=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,used_gpu_memory','--format=csv,noheader'],text=True)
assert pathlib.Path('/proc/'+str(p['cuda']['protected_pid'])).exists()
assert p['cuda']['protected_pid'] in {int(line.split(',')[0]) for line in processes.splitlines() if line.strip()}
print(json.dumps({'unix':time.time(),'exit':ex,'failure':failure,'owned_processes':owned,'persistent_lock':{'device':st.st_dev,'inode':st.st_ino,'free':True,'unlinked':False},'strict_zero_cleanup_verified':cleanups,'checkpoints':endpoints,'protected_service_present_on_gpu':True,'gpu_processes':processes,'quality_certified':False,'evaluation_complete':False}))
'''.replace('PROTOCOL', repr(json.dumps(protocol))).replace('EXPECTED', repr(EXPECTED))
    options = ['-o','BatchMode=yes','-o','ConnectTimeout=8','-o','StrictHostKeyChecking=yes',
               '-o','ServerAliveInterval=15','-o','ServerAliveCountMax=2']
    result = subprocess.run(['ssh', *options, 'ubuntu@192.222.58.253',
        'python3 -c '+shlex.quote(code)],check=True,capture_output=True,text=True,timeout=180)
    observed = json.loads(result.stdout)
    with (HERE/'failure-completion-observations-v1.json').open('x') as f:
        json.dump(observed,f,indent=2,sort_keys=True);f.write('\n')
    print(json.dumps({key:value for key,value in observed.items() if key!='failure'}))


if __name__ == '__main__':
    main()
