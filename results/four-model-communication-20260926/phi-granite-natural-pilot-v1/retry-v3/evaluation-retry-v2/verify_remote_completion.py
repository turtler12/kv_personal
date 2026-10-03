"""Check evaluation-only lifecycle closure and original checkpoint preservation."""
from pathlib import Path
import hashlib
import json
import shlex
import subprocess

ROOT = Path(__file__).resolve().parent
PROTOCOL_SHA = 'b37e60e2bf12ad6799929f9bb86f334ca22e38d93c9faefa8520db4a7ccf479e'
OPTS = ['-o', 'BatchMode=yes', '-o', 'ConnectTimeout=8', '-o', 'StrictHostKeyChecking=yes',
        '-o', 'ServerAliveInterval=15', '-o', 'ServerAliveCountMax=2']


def main():
    raw = (ROOT / 'evaluation-protocol-v1.json').read_bytes()
    assert hashlib.sha256(raw).hexdigest() == PROTOCOL_SHA
    code = '''import fcntl,hashlib,json,os,pathlib,subprocess,time
p=json.loads(PROTOCOL);digest=PROTOCOL_SHA
root=pathlib.Path(p['output_root']);run=root/'run-v1'
def obj(path):
 assert path.is_file() and not path.is_symlink(),str(path)
 return json.loads(path.read_text())
def sha(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for block in iter(lambda:f.read(8<<20),b''):h.update(block)
 return h.hexdigest()
def check(record,path):
 assert set(record)=={'path','bytes','sha256'} and record['path']==str(path)
 assert path.is_file() and not path.is_symlink()
 assert path.stat().st_size==record['bytes'] and sha(path)==record['sha256']
remote_protocol=pathlib.Path(p['code']['driver']['path']).parent/'evaluation-protocol-v1.json'
assert sha(remote_protocol)==digest
launch=obj(root/'run-v1.launch.json');ex=obj(root/'run-v1.exit.json')
assert ex['returncode']==0 and ex['error'] is None and ex['timed_out'] is False and ex['driver_running'] is False and ex['quality_certified'] is False
assert launch['protocol_sha256']==ex['protocol_sha256']==digest
assert launch['pid']==ex['pid'] and launch['monitor_pid']==ex['monitor_pid']
assert launch['started_unix']==ex['started_unix']<=ex['finished_unix']
command=['/home/ubuntu/model-mesh-20260926/runtime/bin/python','-u',p['code']['driver']['path'],'--protocol',str(remote_protocol),'--protocol-sha256',digest]
assert launch['command']==ex['command']==command
assert not (run/'FAILED.json').exists() and not (run/'cleanup-error.json').exists()
work=obj(run/'WORK-COMPLETE.json');result=obj(run/'result.json');run_record=obj(run/'RUN.json')
assert work['protocol_sha256']==result['protocol_sha256']==digest
assert work['pid']==run_record['pid']==launch['pid']
assert launch['started_unix']<=run_record['unix']<=work['unix']<=ex['finished_unix']
assert work['result_sha256']==sha(run/'result.json')
assert result['schema']=='phi-granite-natural-evaluation-retry-result/v2'
assert result['source_execution_failed'] is True and result['source_training_reused'] is True and result['cohort_exposed'] is True
for key in ['training_performed','capture_performed','initialization_performed','decision_authorized','qualification_allowed','quality_certified','promotion_allowed']:
 assert result[key] is False,key
assert work['qualification_allowed'] is False
assert work['quality_certified'] is False and work['promotion_allowed'] is False
assert obj(run/'cleanup.json')=={'allocated_bytes':0,'reserved_bytes':0,'strict_zero':True}
assert obj(run/'parameter-before.json')==obj(run/'parameter-after.json')
assert obj(run/'parameter-before.json')['manifest_sha256']==result['model_manifest_sha256']
assert set(result['results'])=={'parent','endpoint'}
for label,step in [('parent','0'),('endpoint','128')]:
 row=result['results'][label];checkpoint=p['source_run_artifacts']['checkpoints'][step]
 assert row['checkpoint']==checkpoint and row['rows']==32
 check(checkpoint,pathlib.Path(checkpoint['path']))
 for key,name in [('measurements','measurements.jsonl'),('memory_observations','memory-observations.jsonl')]:
  check(row[key],run/label/name)
  entries=[json.loads(line) for line in (run/label/name).read_text().splitlines() if line.strip()]
  assert len(entries)==32
 assert obj(run/label/'adapter-before.json')==obj(run/label/'adapter-after.json')
owned={key:{'pid':launch[key],'absent':not pathlib.Path('/proc/'+str(launch[key])).exists()} for key in ['pid','monitor_pid']}
assert all(row['absent'] for row in owned.values())
f=pathlib.Path(p['lock']['path']).open('r+');st=os.fstat(f.fileno())
assert (st.st_dev,st.st_ino)==(p['lock']['device'],p['lock']['inode'])
fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);f.close()
processes=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,used_gpu_memory','--format=csv,noheader'],text=True)
assert pathlib.Path('/proc/'+str(p['cuda']['protected_pid'])).exists()
assert p['cuda']['protected_pid'] in {int(line.split(',')[0]) for line in processes.splitlines() if line.strip()}
print(json.dumps({'unix':time.time(),'protocol_sha256':digest,'exit':ex,'owned_processes':owned,'persistent_lock':{'device':st.st_dev,'inode':st.st_ino,'free':True,'unlinked':False},'strict_zero_cleanup':True,'checkpoints_unchanged':True,'measurement_counts':{'parent':32,'endpoint':32},'protected_service_present_on_gpu':True,'gpu_processes':processes,'result_sha256':sha(run/'result.json'),'quality_certified':False,'qualification_allowed':False,'promotion_allowed':False}))
'''.replace('PROTOCOL_SHA', repr(PROTOCOL_SHA)).replace('PROTOCOL', repr(raw.decode()))
    result = subprocess.run(['ssh', *OPTS, 'ubuntu@192.222.52.111',
                             'python3 -c ' + shlex.quote(code)],
                            check=True, capture_output=True, text=True, timeout=180)
    observed = json.loads(result.stdout)
    with (ROOT / 'completion-observations-v1.json').open('x') as stream:
        json.dump(observed, stream, indent=2, sort_keys=True)
        stream.write('\n')
    print(json.dumps(observed, indent=2))


if __name__ == '__main__':
    main()
