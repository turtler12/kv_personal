"""Preserve only bounded metadata from the failed zero-measurement screen."""
from pathlib import Path
import importlib.util
import json
import time

ROOT = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('screen_operator', ROOT / 'operate_screen.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
d = module.accepted_operator()
t = d.transport()
status = json.loads((ROOT / 'root-status-v1.json').read_text())
assert status['exit.json']['returncode'] == 1 and status['exit.json']['child_reaped'] is True
assert status.get('measurements.jsonl_rows', 0) == 0
code = r'''
import base64,fcntl,hashlib,json,os,stat,subprocess,sys
from pathlib import Path
root=Path(sys.argv[1])
expected={'monitor.log','monitor-launch.json','exit.json','error.json','run-v1/RUN.json','run-v1/primary-error.json','run-v1/runtime-controls.json','run-v1/resources.jsonl','run-v1/cleanup.json','run-v1/admission.json','run-v1/initialization-normalized.jsonl','run-v1/initialization-direct.jsonl','run-v1/initialization-proof.json','run.log','dispatch.json','launch.json'}
paths={str(p.relative_to(root)):p for p in root.rglob('*') if p.is_file() or p.is_symlink()}
assert set(paths)==expected
files={}
for name,p in sorted(paths.items()):
    fd=os.open(p,os.O_RDONLY|os.O_NOFOLLOW)
    try:
        before=os.fstat(fd);assert stat.S_ISREG(before.st_mode) and before.st_size<10485760
        with os.fdopen(fd,'rb',closefd=False) as f: raw=f.read(10485761)
        after=os.fstat(fd)
        assert (before.st_dev,before.st_ino,before.st_size,before.st_mtime_ns)==(after.st_dev,after.st_ino,after.st_size,after.st_mtime_ns)
        assert len(raw)==before.st_size
    finally:os.close(fd)
    files[name]={'bytes':len(raw),'sha256':hashlib.sha256(raw).hexdigest(),'raw_base64':base64.b64encode(raw).decode()}
assert sum(v['bytes'] for v in files.values())<10485760
exit_record=json.loads(base64.b64decode(files['exit.json']['raw_base64']))
assert exit_record['returncode']==1 and exit_record['child_reaped'] is True
pids=[exit_record['pid'],exit_record['monitor_pid']]
for pid in pids:
    try:os.kill(pid,0)
    except ProcessLookupError:pass
    else:raise RuntimeError('failed task PID still alive')
lock='/home/ubuntu/model-mesh-20260926/.counterfactual-cuda-fp32.lock'
fd=os.open(lock,os.O_RDONLY|os.O_NOFOLLOW)
try:
    st=os.fstat(fd);assert st.st_dev==64769 and st.st_ino==19190451
    fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
    fcntl.flock(fd,fcntl.LOCK_UN)
finally:os.close(fd)
owners=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name,used_memory','--format=csv,noheader'],text=True).strip()
assert owners==''
print(json.dumps({'schema':'fresh-map-screen-initialized-premeasurement-failure/v1','files':files,'task_pids_absent':sorted(pids),'lock_released':True,'gpu_owners':owners,'tensor_files_hashed':0,'tensor_files_transferred':0,'measurement_rows':0,'quality_certified':False}))
'''
d.durable(ROOT / 'failure-collection-v1.claim',d.canonical(dict(unix=time.time(),scope='16 named metadata files only; no historical tensor reads')))
r=t.remote(code,module.REMOTE+'/attempt-v1',timeout=60)
d.durable(ROOT/'failure-collection-v1.stdout',r.stdout)
d.durable(ROOT/'failure-collection-v1.stderr',r.stderr)
if r.returncode: raise RuntimeError('failed metadata collection')
v=json.loads(r.stdout)
import base64
print(json.dumps({k:v[k] for k in v if k!='files'}))
print(base64.b64decode(v['files']['run-v1/primary-error.json']['raw_base64']).decode())
