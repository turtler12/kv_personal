"""Read-only physical closure of one completed H100 layer audit."""
import json
from pathlib import Path
import operate

ROOT=Path(__file__).resolve().parent
_manifest, manifest_sha, _archive_sha, protocol_sha = operate._local_bundle('h100')
operate._verify_remote('h100', manifest_sha)
script=r'''
import fcntl,hashlib,json,os,pathlib,signal,subprocess,sys,time
signal.alarm(900)
root=pathlib.Path(sys.argv[1]);expected_protocol=sys.argv[2]
proto_path=root/'code-v1/protocol-h100-v1.json'
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for chunk in iter(lambda:f.read(16*1024**2),b''):h.update(chunk)
 return h.hexdigest()
def read(p):return json.loads(p.read_text())
def check(binding):
 p=pathlib.Path(binding['path'])
 assert not p.is_symlink() and p.is_file()
 assert p.stat().st_size==binding['bytes'] and sha(p)==binding['sha256'],str(p)
 return p
assert sha(proto_path)==expected_protocol
p=read(proto_path);run=pathlib.Path(p['output']);parent=run.parent
exit_state=read(parent/'exit.json');launch=read(parent/'launch.json')
assert exit_state['returncode']==0 and not exit_state['timed_out']
assert not (run/'FAILED.json').exists()
done=read(run/'DONE.json');assert sha(run/'result.json')==done['result_sha256']
flags=('quality_certified','qualification_allowed','route_qualified','promotion_allowed','winner_selected')
for item in (read(run/'RUN.json'),done,read(run/'result.json')):
 assert all(item[k] is False for k in flags)
assert read(run/'model-before.json')==read(run/'model-after.json')
assert read(run/'model-after.json')['finite'] is True
for name in ('cleanup.json','recipient-release.json'):
 assert read(run/name)['strict_zero'] is True
edge=read(check(p['data']))['edges'][p['edge']]
source_bytes=sample_bytes=0
for c in edge['cases']:
 source_bytes+=check(c['capture']['file']).stat().st_size
 meta=read(run/(c['case_id']+'-capture.json'))
 assert meta['case_id']==c['case_id'] and meta['article_sha256']==c['article_sha256']
 sample=pathlib.Path(meta['samples']['path']);assert sample.parent==run/'samples'
 sample_bytes+=check(meta['samples']).stat().st_size
assert len(edge['cases'])==128
for key in ('pid','monitor_pid'):
 try:os.kill(launch[key],0)
 except ProcessLookupError:pass
 else:raise RuntimeError('owned process still exists: '+str(launch[key]))
lock=pathlib.Path(p['lock']['path'])
with lock.open('r+') as f:
 st=os.fstat(f.fileno());assert (st.st_dev,st.st_ino)==(p['lock']['device'],p['lock']['inode'])
 fcntl.flock(f.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
 fcntl.flock(f.fileno(),fcntl.LOCK_UN)
os.kill(p['protected_pid'],0)
gpu=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,used_gpu_memory','--format=csv,noheader,nounits'],text=True)
rows=[x.split(',') for x in gpu.strip().splitlines()]
assert all(int(row[1])==p['protected_pid'] for row in rows if row[0].strip()==p['gpu_uuid'])
assert any(int(row[1])==p['protected_pid'] for row in rows if row[0].strip()==p['gpu_uuid'])
print(json.dumps({'schema':'layer-audit-physical-completion/v1','unix':time.time(),'protocol_sha256':expected_protocol,'result_sha256':done['result_sha256'],'frozen_mappings_sha256':sha(run/'FROZEN-MAPPINGS.json'),'physical_source_files':128,'physical_source_bytes':source_bytes,'physical_sample_files':128,'physical_sample_bytes':sample_bytes,'source_and_sample_bindings_verified':True,'model_manifests_unchanged_and_finite':True,'strict_zero_cleanup':True,'owned_pids_absent':launch,'lock_free':True,'lock_device':st.st_dev,'lock_inode':st.st_ino,'protected_service_present':True,'gpu_processes':gpu,'exit':exit_state,**{k:False for k in flags}},sort_keys=True))
'''
result=operate._remote_python('h100',script,[str(operate.REMOTE_ROOT),protocol_sha],timeout=930)
path=ROOT/'completion-observations-v1.json'
with path.open('x') as f:f.write(result.stdout)
print(result.stdout)
