"""Read-only closure; unrelated GPU owners do not invalidate owned-job cleanup."""

import json
from pathlib import Path

import operate


ROOT = Path(__file__).resolve().parent


def main() -> None:
    _, manifest_sha, _, protocol_sha = operate._local_bundle("h100")
    installed = operate._verify_remote("h100", manifest_sha)
    local = ROOT / "retrieved-v1/h100"
    receipt = json.loads((local / "retrieval-receipt.json").read_text())
    expected = receipt["files"]
    for name, binding in expected.items():
        path = local / name
        assert path.is_file() and not path.is_symlink()
        assert path.stat().st_size == binding["bytes"]
        assert operate._sha256(path) == binding["sha256"]
    script = r'''
import fcntl, hashlib, json, os, pathlib, subprocess, sys, time
root=pathlib.Path(sys.argv[1]); protocol_sha=sys.argv[2]; expected=json.loads(sys.argv[3])
def read(p): return json.loads(p.read_text())
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
protocol_path=root/'code-v1/protocol-h100-v1.json'
assert sha(protocol_path)==protocol_sha
p=read(protocol_path); run=pathlib.Path(p['output']); parent=run.parent
for name,binding in expected.items():
 path=parent/name
 assert not path.is_symlink() and path.is_file()
 assert path.stat().st_size==binding['bytes'] and sha(path)==binding['sha256'],name
exit_state=read(parent/'exit.json'); launch=read(parent/'launch.json')
assert exit_state['returncode']==0 and not exit_state['timed_out']
assert not exit_state['signals_received'] and not (run/'FAILED.json').exists()
done=read(run/'DONE.json'); result=read(run/'result.json')
assert sha(run/'result.json')==done['result_sha256']
flags=('quality_certified','qualification_allowed','route_qualified','promotion_allowed','winner_selected')
for item in (read(run/'RUN.json'),done,result):
 assert item['protocol_sha256']==protocol_sha and all(item[k] is False for k in flags)
cleanups=[]; telemetry=[]
for path in sorted(run.glob('*-cleanup.json')):
 c=read(path)
 assert c['strict_zero'] and c['allocated_bytes']==c['reserved_bytes']==0 and c['cleanup_error'] is None
 cleanups.append(path.name)
for path in sorted(run.glob('*-memory-summary.json')):
 m=read(path)
 assert m['within_process_ceiling'] and m['error'] is None
 assert m['peak_own_bytes']<=p['process_ceiling_bytes']
 telemetry.append({'file':path.name,'peak_own_bytes':m['peak_own_bytes'],'samples':m['samples']})
assert len(cleanups)==len(telemetry)==4
for key in ('pid','monitor_pid'):
 try: os.kill(launch[key],0)
 except ProcessLookupError: pass
 else: raise RuntimeError('owned process still exists: '+str(launch[key]))
lock=pathlib.Path(p['lock']['path'])
with lock.open('r+') as handle:
 st=os.fstat(handle.fileno())
 assert (st.st_dev,st.st_ino)==(p['lock']['device'],p['lock']['inode'])
 try: fcntl.flock(handle.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
 except BlockingIOError: lock_free=False
 else:
  lock_free=True
  fcntl.flock(handle.fileno(),fcntl.LOCK_UN)
os.kill(p['protected_pid'],0)
gpu=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,used_gpu_memory','--format=csv,noheader,nounits'],text=True,timeout=10)
rows=[x.split(',') for x in gpu.strip().splitlines()]
owners=[int(row[1]) for row in rows if row[0].strip()==p['gpu_uuid']]
assert p['protected_pid'] in owners
assert launch['pid'] not in owners and launch['monitor_pid'] not in owners
unrelated=sorted(set(owners)-{p['protected_pid']})
print(json.dumps({'schema':'granite-precision-physical-completion/v1','unix':time.time(),
 'protocol_sha256':protocol_sha,'result_sha256':done['result_sha256'],
 'metadata_files':len(expected),'metadata_bytes':sum(x['bytes'] for x in expected.values()),
 'remote_metadata_matches_local':True,'cleanups':cleanups,'strict_zero_cleanup':True,
 'memory_monitors':telemetry,'owned_pids_absent':launch,'lock_free_observed':lock_free,
 'lock_device':st.st_dev,'lock_inode':st.st_ino,'protected_service_present':True,
 'unrelated_gpu_pids_observed_and_preserved':unrelated,'gpu_processes':gpu,'exit':exit_state,
 'resource_admission_for_new_job':False,**{k:False for k in flags}},sort_keys=True))
'''
    observation = operate._remote_python(
        "h100", script, [str(operate.REMOTE_ROOT), protocol_sha, json.dumps(expected)], timeout=120
    )
    result = json.loads(observation.stdout)
    result["installed_payload_verification"] = installed
    path = ROOT / "completion-observations-v1.json"
    with path.open("x") as handle:
        json.dump(result, handle, indent=2, sort_keys=True)
        handle.write("\n")
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
