"""Collect only the one-case metadata and independently check physical closure."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
import operate  # noqa: E402


SCRIPT = r"""
import fcntl,hashlib,json,os,pathlib,stat,subprocess,sys,time
root=pathlib.Path(sys.argv[1]); installed=json.loads(sys.argv[2]); parent=root/"attempt-v2"; run=parent/"run-v1"
def bind(path):
    return {"path":str(path),"bytes":path.stat().st_size,"sha256":hashlib.sha256(path.read_bytes()).hexdigest()}
def read(path):
    if path.is_symlink() or not path.is_file(): raise RuntimeError("not regular metadata")
    return json.loads(path.read_text())
for name,want in installed.items():
    got=bind(root/name)
    if got['sha256']!=want: raise RuntimeError("diagnostic installed code changed")
protocol_path=root.parent/'code-v1/protocol-gh200-v1.json'; p=read(protocol_path)
if bind(protocol_path)['sha256']!='8730882f5a7de096f7652603c12d51c3557c88b4e48fd53485725fe6665285ea':
    raise RuntimeError("parent protocol changed")
launch=read(parent/'launch.json'); end=read(parent/'exit.json')
report=read(run/'diagnostic-report.json'); work=read(run/'WORK-COMPLETE.json'); cleanup=read(run/'cleanup.json')
if (end['returncode']!=0 or end['timed_out'] is not False or end['child_reaped'] is not True
    or end['signals_received']!=[] or end['signals_sent']!=[]
    or end['pid']!=launch['pid'] or end['monitor_pid']!=launch['monitor_pid']
    or end['diagnostic_sha256']!=installed['parity_diagnostic.py']
    or end['original_protocol_sha256']!=bind(protocol_path)['sha256']
    or end['cublas_workspace_config']!=':4096:8' or end['timeout_seconds']!=180):
    raise RuntimeError('launcher lifecycle changed')
for name in ('FAILED.json',):
    if (run/name).exists(): raise RuntimeError('failure artifact present')
if (parent/'error.json').exists(): raise RuntimeError('launcher failure present')
if (work['report']!=bind(run/'diagnostic-report.json') or work['cleanup']!=bind(run/'cleanup.json')
    or work['exit_status']!=0 or cleanup!={'allocated_bytes':0,'reserved_bytes':0,'strict_zero':True}
    or report['cases_run']!=1 or report['case_index']!=0 or report['fits_performed'] is not False
    or report['target_model_loaded'] is not False or report['model_manifest_before']!=report['model_manifest_after']
    or len(report['trace'])!=1 or report['trace'][0]['process_id']!=launch['pid']):
    raise RuntimeError('diagnostic scope or work binding changed')
for value in (launch,end,work,report,report['evidence']):
    if any(value.get(key) is not False for key in p['flags']): raise RuntimeError('publication flags changed')
pids={end['pid'],end['monitor_pid']}
if len(pids)!=2 or any(pathlib.Path('/proc',str(pid)).exists() for pid in pids): raise RuntimeError('task still alive')
for kind in ('source_identity','sample_identity'):
    saved=report[kind]; path=pathlib.Path(saved['path']); s=path.stat()
    if (path.is_symlink() or not stat.S_ISREG(s.st_mode) or not path.is_relative_to(root.parent.parent)
        or saved!={'path':str(path),'bytes':s.st_size,'device':s.st_dev,'inode':s.st_ino,'mtime_ns':s.st_mtime_ns,'sha256':saved['sha256']}):
        raise RuntimeError('historical input stat changed')
with pathlib.Path(p['lock']['path']).open('r') as lock:
    s=os.fstat(lock.fileno())
    if (s.st_dev,s.st_ino)!=(p['lock']['device'],p['lock']['inode']): raise RuntimeError('lock changed')
    fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB);fcntl.flock(lock.fileno(),fcntl.LOCK_UN)
raw=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,used_gpu_memory','--format=csv,noheader,nounits'],text=True,timeout=15)
owners={int(row.split(',')[1]) for row in raw.splitlines() if row.split(',')[0].strip()==p['cuda']['gpu_uuid']}
if owners!={25085}: raise RuntimeError('GPU owner closure changed')
files={};bindings={}
for path in sorted(parent.rglob('*')):
    if path.is_symlink(): raise RuntimeError('symlink in metadata')
    if path.is_file():
        if path.suffix not in {'.json','.log'}: raise RuntimeError('unexpected nonmetadata output')
        name=str(path.relative_to(parent)); files[name]=path.read_text(); bindings[name]=bind(path)
if len(files)!=6 or sum(len(v.encode()) for v in files.values())>2*1024*1024: raise RuntimeError('metadata scope changed')
receipt={'schema':'source-rms-parity-diagnostic-closure/v1','verdict':'PASS_ONE_CASE_PHYSICAL_CLOSURE',
    'unix':time.time(),'report':bind(run/'diagnostic-report.json'),'work':bind(run/'WORK-COMPLETE.json'),
    'exit':bind(parent/'exit.json'),'installed':installed,'task_pids_absent':sorted(pids),
    'original_lock_released':True,'protected_pid_present':25085,'strict_zero_cleanup':True,
    'historical_files_statted':2,'historical_tensor_files_rehashed':0,'contains_tensors':False,
    'files':bindings,**p['flags']}
print(json.dumps({'files':files,'closure':receipt},sort_keys=True))
"""


def main() -> None:
    destination = ROOT / "retrieved-v1"
    if destination.exists():
        raise FileExistsError(destination)
    names = ("PLAN.md", "parity_diagnostic.py", "launch_parity_v2.py")
    installed = {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in names}
    response = operate._remote_python(
        "gh200", SCRIPT,
        [str(operate.REMOTE_ROOT / "parity-diagnostic-v1"), json.dumps(installed)],
        timeout=120,
    )
    payload = json.loads(response.stdout)
    destination.mkdir()
    for name, content in payload["files"].items():
        path = destination / name
        if not path.resolve().is_relative_to(destination.resolve()):
            raise ValueError("metadata path escaped")
        path.parent.mkdir(parents=True, exist_ok=True)
        data = content.encode()
        want = payload["closure"]["files"][name]
        if len(data) != want["bytes"] or hashlib.sha256(data).hexdigest() != want["sha256"]:
            raise ValueError("metadata transport changed")
        with path.open("xb") as stream:
            stream.write(data)
    receipt = payload["closure"]
    receipt["collector_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    with (ROOT / "physical-closure-v1.json").open("x") as stream:
        json.dump(receipt, stream, indent=2, sort_keys=True)
        stream.write("\n")
    print(json.dumps({"verdict": receipt["verdict"], "files": len(receipt["files"]),
                      "bytes": sum(v["bytes"] for v in receipt["files"].values())}))


if __name__ == "__main__":
    main()
