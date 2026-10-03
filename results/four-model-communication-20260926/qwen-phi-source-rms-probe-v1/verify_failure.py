"""Verify closure of the preserved first-case RMS parity failure, read-only."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import operate
from verify_completion import _publish


SCRIPT = r"""
import fcntl, hashlib, json, os, pathlib, subprocess, sys, time
root=pathlib.Path(sys.argv[1]); wanted=sys.argv[2]
def read(path):
    if path.is_symlink() or not path.is_file(): raise RuntimeError("metadata not regular")
    return json.loads(path.read_text())
def bind(path):
    return {"path":str(path),"bytes":path.stat().st_size,"sha256":hashlib.sha256(path.read_bytes()).hexdigest()}
protocol=root/"code-v1/protocol-gh200-v1.json"
if bind(protocol)["sha256"]!=wanted: raise RuntimeError("protocol changed")
p=read(protocol); parent=pathlib.Path(p["output_root"]); run=parent/"run-v1"
if parent!=root/"attempt-v1/gh200": raise RuntimeError("output scope changed")
failed=read(run/"FAILED.json"); exit_record=read(parent/"exit.json")
launch=read(parent/"launch.json"); monitor=read(parent/"monitor-launch.json"); identity=read(run/"RUN.json")
if (failed["protocol_sha256"]!=wanted or identity["protocol_sha256"]!=wanted
    or failed["error_type"]!="SourceRMSProbeError"
    or failed["error"]!="source RMS restoration identity exceeds the frozen reconstruction tolerances"
    or exit_record["returncode"]!=1 or exit_record["timed_out"] is not False
    or exit_record["error"] is not None or exit_record["signals_received"]!=[]
    or exit_record["pid"]!=identity["pid"] or launch["pid"]!=identity["pid"]
    or launch["monitor_pid"]!=monitor["monitor_pid"]
    or monitor["output"]!=str(run)):
    raise RuntimeError("failure lifecycle changed")
for value in (failed,exit_record,launch,monitor,identity):
    if any(value.get(key) is not False for key in p["flags"]): raise RuntimeError("publication flags changed")
pids={identity["pid"],monitor["monitor_pid"]}
if len(pids)!=2 or any(type(pid) is not int or pid<=1 or pathlib.Path("/proc",str(pid)).exists() for pid in pids):
    raise RuntimeError("task process still alive or invalid")
cleanup=read(run/"source-cleanup.json")
if cleanup!={"allocated_bytes":0,"reserved_bytes":0,"strict_zero":True}: raise RuntimeError("source cleanup not strict zero")
for name in ("result.json","WORK-COMPLETE.json","source-parity.json","rms-evidence.json","progress.jsonl"):
    if (run/name).exists(): raise RuntimeError("unexpected completed/scored artifact")
if list((run/"rms").iterdir()): raise RuntimeError("unexpected RMS tensor output")
with pathlib.Path(p["lock"]["path"]).open("r") as lock:
    s=os.fstat(lock.fileno())
    if (s.st_dev,s.st_ino)!=(p["lock"]["device"],p["lock"]["inode"]): raise RuntimeError("lock identity changed")
    fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB);fcntl.flock(lock.fileno(),fcntl.LOCK_UN)
raw=subprocess.check_output(["nvidia-smi","--query-compute-apps=gpu_uuid,pid,used_gpu_memory","--format=csv,noheader,nounits"],text=True,timeout=15)
owners={int(row.split(",")[1]) for row in raw.splitlines() if row.split(",")[0].strip()==p["cuda"]["gpu_uuid"]}
if owners!={p["cuda"]["protected_pid"]}: raise RuntimeError("GPU ownership changed")
print(json.dumps({"schema":"source-rms-failed-run-closure/v1","verdict":"PASS_PRESERVED_FAILURE_AND_PHYSICAL_CLOSURE",
    "unix":time.time(),"protocol_sha256":wanted,"failure":bind(run/"FAILED.json"),"exit":bind(parent/"exit.json"),
    "source_cleanup":bind(run/"source-cleanup.json"),"task_pids_absent":sorted(pids),
    "original_lock_released":True,"protected_pid_present":p["cuda"]["protected_pid"],
    "cases_completed":0,"fits_started":False,"new_rms_files":0,"historical_tensor_files_rehashed":0,
    **p["flags"]},sort_keys=True))
"""


def main() -> None:
    output = Path(__file__).with_name("failure-physical-closure-v1.json")
    if output.exists():
        raise FileExistsError(output)
    _, manifest_sha, _, protocol_sha = operate._local_bundle("gh200")
    installed = operate._verify_remote("gh200", manifest_sha)
    response = operate._remote_python(
        "gh200", SCRIPT, [str(operate.REMOTE_ROOT), protocol_sha], timeout=120
    )
    result = json.loads(response.stdout)
    result["installed"] = installed
    result["verifier_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    _publish(output, result)
    print(json.dumps({"output": str(output), "verdict": result["verdict"]}))


if __name__ == "__main__":
    main()
