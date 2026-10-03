"""Read-only completion checks; reuse prior tensor closure without rehashing it."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile

import operate


REMOTE_CHECK = r"""
import fcntl, hashlib, json, math, os, pathlib, stat, subprocess, sys, time
root = pathlib.Path(sys.argv[1]); protocol_sha = sys.argv[2]
protocol_path = root / "code-v1/protocol-gh200-v1.json"
FLAGS = {key: False for key in ("quality_certified", "qualification_allowed",
    "route_qualified", "promotion_allowed", "winner_selected")}
SCHEMA = "qwen-phi-token-alignment-probe-result/v1"; CUBLAS = ":4096:8"
def read(path):
    if path.is_symlink() or not path.is_file(): raise RuntimeError("missing regular metadata: " + str(path))
    value = json.loads(path.read_text())
    if not isinstance(value, dict): raise RuntimeError("metadata is not an object")
    return value
def binding(path):
    return {"path": str(path), "bytes": path.stat().st_size,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
def exact(value, keys, label):
    if set(value) != set(keys): raise RuntimeError(label + " keys changed")
def false_flags(value, label):
    if any(value.get(key) is not False for key in FLAGS):
        raise RuntimeError(label + " publication flags changed")
if binding(protocol_path)["sha256"] != protocol_sha: raise RuntimeError("protocol changed")
p = read(protocol_path); parent = pathlib.Path(p["output_root"]); run = parent / "run-v1"
if parent != root / "attempt-v1/gh200": raise RuntimeError("output scope changed")
for marker in (run / "FAILED.json", parent / "dispatch-failed.json"):
    if marker.exists(): raise RuntimeError("failure evidence present")
dispatch = read(parent / "dispatch.json"); monitor = read(parent / "monitor-launch.json")
launch = read(parent / "launch.json"); exit_record = read(parent / "exit.json")
run_record = read(run / "RUN.json"); work = read(run / "WORK-COMPLETE.json")
exact(dispatch, {"unix", "protocol_sha256", "cublas_workspace_config", *FLAGS}, "dispatch")
exact(monitor, {"monitor_pid", "unix", "output", "cublas_workspace_config", *FLAGS}, "monitor")
exact(launch, {"pid", "monitor_pid", "started_unix", "cublas_workspace_config", *FLAGS}, "launch")
exact(exit_record, {"unix", "returncode", "timed_out", "pid", "signals_received",
                    "error", "cublas_workspace_config", *FLAGS}, "exit")
exact(run_record, {"schema", "protocol_sha256", "pid", *FLAGS}, "RUN")
exact(work, {"schema", "protocol_sha256", "result", "cleanup", "exit_status", *FLAGS}, "WORK")
for label, value in (("dispatch", dispatch), ("monitor", monitor), ("launch", launch),
                     ("exit", exit_record), ("RUN", run_record), ("WORK", work)):
    false_flags(value, label)
pid = run_record["pid"]; monitor_pid = monitor["monitor_pid"]
times = (dispatch["unix"], monitor["unix"], launch["started_unix"], exit_record["unix"])
if (run_record["schema"] != SCHEMA or run_record["protocol_sha256"] != protocol_sha
        or work["schema"] != SCHEMA or work["protocol_sha256"] != protocol_sha
        or dispatch["protocol_sha256"] != protocol_sha
        or type(pid) is not int or pid <= 1 or type(monitor_pid) is not int or monitor_pid <= 1
        or launch["pid"] != pid or exit_record["pid"] != pid
        or launch["monitor_pid"] != monitor_pid or monitor["output"] != str(run)
        or exit_record["returncode"] != 0 or exit_record["timed_out"] is not False
        or exit_record["signals_received"] != [] or exit_record["error"] is not None
        or work["exit_status"] != 0
        or any(value["cublas_workspace_config"] != CUBLAS
               for value in (dispatch, monitor, launch, exit_record))
        or any(isinstance(value, bool) or not isinstance(value, (int, float))
               or not math.isfinite(value) or value <= 0 for value in times)
        or dispatch["unix"] > monitor["unix"] or exit_record["unix"] < launch["started_unix"]):
    raise RuntimeError("terminal lifecycle changed")
pids = {pid, monitor_pid}
if len(pids) != 2: raise RuntimeError("task process inventory changed")
for task_pid in pids:
    if pathlib.Path("/proc", str(task_pid)).exists(): raise RuntimeError("task process is still alive")
result_path = run / "result.json"; cleanup_path = run / "cleanup.json"
if work["result"] != binding(result_path) or work["cleanup"] != binding(cleanup_path):
    raise RuntimeError("WORK artifact changed")
result = read(result_path); cleanup = read(cleanup_path)
false_flags(result, "result")
if (result.get("schema") != SCHEMA or result.get("protocol_sha256") != protocol_sha
        or result.get("model_loaded") is not False or result.get("training_performed") is not False):
    raise RuntimeError("model-free result scope changed")
if cleanup != {"allocated_bytes": 0, "reserved_bytes": 0, "strict_zero": True}:
    raise RuntimeError("cleanup is not strict zero")
for name, filename in (("alignment_choices", "alignment-choices.json"),
                       ("input_identities", "input-identities.json"),
                       ("admission", "admission.json")):
    if result.get(name) != binding(run / filename): raise RuntimeError("result artifact changed")
choices = read(run / "alignment-choices.json"); identities = read(run / "input-identities.json")
admission = read(run / "admission.json")
false_flags(choices, "alignment choices"); false_flags(identities, "input identities")
false_flags(admission, "admission")
exact(choices, {"schema", "created_before_target_load", "mapping", "cases", *FLAGS}, "alignment choices")
exact(identities, {"before", "after", "unchanged", *FLAGS}, "input identities")
exact(admission, {"owners", "free_bytes", "host_available_bytes", *FLAGS}, "admission")
if (choices["schema"] != "qwen-phi-token-alignment-choices/v1"
        or choices["created_before_target_load"] is not True
        or choices["mapping"] != p["mapping"]["source_layers"]
        or not isinstance(choices["cases"], list) or len(choices["cases"]) != 128):
    raise RuntimeError("alignment choice scope changed")
owners = admission["owners"]
if (not isinstance(owners, list) or len(owners) != 1
        or set(owners[0]) != {"gpu_uuid", "pid", "memory_mib"}
        or owners[0]["gpu_uuid"] != p["cuda"]["gpu_uuid"]
        or owners[0]["pid"] != p["cuda"]["protected_pid"]
        or type(owners[0]["memory_mib"]) is not int or owners[0]["memory_mib"] < 0
        or type(admission["free_bytes"]) is not int
        or admission["free_bytes"] < p["cuda"]["minimum_free_bytes"]
        or type(admission["host_available_bytes"]) is not int
        or admission["host_available_bytes"] < p["cuda"]["host_rss_ceiling_bytes"]):
    raise RuntimeError("admission evidence changed")
if identities["unchanged"] is not True or identities["before"] != identities["after"]:
    raise RuntimeError("input identity changed during run")
rows = identities["after"]
if (not isinstance(rows, list) or len(rows) != 128
        or len({row.get("case_id") for row in rows}) != 128):
    raise RuntimeError("input case inventory changed")
files = {}
for row in rows:
    exact(row, {"case_id", "source", "sample"}, "input row")
    for kind in ("source", "sample"):
        saved = row[kind]; exact(saved, {"path", "bytes", "sha256", "device", "inode", "mtime_ns"}, "input file")
        path = pathlib.Path(saved["path"])
        if not path.is_relative_to(root.parent) or path.is_symlink():
            raise RuntimeError("input path escaped task scope")
        value = path.stat()
        if not stat.S_ISREG(value.st_mode): raise RuntimeError("input is not regular")
        observed = {"path": str(path), "bytes": value.st_size, "device": value.st_dev,
                    "inode": value.st_ino, "mtime_ns": value.st_mtime_ns,
                    "sha256": saved["sha256"]}
        if saved != observed: raise RuntimeError("input stat identity changed after run")
        if path in files and files[path] != saved: raise RuntimeError("conflicting input binding")
        files[path] = saved
if len(files) != 256: raise RuntimeError("physical input file count changed")
lockpath = pathlib.Path(p["lock"]["path"])
with lockpath.open("r") as lock:
    info = os.fstat(lock.fileno())
    if info.st_dev != p["lock"]["device"] or info.st_ino != p["lock"]["inode"]:
        raise RuntimeError("persistent lock identity changed")
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
gpu = subprocess.run(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_gpu_memory",
    "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True, timeout=15)
gpu_rows = [line.split(",") for line in gpu.stdout.splitlines() if line.strip()]
selected_pids = {int(row[1].strip()) for row in gpu_rows if row[0].strip() == p["cuda"]["gpu_uuid"]}
if p["cuda"]["protected_pid"] not in selected_pids or pids & selected_pids:
    raise RuntimeError("GPU owner closure failed")
print(json.dumps({"schema": "qwen-phi-token-alignment-physical-completion/v1",
    "verdict": "PASS_PHYSICAL_AND_LIFECYCLE_CLOSURE", "unix": time.time(),
    "protocol_sha256": protocol_sha, "result": binding(result_path),
    "work": binding(run / "WORK-COMPLETE.json"), "input_identities": result["input_identities"],
    "alignment_choices": result["alignment_choices"], "admission": result["admission"],
    "input_files_statted": len(files), "historical_tensor_files_rehashed": 0,
    "task_pids_absent": sorted(pids), "original_lock_released": True,
    "strict_zero_cleanup": True, "protected_pid_present": p["cuda"]["protected_pid"],
    "selected_gpu_pids_observed": sorted(selected_pids), **FLAGS}, sort_keys=True))
"""


def _publish(path: Path, value: dict[str, object]) -> None:
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, path)
        directory = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(
            "completion output already exists; do not repeat physical checks"
        )
    _, manifest_sha, _, protocol_sha = operate._local_bundle("gh200")
    installed = operate._verify_remote("gh200", manifest_sha)
    result = operate._remote_python(
        "gh200", REMOTE_CHECK, [str(operate.REMOTE_ROOT), protocol_sha], timeout=120
    )
    receipt = json.loads(result.stdout)
    receipt["installed"] = installed
    receipt["verifier_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    _publish(args.output, receipt)
    print(json.dumps({"output": str(args.output), "verdict": receipt["verdict"]}))


if __name__ == "__main__":
    main()
