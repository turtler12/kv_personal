#!/usr/bin/env python3
"""Prepare, and only with explicit approval execute, a guarded Lambda quiesce handoff."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import shlex
import stat
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any

PLAN_FORMAT = "qwen38-lambda-quiesce-plan-v2"
RECEIPT_FORMAT = "qwen38-lambda-campaign-quiesce-receipt-v1"
APPROVAL = "APPROVE-LAMBDA-MAPPED-QUIESCE"
Run = Callable[..., subprocess.CompletedProcess[str]]


class QuiesceError(RuntimeError):
    pass


def _call(argv: Sequence[str], run: Run) -> subprocess.CompletedProcess[str]:
    return run(list(argv), text=True, capture_output=True, check=False)


def _checked(argv: Sequence[str], run: Run) -> str:
    result = _call(argv, run)
    if result.returncode:
        raise QuiesceError(f"command failed ({result.returncode}): {shlex.join(argv)}")
    return result.stdout


def _ssh(host: str, port: int, command: str, run: Run) -> str:
    return _checked(["ssh", "-p", str(port), "--", host, command], run)


def _sha(path: Path) -> str:
    before = path.lstat()
    if not stat.S_ISREG(before.st_mode):
        raise QuiesceError(f"not a regular snapshot file: {path}")
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    after = path.lstat()
    if (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns) != (
        after.st_dev,
        after.st_ino,
        after.st_size,
        after.st_mtime_ns,
    ):
        raise QuiesceError(f"snapshot changed while checksumming: {path}")
    return digest.hexdigest()


def _argv_sha(argv: Sequence[str]) -> str:
    return hashlib.sha256(json.dumps(list(argv), separators=(",", ":")).encode()).hexdigest()


def _remote_sha(host: str, port: int, path: str, run: Run) -> str:
    fields = _ssh(host, port, f"sha256sum -- {shlex.quote(path)}", run).split()
    if not fields or len(fields[0]) != 64 or any(c not in "0123456789abcdef" for c in fields[0]):
        raise QuiesceError(f"invalid remote checksum: {path}")
    return fields[0]


def _state_command(parent: int, child: int, protected: int) -> str:
    script = """import json
import os
import socket
import subprocess
import sys

root = int(sys.argv[1])
wanted = {int(value) for value in sys.argv[1:]}
gpu_uuids = subprocess.check_output(
    ["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader"], text=True
).splitlines()
compute_apps = subprocess.check_output(
    ["nvidia-smi", "--query-compute-apps=pid,gpu_uuid", "--format=csv,noheader"], text=True
).splitlines()
gpu_processes = {
    int(line.split(",", 1)[0]): line.split(",", 1)[1].strip()
    for line in compute_apps
    if "," in line
}

all_processes = {}
for name in os.listdir("/proc"):
    if not name.isdigit():
        continue
    try:
        fields = open(f"/proc/{name}/stat").read().rsplit(")", 1)[1].split()
        argv = [
            value.decode(errors="surrogateescape")
            for value in open(f"/proc/{name}/cmdline", "rb").read().split(b"\\0")
            if value
        ]
        all_processes[int(name)] = {
            "ppid": int(fields[1]),
            "state": fields[0],
            "starttime": int(fields[19]),
            "argv": argv,
        }
    except (OSError, IndexError, ValueError):
        continue

descendants = set()
changed = True
while changed:
    changed = False
    for pid, process in all_processes.items():
        if process["ppid"] == root or process["ppid"] in descendants:
            if pid not in descendants:
                descendants.add(pid)
                changed = True

wanted.update(descendants)
processes = {}
for pid in wanted:
    if pid not in all_processes:
        continue
    processes[str(pid)] = {**all_processes[pid], "gpu_uuid": gpu_processes.get(pid)}

print(
    json.dumps(
        {
            "hostname": socket.gethostname(),
            "gpu_uuids": [value.strip() for value in gpu_uuids if value.strip()],
            "processes": processes,
            "descendants": sorted(descendants),
            "gpu_processes": {str(pid): uuid for pid, uuid in gpu_processes.items()},
        }
    )
)
"""
    payload = base64.b64encode(script.encode()).decode("ascii")
    launcher = f"import base64;exec(base64.b64decode({payload!r}))"
    return f"python3 -c {shlex.quote(launcher)} {parent} {child} {protected}"


def _state(host: str, port: int, parent: int, child: int, protected: int, run: Run) -> Mapping[str, Any]:
    try:
        value = json.loads(_ssh(host, port, _state_command(parent, child, protected), run))
    except json.JSONDecodeError as exc:
        raise QuiesceError("invalid remote process inspection") from exc
    if not isinstance(value, Mapping):
        raise QuiesceError("invalid remote process inspection")
    return value


def _verify(state: Mapping[str, Any], plan: Mapping[str, Any], require_tree: bool = True) -> None:
    if state.get("hostname") != plan["expected_host"]:
        raise QuiesceError("host drift")
    if state.get("gpu_uuids") != plan["gpu_uuids"]:
        raise QuiesceError("GPU UUID drift")
    processes = state.get("processes")
    if not isinstance(processes, Mapping):
        raise QuiesceError("PID drift")
    protected = processes.get(str(plan["protected_pid"]))
    if not isinstance(protected, Mapping) or protected.get("gpu_uuid") != plan["protected_uuid"]:
        raise QuiesceError("protected PID/UUID drift")
    if not require_tree:
        return
    parent = processes.get(str(plan["parent_pid"]))
    child = processes.get(str(plan["child_pid"]))
    if not isinstance(parent, Mapping) or not isinstance(child, Mapping):
        raise QuiesceError("PID drift")
    if child.get("ppid") != plan["parent_pid"]:
        raise QuiesceError("parent/child relationship drift")
    if _argv_sha(parent.get("argv", [])) != plan["parent_argv_sha256"]:
        raise QuiesceError("parent argv drift")
    if _argv_sha(child.get("argv", [])) != plan["child_argv_sha256"]:
        raise QuiesceError("child argv drift")
    if parent.get("starttime") != plan["parent_starttime"] or child.get("starttime") != plan["child_starttime"]:
        raise QuiesceError("PID identity drift")


def _inventory(state: Mapping[str, Any], plan: Mapping[str, Any], *, quiesced: bool) -> None:
    descendants = state.get("descendants")
    gpu_processes = state.get("gpu_processes")
    if not isinstance(descendants, list) or not isinstance(gpu_processes, Mapping):
        raise QuiesceError("invalid process inventory")
    expected_descendants = set() if quiesced else {plan["child_pid"]}
    if set(descendants) != expected_descendants:
        raise QuiesceError("unexpected campaign descendants")
    gpu0 = {int(pid) for pid, uuid in gpu_processes.items() if uuid == plan["gpu_uuids"][0]}
    observed_gpu0_pids = plan.get("observed_gpu0_pids")
    if not isinstance(observed_gpu0_pids, list) or any(not isinstance(pid, int) for pid in observed_gpu0_pids):
        raise QuiesceError("invalid pinned GPU0 compute inventory")
    expected_gpu0 = set() if quiesced else set(observed_gpu0_pids)
    if gpu0 != expected_gpu0:
        raise QuiesceError("unexpected GPU0 compute processes")
    protected = {int(pid) for pid, uuid in gpu_processes.items() if uuid == plan["protected_uuid"]}
    if plan["protected_pid"] not in protected:
        raise QuiesceError("protected PID/UUID drift")


def prepare(args: argparse.Namespace, run: Run = subprocess.run) -> dict[str, Any]:
    if any(path.exists() or path.is_symlink() for path in (args.snapshot_dir, args.plan)):
        raise QuiesceError("outputs must not already exist")
    seed = {
        "expected_host": args.expected_host,
        "gpu_uuids": args.gpu_uuid,
        "parent_pid": args.parent_pid,
        "child_pid": args.child_pid,
        "protected_pid": args.protected_pid,
        "protected_uuid": args.protected_uuid,
        "parent_argv_sha256": "",
        "child_argv_sha256": "",
        "parent_starttime": 0,
        "child_starttime": 0,
        "observed_gpu0_pids": [],
    }
    state = _state(args.host, args.port, args.parent_pid, args.child_pid, args.protected_pid, run)
    processes = state.get("processes", {})
    parent, child = processes.get(str(args.parent_pid)), processes.get(str(args.child_pid))
    if not isinstance(parent, Mapping) or not isinstance(child, Mapping) or child.get("ppid") != args.parent_pid:
        raise QuiesceError("PID drift or parent/child relationship drift")
    seed["parent_argv_sha256"] = _argv_sha(parent.get("argv", []))
    seed["child_argv_sha256"] = _argv_sha(child.get("argv", []))
    seed["parent_starttime"] = parent.get("starttime")
    seed["child_starttime"] = child.get("starttime")
    gpu_processes = state.get("gpu_processes")
    if not isinstance(gpu_processes, Mapping):
        raise QuiesceError("invalid process inventory")
    observed_gpu0 = sorted(int(pid) for pid, uuid in gpu_processes.items() if uuid == args.gpu_uuid[0])
    if not observed_gpu0 or not set(observed_gpu0).issubset({args.parent_pid, args.child_pid}):
        raise QuiesceError("unexpected GPU0 compute processes")
    seed["observed_gpu0_pids"] = observed_gpu0
    _verify(state, seed)
    _inventory(state, seed, quiesced=False)
    remotes = [args.base, args.shard]
    before = {path: _remote_sha(args.host, args.port, path, run) for path in remotes}
    args.snapshot_dir.mkdir()
    artifacts = []
    try:
        names = [PurePosixPath(path).name for path in remotes]
        if len(set(names)) != 2:
            raise QuiesceError("snapshot names collide")
        for remote, name in zip(remotes, names, strict=True):
            local = args.snapshot_dir / name
            _checked(["scp", "-P", str(args.port), "--", f"{args.host}:{remote}", str(local)], run)
            digest = _sha(local)
            if digest != before[remote]:
                raise QuiesceError("SCP checksum mismatch")
            artifacts.append(
                {"remote": remote, "local": str(local.resolve()), "sha256": digest, "bytes": local.stat().st_size}
            )
        after = {path: _remote_sha(args.host, args.port, path, run) for path in remotes}
        if before != after:
            raise QuiesceError("snapshot drift")
        plan = {
            "format": PLAN_FORMAT,
            "host": args.host,
            "port": args.port,
            **seed,
            "parent_argv": parent["argv"],
            "child_argv": child["argv"],
            "artifacts": artifacts,
            "remote_checksums_before": before,
            "remote_checksums_after": after,
            "restart_argv": args.restart_argv,
        }
        args.plan.write_text(json.dumps(plan, indent=2, sort_keys=True) + "\n")
        return plan
    except Exception:
        for path in args.snapshot_dir.glob("*"):
            path.unlink()
        args.snapshot_dir.rmdir()
        raise


def _alive(plan: Mapping[str, Any], pid: int, run: Run) -> bool:
    return _call(["ssh", "-p", str(plan["port"]), "--", plan["host"], f"kill -0 {pid}"], run).returncode == 0


def _wait(plan: Mapping[str, Any], pid: int, timeout: float, run: Run) -> bool:
    deadline = time.monotonic() + timeout
    while _alive(plan, pid, run):
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.1)
    return True


def _signal_exact(plan: Mapping[str, Any], pid: int, starttime: int, signal: str, run: Run) -> None:
    script = (
        "import os,signal,sys;"
        "p=int(sys.argv[1]);expected=int(sys.argv[2]);name=sys.argv[3];"
        "s=open(f'/proc/{p}/stat').read().rsplit(')',1)[1].split();"
        "assert int(s[19])==expected,'PID identity drift';"
        "os.kill(p,getattr(signal,'SIG'+name)) # exact-signal"
    )
    _ssh(plan["host"], plan["port"], f"python3 -c {shlex.quote(script)} {pid} {starttime} {signal}", run)


def _final_state(plan: Mapping[str, Any], timeout: float, run: Run) -> Mapping[str, Any]:
    deadline = time.monotonic() + timeout
    while True:
        state = _state(plan["host"], plan["port"], plan["parent_pid"], plan["child_pid"], plan["protected_pid"], run)
        _verify(state, plan, False)
        try:
            _inventory(state, plan, quiesced=True)
            return state
        except QuiesceError:
            if time.monotonic() >= deadline:
                raise
            time.sleep(0.1)


def _load_and_verify_plan(path: Path, run: Run) -> dict[str, Any]:
    plan = json.loads(path.read_text())
    if not isinstance(plan, dict) or plan.get("format") != PLAN_FORMAT:
        raise QuiesceError("invalid plan")
    artifacts = plan.get("artifacts")
    before = plan.get("remote_checksums_before")
    after = plan.get("remote_checksums_after")
    if not isinstance(artifacts, list) or not isinstance(before, Mapping) or before != after:
        raise QuiesceError("invalid plan checksum inventory")
    if len(artifacts) != 2:
        raise QuiesceError("invalid plan artifact inventory")
    seen: set[str] = set()
    for artifact in artifacts:
        if not isinstance(artifact, Mapping):
            raise QuiesceError("invalid plan artifact")
        remote = artifact.get("remote")
        local_value = artifact.get("local")
        digest = artifact.get("sha256")
        size = artifact.get("bytes")
        if (
            not isinstance(remote, str)
            or remote in seen
            or before.get(remote) != digest
            or not isinstance(local_value, str)
            or not isinstance(digest, str)
            or len(digest) != 64
            or not isinstance(size, int)
        ):
            raise QuiesceError("invalid plan artifact")
        seen.add(remote)
        local = Path(local_value)
        if _sha(local) != digest or local.stat().st_size != size:
            raise QuiesceError("snapshot drift")
        if _remote_sha(plan["host"], plan["port"], remote, run) != digest:
            raise QuiesceError("snapshot drift")
    if seen != set(before):
        raise QuiesceError("invalid plan checksum inventory")
    return plan


def _receipt(plan: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "format": RECEIPT_FORMAT,
        "outcome": "quiesced",
        "verified_at": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "host": plan["expected_host"],
        "host_gpu_uuid": plan["gpu_uuids"][0],
        "protected_gpu_uuid": plan["protected_uuid"],
        "protected_gpu_pid": plan["protected_pid"],
        "mapped_recovery_parent_pid": None,
        "mapped_recovery_child_pids": [],
        "terminated": [plan["child_pid"], plan["parent_pid"]],
        "kill_sent": False,
        "protected_pid": plan["protected_pid"],
        "protected_uuid": plan["protected_uuid"],
        "restart_argv": plan["restart_argv"],
        "restart_command": shlex.join(plan["restart_argv"]),
    }


def _write_receipt(path: Path, receipt: Mapping[str, Any]) -> None:
    if path.exists() or path.is_symlink():
        raise QuiesceError("receipt already exists")
    parent = path.parent
    if not parent.is_dir() or parent.is_symlink():
        raise QuiesceError("receipt parent must be a real existing directory")
    temporary: Path | None = None
    try:
        fd, name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=parent)
        temporary = Path(name)
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "w") as handle:
            json.dump(receipt, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.link(temporary, path)
        temporary.unlink()
        temporary = None
        directory_fd = os.open(parent, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    except FileExistsError as exc:
        raise QuiesceError("receipt already exists") from exc
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def finalize(args: argparse.Namespace, run: Run = subprocess.run) -> dict[str, Any]:
    if args.receipt.exists() or args.receipt.is_symlink():
        raise QuiesceError("receipt already exists")
    plan = _load_and_verify_plan(args.plan, run)
    state = _state(plan["host"], plan["port"], plan["parent_pid"], plan["child_pid"], plan["protected_pid"], run)
    _verify(state, plan, False)
    processes = state.get("processes")
    if not isinstance(processes, Mapping):
        raise QuiesceError("PID drift")
    if str(plan["parent_pid"]) in processes or str(plan["child_pid"]) in processes:
        raise QuiesceError("campaign PID still present")
    _inventory(state, plan, quiesced=True)
    receipt = _receipt(plan)
    _write_receipt(args.receipt, receipt)
    return receipt


def execute(args: argparse.Namespace, run: Run = subprocess.run) -> dict[str, Any]:
    if args.approve != APPROVAL:
        raise QuiesceError(f"execute requires --approve {APPROVAL}")
    if args.allow_kill:
        raise QuiesceError("KILL is refused by default and by this implementation")
    if args.receipt.exists() or args.receipt.is_symlink():
        raise QuiesceError("receipt already exists")
    plan = _load_and_verify_plan(args.plan, run)
    state = _state(plan["host"], plan["port"], plan["parent_pid"], plan["child_pid"], plan["protected_pid"], run)
    _verify(state, plan)
    _inventory(state, plan, quiesced=False)
    parent_stopped = False
    try:
        _signal_exact(plan, plan["parent_pid"], plan["parent_starttime"], "STOP", run)
        parent_stopped = True
        stopped = _state(plan["host"], plan["port"], plan["parent_pid"], plan["child_pid"], plan["protected_pid"], run)
        _verify(stopped, plan)
        _inventory(stopped, plan, quiesced=False)
        if stopped["processes"][str(plan["parent_pid"])].get("state") not in {"T", "t"}:
            raise QuiesceError("parent did not stop")
        _signal_exact(plan, plan["child_pid"], plan["child_starttime"], "TERM", run)
        if not _wait(plan, plan["child_pid"], args.timeout, run):
            raise QuiesceError("child did not exit; refusing KILL")
        _signal_exact(plan, plan["parent_pid"], plan["parent_starttime"], "TERM", run)
        _signal_exact(plan, plan["parent_pid"], plan["parent_starttime"], "CONT", run)
        parent_stopped = False
        if not _wait(plan, plan["parent_pid"], args.timeout, run):
            raise QuiesceError("parent did not exit; refusing KILL")
        _final_state(plan, args.timeout, run)
    finally:
        if parent_stopped and _alive(plan, plan["parent_pid"], run):
            _signal_exact(plan, plan["parent_pid"], plan["parent_starttime"], "CONT", run)
    receipt = _receipt(plan)
    _write_receipt(args.receipt, receipt)
    return receipt


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser()
    subs = result.add_subparsers(dest="mode", required=True)
    prep = subs.add_parser("prepare")
    for name in ("host", "expected-host", "protected-uuid", "base", "shard"):
        prep.add_argument(f"--{name}", required=True)
    prep.add_argument("--port", type=int, default=22)
    prep.add_argument("--gpu-uuid", action="append", required=True)
    prep.add_argument("--parent-pid", type=int, required=True)
    prep.add_argument("--child-pid", type=int, required=True)
    prep.add_argument("--protected-pid", type=int, default=20268)
    prep.add_argument("--snapshot-dir", type=Path, required=True)
    prep.add_argument("--plan", type=Path, required=True)
    prep.add_argument("--restart-argv", action="append", required=True)
    exe = subs.add_parser("execute")
    exe.add_argument("--plan", type=Path, required=True)
    exe.add_argument("--receipt", type=Path, required=True)
    exe.add_argument("--approve", required=True)
    exe.add_argument("--timeout", type=float, default=30)
    exe.add_argument("--allow-kill", action="store_true")
    final = subs.add_parser("finalize")
    final.add_argument("--plan", type=Path, required=True)
    final.add_argument("--receipt", type=Path, required=True)
    return result


def main(argv: Sequence[str] | None = None) -> int:
    args = parser().parse_args(argv)
    try:
        value = prepare(args) if args.mode == "prepare" else execute(args) if args.mode == "execute" else finalize(args)
    except (QuiesceError, OSError, ValueError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(value, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
