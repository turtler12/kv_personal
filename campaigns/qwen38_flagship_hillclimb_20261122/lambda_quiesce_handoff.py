#!/usr/bin/env python3
"""Prepare, and only with explicit approval execute, a guarded Lambda quiesce handoff."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shlex
import stat
import subprocess
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any

PLAN_FORMAT = "qwen38-lambda-quiesce-plan-v1"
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


def _state(host: str, port: int, parent: int, child: int, protected: int, run: Run) -> Mapping[str, Any]:
    script = (
        "import json,os,socket,subprocess,sys;ps=[int(x) for x in sys.argv[1:]];"
        "gs=subprocess.check_output(['nvidia-smi','--query-gpu=uuid','--format=csv,noheader'],text=True).splitlines();"
        "aa=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,gpu_uuid','--format=csv,noheader'],text=True).splitlines();"
        "gm={int(x.split(',',1)[0]):x.split(',',1)[1].strip() for x in aa if ',' in x};p={};"
        "[(p.update({str(i):{'ppid':int(open(f'/proc/{i}/stat').read().split()[3]),'argv':[x.decode(errors='surrogateescape') for x in open(f'/proc/{i}/cmdline','rb').read().split(b'\\0') if x],'gpu_uuid':gm.get(i)}}) if os.path.exists(f'/proc/{i}') else None) for i in ps];"
        "print(json.dumps({'hostname':socket.gethostname(),'gpu_uuids':[x.strip() for x in gs if x.strip()],'processes':p}))"
    )
    try:
        value = json.loads(_ssh(host, port, f"python3 -c {shlex.quote(script)} {parent} {child} {protected}", run))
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
    }
    state = _state(args.host, args.port, args.parent_pid, args.child_pid, args.protected_pid, run)
    processes = state.get("processes", {})
    parent, child = processes.get(str(args.parent_pid)), processes.get(str(args.child_pid))
    if not isinstance(parent, Mapping) or not isinstance(child, Mapping) or child.get("ppid") != args.parent_pid:
        raise QuiesceError("PID drift or parent/child relationship drift")
    seed["parent_argv_sha256"] = _argv_sha(parent.get("argv", []))
    seed["child_argv_sha256"] = _argv_sha(child.get("argv", []))
    _verify(state, seed)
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


def execute(args: argparse.Namespace, run: Run = subprocess.run) -> dict[str, Any]:
    if args.approve != APPROVAL:
        raise QuiesceError(f"execute requires --approve {APPROVAL}")
    if args.allow_kill:
        raise QuiesceError("KILL is refused by default and by this implementation")
    if args.receipt.exists() or args.receipt.is_symlink():
        raise QuiesceError("receipt already exists")
    plan = json.loads(args.plan.read_text())
    if plan.get("format") != PLAN_FORMAT:
        raise QuiesceError("invalid plan")
    for artifact in plan["artifacts"]:
        local = Path(artifact["local"])
        if _sha(local) != artifact["sha256"] or local.stat().st_size != artifact["bytes"]:
            raise QuiesceError("snapshot drift")
        if _remote_sha(plan["host"], plan["port"], artifact["remote"], run) != artifact["sha256"]:
            raise QuiesceError("snapshot drift")
    _verify(_state(plan["host"], plan["port"], plan["parent_pid"], plan["child_pid"], plan["protected_pid"], run), plan)
    _ssh(plan["host"], plan["port"], f"kill -TERM {plan['child_pid']}", run)
    if not _wait(plan, plan["child_pid"], args.timeout, run):
        raise QuiesceError("child did not exit; refusing KILL and leaving parent")
    _verify(
        _state(plan["host"], plan["port"], plan["parent_pid"], plan["child_pid"], plan["protected_pid"], run),
        plan,
        False,
    )
    _ssh(plan["host"], plan["port"], f"kill -TERM {plan['parent_pid']}", run)
    if not _wait(plan, plan["parent_pid"], args.timeout, run):
        raise QuiesceError("parent did not exit; refusing KILL")
    _verify(
        _state(plan["host"], plan["port"], plan["parent_pid"], plan["child_pid"], plan["protected_pid"], run),
        plan,
        False,
    )
    receipt = {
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
    fd = os.open(args.receipt, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w") as handle:
        json.dump(receipt, handle, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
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
    return result


def main(argv: Sequence[str] | None = None) -> int:
    args = parser().parse_args(argv)
    try:
        value = prepare(args) if args.mode == "prepare" else execute(args)
    except (QuiesceError, OSError, ValueError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(value, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
