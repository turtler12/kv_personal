#!/usr/bin/env python3
"""Guarded one-H200 full-GPU launcher for exact mapped LongBench2 recovery.

This wrapper performs host, checkout, root, lock, item-list, and RowLog checks,
then delegates probe-load or execute to exact_id_recovery. It never uses a
network API and never accepts credentials.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

PIN = "96cbff08e0032b2264e8892048e6ca55e8e62ab0"
RESULT_KEY = "640dc53e1d51a76b"
RECOVERY_MODULE = "campaigns.qwen38_flagship_hillclimb_20261122.exact_id_recovery"
SUPERVISOR_PREFIX = ("/usr/local/bin/python", "/usr/local/bin/jupyter-lab")

class GuardError(RuntimeError):
    pass

def run_text(argv: Sequence[str], *, cwd: Path | None = None) -> str:
    try:
        return subprocess.run(argv, cwd=cwd, check=True, text=True, capture_output=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError) as exc:
        raise GuardError(f"command failed: {' '.join(argv)}: {exc}") from exc

def resolved(path: Path) -> Path:
    return path.expanduser().resolve(strict=False)

def assert_pin(repo: Path) -> str:
    head = run_text(("git", "rev-parse", "HEAD"), cwd=repo)
    status = subprocess.run(("git", "merge-base", "--is-ancestor", PIN, head), cwd=repo).returncode
    if status != 0:
        raise GuardError(f"checkout {head} does not descend from required pin {PIN}")
    return head

def load_ids(path: Path) -> tuple[str, ...]:
    try:
        value = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise GuardError(f"cannot read ordered ID list {path}: {exc}") from exc
    if not isinstance(value, list) or not value or any(not isinstance(x, str) or not x for x in value):
        raise GuardError("ordered ID list must be a nonempty JSON array of nonempty strings")
    if len(set(value)) != len(value):
        raise GuardError("ordered ID list repeats an ID")
    return tuple(value)

def lock_ids(path: Path, eval_id: str) -> tuple[str, ...]:
    try:
        doc = json.loads(path.read_text())
        rows = doc["evals"][eval_id]["items"]
    except (OSError, json.JSONDecodeError, KeyError, TypeError) as exc:
        raise GuardError(f"cannot read item lock entry {eval_id}: {exc}") from exc
    ids = tuple(row.get("id") for row in rows if isinstance(row, dict))
    if len(ids) != len(rows) or any(not isinstance(x, str) or not x for x in ids):
        raise GuardError("item lock has malformed IDs")
    return ids

def assert_ordered_subset(requested: Sequence[str], canonical: Sequence[str]) -> None:
    positions = {item_id: i for i, item_id in enumerate(canonical)}
    unknown = [x for x in requested if x not in positions]
    if unknown:
        raise GuardError(f"requested IDs are absent from item lock: {unknown[:3]}")
    if list(requested) != sorted(requested, key=positions.__getitem__):
        raise GuardError("explicit ID list is not in canonical item-lock order")

def assert_chunk_exists(mode: str, chunk: int, chunk_max_items: int, item_count: int) -> int:
    if chunk_max_items < 1 or chunk_max_items > 32:
        raise GuardError("--chunk-max-items must be between 1 and 32")
    if chunk < 0:
        raise GuardError("--chunk must be nonnegative")
    chunk_count = (item_count + chunk_max_items - 1) // chunk_max_items
    if mode != "preflight" and chunk >= chunk_count:
        raise GuardError(f"--chunk {chunk} does not exist; {item_count} IDs produce {chunk_count} chunks")
    return chunk_count

def pending_first_pass_ids(requested: Sequence[str], rowlog: dict[str, Any]) -> tuple[str, ...]:
    completed = set(rowlog["rids"])
    return tuple(item_id for item_id in requested if f"{item_id}|first" not in completed)

def selected_chunk_ids(pending: Sequence[str], chunk: int, chunk_max_items: int) -> tuple[str, ...]:
    start = chunk * chunk_max_items
    return tuple(pending[start:start + chunk_max_items])

def assert_rowlog_delta(before: dict[str, Any], after: dict[str, Any],
                        allowed_ids: Sequence[str]) -> tuple[list[str], list[str]]:
    before_rids, after_rids = set(before["rids"]), set(after["rids"])
    removed = sorted(before_rids - after_rids)
    added = [rid for rid in after["rids"] if rid not in before_rids]
    if removed:
        raise GuardError(f"RowLog lost pre-existing rows: {removed[:3]}")
    allowed = {f"{item_id}|first" for item_id in allowed_ids}
    unexpected = [rid for rid in added if rid not in allowed]
    if unexpected:
        raise GuardError(f"RowLog delta contains unrequested rows: {unexpected[:3]}")
    return added, removed

def assert_roots(source_roots: Sequence[Path], hot: Path, durable: Path, result: Path) -> None:
    hot, durable, result = resolved(hot), resolved(durable), resolved(result)
    if hot == durable:
        raise GuardError("KVT_HOT and KVT_DURABLE must be distinct isolated roots")
    if result.stem != RESULT_KEY:
        raise GuardError(f"result path must preserve canonical key {RESULT_KEY}")
    if not result.is_relative_to(hot):
        raise GuardError("canonical result must be below isolated KVT_HOT")
    for source in map(resolved, source_roots):
        if (source in (hot, durable) or hot.is_relative_to(source) or durable.is_relative_to(source)
                or source.is_relative_to(hot) or source.is_relative_to(durable)):
            raise GuardError(f"output root overlaps source root: {source}")
    for root in (hot, durable):
        root.mkdir(parents=True, exist_ok=True)
    result.parent.mkdir(parents=True, exist_ok=True)

def assert_gpu(expected_uuid: str, max_memory_mib: int, max_utilization: int) -> dict[str, Any]:
    query = "uuid,name,memory.used,utilization.gpu"
    lines = run_text(("nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader,nounits")).splitlines()
    if len(lines) != 1:
        raise GuardError(f"expected exactly one visible GPU, found {len(lines)}")
    fields = [x.strip() for x in lines[0].split(",")]
    if len(fields) != 4:
        raise GuardError("unexpected nvidia-smi GPU query output")
    uuid, name, memory, utilization = fields
    if uuid != expected_uuid:
        raise GuardError(f"GPU UUID mismatch: expected {expected_uuid}, found {uuid}")
    if "H200" not in name.upper():
        raise GuardError(f"visible GPU is not an H200: {name}")
    if int(memory) > max_memory_mib or int(utilization) > max_utilization:
        raise GuardError(f"GPU is not idle: memory.used={memory} MiB utilization={utilization}%")
    apps = run_text(("nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"))
    if apps:
        raise GuardError(f"GPU has active compute processes: {apps.splitlines()[:3]}")
    return {"uuid": uuid, "name": name, "memory_used_mib": int(memory), "utilization_pct": int(utilization)}

def load_protected_check(path: Path) -> tuple[int, tuple[str, ...]]:
    try:
        value = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise GuardError(f"cannot read protected-process check {path}: {exc}") from exc
    if not isinstance(value, dict) or set(value) != {"pid", "argv"}:
        raise GuardError("protected-process check must contain exactly pid and argv")
    pid, argv = value["pid"], value["argv"]
    if not isinstance(pid, int) or isinstance(pid, bool) or pid <= 0:
        raise GuardError("protected-process pid must be a positive integer")
    if (not isinstance(argv, list) or any(not isinstance(x, str) or not x for x in argv)
            or tuple(argv[:2]) != SUPERVISOR_PREFIX):
        raise GuardError(f"protected-process argv must begin with {SUPERVISOR_PREFIX!r}")
    if any("ipykernel" in arg.lower() for arg in argv):
        raise GuardError("protected-process argv may not contain ipykernel")
    return pid, tuple(argv)

def process_argv(pid: int, proc_root: Path = Path("/proc")) -> tuple[str, ...]:
    try:
        raw = (proc_root / str(pid) / "cmdline").read_bytes()
    except FileNotFoundError as exc:
        raise GuardError(f"protected process {pid} is not alive") from exc
    except OSError as exc:
        raise GuardError(f"cannot inspect process {pid}: {exc}") from exc
    if not raw:
        raise GuardError(f"process {pid} has an empty argv")
    try:
        return tuple(part.decode("utf-8") for part in raw.rstrip(b"\0").split(b"\0"))
    except UnicodeDecodeError as exc:
        raise GuardError(f"process {pid} argv is not UTF-8") from exc

def assert_process_policy(protected: tuple[int, tuple[str, ...]],
                          proc_root: Path = Path("/proc")) -> dict[str, Any]:
    protected_pid, expected_argv = protected
    if process_argv(protected_pid, proc_root) != expected_argv:
        raise GuardError(f"protected process {protected_pid} argv changed")
    try:
        entries = list(proc_root.iterdir())
    except OSError as exc:
        raise GuardError(f"cannot enumerate processes: {exc}") from exc
    blocked: list[dict[str, Any]] = []
    for entry in entries:
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        try:
            raw = (entry / "cmdline").read_bytes()
        except FileNotFoundError:
            continue
        except OSError as exc:
            raise GuardError(f"cannot inspect process {pid}: {exc}") from exc
        if not raw:
            continue
        try:
            argv = tuple(part.decode("utf-8") for part in raw.rstrip(b"\0").split(b"\0"))
        except UnicodeDecodeError as exc:
            raise GuardError(f"process {pid} argv is not UTF-8") from exc
        if any(marker in arg.lower() for arg in argv for marker in ("jupyter", "ipykernel")):
            if pid != protected_pid or argv != expected_argv:
                blocked.append({"pid": pid, "argv": list(argv)})
    if blocked:
        raise GuardError(f"unexpected Jupyter/ipykernel processes detected: {blocked[:3]}")
    if process_argv(protected_pid, proc_root) != expected_argv:
        raise GuardError(f"protected process {protected_pid} argv changed")
    return {"pid": protected_pid, "argv": list(expected_argv)}

def rowlog_state(path: Path) -> dict[str, Any]:
    shard_paths = sorted(path.parent.glob(f"{path.stem}.shard*{path.suffix}"))
    paths = ([path] if path.exists() else []) + shard_paths
    state: dict[str, Any] = {"exists": bool(paths), "sha256": {}, "rids": []}
    seen: set[str] = set()
    for current in paths:
        raw = current.read_bytes()
        state["sha256"][str(current)] = hashlib.sha256(raw).hexdigest()
        lines = raw.splitlines()
        if not lines:
            raise GuardError(f"empty RowLog: {current}")
        try:
            header = json.loads(lines[0])["header"]
        except (json.JSONDecodeError, KeyError, TypeError) as exc:
            raise GuardError(f"invalid RowLog header: {current}: {exc}") from exc
        if header.get("result_key") != RESULT_KEY:
            raise GuardError(f"RowLog header does not preserve result key {RESULT_KEY}")
        for line in lines[1:]:
            try:
                rid = json.loads(line)["rid"]
            except (json.JSONDecodeError, KeyError, TypeError) as exc:
                raise GuardError(f"invalid RowLog row in {current}: {exc}") from exc
            if not isinstance(rid, str):
                raise GuardError(f"invalid RowLog rid: {rid!r}")
            if rid not in seen:
                state["rids"].append(rid)
                seen.add(rid)
    return state

def write_new(path: Path, value: Any) -> None:
    if path.exists() or path.is_symlink():
        raise GuardError(f"refusing to clobber output: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")

def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("preflight", "probe-load", "execute"))
    p.add_argument("--repo", type=Path, required=True)
    p.add_argument("--pipeline", type=Path, required=True)
    p.add_argument("--step-key", required=True)
    p.add_argument("--eval-id", required=True)
    p.add_argument("--item-lock", type=Path, required=True)
    p.add_argument("--ids", type=Path, required=True, help="ordered JSON string array")
    p.add_argument("--source-root", type=Path, action="append", required=True)
    p.add_argument("--hot-root", type=Path, required=True)
    p.add_argument("--durable-root", type=Path, required=True)
    p.add_argument("--result", type=Path, required=True)
    p.add_argument("--gpu-uuid", required=True)
    p.add_argument("--protected-check", type=Path, required=True,
                   help="JSON with exact allowed supervisor pid and argv")
    p.add_argument("--max-idle-memory-mib", type=int, default=1024)
    p.add_argument("--max-idle-utilization", type=int, default=1)
    p.add_argument("--chunk", type=int, default=0)
    p.add_argument("--chunk-max-items", type=int, default=16,
                   help="IDs per recovery chunk; must be between 1 and 32")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--n-shards", type=int, default=1)
    p.add_argument("--lock-file", type=Path, required=True)
    p.add_argument("--report", type=Path, required=True)
    return p

def main(argv: Sequence[str] | None = None) -> int:
    args = parser().parse_args(argv)
    repo = resolved(args.repo)
    head = assert_pin(repo)
    requested = load_ids(args.ids)
    canonical = lock_ids(args.item_lock, args.eval_id)
    assert_ordered_subset(requested, canonical)
    assert_roots(args.source_root, args.hot_root, args.durable_root, args.result)
    protected = load_protected_check(args.protected_check)
    process_before = assert_process_policy(protected)
    gpu = assert_gpu(args.gpu_uuid, args.max_idle_memory_mib, args.max_idle_utilization)
    args.lock_file.parent.mkdir(parents=True, exist_ok=True)
    lock_handle = args.lock_file.open("a+")
    try:
        fcntl.flock(lock_handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        raise GuardError(f"item lock is held: {args.lock_file}") from exc
    before = rowlog_state(args.result)
    pending = pending_first_pass_ids(requested, before)
    chunk_count = assert_chunk_exists(args.mode, args.chunk, args.chunk_max_items, len(pending))
    selected = selected_chunk_ids(pending, args.chunk, args.chunk_max_items)
    command = [sys.executable, "-m", RECOVERY_MODULE, "--pipeline", str(args.pipeline),
               "--step-key", args.step_key, "--item-lock", str(args.item_lock), "--gpus", "1x141",
               "--mapped-source-device", "cuda:0", "--receiver-devices", "cuda:0",
               "--result", str(args.result), "--explicit-missing-only",
               "--chunk-max-items", str(args.chunk_max_items), "--chunk", str(args.chunk)]
    for item_id in pending:
        command += ["--missing-id", item_id]
    if args.mode == "probe-load":
        command += ["--probe-load"]
    elif args.mode == "execute":
        command += ["--execute", "--shard", str(args.shard), "--n-shards", str(args.n_shards)]
    report: dict[str, Any] = {"format": "h200-longbench2-exact-recovery-v1", "mode": args.mode,
        "pin": PIN, "head": head, "gpu": gpu, "requested_ids": list(requested),
        "pending_ids": list(pending), "selected_chunk_ids": list(selected),
        "result_key": RESULT_KEY, "result": str(resolved(args.result)), "before": before,
        "command": command, "full_gpu": True, "receiver_cpu_offload": False,
        "protected_process_before": process_before, "chunk_count": chunk_count,
        "chunk_max_items": args.chunk_max_items}
    if args.mode != "preflight":
        env = os.environ.copy()
        env.update({"KVT_HOT": str(resolved(args.hot_root)), "KVT_DURABLE": str(resolved(args.durable_root)),
                    "CUDA_VISIBLE_DEVICES": "0", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"})
        completed = subprocess.run(command, cwd=repo, env=env, text=True, capture_output=True)
        process_after = assert_process_policy(protected)
        report.update({"returncode": completed.returncode, "stdout": completed.stdout, "stderr": completed.stderr,
                       "protected_process_after": process_after})
        if completed.returncode != 0:
            write_new(args.report, report)
            raise GuardError(f"recovery subprocess failed with {completed.returncode}; see {args.report}")
    after = rowlog_state(args.result)
    added, removed = assert_rowlog_delta(before, after, selected if args.mode == "execute" else ())
    report.update({"after": after, "rowlog_delta": {"added": added, "removed": removed}})
    write_new(args.report, report)
    print(json.dumps({"report": str(args.report), "mode": args.mode, "added": added}, sort_keys=True))
    return 0

if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except GuardError as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(2) from None
