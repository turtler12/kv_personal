#!/usr/bin/env python3
"""Fail-closed one-H200 launcher for the fixed 32-row MATH-500 promotion screen.

The runner is local-only. It validates the immutable screen and source/config pins,
requires an explicitly identified idle H200 and protected Jupyter supervisor, rejects
active native or mapped provider recovery work, and runs at most one stage per call.
The actual stage harness is an immutable local executable supplied with the bundle.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import subprocess
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from campaigns.qwen38_flagship_hillclimb_20261122.math500_promotion_screen import (
    check_credentials_absent,
    validate_plan,
    verify_source_commit,
)

SCREEN_RELATIVE = "campaigns/qwen38_flagship_hillclimb_20261122/math500-promotion-screen-20261124.json"
SCREEN_SHA256 = "d90685a6101dfed6f6deb72cfccf423efcf9e0697e213373907a2593cb2b3220"
SOURCE_COMMIT = "cacdf71c8836bcde1f2d0757e7ebe75fa0f02b08"
EXPECTED_GPU_MEMORY_MIB = 140_000
STAGE_ORDER = ("formatting", "thinking", "math_map")
PROTECTED_JUPYTER_PREFIX = ("/usr/local/bin/python", "/usr/local/bin/jupyter-lab")
RECOVERY_MARKERS = (
    "execute_native_offload_plan.py", "execute_native_tp2_h200_plan.py",
    "execute_mapped_offload_plan.py", "qwen38-aux-b-supervisor.py",
)
PINNED_FILES = {
    "configs/models/qwen3.8-27b.toml": "31f810e15bd7135a2179b067a9378c31fbd4d755d7ba58194530500685b826d6",
    "configs/models/qwen3.5-4b.toml": "b8fb585545a80a09ee1dbfcd830309bc55b6ae39a26963f0607962c529295ae1",
    "configs/pairs/qwen3.5-4b__qwen3.8-27b.toml": "be6414db833faac957b7f20692126d00f88084cea982d5928e89a716c304ed62",
    "configs/recipes.toml": "b857dcc197dccedafd3f4f8a6632c0c96cc01ccbf765a441f2f8bcd324454125",
    "campaigns/qwen38_flagship_hillclimb_20261122/exact_id_recovery.py": "2102adc1b2903d8cfc71f5ee35f12c0e56d04d71ef2224d032d33131a00ecb38",
}
MODEL_SPECS = {
    "source": {"name": "qwen3.5-4b", "revision": "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"},
    "receiver": {"name": "qwen3.8-27b", "revision": "1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0"},
    "pair": "qwen3.5-4b__qwen3.8-27b",
    "generic_map": "sup1k_s2_tok",
    "math_map": "task_math500_t1024",
}

class GuardError(RuntimeError):
    pass

def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()

def run_text(argv: Sequence[str], *, cwd: Path | None = None) -> str:
    try:
        return subprocess.run(argv, cwd=cwd, check=True, text=True, capture_output=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError) as exc:
        raise GuardError(f"command failed: {' '.join(argv)}: {exc}") from exc

def assert_source_immutable(repo: Path) -> dict[str, str]:
    pins = {SCREEN_RELATIVE: SCREEN_SHA256, **PINNED_FILES}
    for relative, expected in pins.items():
        path = repo / relative
        if not path.is_file() or path.is_symlink() or sha256_file(path) != expected:
            raise GuardError(f"immutable source pin mismatch: {relative}")
    verify_source_commit(SOURCE_COMMIT, repo=repo)
    return pins

def load_screen(repo: Path) -> tuple[dict[str, Any], tuple[str, ...]]:
    plan = json.loads((repo / SCREEN_RELATIVE).read_text())
    ids = tuple(validate_plan(plan, repo=repo))
    if len(ids) != 32 or tuple(stage["name"] for stage in plan["stages"]) != STAGE_ORDER:
        raise GuardError("screen population or stage order changed")
    return plan, ids

def assert_gpu(expected_uuid: str, max_used_mib: int, max_utilization: int) -> dict[str, Any]:
    query = "uuid,name,memory.total,memory.used,utilization.gpu"
    lines = run_text(("nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader,nounits")).splitlines()
    if len(lines) != 1:
        raise GuardError(f"expected exactly one visible GPU, found {len(lines)}")
    fields = [field.strip() for field in lines[0].split(",")]
    if len(fields) != 5:
        raise GuardError("malformed nvidia-smi GPU row")
    uuid, name = fields[:2]
    total, used, utilization = map(int, fields[2:])
    if uuid != expected_uuid or "H200" not in name.upper() or total < EXPECTED_GPU_MEMORY_MIB:
        raise GuardError(f"H200 identity/capacity mismatch: {uuid} {name} {total} MiB")
    if used > max_used_mib or utilization > max_utilization:
        raise GuardError(f"GPU is not idle: used={used} MiB utilization={utilization}%")
    apps = run_text(("nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"))
    if apps:
        raise GuardError(f"GPU has active compute processes: {apps.splitlines()[:3]}")
    return {"uuid": uuid, "name": name, "memory_total_mib": total, "memory_used_mib": used, "utilization_pct": utilization}

def process_argv(proc_root: Path, pid: int) -> tuple[str, ...]:
    try:
        raw = (proc_root / str(pid) / "cmdline").read_bytes()
    except OSError:
        return ()
    return tuple(part.decode(errors="replace") for part in raw.rstrip(b"\0").split(b"\0") if part)

def load_protected(path: Path) -> tuple[int, tuple[str, ...]]:
    try:
        value = json.loads(path.read_text())
        pid, argv = value["pid"], tuple(value["argv"])
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise GuardError(f"invalid protected-Jupyter declaration: {exc}") from exc
    if set(value) != {"pid", "argv"} or not isinstance(pid, int) or argv[:2] != PROTECTED_JUPYTER_PREFIX:
        raise GuardError("protected Jupyter declaration must pin exact pid/argv and canonical prefix")
    return pid, argv

def assert_process_policy(protected: tuple[int, tuple[str, ...]], proc_root: Path = Path("/proc")) -> dict[str, Any]:
    protected_pid, expected = protected
    observed = process_argv(proc_root, protected_pid)
    if observed != expected:
        raise GuardError("protected Jupyter supervisor pid/argv changed")
    conflicts: list[dict[str, Any]] = []
    for entry in proc_root.iterdir():
        if not entry.name.isdigit() or int(entry.name) in {os.getpid(), protected_pid}:
            continue
        argv = process_argv(proc_root, int(entry.name))
        joined = " ".join(argv)
        if any(marker in joined for marker in RECOVERY_MARKERS):
            conflicts.append({"pid": int(entry.name), "argv": list(argv)})
        elif "jupyter" in joined.lower() or "ipykernel" in joined.lower():
            raise GuardError(f"unexpected Jupyter/ipykernel process: pid={entry.name}")
    if conflicts:
        raise GuardError(f"active native or mapped provider recovery process exists: {conflicts[:3]}")
    return {"pid": protected_pid, "argv": list(expected)}

def assert_recovery_locks_absent(paths: Sequence[Path]) -> None:
    active = [str(path) for path in paths if path.exists() or path.is_symlink()]
    if active:
        raise GuardError(f"active native or mapped provider recovery lock exists: {active}")

def assert_stage(stage: str, completed: Sequence[str]) -> None:
    if stage not in STAGE_ORDER:
        raise GuardError(f"unknown stage: {stage}")
    expected = STAGE_ORDER[:STAGE_ORDER.index(stage)]
    if tuple(completed) != expected:
        raise GuardError(f"stage {stage} requires exactly completed stages {list(expected)}")

def write_new(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    except FileExistsError as exc:
        raise GuardError(f"refusing to clobber report: {path}") from exc
    with os.fdopen(fd, "w") as target:
        json.dump(value, target, indent=2, sort_keys=True)
        target.write("\n")

def stage_command(harness: Path, mode: str, stage: str, plan: Path, output_root: Path, max_items: int) -> list[str]:
    if max_items < 1 or max_items > 32:
        raise GuardError("--max-items must be between 1 and 32")
    return [sys.executable, str(harness), mode, "--stage", stage, "--plan", str(plan),
            "--output-root", str(output_root), "--max-items", str(max_items)]

def probe_authorization(
    *, stage: str, ids: Sequence[str], pins: Mapping[str, str], harness_sha256: str,
    output_root: Path, max_items: int, gpu: Mapping[str, Any],
) -> dict[str, Any]:
    """Return the immutable identity a successful probe authorizes for execution."""
    return {
        "stage": stage,
        "ids_sha256": hashlib.sha256(
            json.dumps(list(ids), separators=(",", ":")).encode()
        ).hexdigest(),
        "pins": dict(pins),
        "harness_sha256": harness_sha256,
        "output_root": str(output_root.resolve()),
        "max_items": max_items,
        "gpu_identity": {
            key: gpu[key] for key in ("uuid", "name", "memory_total_mib")
        },
    }


def validate_probe_report(path: Path, expected: Mapping[str, Any]) -> None:
    """Require a successful probe for the exact immutable execution identity."""
    try:
        probe = json.loads(path.read_text())
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise GuardError(f"invalid probe report: {exc}") from exc
    if (
        not isinstance(probe, Mapping)
        or probe.get("format") != "qwen38-math500-h200-run-report-v1"
        or probe.get("mode") != "probe-load"
        or probe.get("probe_authorization") != expected
        or probe.get("outcome") != "success"
    ):
        raise GuardError("probe report does not authorize this exact immutable stage execution")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("preflight", "probe-load", "execute", "report"))
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--stage", choices=STAGE_ORDER, required=True)
    parser.add_argument("--completed-stage", action="append", default=[])
    parser.add_argument("--gpu-uuid", required=True)
    parser.add_argument("--protected-jupyter", type=Path, required=True)
    parser.add_argument("--native-recovery-lock", type=Path, required=True)
    parser.add_argument("--mapped-recovery-lock", type=Path, required=True)
    parser.add_argument("--harness", type=Path, required=True)
    parser.add_argument("--harness-sha256", required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--max-items", type=int, default=8)
    parser.add_argument("--max-used-mib", type=int, default=1024)
    parser.add_argument("--max-utilization", type=int, default=1)
    parser.add_argument("--probe-report", type=Path)
    return parser.parse_args(argv)

def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    repo = args.repo.resolve()
    assert_stage(args.stage, args.completed_stage)
    pins = assert_source_immutable(repo)
    plan, ids = load_screen(repo)
    check_credentials_absent(plan, os.environ)
    harness = args.harness.resolve()
    if not harness.is_file() or harness.is_symlink() or sha256_file(harness) != args.harness_sha256:
        raise GuardError("stage harness missing, mutable, or SHA256-mismatched")
    assert_recovery_locks_absent((args.native_recovery_lock, args.mapped_recovery_lock))
    protected = assert_process_policy(load_protected(args.protected_jupyter))
    gpu = assert_gpu(args.gpu_uuid, args.max_used_mib, args.max_utilization)
    args.output_root.mkdir(parents=True, exist_ok=True)
    lock_path = args.output_root / ".math500-promotion-screen.lock"
    with lock_path.open("a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise GuardError("another math promotion screen runner holds the execution lock") from exc
        command = stage_command(harness, args.mode, args.stage, repo / SCREEN_RELATIVE, args.output_root, args.max_items)
        authorization = probe_authorization(
            stage=args.stage, ids=ids, pins=pins, harness_sha256=args.harness_sha256,
            output_root=args.output_root, max_items=args.max_items, gpu=gpu,
        )
        if args.mode == "execute":
            if args.probe_report is None or not args.probe_report.is_file():
                raise GuardError("execute requires an existing --probe-report")
            validate_probe_report(args.probe_report, authorization)
        if args.mode in {"probe-load", "execute"}:
            subprocess.run(command, cwd=repo, check=True, env={**os.environ, "KVT_NETWORK_FORBIDDEN": "1"})
        report = {"format": "qwen38-math500-h200-run-report-v1", "mode": args.mode, "stage": args.stage,
                  "outcome": "success", "stage_order": list(STAGE_ORDER),
                  "completed_stages": args.completed_stage, "ids": list(ids),
                  "population_n": len(ids), "source_commit": SOURCE_COMMIT, "pins": pins, "models": MODEL_SPECS,
                  "prompts": plan["prompt_provenance"], "scorer": plan["scorer_provenance"],
                  "gpu": gpu, "protected_jupyter": protected, "command": command,
                  "probe_authorization": authorization}
        write_new(args.report, report)
    return 0

if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (GuardError, subprocess.CalledProcessError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
