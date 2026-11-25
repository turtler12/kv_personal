#!/usr/bin/env python3
"""Fail-closed Lambda GPU0 runner for the fixed 32-row MATH-500 screen.

The runner never contacts Lambda or starts a remote job. Execution is authorized
only by an exact campaign-quiescence receipt and a successful probe for the exact
selected native-1x80 or mapped-offload stage identity.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from campaigns.qwen38_flagship_hillclimb_20261122 import run_h200_math500_promotion_screen as base

FORMAT = "qwen38-lambda-math500-run-report-v1"
QUIESCE_FORMAT = "qwen38-lambda-campaign-quiesce-receipt-v1"
HOST_GPU_UUID = "GPU-34d98cf2-c687-0a14-3022-4043241b60d8"
PROTECTED_GPU_UUID = "GPU-0dfc30c3-f99c-3d25-a57c-53c1e6290303"
PROTECTED_GPU_PID = 20268
PLACEMENTS = ("native-1x80", "mapped-offload")
EXPECTED_GPU_MEMORY_MIB = 80_000
DEFAULT_SETTLE_TIMEOUT_SECONDS = 30.0
DEFAULT_SETTLE_POLL_SECONDS = 1.0
MAPPED_RECOVERY_MARKERS = (
    "execute_mapped_offload_plan.py",
    "run_h200_longbench2_mapped.py",
    "seed_partial_mapped_results.py",
    "union_mapped_tp2_results.py",
)

GuardError = base.GuardError
sha256_file = base.sha256_file
run_text = base.run_text
load_screen = base.load_screen
assert_source_immutable = base.assert_source_immutable
assert_stage = base.assert_stage
write_new = base.write_new
STAGE_ORDER = base.STAGE_ORDER
SCREEN_RELATIVE = base.SCREEN_RELATIVE
SCREEN_SHA256 = base.SCREEN_SHA256


def load_quiesce_receipt(path: Path, expected_sha256: str) -> dict[str, Any]:
    if not path.is_file() or path.is_symlink() or sha256_file(path) != expected_sha256:
        raise GuardError("campaign quiesce receipt missing, mutable, or SHA256-mismatched")
    try:
        receipt = json.loads(path.read_text())
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise GuardError(f"invalid campaign quiesce receipt: {exc}") from exc
    required = {"format": QUIESCE_FORMAT, "outcome": "quiesced",
                "host_gpu_uuid": HOST_GPU_UUID, "protected_gpu_uuid": PROTECTED_GPU_UUID,
                "protected_gpu_pid": PROTECTED_GPU_PID, "mapped_recovery_parent_pid": None,
                "mapped_recovery_child_pids": []}
    if not isinstance(receipt, Mapping) or any(receipt.get(k) != v for k, v in required.items()):
        raise GuardError("campaign quiesce receipt does not authorize Lambda promotion work")
    if not isinstance(receipt.get("verified_at"), str) or not receipt["verified_at"]:
        raise GuardError("campaign quiesce receipt lacks exact verification time")
    return dict(receipt)


def assert_lambda_gpus(max_gpu0_used_mib: int, max_gpu0_utilization: int) -> dict[str, Any]:
    query = "index,uuid,name,memory.total,memory.used,utilization.gpu"
    lines = run_text(("nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader,nounits")).splitlines()
    if len(lines) != 2:
        raise GuardError(f"expected exactly two visible Lambda GPUs, found {len(lines)}")
    parsed: list[dict[str, Any]] = []
    for line in lines:
        fields = [field.strip() for field in line.split(",")]
        if len(fields) != 6:
            raise GuardError("malformed nvidia-smi GPU row")
        index, uuid, name = fields[:3]
        total, used, utilization = map(int, fields[3:])
        parsed.append({"index": int(index), "uuid": uuid, "name": name,
                       "memory_total_mib": total, "memory_used_mib": used,
                       "utilization_pct": utilization})
    parsed.sort(key=lambda row: row["index"])
    gpu0, gpu1 = parsed
    if [gpu0["index"], gpu1["index"]] != [0, 1]:
        raise GuardError("Lambda GPU indices must be exactly 0 and 1")
    if gpu0["uuid"] != HOST_GPU_UUID or gpu1["uuid"] != PROTECTED_GPU_UUID:
        raise GuardError("Lambda GPU UUID identity mismatch")
    if any(row["memory_total_mib"] < EXPECTED_GPU_MEMORY_MIB for row in parsed):
        raise GuardError("Lambda GPUs are not 80 GiB-class devices")
    if gpu0["memory_used_mib"] > max_gpu0_used_mib or gpu0["utilization_pct"] > max_gpu0_utilization:
        raise GuardError("authorized Lambda GPU0 is not idle")
    app_lines = run_text(("nvidia-smi", "--query-compute-apps=gpu_uuid,pid,process_name,used_gpu_memory",
                          "--format=csv,noheader,nounits")).splitlines()
    apps = [[part.strip() for part in line.split(",")] for line in app_lines if line.strip()]
    if any(len(app) != 4 for app in apps):
        raise GuardError("malformed nvidia-smi compute-app row")
    if any(app[0] == HOST_GPU_UUID for app in apps):
        raise GuardError("authorized Lambda GPU0 has active compute processes")
    protected = [app for app in apps if app[0] == PROTECTED_GPU_UUID]
    if len(protected) != 1 or int(protected[0][1]) != PROTECTED_GPU_PID:
        raise GuardError("protected GPU1 exact UUID/PID process check failed")
    return {"gpu0": gpu0, "protected_gpu1": gpu1,
            "protected_process": {"gpu_uuid": protected[0][0], "pid": int(protected[0][1]),
                                  "process_name": protected[0][2], "used_gpu_memory_mib": int(protected[0][3])}}


def assert_no_mapped_recovery(proc_root: Path, lock_paths: Sequence[Path]) -> None:
    base.assert_recovery_locks_absent(lock_paths)
    table: dict[int, int] = {}
    marked: set[int] = set()
    for entry in proc_root.iterdir():
        if not entry.name.isdigit() or int(entry.name) == os.getpid():
            continue
        joined = " ".join(base.process_argv(proc_root, int(entry.name)))
        if any(marker in joined for marker in MAPPED_RECOVERY_MARKERS):
            marked.add(int(entry.name))
        try:
            status = (entry / "status").read_text()
            table[int(entry.name)] = int(next(line.split(":", 1)[1] for line in status.splitlines()
                                              if line.startswith("PPid:")).strip())
        except (OSError, StopIteration, ValueError):
            pass
    related = set(marked)
    changed = True
    while changed:
        changed = False
        for pid, ppid in table.items():
            if ppid in related and pid not in related:
                related.add(pid)
                changed = True
    if related:
        raise GuardError(f"mapped recovery parent or child overlaps Lambda promotion work: {sorted(related)}")


def wait_for_post_harness_settle(
    *, proc_root: Path, lock_paths: Sequence[Path], max_gpu0_used_mib: int,
    max_gpu0_utilization: int, timeout_seconds: float, poll_seconds: float,
) -> dict[str, Any]:
    if timeout_seconds < 0 or poll_seconds <= 0:
        raise GuardError("post-harness settle timeout must be nonnegative and poll interval positive")
    deadline = time.monotonic() + timeout_seconds
    while True:
        assert_no_mapped_recovery(proc_root, lock_paths)
        try:
            return assert_lambda_gpus(max_gpu0_used_mib, max_gpu0_utilization)
        except GuardError as exc:
            transient = str(exc) in {
                "authorized Lambda GPU0 is not idle",
                "authorized Lambda GPU0 has active compute processes",
            }
            now = time.monotonic()
            if not transient or now >= deadline:
                if transient:
                    raise GuardError(f"post-harness GPU0 did not settle within {timeout_seconds:g}s: {exc}") from exc
                raise
            time.sleep(min(poll_seconds, deadline - now))


def stage_command(harness: Path, mode: str, stage: str, plan: Path, output_root: Path,
                  max_items: int, placement: str) -> list[str]:
    if max_items < 1 or max_items > 32:
        raise GuardError("--max-items must be between 1 and 32")
    if placement not in PLACEMENTS:
        raise GuardError("unsupported placement")
    return [sys.executable, str(harness), mode, "--stage", stage, "--plan", str(plan),
            "--output-root", str(output_root), "--max-items", str(max_items),
            "--placement", placement, "--gpu-uuid", HOST_GPU_UUID]


def authorization(
    *, stage: str, ids: Sequence[str], pins: Mapping[str, str], harness_sha256: str,
    output_root: Path, max_items: int, gpus: Mapping[str, Any], quiesce_sha256: str,
    placement: str,
) -> dict[str, Any]:
    return {
        "stage": stage,
        "ids_sha256": hashlib.sha256(json.dumps(list(ids), separators=(",", ":")).encode()).hexdigest(),
        "pins": dict(pins), "harness_sha256": harness_sha256,
        "output_root": str(output_root.resolve()), "max_items": max_items,
        "gpu0": {k: gpus["gpu0"][k] for k in ("uuid", "name", "memory_total_mib")},
        "protected_gpu1": {k: gpus["protected_gpu1"][k] for k in ("uuid", "name", "memory_total_mib")},
        "quiesce_receipt_sha256": quiesce_sha256, "placement": placement,
        "protected_gpu_pid": PROTECTED_GPU_PID,
    }


def validate_probe(path: Path, expected: Mapping[str, Any]) -> None:
    try:
        report = json.loads(path.read_text())
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise GuardError(f"invalid probe report: {exc}") from exc
    if (not isinstance(report, Mapping) or report.get("format") != FORMAT
            or report.get("mode") != "probe-load"
            or report.get("authorization") != expected or report.get("outcome") != "success"):
        raise GuardError("probe report does not authorize this exact execution")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("preflight", "probe-load", "execute", "report"))
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--stage", choices=base.STAGE_ORDER, required=True)
    parser.add_argument("--completed-stage", action="append", default=[])
    parser.add_argument("--placement", choices=PLACEMENTS)
    parser.add_argument("--quiesce-receipt", type=Path, required=True)
    parser.add_argument("--quiesce-receipt-sha256", required=True)
    parser.add_argument("--native-recovery-lock", type=Path, required=True)
    parser.add_argument("--mapped-recovery-lock", type=Path, required=True)
    parser.add_argument("--harness", type=Path, required=True)
    parser.add_argument("--harness-sha256", required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--probe-report", type=Path)
    parser.add_argument("--max-items", type=int, default=8)
    parser.add_argument("--max-gpu0-used-mib", type=int, default=1024)
    parser.add_argument("--max-gpu0-utilization", type=int, default=1)
    parser.add_argument("--settle-timeout-seconds", type=float, default=DEFAULT_SETTLE_TIMEOUT_SECONDS)
    parser.add_argument("--settle-poll-seconds", type=float, default=DEFAULT_SETTLE_POLL_SECONDS)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    repo = args.repo.resolve()
    base.assert_stage(args.stage, args.completed_stage)
    pins = base.assert_source_immutable(repo)
    plan, ids = base.load_screen(repo)
    base.check_credentials_absent(plan, os.environ)
    receipt = load_quiesce_receipt(args.quiesce_receipt, args.quiesce_receipt_sha256)
    harness = args.harness.resolve()
    if not harness.is_file() or harness.is_symlink() or sha256_file(harness) != args.harness_sha256:
        raise GuardError("stage harness missing, mutable, or SHA256-mismatched")
    if not 1 <= args.max_items <= 32:
        raise GuardError("--max-items must be between 1 and 32")
    assert_no_mapped_recovery(Path("/proc"), (args.native_recovery_lock, args.mapped_recovery_lock))
    before = assert_lambda_gpus(args.max_gpu0_used_mib, args.max_gpu0_utilization)
    args.output_root.mkdir(parents=True, exist_ok=True)
    with (args.output_root / ".lambda-math500-promotion-screen.lock").open("a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise GuardError("another Lambda math promotion runner holds the execution lock") from exc
        report: dict[str, Any] = {"format": FORMAT, "mode": args.mode, "placement": args.placement,
                  "stage": args.stage, "outcome": "validated",
                  "completed_stages": args.completed_stage, "ids": list(ids), "pins": pins,
                  "models": base.MODEL_SPECS, "gpu_before": before,
                  "quiesce_receipt": receipt, "max_items": args.max_items}
        if args.mode in {"probe-load", "execute"}:
            if args.placement is None:
                raise GuardError("probe-load and execute require --placement")
            auth = authorization(stage=args.stage, ids=ids, pins=pins,
                                 harness_sha256=args.harness_sha256, output_root=args.output_root,
                                 max_items=args.max_items, gpus=before,
                                 quiesce_sha256=args.quiesce_receipt_sha256,
                                 placement=args.placement)
            report["authorization"] = auth
            if args.mode == "execute":
                if args.probe_report is None:
                    raise GuardError("execute requires --probe-report")
                validate_probe(args.probe_report, auth)
            command = stage_command(harness, args.mode, args.stage, repo / base.SCREEN_RELATIVE,
                                    args.output_root, args.max_items, args.placement)
            completed = subprocess.run(command, cwd=repo, text=True, capture_output=True,
                                       env={**os.environ, "CUDA_VISIBLE_DEVICES": "0",
                                            "KVT_NETWORK_FORBIDDEN": "1"})
            report["command"] = command
            report["harness"] = {"returncode": completed.returncode, "stdout": completed.stdout,
                                 "stderr": completed.stderr}
            report["outcome"] = "success" if completed.returncode == 0 else "failed"
            if completed.returncode:
                report["gpu_after"] = wait_for_post_harness_settle(
                    proc_root=Path("/proc"), lock_paths=(args.native_recovery_lock, args.mapped_recovery_lock),
                    max_gpu0_used_mib=args.max_gpu0_used_mib,
                    max_gpu0_utilization=args.max_gpu0_utilization,
                    timeout_seconds=args.settle_timeout_seconds, poll_seconds=args.settle_poll_seconds)
                base.write_new(args.report, report)
                return completed.returncode
        report["gpu_after"] = wait_for_post_harness_settle(
            proc_root=Path("/proc"), lock_paths=(args.native_recovery_lock, args.mapped_recovery_lock),
            max_gpu0_used_mib=args.max_gpu0_used_mib,
            max_gpu0_utilization=args.max_gpu0_utilization,
            timeout_seconds=args.settle_timeout_seconds, poll_seconds=args.settle_poll_seconds)
        base.write_new(args.report, report)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (GuardError, subprocess.CalledProcessError, json.JSONDecodeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
