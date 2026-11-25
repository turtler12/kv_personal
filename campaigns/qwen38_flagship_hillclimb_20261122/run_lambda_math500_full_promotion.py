#!/usr/bin/env python3
"""Fail-closed Lambda GPU0 wrapper for one full-500 MATH promotion arm.

This local-only wrapper pins one successful screen evidence file into a repository-local
runtime control directory, creates the exact single-candidate selection manifest required
by ``math500_full_promotion.py``, probes the selected full-500 arm without appending rows,
and permits bounded execution only with the exact successful probe authorization.  A
separate finalize mode permits scoring an already-complete, exactly pinned physical RowLog
without probe authorization or GPU visibility.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import shutil
import subprocess
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from campaigns.qwen38_flagship_hillclimb_20261122 import math500_full_promotion as full
from campaigns.qwen38_flagship_hillclimb_20261122 import math500_stage_harness as screen
from campaigns.qwen38_flagship_hillclimb_20261122 import run_lambda_math500_promotion_screen as lambda_screen
from kvt.store.rowlog import RowLogError, read_rowlog

FORMAT = "qwen38-lambda-math500-full-run-report-v1"
CONTROL_FORMAT = "qwen38-lambda-math500-full-control-v1"
PLACEMENTS = lambda_screen.PLACEMENTS
MAX_CHUNKS = 32
MAX_CHUNK_ITEMS = 500
DEFAULT_CONTROL_RELATIVE = "campaigns/qwen38_flagship_hillclimb_20261122/runtime/lambda-math500-full"

GuardError = lambda_screen.GuardError
sha256_file = lambda_screen.sha256_file
write_new = lambda_screen.write_new
load_quiesce_receipt = lambda_screen.load_quiesce_receipt
assert_lambda_gpus = lambda_screen.assert_lambda_gpus
assert_no_mapped_recovery = lambda_screen.assert_no_mapped_recovery
wait_for_post_harness_settle = lambda_screen.wait_for_post_harness_settle


def require_sha256(value: str, label: str) -> str:
    if len(value) != 64 or any(character not in "0123456789abcdef" for character in value):
        raise GuardError(f"{label} must be a lowercase SHA256")
    return value


def require_regular_pinned(path: Path, expected_sha256: str, label: str) -> Path:
    require_sha256(expected_sha256, f"{label} SHA256")
    if not path.is_file() or path.is_symlink():
        raise GuardError(f"{label} missing, mutable, or SHA256-mismatched")
    path = path.resolve()
    if sha256_file(path) != expected_sha256:
        raise GuardError(f"{label} missing, mutable, or SHA256-mismatched")
    return path


def repo_local_directory(repo: Path, path: Path) -> Path:
    repo = repo.resolve()
    path = path.resolve()
    if not path.is_relative_to(repo):
        raise GuardError("runtime control directory must be inside the repository")
    if path == repo:
        raise GuardError("runtime control directory cannot be the repository root")
    return path


def copy_immutable(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(destination, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o444)
    except FileExistsError as exc:
        if destination.is_symlink() or not destination.is_file() or destination.read_bytes() != source.read_bytes():
            raise GuardError(f"refusing to clobber immutable control file: {destination}") from exc
        return
    with os.fdopen(fd, "wb") as target, source.open("rb") as origin:
        shutil.copyfileobj(origin, target)


def write_immutable(path: Path, value: Mapping[str, Any]) -> None:
    encoded = (json.dumps(value, indent=2, sort_keys=True) + "\n").encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o444)
    except FileExistsError as exc:
        if path.is_symlink() or not path.is_file() or path.read_bytes() != encoded:
            raise GuardError(f"refusing to clobber immutable control file: {path}") from exc
        return
    with os.fdopen(fd, "wb") as target:
        target.write(encoded)


def prepare_control(repo: Path, control_root: Path, candidate_name: str, evidence_source: Path,
                    evidence_sha256: str) -> dict[str, Any]:
    if candidate_name not in full.CANDIDATES:
        raise GuardError(f"unsupported candidate: {candidate_name!r}")
    if not evidence_source.is_absolute():
        raise GuardError("--screen-evidence must be an absolute path")
    evidence_source = require_regular_pinned(evidence_source, evidence_sha256, "screen evidence")
    control_root = repo_local_directory(repo, control_root)
    plan_path = repo / lambda_screen.SCREEN_RELATIVE
    plan, _ = lambda_screen.load_screen(repo)
    evidence = full.load_object(evidence_source, "screen evidence")
    candidate = full.CANDIDATES[candidate_name]
    try:
        full.validate_screen_evidence(candidate, evidence, plan)
    except full.PromotionError as exc:
        raise GuardError(str(exc)) from exc

    identity = hashlib.sha256(f"{candidate_name}\0{evidence_sha256}".encode()).hexdigest()[:20]
    directory = control_root / f"{candidate_name}-{identity}"
    if directory.is_symlink():
        raise GuardError("runtime control directory must not be a symlink")
    directory.mkdir(parents=True, exist_ok=True)
    evidence_copy = directory / f"screen-evidence-{evidence_sha256}.json"
    copy_immutable(evidence_source, evidence_copy)
    selection = {
        "format": full.SELECTION_FORMAT,
        "schema_version": 1,
        "selected_candidate": candidate_name,
        "candidates": [candidate_name],
        "screen_evidence": {
            "path": str(evidence_copy.relative_to(repo)),
            "sha256": evidence_sha256,
        },
    }
    selection_path = directory / "selection.json"
    write_immutable(selection_path, selection)
    control = {
        "format": CONTROL_FORMAT,
        "candidate": candidate_name,
        "source_evidence_path": str(evidence_source),
        "screen_evidence_path": str(evidence_copy),
        "screen_evidence_sha256": evidence_sha256,
        "selection_path": str(selection_path),
        "selection_sha256": sha256_file(selection_path),
        "plan_path": str(plan_path),
        "plan_sha256": sha256_file(plan_path),
    }
    write_immutable(directory / "control.json", control)
    return control


def validate_bounds(max_chunks: int, chunk_max_items: int) -> None:
    if not 1 <= max_chunks <= MAX_CHUNKS:
        raise GuardError(f"--max-chunks must be between 1 and {MAX_CHUNKS}")
    if not 1 <= chunk_max_items <= MAX_CHUNK_ITEMS:
        raise GuardError(f"--chunk-max-items must be between 1 and {MAX_CHUNK_ITEMS}")


def credentials_absent(plan: Mapping[str, Any], env: Mapping[str, str]) -> None:
    lambda_screen.base.check_credentials_absent(plan, env)
    exposed = [name for name in full.FORBIDDEN_CREDENTIALS if env.get(name)]
    if exposed:
        raise GuardError(f"forbidden credential is present: {exposed[0]}")


def isolated_kvt_root(output_root: Path) -> Path:
    kvt_root = output_root.resolve() / "kvt"
    if kvt_root.is_symlink():
        raise GuardError("output_root/kvt must not be a symlink")
    return kvt_root


def isolated_env(output_root: Path) -> dict[str, str]:
    kvt_root = isolated_kvt_root(output_root)
    return {**os.environ, "KVT_NETWORK_FORBIDDEN": "1", "KVT_HOT": str(kvt_root),
            "KVT_ROOT": str(kvt_root), "CUDA_VISIBLE_DEVICES": "0"}


def scoring_only_env(output_root: Path) -> dict[str, str]:
    return {**isolated_env(output_root), "CUDA_VISIBLE_DEVICES": ""}


def require_kvt_result(path_value: object, output_root: Path) -> Path:
    kvt_root = isolated_kvt_root(output_root)
    if not isinstance(path_value, str) or not path_value:
        raise GuardError("planned result path is missing")
    path = Path(path_value)
    if not path.is_absolute():
        raise GuardError("planned result path must be absolute and contained in output_root/kvt")
    resolved = path.resolve()
    if resolved == kvt_root or not resolved.is_relative_to(kvt_root):
        raise GuardError("planned result path must be contained in output_root/kvt")
    return resolved


def full_identity(repo: Path, full_runner: Path, full_runner_sha256: str, control: Mapping[str, Any],
                  source_pins: Mapping[str, str], output_root: Path, placement: str,
                  max_chunks: int, chunk_max_items: int, quiesce_sha256: str,
                  gpus: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "candidate": full.load_object(Path(str(control["selection_path"])), "selection manifest")["selected_candidate"],
        "selection_sha256": control["selection_sha256"],
        "screen_evidence_sha256": control["screen_evidence_sha256"],
        "plan_sha256": control["plan_sha256"],
        "source_pins": dict(source_pins),
        "full_runner_path": str(full_runner),
        "full_runner_sha256": full_runner_sha256,
        "repo": str(repo),
        "output_root": str(output_root.resolve()),
        "kvt_hot": str(isolated_kvt_root(output_root)),
        "kvt_root": str(isolated_kvt_root(output_root)),
        "placement": placement,
        "max_chunks": max_chunks,
        "chunk_max_items": chunk_max_items,
        "quiesce_receipt_sha256": quiesce_sha256,
        "gpu0": {key: gpus["gpu0"][key] for key in ("uuid", "name", "memory_total_mib")},
        "protected_gpu1": {key: gpus["protected_gpu1"][key]
                           for key in ("uuid", "name", "memory_total_mib")},
        "protected_gpu_pid": lambda_screen.PROTECTED_GPU_PID,
    }


def validate_probe(path: Path, expected: Mapping[str, Any]) -> None:
    try:
        report = json.loads(path.read_text())
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise GuardError(f"invalid probe report: {exc}") from exc
    if (not isinstance(report, Mapping) or report.get("format") != FORMAT
            or report.get("mode") != "probe-load" or report.get("outcome") != "success"
            or report.get("authorization") != expected
            or report.get("rowlog_unchanged") is not True):
        raise GuardError("probe report does not authorize this exact full-500 execution")


def rowlog_state(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"exists": False}
    if not path.is_file() or path.is_symlink():
        raise GuardError(f"result path is not a regular file: {path}")
    return {"exists": True, "size": path.stat().st_size, "sha256": sha256_file(path)}


def probe_command(repo: Path, output_root: Path, control: Mapping[str, Any], placement: str,
                  chunk_max_items: int) -> tuple[list[str], Path, dict[str, Any]]:
    selection_path = Path(str(control["selection_path"]))
    candidate, _, _ = full.validate_selection(selection_path, str(control["selection_sha256"]), repo)
    lock = full.full_lock(repo, output_root, candidate)
    env = isolated_env(output_root)
    argv = screen.recovery_argv(repo, lock, candidate.arm, chunk_max_items, placement)
    planned = full.recovery_plan(argv, repo, env)
    chunks = planned.get("chunks")
    if not chunks:
        raise GuardError("selected full-500 arm is already complete, so no load probe is needed")
    result_path = require_kvt_result(planned.get("result"), output_root)
    return [*argv, "--probe-load", "--chunk", "0"], result_path, planned


def completed_locked_ids(lock: Path, eval_id: str) -> tuple[str, ...]:
    value = full.load_object(lock, "completed recovery item lock")
    entry = value.get("evals", {}).get(eval_id) if isinstance(value.get("evals"), Mapping) else None
    items = entry.get("items") if isinstance(entry, Mapping) else None
    if value.get("schema_version") != 2 or not isinstance(items, list) or entry.get("n") != 500:
        raise GuardError("completed recovery lock is not the exact 500-item population")
    ids = tuple(row.get("id") for row in items if isinstance(row, Mapping))
    if len(ids) != 500 or any(not isinstance(item_id, str) or not item_id for item_id in ids):
        raise GuardError("completed recovery lock has malformed item IDs")
    if len(set(ids)) != 500:
        raise GuardError("completed recovery lock has duplicate item IDs")
    return ids


def completed_recovery(repo: Path, output_root: Path, control: Mapping[str, Any], placement: str,
                       chunk_max_items: int, expected_result: Path,
                       expected_sha256: str) -> dict[str, Any]:
    require_sha256(expected_sha256, "completed result SHA256")
    if not expected_result.is_absolute():
        raise GuardError("--completed-result must be an absolute physical RowLog path")
    candidate, _, _ = full.validate_selection(
        Path(str(control["selection_path"])), str(control["selection_sha256"]), repo)
    lock = full.full_lock(repo, output_root, candidate)
    argv = screen.recovery_argv(repo, lock, candidate.arm, chunk_max_items, placement)
    planned = full.recovery_plan(argv, repo, scoring_only_env(output_root))
    chunks = planned.get("chunks")
    if chunks != []:
        raise GuardError("finalize requires an exact recovery plan with zero pending chunks")
    canonical = require_kvt_result(planned.get("result"), output_root)
    try:
        physical = full.resolve_physical_result(canonical, planned.get("result_key"))
        rows = full.rowlog_count(physical)
    except full.PromotionError as exc:
        raise GuardError(str(exc)) from exc
    expected = require_kvt_result(str(expected_result), output_root)
    if physical != expected:
        raise GuardError("resolved physical RowLog does not match --completed-result")
    physical = require_regular_pinned(physical, expected_sha256, "completed physical RowLog")
    if rows < 500:
        raise GuardError("completed exact recovery must have at least 500 physical result rows")
    try:
        locked_ids = completed_locked_ids(lock, candidate.arm.eval_id)
        _, effective_rows = read_rowlog(physical)
    except (RowLogError, OSError) as exc:
        raise GuardError(f"cannot validate completed exact recovery RowLog: {exc}") from exc
    if len(effective_rows) != rows:
        raise GuardError("completed exact recovery has duplicate effective result RIDs")
    locked = set(locked_ids)
    covered: set[str] = set()
    for rid in effective_rows:
        item_id, separator, pass_name = rid.rpartition("|")
        if not separator or pass_name not in {"first", "retry"}:
            raise GuardError(f"completed exact recovery has foreign result RID: {rid}")
        if item_id not in locked:
            raise GuardError(f"completed exact recovery has foreign result RID: {rid}")
        covered.add(item_id)
    missing = locked - covered
    if missing:
        raise GuardError(f"completed exact recovery is missing locked result IDs: {sorted(missing)[:3]}")
    return {
        "recovery_plan": planned,
        "canonical_result_path": str(canonical),
        "physical_result_path": str(physical),
        "physical_result_sha256": expected_sha256,
        "physical_result_rows": rows,
        "effective_locked_ids": len(covered),
    }


def execute_command(full_runner: Path, control: Mapping[str, Any], output_root: Path,
                    max_chunks: int, chunk_max_items: int, placement: str) -> list[str]:
    return [sys.executable, str(full_runner), "--selection", str(control["selection_path"]),
            "--selection-sha256", str(control["selection_sha256"]), "--plan", str(control["plan_path"]),
            "--output-root", str(output_root), "--max-chunks", str(max_chunks),
            "--chunk-max-items", str(chunk_max_items), "--placement", placement]


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "mode", choices=("preflight", "probe-load", "execute", "finalize", "score-only"))
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--candidate", choices=tuple(full.CANDIDATES), required=True)
    parser.add_argument("--screen-evidence", type=Path, required=True)
    parser.add_argument("--screen-evidence-sha256", required=True)
    parser.add_argument("--control-root", type=Path)
    parser.add_argument("--quiesce-receipt", type=Path, required=True)
    parser.add_argument("--quiesce-receipt-sha256", required=True)
    parser.add_argument("--native-recovery-lock", type=Path, required=True)
    parser.add_argument("--mapped-recovery-lock", type=Path, required=True)
    parser.add_argument("--full-runner", type=Path, required=True)
    parser.add_argument("--full-runner-sha256", required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--placement", choices=PLACEMENTS, required=True)
    parser.add_argument("--max-chunks", type=int, default=1)
    parser.add_argument("--chunk-max-items", type=int, default=32)
    parser.add_argument("--probe-report", type=Path)
    parser.add_argument("--completed-result", type=Path)
    parser.add_argument("--completed-result-sha256")
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--max-gpu0-used-mib", type=int, default=1024)
    parser.add_argument("--max-gpu0-utilization", type=int, default=1)
    parser.add_argument("--settle-timeout-seconds", type=float,
                        default=lambda_screen.DEFAULT_SETTLE_TIMEOUT_SECONDS)
    parser.add_argument("--settle-poll-seconds", type=float,
                        default=lambda_screen.DEFAULT_SETTLE_POLL_SECONDS)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    repo = args.repo.resolve()
    source_pins = lambda_screen.base.assert_source_immutable(repo)
    plan, _ = lambda_screen.load_screen(repo)
    credentials_absent(plan, os.environ)
    validate_bounds(args.max_chunks, args.chunk_max_items)
    receipt = load_quiesce_receipt(args.quiesce_receipt, args.quiesce_receipt_sha256)
    full_runner = require_regular_pinned(args.full_runner, args.full_runner_sha256, "full promotion runner")
    expected_runner = (repo / "campaigns/qwen38_flagship_hillclimb_20261122/math500_full_promotion.py").resolve()
    if full_runner != expected_runner:
        raise GuardError("--full-runner must be the repository math500_full_promotion.py")
    control_root = args.control_root or repo / DEFAULT_CONTROL_RELATIVE
    control = prepare_control(repo, control_root, args.candidate, args.screen_evidence,
                              args.screen_evidence_sha256)
    assert_no_mapped_recovery(Path("/proc"), (args.native_recovery_lock, args.mapped_recovery_lock))
    before = assert_lambda_gpus(args.max_gpu0_used_mib, args.max_gpu0_utilization)
    output_root = args.output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    lock_path = output_root / ".lambda-math500-full-promotion.lock"
    with lock_path.open("a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise GuardError("another Lambda full MATH promotion runner holds the execution lock") from exc
        authorization = full_identity(repo, full_runner, args.full_runner_sha256, control, source_pins,
                                      output_root, args.placement, args.max_chunks, args.chunk_max_items,
                                      args.quiesce_receipt_sha256, before)
        report: dict[str, Any] = {
            "format": FORMAT, "mode": args.mode, "outcome": "validated",
            "authorization": authorization, "control": control, "quiesce_receipt": receipt,
            "gpu_before": before,
        }
        env = isolated_env(output_root)
        if args.mode == "probe-load":
            command, result_path, planned = probe_command(repo, output_root, control, args.placement,
                                                          args.chunk_max_items)
            rowlog_before = rowlog_state(result_path)
            completed = subprocess.run(command, cwd=repo, env=env, text=True, capture_output=True)
            rowlog_after = rowlog_state(result_path)
            report.update({"command": command, "planned_chunk": planned["chunks"][0],
                           "result_path": str(result_path), "rowlog_before": rowlog_before,
                           "rowlog_after": rowlog_after, "rowlog_unchanged": rowlog_before == rowlog_after,
                           "runner": {"returncode": completed.returncode, "stdout": completed.stdout,
                                      "stderr": completed.stderr}})
            report["outcome"] = "success" if completed.returncode == 0 and rowlog_before == rowlog_after else "failed"
        elif args.mode == "execute":
            if args.probe_report is None:
                raise GuardError("execute requires --probe-report")
            validate_probe(args.probe_report, authorization)
            command = execute_command(full_runner, control, output_root, args.max_chunks,
                                      args.chunk_max_items, args.placement)
            completed = subprocess.run(command, cwd=repo, env=env, text=True, capture_output=True)
            report.update({"command": command, "runner": {"returncode": completed.returncode,
                                                           "stdout": completed.stdout,
                                                           "stderr": completed.stderr}})
            report["outcome"] = "success" if completed.returncode == 0 else "failed"
        elif args.mode in {"finalize", "score-only"}:
            if args.probe_report is not None:
                raise GuardError("finalize does not accept --probe-report")
            if args.completed_result is None or args.completed_result_sha256 is None:
                raise GuardError(
                    "finalize requires --completed-result and --completed-result-sha256")
            completed_proof = completed_recovery(
                repo, output_root, control, args.placement, args.chunk_max_items,
                args.completed_result, args.completed_result_sha256)
            command = execute_command(full_runner, control, output_root, args.max_chunks,
                                      args.chunk_max_items, args.placement)
            completed = subprocess.run(
                command, cwd=repo, env=scoring_only_env(output_root), text=True,
                capture_output=True)
            report.update({"command": command, "completed_recovery": completed_proof,
                           "runner": {"returncode": completed.returncode,
                                      "stdout": completed.stdout,
                                      "stderr": completed.stderr}})
            report["outcome"] = "success" if completed.returncode == 0 else "failed"
        report["gpu_after"] = wait_for_post_harness_settle(
            proc_root=Path("/proc"), lock_paths=(args.native_recovery_lock, args.mapped_recovery_lock),
            max_gpu0_used_mib=args.max_gpu0_used_mib,
            max_gpu0_utilization=args.max_gpu0_utilization,
            timeout_seconds=args.settle_timeout_seconds, poll_seconds=args.settle_poll_seconds)
        write_new(args.report, report)
        if report["outcome"] == "failed":
            return int(report["runner"]["returncode"]) or 2
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (GuardError, full.PromotionError, screen.HarnessError, subprocess.CalledProcessError,
            json.JSONDecodeError, OSError, KeyError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
