#!/usr/bin/env python3
"""Fail-closed local-only Lambda GPU0 runner for 16 frozen MRCR mapped retries.

``status`` is read-only. ``probe`` loads and releases the exact next bounded batch and
writes a no-clobber authorization report. ``execute`` requires that exact report and
revalidates every pin, GPU, receipt, command, and RowLog prefix before appending.
This module contains no remote-host launch or transport path.
"""
from __future__ import annotations

import argparse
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

from campaigns.qwen38_flagship_hillclimb_20261122 import (
    run_lambda_math500_promotion_screen as guard,
)
from campaigns.qwen38_flagship_hillclimb_20261122.execute_mapped_offload_plan import (
    mapped_chunk_argv,
    mapped_offload_argv,
    verify_mapped_chunk,
)
from campaigns.qwen38_flagship_hillclimb_20261122.execute_tp2_blocked_plan import (
    ExecutorError,
    Unit,
    _load_object,
    _physical_rows,
    _run_checked,
    canonical_json_sha256,
    sha256_file,
    validate_plan,
    verify_source_commit,
)
from kvt.store.rowlog import shard_path

FORMAT = "qwen38-lambda-mrcr-mapped-retries-v1"
REPORT_FORMAT = "qwen38-lambda-mrcr-mapped-retry-report-v1"
DEFAULT_MANIFEST = Path(__file__).with_name("lambda_mrcr_mapped_retries_20261124.json")
MAX_ITEMS = 16
FORBIDDEN_ARGV = {"ssh", "scp", "rsync", "curl", "wget"}
PLACEMENTS = ("cpu-offload", "full-gpu")


def local_only_runner(command_runner, *, allow_slow_eager_decode: bool = False):
    def invoke(argv, **kwargs):
        if any(Path(str(arg)).name in FORBIDDEN_ARGV for arg in argv):
            raise ExecutorError("remote or network command forbidden in local-only lane")
        env = {**os.environ, **kwargs.pop("env", {}), "KVT_NETWORK_FORBIDDEN": "1",
               "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
        if allow_slow_eager_decode:
            env["KVT_ALLOW_FALLBACK"] = "1"
        else:
            env.pop("KVT_ALLOW_FALLBACK", None)
        return command_runner(argv, env=env, **kwargs)
    return invoke


def mapped_placement_argv(cell: Mapping[str, Any], *, item_lock: Path, kvt_root: Path,
                          placement: str, cpu_offload_gpu_weight: float | None) -> list[str]:
    """Materialize exactly one supported single-GPU mapped placement."""
    if placement == "cpu-offload":
        weight = 1.0 if cpu_offload_gpu_weight is None else cpu_offload_gpu_weight
        return mapped_offload_argv(cell, item_lock=item_lock, kvt_root=kvt_root,
                                   cpu_offload_gpu_weight=weight)
    if placement != "full-gpu":
        raise ExecutorError(f"unsupported mapped placement: {placement}")
    if cpu_offload_gpu_weight is not None:
        raise ExecutorError("--cpu-offload-gpu-weight is valid only with --placement cpu-offload")

    raw = cell.get("plan_argv")
    if not isinstance(raw, list):
        raise ExecutorError(f"cell {cell.get('index')}: mapped cell lacks plan argv")
    out: list[str] = []
    index = 0
    saw_gpus = saw_receiver = False
    while index < len(raw):
        value = raw[index]
        if value == "--gpus":
            if index + 1 >= len(raw) or raw[index + 1] != "2x80" or saw_gpus:
                raise ExecutorError(f"cell {cell.get('index')}: unexpected frozen --gpus")
            out.extend(["--gpus", "1x80"])
            saw_gpus = True
            index += 2
            continue
        if value == "--receiver-devices":
            if index + 1 >= len(raw) or raw[index + 1] != "cuda:0,cuda:1" or saw_receiver:
                raise ExecutorError(f"cell {cell.get('index')}: unexpected frozen receiver placement")
            out.extend(["--receiver-devices", "cuda:0"])
            saw_receiver = True
            index += 2
            continue
        if value.startswith("--receiver-"):
            raise ExecutorError(f"cell {cell.get('index')}: unexpected receiver option {value}")
        if value == "--mapped-source-device":
            raise ExecutorError(f"cell {cell.get('index')}: frozen argv already selects mapped source placement")
        value = value.replace("${ITEM_LOCK}", str(item_lock.resolve()))
        value = value.replace("${KVT_ROOT}", str(kvt_root.resolve()))
        out.append(sys.executable if value == "python" else value)
        index += 1
    if not saw_gpus or not saw_receiver or out.count("--receiver-devices") != 1:
        raise ExecutorError(f"cell {cell.get('index')}: incomplete mapped full-GPU rewrite")
    out.extend(["--mapped-source-device", "cuda:0"])
    return out


def write_new(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = (json.dumps(value, indent=2, sort_keys=True) + "\n").encode()
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o444)
    except FileExistsError as exc:
        raise ExecutorError(f"refusing to clobber report: {path}") from exc
    with os.fdopen(fd, "wb") as stream:
        stream.write(encoded)


def validate_manifest(manifest: Mapping[str, Any], plan: Mapping[str, Any]) -> tuple[dict[str, Any], ...]:
    if manifest.get("format") != FORMAT or manifest.get("total_rids") != MAX_ITEMS:
        raise ExecutorError("unsupported or non-exact Lambda MRCR retry manifest")
    for key, plan_key in (("source_commit", "source_commit"), ("item_lock_sha256", "item_lock_sha256"),
                          ("blocked_manifest_canonical_sha256", "blocked_manifest_sha256")):
        if manifest.get(key) != plan.get(plan_key):
            raise ExecutorError(f"manifest {key} does not match frozen plan")
    targets = manifest.get("targets")
    if not isinstance(targets, list) or [t.get("cell_index") for t in targets if isinstance(t, Mapping)] != [4, 5, 6]:
        raise ExecutorError("manifest must target exactly frozen cells 4, 5, and 6")
    cells = {cell["index"]: cell for cell in plan["cells"]}
    expected_rids: list[str] = []
    normalized = []
    for target in targets:
        if not isinstance(target, Mapping):
            raise ExecutorError("malformed manifest target")
        cell = cells.get(target.get("cell_index"))
        rids = target.get("rids")
        if (cell is None or cell.get("eval_id") != "parity_mrcr200@off"
                or cell.get("result_key") != target.get("result_key")
                or cell.get("source_kind") != "retry" or not isinstance(rids, list) or not rids):
            raise ExecutorError("manifest target identity differs from frozen retry cell")
        plan_ids = [unit["id"] for unit in cell["units"]]
        if rids != [f"{item_id}|retry" for item_id in plan_ids]:
            raise ExecutorError(f"manifest RID order differs from frozen cell {cell['index']}")
        expected_rids.extend(rids)
        normalized.append(dict(target))
    if len(expected_rids) != MAX_ITEMS or len(set(expected_rids)) != MAX_ITEMS:
        raise ExecutorError("manifest does not contain exactly 16 unique RIDs")
    return tuple(normalized)


def rowlog_prefix(result: Path) -> dict[str, Any]:
    paths = (result, shard_path(result, 0))
    files = []
    for path in paths:
        if path.exists():
            if path.is_symlink() or not path.is_file():
                raise ExecutorError(f"RowLog path is not a regular file: {path}")
            data = path.read_bytes()
            files.append({"path": str(path.resolve()), "bytes": len(data),
                          "sha256": hashlib.sha256(data).hexdigest()})
    return {"files": files, "rids": [row["rid"] for row in _physical_rows(result)]}


def require_exact_append(result: Path, before: Mapping[str, Any], expected_rids: Sequence[str]) -> None:
    old_files = {entry["path"]: entry for entry in before["files"]}
    for name, entry in old_files.items():
        data = Path(name).read_bytes()
        prefix = data[:entry["bytes"]]
        if len(data) < entry["bytes"] or hashlib.sha256(prefix).hexdigest() != entry["sha256"]:
            raise ExecutorError(f"RowLog prefix changed during execution: {name}")
    after = rowlog_prefix(result)
    old_rids = list(before["rids"])
    if after["rids"][:len(old_rids)] != old_rids or after["rids"][len(old_rids):] != list(expected_rids):
        raise ExecutorError("RowLog RID prefix/addition differs from the exact authorized append")


def pending_batches(targets: Sequence[Mapping[str, Any]], results: Mapping[int, Path]) -> list[tuple[int, list[str]]]:
    batches = []
    for target in targets:
        index = int(target["cell_index"])
        present = {row["rid"] for row in _physical_rows(results[index])}
        wanted = list(target["rids"])
        foreign = [rid for rid in wanted if rid in present]
        pending = [rid for rid in wanted if rid not in present]
        if foreign and pending:
            # Ordered prefix completion is the only resumable state.
            if wanted[:len(foreign)] != foreign:
                raise ExecutorError(f"cell {index} has non-prefix target completion")
        if pending:
            batches.append((index, pending))
    return batches


def run_guarded_action(argv: Sequence[str], args: argparse.Namespace, *, run) -> dict[str, Any]:
    """Run one GPU action only inside exact recovery/GPU guards, then settle."""
    lock_paths = (args.native_recovery_lock, args.mapped_recovery_lock)
    guard.assert_no_mapped_recovery(Path("/proc"), lock_paths)
    guard.assert_lambda_gpus(args.max_gpu0_used_mib, args.max_gpu0_utilization)
    _run_checked(argv, run=run)
    return guard.wait_for_post_harness_settle(
        proc_root=Path("/proc"), lock_paths=lock_paths,
        max_gpu0_used_mib=args.max_gpu0_used_mib,
        max_gpu0_utilization=args.max_gpu0_utilization,
        timeout_seconds=args.settle_timeout_seconds,
        poll_seconds=args.settle_poll_seconds,
    )


def authorization(manifest_sha256: str, receipt_sha256: str, args: argparse.Namespace,
                  index: int, rids: Sequence[str], prefix: Mapping[str, Any]) -> dict[str, Any]:
    return {"manifest_sha256": manifest_sha256, "quiesce_receipt_sha256": receipt_sha256,
            "plan_sha256": args.expected_plan_sha256, "item_lock_sha256": args.expected_item_lock_sha256,
            "source_commit": args.expected_source_commit, "kvt_root": str(args.kvt_root.resolve()),
            "cell_index": index, "rids": list(rids), "rowlog_prefix": prefix,
            "native_recovery_lock": str(args.native_recovery_lock.resolve()),
            "mapped_recovery_lock": str(args.mapped_recovery_lock.resolve()),
            "settle_timeout_seconds": args.settle_timeout_seconds,
            "settle_poll_seconds": args.settle_poll_seconds,
            "placement": args.placement,
            "cpu_offload_gpu_weight": args.cpu_offload_gpu_weight,
            "allow_slow_eager_decode": args.allow_slow_eager_decode,
            "gpu0_uuid": guard.HOST_GPU_UUID, "protected_gpu1_uuid": guard.PROTECTED_GPU_UUID,
            "protected_gpu1_pid": guard.PROTECTED_GPU_PID}


def load_probe(path: Path, expected_sha256: str, expected: Mapping[str, Any]) -> None:
    if path.is_symlink() or not path.is_file() or sha256_file(path) != expected_sha256:
        raise ExecutorError("probe report missing, mutable, or SHA256-mismatched")
    report = _load_object(path)
    if (report.get("format") != REPORT_FORMAT or report.get("action") != "probe"
            or report.get("outcome") != "success" or report.get("authorization") != expected):
        raise ExecutorError("probe report does not authorize this exact execution")


def run(args: argparse.Namespace, command_runner=subprocess.run) -> dict[str, Any]:
    local_run = local_only_runner(
        command_runner, allow_slow_eager_decode=args.allow_slow_eager_decode)
    manifest = _load_object(args.manifest)
    plan = _load_object(args.plan)
    if sha256_file(args.manifest) != args.expected_manifest_sha256:
        raise ExecutorError("manifest SHA256 mismatch")
    if sha256_file(args.plan) != args.expected_plan_sha256 or manifest.get("plan_sha256") != args.expected_plan_sha256:
        raise ExecutorError("plan SHA256 mismatch")
    if sha256_file(args.item_lock) != args.expected_item_lock_sha256 or manifest.get("item_lock_sha256") != args.expected_item_lock_sha256:
        raise ExecutorError("item-lock SHA256 mismatch")
    blocked = _load_object(args.blocked_manifest)
    if canonical_json_sha256(blocked) != manifest.get("blocked_manifest_canonical_sha256"):
        raise ExecutorError("blocked-manifest canonical SHA256 mismatch")
    if args.expected_source_commit != manifest.get("source_commit"):
        raise ExecutorError("source commit pin mismatch")
    targets = validate_manifest(manifest, plan)
    units, results = validate_plan(plan, plan_path=args.plan, expected_plan_sha256=args.expected_plan_sha256,
        expected_source_commit=args.expected_source_commit, item_lock=args.item_lock,
        blocked_manifest=args.blocked_manifest, kvt_root=args.kvt_root)
    batches = pending_batches(targets, results)
    report: dict[str, Any] = {"format": REPORT_FORMAT, "action": args.action, "outcome": "success",
                              "total_rids": MAX_ITEMS, "pending_rids": sum(len(x[1]) for x in batches)}
    if args.action == "status" or not batches:
        return report
    if not 1 <= args.max_items <= MAX_ITEMS:
        raise ExecutorError(f"--max-items must be between 1 and {MAX_ITEMS}")
    guard.load_quiesce_receipt(args.quiesce_receipt, args.quiesce_receipt_sha256)
    verify_source_commit(args.expected_source_commit, run=local_run)
    guard.assert_no_mapped_recovery(
        Path("/proc"), (args.native_recovery_lock, args.mapped_recovery_lock))
    guard.assert_lambda_gpus(args.max_gpu0_used_mib, args.max_gpu0_utilization)
    index, pending = batches[0]
    rids = pending[:args.max_items]
    selected = [Unit(index, 0, rid.removesuffix("|retry"), "retry", next(
        unit.tokens for unit in units if unit.cell_index == index and unit.item_id == rid.removesuffix("|retry"))) for rid in rids]
    argv = mapped_chunk_argv(mapped_placement_argv(
        plan["cells"][index], item_lock=args.item_lock, kvt_root=args.kvt_root,
        placement=args.placement, cpu_offload_gpu_weight=args.cpu_offload_gpu_weight),
        retry_ids=[unit.item_id for unit in selected])
    if any(Path(arg).name in FORBIDDEN_ARGV for arg in argv):
        raise ExecutorError("remote or network command forbidden in local-only lane")
    verify_mapped_chunk(argv, selected, run=local_run)
    prefix = rowlog_prefix(results[index])
    auth = authorization(args.expected_manifest_sha256, args.quiesce_receipt_sha256, args, index, rids, prefix)
    report["authorization"] = auth
    if args.action == "probe":
        report["gpu_after"] = run_guarded_action(
            [*argv, "--probe-load", "--chunk", "0"], args, run=local_run)
        return report
    load_probe(args.probe_report, args.probe_report_sha256, auth)
    if rowlog_prefix(results[index]) != prefix:
        raise ExecutorError("RowLog changed after probe authorization")
    report["gpu_after"] = run_guarded_action(
        [*argv, "--execute", "--chunk", "0", "--shard", "0", "--n-shards", "1"],
        args, run=local_run)
    require_exact_append(results[index], prefix, rids)
    report["executed_rids"] = list(rids)
    return report


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("status", "probe", "execute"))
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--expected-manifest-sha256", required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--expected-plan-sha256", required=True)
    parser.add_argument("--item-lock", type=Path, required=True)
    parser.add_argument("--expected-item-lock-sha256", required=True)
    parser.add_argument("--blocked-manifest", type=Path, required=True)
    parser.add_argument("--expected-source-commit", required=True)
    parser.add_argument("--kvt-root", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--quiesce-receipt", type=Path)
    parser.add_argument("--quiesce-receipt-sha256")
    parser.add_argument("--native-recovery-lock", type=Path)
    parser.add_argument("--mapped-recovery-lock", type=Path)
    parser.add_argument("--probe-report", type=Path)
    parser.add_argument("--probe-report-sha256")
    parser.add_argument("--max-items", type=int, default=4)
    parser.add_argument("--max-gpu0-used-mib", type=int, default=1024)
    parser.add_argument("--max-gpu0-utilization", type=int, default=1)
    parser.add_argument("--placement", choices=PLACEMENTS, required=True)
    parser.add_argument("--cpu-offload-gpu-weight", type=float)
    parser.add_argument("--allow-slow-eager-decode", action="store_true",
                        help="authorize KVT eager-decode fallback for cpu-offload only")
    parser.add_argument("--settle-timeout-seconds", type=float,
                        default=guard.DEFAULT_SETTLE_TIMEOUT_SECONDS)
    parser.add_argument("--settle-poll-seconds", type=float,
                        default=guard.DEFAULT_SETTLE_POLL_SECONDS)
    args = parser.parse_args(argv)
    if args.placement == "full-gpu" and args.cpu_offload_gpu_weight is not None:
        parser.error("--cpu-offload-gpu-weight is valid only with --placement cpu-offload")
    if args.placement != "cpu-offload" and args.allow_slow_eager_decode:
        parser.error("--allow-slow-eager-decode is valid only with --placement cpu-offload")
    if args.action != "status" and (args.quiesce_receipt is None or not args.quiesce_receipt_sha256):
        parser.error("probe/execute require the pinned quiesce receipt")
    if args.action != "status" and (
            args.native_recovery_lock is None or args.mapped_recovery_lock is None):
        parser.error("probe/execute require explicit native and mapped recovery locks")
    if args.action == "execute" and (args.probe_report is None or not args.probe_report_sha256):
        parser.error("execute requires the pinned successful probe report")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    try:
        args = parse_args(argv)
        write_new(args.report, run(args))
    except (ExecutorError, guard.GuardError, OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"FAIL CLOSED: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
