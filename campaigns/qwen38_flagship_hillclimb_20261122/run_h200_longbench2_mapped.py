#!/usr/bin/env python3
"""Checksum-gated, resumable H200 launcher for the frozen LongBench2 mapped IDs.

``status`` performs local validation only. ``probe`` and ``execute`` are explicit
operator actions and reuse the guarded mapped executor's placement, host checks,
chunk construction, and chunk verification. No command contacts a remote host.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from campaigns.qwen38_flagship_hillclimb_20261122 import write_preserved_root_checksums
from campaigns.qwen38_flagship_hillclimb_20261122.execute_mapped_offload_plan import (
    _check_host,
    mapped_chunk_argv,
    mapped_offload_argv,
    validate_mapped_batch_rows,
    verify_mapped_chunk,
)
from campaigns.qwen38_flagship_hillclimb_20261122.execute_tp2_blocked_plan import (
    ExecutorError,
    Unit,
    _load_object,
    _physical_rows,
    _run_checked,
    canonical_json_sha256,
    canonical_retry_state,
    completed_units,
    require_exact_new_rows,
    sha256_file,
    validate_plan,
    verify_source_commit,
)

FORMAT = "qwen38-h200-longbench2-mapped-acceleration-v1"
DEFAULT_MANIFEST = Path(__file__).with_name("h200_longbench2_mapped_manifest_20261124.json")
MAX_BATCH = 32


def _ordered_ids_sha256(ids: Sequence[str]) -> str:
    payload = json.dumps(list(ids), separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def _load_manifest(path: Path) -> dict[str, Any]:
    value = _load_object(path)
    if value.get("format") != FORMAT:
        raise ExecutorError("unsupported H200 LongBench2 acceleration manifest")
    return value


def validate_manifest(manifest: Mapping[str, Any], plan: Mapping[str, Any]) -> tuple[int, ...]:
    if manifest.get("source_commit") != plan.get("source_commit"):
        raise ExecutorError("manifest source commit does not match plan")
    if manifest.get("item_lock_sha256") != plan.get("item_lock_sha256"):
        raise ExecutorError("manifest item-lock checksum does not match plan")
    if manifest.get("blocked_manifest_canonical_sha256") != plan.get("blocked_manifest_sha256"):
        raise ExecutorError("manifest blocked-manifest checksum does not match plan")
    targets = manifest.get("targets")
    if not isinstance(targets, list) or not targets:
        raise ExecutorError("manifest targets must be a nonempty list")
    cells = {cell["index"]: cell for cell in plan["cells"]}
    indices: list[int] = []
    total = 0
    for target in targets:
        if not isinstance(target, Mapping) or not isinstance(target.get("cell_index"), int):
            raise ExecutorError("manifest target is malformed")
        index = target["cell_index"]
        if index in indices or index not in cells:
            raise ExecutorError(f"manifest target cell is duplicate or absent: {index}")
        cell = cells[index]
        expected = {
            "eval_id": cell.get("eval_id"),
            "arm": cell.get("arm"),
            "result_key": cell.get("result_key"),
            "canonical_result_relative": cell.get("canonical_result_relative"),
            "id_count": cell.get("id_count"),
        }
        if any(target.get(key) != value for key, value in expected.items()):
            raise ExecutorError(f"manifest identity mismatch for cell {index}")
        ids = [unit["id"] for unit in cell["units"]]
        if _ordered_ids_sha256(ids) != target.get("ordered_ids_sha256"):
            raise ExecutorError(f"manifest ordered-ID checksum mismatch for cell {index}")
        indices.append(index)
        total += len(ids)
    if total != manifest.get("total_id_count"):
        raise ExecutorError("manifest total ID count mismatch")
    return tuple(indices)


def verify_preservation(root: Path, record_path: Path, manifest: Mapping[str, Any]) -> None:
    record = _load_object(record_path)
    requirement = manifest.get("native_preservation")
    if not isinstance(requirement, Mapping) or record.get("format") != requirement.get("format"):
        raise ExecutorError("native preservation record format mismatch")
    resolved = root.resolve()
    if record.get("root") != str(resolved):
        raise ExecutorError("native preservation record root mismatch")
    files = write_preserved_root_checksums._inventory(resolved)
    if files != record.get("files"):
        raise ExecutorError("native preserved root no longer matches its checksum record")
    if write_preserved_root_checksums._canonical_inventory_sha256(files) != record.get("inventory_sha256"):
        raise ExecutorError("native preservation inventory checksum mismatch")
    required = requirement.get("required_relative")
    if required not in {entry["path"] for entry in files}:
        raise ExecutorError("native preservation record lacks the completed native shard")


def pending_for_targets(units: Sequence[Unit], results: Mapping[int, Path], indices: Sequence[int]) -> list[Unit]:
    selected = [unit for unit in units if unit.cell_index in indices]
    completed = completed_units(selected, results)
    pending: list[Unit] = []
    for unit in selected:
        key = (unit.cell_index, unit.item_id, unit.pass_name)
        retry_state = canonical_retry_state(unit, results[unit.cell_index])
        if key not in completed:
            pending.append(unit)
        elif unit.pass_name == "first" and retry_state == "pending":
            pending.append(Unit(unit.cell_index, unit.chunk, unit.item_id, "retry", 8192))
    return pending


def next_batch(pending: Sequence[Unit], batch_size: int) -> list[Unit]:
    if batch_size < 1 or batch_size > MAX_BATCH:
        raise ExecutorError(f"--batch-size must be between 1 and {MAX_BATCH}")
    if not pending:
        return []
    index = pending[0].cell_index
    return [unit for unit in pending if unit.cell_index == index][:batch_size]


def mapped_full_gpu_argv(cell: Mapping[str, Any], *, item_lock: Path, kvt_root: Path) -> list[str]:
    """Rewrite one frozen mapped cell to exact single-H200 full-GPU placement."""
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
    if "--receiver-cpu-offload" in out:
        raise ExecutorError(f"cell {cell.get('index')}: full-GPU placement unexpectedly enables CPU offload")
    out.extend(["--mapped-source-device", "cuda:0"])
    return out


def placement_argv(
    cell: Mapping[str, Any], *, placement: str, item_lock: Path, kvt_root: Path,
    cpu_offload_gpu_weight: float,
) -> list[str]:
    if placement == "full-gpu":
        return mapped_full_gpu_argv(cell, item_lock=item_lock, kvt_root=kvt_root)
    if placement == "offload":
        return mapped_offload_argv(
            cell, item_lock=item_lock, kvt_root=kvt_root,
            cpu_offload_gpu_weight=cpu_offload_gpu_weight,
        )
    raise ExecutorError(f"unsupported placement: {placement}")


def run(args: argparse.Namespace, command_runner=subprocess.run) -> dict[str, Any]:
    manifest = _load_manifest(args.manifest)
    plan = _load_object(args.plan)
    if sha256_file(args.manifest) != args.expected_manifest_sha256:
        raise ExecutorError("manifest SHA256 does not match --expected-manifest-sha256")
    if sha256_file(args.plan) != manifest.get("plan_sha256"):
        raise ExecutorError("plan SHA256 does not match manifest")
    if sha256_file(args.item_lock) != manifest.get("item_lock_sha256"):
        raise ExecutorError("item-lock SHA256 does not match manifest")
    blocked = _load_object(args.blocked_manifest)
    if canonical_json_sha256(blocked) != manifest.get("blocked_manifest_canonical_sha256"):
        raise ExecutorError("blocked-manifest checksum does not match manifest")
    indices = validate_manifest(manifest, plan)
    verify_preservation(args.preserved_native_root, args.preservation_record, manifest)
    units, results = validate_plan(
        plan, plan_path=args.plan, expected_plan_sha256=manifest["plan_sha256"],
        expected_source_commit=manifest["source_commit"], item_lock=args.item_lock,
        blocked_manifest=args.blocked_manifest, kvt_root=args.kvt_root,
    )
    pending = pending_for_targets(units, results, indices)
    batch = next_batch(pending, args.batch_size)
    report: dict[str, Any] = {
        "format": "qwen38-h200-longbench2-mapped-status-v1",
        "target_cells": list(indices),
        "target_ids": manifest["total_id_count"],
        "pending_ids": len(pending),
        "next_cell": batch[0].cell_index if batch else None,
        "next_ids": [unit.item_id for unit in batch],
        "action": args.action,
        "placement": args.placement,
    }
    if args.action == "status" or not batch:
        return report

    verify_source_commit(manifest["source_commit"], run=command_runner)
    checks = [json.loads(value) for value in args.protected_check_json]
    if not all(isinstance(check, list) for check in checks):
        raise ExecutorError("each --protected-check-json must decode to an argv list")
    _check_host(checks, args.authorized_gpu, args.max_used_mib, command_runner)
    cell = plan["cells"][batch[0].cell_index]
    missing = [unit.item_id for unit in batch if unit.pass_name == "first"]
    retries = [unit.item_id for unit in batch if unit.pass_name == "retry"]
    base_argv = placement_argv(
        cell, placement=args.placement, item_lock=args.item_lock, kvt_root=args.kvt_root,
        cpu_offload_gpu_weight=args.cpu_offload_gpu_weight,
    )
    argv = mapped_chunk_argv(
        base_argv,
        missing_ids=missing, retry_ids=retries,
    )
    verify_mapped_chunk(argv, batch, run=command_runner)
    _run_checked([*argv, "--probe-load", "--chunk", "0"], run=command_runner)
    if args.action == "probe":
        return report

    _check_host(checks, args.authorized_gpu, args.max_used_mib, command_runner)
    result = results[batch[0].cell_index]
    before = {row["rid"] for row in _physical_rows(result)}
    _run_checked([*argv, "--execute", "--chunk", "0", "--shard", "0", "--n-shards", "1"], run=command_runner)
    automatic = validate_mapped_batch_rows(
        [unit for unit in batch if unit.pass_name == "first"],
        [unit for unit in batch if unit.pass_name == "retry"], result, before,
    )
    retry_units = [Unit(batch[0].cell_index, 0, item_id, "retry", 8192) for item_id in automatic]
    if retry_units:
        retry_argv = mapped_chunk_argv(
            placement_argv(
                cell, placement=args.placement, item_lock=args.item_lock, kvt_root=args.kvt_root,
                cpu_offload_gpu_weight=args.cpu_offload_gpu_weight,
            ),
            retry_ids=[unit.item_id for unit in retry_units],
        )
        verify_mapped_chunk(retry_argv, retry_units, run=command_runner)
        _check_host(checks, args.authorized_gpu, args.max_used_mib, command_runner)
        retry_before = {row["rid"] for row in _physical_rows(result)}
        _run_checked([*retry_argv, "--execute", "--chunk", "0", "--shard", "0", "--n-shards", "1"], run=command_runner)
        require_exact_new_rows(result, retry_before, {f"{unit.item_id}|retry" for unit in retry_units})
    report["executed_ids"] = [unit.item_id for unit in batch]
    return report


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("status", "probe", "execute"))
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--expected-manifest-sha256", required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--item-lock", type=Path, required=True)
    parser.add_argument("--blocked-manifest", type=Path, required=True)
    parser.add_argument("--preserved-native-root", type=Path, required=True)
    parser.add_argument("--preservation-record", type=Path, required=True)
    parser.add_argument("--kvt-root", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--authorized-gpu", type=int)
    parser.add_argument("--protected-check-json", action="append", default=[])
    parser.add_argument("--max-used-mib", type=int, default=1024)
    parser.add_argument("--placement", choices=("offload", "full-gpu"), default="offload")
    parser.add_argument("--cpu-offload-gpu-weight", type=float, default=1.0)
    args = parser.parse_args(argv)
    if args.action != "status" and (args.authorized_gpu is None or not args.protected_check_json):
        parser.error("probe/execute require --authorized-gpu and --protected-check-json")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    try:
        report = run(_parse_args(argv))
    except (ExecutorError, OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"FAIL CLOSED: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
