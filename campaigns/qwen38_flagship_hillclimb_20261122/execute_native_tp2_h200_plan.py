#!/usr/bin/env python3
"""Fail-closed full-GPU H200 executor for exactly 98 frozen native TP2 units.

This local-only adapter validates the complete immutable 391-unit TP2 plan, selects
only its 98 ``native:receiver`` units, preserves the plan's canonical result path
and RowLog shard 0/1 contract, and resumes by exact ``(cell, id, pass)`` identity.
It never invokes remote commands, signals processes, or rewrites result keys.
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

from campaigns.qwen38_flagship_hillclimb_20261122.execute_tp2_blocked_plan import (
    EMERGENT_RETRY_MAX_NEW,
    ExecutorError,
    Run,
    Unit,
    _load_object,
    _physical_rows,
    _run_checked,
    canonical_retry_state,
    check_protected_workloads,
    check_two_idle_gpus,
    completed_units,
    emergent_retry_argv,
    materialize_argv,
    parse_plan_output,
    require_exact_new_rows,
    sha256_file,
    validate_first_execution_rows,
    validate_plan,
    verify_current_chunk_zero,
    verify_source_commit,
)
from kvt.store.rowlog import shard_path

EXPECTED_MAPPED_IDS = 293
EXPECTED_NATIVE_IDS = 98
EXPECTED_NATIVE_CELL = 3
EXPECTED_NATIVE_RESULT_KEY = "5513c3da75df92dd"
EXPECTED_NATIVE_RESULT_RELATIVE = (
    "results/parity_mrcr200@off/native/qwen3.8-27b/5513c3da75df92dd.jsonl"
)


def select_native_units(plan: Mapping[str, Any], units: Sequence[Unit]) -> list[Unit]:
    """Select the exact frozen native partition and reject any identity drift."""
    cells = {int(cell["index"]): cell for cell in plan["cells"]}
    native: list[Unit] = []
    mapped = 0
    for unit in units:
        cell = cells[unit.cell_index]
        arm = cell.get("arm")
        if isinstance(arm, str) and arm.startswith("map:"):
            mapped += 1
            continue
        if arm != "native:receiver":
            raise ExecutorError(f"cell {unit.cell_index}: unsupported arm kind: {arm!r}")
        if cell.get("placement") != {"pipeline": "normal", "tensor_parallel": 2}:
            raise ExecutorError(f"cell {unit.cell_index}: unexpected native TP2 placement")
        if unit.cell_index != EXPECTED_NATIVE_CELL:
            raise ExecutorError(f"native unit escaped canonical cell {EXPECTED_NATIVE_CELL}: {unit}")
        native.append(unit)
    cell = cells.get(EXPECTED_NATIVE_CELL)
    if (
        mapped != EXPECTED_MAPPED_IDS
        or len(native) != EXPECTED_NATIVE_IDS
        or cell is None
        or cell.get("id_count") != EXPECTED_NATIVE_IDS
        or cell.get("result_key") != EXPECTED_NATIVE_RESULT_KEY
        or cell.get("canonical_result_relative") != EXPECTED_NATIVE_RESULT_RELATIVE
    ):
        raise ExecutorError(
            f"native partition mismatch: mapped={mapped} native={len(native)} cell={cell!r}"
        )
    return native


def _rowlog_inventory(results: Mapping[int, Path], *, exclude: Path) -> dict[str, str]:
    """Hash every existing non-native canonical base/shard without following links."""
    inventory: dict[str, str] = {}
    excluded = exclude.resolve()
    for base in sorted(set(results.values())):
        if base.resolve() == excluded:
            continue
        for path in (base, *sorted(base.parent.glob(f"{base.stem}.shard*.jsonl"))):
            if not path.exists():
                continue
            if path.is_symlink() or not path.is_file():
                raise ExecutorError(f"refusing non-regular non-native RowLog: {path}")
            inventory[str(path.resolve())] = sha256_file(path)
    return inventory


def _write_outputs(
    output_dir: Path,
    *,
    plan_path: Path,
    item_lock: Path,
    blocked_manifest: Path,
    result: Path,
    units: Sequence[Unit],
    completed: set[tuple[int, str, str]],
    emergent_retries: set[tuple[int, str]],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    files = {"blocked_manifest": blocked_manifest, "item_lock": item_lock, "plan": plan_path}
    for label, path in (("native_base", result), ("native_shard0", shard_path(result, 0))):
        if path.exists():
            files[label] = path
    inventory = [
        {"label": label, "path": str(path.resolve()), "sha256": sha256_file(path), "bytes": path.stat().st_size}
        for label, path in sorted(files.items())
    ]
    summary = {
        "format": "qwen38-native-tp2-h200-execution-summary-v1",
        "planned_logical": len(units),
        "completed_logical": len(completed),
        "logical_coverage_exact": len(completed) == EXPECTED_NATIVE_IDS,
        "emergent_retry_rows": len(emergent_retries),
        "result_key": EXPECTED_NATIVE_RESULT_KEY,
        "rowlog_shard": 0,
        "rowlog_n_shards": 1,
        "inventory_sha256": hashlib.sha256(
            (json.dumps(inventory, sort_keys=True, separators=(",", ":")) + "\n").encode()
        ).hexdigest(),
    }
    (output_dir / "sha256-inventory.json").write_text(json.dumps(inventory, indent=2, sort_keys=True) + "\n")
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")


def execute(args: argparse.Namespace, run: Run = subprocess.run) -> None:
    plan = _load_object(args.plan)
    all_units, results = validate_plan(
        plan,
        plan_path=args.plan,
        expected_plan_sha256=args.expected_plan_sha256,
        expected_source_commit=args.expected_source_commit,
        item_lock=args.item_lock,
        blocked_manifest=args.blocked_manifest,
        kvt_root=args.kvt_root,
    )
    native = select_native_units(plan, all_units)
    result = results[EXPECTED_NATIVE_CELL]
    if result.stem != EXPECTED_NATIVE_RESULT_KEY:
        raise ExecutorError("canonical native result-key semantics changed")
    verify_source_commit(args.expected_source_commit, run=run)
    checks = [json.loads(value) for value in args.protected_check_json]
    if not all(isinstance(check, list) for check in checks):
        raise ExecutorError("each --protected-check-json must decode to an argv list")
    check_protected_workloads(checks, run=run)
    check_two_idle_gpus(args.authorized_gpu, max_used_mib=args.max_used_mib, run=run)

    non_native_before = _rowlog_inventory(results, exclude=result)
    cells = {int(cell["index"]): cell for cell in plan["cells"]}
    cell = cells[EXPECTED_NATIVE_CELL]
    completed = completed_units(native, results)
    emergent_retries = {
        (unit.cell_index, unit.item_id)
        for unit in native
        if canonical_retry_state(unit, result) == "complete"
    }
    retry_pending = [unit for unit in native if canonical_retry_state(unit, result) == "pending"]
    logical_completed = completed - {
        (unit.cell_index, unit.item_id, unit.pass_name) for unit in retry_pending
    }
    pending = [
        unit for unit in native if (unit.cell_index, unit.item_id, unit.pass_name) not in completed
    ]

    argv = materialize_argv(cell, item_lock=args.item_lock, kvt_root=args.kvt_root)
    payload = parse_plan_output(_run_checked(argv, run=run))
    observed = [item for chunk in payload.get("chunks", []) for item in chunk.get("ids", [])]
    if observed != [unit.item_id for unit in pending] or any(
        chunk.get("count") != 1 for chunk in payload.get("chunks", [])
    ):
        raise ExecutorError("native dry-run pending units differ from frozen plan")

    retry_commands: list[tuple[Unit, list[str]]] = []
    for unit in retry_pending:
        retry_argv = emergent_retry_argv(argv, unit.item_id)
        retry_unit = Unit(unit.cell_index, 0, unit.item_id, "retry", EMERGENT_RETRY_MAX_NEW)
        verify_current_chunk_zero(retry_argv, retry_unit, run=run)
        retry_commands.append((retry_unit, retry_argv))

    if pending:
        check_protected_workloads(checks, run=run)
        check_two_idle_gpus(args.authorized_gpu, max_used_mib=args.max_used_mib, run=run)
        maximum = max(pending, key=lambda unit: (unit.tokens, unit.chunk))
        _run_checked([*argv, "--probe-load", "--chunk", str(pending.index(maximum))], run=run)
    for _unit, retry_argv in retry_commands:
        check_protected_workloads(checks, run=run)
        check_two_idle_gpus(args.authorized_gpu, max_used_mib=args.max_used_mib, run=run)
        _run_checked([*retry_argv, "--probe-load", "--chunk", "0"], run=run)

    if args.preflight_only:
        if _rowlog_inventory(results, exclude=result) != non_native_before:
            raise ExecutorError("non-native RowLog changed during native preflight")
        _write_outputs(
            args.output_dir,
            plan_path=args.plan,
            item_lock=args.item_lock,
            blocked_manifest=args.blocked_manifest,
            result=result,
            units=native,
            completed=logical_completed,
            emergent_retries=emergent_retries,
        )
        return

    for retry_unit, retry_argv in retry_commands:
        check_protected_workloads(checks, run=run)
        check_two_idle_gpus(args.authorized_gpu, max_used_mib=args.max_used_mib, run=run)
        verify_current_chunk_zero(retry_argv, retry_unit, run=run)
        before = {row["rid"] for row in _physical_rows(result)}
        _run_checked([*retry_argv, "--execute", "--chunk", "0", "--shard", "0", "--n-shards", "1"], run=run)
        require_exact_new_rows(result, before, {f"{retry_unit.item_id}|retry"})
        emergent_retries.add((retry_unit.cell_index, retry_unit.item_id))

    for unit in pending:
        check_protected_workloads(checks, run=run)
        check_two_idle_gpus(args.authorized_gpu, max_used_mib=args.max_used_mib, run=run)
        before = {row["rid"] for row in _physical_rows(result)}
        verify_current_chunk_zero(argv, unit, run=run)
        _run_checked([*argv, "--execute", "--chunk", "0", "--shard", "0", "--n-shards", "1"], run=run)
        automatic_retry = (
            validate_first_execution_rows(unit, result, before)
            if unit.pass_name == "first"
            else False
        )
        if unit.pass_name != "first":
            require_exact_new_rows(result, before, {f"{unit.item_id}|{unit.pass_name}"})
        now = completed_units(native, results)
        key = (unit.cell_index, unit.item_id, unit.pass_name)
        if key not in now or len(now) != len(completed) + 1:
            raise ExecutorError(f"execution did not add exactly expected native row: {key}")
        completed = now
        if automatic_retry:
            emergent_retries.add((unit.cell_index, unit.item_id))
        if canonical_retry_state(unit, result) == "pending":
            retry_unit = Unit(unit.cell_index, 0, unit.item_id, "retry", EMERGENT_RETRY_MAX_NEW)
            retry_argv = emergent_retry_argv(argv, unit.item_id)
            verify_current_chunk_zero(retry_argv, retry_unit, run=run)
            check_protected_workloads(checks, run=run)
            check_two_idle_gpus(args.authorized_gpu, max_used_mib=args.max_used_mib, run=run)
            _run_checked([*retry_argv, "--probe-load", "--chunk", "0"], run=run)
            verify_current_chunk_zero(retry_argv, retry_unit, run=run)
            retry_before = {row["rid"] for row in _physical_rows(result)}
            _run_checked([*retry_argv, "--execute", "--chunk", "0", "--shard", "0", "--n-shards", "1"], run=run)
            require_exact_new_rows(result, retry_before, {f"{unit.item_id}|retry"})
            emergent_retries.add((unit.cell_index, unit.item_id))

    expected = {(unit.cell_index, unit.item_id, unit.pass_name) for unit in native}
    if completed != expected or len(completed) != EXPECTED_NATIVE_IDS:
        raise ExecutorError(f"final exact native coverage mismatch: {len(completed)}/{EXPECTED_NATIVE_IDS}")
    still_pending = [unit.item_id for unit in native if canonical_retry_state(unit, result) == "pending"]
    if still_pending:
        raise ExecutorError(f"final native emergent retries remain pending: {still_pending[:3]}")
    if _rowlog_inventory(results, exclude=result) != non_native_before:
        raise ExecutorError("non-native RowLog changed during native execution")
    _write_outputs(
        args.output_dir,
        plan_path=args.plan,
        item_lock=args.item_lock,
        blocked_manifest=args.blocked_manifest,
        result=result,
        units=native,
        completed=completed,
        emergent_retries=emergent_retries,
    )


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--expected-plan-sha256", required=True)
    parser.add_argument("--expected-source-commit", required=True)
    parser.add_argument("--item-lock", type=Path, required=True)
    parser.add_argument("--blocked-manifest", type=Path, required=True)
    parser.add_argument("--kvt-root", type=Path, required=True)
    parser.add_argument("--authorized-gpu", type=int, action="append", required=True)
    parser.add_argument("--protected-check-json", action="append", required=True)
    parser.add_argument("--max-used-mib", type=int, default=1024)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--preflight-only", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    try:
        execute(_parse_args(argv))
    except (ExecutorError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
