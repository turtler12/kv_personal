#!/usr/bin/env python3
"""Fail-closed single-143GB-H200 executor for 98 frozen native TP2 units.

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
import time
from collections.abc import Callable, Mapping, Sequence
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
    completed_units,
    materialize_argv,
    parse_plan_output,
    require_exact_new_rows,
    sha256_file,
    validate_plan,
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
SINGLE_H200_GPU_SHAPE = "1x141"
MIN_H200_MEMORY_MIB = 140_000
POST_PROBE_IDLE_ATTEMPTS = 12
POST_PROBE_IDLE_SLEEP_SECONDS = 5.0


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
    if output_dir.exists() or output_dir.is_symlink():
        raise ExecutorError(f"refusing to clobber output directory: {output_dir}")
    output_dir.mkdir(parents=True)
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


def single_h200_argv(cell: Mapping[str, Any], *, item_lock: Path, kvt_root: Path) -> list[str]:
    """Rewrite only the frozen TP2 capacity shape to one full-GPU 143GB H200."""
    argv = materialize_argv(cell, item_lock=item_lock, kvt_root=kvt_root)
    index = argv.index("--gpus")
    if argv[index + 1] != "2x80":
        raise ExecutorError("frozen native command no longer uses expected 2x80 placement")
    argv[index + 1] = SINGLE_H200_GPU_SHAPE
    if any(value.startswith("--receiver-") or value == "--native-cpu-offload" for value in argv):
        raise ExecutorError("single-H200 path must remain full-GPU native placement")
    return argv


def check_single_h200(
    *, expected_uuid: str, max_used_mib: int, max_utilization: int, run: Run = subprocess.run,
) -> dict[str, Any]:
    """Require exactly one visible, idle 143GB-class H200 with no compute process."""
    if not expected_uuid:
        raise ExecutorError("--gpu-uuid must be explicit")
    query = _run_checked([
        "nvidia-smi", "--query-gpu=uuid,name,memory.total,memory.used,utilization.gpu",
        "--format=csv,noheader,nounits",
    ], run=run).stdout.splitlines()
    if len(query) != 1:
        raise ExecutorError(f"expected exactly one visible GPU, found {len(query)}")
    fields = [field.strip() for field in query[0].split(",")]
    if len(fields) != 5:
        raise ExecutorError(f"malformed nvidia-smi GPU row: {query[0]!r}")
    uuid, name = fields[:2]
    try:
        total, used, utilization = map(int, fields[2:])
    except ValueError as exc:
        raise ExecutorError(f"malformed nvidia-smi GPU row: {query[0]!r}") from exc
    if uuid != expected_uuid or "H200" not in name.upper() or total < MIN_H200_MEMORY_MIB:
        raise ExecutorError(f"GPU identity/capacity mismatch: uuid={uuid} name={name!r} total={total}")
    if used > max_used_mib or utilization > max_utilization:
        raise ExecutorError(f"GPU is not idle: used={used} MiB utilization={utilization}%")
    apps = _run_checked([
        "nvidia-smi", "--query-compute-apps=gpu_uuid,pid,process_name", "--format=csv,noheader,nounits",
    ], run=run).stdout.strip()
    if apps:
        raise ExecutorError(f"GPU has active compute processes: {apps.splitlines()[:3]}")
    return {"uuid": uuid, "name": name, "memory_total_mib": total,
            "memory_used_mib": used, "utilization_pct": utilization}


def wait_single_h200_idle(
    *,
    expected_uuid: str,
    max_used_mib: int,
    max_utilization: int,
    attempts: int = POST_PROBE_IDLE_ATTEMPTS,
    sleep_seconds: float = POST_PROBE_IDLE_SLEEP_SECONDS,
    run: Run = subprocess.run,
    sleep: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Wait boundedly for probe-load telemetry and compute processes to clear."""
    if attempts < 1:
        raise ExecutorError("post-probe idle attempts must be positive")
    for attempt in range(attempts):
        try:
            return check_single_h200(
                expected_uuid=expected_uuid,
                max_used_mib=max_used_mib,
                max_utilization=max_utilization,
                run=run,
            )
        except ExecutorError as exc:
            transient = str(exc).startswith((
                "GPU is not idle:",
                "GPU has active compute processes:",
            ))
            if not transient or attempt + 1 == attempts:
                if transient:
                    raise ExecutorError(
                        f"GPU did not settle after probe in {attempts} attempts: {exc}"
                    ) from exc
                raise
            sleep(sleep_seconds)
    raise AssertionError("unreachable post-probe idle loop")


def immutable_inputs(paths: Sequence[Path]) -> dict[str, str]:
    """Snapshot required regular source files without following symlinks."""
    inventory: dict[str, str] = {}
    for path in paths:
        if path.is_symlink() or not path.is_file():
            raise ExecutorError(f"immutable source must be a regular file: {path}")
        inventory[str(path.resolve())] = sha256_file(path)
    return inventory


def bounded_resume(
    retry_commands: Sequence[tuple[Unit, list[str]]], pending: Sequence[Unit], max_units: int,
) -> tuple[list[tuple[Unit, list[str]]], list[Unit]]:
    """Select retries first, then pending units, preserving both frozen orders."""
    if not 1 <= max_units <= 32:
        raise ExecutorError("bounded resume size must be between 1 and 32")
    selected_retries = list(retry_commands[:max_units])
    selected_pending = list(pending[:max_units - len(selected_retries)])
    return selected_retries, selected_pending


def native_resume_argv(argv: Sequence[str], pending_ids: Sequence[str]) -> list[str]:
    """Filter frozen missing IDs to the exact ordered pending suffix/subsequence."""
    if len(set(pending_ids)) != len(pending_ids):
        raise ExecutorError("native resume selection repeats an ID")
    pending = set(pending_ids)
    out: list[str] = []
    observed: list[str] = []
    index = 0
    while index < len(argv):
        value = argv[index]
        if value == "--missing-id":
            if index + 1 >= len(argv):
                raise ExecutorError("malformed frozen --missing-id argument")
            item_id = argv[index + 1]
            if item_id in pending:
                out.extend([value, item_id])
                observed.append(item_id)
            index += 2
            continue
        out.append(value)
        index += 1
    if observed != list(pending_ids):
        raise ExecutorError("native resume pending IDs differ from frozen order")
    return out


def native_batch_argv(
    argv: Sequence[str], *, missing_ids: Sequence[str] = (), retry_ids: Sequence[str] = ()
) -> list[str]:
    """Select one exact ordered native batch and coalesce it into one recovery chunk."""
    if not missing_ids and not retry_ids:
        raise ExecutorError("native batch selection is empty")
    selected = [*missing_ids, *retry_ids]
    if len(selected) > 32:
        raise ExecutorError("native batch exceeds maximum size 32")
    if len(set(selected)) != len(selected):
        raise ExecutorError("native batch selection repeats an ID")
    out: list[str] = []
    index = 0
    saw_chunk_max = False
    while index < len(argv):
        value = argv[index]
        if value in {"--missing-id", "--retry-id", "--retry-max-new"}:
            if index + 1 >= len(argv):
                raise ExecutorError(f"malformed frozen {value} argument")
            index += 2
            continue
        if value == "--chunk-max-items":
            if index + 1 >= len(argv) or saw_chunk_max:
                raise ExecutorError("malformed frozen --chunk-max-items argument")
            out.extend([value, str(len(selected))])
            saw_chunk_max = True
            index += 2
            continue
        out.append(value)
        index += 1
    if not saw_chunk_max:
        raise ExecutorError("frozen native argv lacks --chunk-max-items")
    for item_id in missing_ids:
        out.extend(["--missing-id", item_id])
    for item_id in retry_ids:
        out.extend(["--retry-id", item_id])
    if retry_ids:
        out.extend(["--retry-max-new", str(EMERGENT_RETRY_MAX_NEW)])
    return out


def verify_native_batch(
    argv: Sequence[str], units: Sequence[Unit], *, run: Run = subprocess.run
) -> dict[str, Any]:
    """Fail closed unless dry-run chunk zero exactly matches the selected native units."""
    payload = parse_plan_output(_run_checked(argv, run=run))
    chunks = payload.get("chunks")
    expected_ids = [unit.item_id for unit in units]
    expected_tokens = max(unit.tokens for unit in units)
    if (
        not isinstance(chunks, list)
        or len(chunks) != 1
        or chunks[0].get("index") != 0
        or chunks[0].get("count") != len(units)
        or chunks[0].get("ids") != expected_ids
        or chunks[0].get("max_tokens") != expected_tokens
    ):
        raise ExecutorError("dry-run chunk content differs from selected frozen native units")
    if payload.get("placement") != {"pipeline": "normal"}:
        raise ExecutorError("native recovery did not select exact full-GPU normal pipeline placement")
    return payload


def validate_native_batch_rows(
    missing_units: Sequence[Unit], retry_units: Sequence[Unit], result: Path, before: Sequence[str]
) -> set[str]:
    """Require the exact ordered append for the frozen selected first/retry units."""
    after = [row["rid"] for row in _physical_rows(result)]
    before = list(before)
    if after[:len(before)] != before:
        raise ExecutorError(
            "native batch changed existing physical rows: "
            f"before={before} after_prefix={after[:len(before)]}"
        )
    added = after[len(before):]
    first_rows = [f"{unit.item_id}|first" for unit in missing_units]
    explicit_retry_rows = [f"{unit.item_id}|retry" for unit in retry_units]
    allowed_automatic = {f"{unit.item_id}|retry" for unit in missing_units}
    observed_automatic = [rid for rid in added if rid in allowed_automatic]
    automatic_rows = [
        f"{unit.item_id}|retry"
        for unit in missing_units
        if f"{unit.item_id}|retry" in observed_automatic
    ]
    expected = [*first_rows, *automatic_rows, *explicit_retry_rows]
    if added != expected or len(observed_automatic) != len(set(observed_automatic)):
        raise ExecutorError(
            "native batch appended unexpected physical rows: "
            f"expected={expected} added={added}"
        )
    return {rid.removesuffix("|retry") for rid in automatic_rows}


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
    check_single_h200(expected_uuid=args.gpu_uuid, max_used_mib=args.max_used_mib,
                      max_utilization=args.max_utilization, run=run)

    sources_before = immutable_inputs((args.plan, args.item_lock, args.blocked_manifest))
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

    base = single_h200_argv(cell, item_lock=args.item_lock, kvt_root=args.kvt_root)
    resume_base = native_resume_argv(base, [unit.item_id for unit in pending])
    if pending:
        payload = parse_plan_output(_run_checked(resume_base, run=run))
        observed = [item for chunk in payload.get("chunks", []) for item in chunk.get("ids", [])]
        if observed != [unit.item_id for unit in pending] or any(
            chunk.get("count") != 1 for chunk in payload.get("chunks", [])
        ):
            raise ExecutorError("native dry-run pending units differ from frozen plan")

    retry_commands = [
        (
            Unit(unit.cell_index, 0, unit.item_id, "retry", EMERGENT_RETRY_MAX_NEW),
            [unit.item_id],
        )
        for unit in retry_pending
    ]
    selected_retry_commands, selected_pending = bounded_resume(
        retry_commands, pending, args.max_units
    )
    selected_retry_units = [unit for unit, _ids in selected_retry_commands]
    selected_by_id = {
        unit.item_id: unit for unit in [*selected_pending, *selected_retry_units]
    }
    selected = [unit for unit in native if unit.item_id in selected_by_id]
    selected = [selected_by_id[unit.item_id] for unit in selected]
    batch_argv = None
    if selected:
        batch_argv = native_batch_argv(
            resume_base,
            missing_ids=[unit.item_id for unit in selected_pending],
            retry_ids=[unit.item_id for unit in selected_retry_units],
        )
        verify_native_batch(batch_argv, selected, run=run)

    if pending:
        check_protected_workloads(checks, run=run)
        check_single_h200(expected_uuid=args.gpu_uuid, max_used_mib=args.max_used_mib,
                          max_utilization=args.max_utilization, run=run)
        maximum = max(pending, key=lambda unit: (unit.tokens, unit.chunk))
        probe_argv = native_batch_argv(resume_base, missing_ids=[maximum.item_id])
        verify_native_batch(probe_argv, [maximum], run=run)
        _run_checked([*probe_argv, "--probe-load", "--chunk", "0"], run=run)
    elif batch_argv is not None:
        check_protected_workloads(checks, run=run)
        check_single_h200(expected_uuid=args.gpu_uuid, max_used_mib=args.max_used_mib,
                          max_utilization=args.max_utilization, run=run)
        _run_checked([*batch_argv, "--probe-load", "--chunk", "0"], run=run)

    if args.preflight_only:
        if _rowlog_inventory(results, exclude=result) != non_native_before:
            raise ExecutorError("non-native RowLog changed during native preflight")
        if immutable_inputs((args.plan, args.item_lock, args.blocked_manifest)) != sources_before:
            raise ExecutorError("immutable source inputs changed during native preflight")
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

    if batch_argv is not None:
        check_protected_workloads(checks, run=run)
        wait_single_h200_idle(
            expected_uuid=args.gpu_uuid,
            max_used_mib=args.max_used_mib,
            max_utilization=args.max_utilization,
            run=run,
        )
        before = [row["rid"] for row in _physical_rows(result)]
        _run_checked(
            [*batch_argv, "--execute", "--chunk", "0", "--shard", "0", "--n-shards", "1"],
            run=run,
        )
        automatic_retries = validate_native_batch_rows(
            selected_pending, selected_retry_units, result, before
        )
        now = completed_units(native, results)
        expected_new = {
            (unit.cell_index, unit.item_id, unit.pass_name) for unit in selected_pending
        }
        if not expected_new <= now or len(now) != len(completed) + len(expected_new):
            raise ExecutorError("execution did not add exactly expected native rows: cell 3")
        completed = now
        emergent_retries.update((3, item_id) for item_id in automatic_retries)
        emergent_retries.update((3, unit.item_id) for unit in selected_retry_units)

        newly_pending = [
            unit for unit in selected_pending if canonical_retry_state(unit, result) == "pending"
        ]
        if newly_pending:
            emergent_units = [
                Unit(3, 0, unit.item_id, "retry", EMERGENT_RETRY_MAX_NEW)
                for unit in newly_pending
            ]
            retry_argv = native_batch_argv(
                resume_base, retry_ids=[unit.item_id for unit in emergent_units]
            )
            verify_native_batch(retry_argv, emergent_units, run=run)
            check_protected_workloads(checks, run=run)
            check_single_h200(expected_uuid=args.gpu_uuid, max_used_mib=args.max_used_mib,
                              max_utilization=args.max_utilization, run=run)
            _run_checked([*retry_argv, "--probe-load", "--chunk", "0"], run=run)
            check_protected_workloads(checks, run=run)
            wait_single_h200_idle(
                expected_uuid=args.gpu_uuid,
                max_used_mib=args.max_used_mib,
                max_utilization=args.max_utilization,
                run=run,
            )
            retry_before = {row["rid"] for row in _physical_rows(result)}
            _run_checked(
                [*retry_argv, "--execute", "--chunk", "0", "--shard", "0", "--n-shards", "1"],
                run=run,
            )
            require_exact_new_rows(
                result, retry_before, {f"{unit.item_id}|retry" for unit in emergent_units}
            )
            emergent_retries.update((3, unit.item_id) for unit in emergent_units)

    completed = completed_units(native, results)
    selected_ids = {unit.item_id for unit in selected_pending}
    selected_ids.update(unit.item_id for unit, _argv in selected_retry_commands)
    still_pending = [
        unit.item_id for unit in native
        if unit.item_id in selected_ids and canonical_retry_state(unit, result) == "pending"
    ]
    if still_pending:
        raise ExecutorError(f"final native emergent retries remain pending: {still_pending[:3]}")
    if _rowlog_inventory(results, exclude=result) != non_native_before:
        raise ExecutorError("non-native RowLog changed during native execution")
    if immutable_inputs((args.plan, args.item_lock, args.blocked_manifest)) != sources_before:
        raise ExecutorError("immutable source inputs changed during native execution")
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
    parser.add_argument("--gpu-uuid", required=True)
    parser.add_argument("--protected-check-json", action="append", required=True)
    parser.add_argument("--max-used-mib", type=int, default=1024)
    parser.add_argument("--max-utilization", type=int, default=1)
    parser.add_argument("--max-units", type=int, default=8,
                        help="bounded canonical units to execute in this invocation (1..32)")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args(argv)
    if not 1 <= args.max_units <= 32:
        parser.error("--max-units must be between 1 and 32")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    try:
        execute(_parse_args(argv))
    except (ExecutorError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
