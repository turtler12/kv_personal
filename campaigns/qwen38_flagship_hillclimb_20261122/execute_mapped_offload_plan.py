#!/usr/bin/env python3
"""Fail-closed single-GPU executor for mapped units in the frozen TP2 plan.

This adapter validates the complete immutable 391-unit TP2 plan, executes only its
293 mapped logical units on one idle 80GB GPU, and rewrites mapped placement to
``--gpus 1x80 --receiver-cpu-offload --mapped-source-device cuda:0``. The 98 native
units and their RowLogs are
required to remain untouched and pending for the original TP2 executor.
"""
from __future__ import annotations

import argparse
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
    completed_units,
    parse_plan_output,
    require_exact_new_rows,
    validate_plan,
    verify_source_commit,
    write_outputs,
)

EXPECTED_MAPPED_IDS = 293
EXPECTED_NATIVE_IDS = 98
MIN_80GB_GPU_MIB = 80_000


def split_mapped_native(
    plan: Mapping[str, Any], units: Sequence[Unit]
) -> tuple[list[Unit], list[Unit]]:
    """Split validated units by frozen arm kind and enforce the exact campaign partition."""
    cells = {int(cell["index"]): cell for cell in plan["cells"]}
    mapped: list[Unit] = []
    native: list[Unit] = []
    for unit in units:
        arm = cells[unit.cell_index].get("arm")
        placement = cells[unit.cell_index].get("placement")
        if isinstance(arm, str) and arm.startswith("map:"):
            if placement != {"source_devices": ["cpu"], "receiver_devices": ["cuda:0", "cuda:1"]}:
                raise ExecutorError(f"cell {unit.cell_index}: unexpected frozen mapped placement")
            mapped.append(unit)
        elif isinstance(arm, str) and arm.startswith("native:"):
            if placement != {"pipeline": "normal", "tensor_parallel": 2}:
                raise ExecutorError(f"cell {unit.cell_index}: unexpected frozen native placement")
            native.append(unit)
        else:
            raise ExecutorError(f"cell {unit.cell_index}: unsupported arm kind: {arm!r}")
    if len(mapped) != EXPECTED_MAPPED_IDS or len(native) != EXPECTED_NATIVE_IDS:
        raise ExecutorError(
            f"mapped/native partition mismatch: mapped={len(mapped)} native={len(native)}"
        )
    return mapped, native


def check_one_idle_gpu(gpu: int, *, max_used_mib: int, run: Run = subprocess.run) -> None:
    if gpu < 0:
        raise ExecutorError("--authorized-gpu must be non-negative")
    query = _run_checked(
        ["nvidia-smi", "--query-gpu=index,uuid,memory.total,memory.used", "--format=csv,noheader,nounits"],
        run=run,
    ).stdout
    observed: dict[int, tuple[str, int, int]] = {}
    for line in query.splitlines():
        fields = [part.strip() for part in line.split(",")]
        if len(fields) != 4:
            raise ExecutorError(f"malformed nvidia-smi GPU row: {line!r}")
        try:
            index, total, used = int(fields[0]), int(fields[2]), int(fields[3])
        except ValueError as exc:
            raise ExecutorError(f"malformed nvidia-smi GPU row: {line!r}") from exc
        if not fields[1] or index in observed:
            raise ExecutorError(f"ambiguous nvidia-smi GPU row: {line!r}")
        observed[index] = (fields[1], total, used)
    if gpu not in observed:
        raise ExecutorError(f"authorized GPU index is not visible: {gpu}")
    uuid, total, used = observed[gpu]
    if total < MIN_80GB_GPU_MIB or used > max_used_mib:
        raise ExecutorError(f"GPU {gpu} is not an idle 80GB-class device: total={total} MiB used={used} MiB")
    apps = _run_checked(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,process_name", "--format=csv,noheader,nounits"],
        run=run,
    ).stdout
    for line in apps.splitlines():
        fields = [part.strip() for part in line.split(",", 2)]
        if len(fields) != 3 or not all(fields):
            raise ExecutorError(f"malformed nvidia-smi compute-app row: {line!r}")
        if fields[0] == uuid:
            raise ExecutorError("authorized GPU has active compute processes; executor will not touch it")


def mapped_offload_argv(
    cell: Mapping[str, Any], *, item_lock: Path, kvt_root: Path, cpu_offload_gpu_weight: float = 1.0
) -> list[str]:
    """Materialize one frozen mapped argv and replace only its placement contract."""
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
            out.append("--receiver-cpu-offload")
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
    if not saw_gpus or not saw_receiver or out.count("--receiver-cpu-offload") != 1:
        raise ExecutorError(f"cell {cell.get('index')}: incomplete mapped offload rewrite")
    out.extend(["--mapped-source-device", "cuda:0"])
    if cpu_offload_gpu_weight <= 0:
        raise ExecutorError("--cpu-offload-gpu-weight must be positive")
    if cpu_offload_gpu_weight != 1.0:
        out.extend(["--cpu-offload-gpu-weight", str(cpu_offload_gpu_weight)])
    return out


def mapped_chunk_argv(
    argv: Sequence[str], *, missing_ids: Sequence[str] = (), retry_ids: Sequence[str] = ()
) -> list[str]:
    """Select one exact ordered cell batch and coalesce it into one recovery chunk."""
    if not missing_ids and not retry_ids:
        raise ExecutorError("mapped chunk selection is empty")
    selected = [*missing_ids, *retry_ids]
    if len(set(selected)) != len(selected):
        raise ExecutorError("mapped chunk selection repeats an ID")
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
        raise ExecutorError("frozen mapped argv lacks --chunk-max-items")
    for item_id in missing_ids:
        out.extend(["--missing-id", item_id])
    for item_id in retry_ids:
        out.extend(["--retry-id", item_id])
    if retry_ids:
        out.extend(["--retry-max-new", str(EMERGENT_RETRY_MAX_NEW)])
    return out


def verify_mapped_chunk(
    argv: Sequence[str], units: Sequence[Unit], *, run: Run = subprocess.run
) -> dict[str, Any]:
    """Fail closed unless dry-run chunk zero exactly matches the selected frozen units."""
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
        raise ExecutorError("dry-run chunk content differs from selected frozen mapped units")
    return payload


def validate_mapped_batch_rows(
    missing_units: Sequence[Unit], retry_units: Sequence[Unit], result: Path, before: set[str]
) -> set[str]:
    """Require selected first/retry rows, allowing only canonical automatic retries."""
    after = {row["rid"] for row in _physical_rows(result)}
    added = after - before
    removed = before - after
    required = {f"{unit.item_id}|first" for unit in missing_units}
    required |= {f"{unit.item_id}|retry" for unit in retry_units}
    allowed_retries = {f"{unit.item_id}|retry" for unit in missing_units}
    if removed or not required <= added or not added <= required | allowed_retries:
        raise ExecutorError(
            "mapped batch changed unexpected physical rows: "
            f"added={sorted(added)} removed={sorted(removed)}"
        )
    return {rid.removesuffix("|retry") for rid in (added - required) & allowed_retries}


def classify_mapped_pending(
    mapped: Sequence[Unit], results: Mapping[int, Path], completed: set[tuple[int, str, str]]
) -> tuple[list[Unit], list[Unit], list[Unit]]:
    """Separate absent first passes, frozen retries, and emergent retries."""
    pending_first = [
        unit for unit in mapped
        if unit.pass_name == "first"
        and (unit.cell_index, unit.item_id, unit.pass_name) not in completed
    ]
    explicit_retry_pending = [
        unit for unit in mapped
        if unit.pass_name == "retry"
        and (unit.cell_index, unit.item_id, unit.pass_name) not in completed
    ]
    emergent_retry_pending = [
        unit for unit in mapped
        if unit.pass_name == "first"
        and canonical_retry_state(unit, results[unit.cell_index]) == "pending"
    ]
    return pending_first, explicit_retry_pending, emergent_retry_pending


def _rid_snapshot(result: Path) -> tuple[str, ...]:
    return tuple(row["rid"] for row in _physical_rows(result))


def _check_host(checks: Sequence[Sequence[str]], gpu: int, max_used_mib: int, run: Run) -> None:
    check_protected_workloads(checks, run=run)
    check_one_idle_gpu(gpu, max_used_mib=max_used_mib, run=run)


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
    mapped, native = split_mapped_native(plan, all_units)
    verify_source_commit(args.expected_source_commit, run=run)
    checks = [json.loads(value) for value in args.protected_check_json]
    if not all(isinstance(check, list) for check in checks):
        raise ExecutorError("each --protected-check-json must decode to an argv list")
    _check_host(checks, args.authorized_gpu, args.max_used_mib, run)

    cells = {int(cell["index"]): cell for cell in plan["cells"]}
    native_completed = completed_units(native, results)
    if native_completed:
        raise ExecutorError(f"native TP2 units are not pending: {len(native_completed)}/{EXPECTED_NATIVE_IDS}")
    native_cells = {unit.cell_index for unit in native}
    native_before = {index: _rid_snapshot(results[index]) for index in native_cells}

    completed = completed_units(mapped, results)
    emergent_retries = {
        (unit.cell_index, unit.item_id)
        for unit in mapped
        if unit.pass_name == "first"
        and canonical_retry_state(unit, results[unit.cell_index]) == "complete"
    }
    pending_first, explicit_retry_pending, emergent_retry_pending = classify_mapped_pending(
        mapped, results, completed
    )
    logical_completed = completed - {
        (unit.cell_index, unit.item_id, unit.pass_name) for unit in emergent_retry_pending
    }
    mapped_cells = sorted({unit.cell_index for unit in mapped})

    cell_commands: dict[int, tuple[list[Unit], list[Unit], list[str]]] = {}
    emergent_retry_keys = {
        (unit.cell_index, unit.item_id) for unit in emergent_retry_pending
    }
    for index in mapped_cells:
        cell_missing = [unit for unit in pending_first if unit.cell_index == index]
        cell_retries = [
            unit for unit in explicit_retry_pending if unit.cell_index == index
        ]
        cell_retries.extend(
            Unit(unit.cell_index, 0, unit.item_id, "retry", EMERGENT_RETRY_MAX_NEW)
            for unit in mapped
            if unit.pass_name == "first"
            and unit.cell_index == index
            and (unit.cell_index, unit.item_id) in emergent_retry_keys
        )
        if not cell_missing and not cell_retries:
            continue
        selected_by_id = {unit.item_id: unit for unit in [*cell_missing, *cell_retries]}
        selected = [unit for unit in mapped if unit.cell_index == index and unit.item_id in selected_by_id]
        selected = [selected_by_id[unit.item_id] for unit in selected]
        base = mapped_offload_argv(
            cells[index], item_lock=args.item_lock, kvt_root=args.kvt_root,
            cpu_offload_gpu_weight=args.cpu_offload_gpu_weight,
        )
        argv = mapped_chunk_argv(
            base,
            missing_ids=[unit.item_id for unit in cell_missing],
            retry_ids=[unit.item_id for unit in cell_retries],
        )
        verify_mapped_chunk(argv, selected, run=run)
        cell_commands[index] = (cell_missing, cell_retries, argv)

    for _index, (_missing, _retries, argv) in cell_commands.items():
        _check_host(checks, args.authorized_gpu, args.max_used_mib, run)
        _run_checked([*argv, "--probe-load", "--chunk", "0"], run=run)

    if not args.preflight_only:
        for index, (cell_missing, cell_retries, argv) in cell_commands.items():
            _check_host(checks, args.authorized_gpu, args.max_used_mib, run)
            selected_by_id = {unit.item_id: unit for unit in [*cell_missing, *cell_retries]}
            selected = [
                selected_by_id[unit.item_id]
                for unit in mapped
                if unit.cell_index == index and unit.item_id in selected_by_id
            ]
            verify_mapped_chunk(argv, selected, run=run)
            before = {row["rid"] for row in _physical_rows(results[index])}
            _run_checked([*argv, "--execute", "--chunk", "0", "--shard", "0", "--n-shards", "1"], run=run)
            automatic_retries = validate_mapped_batch_rows(
                cell_missing, cell_retries, results[index], before
            )
            now = completed_units(mapped, results)
            expected_new = {
                (unit.cell_index, unit.item_id, unit.pass_name) for unit in cell_missing
            }
            if not expected_new <= now or len(now) != len(completed) + len(expected_new):
                raise ExecutorError(f"execution did not add exactly expected mapped rows: cell {index}")
            completed = now
            emergent_retries.update((index, item_id) for item_id in automatic_retries)
            emergent_retries.update((index, unit.item_id) for unit in cell_retries)

            newly_pending = [
                unit for unit in cell_missing
                if canonical_retry_state(unit, results[index]) == "pending"
            ]
            if newly_pending:
                retry_units = [
                    Unit(index, 0, unit.item_id, "retry", EMERGENT_RETRY_MAX_NEW)
                    for unit in newly_pending
                ]
                retry_argv = mapped_chunk_argv(
                    mapped_offload_argv(
                        cells[index], item_lock=args.item_lock, kvt_root=args.kvt_root,
                        cpu_offload_gpu_weight=args.cpu_offload_gpu_weight,
                    ),
                    retry_ids=[unit.item_id for unit in retry_units],
                )
                verify_mapped_chunk(retry_argv, retry_units, run=run)
                _check_host(checks, args.authorized_gpu, args.max_used_mib, run)
                retry_before = {row["rid"] for row in _physical_rows(results[index])}
                _run_checked([*retry_argv, "--execute", "--chunk", "0", "--shard", "0", "--n-shards", "1"], run=run)
                require_exact_new_rows(
                    results[index], retry_before,
                    {f"{unit.item_id}|retry" for unit in retry_units},
                )
                emergent_retries.update((index, unit.item_id) for unit in retry_units)

        expected = {(unit.cell_index, unit.item_id, unit.pass_name) for unit in mapped}
        if completed != expected or len(completed) != EXPECTED_MAPPED_IDS:
            raise ExecutorError(f"final mapped coverage mismatch: {len(completed)}/{EXPECTED_MAPPED_IDS}")
        still_pending = [
            unit.item_id for unit in mapped
            if canonical_retry_state(unit, results[unit.cell_index]) == "pending"
        ]
        if still_pending:
            raise ExecutorError(f"final mapped emergent retries remain pending: {still_pending[:3]}")

    for index, snapshot in native_before.items():
        if _rid_snapshot(results[index]) != snapshot:
            raise ExecutorError(f"native TP2 RowLog changed during mapped execution: cell {index}")
    if completed_units(native, results):
        raise ExecutorError("native TP2 units no longer remain pending")

    report_completed = logical_completed if args.preflight_only else completed
    write_outputs(
        args.output_dir,
        plan_path=args.plan,
        item_lock=args.item_lock,
        blocked_manifest=args.blocked_manifest,
        results={index: results[index] for index in mapped_cells},
        units=mapped,
        completed=report_completed,
        emergent_retries=emergent_retries,
    )
    summary_path = args.output_dir / "summary.json"
    summary = json.loads(summary_path.read_text())
    summary.update({
        "format": "qwen38-mapped-offload-execution-summary-v1",
        "mapped_planned_logical": EXPECTED_MAPPED_IDS,
        "mapped_completed_logical": len(report_completed),
        "mapped_coverage_exact": len(report_completed) == EXPECTED_MAPPED_IDS,
        "native_pending_for_tp2": EXPECTED_NATIVE_IDS,
        "receiver_cpu_offload": True,
        "authorized_gpu": args.authorized_gpu,
    })
    summary.pop("logical_coverage_exact", None)
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--expected-plan-sha256", required=True)
    parser.add_argument("--expected-source-commit", required=True)
    parser.add_argument("--item-lock", type=Path, required=True)
    parser.add_argument("--blocked-manifest", type=Path, required=True)
    parser.add_argument("--kvt-root", type=Path, required=True)
    parser.add_argument("--authorized-gpu", type=int, required=True)
    parser.add_argument("--protected-check-json", action="append", required=True)
    parser.add_argument("--max-used-mib", type=int, default=1024)
    parser.add_argument("--cpu-offload-gpu-weight", type=float, default=1.0)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--preflight-only", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    try:
        execute(_parse_args(argv))
    except (ExecutorError, OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"FAIL CLOSED: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
