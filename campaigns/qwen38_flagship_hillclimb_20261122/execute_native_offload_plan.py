#!/usr/bin/env python3
"""Fail-closed single-80GB CPU-offload executor for the frozen native units."""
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

from campaigns.qwen38_flagship_hillclimb_20261122.execute_mapped_offload_plan import (
    EXPECTED_MAPPED_IDS,
    EXPECTED_NATIVE_IDS,
    split_mapped_native,
)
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

MIN_80GB_GPU_MIB = 80_000


def native_offload_argv(
    cell: Mapping[str, Any], *, item_lock: Path, kvt_root: Path, cpu_offload_gpu_weight: float = 1.0
) -> list[str]:
    """Replace only the frozen native TP2 placement with explicit cuda:0,cpu placement."""
    if not str(cell.get("arm", "")).startswith("native:"):
        raise ExecutorError(f"cell {cell.get('index')}: native offload requires a native arm")
    if cell.get("placement") != {"pipeline": "normal", "tensor_parallel": 2}:
        raise ExecutorError(f"cell {cell.get('index')}: unexpected frozen native placement")
    raw = cell.get("plan_argv")
    if not isinstance(raw, list):
        raise ExecutorError(f"cell {cell.get('index')}: native cell lacks plan argv")
    out: list[str] = []
    saw_gpus = False
    index = 0
    while index < len(raw):
        value = raw[index]
        if value == "--gpus":
            if index + 1 >= len(raw) or raw[index + 1] != "2x80" or saw_gpus:
                raise ExecutorError(f"cell {cell.get('index')}: unexpected frozen --gpus")
            out.extend(["--gpus", "1x80", "--native-cpu-offload"])
            saw_gpus = True
            index += 2
            continue
        if value.startswith("--receiver-") or value == "--native-cpu-offload":
            raise ExecutorError(f"cell {cell.get('index')}: unexpected placement option {value}")
        value = value.replace("${ITEM_LOCK}", str(item_lock.resolve()))
        value = value.replace("${KVT_ROOT}", str(kvt_root.resolve()))
        out.append(sys.executable if value == "python" else value)
        index += 1
    if not saw_gpus or out.count("--native-cpu-offload") != 1:
        raise ExecutorError(f"cell {cell.get('index')}: incomplete native offload rewrite")
    if cpu_offload_gpu_weight <= 0:
        raise ExecutorError("--cpu-offload-gpu-weight must be positive")
    if cpu_offload_gpu_weight != 1.0:
        out.extend(["--cpu-offload-gpu-weight", str(cpu_offload_gpu_weight)])
    return out


def native_chunk_argv(
    argv: Sequence[str], *, missing_ids: Sequence[str] = (), retry_ids: Sequence[str] = ()
) -> list[str]:
    """Select one exact ordered native batch and coalesce it into one recovery chunk."""
    if not missing_ids and not retry_ids:
        raise ExecutorError("native chunk selection is empty")
    selected = [*missing_ids, *retry_ids]
    if len(set(selected)) != len(selected):
        raise ExecutorError("native chunk selection repeats an ID")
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


def verify_native_chunk(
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
    if payload.get("placement") != {"devices": ["cuda:0", "cpu"]}:
        raise ExecutorError("native recovery did not select exact cuda:0,cpu placement")
    return payload


def validate_native_batch_rows(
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
            "native batch changed unexpected physical rows: "
            f"added={sorted(added)} removed={sorted(removed)}"
        )
    return {rid.removesuffix("|retry") for rid in (added - required) & allowed_retries}


def _gpu_state(run: Run) -> tuple[dict[int, tuple[str, int, int]], set[tuple[str, int]]]:
    rows = _run_checked(
        ["nvidia-smi", "--query-gpu=index,uuid,memory.total,memory.used", "--format=csv,noheader,nounits"],
        run=run,
    ).stdout
    gpus: dict[int, tuple[str, int, int]] = {}
    for line in rows.splitlines():
        fields = [field.strip() for field in line.split(",")]
        if len(fields) != 4:
            raise ExecutorError(f"malformed nvidia-smi GPU row: {line!r}")
        try:
            index, total, used = int(fields[0]), int(fields[2]), int(fields[3])
        except ValueError as exc:
            raise ExecutorError(f"malformed nvidia-smi GPU row: {line!r}") from exc
        if not fields[1] or index in gpus:
            raise ExecutorError(f"ambiguous nvidia-smi GPU row: {line!r}")
        gpus[index] = (fields[1], total, used)
    app_rows = _run_checked(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,process_name", "--format=csv,noheader,nounits"],
        run=run,
    ).stdout
    apps: set[tuple[str, int]] = set()
    for line in app_rows.splitlines():
        fields = [field.strip() for field in line.split(",", 2)]
        if len(fields) != 3 or not all(fields):
            raise ExecutorError(f"malformed nvidia-smi compute-app row: {line!r}")
        try:
            pid = int(fields[1])
        except ValueError as exc:
            raise ExecutorError(f"malformed nvidia-smi compute-app row: {line!r}") from exc
        apps.add((fields[0], pid))
    return gpus, apps


def check_gpu0_and_protected_gpu1(
    *, protected_uuid: str, protected_pid: int, max_used_mib: int,
    run: Run = subprocess.run,
) -> None:
    """Require idle GPU0 and the exact protected GPU1 UUID/PID association."""
    if not protected_uuid or protected_pid < 1:
        raise ExecutorError("protected GPU UUID and PID must be explicit")
    gpus, apps = _gpu_state(run)
    if 0 not in gpus or 1 not in gpus:
        raise ExecutorError("GPU0 and protected GPU1 must both be visible")
    gpu0_uuid, total, used = gpus[0]
    if total < MIN_80GB_GPU_MIB or used > max_used_mib:
        raise ExecutorError(f"GPU 0 is not an idle 80GB-class device: total={total} MiB used={used} MiB")
    if any(uuid == gpu0_uuid for uuid, _pid in apps):
        raise ExecutorError("GPU0 has active compute processes; executor will not touch it")
    if gpus[1][0] != protected_uuid:
        raise ExecutorError("protected GPU1 UUID changed")
    if (protected_uuid, protected_pid) not in apps:
        raise ExecutorError("protected GPU1 PID/UUID association changed")


def _rid_snapshot(result: Path) -> tuple[str, ...]:
    return tuple(row["rid"] for row in _physical_rows(result))


def _check_host(args: argparse.Namespace, checks: Sequence[Sequence[str]], run: Run) -> None:
    check_protected_workloads(checks, run=run)
    check_gpu0_and_protected_gpu1(
        protected_uuid=args.protected_gpu1_uuid,
        protected_pid=args.protected_gpu1_pid,
        max_used_mib=args.max_used_mib,
        run=run,
    )


def execute(args: argparse.Namespace, run: Run = subprocess.run) -> None:
    plan = _load_object(args.plan)
    all_units, results = validate_plan(
        plan, plan_path=args.plan, expected_plan_sha256=args.expected_plan_sha256,
        expected_source_commit=args.expected_source_commit, item_lock=args.item_lock,
        blocked_manifest=args.blocked_manifest, kvt_root=args.kvt_root,
    )
    mapped, native = split_mapped_native(plan, all_units)
    verify_source_commit(args.expected_source_commit, run=run)
    checks = [json.loads(value) for value in args.protected_check_json]
    if not all(isinstance(check, list) for check in checks):
        raise ExecutorError("each --protected-check-json must decode to an argv list")
    _check_host(args, checks, run)

    mapped_completed = completed_units(mapped, results)
    if len(mapped_completed) != EXPECTED_MAPPED_IDS:
        raise ExecutorError(
            f"mapped units must already be complete: {len(mapped_completed)}/{EXPECTED_MAPPED_IDS}"
        )
    mapped_cells = {unit.cell_index for unit in mapped}
    mapped_before = {index: _rid_snapshot(results[index]) for index in mapped_cells}
    cells = {int(cell["index"]): cell for cell in plan["cells"]}
    native_cells = sorted({unit.cell_index for unit in native})
    if native_cells != [3]:
        raise ExecutorError(f"unexpected executable native cells: {native_cells}")

    completed = completed_units(native, results)
    retry_pending = [
        unit for unit in native
        if canonical_retry_state(unit, results[unit.cell_index]) == "pending"
    ]
    logical_completed = completed - {
        (unit.cell_index, unit.item_id, unit.pass_name) for unit in retry_pending
    }
    pending = [
        unit for unit in native
        if (unit.cell_index, unit.item_id, unit.pass_name) not in completed
    ]
    emergent_retries = {
        (unit.cell_index, unit.item_id) for unit in native
        if canonical_retry_state(unit, results[unit.cell_index]) == "complete"
    }

    cell = cells[3]
    base = native_offload_argv(
        cell, item_lock=args.item_lock, kvt_root=args.kvt_root,
        cpu_offload_gpu_weight=args.cpu_offload_gpu_weight,
    )
    retry_units = [
        Unit(unit.cell_index, 0, unit.item_id, "retry", EMERGENT_RETRY_MAX_NEW)
        for unit in retry_pending
    ]
    selected_by_id = {unit.item_id: unit for unit in [*pending, *retry_units]}
    selected = [selected_by_id[unit.item_id] for unit in native if unit.item_id in selected_by_id]
    argv = None
    if selected:
        argv = native_chunk_argv(
            base,
            missing_ids=[unit.item_id for unit in pending],
            retry_ids=[unit.item_id for unit in retry_units],
        )
        verify_native_chunk(argv, selected, run=run)
        _check_host(args, checks, run)
        _run_checked([*argv, "--probe-load", "--chunk", "0"], run=run)

    if not args.preflight_only:
        if argv is not None:
            _check_host(args, checks, run)
            verify_native_chunk(argv, selected, run=run)
            before = {row["rid"] for row in _physical_rows(results[3])}
            _run_checked([*argv, "--execute", "--chunk", "0", "--shard", "0", "--n-shards", "1"], run=run)
            automatic_retries = validate_native_batch_rows(pending, retry_units, results[3], before)
            now = completed_units(native, results)
            expected_new = {(unit.cell_index, unit.item_id, unit.pass_name) for unit in pending}
            if not expected_new <= now or len(now) != len(completed) + len(expected_new):
                raise ExecutorError("execution did not add exactly expected native rows: cell 3")
            completed = now
            emergent_retries.update((3, item_id) for item_id in automatic_retries)
            emergent_retries.update((3, unit.item_id) for unit in retry_units)

            newly_pending = [
                unit for unit in pending
                if canonical_retry_state(unit, results[unit.cell_index]) == "pending"
            ]
            if newly_pending:
                emergent_units = [
                    Unit(3, 0, unit.item_id, "retry", EMERGENT_RETRY_MAX_NEW)
                    for unit in newly_pending
                ]
                retry_argv = native_chunk_argv(
                    base, retry_ids=[unit.item_id for unit in emergent_units]
                )
                verify_native_chunk(retry_argv, emergent_units, run=run)
                _check_host(args, checks, run)
                _run_checked([*retry_argv, "--probe-load", "--chunk", "0"], run=run)
                verify_native_chunk(retry_argv, emergent_units, run=run)
                retry_before = {row["rid"] for row in _physical_rows(results[3])}
                _run_checked([*retry_argv, "--execute", "--chunk", "0", "--shard", "0", "--n-shards", "1"], run=run)
                require_exact_new_rows(
                    results[3], retry_before,
                    {f"{unit.item_id}|retry" for unit in emergent_units},
                )
                emergent_retries.update((3, unit.item_id) for unit in emergent_units)

        expected = {(unit.cell_index, unit.item_id, unit.pass_name) for unit in native}
        if completed != expected or len(completed) != EXPECTED_NATIVE_IDS:
            raise ExecutorError(f"final native coverage mismatch: {len(completed)}/{EXPECTED_NATIVE_IDS}")
        still_pending = [
            unit.item_id for unit in native
            if canonical_retry_state(unit, results[unit.cell_index]) == "pending"
        ]
        if still_pending:
            raise ExecutorError(f"final native emergent retries remain pending: {still_pending[:3]}")

    _check_host(args, checks, run)
    for index, snapshot in mapped_before.items():
        if _rid_snapshot(results[index]) != snapshot:
            raise ExecutorError(f"mapped RowLog changed during native execution: cell {index}")
    if completed_units(mapped, results) != mapped_completed:
        raise ExecutorError("mapped logical coverage changed during native execution")

    report_completed = logical_completed if args.preflight_only else completed
    write_outputs(
        args.output_dir, plan_path=args.plan, item_lock=args.item_lock,
        blocked_manifest=args.blocked_manifest, results={3: results[3]}, units=native,
        completed=report_completed, emergent_retries=emergent_retries,
    )
    summary_path = args.output_dir / "summary.json"
    summary = json.loads(summary_path.read_text())
    summary.update({
        "format": "qwen38-native-single-gpu-offload-execution-summary-v1",
        "native_planned_logical": EXPECTED_NATIVE_IDS,
        "native_completed_logical": len(report_completed),
        "native_coverage_exact": len(report_completed) == EXPECTED_NATIVE_IDS,
        "mapped_completed_untouched": EXPECTED_MAPPED_IDS,
        "native_cpu_offload": True,
        "authorized_gpu": 0,
        "protected_gpu1_uuid": args.protected_gpu1_uuid,
        "protected_gpu1_pid": args.protected_gpu1_pid,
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
    parser.add_argument("--protected-gpu1-uuid", required=True)
    parser.add_argument("--protected-gpu1-pid", type=int, required=True)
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
