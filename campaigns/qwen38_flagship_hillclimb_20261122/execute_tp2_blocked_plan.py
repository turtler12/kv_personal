#!/usr/bin/env python3
"""Fail-closed, local-only host executor for a frozen TP2 singleton plan.

The executor never starts remote work and never signals or terminates processes. It
validates all immutable inputs, requires operator-supplied protected-workload checks,
plans every non-empty cell, probes each cell's maximum-token unit, and only then
executes singleton units serially. Because exact_id_recovery recomputes chunks after
each completed row, execution deliberately uses the current ``--chunk 0`` and checks
that its sole ID is the next frozen-plan ID before every invocation.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from kvt.store.rowlog import shard_path

EXPECTED_FORMAT = "qwen38-tp2-blocked-plan-v1"
EXPECTED_IDS = 391
EMERGENT_RETRY_MAX_NEW = 8192
MIN_80GB_GPU_MIB = 80_000


class ExecutorError(RuntimeError):
    """A precondition or postcondition failed. No further work is safe."""


@dataclass(frozen=True)
class Unit:
    cell_index: int
    chunk: int
    item_id: str
    pass_name: str
    tokens: int


Run = Callable[..., subprocess.CompletedProcess[str]]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_json_sha256(value: object) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


def _load_object(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise ExecutorError(f"cannot read JSON {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ExecutorError(f"{path}: expected a JSON object")
    return value


def _resolve_under(root: Path, relative: str) -> Path:
    candidate = Path(relative)
    if candidate.is_absolute() or candidate.suffix != ".jsonl" or not relative.startswith("results/"):
        raise ExecutorError(f"non-canonical result relative path: {relative}")
    resolved_root = root.resolve()
    resolved = (resolved_root / candidate).resolve()
    if resolved == resolved_root or resolved_root not in resolved.parents:
        raise ExecutorError(f"result escapes KVT root: {relative}")
    return resolved


def validate_plan(
    plan: Mapping[str, Any], *, plan_path: Path, expected_plan_sha256: str,
    expected_source_commit: str, item_lock: Path, blocked_manifest: Path, kvt_root: Path,
) -> tuple[list[Unit], dict[int, Path]]:
    if sha256_file(plan_path) != expected_plan_sha256:
        raise ExecutorError("plan SHA256 does not match --expected-plan-sha256")
    if plan.get("format") != EXPECTED_FORMAT or plan.get("schema_version") != 1:
        raise ExecutorError("unsupported TP2 plan format/schema")
    if plan.get("source_commit") != expected_source_commit:
        raise ExecutorError("plan source_commit does not match --expected-source-commit")
    if sha256_file(item_lock) != plan.get("item_lock_sha256"):
        raise ExecutorError("item-lock SHA256 does not match plan")
    blocked = _load_object(blocked_manifest)
    if canonical_json_sha256(blocked) != plan.get("blocked_manifest_sha256"):
        raise ExecutorError("blocked-manifest canonical SHA256 does not match plan")
    host = plan.get("host")
    if host != {"concurrent_execution_units": 1, "gpu_memory_gib_each": 80, "gpus": 2, "tensor_parallel": 2}:
        raise ExecutorError(f"unexpected host contract: {host!r}")
    sharding = plan.get("sharding")
    if not isinstance(sharding, Mapping) or sharding.get("rowlog_shard") != 0 or sharding.get("rowlog_n_shards") != 1:
        raise ExecutorError("plan does not require the single canonical shard 0/1")
    cells = plan.get("cells")
    if not isinstance(cells, list) or plan.get("cell_count") != len(cells):
        raise ExecutorError("cell_count mismatch")

    units: list[Unit] = []
    results: dict[int, Path] = {}
    identities: set[tuple[str, str, str, str]] = set()
    for expected_index, cell in enumerate(cells):
        if not isinstance(cell, Mapping) or cell.get("index") != expected_index:
            raise ExecutorError(f"cell index mismatch at {expected_index}")
        relative = str(cell.get("canonical_result_relative", ""))
        result = _resolve_under(kvt_root, relative)
        if result.stem != cell.get("result_key"):
            raise ExecutorError(f"cell {expected_index}: canonical result key mismatch")
        results[expected_index] = result
        argv = cell.get("plan_argv")
        raw_units = cell.get("units")
        if not isinstance(raw_units, list) or cell.get("id_count") != len(raw_units):
            raise ExecutorError(f"cell {expected_index}: unit count mismatch")
        if not raw_units:
            if argv is not None or cell.get("execute_suffix") is not None:
                raise ExecutorError(f"cell {expected_index}: empty cell has executable argv")
            continue
        if not isinstance(argv, list) or not all(isinstance(x, str) for x in argv):
            raise ExecutorError(f"cell {expected_index}: invalid plan argv")
        if any(x in argv for x in ("ssh", "scp", "rsync", "curl", "wget")):
            raise ExecutorError(f"cell {expected_index}: remote/network command forbidden")
        expected_prefix = ["python", "-m", "campaigns.qwen38_flagship_hillclimb_20261122.exact_id_recovery"]
        if argv[:3] != expected_prefix:
            raise ExecutorError(f"cell {expected_index}: unexpected executable")
        if argv.count("${ITEM_LOCK}") != 1 or argv.count("${KVT_ROOT}/" + relative) != 1:
            raise ExecutorError(f"cell {expected_index}: frozen path placeholders mismatch")
        if cell.get("execute_suffix") != ["--execute", "--chunk", "${CHUNK}", "--shard", "0", "--n-shards", "1"]:
            raise ExecutorError(f"cell {expected_index}: unsafe execute suffix")
        pass_name = "retry" if cell.get("source_kind") == "retry" else "first"
        if cell.get("source_kind") not in {"missing", "retry"}:
            raise ExecutorError(f"cell {expected_index}: invalid source kind")
        for chunk, raw in enumerate(raw_units):
            if not isinstance(raw, Mapping) or raw.get("chunk") != chunk or raw.get("shard") != 0 or raw.get("n_shards") != 1:
                raise ExecutorError(f"cell {expected_index}: malformed singleton unit {chunk}")
            item_id, tokens = raw.get("id"), raw.get("tokens")
            if not isinstance(item_id, str) or not item_id or not isinstance(tokens, int) or tokens < 1:
                raise ExecutorError(f"cell {expected_index}: invalid unit {chunk}")
            identity = (str(cell.get("source_kind")), str(cell.get("eval_id")), str(cell.get("arm")), item_id)
            if identity in identities:
                raise ExecutorError(f"duplicate planned identity: {identity}")
            identities.add(identity)
            units.append(Unit(expected_index, chunk, item_id, pass_name, tokens))
    if plan.get("id_count") != EXPECTED_IDS or len(units) != EXPECTED_IDS or len(identities) != EXPECTED_IDS:
        raise ExecutorError(f"plan must cover exactly {EXPECTED_IDS} unique units")
    return units, results


def verify_source_commit(commit: str, run: Run = subprocess.run) -> None:
    proc = run(["git", "cat-file", "-e", f"{commit}^{{commit}}"], text=True, capture_output=True)
    if proc.returncode:
        raise ExecutorError(f"source commit is not available: {commit}")
    proc = run(["git", "merge-base", "--is-ancestor", commit, "HEAD"], text=True, capture_output=True)
    if proc.returncode:
        raise ExecutorError(f"source commit is not an ancestor of HEAD: {commit}")


def _run_checked(argv: Sequence[str], *, run: Run = subprocess.run, capture: bool = True) -> subprocess.CompletedProcess[str]:
    proc = run(list(argv), text=True, capture_output=capture)
    if proc.returncode:
        detail = (proc.stderr or proc.stdout or "").strip()
        raise ExecutorError(f"command failed ({proc.returncode}): {list(argv)!r}: {detail}")
    return proc


def check_protected_workloads(checks: Sequence[Sequence[str]], run: Run = subprocess.run) -> None:
    if not checks:
        raise ExecutorError("at least one operator-supplied --protected-check-json is required")
    for check in checks:
        if not check or not all(isinstance(x, str) and x for x in check):
            raise ExecutorError("protected checks must be non-empty JSON argv arrays")
        _run_checked(check, run=run)


def check_two_idle_gpus(gpus: Sequence[int], *, max_used_mib: int, run: Run = subprocess.run) -> None:
    if len(gpus) != 2 or len(set(gpus)) != 2 or any(gpu < 0 for gpu in gpus):
        raise ExecutorError("exactly two distinct non-negative --authorized-gpu values are required")
    query = _run_checked([
        "nvidia-smi", "--query-gpu=index,uuid,memory.total,memory.used", "--format=csv,noheader,nounits"
    ], run=run).stdout
    observed: dict[int, tuple[str, int, int]] = {}
    for line in query.splitlines():
        fields = [part.strip() for part in line.split(",")]
        if len(fields) != 4:
            raise ExecutorError(f"malformed nvidia-smi GPU row: {line!r}")
        try:
            index, total, used = int(fields[0]), int(fields[2]), int(fields[3])
        except ValueError as exc:
            raise ExecutorError(f"malformed nvidia-smi GPU row: {line!r}") from exc
        uuid = fields[1]
        if not uuid or index in observed:
            raise ExecutorError(f"ambiguous nvidia-smi GPU row: {line!r}")
        observed[index] = (uuid, total, used)
    missing = sorted(set(gpus) - set(observed))
    if missing:
        raise ExecutorError(f"authorized GPU indices are not visible: {missing}")
    authorized_uuids: set[str] = set()
    for gpu in gpus:
        uuid, total, used = observed[gpu]
        if uuid in authorized_uuids:
            raise ExecutorError(f"authorized GPU UUID is duplicated: {uuid}")
        authorized_uuids.add(uuid)
        if total < MIN_80GB_GPU_MIB or used > max_used_mib:
            raise ExecutorError(f"GPU {gpu} is not an idle 80GB-class device: total={total} MiB used={used} MiB")
    apps = _run_checked([
        "nvidia-smi", "--query-compute-apps=gpu_uuid,pid,process_name", "--format=csv,noheader,nounits"
    ], run=run).stdout
    authorized_apps: list[str] = []
    for line in apps.splitlines():
        fields = [part.strip() for part in line.split(",", 2)]
        if len(fields) != 3 or not all(fields):
            raise ExecutorError(f"malformed nvidia-smi compute-app row: {line!r}")
        if fields[0] in authorized_uuids:
            authorized_apps.append(line)
    if authorized_apps:
        raise ExecutorError("authorized GPUs have active compute processes; executor will not touch them")


def _physical_rows(base: Path) -> list[dict[str, Any]]:
    paths = [base, shard_path(base, 0)]
    extra = sorted(base.parent.glob(f"{base.stem}.shard*.jsonl")) if base.parent.is_dir() else []
    unexpected = [path for path in extra if path != shard_path(base, 0)]
    if unexpected:
        raise ExecutorError(f"unexpected non-canonical shards for {base}: {unexpected}")
    rows: list[dict[str, Any]] = []
    for path in paths:
        if not path.exists():
            continue
        for number, line in enumerate(path.read_text().splitlines(), 1):
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ExecutorError(f"corrupt RowLog {path}:{number}: {exc}") from exc
            if number == 1:
                if not isinstance(obj, dict) or set(obj) != {"header"}:
                    raise ExecutorError(f"invalid RowLog header {path}")
                if obj["header"].get("result_key") != base.stem:
                    raise ExecutorError(f"RowLog result_key mismatch: {path}")
            else:
                if not isinstance(obj, dict) or not isinstance(obj.get("rid"), str):
                    raise ExecutorError(f"invalid RowLog row {path}:{number}")
                rows.append(obj)
    duplicate_rids = sorted(rid for rid, count in Counter(row["rid"] for row in rows).items() if count != 1)
    if duplicate_rids:
        raise ExecutorError(f"duplicate physical result rows are forbidden: {duplicate_rids[:3]}")
    return rows


def completed_units(units: Sequence[Unit], results: Mapping[int, Path]) -> set[tuple[int, str, str]]:
    by_cell: dict[int, list[Unit]] = {}
    for unit in units:
        by_cell.setdefault(unit.cell_index, []).append(unit)
    completed: set[tuple[int, str, str]] = set()
    for cell_index, cell_units in by_cell.items():
        wanted = {(unit.item_id, unit.pass_name) for unit in cell_units}
        for row in _physical_rows(results[cell_index]):
            pair = (row.get("id"), row.get("pass"))
            if pair in wanted:
                expected_rid = f"{pair[0]}|{pair[1]}"
                if row.get("rid") != expected_rid:
                    raise ExecutorError(f"row has inconsistent id/pass/rid: {row.get('rid')}")
                completed.add((cell_index, str(pair[0]), str(pair[1])))
    return completed


def canonical_retry_state(unit: Unit, result: Path) -> str | None:
    """Return ``pending``/``complete`` for a canonical emergent retry, else ``None``."""
    if unit.pass_name != "first":
        return None
    rows = {row["rid"]: row for row in _physical_rows(result)}
    first = rows.get(f"{unit.item_id}|first")
    retry = rows.get(f"{unit.item_id}|retry")
    if first is None:
        if retry is not None:
            raise ExecutorError(f"retry row exists without first-pass row: {unit.item_id}")
        return None
    retry_required = first.get("finish") == "length" and not bool(first.get("looped"))
    if retry is not None and not retry_required:
        raise ExecutorError(f"unexpected retry row for non-retryable first pass: {unit.item_id}")
    if not retry_required:
        return None
    return "complete" if retry is not None else "pending"


def emergent_retry_argv(argv: Sequence[str], item_id: str) -> list[str]:
    """Replace the frozen missing-ID selection with one exact retry-only selection."""
    out: list[str] = []
    index = 0
    while index < len(argv):
        if argv[index] == "--missing-id":
            if index + 1 >= len(argv):
                raise ExecutorError("malformed frozen --missing-id argument")
            index += 2
            continue
        if argv[index] in {"--retry-id", "--retry-max-new"}:
            raise ExecutorError("frozen missing-cell argv unexpectedly contains retry arguments")
        out.append(argv[index])
        index += 1
    return [*out, "--retry-id", item_id, "--retry-max-new", str(EMERGENT_RETRY_MAX_NEW)]


def require_exact_new_rows(result: Path, before: set[str], expected: set[str]) -> None:
    after = {row["rid"] for row in _physical_rows(result)}
    added = after - before
    removed = before - after
    if removed or added != expected:
        raise ExecutorError(
            f"execution changed unexpected physical rows: added={sorted(added)} removed={sorted(removed)}"
        )


def validate_first_execution_rows(unit: Unit, result: Path, before: set[str]) -> bool:
    """Accept exactly the first row, plus its canonical automatic retry when configured."""
    after = {row["rid"] for row in _physical_rows(result)}
    added = after - before
    removed = before - after
    first_rid = f"{unit.item_id}|first"
    retry_rid = f"{unit.item_id}|retry"
    if removed or added not in ({first_rid}, {first_rid, retry_rid}):
        raise ExecutorError(
            f"first-pass execution changed unexpected physical rows: "
            f"added={sorted(added)} removed={sorted(removed)}"
        )
    automatic_retry = retry_rid in added
    state = canonical_retry_state(unit, result)
    if automatic_retry and state != "complete":
        raise ExecutorError(f"automatic retry row is not canonical for {unit.item_id}")
    return automatic_retry


def materialize_argv(cell: Mapping[str, Any], *, item_lock: Path, kvt_root: Path) -> list[str]:
    out = []
    for value in cell["plan_argv"]:
        value = value.replace("${ITEM_LOCK}", str(item_lock.resolve()))
        value = value.replace("${KVT_ROOT}", str(kvt_root.resolve()))
        out.append(sys.executable if value == "python" else value)
    return out


def parse_plan_output(proc: subprocess.CompletedProcess[str]) -> dict[str, Any]:
    try:
        value = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise ExecutorError(f"recovery command did not emit one JSON plan: {exc}") from exc
    if not isinstance(value, dict) or value.get("format") != "kvt-exact-id-continuation-plan-v1":
        raise ExecutorError("unexpected recovery plan output")
    return value


def verify_current_chunk_zero(argv: Sequence[str], unit: Unit, *, run: Run = subprocess.run) -> None:
    payload = parse_plan_output(_run_checked(argv, run=run))
    chunks = payload.get("chunks")
    if not isinstance(chunks, list) or not chunks:
        raise ExecutorError(f"expected pending unit {unit.item_id}, but recovery plan is empty")
    first = chunks[0]
    if first.get("index") != 0 or first.get("ids") != [unit.item_id] or first.get("max_tokens") != unit.tokens:
        raise ExecutorError(f"dynamic chunk 0 does not match frozen next unit {unit}")


def write_outputs(output_dir: Path, *, plan_path: Path, item_lock: Path, blocked_manifest: Path,
                  results: Mapping[int, Path], units: Sequence[Unit],
                  completed: set[tuple[int, str, str]], emergent_retries: set[tuple[int, str]]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    files = {"blocked_manifest": blocked_manifest, "item_lock": item_lock, "plan": plan_path}
    for index, base in sorted(results.items()):
        for label, path in ((f"cell_{index}_base", base), (f"cell_{index}_shard0", shard_path(base, 0))):
            if path.exists():
                files[label] = path
    inventory = [{"label": label, "path": str(path.resolve()), "sha256": sha256_file(path), "bytes": path.stat().st_size}
                 for label, path in sorted(files.items())]
    summary = {
        "format": "qwen38-tp2-host-execution-summary-v1",
        "planned_logical": len(units), "completed_logical": len(completed),
        "logical_coverage_exact": len(completed) == EXPECTED_IDS,
        "emergent_retry_rows": len(emergent_retries),
        "inventory_sha256": hashlib.sha256((json.dumps(inventory, sort_keys=True, separators=(",", ":")) + "\n").encode()).hexdigest(),
    }
    (output_dir / "sha256-inventory.json").write_text(json.dumps(inventory, indent=2, sort_keys=True) + "\n")
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")


def execute(args: argparse.Namespace, run: Run = subprocess.run) -> None:
    plan = _load_object(args.plan)
    units, results = validate_plan(
        plan, plan_path=args.plan, expected_plan_sha256=args.expected_plan_sha256,
        expected_source_commit=args.expected_source_commit, item_lock=args.item_lock,
        blocked_manifest=args.blocked_manifest, kvt_root=args.kvt_root,
    )
    verify_source_commit(args.expected_source_commit, run=run)
    checks = [json.loads(value) for value in args.protected_check_json]
    if not all(isinstance(check, list) for check in checks):
        raise ExecutorError("each --protected-check-json must decode to an argv list")
    check_protected_workloads(checks, run=run)
    check_two_idle_gpus(args.authorized_gpu, max_used_mib=args.max_used_mib, run=run)

    cells = {int(cell["index"]): cell for cell in plan["cells"]}
    completed = completed_units(units, results)
    emergent_retries = {
        (unit.cell_index, unit.item_id) for unit in units
        if canonical_retry_state(unit, results[unit.cell_index]) == "complete"
    }
    retry_pending = [
        unit for unit in units if canonical_retry_state(unit, results[unit.cell_index]) == "pending"
    ]
    logical_completed = completed - {
        (unit.cell_index, unit.item_id, unit.pass_name) for unit in retry_pending
    }
    pending = [unit for unit in units if (unit.cell_index, unit.item_id, unit.pass_name) not in completed]

    # Plan every cell and verify its exact remaining frozen suffix before loading anything.
    for index, cell in cells.items():
        if not cell["units"]:
            continue
        argv = materialize_argv(cell, item_lock=args.item_lock, kvt_root=args.kvt_root)
        payload = parse_plan_output(_run_checked(argv, run=run))
        expected = [unit.item_id for unit in pending if unit.cell_index == index]
        observed = [item for chunk in payload.get("chunks", []) for item in chunk.get("ids", [])]
        if observed != expected or any(chunk.get("count") != 1 for chunk in payload.get("chunks", [])):
            raise ExecutorError(f"cell {index}: dry-run pending units differ from frozen plan")

    # Retry rows can emerge from planned missing first passes, including across a host restart.
    retry_commands: list[tuple[Unit, list[str]]] = []
    for unit in retry_pending:
        argv = materialize_argv(cells[unit.cell_index], item_lock=args.item_lock, kvt_root=args.kvt_root)
        retry_argv = emergent_retry_argv(argv, unit.item_id)
        retry_unit = Unit(unit.cell_index, 0, unit.item_id, "retry", EMERGENT_RETRY_MAX_NEW)
        verify_current_chunk_zero(retry_argv, retry_unit, run=run)
        retry_commands.append((retry_unit, retry_argv))

    # Representative load probe is the largest remaining unit in every non-complete cell.
    for index, cell in cells.items():
        cell_pending = [unit for unit in pending if unit.cell_index == index]
        if not cell_pending:
            continue
        check_protected_workloads(checks, run=run)
        check_two_idle_gpus(args.authorized_gpu, max_used_mib=args.max_used_mib, run=run)
        maximum = max(cell_pending, key=lambda unit: (unit.tokens, unit.chunk))
        argv = materialize_argv(cell, item_lock=args.item_lock, kvt_root=args.kvt_root)
        dynamic_index = cell_pending.index(maximum)
        _run_checked([*argv, "--probe-load", "--chunk", str(dynamic_index)], run=run)

    for _retry_unit, retry_argv in retry_commands:
        check_protected_workloads(checks, run=run)
        check_two_idle_gpus(args.authorized_gpu, max_used_mib=args.max_used_mib, run=run)
        _run_checked([*retry_argv, "--probe-load", "--chunk", "0"], run=run)

    if args.preflight_only:
        write_outputs(args.output_dir, plan_path=args.plan, item_lock=args.item_lock,
                      blocked_manifest=args.blocked_manifest, results=results,
                      units=units, completed=logical_completed, emergent_retries=emergent_retries)
        return

    for retry_unit, retry_argv in retry_commands:
        check_protected_workloads(checks, run=run)
        check_two_idle_gpus(args.authorized_gpu, max_used_mib=args.max_used_mib, run=run)
        verify_current_chunk_zero(retry_argv, retry_unit, run=run)
        retry_before = {row["rid"] for row in _physical_rows(results[retry_unit.cell_index])}
        _run_checked([*retry_argv, "--execute", "--chunk", "0", "--shard", "0", "--n-shards", "1"], run=run)
        require_exact_new_rows(results[retry_unit.cell_index], retry_before, {f"{retry_unit.item_id}|retry"})
        emergent_retries.add((retry_unit.cell_index, retry_unit.item_id))

    for unit in pending:
        check_protected_workloads(checks, run=run)
        check_two_idle_gpus(args.authorized_gpu, max_used_mib=args.max_used_mib, run=run)
        argv = materialize_argv(cells[unit.cell_index], item_lock=args.item_lock, kvt_root=args.kvt_root)
        before = {row["rid"] for row in _physical_rows(results[unit.cell_index])}
        # Frozen chunk numbers are unstable after append. Always verify and execute current chunk zero.
        verify_current_chunk_zero(argv, unit, run=run)
        _run_checked([*argv, "--execute", "--chunk", "0", "--shard", "0", "--n-shards", "1"], run=run)
        if unit.pass_name == "first":
            automatic_retry = validate_first_execution_rows(unit, results[unit.cell_index], before)
        else:
            require_exact_new_rows(results[unit.cell_index], before, {f"{unit.item_id}|{unit.pass_name}"})
            automatic_retry = False
        now = completed_units(units, results)
        key = (unit.cell_index, unit.item_id, unit.pass_name)
        if key not in now or len(now) != len(completed) + 1:
            raise ExecutorError(f"execution did not add exactly expected row: {key}")
        completed = now
        if automatic_retry:
            emergent_retries.add((unit.cell_index, unit.item_id))
        if canonical_retry_state(unit, results[unit.cell_index]) == "pending":
            retry_unit = Unit(unit.cell_index, 0, unit.item_id, "retry", EMERGENT_RETRY_MAX_NEW)
            retry_argv = emergent_retry_argv(argv, unit.item_id)
            verify_current_chunk_zero(retry_argv, retry_unit, run=run)
            check_protected_workloads(checks, run=run)
            check_two_idle_gpus(args.authorized_gpu, max_used_mib=args.max_used_mib, run=run)
            _run_checked([*retry_argv, "--probe-load", "--chunk", "0"], run=run)
            verify_current_chunk_zero(retry_argv, retry_unit, run=run)
            retry_before = {row["rid"] for row in _physical_rows(results[unit.cell_index])}
            _run_checked([*retry_argv, "--execute", "--chunk", "0", "--shard", "0", "--n-shards", "1"], run=run)
            require_exact_new_rows(results[unit.cell_index], retry_before, {f"{unit.item_id}|retry"})
            emergent_retries.add((unit.cell_index, unit.item_id))

    expected = {(unit.cell_index, unit.item_id, unit.pass_name) for unit in units}
    if completed != expected or len(completed) != EXPECTED_IDS:
        raise ExecutorError(f"final exact coverage mismatch: {len(completed)}/{EXPECTED_IDS}")
    still_pending = [
        unit.item_id for unit in units if canonical_retry_state(unit, results[unit.cell_index]) == "pending"
    ]
    if still_pending:
        raise ExecutorError(f"final emergent retries remain pending: {still_pending[:3]}")
    write_outputs(args.output_dir, plan_path=args.plan, item_lock=args.item_lock,
                  blocked_manifest=args.blocked_manifest, results=results,
                  units=units, completed=completed, emergent_retries=emergent_retries)


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--expected-plan-sha256", required=True)
    parser.add_argument("--expected-source-commit", required=True)
    parser.add_argument("--item-lock", type=Path, required=True)
    parser.add_argument("--blocked-manifest", type=Path, required=True)
    parser.add_argument("--kvt-root", type=Path, required=True)
    parser.add_argument("--authorized-gpu", type=int, action="append", required=True)
    parser.add_argument("--protected-check-json", action="append", required=True,
                        help='operator check argv as JSON, e.g. ["/opt/check-no-protected-work"]')
    parser.add_argument("--max-used-mib", type=int, default=1024)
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
