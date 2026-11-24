from __future__ import annotations

import argparse
import json
import subprocess
from copy import deepcopy
from pathlib import Path

import pytest

import campaigns.qwen38_flagship_hillclimb_20261122.execute_native_tp2_h200_plan as h200_executor
from campaigns.qwen38_flagship_hillclimb_20261122.execute_native_tp2_h200_plan import (
    EXPECTED_NATIVE_CELL,
    EXPECTED_NATIVE_IDS,
    EXPECTED_NATIVE_RESULT_KEY,
    EXPECTED_NATIVE_RESULT_RELATIVE,
    _rowlog_inventory,
    _write_outputs,
    bounded_resume,
    check_single_h200,
    immutable_inputs,
    native_batch_argv,
    native_resume_argv,
    retry_unit,
    select_native_units,
    single_h200_argv,
    validate_native_batch_rows,
    verify_native_batch,
    wait_single_h200_idle,
)
from campaigns.qwen38_flagship_hillclimb_20261122.execute_tp2_blocked_plan import (
    ExecutorError,
    Unit,
    canonical_json_sha256,
    sha256_file,
    validate_plan,
)
from kvt.store.rowlog import RowLog, shard_path

ROOT = Path(__file__).parent
PLAN = ROOT / "tp2-blocked-plan-20261123.json"


def _validated(tmp_path: Path):
    plan = json.loads(PLAN.read_text())
    item_lock = tmp_path / "item-lock.json"
    item_lock.write_text('{"schema_version":2}\n')
    plan["item_lock_sha256"] = sha256_file(item_lock)
    blocked = {"format": "test-blocked", "id_count": 391}
    blocked_manifest = tmp_path / "blocked.json"
    blocked_manifest.write_text(json.dumps(blocked) + "\n")
    plan["blocked_manifest_sha256"] = canonical_json_sha256(blocked)
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(json.dumps(plan, indent=2, sort_keys=True) + "\n")
    kvt_root = tmp_path / "kvt"
    units, results = validate_plan(
        plan,
        plan_path=plan_path,
        expected_plan_sha256=sha256_file(plan_path),
        expected_source_commit=plan["source_commit"],
        item_lock=item_lock,
        blocked_manifest=blocked_manifest,
        kvt_root=kvt_root,
    )
    return plan, units, results, plan_path, item_lock, blocked_manifest, kvt_root


def test_shipped_plan_selects_exact_98_native_tp2_units(tmp_path: Path) -> None:
    plan, units, results, *_ = _validated(tmp_path)
    native = select_native_units(plan, units)
    assert len(native) == EXPECTED_NATIVE_IDS == 98
    assert {unit.cell_index for unit in native} == {EXPECTED_NATIVE_CELL} == {3}
    assert {unit.pass_name for unit in native} == {"first"}
    assert len({unit.item_id for unit in native}) == 98
    assert results[3].stem == EXPECTED_NATIVE_RESULT_KEY == "5513c3da75df92dd"
    assert plan["cells"][3]["canonical_result_relative"] == EXPECTED_NATIVE_RESULT_RELATIVE
    assert plan["cells"][3]["placement"] == {"pipeline": "normal", "tensor_parallel": 2}


def test_native_partition_fails_closed_on_count_identity_or_placement_drift(tmp_path: Path) -> None:
    plan, units, *_ = _validated(tmp_path)
    with pytest.raises(ExecutorError, match="partition mismatch"):
        select_native_units(plan, units[:-1])

    changed = deepcopy(plan)
    changed["cells"][3]["result_key"] = "wrong"
    with pytest.raises(ExecutorError, match="partition mismatch"):
        select_native_units(changed, units)

    changed = deepcopy(plan)
    changed["cells"][3]["placement"]["tensor_parallel"] = 1
    with pytest.raises(ExecutorError, match="unexpected native TP2 placement"):
        select_native_units(changed, units)


def test_native_argv_rewrites_only_to_single_143gb_full_gpu_and_preserves_result(tmp_path: Path) -> None:
    plan, units, _results, _plan_path, item_lock, _blocked, kvt_root = _validated(tmp_path)
    native = select_native_units(plan, units)
    argv = single_h200_argv(
        plan["cells"][native[0].cell_index], item_lock=item_lock, kvt_root=kvt_root
    )
    assert argv[argv.index("--gpus") + 1] == "1x141"
    assert "--receiver-cpu-offload" not in argv
    assert "--mapped-source-device" not in argv
    assert argv[argv.index("--result") + 1] == str((kvt_root / EXPECTED_NATIVE_RESULT_RELATIVE).resolve())
    assert argv.count("--missing-id") == EXPECTED_NATIVE_IDS
    assert argv[-2:] != ["--execute", "0"]


def test_single_h200_guard_pins_uuid_capacity_idle_and_no_processes() -> None:
    calls = []

    def run(argv, **kwargs):
        calls.append(list(argv))
        if "--query-gpu=uuid,name,memory.total,memory.used,utilization.gpu" in argv:
            return __import__("subprocess").CompletedProcess(
                argv, 0, "GPU-exact, NVIDIA H200 NVL, 143771, 12, 0\n", ""
            )
        return __import__("subprocess").CompletedProcess(argv, 0, "", "")

    state = check_single_h200(
        expected_uuid="GPU-exact", max_used_mib=1024, max_utilization=1, run=run
    )
    assert state["memory_total_mib"] == 143771
    assert len(calls) == 2

    def busy(argv, **kwargs):
        if "--query-gpu=uuid,name,memory.total,memory.used,utilization.gpu" in argv:
            return __import__("subprocess").CompletedProcess(
                argv, 0, "GPU-exact, NVIDIA H200 NVL, 143771, 12, 0\n", ""
            )
        return __import__("subprocess").CompletedProcess(argv, 0, "GPU-exact, 42, python\n", "")

    with pytest.raises(ExecutorError, match="active compute"):
        check_single_h200(
            expected_uuid="GPU-exact", max_used_mib=1024, max_utilization=1, run=busy
        )


def test_post_probe_idle_wait_retries_transient_utilization_without_relaxing_limit() -> None:
    gpu_rows = iter([
        "GPU-exact, NVIDIA H200 NVL, 143771, 0, 3\n",
        "GPU-exact, NVIDIA H200 NVL, 143771, 0, 0\n",
    ])
    sleeps: list[float] = []

    def run(argv, **_kwargs):
        if "--query-gpu=uuid,name,memory.total,memory.used,utilization.gpu" in argv:
            return subprocess.CompletedProcess(argv, 0, next(gpu_rows), "")
        return subprocess.CompletedProcess(argv, 0, "", "")

    state = wait_single_h200_idle(
        expected_uuid="GPU-exact",
        max_used_mib=1024,
        max_utilization=1,
        attempts=2,
        sleep_seconds=0.25,
        run=run,
        sleep=sleeps.append,
    )
    assert state["utilization_pct"] == 0
    assert sleeps == [0.25]


def test_post_probe_idle_wait_retries_transient_compute_process() -> None:
    app_rows = iter(["GPU-exact, 42, python\n", ""])
    sleeps: list[float] = []

    def run(argv, **_kwargs):
        if "--query-gpu=uuid,name,memory.total,memory.used,utilization.gpu" in argv:
            return subprocess.CompletedProcess(
                argv, 0, "GPU-exact, NVIDIA H200 NVL, 143771, 0, 0\n", ""
            )
        return subprocess.CompletedProcess(argv, 0, next(app_rows), "")

    state = wait_single_h200_idle(
        expected_uuid="GPU-exact",
        max_used_mib=1024,
        max_utilization=1,
        attempts=2,
        sleep_seconds=0.5,
        run=run,
        sleep=sleeps.append,
    )
    assert state["memory_used_mib"] == 0
    assert sleeps == [0.5]


def test_post_probe_idle_wait_fails_closed_when_transient_never_settles() -> None:
    def run(argv, **_kwargs):
        if "--query-gpu=uuid,name,memory.total,memory.used,utilization.gpu" in argv:
            return subprocess.CompletedProcess(
                argv, 0, "GPU-exact, NVIDIA H200 NVL, 143771, 0, 3\n", ""
            )
        return subprocess.CompletedProcess(argv, 0, "", "")

    with pytest.raises(ExecutorError, match="did not settle after probe in 3 attempts"):
        wait_single_h200_idle(
            expected_uuid="GPU-exact",
            max_used_mib=1024,
            max_utilization=1,
            attempts=3,
            sleep_seconds=0,
            run=run,
            sleep=lambda _seconds: None,
        )


def test_immutable_inputs_reject_symlinks_and_detect_content_change(tmp_path: Path) -> None:
    source = tmp_path / "source.json"
    source.write_text("one\n")
    before = immutable_inputs((source,))
    source.write_text("two\n")
    assert immutable_inputs((source,)) != before
    link = tmp_path / "link.json"
    link.symlink_to(source)
    with pytest.raises(ExecutorError, match="regular file"):
        immutable_inputs((link,))


def test_bounded_resume_preserves_exact_retry_then_canonical_pending_order() -> None:
    retries = [
        (Unit(3, 0, "retry-a", "retry", 8192), ["retry-a"]),
        (Unit(3, 0, "retry-b", "retry", 8192), ["retry-b"]),
    ]
    pending = [Unit(3, index, f"id-{index}", "first", 100 + index) for index in range(5)]
    selected_retries, selected_pending = bounded_resume(retries, pending, 4)
    assert [unit.item_id for unit, _argv in selected_retries] == ["retry-a", "retry-b"]
    assert [unit.item_id for unit in selected_pending] == ["id-0", "id-1"]
    with pytest.raises(ExecutorError, match="between 1 and 32"):
        bounded_resume(retries, pending, 33)


def test_native_batch_argv_coalesces_bounded_missing_and_retry_ids(tmp_path: Path) -> None:
    plan, units, _results, _plan_path, item_lock, _blocked, kvt_root = _validated(tmp_path)
    base = single_h200_argv(plan["cells"][3], item_lock=item_lock, kvt_root=kvt_root)
    native = select_native_units(plan, units)
    argv = native_batch_argv(
        base,
        missing_ids=[native[2].item_id, native[0].item_id],
        retry_ids=[native[1].item_id],
    )

    assert argv[argv.index("--chunk-max-items") + 1] == "3"
    assert [argv[index + 1] for index, value in enumerate(argv) if value == "--missing-id"] == [
        native[2].item_id, native[0].item_id,
    ]
    assert [argv[index + 1] for index, value in enumerate(argv) if value == "--retry-id"] == [
        native[1].item_id,
    ]
    assert argv[argv.index("--retry-max-new") + 1] == "8192"
    assert argv[argv.index("--gpus") + 1] == "1x141"
    with pytest.raises(ExecutorError, match="maximum size 32"):
        native_batch_argv(base, missing_ids=[f"id-{index}" for index in range(33)])


def test_execute_resume_filters_completed_id_before_dry_run_and_batches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plan, units, results, plan_path, item_lock, blocked, kvt_root = _validated(tmp_path)
    native = select_native_units(plan, units)
    result = results[EXPECTED_NATIVE_CELL]
    completed_id = native[0].item_id
    with RowLog(shard_path(result, 0), {"result_key": EXPECTED_NATIVE_RESULT_KEY}) as log:
        log.append({"rid": f"{completed_id}|first", "id": completed_id, "pass": "first"})

    monkeypatch.setattr(h200_executor, "verify_source_commit", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(h200_executor, "check_protected_workloads", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(h200_executor, "check_single_h200", lambda **_kwargs: {})

    token_by_id = {unit.item_id: unit.tokens for unit in native}
    dry_run_ids: list[list[str]] = []
    executed_ids: list[str] = []

    def selected_ids(argv: list[str], flag: str) -> list[str]:
        return [argv[index + 1] for index, value in enumerate(argv) if value == flag]

    def run(argv, **_kwargs):
        command = list(argv)
        missing_ids = selected_ids(command, "--missing-id")
        retry_ids = selected_ids(command, "--retry-id")
        if completed_id in missing_ids:
            raise AssertionError("unfiltered frozen base dry-run was called")
        if "--probe-load" in command:
            return subprocess.CompletedProcess(command, 0, "", "")
        if "--execute" in command:
            with RowLog(shard_path(result, 0), {"result_key": EXPECTED_NATIVE_RESULT_KEY}) as log:
                for item_id in reversed(missing_ids):
                    log.append({"rid": f"{item_id}|first", "id": item_id, "pass": "first"})
                for item_id in retry_ids:
                    log.append({"rid": f"{item_id}|retry", "id": item_id, "pass": "retry"})
            executed_ids.extend([*missing_ids, *retry_ids])
            return subprocess.CompletedProcess(command, 0, "", "")

        # The underlying continuation tool applies live resume filtering on every
        # dry-run. After an execution succeeds, a second dry-run of the same
        # frozen argv therefore reports no chunks for the newly completed IDs.
        ids = [
            item_id for item_id in [*missing_ids, *retry_ids]
            if item_id not in executed_ids
        ]
        dry_run_ids.append(ids)
        chunk_max = int(command[command.index("--chunk-max-items") + 1])
        chunks = []
        for index in range(0, len(ids), chunk_max):
            chunk_ids = ids[index:index + chunk_max]
            chunks.append({
                "index": len(chunks),
                "count": len(chunk_ids),
                "ids": chunk_ids,
                "max_tokens": max(
                    (
                        token_by_id[item_id]
                        + h200_executor.EMERGENT_RETRY_TOKEN_DELTA
                        if item_id in retry_ids
                        else token_by_id[item_id]
                    )
                    for item_id in chunk_ids
                ),
            })
        payload = {
            "format": "kvt-exact-id-continuation-plan-v1",
            "chunks": chunks,
            "placement": {"pipeline": "normal"},
        }
        return subprocess.CompletedProcess(command, 0, json.dumps(payload), "")

    args = argparse.Namespace(
        plan=plan_path,
        expected_plan_sha256=sha256_file(plan_path),
        expected_source_commit=plan["source_commit"],
        item_lock=item_lock,
        blocked_manifest=blocked,
        kvt_root=kvt_root,
        gpu_uuid="GPU-exact",
        protected_check_json=["[]"],
        max_used_mib=1024,
        max_utilization=1,
        max_units=2,
        output_dir=tmp_path / "output",
        preflight_only=False,
    )
    h200_executor.execute(args, run=run)

    assert dry_run_ids[0] == [unit.item_id for unit in native[1:]]
    assert dry_run_ids.count([native[1].item_id, native[2].item_id]) == 1
    assert executed_ids == [native[1].item_id, native[2].item_id]
    assert all(completed_id not in item_ids for item_ids in dry_run_ids)
    summary = json.loads((args.output_dir / "summary.json").read_text())
    assert summary["completed_logical"] == 3


def test_native_resume_argv_rejects_non_frozen_order() -> None:
    argv = ["recover", "--missing-id", "a", "--missing-id", "b"]
    assert native_resume_argv(argv, ["b"]) == ["recover", "--missing-id", "b"]
    with pytest.raises(ExecutorError, match="frozen order"):
        native_resume_argv(argv, ["b", "a"])


def test_retry_unit_pins_prompt_plus_expanded_decode_token_need() -> None:
    first = Unit(3, 17, "4needle_1-289", "first", 223243)
    retry = retry_unit(first)

    assert retry == Unit(3, 17, "4needle_1-289", "retry", 229387)
    assert retry.tokens == first.tokens + 8192 - 2048


def test_verify_native_batch_requires_exact_ids_tokens_and_native_placement() -> None:
    units = [Unit(3, 2, "b", "first", 20), Unit(3, 5, "a", "retry", 8192)]

    def run_payload(ids=("b", "a"), count=2, max_tokens=8192, placement=None):
        payload = {
            "format": "kvt-exact-id-continuation-plan-v1",
            "chunks": [{"index": 0, "count": count, "ids": list(ids), "max_tokens": max_tokens}],
            "placement": {"pipeline": "normal"} if placement is None else placement,
        }
        return lambda argv, **kwargs: subprocess.CompletedProcess(argv, 0, json.dumps(payload), "")

    payload = verify_native_batch(["recovery"], units, run=run_payload())
    assert payload["placement"] == {"pipeline": "normal"}
    assert verify_native_batch(["recovery"], units, run=run_payload(ids=("a", "b")))
    for bad_run in (
        run_payload(ids=("a", "a")),
        run_payload(ids=("a",)),
        run_payload(ids=("a", "b", "extra"), count=3),
        run_payload(max_tokens=20),
        run_payload(placement={"devices": ["cuda:0"]}),
        run_payload(placement={"pipeline": "normal", "devices": ["cuda:0"]}),
        run_payload(placement={"pipeline": "offload"}),
    ):
        with pytest.raises(ExecutorError):
            verify_native_batch(["recovery"], units, run=bad_run)


def test_verify_native_batch_accepts_observed_mixed_retry_pending_planner_order() -> None:
    retry_ids = [
        "2needle_1-254",
        "8needle_1-231",
        "8needle_1-222",
        "2needle_1-210",
    ]
    pending_ids = ["4needle_1-233", "4needle_1-241", "4needle_1-249"]
    units = [
        *(Unit(3, index, item_id, "retry", 8192) for index, item_id in enumerate(retry_ids)),
        *(Unit(3, index, item_id, "first", 4096) for index, item_id in enumerate(pending_ids)),
    ]
    planner_ids = [
        retry_ids[0],
        retry_ids[1],
        pending_ids[0],
        retry_ids[2],
        retry_ids[3],
        pending_ids[1],
        pending_ids[2],
    ]
    payload = {
        "format": "kvt-exact-id-continuation-plan-v1",
        "chunks": [{
            "index": 0,
            "count": len(units),
            "ids": planner_ids,
            "max_tokens": 8192,
        }],
        "placement": {"pipeline": "normal"},
    }
    def run(argv, **kwargs):
        return subprocess.CompletedProcess(argv, 0, json.dumps(payload), "")

    assert verify_native_batch(["recovery"], units, run=run) == payload


def test_validate_native_batch_rows_preserves_prefix_and_accepts_reordered_selected_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    missing = [Unit(3, 0, "new-a", "first", 10), Unit(3, 1, "new-b", "first", 20)]
    retries = [Unit(3, 0, "old-c", "retry", 8192)]
    before = ["existing-1|first", "existing-2|first"]
    rows = [
        {"rid": "existing-1|first"},
        {"rid": "existing-2|first"},
        {"rid": "new-b|first"},
        {"rid": "old-c|retry"},
        {"rid": "new-a|first"},
    ]
    monkeypatch.setattr(h200_executor, "_physical_rows", lambda _result: rows)

    assert validate_native_batch_rows(missing, retries, tmp_path / "result", before) == set()
    rows.append({"rid": "unselected|retry"})
    with pytest.raises(ExecutorError, match="unexpected physical rows"):
        validate_native_batch_rows(missing, retries, tmp_path / "result", before)

    rows[:] = [
        {"rid": "existing-1|first"},
        {"rid": "existing-2|first"},
        {"rid": "new-b|first"},
        {"rid": "new-a|first"},
        {"rid": "old-c|retry"},
        {"rid": "new-a|first"},
    ]
    with pytest.raises(ExecutorError, match="unexpected physical rows"):
        validate_native_batch_rows(missing, retries, tmp_path / "result", before)

    rows[:] = [
        {"rid": "existing-1|first"},
        {"rid": "existing-2|first"},
        {"rid": "new-a|first"},
        {"rid": "new-b|first"},
        {"rid": "new-b|retry"},
        {"rid": "new-a|retry"},
        {"rid": "old-c|retry"},
    ]
    with pytest.raises(ExecutorError, match="unexpected physical rows"):
        validate_native_batch_rows(missing, retries, tmp_path / "result", before)

    rows[:] = [
        {"rid": "existing-2|first"},
        {"rid": "existing-1|first"},
        {"rid": "new-a|first"},
        {"rid": "new-b|first"},
        {"rid": "old-c|retry"},
    ]
    with pytest.raises(ExecutorError, match="changed existing physical rows"):
        validate_native_batch_rows(missing, retries, tmp_path / "result", before)


def test_non_native_inventory_excludes_native_and_rejects_symlinks(tmp_path: Path) -> None:
    native = tmp_path / "results/native/key.jsonl"
    mapped = tmp_path / "results/mapped/other.jsonl"
    with RowLog(shard_path(native, 0), {"result_key": "key"}) as log:
        log.append({"rid": "n|first", "id": "n", "pass": "first"})
    with RowLog(shard_path(mapped, 0), {"result_key": "other"}) as log:
        log.append({"rid": "m|first", "id": "m", "pass": "first"})
    inventory = _rowlog_inventory({0: mapped, 3: native}, exclude=native)
    assert set(inventory) == {str(shard_path(mapped, 0).resolve())}

    bad = mapped.parent / "other.shard1.jsonl"
    bad.symlink_to(shard_path(mapped, 0))
    with pytest.raises(ExecutorError, match="non-regular"):
        _rowlog_inventory({0: mapped, 3: native}, exclude=native)


def test_output_summary_is_exactly_native_98_and_checksum_pinned(tmp_path: Path) -> None:
    plan, units, results, plan_path, item_lock, blocked, _root = _validated(tmp_path)
    native = select_native_units(plan, units)
    result = results[EXPECTED_NATIVE_CELL]
    with RowLog(shard_path(result, 0), {"result_key": EXPECTED_NATIVE_RESULT_KEY}) as log:
        for unit in native:
            log.append({"rid": f"{unit.item_id}|first", "id": unit.item_id, "pass": "first"})
    completed = {(unit.cell_index, unit.item_id, unit.pass_name) for unit in native}
    output = tmp_path / "output"
    _write_outputs(
        output,
        plan_path=plan_path,
        item_lock=item_lock,
        blocked_manifest=blocked,
        result=result,
        units=native,
        completed=completed,
        emergent_retries=set(),
    )
    summary = json.loads((output / "summary.json").read_text())
    inventory = json.loads((output / "sha256-inventory.json").read_text())
    assert summary == {
        "completed_logical": 98,
        "emergent_retry_rows": 0,
        "format": "qwen38-native-tp2-h200-execution-summary-v1",
        "inventory_sha256": summary["inventory_sha256"],
        "logical_coverage_exact": True,
        "planned_logical": 98,
        "result_key": EXPECTED_NATIVE_RESULT_KEY,
        "rowlog_n_shards": 1,
        "rowlog_shard": 0,
    }
    assert {row["label"] for row in inventory} == {
        "blocked_manifest", "item_lock", "native_shard0", "plan"
    }
    assert all(row["sha256"] == sha256_file(Path(row["path"])) for row in inventory)
    with pytest.raises(ExecutorError, match="clobber"):
        _write_outputs(
            output,
            plan_path=plan_path,
            item_lock=item_lock,
            blocked_manifest=blocked,
            result=result,
            units=native,
            completed=completed,
            emergent_retries=set(),
        )
