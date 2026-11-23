from __future__ import annotations

import json
import subprocess
from copy import deepcopy
from pathlib import Path

import pytest

from campaigns.qwen38_flagship_hillclimb_20261122.execute_tp2_blocked_plan import (
    ExecutorError,
    Unit,
    _physical_rows,
    canonical_json_sha256,
    canonical_retry_state,
    check_protected_workloads,
    check_two_idle_gpus,
    completed_units,
    emergent_retry_argv,
    parse_plan_output,
    require_exact_new_rows,
    sha256_file,
    validate_first_execution_rows,
    validate_plan,
    verify_current_chunk_zero,
    write_outputs,
)
from kvt.store.rowlog import RowLog, shard_path

ROOT = Path(__file__).parent
PLAN = ROOT / "tp2-blocked-plan-20261123.json"


def _frozen_fixture(tmp_path: Path) -> tuple[dict, Path, Path, Path, Path]:
    plan = json.loads(PLAN.read_text())
    item_lock = tmp_path / "item-lock.json"
    item_lock.write_text('{"schema_version":2}\n')
    plan["item_lock_sha256"] = sha256_file(item_lock)
    blocked_manifest = tmp_path / "blocked.json"
    blocked = {"format": "test-blocked", "id_count": 391}
    blocked_manifest.write_text(json.dumps(blocked, indent=2) + "\n")
    plan["blocked_manifest_sha256"] = canonical_json_sha256(blocked)
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(json.dumps(plan, indent=2, sort_keys=True) + "\n")
    return plan, plan_path, item_lock, blocked_manifest, tmp_path / "kvt"


def _validated(tmp_path: Path):
    plan, plan_path, item_lock, blocked_manifest, kvt_root = _frozen_fixture(tmp_path)
    units, results = validate_plan(
        plan,
        plan_path=plan_path,
        expected_plan_sha256=sha256_file(plan_path),
        expected_source_commit=plan["source_commit"],
        item_lock=item_lock,
        blocked_manifest=blocked_manifest,
        kvt_root=kvt_root,
    )
    return plan, units, results


def test_shipped_plan_validates_exact_391_canonical_singletons(tmp_path: Path) -> None:
    plan, units, results = _validated(tmp_path)
    assert len(units) == 391
    assert len({(unit.cell_index, unit.item_id, unit.pass_name) for unit in units}) == 391
    assert set(results) == set(range(8))
    assert all(path.resolve().is_relative_to((tmp_path / "kvt").resolve()) for path in results.values())
    assert [unit.tokens for unit in units if unit.cell_index == 0] == sorted(
        unit.tokens for unit in units if unit.cell_index == 0
    )
    assert plan["host"]["concurrent_execution_units"] == 1


def test_validation_fails_closed_on_hash_path_source_or_shard_change(tmp_path: Path) -> None:
    plan, plan_path, item_lock, blocked_manifest, kvt_root = _frozen_fixture(tmp_path)
    common = dict(
        plan_path=plan_path,
        expected_plan_sha256=sha256_file(plan_path),
        expected_source_commit=plan["source_commit"],
        item_lock=item_lock,
        blocked_manifest=blocked_manifest,
        kvt_root=kvt_root,
    )
    with pytest.raises(ExecutorError, match="plan SHA256"):
        validate_plan(plan, **{**common, "expected_plan_sha256": "0" * 64})
    with pytest.raises(ExecutorError, match="source_commit"):
        validate_plan(plan, **{**common, "expected_source_commit": "wrong"})

    escaped = deepcopy(plan)
    escaped["cells"][0]["canonical_result_relative"] = "../escape.jsonl"
    with pytest.raises(ExecutorError, match="non-canonical"):
        validate_plan(escaped, **common)

    bad_shard = deepcopy(plan)
    bad_shard["cells"][0]["units"][0]["shard"] = 1
    with pytest.raises(ExecutorError, match="malformed singleton"):
        validate_plan(bad_shard, **common)


def test_exact_repeated_appends_are_safe_but_frozen_chunk_numbers_shift(tmp_path: Path) -> None:
    """RowLog append is safe, while exact_id_recovery chunk N is a dynamic pending index."""
    base = tmp_path / "result.jsonl"
    shard = shard_path(base, 0)
    header = {"format": "test", "result_key": "result"}
    with RowLog(shard, header) as log:
        assert log.append({"rid": "a|first", "id": "a", "pass": "first"})
    with RowLog(shard, header) as log:
        assert not log.append({"rid": "a|first", "id": "a", "pass": "first"})
        assert log.append({"rid": "b|first", "id": "b", "pass": "first"})
    rows = _physical_rows(base)
    assert [row["rid"] for row in rows] == ["a|first", "b|first"]

    # After a completes, the old frozen chunk 1 (b) becomes current chunk 0.
    original = ["a", "b", "c"]
    assert original[1] == [item for item in original if item != "a"][0]


def test_resume_requires_exact_id_pass_and_rejects_physical_duplicates(tmp_path: Path) -> None:
    base = tmp_path / "result.jsonl"
    shard = shard_path(base, 0)
    header = {"format": "test", "result_key": "result"}
    unit = Unit(0, 0, "a", "retry", 10)
    with RowLog(shard, header) as log:
        log.append({"rid": "a|first", "id": "a", "pass": "first"})
    assert completed_units([unit], {0: base}) == set()
    with RowLog(shard, header) as log:
        log.append({"rid": "a|retry", "id": "a", "pass": "retry"})
    assert completed_units([unit], {0: base}) == {(0, "a", "retry")}

    with shard.open("a") as target:
        target.write(json.dumps({"rid": "a|retry", "id": "a", "pass": "retry"}) + "\n")
    with pytest.raises(ExecutorError, match="duplicate physical"):
        completed_units([unit], {0: base})


def test_idle_gpu_and_operator_checks_fail_closed_without_process_actions() -> None:
    calls: list[list[str]] = []

    def fake_run(argv, **kwargs):
        calls.append(list(argv))
        if "--query-gpu=index,uuid,memory.total,memory.used" in argv:
            return subprocess.CompletedProcess(argv, 0, "0, GPU-a, 81559, 12\n1, GPU-b, 81559, 13\n", "")
        if "--query-compute-apps=gpu_uuid,pid,process_name" in argv:
            return subprocess.CompletedProcess(argv, 0, "", "")
        return subprocess.CompletedProcess(argv, 0, "", "")

    check_protected_workloads([["/operator/check-protected"]], run=fake_run)
    check_two_idle_gpus([0, 1], max_used_mib=100, run=fake_run)
    assert all(call[0] in {"/operator/check-protected", "nvidia-smi"} for call in calls)
    assert not any(any(token in {"kill", "pkill", "ssh"} for token in call) for call in calls)

    with pytest.raises(ExecutorError, match="exactly two"):
        check_two_idle_gpus([0], max_used_mib=100, run=fake_run)
    with pytest.raises(ExecutorError, match="operator-supplied"):
        check_protected_workloads([], run=fake_run)


def test_idle_gpu_check_allows_unrelated_gpus_and_processes_by_uuid() -> None:
    def fake_run(argv, **kwargs):
        if "--query-gpu=index,uuid,memory.total,memory.used" in argv:
            output = (
                "0, GPU-busy-0, 81559, 70000\n"
                "1, GPU-authorized-1, 81559, 100\n"
                "2, GPU-authorized-2, 81559, 200\n"
                "3, GPU-busy-3, 81559, 65000\n"
            )
            return subprocess.CompletedProcess(argv, 0, output, "")
        if "--query-compute-apps=gpu_uuid,pid,process_name" in argv:
            output = "GPU-busy-0, 111, protected-a\nGPU-busy-3, 333, protected-b\n"
            return subprocess.CompletedProcess(argv, 0, output, "")
        raise AssertionError(argv)

    check_two_idle_gpus([1, 2], max_used_mib=1024, run=fake_run)


def test_idle_gpu_check_rejects_process_on_authorized_uuid() -> None:
    def fake_run(argv, **kwargs):
        if "--query-gpu=index,uuid,memory.total,memory.used" in argv:
            output = (
                "0, GPU-other, 81559, 70000\n"
                "4, GPU-authorized-4, 81559, 100\n"
                "7, GPU-authorized-7, 81559, 200\n"
            )
            return subprocess.CompletedProcess(argv, 0, output, "")
        if "--query-compute-apps=gpu_uuid,pid,process_name" in argv:
            output = "GPU-other, 111, unrelated\nGPU-authorized-7, 777, must-block\n"
            return subprocess.CompletedProcess(argv, 0, output, "")
        raise AssertionError(argv)

    with pytest.raises(ExecutorError, match="authorized GPUs have active compute processes"):
        check_two_idle_gpus([4, 7], max_used_mib=1024, run=fake_run)


def test_dynamic_chunk_zero_must_match_next_frozen_id_and_tokens() -> None:
    unit = Unit(2, 17, "wanted", "first", 1234)

    def run_ok(argv, **kwargs):
        payload = {
            "format": "kvt-exact-id-continuation-plan-v1",
            "chunks": [{"index": 0, "count": 1, "max_tokens": 1234, "ids": ["wanted"]}],
        }
        return subprocess.CompletedProcess(argv, 0, json.dumps(payload), "")

    verify_current_chunk_zero(["recovery"], unit, run=run_ok)

    def run_wrong(argv, **kwargs):
        payload = {
            "format": "kvt-exact-id-continuation-plan-v1",
            "chunks": [{"index": 0, "count": 1, "max_tokens": 1234, "ids": ["other"]}],
        }
        return subprocess.CompletedProcess(argv, 0, json.dumps(payload), "")

    with pytest.raises(ExecutorError, match="does not match"):
        verify_current_chunk_zero(["recovery"], unit, run=run_wrong)


def test_parse_plan_output_rejects_non_plan_json() -> None:
    proc = subprocess.CompletedProcess([], 0, json.dumps({"format": "wrong"}), "")
    with pytest.raises(ExecutorError, match="unexpected recovery"):
        parse_plan_output(proc)


def test_emergent_retry_state_requires_canonical_length_first_without_loop(tmp_path: Path) -> None:
    base = tmp_path / "result.jsonl"
    shard = shard_path(base, 0)
    header = {"format": "test", "result_key": "result"}
    unit = Unit(0, 0, "a", "first", 4096)
    assert canonical_retry_state(unit, base) is None
    with RowLog(shard, header) as log:
        log.append({"rid": "a|first", "id": "a", "pass": "first", "finish": "length", "looped": False})
    assert canonical_retry_state(unit, base) == "pending"
    with RowLog(shard, header) as log:
        log.append({"rid": "a|retry", "id": "a", "pass": "retry", "finish": "stop", "looped": False})
    assert canonical_retry_state(unit, base) == "complete"

    bad = tmp_path / "bad.jsonl"
    with RowLog(shard_path(bad, 0), {"format": "test", "result_key": "bad"}) as log:
        log.append({"rid": "a|first", "id": "a", "pass": "first", "finish": "stop", "looped": False})
        log.append({"rid": "a|retry", "id": "a", "pass": "retry"})
    with pytest.raises(ExecutorError, match="unexpected retry row"):
        canonical_retry_state(unit, bad)


def test_emergent_retry_argv_is_exact_and_uses_8192() -> None:
    argv = ["python", "tool", "--explicit-missing-only", "--missing-id", "a", "--missing-id", "b"]
    retry = emergent_retry_argv(argv, "b")
    assert retry == [
        "python", "tool", "--explicit-missing-only", "--retry-id", "b", "--retry-max-new", "8192"
    ]
    with pytest.raises(ExecutorError, match="unexpectedly contains retry"):
        emergent_retry_argv([*argv, "--retry-id", "a"], "b")


def test_exact_row_delta_rejects_extras_and_summary_separates_logical_retry_rows(tmp_path: Path) -> None:
    base = tmp_path / "result.jsonl"
    shard = shard_path(base, 0)
    header = {"format": "test", "result_key": "result"}
    with RowLog(shard, header) as log:
        log.append({"rid": "a|first", "id": "a", "pass": "first"})
    require_exact_new_rows(base, set(), {"a|first"})
    with RowLog(shard, header) as log:
        log.append({"rid": "extra|first", "id": "extra", "pass": "first"})
    with pytest.raises(ExecutorError, match="unexpected physical rows"):
        require_exact_new_rows(base, set(), {"a|first"})

    plan = tmp_path / "plan.json"
    lock = tmp_path / "lock.json"
    blocked = tmp_path / "blocked.json"
    for path in (plan, lock, blocked):
        path.write_text("{}\n")
    output = tmp_path / "output"
    write_outputs(
        output, plan_path=plan, item_lock=lock, blocked_manifest=blocked,
        results={0: base}, units=[Unit(0, 0, "a", "first", 1)],
        completed=set(), emergent_retries={(0, "a")},
    )
    summary = json.loads((output / "summary.json").read_text())
    assert summary["planned_logical"] == 1
    assert summary["completed_logical"] == 0
    assert not summary["logical_coverage_exact"]
    assert summary["emergent_retry_rows"] == 1


def test_first_execution_accepts_first_only_pending_follow_up_or_canonical_automatic_retry(
    tmp_path: Path,
) -> None:
    header = {"format": "test", "result_key": "result"}
    unit = Unit(0, 0, "a", "first", 4096)

    first_only = tmp_path / "result.jsonl"
    with RowLog(shard_path(first_only, 0), header) as log:
        log.append({"rid": "a|first", "id": "a", "pass": "first", "finish": "length", "looped": False})
    assert not validate_first_execution_rows(unit, first_only, set())
    assert canonical_retry_state(unit, first_only) == "pending"

    automatic = tmp_path / "automatic.jsonl"
    automatic_header = {"format": "test", "result_key": "automatic"}
    with RowLog(shard_path(automatic, 0), automatic_header) as log:
        log.append({"rid": "a|first", "id": "a", "pass": "first", "finish": "length", "looped": False})
        log.append({"rid": "a|retry", "id": "a", "pass": "retry", "finish": "stop", "looped": False})
    assert validate_first_execution_rows(unit, automatic, set())
    assert canonical_retry_state(unit, automatic) == "complete"


def test_first_execution_rejects_noncanonical_retry_and_all_other_deltas(tmp_path: Path) -> None:
    unit = Unit(0, 0, "a", "first", 4096)
    noncanonical = tmp_path / "noncanonical.jsonl"
    with RowLog(shard_path(noncanonical, 0), {"format": "test", "result_key": "noncanonical"}) as log:
        log.append({"rid": "a|first", "id": "a", "pass": "first", "finish": "stop", "looped": False})
        log.append({"rid": "a|retry", "id": "a", "pass": "retry"})
    with pytest.raises(ExecutorError, match="unexpected retry row"):
        validate_first_execution_rows(unit, noncanonical, set())

    extra = tmp_path / "extra.jsonl"
    with RowLog(shard_path(extra, 0), {"format": "test", "result_key": "extra"}) as log:
        log.append({"rid": "a|first", "id": "a", "pass": "first", "finish": "length", "looped": False})
        log.append({"rid": "a|retry", "id": "a", "pass": "retry"})
        log.append({"rid": "b|first", "id": "b", "pass": "first"})
    with pytest.raises(ExecutorError, match="unexpected physical rows"):
        validate_first_execution_rows(unit, extra, set())
