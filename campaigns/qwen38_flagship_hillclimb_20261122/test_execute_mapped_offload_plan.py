from __future__ import annotations

import json
import subprocess
from copy import deepcopy
from pathlib import Path

import pytest

import campaigns.qwen38_flagship_hillclimb_20261122.execute_mapped_offload_plan as mapped_executor
from campaigns.qwen38_flagship_hillclimb_20261122.execute_mapped_offload_plan import (
    EXPECTED_MAPPED_IDS,
    EXPECTED_NATIVE_IDS,
    check_one_idle_gpu,
    classify_mapped_pending,
    mapped_chunk_argv,
    mapped_offload_argv,
    split_mapped_native,
    validate_mapped_batch_rows,
    verify_mapped_chunk,
)
from campaigns.qwen38_flagship_hillclimb_20261122.execute_tp2_blocked_plan import (
    ExecutorError,
    Unit,
    canonical_json_sha256,
    sha256_file,
    validate_plan,
)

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
    units, results = validate_plan(
        plan,
        plan_path=plan_path,
        expected_plan_sha256=sha256_file(plan_path),
        expected_source_commit=plan["source_commit"],
        item_lock=item_lock,
        blocked_manifest=blocked_manifest,
        kvt_root=tmp_path / "kvt",
    )
    return plan, units, results, item_lock


def test_shipped_plan_splits_exact_293_mapped_and_98_native(tmp_path: Path) -> None:
    plan, units, _results, _item_lock = _validated(tmp_path)
    mapped, native = split_mapped_native(plan, units)
    assert len(mapped) == EXPECTED_MAPPED_IDS == 293
    assert len(native) == EXPECTED_NATIVE_IDS == 98
    assert {unit.cell_index for unit in mapped} == {0, 1, 2, 4, 5, 6}
    assert {unit.cell_index for unit in native} == {3}
    assert all(plan["cells"][unit.cell_index]["arm"].startswith("map:") for unit in mapped)
    assert all(plan["cells"][unit.cell_index]["arm"].startswith("native:") for unit in native)


def test_partition_fails_closed_on_kind_placement_or_count_drift(tmp_path: Path) -> None:
    plan, units, _results, _item_lock = _validated(tmp_path)
    changed = deepcopy(plan)
    changed["cells"][0]["placement"]["receiver_devices"] = ["cuda:0"]
    with pytest.raises(ExecutorError, match="unexpected frozen mapped placement"):
        split_mapped_native(changed, units)

    changed = deepcopy(plan)
    changed["cells"][0]["arm"] = "other:unsafe"
    with pytest.raises(ExecutorError, match="unsupported arm kind"):
        split_mapped_native(changed, units)

    with pytest.raises(ExecutorError, match="partition mismatch"):
        split_mapped_native(plan, units[:-1])


def test_mapped_argv_rewrites_only_gpu_placement_and_keeps_selectors(tmp_path: Path) -> None:
    plan, _units, _results, item_lock = _validated(tmp_path)
    cell = plan["cells"][0]
    argv = mapped_offload_argv(cell, item_lock=item_lock, kvt_root=tmp_path / "kvt")
    assert argv[0] != "python"
    assert argv[1:3] == ["-m", "campaigns.qwen38_flagship_hillclimb_20261122.exact_id_recovery"]
    assert argv[argv.index("--gpus") + 1] == "1x80"
    assert argv.count("--receiver-cpu-offload") == 1
    assert argv.count("--mapped-source-device") == 1
    assert argv[argv.index("--mapped-source-device") + 1] == "cuda:0"
    assert "--receiver-devices" not in argv
    assert "cuda:0,cuda:1" not in argv
    assert argv.count("--missing-id") == cell["id_count"]
    assert str(item_lock.resolve()) in argv
    assert str((tmp_path / "kvt").resolve()) in argv[argv.index("--result") + 1]


def test_mapped_argv_rejects_native_or_placement_drift(tmp_path: Path) -> None:
    plan, _units, _results, item_lock = _validated(tmp_path)
    with pytest.raises(ExecutorError, match="incomplete mapped offload rewrite"):
        mapped_offload_argv(plan["cells"][3], item_lock=item_lock, kvt_root=tmp_path / "kvt")

    changed = deepcopy(plan["cells"][0])
    pos = changed["plan_argv"].index("--receiver-devices")
    changed["plan_argv"][pos + 1] = "cuda:0"
    with pytest.raises(ExecutorError, match="unexpected frozen receiver placement"):
        mapped_offload_argv(changed, item_lock=item_lock, kvt_root=tmp_path / "kvt")

    changed = deepcopy(plan["cells"][0])
    changed["plan_argv"].extend(["--mapped-source-device", "cuda:0"])
    with pytest.raises(ExecutorError, match="already selects mapped source placement"):
        mapped_offload_argv(changed, item_lock=item_lock, kvt_root=tmp_path / "kvt")


def test_mapped_argv_can_opt_into_gpu_biased_cpu_offload(tmp_path: Path) -> None:
    plan, _units, _results, item_lock = _validated(tmp_path)
    argv = mapped_offload_argv(
        plan["cells"][0], item_lock=item_lock, kvt_root=tmp_path / "kvt", cpu_offload_gpu_weight=3.0,
    )
    assert argv[argv.index("--cpu-offload-gpu-weight") + 1] == "3.0"
    with pytest.raises(ExecutorError, match="must be positive"):
        mapped_offload_argv(
            plan["cells"][0], item_lock=item_lock, kvt_root=tmp_path / "kvt", cpu_offload_gpu_weight=0.0,
        )


def test_mapped_chunk_argv_coalesces_explicit_missing_and_retry_selection(tmp_path: Path) -> None:
    plan, _units, _results, item_lock = _validated(tmp_path)
    base = mapped_offload_argv(plan["cells"][0], item_lock=item_lock, kvt_root=tmp_path / "kvt")
    argv = mapped_chunk_argv(base, missing_ids=["missing-b", "missing-a"], retry_ids=["retry-c"])

    assert argv[argv.index("--chunk-max-items") + 1] == "3"
    assert [argv[index + 1] for index, value in enumerate(argv) if value == "--missing-id"] == [
        "missing-b", "missing-a"
    ]
    assert [argv[index + 1] for index, value in enumerate(argv) if value == "--retry-id"] == [
        "retry-c"
    ]
    assert argv[argv.index("--retry-max-new") + 1] == "8192"
    assert not any(unit["id"] in argv for unit in plan["cells"][0]["units"])


def test_shipped_retry_cell_uses_only_retry_selectors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plan, units, results, item_lock = _validated(tmp_path)
    mapped, _native = split_mapped_native(plan, units)
    retry_units = [unit for unit in mapped if unit.cell_index == 4]
    assert len(retry_units) == 13
    assert {unit.pass_name for unit in retry_units} == {"retry"}

    first_rows = [
        {
            "rid": f"{unit.item_id}|first",
            "id": unit.item_id,
            "pass": "first",
            "finish": "length",
            "looped": False,
        }
        for unit in retry_units
    ]
    monkeypatch.setattr(mapped_executor, "_physical_rows", lambda result: first_rows if result == results[4] else [])
    missing, explicit_retries, emergent_retries = classify_mapped_pending(mapped, results, set())
    assert not [unit for unit in missing if unit.cell_index == 4]
    cell_retries = [unit for unit in explicit_retries if unit.cell_index == 4]
    assert cell_retries == retry_units
    assert not [unit for unit in emergent_retries if unit.cell_index == 4]

    base = mapped_offload_argv(plan["cells"][4], item_lock=item_lock, kvt_root=tmp_path / "kvt")
    argv = mapped_chunk_argv(base, retry_ids=[unit.item_id for unit in cell_retries])
    assert "--missing-id" not in argv
    assert argv.count("--retry-id") == 13
    assert argv[argv.index("--retry-max-new") + 1] == "8192"


def test_verify_mapped_chunk_requires_one_exact_ordered_chunk_and_token_maximum() -> None:
    units = [Unit(0, 2, "b", "first", 20), Unit(0, 5, "a", "first", 40)]

    def run_payload(ids=("b", "a"), count=2, max_tokens=40, extra_chunks=()):
        payload = {
            "format": "kvt-exact-id-continuation-plan-v1",
            "chunks": [
                {"index": 0, "count": count, "ids": list(ids), "max_tokens": max_tokens},
                *extra_chunks,
            ],
        }
        return lambda argv, **kwargs: subprocess.CompletedProcess(argv, 0, json.dumps(payload), "")

    verify_mapped_chunk(["recovery"], units, run=run_payload())
    for bad_run in (
        run_payload(ids=("a", "b")),
        run_payload(max_tokens=39),
        run_payload(extra_chunks=({"index": 1, "count": 1, "ids": ["x"], "max_tokens": 1},)),
    ):
        with pytest.raises(ExecutorError, match="dry-run chunk content differs"):
            verify_mapped_chunk(["recovery"], units, run=bad_run)


def test_validate_mapped_batch_rows_accepts_only_selected_first_retry_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    missing = [Unit(0, 0, "new-a", "first", 10), Unit(0, 1, "new-b", "first", 20)]
    retries = [Unit(0, 0, "old-c", "retry", 8192)]
    rows = [
        {"rid": "kept|first"}, {"rid": "new-a|first"}, {"rid": "new-b|first"},
        {"rid": "new-b|retry"}, {"rid": "old-c|retry"},
    ]
    monkeypatch.setattr(mapped_executor, "_physical_rows", lambda _result: rows)
    assert validate_mapped_batch_rows(missing, retries, tmp_path / "result", {"kept|first"}) == {
        "new-b"
    }

    rows.append({"rid": "unselected|retry"})
    with pytest.raises(ExecutorError, match="unexpected physical rows"):
        validate_mapped_batch_rows(missing, retries, tmp_path / "result", {"kept|first"})


def test_single_gpu_check_scopes_processes_by_uuid_and_never_acts_on_them() -> None:
    calls: list[list[str]] = []

    def run_ok(argv, **kwargs):
        calls.append(list(argv))
        if "--query-gpu=index,uuid,memory.total,memory.used" in argv:
            return subprocess.CompletedProcess(argv, 0, "0, GPU-busy, 81559, 70000\n4, GPU-idle, 81559, 100\n", "")
        if "--query-compute-apps=gpu_uuid,pid,process_name" in argv:
            return subprocess.CompletedProcess(argv, 0, "GPU-busy, 111, protected\n", "")
        raise AssertionError(argv)

    check_one_idle_gpu(4, max_used_mib=1024, run=run_ok)
    assert all(call[0] == "nvidia-smi" for call in calls)
    assert not any(any(token in {"kill", "pkill", "ssh"} for token in call) for call in calls)

    def run_busy(argv, **kwargs):
        if "--query-gpu=index,uuid,memory.total,memory.used" in argv:
            return subprocess.CompletedProcess(argv, 0, "4, GPU-idle, 81559, 100\n", "")
        return subprocess.CompletedProcess(argv, 0, "GPU-idle, 444, must-block\n", "")

    with pytest.raises(ExecutorError, match="active compute processes"):
        check_one_idle_gpu(4, max_used_mib=1024, run=run_busy)
    with pytest.raises(ExecutorError, match="non-negative"):
        check_one_idle_gpu(-1, max_used_mib=1024, run=run_ok)
