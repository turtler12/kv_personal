from __future__ import annotations

import json
import subprocess
from copy import deepcopy
from pathlib import Path

import pytest

from campaigns.qwen38_flagship_hillclimb_20261122.execute_mapped_offload_plan import (
    EXPECTED_MAPPED_IDS,
    EXPECTED_NATIVE_IDS,
    check_one_idle_gpu,
    mapped_offload_argv,
    split_mapped_native,
)
from campaigns.qwen38_flagship_hillclimb_20261122.execute_tp2_blocked_plan import (
    ExecutorError,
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
