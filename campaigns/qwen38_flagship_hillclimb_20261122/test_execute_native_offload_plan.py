from __future__ import annotations

import json
import subprocess
from copy import deepcopy
from pathlib import Path

import pytest

import campaigns.qwen38_flagship_hillclimb_20261122.execute_native_offload_plan as native_executor
from campaigns.qwen38_flagship_hillclimb_20261122.execute_native_offload_plan import (
    check_gpu0_and_protected_gpu1,
    native_chunk_argv,
    native_offload_argv,
    validate_native_batch_rows,
    verify_native_chunk,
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
        plan, plan_path=plan_path, expected_plan_sha256=sha256_file(plan_path),
        expected_source_commit=plan["source_commit"], item_lock=item_lock,
        blocked_manifest=blocked_manifest, kvt_root=tmp_path / "kvt",
    )
    return plan, units, results, item_lock


def test_native_argv_targets_exact_98_unit_cell_and_only_rewrites_placement(tmp_path: Path) -> None:
    plan, units, _results, item_lock = _validated(tmp_path)
    native = [unit for unit in units if unit.cell_index == 3]
    assert len(native) == 98
    argv = native_offload_argv(plan["cells"][3], item_lock=item_lock, kvt_root=tmp_path / "kvt")
    assert argv[1:3] == ["-m", "campaigns.qwen38_flagship_hillclimb_20261122.exact_id_recovery"]
    assert argv[argv.index("--gpus") + 1] == "1x80"
    assert argv.count("--native-cpu-offload") == 1
    assert argv.count("--missing-id") == 98
    assert "--receiver-cpu-offload" not in argv
    assert str(item_lock.resolve()) in argv
    assert str((tmp_path / "kvt").resolve()) in argv[argv.index("--result") + 1]

    chunk_argv = native_chunk_argv(argv, missing_ids=[unit.item_id for unit in native])
    assert chunk_argv[chunk_argv.index("--chunk-max-items") + 1] == "98"
    assert [
        chunk_argv[index + 1]
        for index, value in enumerate(chunk_argv)
        if value == "--missing-id"
    ] == [unit.item_id for unit in native]


def test_native_argv_rejects_mapped_arm_and_frozen_placement_drift(tmp_path: Path) -> None:
    plan, _units, _results, item_lock = _validated(tmp_path)
    with pytest.raises(ExecutorError, match="requires a native arm"):
        native_offload_argv(plan["cells"][0], item_lock=item_lock, kvt_root=tmp_path / "kvt")
    changed = deepcopy(plan["cells"][3])
    changed["placement"]["tensor_parallel"] = 1
    with pytest.raises(ExecutorError, match="unexpected frozen native placement"):
        native_offload_argv(changed, item_lock=item_lock, kvt_root=tmp_path / "kvt")
    changed = deepcopy(plan["cells"][3])
    changed["plan_argv"][changed["plan_argv"].index("--gpus") + 1] = "1x80"
    with pytest.raises(ExecutorError, match="unexpected frozen --gpus"):
        native_offload_argv(changed, item_lock=item_lock, kvt_root=tmp_path / "kvt")


def test_native_argv_can_opt_into_gpu_biased_cpu_offload(tmp_path: Path) -> None:
    plan, _units, _results, item_lock = _validated(tmp_path)
    argv = native_offload_argv(
        plan["cells"][3], item_lock=item_lock, kvt_root=tmp_path / "kvt", cpu_offload_gpu_weight=3.0,
    )
    assert argv[argv.index("--cpu-offload-gpu-weight") + 1] == "3.0"
    with pytest.raises(ExecutorError, match="must be positive"):
        native_offload_argv(
            plan["cells"][3], item_lock=item_lock, kvt_root=tmp_path / "kvt", cpu_offload_gpu_weight=0.0,
        )


def test_native_chunk_argv_coalesces_explicit_missing_and_retry_selection(tmp_path: Path) -> None:
    plan, _units, _results, item_lock = _validated(tmp_path)
    base = native_offload_argv(plan["cells"][3], item_lock=item_lock, kvt_root=tmp_path / "kvt")
    argv = native_chunk_argv(base, missing_ids=["missing-b", "missing-a"], retry_ids=["retry-c"])

    assert argv[argv.index("--chunk-max-items") + 1] == "3"
    assert [argv[index + 1] for index, value in enumerate(argv) if value == "--missing-id"] == [
        "missing-b", "missing-a"
    ]
    assert [argv[index + 1] for index, value in enumerate(argv) if value == "--retry-id"] == [
        "retry-c"
    ]
    assert argv[argv.index("--retry-max-new") + 1] == "8192"
    assert not any(unit["id"] in argv for unit in plan["cells"][3]["units"])


def test_verify_native_chunk_requires_exact_order_tokens_and_placement() -> None:
    units = [Unit(3, 2, "b", "first", 20), Unit(3, 5, "a", "first", 40)]

    def run_payload(ids=("b", "a"), count=2, max_tokens=40, devices=("cuda:0", "cpu")):
        payload = {
            "format": "kvt-exact-id-continuation-plan-v1",
            "chunks": [{"index": 0, "count": count, "ids": list(ids), "max_tokens": max_tokens}],
            "placement": {"devices": list(devices)},
        }
        return lambda argv, **kwargs: subprocess.CompletedProcess(argv, 0, json.dumps(payload), "")

    verify_native_chunk(["recovery"], units, run=run_payload())
    for bad_run in (
        run_payload(ids=("a", "b")),
        run_payload(max_tokens=39),
        run_payload(devices=("cuda:0",)),
    ):
        with pytest.raises(ExecutorError):
            verify_native_chunk(["recovery"], units, run=bad_run)


def test_validate_native_batch_rows_accepts_only_selected_first_retry_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    missing = [Unit(3, 0, "new-a", "first", 10), Unit(3, 1, "new-b", "first", 20)]
    retries = [Unit(3, 0, "old-c", "retry", 8192)]
    rows = [
        {"rid": "kept|first"}, {"rid": "new-a|first"}, {"rid": "new-b|first"},
        {"rid": "new-b|retry"}, {"rid": "old-c|retry"},
    ]
    monkeypatch.setattr(native_executor, "_physical_rows", lambda _result: rows)
    assert validate_native_batch_rows(missing, retries, tmp_path / "result", {"kept|first"}) == {
        "new-b"
    }

    rows.append({"rid": "unselected|retry"})
    with pytest.raises(ExecutorError, match="unexpected physical rows"):
        validate_native_batch_rows(missing, retries, tmp_path / "result", {"kept|first"})


def test_gpu_check_requires_idle_gpu0_and_exact_protected_gpu1_pid_uuid() -> None:
    calls: list[list[str]] = []

    def run_ok(argv, **kwargs):
        calls.append(list(argv))
        if "--query-gpu=index,uuid,memory.total,memory.used" in argv:
            return subprocess.CompletedProcess(
                argv, 0, "0, GPU-idle, 81559, 100\n1, GPU-protected, 81559, 70000\n", ""
            )
        if "--query-compute-apps=gpu_uuid,pid,process_name" in argv:
            return subprocess.CompletedProcess(argv, 0, "GPU-protected, 4242, protected\n", "")
        raise AssertionError(argv)

    check_gpu0_and_protected_gpu1(
        protected_uuid="GPU-protected", protected_pid=4242, max_used_mib=1024, run=run_ok
    )
    assert all(call[0] == "nvidia-smi" for call in calls)
    assert not any(any(token in {"kill", "pkill", "ssh"} for token in call) for call in calls)

    with pytest.raises(ExecutorError, match="PID/UUID association changed"):
        check_gpu0_and_protected_gpu1(
            protected_uuid="GPU-protected", protected_pid=9999, max_used_mib=1024, run=run_ok
        )

    def run_gpu0_busy(argv, **kwargs):
        if "--query-gpu=index,uuid,memory.total,memory.used" in argv:
            return subprocess.CompletedProcess(
                argv, 0, "0, GPU-idle, 81559, 100\n1, GPU-protected, 81559, 70000\n", ""
            )
        return subprocess.CompletedProcess(
            argv, 0, "GPU-idle, 7, unsafe\nGPU-protected, 4242, protected\n", ""
        )

    with pytest.raises(ExecutorError, match="GPU0 has active compute"):
        check_gpu0_and_protected_gpu1(
            protected_uuid="GPU-protected", protected_pid=4242,
            max_used_mib=1024, run=run_gpu0_busy,
        )
