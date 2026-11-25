from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from campaigns.qwen38_flagship_hillclimb_20261122 import run_lambda_math500_promotion_screen as runner


def _proc(root: Path, pid: int, ppid: int, argv: tuple[str, ...]) -> None:
    directory = root / str(pid)
    directory.mkdir(parents=True)
    (directory / "cmdline").write_bytes(b"\0".join(part.encode() for part in argv) + b"\0")
    (directory / "status").write_text(f"Name:\ttest\nPPid:\t{ppid}\n")


def test_fixed_screen_and_lambda_identity_are_pinned() -> None:
    repo = Path(__file__).resolve().parents[2]
    plan, ids = runner.load_screen(repo)
    assert len(ids) == len(set(ids)) == 32
    assert tuple(stage["name"] for stage in plan["stages"]) == runner.STAGE_ORDER
    assert runner.HOST_GPU_UUID == "GPU-34d98cf2-c687-0a14-3022-4043241b60d8"
    assert (runner.PROTECTED_GPU_UUID, runner.PROTECTED_GPU_PID) == (
        "GPU-0dfc30c3-f99c-3d25-a57c-53c1e6290303", 20268)


def test_quiesce_receipt_requires_checksum_and_exact_handoff(tmp_path: Path) -> None:
    receipt = tmp_path / "receipt.json"
    value = {"format": runner.QUIESCE_FORMAT, "outcome": "quiesced", "verified_at": "2026-11-24T23:40:00Z",
             "host_gpu_uuid": runner.HOST_GPU_UUID, "protected_gpu_uuid": runner.PROTECTED_GPU_UUID,
             "protected_gpu_pid": runner.PROTECTED_GPU_PID, "mapped_recovery_parent_pid": None,
             "mapped_recovery_child_pids": []}
    receipt.write_text(json.dumps(value))
    digest = hashlib.sha256(receipt.read_bytes()).hexdigest()
    assert runner.load_quiesce_receipt(receipt, digest)["outcome"] == "quiesced"
    value["protected_gpu_pid"] = 1
    receipt.write_text(json.dumps(value))
    digest = hashlib.sha256(receipt.read_bytes()).hexdigest()
    with pytest.raises(runner.GuardError, match="does not authorize"):
        runner.load_quiesce_receipt(receipt, digest)


def test_exact_gpu0_and_protected_gpu1_before_after_check(monkeypatch: pytest.MonkeyPatch) -> None:
    gpu_rows = "\n".join((
        f"0, {runner.HOST_GPU_UUID}, NVIDIA A100-SXM4-80GB, 81920, 10, 0",
        f"1, {runner.PROTECTED_GPU_UUID}, NVIDIA A100-SXM4-80GB, 81920, 70123, 88",
    ))
    apps = f"{runner.PROTECTED_GPU_UUID}, {runner.PROTECTED_GPU_PID}, python, 70123"
    replies = iter((gpu_rows, apps, gpu_rows, apps))
    monkeypatch.setattr(runner, "run_text", lambda *args, **kwargs: next(replies))
    assert runner.assert_lambda_gpus(1024, 1)["protected_process"]["pid"] == runner.PROTECTED_GPU_PID
    assert runner.assert_lambda_gpus(1024, 1)["gpu0"]["uuid"] == runner.HOST_GPU_UUID


def test_gpu1_wrong_pid_and_gpu0_compute_process_fail_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    gpu_rows = "\n".join((
        f"0, {runner.HOST_GPU_UUID}, NVIDIA A100-SXM4-80GB, 81920, 10, 0",
        f"1, {runner.PROTECTED_GPU_UUID}, NVIDIA A100-SXM4-80GB, 81920, 10, 0",
    ))
    replies = iter((gpu_rows, f"{runner.PROTECTED_GPU_UUID}, 1, python, 10"))
    monkeypatch.setattr(runner, "run_text", lambda *args, **kwargs: next(replies))
    with pytest.raises(runner.GuardError, match="protected GPU1"):
        runner.assert_lambda_gpus(1024, 1)
    replies = iter((gpu_rows, "\n".join((
        f"{runner.HOST_GPU_UUID}, 99, python, 10",
        f"{runner.PROTECTED_GPU_UUID}, {runner.PROTECTED_GPU_PID}, python, 10"))))
    monkeypatch.setattr(runner, "run_text", lambda *args, **kwargs: next(replies))
    with pytest.raises(runner.GuardError, match="GPU0 has active"):
        runner.assert_lambda_gpus(1024, 1)


def test_recovery_parent_child_tree_is_rejected(tmp_path: Path) -> None:
    _proc(tmp_path, 40, 1, ("python", "execute_mapped_offload_plan.py", "--execute"))
    _proc(tmp_path, 41, 40, ("python", "worker.py"))
    with pytest.raises(runner.GuardError, match="parent or child"):
        runner.assert_no_mapped_recovery(tmp_path, ())
    (tmp_path / "40" / "cmdline").write_bytes(b"python\0idle.py\0")
    runner.assert_no_mapped_recovery(tmp_path, ())


def test_post_harness_wait_revalidates_and_settles_transient_cuda_process(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    checks = {"recovery": 0, "gpu": 0}
    clock = iter((0.0, 0.0, 0.5))
    monkeypatch.setattr(runner.time, "monotonic", lambda: next(clock))
    monkeypatch.setattr(runner.time, "sleep", lambda _seconds: None)
    monkeypatch.setattr(runner, "assert_no_mapped_recovery",
                        lambda proc_root, lock_paths: checks.__setitem__("recovery", checks["recovery"] + 1))

    def gpu_check(max_used: int, max_utilization: int) -> dict[str, object]:
        checks["gpu"] += 1
        if checks["gpu"] == 1:
            raise runner.GuardError("authorized Lambda GPU0 has active compute processes")
        return {"gpu0": {"uuid": runner.HOST_GPU_UUID}}

    monkeypatch.setattr(runner, "assert_lambda_gpus", gpu_check)
    settled = runner.wait_for_post_harness_settle(
        proc_root=tmp_path, lock_paths=(), max_gpu0_used_mib=1024, max_gpu0_utilization=1,
        timeout_seconds=2.0, poll_seconds=0.5)
    assert settled["gpu0"] == {"uuid": runner.HOST_GPU_UUID}
    assert checks == {"recovery": 2, "gpu": 2}


def test_post_harness_wait_times_out_and_fails_closed_on_drift(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    clock = iter((0.0, 0.0, 1.0))
    monkeypatch.setattr(runner.time, "monotonic", lambda: next(clock))
    monkeypatch.setattr(runner.time, "sleep", lambda _seconds: None)
    monkeypatch.setattr(runner, "assert_no_mapped_recovery", lambda proc_root, lock_paths: None)
    monkeypatch.setattr(runner, "assert_lambda_gpus",
                        lambda *_args: (_ for _ in ()).throw(
                            runner.GuardError("authorized Lambda GPU0 is not idle")))
    with pytest.raises(runner.GuardError, match="did not settle within 1s"):
        runner.wait_for_post_harness_settle(
            proc_root=tmp_path, lock_paths=(), max_gpu0_used_mib=1024, max_gpu0_utilization=1,
            timeout_seconds=1.0, poll_seconds=0.5)

    monkeypatch.setattr(runner.time, "monotonic", lambda: 0.0)
    monkeypatch.setattr(runner, "assert_lambda_gpus",
                        lambda *_args: (_ for _ in ()).throw(
                            runner.GuardError("Lambda GPU UUID identity mismatch")))
    with pytest.raises(runner.GuardError, match="UUID identity mismatch"):
        runner.wait_for_post_harness_settle(
            proc_root=tmp_path, lock_paths=(), max_gpu0_used_mib=1024, max_gpu0_utilization=1,
            timeout_seconds=10.0, poll_seconds=0.5)


def test_probe_first_placements_bounded_execution_and_no_clobber(tmp_path: Path) -> None:
    command = runner.stage_command(tmp_path / "harness.py", "probe-load", "formatting",
                                   tmp_path / "plan.json", tmp_path / "out", 8, "native-1x80")
    assert command[-4:] == ["--placement", "native-1x80", "--gpu-uuid", runner.HOST_GPU_UUID]
    mapped = runner.stage_command(tmp_path / "harness.py", "execute", "formatting",
                                  tmp_path / "plan.json", tmp_path / "out", 1, "mapped-offload")
    assert "mapped-offload" in mapped
    with pytest.raises(runner.GuardError, match="between 1 and 32"):
        runner.stage_command(tmp_path / "h.py", "execute", "formatting", tmp_path / "p", tmp_path / "o", 33, "native-1x80")
    report = tmp_path / "report.json"
    runner.write_new(report, {"ok": True})
    with pytest.raises(runner.GuardError, match="clobber"):
        runner.write_new(report, {"ok": False})


def test_probe_authorization_binds_placement_receipt_and_protected_identity(tmp_path: Path) -> None:
    state = {"gpu0": {"uuid": runner.HOST_GPU_UUID, "name": "A100", "memory_total_mib": 81920},
             "protected_gpu1": {"uuid": runner.PROTECTED_GPU_UUID, "name": "A100", "memory_total_mib": 81920}}
    auth = runner.authorization(stage="formatting", ids=("a",), pins={"x": "y"}, harness_sha256="h",
                                quiesce_sha256="r", output_root=tmp_path, max_items=8,
                                placement="native-1x80", gpus=state)
    report = tmp_path / "probe.json"
    report.write_text(json.dumps({"format": runner.FORMAT, "mode": "probe-load", "outcome": "success",
                                  "authorization": auth}))
    runner.validate_probe(report, auth)
    drifted = dict(auth)
    drifted["placement"] = "mapped-offload"
    with pytest.raises(runner.GuardError, match="exact execution"):
        runner.validate_probe(report, drifted)


def test_stage_order_source_pins_and_resumable_output_root() -> None:
    runner.assert_stage("formatting", ())
    runner.assert_stage("thinking", ("formatting",))
    runner.assert_stage("math_map", ("formatting", "thinking"))
    with pytest.raises(runner.GuardError, match="requires exactly"):
        runner.assert_stage("math_map", ("formatting",))
    repo = Path(__file__).resolve().parents[2]
    assert runner.assert_source_immutable(repo)[runner.SCREEN_RELATIVE] == runner.SCREEN_SHA256
