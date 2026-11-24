from __future__ import annotations

import json
from pathlib import Path

import pytest

from campaigns.qwen38_flagship_hillclimb_20261122 import run_h200_math500_promotion_screen as runner


def _cmdline(root: Path, pid: int, argv: tuple[str, ...]) -> None:
    path = root / str(pid)
    path.mkdir(parents=True)
    (path / "cmdline").write_bytes(b"\0".join(part.encode() for part in argv) + b"\0")


def test_shipped_screen_and_model_contract_are_exact() -> None:
    repo = Path(__file__).resolve().parents[2]
    plan, ids = runner.load_screen(repo)
    assert len(ids) == len(set(ids)) == 32
    assert tuple(stage["name"] for stage in plan["stages"]) == runner.STAGE_ORDER
    assert runner.MODEL_SPECS["receiver"]["revision"] == "1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0"
    assert runner.MODEL_SPECS["math_map"] == "task_math500_t1024"


def test_stage_order_is_strict_and_one_stage_at_a_time() -> None:
    runner.assert_stage("formatting", ())
    runner.assert_stage("thinking", ("formatting",))
    runner.assert_stage("math_map", ("formatting", "thinking"))
    with pytest.raises(runner.GuardError, match="requires exactly"):
        runner.assert_stage("math_map", ("formatting",))


def test_h200_uuid_capacity_idle_and_compute_process_guards(monkeypatch: pytest.MonkeyPatch) -> None:
    replies = iter(("GPU-pinned, NVIDIA H200 NVL, 143771, 10, 0", ""))
    monkeypatch.setattr(runner, "run_text", lambda *args, **kwargs: next(replies))
    assert runner.assert_gpu("GPU-pinned", 100, 1)["memory_total_mib"] == 143771
    replies = iter(("GPU-wrong, NVIDIA H200 NVL, 143771, 10, 0", ""))
    monkeypatch.setattr(runner, "run_text", lambda *args, **kwargs: next(replies))
    with pytest.raises(runner.GuardError, match="identity/capacity"):
        runner.assert_gpu("GPU-pinned", 100, 1)


def test_protected_jupyter_and_provider_recovery_process_policy(tmp_path: Path) -> None:
    protected_argv = runner.PROTECTED_JUPYTER_PREFIX + ("--ServerApp.token=",)
    declaration = tmp_path / "protected.json"
    declaration.write_text(json.dumps({"pid": 41, "argv": list(protected_argv)}))
    protected = runner.load_protected(declaration)
    proc = tmp_path / "proc"
    _cmdline(proc, 41, protected_argv)
    assert runner.assert_process_policy(protected, proc)["pid"] == 41
    _cmdline(proc, 42, ("python", "execute_mapped_offload_plan.py", "--execute"))
    with pytest.raises(runner.GuardError, match="mapped provider recovery process"):
        runner.assert_process_policy(protected, proc)


def test_native_or_mapped_recovery_lock_refuses_even_stale_file(tmp_path: Path) -> None:
    native, mapped = tmp_path / "native.lock", tmp_path / "mapped.lock"
    runner.assert_recovery_locks_absent((native, mapped))
    native.touch()
    with pytest.raises(runner.GuardError, match="recovery lock"):
        runner.assert_recovery_locks_absent((native, mapped))


def test_bounded_stage_command_and_no_clobber_report(tmp_path: Path) -> None:
    command = runner.stage_command(tmp_path / "harness.py", "execute", "formatting", tmp_path / "plan.json", tmp_path / "out", 8)
    assert command[-2:] == ["--max-items", "8"]
    with pytest.raises(runner.GuardError, match="between 1 and 32"):
        runner.stage_command(tmp_path / "harness.py", "execute", "formatting", tmp_path / "plan.json", tmp_path / "out", 33)
    report = tmp_path / "report.json"
    runner.write_new(report, {"ok": True})
    with pytest.raises(runner.GuardError, match="clobber"):
        runner.write_new(report, {"ok": False})


def test_probe_authorization_binds_exact_stage_inputs(tmp_path: Path) -> None:
    gpu = {"uuid": "GPU-pinned", "name": "NVIDIA H200 NVL", "memory_total_mib": 143771,
           "memory_used_mib": 10, "utilization_pct": 0}
    authorization = runner.probe_authorization(
        stage="formatting", ids=("a", "b"), pins={"plan": "abc"},
        harness_sha256="def", output_root=tmp_path / "out", max_items=8, gpu=gpu,
    )
    report = tmp_path / "probe.json"
    report.write_text(json.dumps({
        "format": "qwen38-math500-h200-run-report-v1", "mode": "probe-load",
        "outcome": "success", "probe_authorization": authorization,
    }))
    runner.validate_probe_report(report, authorization)
    drifted = dict(authorization)
    drifted["max_items"] = 9
    with pytest.raises(runner.GuardError, match="exact immutable"):
        runner.validate_probe_report(report, drifted)


def test_invalid_probe_report_fails_closed(tmp_path: Path) -> None:
    report = tmp_path / "probe.json"
    report.write_text("not-json")
    with pytest.raises(runner.GuardError, match="invalid probe report"):
        runner.validate_probe_report(report, {})


def test_source_pins_reject_mutation_without_contacting_remotes(tmp_path: Path) -> None:
    repo = Path(__file__).resolve().parents[2]
    pins = runner.assert_source_immutable(repo)
    assert pins[runner.SCREEN_RELATIVE] == runner.SCREEN_SHA256
    assert "configs/models/qwen3.8-27b.toml" in pins
