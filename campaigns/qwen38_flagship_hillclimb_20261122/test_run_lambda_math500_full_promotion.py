from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import pytest

from campaigns.qwen38_flagship_hillclimb_20261122 import math500_full_promotion as full
from campaigns.qwen38_flagship_hillclimb_20261122 import math500_stage_harness as screen
from campaigns.qwen38_flagship_hillclimb_20261122 import run_lambda_math500_full_promotion as runner

REPO = Path(__file__).resolve().parents[2]
PLAN = REPO / runner.lambda_screen.SCREEN_RELATIVE


def evidence(candidate_name: str) -> dict:
    candidate = full.CANDIDATES[candidate_name]
    plan = json.loads(PLAN.read_text())
    ids = [row["id"] for row in plan["items"]]
    return {
        "format": screen.FORMAT,
        "outcome": "success",
        "stage": candidate.stage,
        "population_n": 32,
        "ids": ids,
        "ids_sha256": full.stable_sha(ids),
        "source_commit": screen.SOURCE_COMMIT,
        "arms": [{
            "name": candidate.evidence_arm,
            "eval_id": candidate.arm.eval_id,
            "arm": candidate.arm.arm,
            "score": {"scorer": "math500@v1", "rows": 32, "correct": 30,
                      "accuracy": 0.9375, "score_path": "/screen/score.jsonl",
                      "score_sha256": "a" * 64},
        }],
    }


def write_json(path: Path, value: object) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True) + "\n")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_rowlog(path: Path, result_key: str, ids: list[str] | None = None,
                 retry_ids: list[str] | None = None, duplicate_rid: str | None = None) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    ids = ids or [str(index) for index in range(500)]
    retry_ids = retry_ids or []
    values = [{"header": {"result_key": result_key, "shard": None, "n_shards": 1}}]
    values.extend({"rid": f"{item_id}|first", "id": item_id, "pass": "first"} for item_id in ids)
    values.extend({"rid": f"{item_id}|retry", "id": item_id, "pass": "retry"} for item_id in retry_ids)
    if duplicate_rid is not None:
        item_id, pass_name = duplicate_rid.rsplit("|", 1)
        values.append({"rid": duplicate_rid, "id": item_id, "pass": pass_name})
    path.write_text("".join(json.dumps(value) + "\n" for value in values))
    return hashlib.sha256(path.read_bytes()).hexdigest()


def locked_ids() -> tuple[str, ...]:
    return tuple(str(index) for index in range(500))


def gpu_state() -> dict:
    return {
        "gpu0": {"uuid": runner.lambda_screen.HOST_GPU_UUID, "name": "A100",
                 "memory_total_mib": 81920},
        "protected_gpu1": {"uuid": runner.lambda_screen.PROTECTED_GPU_UUID, "name": "A100",
                           "memory_total_mib": 81920},
    }


def test_lambda_identity_and_bounds_match_screen_guard() -> None:
    assert runner.lambda_screen.HOST_GPU_UUID == "GPU-34d98cf2-c687-0a14-3022-4043241b60d8"
    assert (runner.lambda_screen.PROTECTED_GPU_UUID, runner.lambda_screen.PROTECTED_GPU_PID) == (
        "GPU-0dfc30c3-f99c-3d25-a57c-53c1e6290303", 20268)
    runner.validate_bounds(1, 1)
    runner.validate_bounds(32, 500)
    with pytest.raises(runner.GuardError, match="max-chunks"):
        runner.validate_bounds(33, 32)
    with pytest.raises(runner.GuardError, match="chunk-max-items"):
        runner.validate_bounds(1, 501)


def test_post_harness_wait_rechecks_recovery_guards_until_gpu0_settles(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    checks = {"recovery": 0, "gpu": 0}
    clock = iter((0.0, 0.0, 0.5))
    monkeypatch.setattr(runner.lambda_screen.time, "monotonic", lambda: next(clock))
    monkeypatch.setattr(runner.lambda_screen.time, "sleep", lambda _seconds: None)
    monkeypatch.setattr(
        runner.lambda_screen, "assert_no_mapped_recovery",
        lambda proc_root, lock_paths: checks.__setitem__("recovery", checks["recovery"] + 1))

    def gpu_check(max_used: int, max_utilization: int) -> dict[str, object]:
        checks["gpu"] += 1
        if checks["gpu"] == 1:
            raise runner.GuardError("authorized Lambda GPU0 has active compute processes")
        return gpu_state()

    monkeypatch.setattr(runner.lambda_screen, "assert_lambda_gpus", gpu_check)
    settled = runner.wait_for_post_harness_settle(
        proc_root=tmp_path, lock_paths=(tmp_path / "native.lock", tmp_path / "mapped.lock"),
        max_gpu0_used_mib=1024, max_gpu0_utilization=1,
        timeout_seconds=2.0, poll_seconds=0.5)
    assert settled == gpu_state()
    assert checks == {"recovery": 2, "gpu": 2}


def test_post_harness_wait_is_bounded_and_fails_closed_on_identity_drift(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    clock = iter((0.0, 0.0, 1.0))
    monkeypatch.setattr(runner.lambda_screen.time, "monotonic", lambda: next(clock))
    monkeypatch.setattr(runner.lambda_screen.time, "sleep", lambda _seconds: None)
    monkeypatch.setattr(runner.lambda_screen, "assert_no_mapped_recovery", lambda *_args: None)
    monkeypatch.setattr(
        runner.lambda_screen, "assert_lambda_gpus",
        lambda *_args: (_ for _ in ()).throw(
            runner.GuardError("authorized Lambda GPU0 is not idle")))
    with pytest.raises(runner.GuardError, match="did not settle within 1s"):
        runner.wait_for_post_harness_settle(
            proc_root=tmp_path, lock_paths=(), max_gpu0_used_mib=1024, max_gpu0_utilization=1,
            timeout_seconds=1.0, poll_seconds=0.5)

    monkeypatch.setattr(runner.lambda_screen.time, "monotonic", lambda: 0.0)
    monkeypatch.setattr(
        runner.lambda_screen, "assert_lambda_gpus",
        lambda *_args: (_ for _ in ()).throw(
            runner.GuardError("Lambda GPU UUID identity mismatch")))
    with pytest.raises(runner.GuardError, match="UUID identity mismatch"):
        runner.wait_for_post_harness_settle(
            proc_root=tmp_path, lock_paths=(), max_gpu0_used_mib=1024, max_gpu0_utilization=1,
            timeout_seconds=10.0, poll_seconds=0.5)


def test_control_immutably_copies_evidence_and_builds_repo_local_selection(tmp_path: Path) -> None:
    source = tmp_path / "successful-screen.json"
    digest = write_json(source, evidence("math-map"))
    control_root = REPO / "campaigns/qwen38_flagship_hillclimb_20261122" / f".test-full-{tmp_path.name}"
    try:
        control = runner.prepare_control(REPO, control_root, "math-map", source.resolve(), digest)
        copied = Path(control["screen_evidence_path"])
        selection_path = Path(control["selection_path"])
        selection = json.loads(selection_path.read_text())
        assert copied.read_bytes() == source.read_bytes()
        assert selection["candidates"] == ["math-map"]
        assert selection["selected_candidate"] == "math-map"
        assert selection["screen_evidence"]["path"] == str(copied.relative_to(REPO))
        assert full.validate_selection(selection_path, control["selection_sha256"], REPO)[0].name == "math-map"
        assert runner.prepare_control(REPO, control_root, "math-map", source.resolve(), digest) == control
        copied.chmod(0o644)
        copied.write_text("changed\n")
        with pytest.raises(runner.GuardError, match="clobber"):
            runner.prepare_control(REPO, control_root, "math-map", source.resolve(), digest)
    finally:
        shutil.rmtree(control_root, ignore_errors=True)


def test_control_rejects_relative_evidence_and_outside_control_root(tmp_path: Path) -> None:
    source = tmp_path / "screen.json"
    digest = write_json(source, evidence("native"))
    with pytest.raises(runner.GuardError, match="absolute"):
        runner.prepare_control(REPO, REPO / ".control", "native", Path("relative.json"), digest)
    with pytest.raises(runner.GuardError, match="inside the repository"):
        runner.prepare_control(REPO, tmp_path / "control", "native", source.resolve(), digest)


def test_authorization_and_probe_validation_bind_exact_resume_identity(tmp_path: Path) -> None:
    selection = tmp_path / "selection.json"
    write_json(selection, {"selected_candidate": "native"})
    control = {"selection_path": str(selection), "selection_sha256": "1" * 64,
               "screen_evidence_sha256": "2" * 64, "plan_sha256": "3" * 64}
    auth = runner.full_identity(REPO, REPO / "full.py", "4" * 64, control,
                                {"pinned": "6" * 64}, tmp_path / "out", "native-1x80",
                                1, 32, "5" * 64, gpu_state())
    assert auth["kvt_hot"] == str((tmp_path / "out" / "kvt").resolve())
    assert auth["kvt_root"] == auth["kvt_hot"]
    report = tmp_path / "probe.json"
    write_json(report, {"format": runner.FORMAT, "mode": "probe-load", "outcome": "success",
                        "authorization": auth, "rowlog_unchanged": True})
    runner.validate_probe(report, auth)
    drifted = dict(auth)
    drifted["max_chunks"] = 2
    with pytest.raises(runner.GuardError, match="exact full-500"):
        runner.validate_probe(report, drifted)


def test_probe_command_forces_isolated_hot_and_preserves_durable(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    candidate = full.CANDIDATES["thinking"]
    output_root = tmp_path / "out"
    inherited_hot = tmp_path / "screen-kvt"
    durable = tmp_path / "durable"
    observed: dict[str, str] = {}
    monkeypatch.setenv("KVT_HOT", str(inherited_hot))
    monkeypatch.setenv("KVT_ROOT", str(inherited_hot))
    monkeypatch.setenv("KVT_DURABLE", str(durable))
    monkeypatch.setattr(full, "validate_selection", lambda *args: (candidate, tmp_path / "evidence", {}))
    monkeypatch.setattr(full, "full_lock", lambda *args: tmp_path / "full-lock.json")
    monkeypatch.setattr(screen, "recovery_argv", lambda repo, lock, arm, count, placement:
                        ["recover", arm.eval_key, str(count), placement])

    def recovery_plan(_argv: list[str], _repo: Path, env: dict[str, str]) -> dict:
        observed.update(env)
        return {"format": "kvt-exact-id-continuation-plan-v1", "locked": 500,
                "chunks": [{"ids": ["a"]}],
                "result": str(output_root / "kvt" / "evals" / "result.jsonl")}

    monkeypatch.setattr(full, "recovery_plan", recovery_plan)
    command, result, planned = runner.probe_command(
        REPO, output_root, {"selection_path": str(tmp_path / "selection.json"),
                            "selection_sha256": "a" * 64}, "mapped-offload", 17)
    isolated = str((output_root / "kvt").resolve())
    assert observed["KVT_HOT"] == isolated
    assert observed["KVT_ROOT"] == isolated
    assert observed["KVT_DURABLE"] == str(durable)
    assert command == ["recover", candidate.arm.eval_key, "17", "mapped-offload",
                       "--probe-load", "--chunk", "0"]
    assert result == (output_root / "kvt" / "evals" / "result.jsonl").resolve()
    assert planned["locked"] == 500


def test_probe_command_rejects_out_of_root_result_plan(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    candidate = full.CANDIDATES["thinking"]
    output_root = tmp_path / "out"
    monkeypatch.setattr(full, "validate_selection", lambda *args: (candidate, tmp_path / "evidence", {}))
    monkeypatch.setattr(full, "full_lock", lambda *args: tmp_path / "full-lock.json")
    monkeypatch.setattr(screen, "recovery_argv", lambda *_args: ["recover"])
    monkeypatch.setattr(full, "recovery_plan", lambda *_args: {
        "chunks": [{"ids": ["a"]}], "result": str(tmp_path / "screen-kvt" / "result.jsonl")})
    with pytest.raises(runner.GuardError, match="contained in output_root/kvt"):
        runner.probe_command(
            REPO, output_root, {"selection_path": str(tmp_path / "selection.json"),
                                "selection_sha256": "a" * 64}, "mapped-offload", 17)


def test_probe_report_requires_proof_that_rowlog_was_not_appended(tmp_path: Path) -> None:
    auth = {"candidate": "native"}
    report = tmp_path / "probe.json"
    write_json(report, {"format": runner.FORMAT, "mode": "probe-load", "outcome": "success",
                        "authorization": auth, "rowlog_unchanged": False})
    with pytest.raises(runner.GuardError, match="exact full-500"):
        runner.validate_probe(report, auth)


def test_execute_command_is_bounded_and_uses_generated_selection(tmp_path: Path) -> None:
    command = runner.execute_command(
        tmp_path / "math500_full_promotion.py",
        {"selection_path": str(tmp_path / "control" / "selection.json"),
         "selection_sha256": "a" * 64, "plan_path": str(PLAN)},
        tmp_path / "output", 3, 41, "native-1x80")
    assert command[-6:] == ["--max-chunks", "3", "--chunk-max-items", "41",
                            "--placement", "native-1x80"]
    assert "--selection-sha256" in command


def test_completed_recovery_requires_zero_chunks_and_exact_pinned_physical_rowlog(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    candidate = full.CANDIDATES["native"]
    output_root = tmp_path / "out"
    canonical = output_root / "kvt" / "evals" / "result.jsonl"
    digest = write_rowlog(canonical, "result-key", retry_ids=list(locked_ids()[:68]))
    observed: dict[str, str] = {}
    monkeypatch.setattr(full, "validate_selection", lambda *args: (candidate, tmp_path / "evidence", {}))
    monkeypatch.setattr(full, "full_lock", lambda *args: tmp_path / "full-lock.json")
    monkeypatch.setattr(runner, "completed_locked_ids", lambda *_args: locked_ids())
    monkeypatch.setattr(screen, "recovery_argv", lambda *_args: ["recover"])

    def recovery_plan(_argv: list[str], _repo: Path, env: dict[str, str]) -> dict:
        observed.update(env)
        return {"format": "kvt-exact-id-continuation-plan-v1", "locked": 500,
                "chunks": [], "result": str(canonical), "result_key": "result-key"}

    monkeypatch.setattr(full, "recovery_plan", recovery_plan)
    proof = runner.completed_recovery(
        REPO, output_root, {"selection_path": str(tmp_path / "selection.json"),
                            "selection_sha256": "a" * 64},
        "native-1x80", 32, canonical.resolve(), digest)
    assert proof["physical_result_path"] == str(canonical.resolve())
    assert proof["physical_result_rows"] == 568
    assert proof["effective_locked_ids"] == 500
    assert observed["CUDA_VISIBLE_DEVICES"] == ""

    monkeypatch.setattr(full, "recovery_plan", lambda *_args: {
        "chunks": [{"ids": ["pending"]}], "result": str(canonical),
        "result_key": "result-key"})
    with pytest.raises(runner.GuardError, match="zero pending chunks"):
        runner.completed_recovery(
            REPO, output_root, {"selection_path": str(tmp_path / "selection.json"),
                                "selection_sha256": "a" * 64},
            "native-1x80", 32, canonical.resolve(), digest)


def test_completed_recovery_rejects_pin_path_row_count_and_physical_ambiguity(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    candidate = full.CANDIDATES["math-map"]
    output_root = tmp_path / "out"
    canonical = output_root / "kvt" / "evals" / "result.jsonl"
    digest = write_rowlog(canonical, "result-key", ids=list(locked_ids()[:499]))
    monkeypatch.setattr(full, "validate_selection", lambda *args: (candidate, tmp_path / "evidence", {}))
    monkeypatch.setattr(full, "full_lock", lambda *args: tmp_path / "full-lock.json")
    monkeypatch.setattr(runner, "completed_locked_ids", lambda *_args: locked_ids())
    monkeypatch.setattr(screen, "recovery_argv", lambda *_args: ["recover"])
    monkeypatch.setattr(full, "recovery_plan", lambda *_args: {
        "chunks": [], "result": str(canonical), "result_key": "result-key"})
    control = {"selection_path": str(tmp_path / "selection.json"),
               "selection_sha256": "a" * 64}

    with pytest.raises(runner.GuardError, match="at least 500"):
        runner.completed_recovery(
            REPO, output_root, control, "mapped-offload", 32, canonical.resolve(), digest)

    digest = write_rowlog(canonical, "result-key")
    with pytest.raises(runner.GuardError, match="SHA256-mismatched"):
        runner.completed_recovery(
            REPO, output_root, control, "mapped-offload", 32, canonical.resolve(), "b" * 64)
    with pytest.raises(runner.GuardError, match="does not match"):
        runner.completed_recovery(
            REPO, output_root, control, "mapped-offload", 32,
            (canonical.parent / "other.jsonl").resolve(), digest)

    write_rowlog(canonical.with_name("result.shard0.jsonl"), "result-key")
    with pytest.raises(runner.GuardError, match="ambiguous"):
        runner.completed_recovery(
            REPO, output_root, control, "mapped-offload", 32, canonical.resolve(), digest)


@pytest.mark.parametrize(
    ("ids", "retry_ids", "duplicate_rid", "message"),
    [
        ([*locked_ids()[:-1], "foreign"], [], None, "foreign result RID"),
        (list(locked_ids()[:-1]), ["0"], None, "missing locked result IDs"),
        (list(locked_ids()), [], "0|first", "duplicate effective result RIDs"),
    ],
)
def test_completed_recovery_rejects_foreign_missing_and_duplicate_effective_rids(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ids: list[str], retry_ids: list[str],
        duplicate_rid: str | None, message: str) -> None:
    candidate = full.CANDIDATES["native"]
    output_root = tmp_path / "out"
    canonical = output_root / "kvt" / "evals" / "result.jsonl"
    digest = write_rowlog(canonical, "result-key", ids=ids, retry_ids=retry_ids,
                          duplicate_rid=duplicate_rid)
    monkeypatch.setattr(full, "validate_selection", lambda *args: (candidate, tmp_path / "evidence", {}))
    monkeypatch.setattr(full, "full_lock", lambda *args: tmp_path / "full-lock.json")
    monkeypatch.setattr(runner, "completed_locked_ids", lambda *_args: locked_ids())
    monkeypatch.setattr(screen, "recovery_argv", lambda *_args: ["recover"])
    monkeypatch.setattr(full, "recovery_plan", lambda *_args: {
        "chunks": [], "result": str(canonical), "result_key": "result-key"})

    with pytest.raises(runner.GuardError, match=message):
        runner.completed_recovery(
            REPO, output_root,
            {"selection_path": str(tmp_path / "selection.json"), "selection_sha256": "a" * 64},
            "native-1x80", 32, canonical.resolve(), digest)


def test_finalize_arguments_do_not_require_probe_authorization(tmp_path: Path) -> None:
    parsed = runner.parse_args([
        "finalize", "--candidate", "native", "--screen-evidence", str(tmp_path / "screen.json"),
        "--screen-evidence-sha256", "a" * 64, "--quiesce-receipt", str(tmp_path / "quiet.json"),
        "--quiesce-receipt-sha256", "b" * 64, "--native-recovery-lock", str(tmp_path / "n.lock"),
        "--mapped-recovery-lock", str(tmp_path / "m.lock"), "--full-runner", str(tmp_path / "full.py"),
        "--full-runner-sha256", "c" * 64, "--output-root", str(tmp_path / "out"),
        "--placement", "native-1x80", "--completed-result", str(tmp_path / "result.jsonl"),
        "--completed-result-sha256", "d" * 64, "--report", str(tmp_path / "report.json")])
    assert parsed.mode == "finalize"
    assert parsed.probe_report is None
