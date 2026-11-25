from __future__ import annotations

import hashlib
import json
from argparse import Namespace
from pathlib import Path

import pytest

from campaigns.qwen38_flagship_hillclimb_20261122 import run_lambda_mrcr_mapped_retries as runner
from campaigns.qwen38_flagship_hillclimb_20261122.execute_tp2_blocked_plan import ExecutorError
from kvt.store.rowlog import shard_path

HERE = Path(__file__).parent
PLAN = HERE / "tp2-blocked-plan-20261123.json"
MANIFEST = HERE / "lambda_mrcr_mapped_retries_20261124.json"
EXPECTED = [
    "4needle_0-175|retry", "8needle_0-344|retry", "8needle_0-309|retry",
    "8needle_0-370|retry", "4needle_0-335|retry", "8needle_0-395|retry",
    "8needle_0-381|retry", "8needle_0-343|retry", "2needle_1-215|retry",
    "4needle_1-224|retry", "8needle_1-222|retry", "4needle_1-241|retry",
    "8needle_0-57|retry", "4needle_0-316|retry", "4needle_0-163|retry",
    "4needle_0-361|retry",
]


def _rowlog(path: Path, result_key: str, rids: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps({"header": {"result_key": result_key}})]
    lines += [json.dumps({"rid": rid, "id": rid.rsplit("|", 1)[0], "pass": "retry"}) for rid in rids]
    path.write_text("\n".join(lines) + "\n")


def test_shipped_manifest_pins_exact_16_rids_and_frozen_cells() -> None:
    manifest = json.loads(MANIFEST.read_text())
    plan = json.loads(PLAN.read_text())
    targets = runner.validate_manifest(manifest, plan)
    assert [target["cell_index"] for target in targets] == [4, 5, 6]
    assert [rid for target in targets for rid in target["rids"]] == EXPECTED
    assert manifest["plan_sha256"] == runner.sha256_file(PLAN)
    assert manifest["source_commit"] == "1c17bc756256b4707995511bd5de5d75ef018488"


@pytest.mark.parametrize("mutation", ["extra", "reorder", "wrong-key", "wrong-cell"])
def test_manifest_fails_closed_on_any_target_drift(mutation: str) -> None:
    manifest = json.loads(MANIFEST.read_text())
    plan = json.loads(PLAN.read_text())
    if mutation == "extra":
        manifest["targets"][0]["rids"].append("foreign|retry")
        manifest["total_rids"] += 1
    elif mutation == "reorder":
        manifest["targets"][0]["rids"][:2] = reversed(manifest["targets"][0]["rids"][:2])
    elif mutation == "wrong-key":
        manifest["targets"][1]["result_key"] = "bad"
    else:
        manifest["targets"][2]["cell_index"] = 7
    with pytest.raises(ExecutorError):
        runner.validate_manifest(manifest, plan)


def test_bounded_resume_requires_ordered_prefix(tmp_path: Path) -> None:
    result = tmp_path / "69043c6c6be037fd.jsonl"
    _rowlog(result, result.stem, EXPECTED[:2])
    targets = ({"cell_index": 4, "rids": EXPECTED[:4]},)
    assert runner.pending_batches(targets, {4: result}) == [(4, EXPECTED[2:4])]
    _rowlog(result, result.stem, [EXPECTED[1]])
    with pytest.raises(ExecutorError, match="non-prefix"):
        runner.pending_batches(targets, {4: result})


def test_rowlog_validation_requires_byte_prefix_and_exact_ordered_addition(tmp_path: Path) -> None:
    result = tmp_path / "69043c6c6be037fd.jsonl"
    _rowlog(result, result.stem, ["old|first"])
    before = runner.rowlog_prefix(result)
    _rowlog(shard_path(result, 0), result.stem, EXPECTED[:2])
    runner.require_exact_append(result, before, EXPECTED[:2])
    shard_path(result, 0).write_text(shard_path(result, 0).read_text().replace(EXPECTED[0], EXPECTED[1], 1))
    with pytest.raises(ExecutorError, match="prefix/addition|duplicate physical"):
        runner.require_exact_append(result, before, EXPECTED[:2])


def test_existing_rowlog_bytes_cannot_be_rewritten(tmp_path: Path) -> None:
    result = tmp_path / "69043c6c6be037fd.jsonl"
    _rowlog(result, result.stem, ["old|first"])
    before = runner.rowlog_prefix(result)
    result.write_bytes(result.read_bytes().replace(b"old|first", b"new|first"))
    with pytest.raises(ExecutorError, match="prefix changed"):
        runner.require_exact_append(result, before, [])


def test_slow_eager_decode_flag_is_pinned_in_authorization(tmp_path: Path) -> None:
    args = Namespace(
        expected_plan_sha256="p" * 64,
        expected_item_lock_sha256="i" * 64,
        expected_source_commit="s" * 40,
        kvt_root=tmp_path / "kvt",
        native_recovery_lock=tmp_path / "native.lock",
        mapped_recovery_lock=tmp_path / "mapped.lock",
        settle_timeout_seconds=4.0,
        settle_poll_seconds=0.5,
        placement="cpu-offload",
        cpu_offload_gpu_weight=2.0,
        allow_slow_eager_decode=True,
    )
    auth = runner.authorization("m" * 64, "q" * 64, args, 4, EXPECTED[:1], {"files": []})
    assert auth["allow_slow_eager_decode"] is True


def test_probe_authorization_is_exact_and_checksum_pinned(tmp_path: Path) -> None:
    auth = {"cell_index": 4, "rids": EXPECTED[:1], "allow_slow_eager_decode": True}
    report = tmp_path / "probe.json"
    report.write_text(json.dumps({"format": runner.REPORT_FORMAT, "action": "probe",
                                  "outcome": "success", "authorization": auth}) + "\n")
    digest = hashlib.sha256(report.read_bytes()).hexdigest()
    runner.load_probe(report, digest, auth)
    with pytest.raises(ExecutorError, match="does not authorize"):
        runner.load_probe(report, digest, {**auth, "rids": EXPECTED[:2]})
    with pytest.raises(ExecutorError, match="does not authorize"):
        runner.load_probe(report, digest, {**auth, "allow_slow_eager_decode": False})


def test_reports_are_no_clobber_and_lambda_identity_is_pinned(tmp_path: Path) -> None:
    report = tmp_path / "report.json"
    runner.write_new(report, {"ok": True})
    with pytest.raises(ExecutorError, match="clobber"):
        runner.write_new(report, {"ok": True})
    assert runner.guard.HOST_GPU_UUID == "GPU-34d98cf2-c687-0a14-3022-4043241b60d8"
    assert runner.guard.PROTECTED_GPU_UUID == "GPU-0dfc30c3-f99c-3d25-a57c-53c1e6290303"
    assert runner.guard.PROTECTED_GPU_PID == 20268


def test_guarded_action_rejects_recovery_race_before_command(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    calls: list[str] = []
    args = Namespace(
        native_recovery_lock=tmp_path / "native.lock",
        mapped_recovery_lock=tmp_path / "mapped.lock",
        max_gpu0_used_mib=1024,
        max_gpu0_utilization=1,
        settle_timeout_seconds=3.0,
        settle_poll_seconds=0.25,
    )

    def reject(_proc_root: Path, lock_paths: tuple[Path, Path]) -> None:
        assert lock_paths == (args.native_recovery_lock, args.mapped_recovery_lock)
        calls.append("recovery")
        raise runner.guard.GuardError("recovery lock exists")

    monkeypatch.setattr(runner.guard, "assert_no_mapped_recovery", reject)
    monkeypatch.setattr(runner.guard, "assert_lambda_gpus",
                        lambda *_args: calls.append("gpu"))
    monkeypatch.setattr(runner, "_run_checked",
                        lambda *_args, **_kwargs: calls.append("command"))
    with pytest.raises(runner.guard.GuardError, match="recovery lock"):
        runner.run_guarded_action(["python", "harness.py"], args, run=lambda *_a, **_k: None)
    assert calls == ["recovery"]


def test_guarded_action_settles_and_revalidates_exact_gpu_state(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    calls: list[object] = []
    args = Namespace(
        native_recovery_lock=tmp_path / "native.lock",
        mapped_recovery_lock=tmp_path / "mapped.lock",
        max_gpu0_used_mib=512,
        max_gpu0_utilization=0,
        settle_timeout_seconds=4.0,
        settle_poll_seconds=0.5,
    )
    settled = {
        "gpu0": {"uuid": runner.guard.HOST_GPU_UUID},
        "protected_gpu1": {"uuid": runner.guard.PROTECTED_GPU_UUID},
        "protected_process": {"pid": runner.guard.PROTECTED_GPU_PID},
    }
    monkeypatch.setattr(runner.guard, "assert_no_mapped_recovery",
                        lambda proc_root, lock_paths: calls.append(("recovery", proc_root, lock_paths)))
    monkeypatch.setattr(runner.guard, "assert_lambda_gpus",
                        lambda max_used, max_util: calls.append(("gpu", max_used, max_util)))
    monkeypatch.setattr(runner, "_run_checked",
                        lambda argv, run: calls.append(("command", argv)))

    def settle(**kwargs):
        calls.append(("settle", kwargs))
        return settled

    monkeypatch.setattr(runner.guard, "wait_for_post_harness_settle", settle)
    assert runner.run_guarded_action(["python", "harness.py"], args, run=object()) == settled
    assert [entry[0] for entry in calls] == ["recovery", "gpu", "command", "settle"]
    settle_kwargs = calls[-1][1]
    assert settle_kwargs["lock_paths"] == (args.native_recovery_lock, args.mapped_recovery_lock)
    assert settle_kwargs["timeout_seconds"] == 4.0
    assert settled["protected_process"]["pid"] == runner.guard.PROTECTED_GPU_PID


def test_probe_execute_require_explicit_recovery_locks_but_status_does_not(
        tmp_path: Path) -> None:
    common = ["--expected-manifest-sha256", "a" * 64, "--plan", str(PLAN),
              "--expected-plan-sha256", "b" * 64, "--item-lock", str(MANIFEST),
              "--expected-item-lock-sha256", "c" * 64, "--blocked-manifest", str(MANIFEST),
              "--expected-source-commit", "d" * 40, "--kvt-root", str(tmp_path),
              "--report", str(tmp_path / "r.json"), "--placement", "cpu-offload"]
    assert runner.parse_args(["status", *common]).native_recovery_lock is None
    with pytest.raises(SystemExit):
        runner.parse_args(["probe", *common, "--quiesce-receipt", str(MANIFEST),
                           "--quiesce-receipt-sha256", "e" * 64])
    parsed = runner.parse_args([
        "probe", *common, "--quiesce-receipt", str(MANIFEST),
        "--quiesce-receipt-sha256", "e" * 64,
        "--native-recovery-lock", str(tmp_path / "native.lock"),
        "--mapped-recovery-lock", str(tmp_path / "mapped.lock"),
    ])
    assert parsed.settle_timeout_seconds == runner.guard.DEFAULT_SETTLE_TIMEOUT_SECONDS


def test_probe_first_cli_and_local_only_source_contract(tmp_path: Path) -> None:
    common = ["--expected-manifest-sha256", "a" * 64, "--plan", str(PLAN),
              "--expected-plan-sha256", "b" * 64, "--item-lock", str(MANIFEST),
              "--expected-item-lock-sha256", "c" * 64, "--blocked-manifest", str(MANIFEST),
              "--expected-source-commit", "d" * 40, "--kvt-root", str(tmp_path),
              "--report", str(tmp_path / "r.json"), "--placement", "cpu-offload"]
    assert runner.parse_args(["status", *common]).allow_slow_eager_decode is False
    assert runner.parse_args([
        "status", *common, "--allow-slow-eager-decode",
    ]).allow_slow_eager_decode is True
    with pytest.raises(SystemExit):
        runner.parse_args(["status", *common[:-2], "--placement", "full-gpu",
                           "--allow-slow-eager-decode"])
    with pytest.raises(SystemExit):
        runner.parse_args(["probe", *common])
    with pytest.raises(SystemExit):
        runner.parse_args(["execute", *common, "--quiesce-receipt", str(MANIFEST),
                           "--quiesce-receipt-sha256", "e" * 64])
    source = Path(runner.__file__).read_text()
    assert "paramiko" not in source and "requests." not in source
    assert runner.FORBIDDEN_ARGV == {"ssh", "scp", "rsync", "curl", "wget"}


def test_local_only_subprocess_wrapper_forces_offline_and_rejects_transport(
        monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []

    def fake(argv, **kwargs):
        calls.append((argv, kwargs))
        return object()

    monkeypatch.setenv("KVT_ALLOW_FALLBACK", "parent-must-not-leak")
    local = runner.local_only_runner(fake)
    local(["git", "status"], text=True)
    env = calls[0][1]["env"]
    assert env["KVT_NETWORK_FORBIDDEN"] == env["HF_HUB_OFFLINE"] == env["TRANSFORMERS_OFFLINE"] == "1"
    assert "KVT_ALLOW_FALLBACK" not in env

    authorized = runner.local_only_runner(fake, allow_slow_eager_decode=True)
    authorized(["git", "status"], env={"KVT_ALLOW_FALLBACK": "caller-cannot-override"})
    assert calls[1][1]["env"]["KVT_ALLOW_FALLBACK"] == "1"
    with pytest.raises(ExecutorError, match="local-only"):
        local(["ssh", "lambda", "true"])


def test_full_gpu_placement_maps_source_and_receiver_exactly_to_cuda0(tmp_path: Path) -> None:
    plan = json.loads(PLAN.read_text())
    argv = runner.mapped_placement_argv(
        plan["cells"][4], item_lock=MANIFEST, kvt_root=tmp_path,
        placement="full-gpu", cpu_offload_gpu_weight=None,
    )
    assert argv[argv.index("--gpus"):argv.index("--gpus") + 2] == ["--gpus", "1x80"]
    assert argv[argv.index("--receiver-devices"):argv.index("--receiver-devices") + 2] == [
        "--receiver-devices", "cuda:0",
    ]
    assert argv[argv.index("--mapped-source-device"):argv.index("--mapped-source-device") + 2] == [
        "--mapped-source-device", "cuda:0",
    ]
    assert "--receiver-cpu-offload" not in argv
    assert "--cpu-offload-gpu-weight" not in argv


def test_cpu_offload_placement_preserves_weighted_mode(tmp_path: Path) -> None:
    plan = json.loads(PLAN.read_text())
    argv = runner.mapped_placement_argv(
        plan["cells"][4], item_lock=MANIFEST, kvt_root=tmp_path,
        placement="cpu-offload", cpu_offload_gpu_weight=2.0,
    )
    assert "--receiver-cpu-offload" in argv
    assert argv[argv.index("--mapped-source-device"):argv.index("--mapped-source-device") + 2] == [
        "--mapped-source-device", "cuda:0",
    ]
    assert argv[argv.index("--cpu-offload-gpu-weight"):argv.index("--cpu-offload-gpu-weight") + 2] == [
        "--cpu-offload-gpu-weight", "2.0",
    ]
    assert "--receiver-devices" not in argv


def test_placement_rejects_mixed_and_unknown_modes(tmp_path: Path) -> None:
    plan = json.loads(PLAN.read_text())
    with pytest.raises(ExecutorError, match="valid only"):
        runner.mapped_placement_argv(
            plan["cells"][4], item_lock=MANIFEST, kvt_root=tmp_path,
            placement="full-gpu", cpu_offload_gpu_weight=2.0,
        )
    with pytest.raises(ExecutorError, match="unsupported mapped placement"):
        runner.mapped_placement_argv(
            plan["cells"][4], item_lock=MANIFEST, kvt_root=tmp_path,
            placement="mystery", cpu_offload_gpu_weight=None,
        )

    common = ["status", "--expected-manifest-sha256", "a" * 64, "--plan", str(PLAN),
              "--expected-plan-sha256", "b" * 64, "--item-lock", str(MANIFEST),
              "--expected-item-lock-sha256", "c" * 64, "--blocked-manifest", str(MANIFEST),
              "--expected-source-commit", "d" * 40, "--kvt-root", str(tmp_path),
              "--report", str(tmp_path / "r.json")]
    with pytest.raises(SystemExit):
        runner.parse_args([*common, "--placement", "mystery"])
    with pytest.raises(SystemExit):
        runner.parse_args([*common, "--placement", "full-gpu",
                           "--cpu-offload-gpu-weight", "2.0"])
