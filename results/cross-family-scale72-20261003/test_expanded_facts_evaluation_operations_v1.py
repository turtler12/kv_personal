from __future__ import annotations

import base64
import fcntl
import hashlib
import inspect
import json
from pathlib import Path
import subprocess
from types import SimpleNamespace
from typing import Any

import pytest

import deploy_expanded_facts_evaluation_v1 as deploy
import inspect_expanded_facts_evaluation_v1 as inspector
import retrieve_record_order_training_v1 as transfer
import supervise_expanded_facts_evaluation_v1 as supervisor


def write(root: Path, relative: str, value: Any) -> Path:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True) + "\n")
    return path


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pin_inspector(monkeypatch: pytest.MonkeyPatch, root: Path) -> None:
    manifest = write(root, f"{inspector.EVAL_SOURCE}/deployment-manifest.json", {})
    config = write(root, f"{inspector.TRAIN_CANDIDATE}/config.json", {})
    train_done = write(root, f"{inspector.TRAIN_CANDIDATE}/train/DONE.json", {})
    monkeypatch.setattr(inspector, "EVAL_SOURCE_SHA256", sha(manifest))
    monkeypatch.setattr(inspector, "TRAIN_CONFIG_SHA256", sha(config))
    monkeypatch.setattr(inspector, "TRAIN_DONE_SHA256", sha(train_done))
    monkeypatch.setattr(inspector, "TRAIN_CHECKPOINT_SHA256", {
        f"step-{step:05d}.pt": f"{step:064x}" for step in (0, 128, 256, 384, 512)})


def completed_fixture(root: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    verdict = "REJECTED.json"
    stage = f"{inspector.EVALUATION}/development"
    for relative in inspector.evaluation_files(verdict):
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        if relative.endswith(".jsonl"):
            count = 3840 if relative.endswith("paired-rows.jsonl") else 512
            path.write_text("{}\n" * count)
        else:
            write(root, relative, {})
    pin_inspector(monkeypatch, root)
    done = {
        "accepted": False, "exit_code": 2, "raw_rows": 3840, "verdict": verdict,
        "acceptance_gates_nonempty": True,
        **{field: transfer.file_hash(root, name) for field, name in {
            "selection_sha256": f"{stage}/selection.json",
            "paired_rows_sha256": f"{stage}/paired-rows.jsonl",
            "paired_summary_sha256": f"{stage}/paired-summary.json",
            "verdict_sha256": f"{stage}/{verdict}",
        }.items()},
    }
    write(root, f"{stage}/DONE.json", done)
    exit_record = {"stage": "development", "exit_code": 2,
                   "done_sha256": transfer.file_hash(root, f"{stage}/DONE.json")}
    write(root, f"{inspector.EVALUATION}-development-exit.json", exit_record)
    write(root, f"{inspector.EVALUATION}-development-supervisor.json", {
        "campaign": inspector.EVALUATION, "phase": "development", "final_data_used": False,
        "source_version": inspector.EVAL_SOURCE, "training_campaign": inspector.TRAIN_CANDIDATE,
        "training_source_manifest_sha256": inspector.TRAIN_SOURCE_SHA256,
        "evaluation_source_manifest_sha256": inspector.EVAL_SOURCE_SHA256,
        "status": "development_rejected", "completed": [exit_record],
        "verified_training": {"candidate": inspector.TRAIN_CANDIDATE,
                              "config_sha256": inspector.TRAIN_CONFIG_SHA256,
                              "train_done_sha256": inspector.TRAIN_DONE_SHA256,
                              "checkpoint_sha256": inspector.TRAIN_CHECKPOINT_SHA256},
    })
    return inspector.collect_evaluation(root)


def test_all_operations_fail_closed_with_unresolved_pins(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(RuntimeError, match="unresolved"):
        deploy.build_bundle("deploy")
    with pytest.raises(RuntimeError, match="unresolved"):
        inspector.require_pins()
    with pytest.raises(RuntimeError, match="unresolved"):
        supervisor.require_pins()
    called = False

    def remote(_: str) -> dict[str, Any]:
        nonlocal called
        called = True
        return {}

    monkeypatch.setattr(transfer, "run_remote", remote)
    with pytest.raises(RuntimeError, match="unresolved"):
        inspector.main()
    assert called is False


@pytest.mark.parametrize("phase", ["final", "gpu", "train", "audit"])
def test_deployer_exposes_no_final_or_training_phase(phase: str) -> None:
    with pytest.raises(RuntimeError, match="unresolved"):
        deploy.build_bundle(phase)


def test_fixed_inventory_cadence_and_allowlist() -> None:
    assert set(deploy.SOURCE_HASHES) == {
        "evaluate_expanded_facts_v1.py", "supervise_expanded_facts_evaluation_v1.py"}
    assert set(supervisor.TRAINING_CHECKPOINT_SHA256) == {
        f"step-{step:05d}.pt" for step in (0, 128, 256, 384, 512)}
    files = inspector.evaluation_files("REJECTED.json")
    assert len(files) == 20
    assert not any("/final" in name or name.endswith("paired-cases.json") for name in files)
    for step in (0, 128, 256, 384, 512):
        assert f"{inspector.EVALUATION}/development/selection-step-{step:05d}.jsonl" in files


def test_safe_incomplete_summary_never_returns_private_values(tmp_path: Path,
                                                               monkeypatch: pytest.MonkeyPatch) -> None:
    pin_inspector(monkeypatch, tmp_path)
    receipt = {"status": "failed", "stage": "development", "pid": 12,
               "error": "private exception", "traceback": "private stack",
               "case_id": "private-id", "input_ids": [1, 2]}
    write(tmp_path, f"{inspector.EVALUATION}-development-supervisor.json", receipt)
    log = tmp_path / f"{inspector.EVALUATION}-development-supervisor.log"
    log.write_text("private exception private-id\n")
    result = inspector.collect_evaluation(tmp_path)
    assert result["complete"] is False
    assert result["supervisor"]["has_error"] is True
    assert result["logs"][log.name] == {"bytes": log.stat().st_size, "sha256": sha(log)}
    serialized = json.dumps(result)
    for private in ("private exception", "private stack", "private-id", "input_ids"):
        assert private not in serialized


def test_completed_inspector_collects_exact_20_and_authorized_rows(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    result = completed_fixture(tmp_path, monkeypatch)
    assert result["complete"] is True and result["verdict"] == "REJECTED.json"
    assert set(result["files"]) == inspector.evaluation_files("REJECTED.json")
    paired = result["files"][f"{inspector.EVALUATION}/development/paired-rows.jsonl"]
    assert len(base64.b64decode(paired["base64"]).splitlines()) == 3840


@pytest.mark.parametrize("conflict", [
    "expanded-facts-evaluation-v1/final/DONE.json",
    "expanded-facts-evaluation-v1-final-supervisor.json",
    "expanded-facts-evaluation-v1-development-FAILED.json",
])
def test_inspector_refuses_final_or_failure_conflicts(
        conflict: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pin_inspector(monkeypatch, tmp_path)
    write(tmp_path, conflict, {})
    with pytest.raises(ValueError, match="conflicting"):
        inspector.collect_evaluation(tmp_path)


def test_supervisor_lock_must_be_inherited_and_held(tmp_path: Path,
                                                     monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(supervisor, "ROOT", tmp_path)
    lock_path = tmp_path / "h100-campaign.lock"
    lock_path.touch()
    monkeypatch.delenv(supervisor.LOCK_ENV, raising=False)
    with pytest.raises(RuntimeError, match="inherited"):
        supervisor.inherited_lock_fd()
    with lock_path.open("a+") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        monkeypatch.setenv(supervisor.LOCK_ENV, str(lock.fileno()))
        assert supervisor.inherited_lock_fd() == lock.fileno()


def test_gpu_admission_ignores_busy_gpu_four_but_refuses_busy_gpu_zero(
        monkeypatch: pytest.MonkeyPatch) -> None:
    devices = "\n".join(f"{index}, GPU-{index}, 81000" for index in range(8))
    calls = iter((SimpleNamespace(stdout=devices),
                  SimpleNamespace(stdout="GPU-4, 9, other")))
    monkeypatch.setattr(subprocess, "run", lambda *args, **kwargs: next(calls))
    assert len(supervisor.gpu_admission()["gpus"]) == 4
    calls = iter((SimpleNamespace(stdout=devices),
                  SimpleNamespace(stdout="GPU-0, 9, occupied")))
    monkeypatch.setattr(subprocess, "run", lambda *args, **kwargs: next(calls))
    with pytest.raises(RuntimeError, match="compute process"):
        supervisor.gpu_admission()


def test_supervisor_validates_real_done_gate_location_and_selector_products(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(supervisor, "OUTPUT", tmp_path / supervisor.OUTPUT.name)
    stage = supervisor.OUTPUT / "development"
    stage.mkdir(parents=True)
    gates = {f"gate_{index}": index != 0 for index in range(79)}
    verdict = {"acceptance_gates": gates, "failed_gates": ["gate_0"]}
    write(supervisor.OUTPUT, "development/REJECTED.json", verdict)
    done = {"schema_version": "scale72-length-adaptation-evaluation/v1", "raw_rows": 3840,
            "exit_code": 2, "accepted": False, "verdict": "REJECTED.json"}
    done_path = write(supervisor.OUTPUT, "development/DONE.json", done)
    actual, actual_verdict, accepted = supervisor.validate_done(done_path, 2)
    assert actual == done and actual_verdict == verdict and accepted is False
    for step in (0, 128, 256, 384, 512):
        rows = stage / f"selection-step-{step:05d}.jsonl"
        rows.write_text("{}\n" * 512)
        write(supervisor.OUTPUT, f"development/selection-step-{step:05d}.summary.json", {})
    products = supervisor.selection_products()
    assert set(products) == {"0", "128", "256", "384", "512"}
    assert set(products["128"]) == {"rows", "summary"}


def test_rendered_remote_compiles_after_pin_resolution(tmp_path: Path,
                                                       monkeypatch: pytest.MonkeyPatch) -> None:
    hashes = {name: sha(path) for name, path in deploy.LOCAL_FILES.items()}
    manifest_value = {"version": deploy.SOURCE, "files": hashes}
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(manifest_value, indent=2, sort_keys=True) + "\n")
    monkeypatch.setattr(deploy, "SOURCE_HASHES", hashes)
    monkeypatch.setattr(deploy, "MANIFEST_SHA256", sha(manifest))
    monkeypatch.setattr(deploy, "MANIFEST_FILE", manifest)
    monkeypatch.setattr(deploy, "TRAINING_CONFIG_SHA256", "a" * 64)
    monkeypatch.setattr(deploy, "TRAINING_DONE_SHA256", "b" * 64)
    monkeypatch.setattr(deploy, "TRAINING_CHECKPOINT_SHA256", {
        name: "c" * 64 for name in deploy.TRAINING_CHECKPOINT_SHA256})
    monkeypatch.setattr(deploy, "TRAINING_PROOF_SHA256", {
        name: "d" * 64 for name in deploy.TRAINING_PROOF_SHA256})
    remote_root = tmp_path / "remote"
    remote_root.mkdir()
    monkeypatch.setattr(deploy, "ROOT", str(remote_root))
    bundle = deploy.build_bundle("deploy")
    script = deploy.render_remote(bundle)
    compile(script, "expanded-evaluation-remote", "exec")
    executable = deploy.remote_prelude() + "\n" + inspect.getsource(deploy.remote_action)
    namespace: dict[str, Any] = {"__name__": "__main__", "__file__": "remote-fixture"}
    exec(compile(executable, "expanded-evaluation-remote", "exec"), namespace)
    namespace["verify_machine"] = lambda: None
    result = namespace["remote_action"](bundle)
    assert result["status"] == "deployed"
    assert result["checkpoint_payloads_transferred"] is False
    assert result["private_data_transferred"] is False
    assert set(path.name for path in (remote_root / deploy.SOURCE).iterdir()) == {
        *hashes, "deployment-manifest.json"}
    assert set(bundle["source"]) == set(hashes)
    with pytest.raises(ValueError, match="development evaluation phases"):
        deploy.build_bundle("final")


def test_supervisor_cli_refuses_final() -> None:
    with pytest.raises(SystemExit):
        supervisor.main(["--phase", "final"])
