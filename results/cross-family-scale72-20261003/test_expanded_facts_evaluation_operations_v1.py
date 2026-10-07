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
    proofs = {}
    for name in inspector.TRAIN_PROOF_SHA256:
        path = write(root, name, {})
        proofs[name] = sha(path)
    monkeypatch.setattr(inspector, "TRAIN_PROOF_SHA256", proofs)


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
                              "checkpoint_sha256": inspector.TRAIN_CHECKPOINT_SHA256,
                              "preparation_audit_sha256": inspector.TRAIN_PROOF_SHA256[
                                  "expanded-facts-v1/prepare/independent-audit.json"],
                              "training_supervisor_sha256": inspector.TRAIN_PROOF_SHA256[
                                  "expanded-facts-v1-supervisor.json"],
                              "training_stage_receipts_sha256": {
                                  stage: inspector.TRAIN_PROOF_SHA256[
                                      f"expanded-facts-v1-{stage}-exit.json"]
                                  for stage in ("registry", "prepare", "audit", "smoke", "train")}},
    })
    return inspector.collect_evaluation(root)


def test_all_operations_fail_closed_with_unresolved_pins(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(deploy, "TRAINING_CONFIG_SHA256", None)
    monkeypatch.setattr(inspector, "TRAIN_CONFIG_SHA256", None)
    monkeypatch.setattr(supervisor, "TRAINING_CONFIG_SHA256", None)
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
def test_deployer_exposes_no_final_or_training_phase(
        phase: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(deploy, "require_pins", lambda: None)
    with pytest.raises(ValueError, match="development evaluation phases"):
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


def test_actual_training_pins_match_retrieved_terminal_metadata() -> None:
    evidence = Path(__file__).resolve().parent / "remote-evidence"
    expected_proofs = {
        "training-identity-registry-v1/DONE.json",
        "expanded-facts-v1/prepare/DONE.json",
        "expanded-facts-v1/prepare/independent-audit.json",
        "expanded-facts-v1/smoke/DONE.json",
        "expanded-facts-v1-supervisor.json",
        *{f"expanded-facts-v1-{stage}-exit.json"
          for stage in ("registry", "prepare", "audit", "smoke", "train")},
    }
    assert supervisor.TRAINING_CONFIG_SHA256 == sha(evidence / "expanded-facts-v1/config.json")
    assert supervisor.TRAINING_DONE_SHA256 == sha(evidence / "expanded-facts-v1/train/DONE.json")
    assert supervisor.TRAINING_PROOF_SHA256 == {
        name: sha(evidence / name) for name in expected_proofs}
    train_done = json.loads((evidence / "expanded-facts-v1/train/DONE.json").read_text())
    assert supervisor.TRAINING_CHECKPOINT_SHA256 == train_done["checkpoint_sha256"]
    assert deploy.TRAINING_CONFIG_SHA256 == inspector.TRAIN_CONFIG_SHA256 == supervisor.TRAINING_CONFIG_SHA256
    assert deploy.TRAINING_DONE_SHA256 == inspector.TRAIN_DONE_SHA256 == supervisor.TRAINING_DONE_SHA256
    assert deploy.TRAINING_CHECKPOINT_SHA256 == inspector.TRAIN_CHECKPOINT_SHA256 == supervisor.TRAINING_CHECKPOINT_SHA256
    assert deploy.TRAINING_PROOF_SHA256 == supervisor.TRAINING_PROOF_SHA256
    assert inspector.TRAIN_PROOF_SHA256 == supervisor.TRAINING_PROOF_SHA256
    manifest_path = Path(__file__).resolve().parent / "deployment-manifest-expanded-facts-evaluation-v1.json"
    manifest = json.loads(manifest_path.read_text())
    assert sha(manifest_path) == deploy.MANIFEST_SHA256 == inspector.EVAL_SOURCE_SHA256
    assert manifest == {"version": deploy.SOURCE, "files": deploy.SOURCE_HASHES}
    assert deploy.SOURCE_HASHES == {name: sha(deploy.LOCAL_FILES[name]) for name in deploy.LOCAL_FILES}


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


@pytest.mark.parametrize("field,value", [("exit_code", False), ("accepted", 0)])
def test_supervisor_rejects_bool_int_aliases(field: str, value: Any, tmp_path: Path,
                                              monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(supervisor, "OUTPUT", tmp_path / supervisor.OUTPUT.name)
    stage = supervisor.OUTPUT / "development"
    stage.mkdir(parents=True)
    write(supervisor.OUTPUT, "development/REJECTED.json",
          {"acceptance_gates": {f"gate_{index}": index != 0 for index in range(79)}})
    done = {"schema_version": "scale72-length-adaptation-evaluation/v1", "raw_rows": 3840,
            "exit_code": 2, "accepted": False, "verdict": "REJECTED.json"}
    done[field] = value
    done_path = write(supervisor.OUTPUT, "development/DONE.json", done)
    with pytest.raises(RuntimeError, match="scalar types"):
        supervisor.validate_done(done_path, 2)


def test_supervisor_rejects_both_verdict_markers(tmp_path: Path,
                                                  monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(supervisor, "OUTPUT", tmp_path / supervisor.OUTPUT.name)
    stage = supervisor.OUTPUT / "development"
    stage.mkdir(parents=True)
    gates = {f"gate_{index}": index != 0 for index in range(79)}
    write(supervisor.OUTPUT, "development/REJECTED.json", {"acceptance_gates": gates})
    write(supervisor.OUTPUT, "development/ACCEPTED.json", {"acceptance_gates": gates})
    done_path = write(supervisor.OUTPUT, "development/DONE.json", {
        "schema_version": "scale72-length-adaptation-evaluation/v1", "raw_rows": 3840,
        "exit_code": 2, "accepted": False, "verdict": "REJECTED.json"})
    with pytest.raises(RuntimeError, match="mutually exclusive"):
        supervisor.validate_done(done_path, 2)


def test_supervisor_rejects_selected_checkpoint_outside_candidate_directory(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    output = tmp_path / "evaluation"
    train = tmp_path / "candidate"
    monkeypatch.setattr(supervisor, "OUTPUT", output)
    monkeypatch.setattr(supervisor, "TRAIN_OUTPUT", train)
    stage = output / "development"
    stage.mkdir(parents=True)
    outside = tmp_path / "other" / "step-00000.pt"
    outside.parent.mkdir()
    outside.write_bytes(b"checkpoint")
    gates = {f"gate_{index}": index != 0 for index in range(79)}
    write(output, "development/REJECTED.json",
          {"acceptance_gates": gates, "failed_gates": ["gate_0"]})
    for name, value in (("selection.json", {"checkpoint": str(outside),
                                             "checkpoint_sha256": sha(outside),
                                             "candidates": [{"step": step} for step in (0, 128, 256, 384, 512)]}),
                        ("paired-summary.json", {}), ("paired-cases.json", [])):
        write(output, f"development/{name}", value)
    (stage / "paired-rows.jsonl").write_text("{}\n" * 3840)
    done = {"schema_version": "scale72-length-adaptation-evaluation/v1", "raw_rows": 3840,
            "exit_code": 2, "accepted": False, "verdict": "REJECTED.json"}
    paths = {"selection_sha256": stage / "selection.json", "paired_cases_sha256": stage / "paired-cases.json",
             "paired_rows_sha256": stage / "paired-rows.jsonl", "paired_summary_sha256": stage / "paired-summary.json",
             "verdict_sha256": stage / "REJECTED.json"}
    done.update({key: sha(path) for key, path in paths.items()})
    write(output, "development/DONE.json", done)
    fake = SimpleNamespace(production=lambda root: (SimpleNamespace(
        _development_acceptance=lambda summary, rows: gates), None, None))
    with pytest.raises(RuntimeError, match="scientific evidence"):
        supervisor.verify_development(fake, {outside.name: sha(outside)}, 2)


@pytest.mark.parametrize("mutation", ["bool_exit", "accepted_int", "both_verdicts"])
def test_inspector_refuses_malformed_terminal_types_and_markers(
        mutation: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    completed_fixture(tmp_path, monkeypatch)
    exit_path = tmp_path / f"{inspector.EVALUATION}-development-exit.json"
    done_path = tmp_path / inspector.EVALUATION / "development/DONE.json"
    if mutation == "bool_exit":
        exit_record = json.loads(exit_path.read_text())
        exit_record["exit_code"] = True
        write(tmp_path, str(exit_path.relative_to(tmp_path)), exit_record)
        receipt_path = tmp_path / f"{inspector.EVALUATION}-development-supervisor.json"
        receipt = json.loads(receipt_path.read_text())
        receipt["completed"] = [exit_record]
        write(tmp_path, str(receipt_path.relative_to(tmp_path)), receipt)
    elif mutation == "accepted_int":
        done = json.loads(done_path.read_text())
        done["accepted"] = 0
        write(tmp_path, str(done_path.relative_to(tmp_path)), done)
    else:
        write(tmp_path, f"{inspector.EVALUATION}/development/ACCEPTED.json", {})
    with pytest.raises(ValueError, match="scalar types|mutually exclusive"):
        inspector.collect_evaluation(tmp_path)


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


@pytest.mark.parametrize("phase,timeout", [("deploy", 180), ("preflight", 900), ("development", 900)])
def test_deployer_uses_phase_specific_remote_timeout_without_predecessor_helper(
        phase: str, timeout: int, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[list[str], dict[str, Any]]] = []

    def run(command: list[str], **kwargs: Any) -> Any:
        calls.append((command, kwargs))
        return SimpleNamespace(returncode=0, stdout='{"status":"ok"}', stderr="")

    monkeypatch.setattr(deploy.subprocess, "run", run)
    assert deploy.run_remote("print('fixture')", phase) == {"status": "ok"}
    command, kwargs = calls[0]
    assert command[-3:] == [deploy.HOST, f"{deploy.ROOT}/runtime-v2/bin/python", "-"]
    assert kwargs["timeout"] == timeout
    assert kwargs["input"] == "print('fixture')"


def test_deployer_remote_failure_reports_only_hash(monkeypatch: pytest.MonkeyPatch) -> None:
    private = "private remote traceback and case text"
    monkeypatch.setattr(deploy.subprocess, "run", lambda *args, **kwargs: SimpleNamespace(
        returncode=1, stdout="", stderr=private))
    with pytest.raises(RuntimeError) as caught:
        deploy.run_remote("fixture", "preflight")
    assert private not in str(caught.value)
    assert hashlib.sha256(private.encode()).hexdigest() in str(caught.value)


def test_supervisor_cli_refuses_final() -> None:
    with pytest.raises(SystemExit):
        supervisor.main(["--phase", "final"])
