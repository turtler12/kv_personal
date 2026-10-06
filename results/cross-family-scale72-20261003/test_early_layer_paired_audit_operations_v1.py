from __future__ import annotations

import base64
import hashlib
import json
from pathlib import Path
import subprocess
from typing import Any

import pytest

import deploy_early_layer_paired_audit_v1 as deploy
import retrieve_early_layer_paired_audit_v1 as retrieve


def write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(value, bytes):
        path.write_bytes(value)
    elif isinstance(value, str):
        path.write_text(value)
    else:
        path.write_text(json.dumps(value, sort_keys=True) + "\n")


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepared(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, dict[str, Any]]:
    root = tmp_path / "remote"
    root.mkdir()
    monkeypatch.setattr(deploy, "ROOT", str(root))
    monkeypatch.setattr(deploy, "verify_machine", lambda: None)
    source_manifest = root / "early-layer-paired-src-v1/deployment-manifest.json"
    write(source_manifest, {"version": "early-layer-paired-src-v1", "files": {}})
    monkeypatch.setattr(deploy, "DIAGNOSTIC_SOURCE_MANIFEST_SHA256", sha(source_manifest))
    rows, provenance = root / f"{deploy.DIAGNOSTIC}/rows.jsonl", root / f"{deploy.DIAGNOSTIC}/provenance.json"
    rows.parent.mkdir(parents=True)
    rows.write_text("{}\n" * 2816)
    write(provenance, {"metadata": True})
    done = root / f"{deploy.DIAGNOSTIC}/DONE.json"
    write(done, {"schema_version": "scale72-early-layer-paired-diagnostic/v1", "status": "complete",
                 "requests": 2816, "rows_sha256": sha(rows), "provenance_sha256": sha(provenance),
                 "diagnostic_only": True, "final_data_used": False})
    exit_path = root / f"{deploy.DIAGNOSTIC}-exit.json"
    write(exit_path, {"exit_code": 0, "done_sha256": sha(done)})
    supervisor = root / f"{deploy.DIAGNOSTIC}-supervisor.json"
    write(supervisor, {"status": "complete", "campaign": deploy.DIAGNOSTIC,
                       "completed": json.loads(exit_path.read_text())})
    pins = {
        "DIAGNOSTIC_SUPERVISOR_SHA256": sha(supervisor), "DIAGNOSTIC_EXIT_SHA256": sha(exit_path),
        "DIAGNOSTIC_DONE_SHA256": sha(done), "DIAGNOSTIC_ROWS_SHA256": sha(rows),
        "DIAGNOSTIC_PROVENANCE_SHA256": sha(provenance),
    }
    for module in (deploy, retrieve):
        for name, value in pins.items():
            monkeypatch.setattr(module, name, value)
        monkeypatch.setattr(module, "DIAGNOSTIC_SOURCE_MANIFEST_SHA256", sha(source_manifest))
    auditor = b"# fixture auditor\n"
    files = {"audit_early_layer_paired_decode_v1.py": hashlib.sha256(auditor).hexdigest()}
    manifest = (json.dumps({"version": deploy.SOURCE, "files": files}, indent=2, sort_keys=True)
                + "\n").encode()
    for module in (deploy, retrieve):
        monkeypatch.setattr(module, "FILES", files)
        monkeypatch.setattr(module, "MANIFEST_SHA256", hashlib.sha256(manifest).hexdigest())
    bundle = {"phase": "deploy", "manifest": base64.b64encode(manifest).decode(),
              "manifest_sha256": deploy.MANIFEST_SHA256, "files": files,
              "source": {"audit_early_layer_paired_decode_v1.py": base64.b64encode(auditor).decode()}}
    return root, bundle


def test_unresolved_completion_and_source_pins_fail_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(deploy, "MANIFEST_SHA256", None)
    monkeypatch.setattr(deploy, "FILES", {"audit_early_layer_paired_decode_v1.py": None})
    with pytest.raises(RuntimeError, match="pins are unresolved"):
        deploy.build_payload("deploy")
    monkeypatch.setattr(retrieve, "DIAGNOSTIC_DONE_SHA256", None)
    with pytest.raises(RuntimeError, match="pins are unresolved"):
        retrieve.collect(Path("/unused"))


def test_actual_auditor_manifest_and_terminal_pins_match_retrieved_bytes() -> None:
    manifest = json.loads(deploy.MANIFEST_FILE.read_text())
    assert sha(deploy.MANIFEST_FILE) == deploy.MANIFEST_SHA256 == retrieve.MANIFEST_SHA256
    assert manifest == {"version": deploy.SOURCE, "files": deploy.FILES}
    assert sha(deploy.HERE / "audit_early_layer_paired_decode_v1.py") == deploy.FILES[
        "audit_early_layer_paired_decode_v1.py"]
    evidence = deploy.HERE / "remote-evidence"
    actual = {
        "DIAGNOSTIC_SUPERVISOR_SHA256": sha(evidence / f"{deploy.DIAGNOSTIC}-supervisor.json"),
        "DIAGNOSTIC_EXIT_SHA256": sha(evidence / f"{deploy.DIAGNOSTIC}-exit.json"),
        "DIAGNOSTIC_DONE_SHA256": sha(evidence / deploy.DIAGNOSTIC / "DONE.json"),
        "DIAGNOSTIC_ROWS_SHA256": sha(evidence / deploy.DIAGNOSTIC / "rows.jsonl"),
        "DIAGNOSTIC_PROVENANCE_SHA256": sha(evidence / deploy.DIAGNOSTIC / "provenance.json"),
    }
    for name, digest in actual.items():
        assert getattr(deploy, name) == digest == getattr(retrieve, name)


def test_deploy_is_lock_guarded_metadata_only_and_single_use(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root, bundle = prepared(tmp_path, monkeypatch)
    result = deploy.remote_action(bundle)
    assert result["status"] == "deployed"
    for key in ("checkpoint_payloads_transferred", "private_inputs_transferred",
                "private_arrays_transferred", "logs_transferred"):
        assert result[key] is False
    assert set(path.name for path in (root / deploy.SOURCE).iterdir()) == {
        "audit_early_layer_paired_decode_v1.py", "deployment-manifest.json"}
    with pytest.raises(FileExistsError, match="already attempted"):
        deploy.remote_action(bundle)


def test_changed_or_running_diagnostic_refuses_before_cpu_source_creation(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root, bundle = prepared(tmp_path, monkeypatch)
    supervisor = root / f"{deploy.DIAGNOSTIC}-supervisor.json"
    write(supervisor, {"status": "running"})
    monkeypatch.setattr(deploy, "DIAGNOSTIC_SUPERVISOR_SHA256", sha(supervisor))
    with pytest.raises(ValueError, match="not terminal complete"):
        deploy.remote_action(bundle)
    assert not (root / deploy.SOURCE).exists()


def test_launch_reserves_once_and_passes_cpu_only_inherited_lock(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root, bundle = prepared(tmp_path, monkeypatch)
    deploy.remote_action(bundle)
    launch_bundle = {key: value for key, value in bundle.items() if key != "source"}
    launch_bundle["phase"] = "launch"
    captured: dict[str, Any] = {}

    class Child:
        pid = 987

        def __init__(self, command: list[str], **kwargs: Any) -> None:
            captured.update(command=command, **kwargs)

    monkeypatch.setattr(subprocess, "Popen", Child)
    result = deploy.remote_action(launch_bundle)
    assert result["status"] == "launched" and result["pid"] == 987
    assert captured["env"]["CUDA_VISIBLE_DEVICES"] == ""
    descriptor = captured["pass_fds"][0]
    assert captured["env"]["EARLY_LAYER_PAIRED_LOCK_FD"] == str(descriptor)
    assert (root / f"{deploy.RUN}-launch-RESERVED.json").is_file()
    runner = (root / deploy.RUN / "runner.py").read_text()
    assert "pass_fds=(fd,)" in runner and "EARLY_LAYER_PAIRED_LOCK_FD" in runner
    assert "--output" not in runner and "cpu-decode-audit.json" in runner
    with pytest.raises(FileExistsError, match="already attempted"):
        deploy.remote_action(launch_bundle)


def test_launch_failure_preserves_reservation_and_failure_receipt(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root, bundle = prepared(tmp_path, monkeypatch)
    deploy.remote_action(bundle)
    launch_bundle = {key: value for key, value in bundle.items() if key != "source"}
    launch_bundle["phase"] = "launch"
    monkeypatch.setattr(subprocess, "Popen", lambda *_args, **_kwargs: (_ for _ in ()).throw(OSError("fail")))
    with pytest.raises(OSError, match="fail"):
        deploy.remote_action(launch_bundle)
    assert (root / f"{deploy.RUN}-launch-RESERVED.json").is_file()
    assert (root / f"{deploy.RUN}-launch-FAILED.json").is_file()


def completed(root: Path) -> None:
    source_manifest = root / f"{retrieve.SOURCE}/deployment-manifest.json"
    files = retrieve.FILES
    auditor = root / retrieve.SOURCE / "audit_early_layer_paired_decode_v1.py"
    if not source_manifest.exists():
        write(source_manifest, {"version": retrieve.SOURCE, "files": files})
    if not auditor.exists():
        write(auditor, "# fixture auditor\n")
    assert sha(source_manifest) == retrieve.MANIFEST_SHA256
    terminal = retrieve.verify_terminal(root)
    deployment = {"source_manifest_sha256": retrieve.MANIFEST_SHA256,
                  "source_files_sha256": files, "terminal_sha256": terminal}
    write(root / f"{retrieve.SOURCE}-deployment.json", deployment)
    reserved = {"runner_sha256": "r" * 64, "source_manifest_sha256": retrieve.MANIFEST_SHA256,
                "source_files_sha256": files, "terminal_sha256": terminal, "lock_inode": 42,
                "cpu_only": True, "cuda_visible_devices": ""}
    write(root / f"{retrieve.RUN}-launch-RESERVED.json", reserved)
    launch = {**reserved, "status": "launched"}
    launch["reservation_sha256"] = sha(root / f"{retrieve.RUN}-launch-RESERVED.json")
    write(root / f"{retrieve.RUN}-launch.json", launch)
    command = [str(root / "runtime-v2/bin/python"), "-u",
               str(root / retrieve.SOURCE / "audit_early_layer_paired_decode_v1.py"), "--root", str(root)]
    write(root / f"{retrieve.RUN}/auditor-launch.json",
          {"command": command, "cpu_only": True, "source_manifest_sha256": retrieve.MANIFEST_SHA256,
           "pid": 123, "started": 1.0})
    write(root / f"{retrieve.RUN}/auditor-exit.json",
          {"command": command, "cpu_only": True, "source_manifest_sha256": retrieve.MANIFEST_SHA256,
           "pid": 123, "started": 1.0, "finished": 2.0, "exit_code": 0})
    reservation = root / f"{retrieve.PROOF}/RESERVED.json"
    write(reservation, {"cpu_only": True})
    common = {"schema_version": "scale72-early-layer-paired-decode-audit/v1",
              "rows_checked": 2816, "cpu_only": True, "cuda_initialized": False,
              "auditor_sha256": files["audit_early_layer_paired_decode_v1.py"],
              "audit_source_manifest_sha256": retrieve.MANIFEST_SHA256}
    proof = root / f"{retrieve.PROOF}/cpu-decode-audit.json"
    write(proof, {**common, "validation_passed": True})
    audit_done = root / f"{retrieve.PROOF}/DONE.json"
    write(audit_done, {**common, "status": "complete", "audit_sha256": sha(proof),
                       "reservation_sha256": sha(reservation)})
    write(root / f"{retrieve.RUN}/DONE.json",
          {"finished": 3.0, "exit_code": 0, "task": "decode", "proof_sha256": sha(proof),
           "audit_done_sha256": sha(audit_done)})


def test_incomplete_retrieval_returns_only_safe_status_and_log_hashes(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root, _ = prepared(tmp_path, monkeypatch)
    write(root / f"{retrieve.RUN}-launch.json", {"status": "launched", "private_ids": ["secret"]})
    write(root / f"{retrieve.RUN}-launcher.log", "private log contents\n")
    result = retrieve.collect(root)
    serialized = json.dumps(result)
    assert result["complete"] is False and result["files"] == {}
    assert "private_ids" not in serialized and "secret" not in serialized and "private log contents" not in serialized
    assert result["logs"][f"{retrieve.RUN}-launcher.log"]["bytes"] > 0


def test_complete_retrieval_is_exact_metadata_only_allowlist_and_installs(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root, bundle = prepared(tmp_path, monkeypatch)
    deploy.remote_action(bundle)
    completed(root)
    result = retrieve.collect(root)
    assert result["complete"] is True and set(result["files"]) == retrieve.ALLOWED
    assert result["logs"] == {}
    retrieve.verify_received(result)
    monkeypatch.setattr(retrieve.transfer, "REMOTE_ROOT", str(root))
    manifest = retrieve.transfer.install_bundle(
        result, tmp_path / "evidence", retrieve.ALLOWED, "transfer.json", Path(__file__))
    assert manifest.is_file()


@pytest.mark.parametrize("relative", [
    "early-layer-paired-v1/ERROR.json", "early-layer-paired-cpu-audit-run-v1/FAILED.json",
    "early-layer-paired-v1/audits-v1/FAILED.json", "hardest-record-color-evaluation-v1/final/x.json",
])
def test_complete_retrieval_refuses_failure_or_final_artifacts(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, relative: str) -> None:
    root, bundle = prepared(tmp_path, monkeypatch)
    deploy.remote_action(bundle)
    completed(root)
    write(root / relative, {"private": True})
    with pytest.raises(ValueError, match="failure or final"):
        retrieve.collect(root)
