from __future__ import annotations

import base64
from contextlib import redirect_stdout
import fcntl
import hashlib
import io
import json
from pathlib import Path
import subprocess
from typing import Any

import pytest

import deploy_early_layer_paired_v1 as deploy
import inspect_early_layer_paired_v1 as inspector
import supervise_early_layer_paired_v1 as supervisor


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


def supervisor_fixture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, dict[str, Any]]:
    root = tmp_path / "root"
    source = root / "early-layer-paired-src-v1"
    source.mkdir(parents=True)
    monkeypatch.setattr(supervisor, "ROOT", root)
    monkeypatch.setattr(supervisor, "SOURCE", source)
    monkeypatch.setattr(supervisor, "OUTPUT", root / supervisor.NAME)
    paired = root / "hardest-record-color-evaluation-v1/development/paired-cases.json"
    write(paired, {"private_fixture": True})
    audit = {"campaign": "hardest-record-color-evaluation-v1", "protocol_valid": True,
             "scientific_acceptance_passed": False,
             "selected_checkpoint_sha256": "e765e262ef457144df08233bb3392078d1f0aaf87f2a568b7f940ccd3bac4425",
             "paired_cases_sha256": sha(paired)}
    canonical = root / "hardest-record-color-evaluation-v1/independent-development-validation.json"
    write(canonical, audit)
    policy = {"campaign": supervisor.NAME, "source_version": source.name,
              "checkpoint_sha256": audit["selected_checkpoint_sha256"],
              "independent_audit_sha256": sha(canonical), "requests": 2816,
              "development_only": True, "training": False, "final_data_access": False,
              "serving_speed_claim": False, "partial_native_prefill": False,
              "cuda_visible_devices": "0,1,2,3", "early_native_layers": 20, "target_layers": 80,
              "input_sha256": {
                  "hardest-record-color-evaluation-v1/development/paired-cases.json": sha(paired)}}
    content = {
        "diagnostic_early_layer_paired_v1.py": "# diagnostic\n",
        "supervise_early_layer_paired_v1.py": "# supervisor\n",
        "policy.json": json.dumps(policy) + "\n",
        "dev-next-iteration-analysis-v14.md": "plan\n",
        "independent-development-validation.json": canonical.read_text(),
    }
    for name, raw in content.items():
        write(source / name, raw)
    manifest = {"version": source.name, "files": {name: sha(source / name) for name in content}}
    write(source / "deployment-manifest.json", manifest)
    monkeypatch.setattr(supervisor, "POLICY_SHA256", sha(source / "policy.json"))
    monkeypatch.setattr(supervisor, "PLAN_SHA256", sha(source / "dev-next-iteration-analysis-v14.md"))
    monkeypatch.setattr(supervisor, "AUDIT_SHA256", sha(canonical))
    return root, policy


def test_supervisor_binds_exact_source_policy_audit_and_remote_paired_cases(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root, policy = supervisor_fixture(tmp_path, monkeypatch)
    assert supervisor.verify_source() == (policy, policy["input_sha256"])
    paired = root / "hardest-record-color-evaluation-v1/development/paired-cases.json"
    write(paired, {"changed": True})
    with pytest.raises(ValueError, match="completed original-host input differs"):
        supervisor.verify_source()


def test_supervisor_refuses_final_and_every_duplicate_attempt(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root, _ = supervisor_fixture(tmp_path, monkeypatch)
    (root / "hardest-record-color-evaluation-v1/final").mkdir(parents=True)
    with pytest.raises(ValueError, match="refuses final"):
        supervisor.refuse_final_artifacts()
    (root / "hardest-record-color-evaluation-v1/final").rmdir()
    for suffix in ("-supervisor.json", "-exit.json", "-FAILED.json", "-worker.log", "-supervisor.log"):
        path = root / f"{supervisor.NAME}{suffix}"
        path.write_text("prior\n")
        with pytest.raises(FileExistsError, match="already been admitted"):
            supervisor.require_fresh()
        path.unlink()


def test_supervisor_done_requires_complete_privacy_and_scientific_receipt(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _, _ = supervisor_fixture(tmp_path, monkeypatch)
    supervisor.OUTPUT.mkdir()
    script = supervisor.SOURCE / "diagnostic_early_layer_paired_v1.py"
    rows, provenance = supervisor.OUTPUT / "rows.jsonl", supervisor.OUTPUT / "provenance.json"
    rows.write_text("{}\n" * 2816)
    write(provenance, {"metadata": True})
    done = supervisor.OUTPUT / "DONE.json"
    receipt = {"schema_version": "scale72-early-layer-paired-diagnostic/v1", "status": "complete",
               "requests": 2816, "rows_sha256": sha(rows), "provenance_sha256": sha(provenance),
               "script_sha256": sha(script), "unmixed_reference_parity_required": True,
               "diagnostic_only": True, "general_language_claim": False,
               "serving_speed_claim": False, "partial_native_prefill": False, "final_data_used": False}
    write(done, receipt)
    assert supervisor.validate_done(done, script, 0) == receipt
    receipt["final_data_used"] = True
    write(done, receipt)
    with pytest.raises(ValueError, match="completion receipt differs"):
        supervisor.validate_done(done, script, 0)


def test_supervisor_holds_and_passes_campaign_lock_for_child_lifetime(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root, _ = supervisor_fixture(tmp_path, monkeypatch)

    class Guard:
        def require_unset_numerical_overrides(self) -> None:
            pass

        def verify_sources(self) -> dict[str, str]:
            return {"production_source_manifest_sha256": "p" * 64}

        def evaluator_module(self) -> object:
            return object()

        def verify_completed_training(self, _evaluator: object) -> dict[str, Any]:
            return {"candidate": "hardest-record-color-v1"}

        def gpu_admission(self) -> dict[str, Any]:
            return {"gpus": [0, 1, 2, 3], "minimum_free_mib": 74000}

    monkeypatch.setattr(supervisor, "evaluation_guard", lambda: Guard())
    captured: dict[str, Any] = {}

    class Child:
        pid = 444

        def __init__(self, command: list[str], **kwargs: Any) -> None:
            captured.update(command=command, **kwargs)
            inherited = kwargs["pass_fds"][0]
            assert kwargs["env"]["EARLY_LAYER_PAIRED_LOCK_FD"] == str(inherited)
            with (root / "h100-campaign.lock").open("a+") as competitor:
                with pytest.raises(BlockingIOError):
                    fcntl.flock(competitor.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            supervisor.OUTPUT.mkdir()
            rows = supervisor.OUTPUT / "rows.jsonl"
            provenance = supervisor.OUTPUT / "provenance.json"
            rows.write_text("{}\n" * 2816)
            write(provenance, {"metadata": True})
            script = supervisor.SOURCE / "diagnostic_early_layer_paired_v1.py"
            write(supervisor.OUTPUT / "DONE.json", {
                "schema_version": "scale72-early-layer-paired-diagnostic/v1", "status": "complete",
                "requests": 2816, "rows_sha256": sha(rows), "provenance_sha256": sha(provenance),
                "script_sha256": sha(script), "unmixed_reference_parity_required": True,
                "diagnostic_only": True, "general_language_claim": False,
                "serving_speed_claim": False, "partial_native_prefill": False,
                "final_data_used": False,
            })

        def wait(self) -> int:
            return 0

    monkeypatch.setattr(supervisor.subprocess, "Popen", Child)
    assert supervisor.main() == 0
    assert captured["command"][-4:] == ["--root", str(root), "--output", str(supervisor.OUTPUT)]
    receipt = supervisor.read(root / f"{supervisor.NAME}-supervisor.json")
    assert receipt["status"] == "complete" and receipt["completed"]["exit_code"] == 0


def deploy_fixture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, dict[str, Any]]:
    root = tmp_path / "remote"
    local = tmp_path / "local"
    root.mkdir()
    local.mkdir()
    monkeypatch.setattr(deploy, "ROOT", str(root))
    monkeypatch.setattr(deploy, "HERE", local)
    monkeypatch.setattr(deploy, "verify_machine", lambda: None)
    paired = root / "hardest-record-color-evaluation-v1/development/paired-cases.json"
    write(paired, {"paired": True})
    audit = {"protocol_valid": True, "scientific_acceptance_passed": False,
             "paired_cases_sha256": sha(paired)}
    canonical = root / deploy.AUDIT
    write(canonical, audit)
    policy = {"campaign": deploy.OUTPUT, "source_version": deploy.SOURCE,
              "independent_audit_sha256": sha(canonical), "requests": 2816, "training": False,
              "final_data_access": False, "cuda_visible_devices": "0,1,2,3",
              "input_sha256": {
                  "hardest-record-color-evaluation-v1/development/paired-cases.json": sha(paired)}}
    fake_supervisor = (
        "import sys\n"
        "def check(): assert sys.dont_write_bytecode is True\n"
        "def verify_source(): check(); return ({}, {})\n"
        "class Guard:\n"
        " def require_unset_numerical_overrides(self): check()\n"
        " def verify_sources(self): check(); return {}\n"
        " def evaluator_module(self): check(); return object()\n"
        " def verify_completed_training(self, evaluator): check(); return {}\n"
        " def gpu_admission(self): check(); return {'gpus':[0,1,2,3],'minimum_free_mib':74000}\n"
        "def evaluation_guard(): check(); return Guard()\n"
    )
    raw_files = {
        "diagnostic_early_layer_paired_v1.py": b"# diagnostic\n",
        "supervise_early_layer_paired_v1.py": fake_supervisor.encode(),
        "policy.json": (json.dumps(policy, sort_keys=True) + "\n").encode(),
        "dev-next-iteration-analysis-v14.md": b"plan\n",
        "independent-development-validation.json": canonical.read_bytes(),
    }
    hashes = {name: hashlib.sha256(raw).hexdigest() for name, raw in raw_files.items()}
    manifest_raw = (json.dumps({"version": deploy.SOURCE, "files": hashes}, indent=2, sort_keys=True)
                    + "\n").encode()
    monkeypatch.setattr(deploy, "SOURCE_HASHES", hashes)
    monkeypatch.setattr(deploy, "MANIFEST_SHA256", hashlib.sha256(manifest_raw).hexdigest())
    monkeypatch.setattr(deploy, "AUDIT_SHA256", sha(canonical))
    bundle = {"phase": "deploy", "manifest": base64.b64encode(manifest_raw).decode(),
              "manifest_sha256": deploy.MANIFEST_SHA256, "files": hashes,
              "policy": base64.b64encode(raw_files["policy.json"]).decode(),
              "audit": base64.b64encode(canonical.read_bytes()).decode(),
              "source": {name: base64.b64encode(raw).decode() for name, raw in raw_files.items()}}
    return root, bundle


def test_deployer_unresolved_pins_fail_before_reading_files(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(deploy, "MANIFEST_SHA256", None)
    monkeypatch.setattr(deploy, "SOURCE_HASHES", {name: None for name in deploy.SOURCE_HASHES})
    with pytest.raises(RuntimeError, match="pins are unresolved"):
        deploy.build_bundle("deploy")


def test_actual_source_manifest_and_all_local_source_pins_match() -> None:
    manifest = json.loads(deploy.MANIFEST_FILE.read_text())
    assert sha(deploy.MANIFEST_FILE) == deploy.MANIFEST_SHA256 == inspector.SOURCE_MANIFEST_SHA256
    assert manifest == {"version": deploy.SOURCE, "files": deploy.SOURCE_HASHES}
    for name, expected in deploy.SOURCE_HASHES.items():
        assert sha(deploy.LOCAL_FILES[name]) == expected


def test_deploy_is_metadata_only_lock_protected_and_single_use(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root, bundle = deploy_fixture(tmp_path, monkeypatch)
    result = deploy.remote_action(bundle)
    assert result["status"] == "deployed"
    for key in ("checkpoint_payloads_transferred", "private_tensors_transferred",
                "frozen_datasets_transferred", "private_training_arrays_transferred",
                "final_artifacts_transferred"):
        assert result[key] is False
    assert set(path.name for path in (root / deploy.SOURCE).iterdir()) == {
        *deploy.SOURCE_HASHES, "deployment-manifest.json"}
    with pytest.raises(FileExistsError, match="already attempted"):
        deploy.remote_action(bundle)


def test_deploy_stages_missing_canonical_audit_exclusively(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root, bundle = deploy_fixture(tmp_path, monkeypatch)
    canonical = root / deploy.AUDIT
    expected = base64.b64decode(bundle["audit"])
    canonical.unlink()
    result = deploy.remote_action(bundle)
    assert result["status"] == "deployed" and canonical.read_bytes() == expected
    assert canonical.stat().st_mode & 0o222 == 0


def test_rendered_remote_deploy_script_executes_with_all_required_globals(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    original_verify_machine = deploy.verify_machine
    _, bundle = deploy_fixture(tmp_path, monkeypatch)
    monkeypatch.setattr(deploy, "verify_machine", original_verify_machine)
    script = deploy.render_remote(bundle).replace(
        deploy.inspect.getsource(original_verify_machine), "def verify_machine():\n    pass\n")
    output = io.StringIO()
    with redirect_stdout(output):
        exec(compile(script, "rendered-remote", "exec"), {"__name__": "remote"})
    assert json.loads(output.getvalue())["status"] == "deployed"


def test_launch_failure_preserves_exclusive_reservation_and_distinct_launcher_log(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root, bundle = deploy_fixture(tmp_path, monkeypatch)
    deploy.remote_action(bundle)
    bundle = {key: value for key, value in bundle.items() if key != "source"}
    bundle["phase"] = "launch"
    monkeypatch.setattr(subprocess, "Popen", lambda *_args, **_kwargs: (_ for _ in ()).throw(OSError("fail")))
    with pytest.raises(OSError, match="fail"):
        deploy.remote_action(bundle)
    assert (root / f"{deploy.OUTPUT}-launch-RESERVED.json").is_file()
    assert (root / f"{deploy.OUTPUT}-launch-FAILED.json").is_file()
    assert (root / f"{deploy.OUTPUT}-launcher.log").is_file()
    assert not (root / f"{deploy.OUTPUT}-supervisor.log").exists()
    with pytest.raises(FileExistsError, match="already attempted"):
        deploy.remote_action(bundle)


def inspector_fixture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, complete: bool) -> Path:
    root = tmp_path / "remote"
    root.mkdir()
    receipt: dict[str, Any] = {"status": "running", "campaign": inspector.OUTPUT, "pid": 12,
                               "worker_pid": 13, "private_case_ids": ["secret"],
                               "error": "raw exception with secret"}
    write(root / f"{inspector.OUTPUT}-supervisor.json", receipt)
    write(root / f"{inspector.OUTPUT}-worker.log", "private raw log\n")
    rows = root / f"{inspector.OUTPUT}/rows.jsonl"
    rows.parent.mkdir()
    rows.write_text("{}\n" * (inspector.EXPECTED_REQUESTS if complete else 7))
    if not complete:
        return root
    receipt.pop("error")
    receipt.pop("private_case_ids")
    manifest = root / f"{inspector.SOURCE}/deployment-manifest.json"
    write(manifest, {"version": inspector.SOURCE, "files": {}})
    monkeypatch.setattr(inspector, "SOURCE_MANIFEST_SHA256", sha(manifest))
    provenance = root / f"{inspector.OUTPUT}/provenance.json"
    write(provenance, {"metadata": True})
    done = root / f"{inspector.OUTPUT}/DONE.json"
    write(done, {"schema_version": "scale72-early-layer-paired-diagnostic/v1", "status": "complete",
                 "requests": inspector.EXPECTED_REQUESTS, "rows_sha256": sha(rows),
                 "provenance_sha256": sha(provenance), "diagnostic_only": True,
                 "general_language_claim": False, "serving_speed_claim": False,
                 "partial_native_prefill": False, "final_data_used": False})
    exit_record = {"exit_code": 0, "done_sha256": sha(done)}
    write(root / f"{inspector.OUTPUT}-exit.json", exit_record)
    receipt.update(status="complete", source_manifest_sha256=sha(manifest), completed=exit_record)
    write(root / f"{inspector.OUTPUT}-supervisor.json", receipt)
    write(root / f"{inspector.SOURCE}-deployment.json", {"status": "deployed"})
    write(root / f"{inspector.OUTPUT}-launch-RESERVED.json", {"phase": "launch"})
    write(root / f"{inspector.OUTPUT}-launch.json", {"status": "launched"})
    return root


def test_inspector_incomplete_never_returns_logs_exceptions_private_ids_or_rows(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = inspector_fixture(tmp_path, monkeypatch, complete=False)
    result = inspector.collect(root)
    serialized = json.dumps(result)
    assert result["complete"] is False and result["files"] == {}
    assert result["progress"]["completed_requests"] == 7
    assert result["supervisor"]["has_error"] is True
    for private in ("private raw log", "raw exception", "secret", "private_case_ids"):
        assert private not in serialized


def test_inspector_complete_retrieves_only_fixed_metadata_and_generated_rows(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = inspector_fixture(tmp_path, monkeypatch, complete=True)
    result = inspector.collect(root)
    assert result["complete"] is True and result["kind"] == "development"
    assert set(result["files"]) == inspector.completed_files()
    assert all("ERROR.json" not in name and "log" not in name and "final" not in name
               for name in result["files"])
    evidence = tmp_path / "evidence"
    monkeypatch.setattr(inspector.transfer, "REMOTE_ROOT", str(root))
    manifest = inspector.transfer.install_bundle(
        result, evidence, inspector.completed_files(), "transfer.json", Path(__file__))
    assert manifest.is_file()


@pytest.mark.parametrize("field,value", [
    ("error", "private raw error"), ("traceback", "private traceback"), ("has_failure", True),
])
def test_inspector_refuses_complete_supervisor_with_failure_evidence(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, field: str, value: Any) -> None:
    root = inspector_fixture(tmp_path, monkeypatch, complete=True)
    receipt = json.loads((root / f"{inspector.OUTPUT}-supervisor.json").read_text())
    receipt[field] = value
    write(root / f"{inspector.OUTPUT}-supervisor.json", receipt)
    with pytest.raises(ValueError, match="contains failure evidence"):
        inspector.collect(root)


@pytest.mark.parametrize("relative", [
    "early-layer-paired-v1/ERROR.json",
    "early-layer-paired-v1-FAILED.json",
    "hardest-record-color-evaluation-v1/final/SHOULD-NOT-EXIST.json",
])
def test_inspector_complete_refuses_failure_or_final_artifacts(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, relative: str) -> None:
    root = inspector_fixture(tmp_path, monkeypatch, complete=True)
    path = root / relative
    if path.suffix:
        write(path, {"private": True})
    else:
        path.mkdir(parents=True)
    with pytest.raises(ValueError, match="failure or final"):
        inspector.collect(root)
