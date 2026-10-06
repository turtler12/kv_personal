from __future__ import annotations

import base64
import copy
import fcntl
import importlib.util
import json
from pathlib import Path
import subprocess
from types import SimpleNamespace
from typing import Any

import pytest

HERE = Path(__file__).resolve().parent


def load(name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def fixture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    deploy = load("deploy_alignment_identifiability_v1")
    local, root = tmp_path / "local", tmp_path / "remote"
    root.mkdir()
    local.mkdir()
    evidence = HERE / "remote-evidence"
    names = [deploy.SUPERVISOR, deploy.CPU_DONE, f"{deploy.EVALUATION}-development-exit.json",
             f"{deploy.EVALUATION}/development/DONE.json",
             *(f"completed-record-order-cpu-audit-run-v2/{task}-exit.json" for task in ("tokenizer-checkpoints", "decode"))]
    for name in names:
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes((evidence / name).read_bytes())
    for name in deploy.FILES:
        (local / name).write_text("# frozen diagnostic fixture\n")
    files = {name: deploy.sha(local / name) for name in deploy.FILES}
    manifest = local / "deployment-manifest-alignment-identifiability-v1.json"
    write(manifest, {"version": deploy.SOURCE, "files": files})
    audit = local / "remote-evidence" / deploy.STRICT_AUDIT
    audit.parent.mkdir(parents=True)
    audit.write_bytes((evidence / deploy.STRICT_AUDIT).read_bytes())
    monkeypatch.setattr(deploy, "HERE", local)
    monkeypatch.setattr(deploy, "ROOT", str(root))
    monkeypatch.setattr(deploy, "FILES", files)
    monkeypatch.setattr(deploy, "MANIFEST_SHA256", deploy.sha(manifest))
    monkeypatch.setattr(deploy, "verify_machine", lambda: None)
    return deploy, root, local


def test_unresolved_pins_refuse_before_local_read_or_ssh(monkeypatch):
    deploy = load("deploy_alignment_identifiability_v1")
    monkeypatch.setattr(deploy, "MANIFEST_SHA256", None)
    monkeypatch.setattr(deploy.transfer, "run_remote", lambda *_: pytest.fail("SSH before pin resolution"))
    monkeypatch.setattr(deploy, "HERE", Path("/nonexistent"))
    with pytest.raises(ValueError, match="pins are unresolved"):
        deploy.main(["deploy"])


def test_deploy_exact_metadata_preserves_canonical_audit_and_refuses_duplicates(tmp_path, monkeypatch):
    deploy, root, _ = fixture(tmp_path, monkeypatch)
    payload = deploy.build_payload("deploy")
    result = deploy.remote_action(payload)
    assert result["diagnostic_launched"] is False
    assert result["private_tensors_transferred"] is False
    assert deploy.sha(root / deploy.STRICT_AUDIT) == deploy.STRICT_AUDIT_SHA256
    assert set(path.name for path in (root / deploy.SOURCE).iterdir()) == {*deploy.FILES, "deployment-manifest.json"}
    assert not (root / deploy.OUTPUT).exists()
    with pytest.raises(FileExistsError, match="already attempted"):
        deploy.remote_action(payload)


@pytest.mark.parametrize("mutation", ["manifest", "source", "extra_file", "audit"])
def test_payload_tampering_refused_before_reservation(tmp_path, monkeypatch, mutation):
    deploy, root, _ = fixture(tmp_path, monkeypatch)
    payload = deploy.build_payload("deploy")
    if mutation == "manifest":
        payload["manifest"] = base64.b64encode(b"{}").decode()
    elif mutation == "source":
        payload["source"][next(iter(deploy.FILES))] = base64.b64encode(b"changed").decode()
    elif mutation == "extra_file":
        payload["source"]["dataset.json"] = base64.b64encode(b"[]").decode()
    else:
        payload["strict_audit"] = base64.b64encode(b"{}").decode()
    with pytest.raises(ValueError):
        deploy.remote_action(payload)
    assert not (root / f"{deploy.SOURCE}-deploy-RESERVED.json").exists()
    assert not (root / deploy.SOURCE).exists()


@pytest.mark.parametrize("name", ["supervisor", "cpu_done", "failed_cpu", "final", "existing_audit"])
def test_prerequisite_tampering_refused(tmp_path, monkeypatch, name):
    deploy, root, _ = fixture(tmp_path, monkeypatch)
    payload = deploy.build_payload("deploy")
    mapping = {"supervisor": deploy.SUPERVISOR, "cpu_done": deploy.CPU_DONE,
               "failed_cpu": "completed-record-order-cpu-audit-run-v2/FAILED.json",
               "final": f"{deploy.EVALUATION}-final-launch-reserved.json", "existing_audit": deploy.STRICT_AUDIT}
    write(root / mapping[name], {})
    with pytest.raises(ValueError):
        deploy.remote_action(payload)
    assert not (root / deploy.SOURCE).exists()


def test_original_machine_checked_before_lock_write(tmp_path, monkeypatch):
    deploy, root, _ = fixture(tmp_path, monkeypatch)
    monkeypatch.setattr(deploy, "verify_machine", lambda: (_ for _ in ()).throw(ValueError("wrong machine")))
    with pytest.raises(ValueError, match="wrong machine"):
        deploy.remote_action(deploy.build_payload("deploy"))
    assert not (root / "h100-campaign.lock").exists()


def test_shared_lock_contention_refuses_without_reservation(tmp_path, monkeypatch):
    deploy, root, _ = fixture(tmp_path, monkeypatch)
    with (root / "h100-campaign.lock").open("w") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(BlockingIOError):
            deploy.remote_action(deploy.build_payload("deploy"))
    assert not (root / f"{deploy.SOURCE}-deploy-RESERVED.json").exists()


def test_deploy_failure_is_permanent(tmp_path, monkeypatch):
    deploy, root, _ = fixture(tmp_path, monkeypatch)
    original = deploy.source_binding
    monkeypatch.setattr(deploy, "source_binding", lambda *_: (_ for _ in ()).throw(ValueError("postwrite source check")))
    with pytest.raises(ValueError, match="postwrite"):
        deploy.remote_action(deploy.build_payload("deploy"))
    assert (root / f"{deploy.SOURCE}-deploy-FAILED.json").is_file()
    monkeypatch.setattr(deploy, "source_binding", original)
    with pytest.raises(FileExistsError, match="already attempted"):
        deploy.remote_action(deploy.build_payload("deploy"))


def test_launch_releases_lock_for_diagnostic_and_is_once_only(tmp_path, monkeypatch):
    deploy, root, _ = fixture(tmp_path, monkeypatch)
    deploy.remote_action(deploy.build_payload("deploy"))
    calls = []

    def popen(command, **kwargs):
        with (root / "h100-campaign.lock").open("a+") as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert kwargs["env"]["CUDA_VISIBLE_DEVICES"] == ""
        assert kwargs["start_new_session"] is True
        calls.append(command)
        return SimpleNamespace(pid=1234)

    monkeypatch.setattr(subprocess, "Popen", popen)
    result = deploy.remote_action(deploy.build_payload("launch"))
    assert result["pid"] == 1234 and len(calls) == 1
    assert calls[0] == [str(root / "runtime-v2/bin/python"), "-u", str(root / f"{deploy.OUTPUT}-runner.py")]
    assert not (root / deploy.OUTPUT).exists()
    with pytest.raises(FileExistsError, match="already attempted"):
        deploy.remote_action(deploy.build_payload("launch"))
    assert len(calls) == 1


@pytest.mark.parametrize("artifact", ["output", "reservation", "failure", "process_failure", "runner"])
def test_launch_refuses_all_prior_attempt_evidence(tmp_path, monkeypatch, artifact):
    deploy, root, _ = fixture(tmp_path, monkeypatch)
    deploy.remote_action(deploy.build_payload("deploy"))
    relative = {"output": deploy.OUTPUT, "reservation": f"{deploy.OUTPUT}-launch-RESERVED.json",
                "failure": f"{deploy.OUTPUT}-launch-FAILED.json", "process_failure": f"{deploy.OUTPUT}-process-FAILED.json",
                "runner": f"{deploy.OUTPUT}-runner.py"}[artifact]
    (root / relative).touch()
    monkeypatch.setattr(subprocess, "Popen", lambda *_args, **_kwargs: pytest.fail("duplicate spawned"))
    with pytest.raises(FileExistsError, match="already attempted"):
        deploy.remote_action(deploy.build_payload("launch"))


def test_generated_runner_exact_command_environment_and_terminal_hashes(tmp_path, monkeypatch):
    deploy, root, _ = fixture(tmp_path, monkeypatch)
    expected = {}
    for name in ("RESERVED.json", "RESULT.json", "DONE.json"):
        write(root / deploy.OUTPUT / name, {"fixture": name})
        expected[name] = deploy.sha(root / deploy.OUTPUT / name)

    def popen(command, **kwargs):
        assert command == [str(root / "runtime-v2/bin/python"), "-u", str(root / deploy.SOURCE / "audit_alignment_identifiability_v1.py")]
        env = kwargs["env"]
        assert env["CUDA_VISIBLE_DEVICES"] == ""
        assert env["PYTHONPATH"] == str(root / "src-v10/research")
        assert env["HF_HUB_OFFLINE"] == env["TRANSFORMERS_OFFLINE"] == "1"
        return SimpleNamespace(pid=3456, wait=lambda: 0)

    monkeypatch.setattr(subprocess, "Popen", popen)
    exec(compile(deploy.runner_source(root), "generated-runner", "exec"), {})
    receipt = deploy.read(root / f"{deploy.OUTPUT}-exit.json")
    assert receipt["exit_code"] == 0 and receipt["artifact_sha256"] == expected
    assert receipt["source_manifest_sha256"] == deploy.MANIFEST_SHA256


def test_rendered_deployer_runs_with_its_own_imports(tmp_path, monkeypatch):
    deploy, root, _ = fixture(tmp_path, monkeypatch)
    payload = deploy.build_payload("deploy")
    monkeypatch.setattr(deploy, "verify_machine", load("deploy_alignment_identifiability_v1").verify_machine)
    source = deploy.render_remote(payload)
    compile(source, "rendered-deployer", "exec")
    definitions = source.rsplit("\nprint(json.dumps(remote_action(", 1)[0]
    namespace = {}
    exec(definitions, namespace)
    namespace["verify_machine"] = lambda: None
    result = namespace["remote_action"](payload)
    assert result["status"] == "deployed"
    assert deploy.sha(root / deploy.STRICT_AUDIT) == deploy.STRICT_AUDIT_SHA256


def test_client_failure_is_preserved_and_prevents_second_ssh(tmp_path, monkeypatch):
    deploy, _, local = fixture(tmp_path, monkeypatch)
    calls = []

    def failure(_):
        calls.append(True)
        raise RuntimeError("fixture SSH failure")

    monkeypatch.setattr(deploy.transfer, "run_remote", failure)
    with pytest.raises(RuntimeError, match="fixture SSH"):
        deploy.main(["deploy"])
    assert (local / "remote-evidence" / f"{deploy.OUTPUT}-deploy-client-FAILED.json").is_file()
    with pytest.raises(FileExistsError, match="already attempted"):
        deploy.main(["deploy"])
    assert len(calls) == 1


def test_machine_identity_hash_preserves_terminal_newline(monkeypatch):
    deploy = load("deploy_alignment_identifiability_v1")
    raw = b"fixture-machine-id\n"
    monkeypatch.setattr(deploy, "MACHINE_ID_SHA256", deploy.hashlib.sha256(raw).hexdigest())
    original = Path.read_bytes
    monkeypatch.setattr(Path, "read_bytes", lambda path: raw if str(path) == "/etc/machine-id" else original(path))
    deploy.verify_machine()
    monkeypatch.setattr(deploy, "MACHINE_ID_SHA256", deploy.hashlib.sha256(raw.strip()).hexdigest())
    with pytest.raises(ValueError, match="original machine"):
        deploy.verify_machine()


def completed_fixture(tmp_path, monkeypatch, *, failed=False):
    deploy, root, local = fixture(tmp_path, monkeypatch)
    retrieve = load("retrieve_alignment_identifiability_v1")
    monkeypatch.setattr(retrieve, "deployment", deploy)
    deploy.remote_action(deploy.build_payload("deploy"))
    monkeypatch.setattr(subprocess, "Popen", lambda *_args, **_kwargs: SimpleNamespace(pid=1234))
    launch = deploy.remote_action(deploy.build_payload("launch"))
    base_time = launch["started"] + 1
    output = root / deploy.OUTPUT
    reserved = {
        "schema_version": retrieve.SCHEMA, "status": "reserved", "pid": 3456,
        "started": base_time + 1, "lock_inode": launch["lock_inode"],
        "strict_audit_sha256": deploy.STRICT_AUDIT_SHA256,
        "original_host_machine_id_sha256": deploy.MACHINE_ID_SHA256,
        "source_version": deploy.SOURCE, "source_manifest_sha256": deploy.MANIFEST_SHA256,
        "source_sha256": deploy.FILES,
    }
    write(output / "RESERVED.json", reserved)
    common = {"schema_version": retrieve.SCHEMA, "source_version": deploy.SOURCE,
              "source_manifest_sha256": deploy.MANIFEST_SHA256, "source_sha256": deploy.FILES,
              "attempt_reservation_sha256": deploy.sha(output / "RESERVED.json")}
    if failed:
        write(output / "FAILED.json", {**reserved, **common, "status": "failed", "finished": base_time + 2,
                                       "error_type": "ValueError"})
    else:
        result = {**common, "validation_passed": True, "cpu_only": True,
                  "final_data_bytes_read": False, "cuda_initialized": False,
                  "model_parameters_loaded": False, "checkpoint_payloads_loaded": False,
                  "private_payloads_emitted": False, "training_outcomes_observed": False,
                  "outcome_repeats_used": [0], "prefix_counts": {"train": 512, "development": 64},
                  "query_counts": {"train": 4096, "development": 512},
                  "bindings": {"artifact_sha256": {deploy.STRICT_AUDIT: deploy.STRICT_AUDIT_SHA256},
                               "scientific_acceptance_passed": False},
                  "factsets": [{"aggregate_only": True} for _ in range(576)]}
        write(output / "RESULT.json", result)
        write(output / "DONE.json", {**reserved, **common, "status": "complete", "finished": base_time + 2,
                                     "validation_passed": True, "cpu_only": True, "final_data_bytes_read": False,
                                     "result_sha256": deploy.sha(output / "RESULT.json")})
    exit_record = {"schema_version": "scale72-alignment-identifiability-process/v1",
                   "command": [str(root / "runtime-v2/bin/python"), "-u", str(root / deploy.SOURCE / "audit_alignment_identifiability_v1.py")],
                   "source_manifest_sha256": deploy.MANIFEST_SHA256, "cpu_only": True,
                   "pid": 3456, "started": base_time, "finished": base_time + 3, "exit_code": 1 if failed else 0,
                   "artifact_sha256": {path.name: deploy.sha(path) for path in output.iterdir()}}
    write(root / f"{deploy.OUTPUT}-exit.json", exit_record)
    return deploy, retrieve, root, local


def rebind_terminal(deploy, root):
    path = root / f"{deploy.OUTPUT}-exit.json"
    terminal = deploy.read(path)
    terminal["artifact_sha256"] = {item.name: deploy.sha(item) for item in (root / deploy.OUTPUT).iterdir()}
    write(path, terminal)


def test_complete_retrieval_allowlist_and_immutable_install(tmp_path, monkeypatch):
    deploy, retrieve, root, _ = completed_fixture(tmp_path, monkeypatch)
    result = retrieve.collect(root)
    assert result["terminal"] is True and result["complete"] is True and result["status"] == "complete"
    expected = retrieve.BASE_FILES | {f"{deploy.OUTPUT}-exit.json", *(f"{deploy.OUTPUT}/{name}.json" for name in ("RESERVED", "RESULT", "DONE"))}
    assert set(result["files"]) == expected
    assert not any("schedule" in name or name.endswith(".pt") or name.endswith(".log") for name in result["files"])
    local_evidence = tmp_path / "installed"
    receipt = retrieve.install_bundle(result, local_evidence)
    before = receipt.read_bytes()
    assert retrieve.install_bundle(result, local_evidence).read_bytes() == before
    manifest = json.loads(before)
    assert manifest["private_training_arrays_transferred"] is False
    assert manifest["frozen_dataset_contents_transferred"] is False
    assert manifest["checkpoint_or_tensor_payloads_transferred"] is False
    assert manifest["artifact_sha256"] == {name: value["sha256"] for name, value in result["files"].items()}


def test_failed_diagnostic_retrieved_without_success_claim(tmp_path, monkeypatch):
    deploy, retrieve, root, _ = completed_fixture(tmp_path, monkeypatch, failed=True)
    result = retrieve.collect(root)
    assert result["terminal"] is True and result["complete"] is False and result["status"] == "failed"
    assert result["summary"]["validation_passed"] is False
    assert f"{deploy.OUTPUT}/FAILED.json" in result["files"]
    assert f"{deploy.OUTPUT}/DONE.json" not in result["files"]
    retrieve.install_bundle(result, tmp_path / "failed-install")


@pytest.mark.parametrize("state", ["not_started", "deployed", "running_or_reserved"])
def test_nonterminal_status_has_no_file_transfer(tmp_path, monkeypatch, state):
    deploy, root, _ = fixture(tmp_path, monkeypatch)
    retrieve = load("retrieve_alignment_identifiability_v1")
    monkeypatch.setattr(retrieve, "deployment", deploy)
    if state != "not_started":
        deploy.remote_action(deploy.build_payload("deploy"))
    if state == "running_or_reserved":
        (root / f"{deploy.OUTPUT}-launch-RESERVED.json").touch()
    result = retrieve.collect(root)
    assert result["status"] == state and result["terminal"] is False and result["files"] == {}


@pytest.mark.parametrize("field,replacement", [
    ("cuda_initialized", True), ("model_parameters_loaded", True), ("checkpoint_payloads_loaded", True),
    ("final_data_bytes_read", True), ("private_payloads_emitted", True), ("cpu_only", 1),
    ("outcome_repeats_used", [False]), ("prefix_counts", {"train": 256, "development": 64}),
    ("query_counts", {"train": 4096, "development": 256}), ("source_sha256", {}),
    ("attempt_reservation_sha256", "0" * 64), ("factsets", []),
])
def test_retrieval_rejects_rebound_but_invalid_diagnostic_claims(tmp_path, monkeypatch, field, replacement):
    deploy, retrieve, root, _ = completed_fixture(tmp_path, monkeypatch)
    output = root / deploy.OUTPUT
    result = deploy.read(output / "RESULT.json")
    result[field] = replacement
    write(output / "RESULT.json", result)
    done = deploy.read(output / "DONE.json")
    done["result_sha256"] = deploy.sha(output / "RESULT.json")
    write(output / "DONE.json", done)
    rebind_terminal(deploy, root)
    with pytest.raises(ValueError):
        retrieve.collect(root)


@pytest.mark.parametrize("mutation", ["exit_hash", "done_hash", "source_file", "final", "failed", "pid", "time"])
def test_retrieval_rejects_changed_completion_or_lineage(tmp_path, monkeypatch, mutation):
    deploy, retrieve, root, _ = completed_fixture(tmp_path, monkeypatch)
    if mutation == "exit_hash":
        (root / deploy.OUTPUT / "RESULT.json").write_text("{}")
    elif mutation == "done_hash":
        done_path = root / deploy.OUTPUT / "DONE.json"
        done = deploy.read(done_path)
        done["result_sha256"] = "0" * 64
        write(done_path, done)
        rebind_terminal(deploy, root)
    elif mutation == "source_file":
        changed = root / deploy.SOURCE / "audit_alignment_identifiability_v1.py"
        changed.chmod(0o644)
        changed.write_text("changed")
    elif mutation == "final":
        (root / f"{deploy.EVALUATION}-final-launch-reserved.json").touch()
    elif mutation == "failed":
        write(root / deploy.OUTPUT / "FAILED.json", {"status": "failed"})
        rebind_terminal(deploy, root)
    else:
        path = root / f"{deploy.OUTPUT}-exit.json"
        terminal = deploy.read(path)
        terminal["pid" if mutation == "pid" else "finished"] = -1
        write(path, terminal)
    with pytest.raises(ValueError):
        retrieve.collect(root)


@pytest.mark.parametrize("field", ["prefix", "target_ids", "input_ids", "offsets", "state_dict"])
def test_private_fields_never_transferred_even_if_output_hashes_rebound(tmp_path, monkeypatch, field):
    deploy, retrieve, root, _ = completed_fixture(tmp_path, monkeypatch)
    output = root / deploy.OUTPUT
    result = deploy.read(output / "RESULT.json")
    result["factsets"][0][field] = [123]
    write(output / "RESULT.json", result)
    done = deploy.read(output / "DONE.json")
    done["result_sha256"] = deploy.sha(output / "RESULT.json")
    write(output / "DONE.json", done)
    rebind_terminal(deploy, root)
    with pytest.raises(ValueError, match="private input fields"):
        retrieve.collect(root)


@pytest.mark.parametrize("mutation", ["unexpected_file", "bad_hash", "wrong_kind", "different_existing", "symlink"])
def test_local_install_validates_every_byte_before_writes(tmp_path, monkeypatch, mutation):
    deploy, retrieve, root, _ = completed_fixture(tmp_path, monkeypatch)
    result = copy.deepcopy(retrieve.collect(root))
    destination = tmp_path / "install"
    if mutation == "unexpected_file":
        result["files"]["record-order-v1/prepare/schedule.json"] = next(iter(result["files"].values()))
    elif mutation == "bad_hash":
        next(iter(result["files"].values()))["sha256"] = "0" * 64
    elif mutation == "wrong_kind":
        result["kind"] = "training"
    elif mutation == "different_existing":
        path = destination / deploy.OUTPUT / "RESULT.json"
        path.parent.mkdir(parents=True)
        path.write_text("preserve me")
    else:
        destination.mkdir()
        target = tmp_path / "outside"
        target.mkdir()
        (destination / deploy.OUTPUT).symlink_to(target, target_is_directory=True)
    with pytest.raises(ValueError):
        retrieve.install_bundle(result, destination)
    assert not (destination / f"{deploy.OUTPUT}-complete-transfer.json").exists()
    assert not (destination / f"{deploy.OUTPUT}-launch.json").exists()


def test_rendered_collector_runs_without_local_imports_or_network(tmp_path, monkeypatch):
    deploy, retrieve, root, _ = completed_fixture(tmp_path, monkeypatch)
    monkeypatch.setattr(deploy, "verify_machine", load("deploy_alignment_identifiability_v1").verify_machine)
    script = retrieve.remote_script()
    compile(script, "rendered-collector", "exec")
    definitions = script.rsplit("\nprint(json.dumps(collect(", 1)[0]
    namespace = {}
    exec(definitions, namespace)
    namespace["verify_machine"] = lambda: None
    namespace["deployment"].verify_machine = lambda: None
    result = namespace["collect"](root)
    assert result["complete"] is True and result["status"] == "complete"


def test_nonzero_admission_exit_is_preserved_without_synthetic_result(tmp_path, monkeypatch):
    deploy, retrieve, root, _ = completed_fixture(tmp_path, monkeypatch, failed=True)
    for path in (root / deploy.OUTPUT).iterdir():
        path.unlink()
    (root / deploy.OUTPUT).rmdir()
    terminal_path = root / f"{deploy.OUTPUT}-exit.json"
    terminal = deploy.read(terminal_path)
    terminal["artifact_sha256"] = {}
    write(terminal_path, terminal)
    result = retrieve.collect(root)
    assert result["status"] == "admission_failed" and result["complete"] is False
    assert not any(name.startswith(deploy.OUTPUT + "/") for name in result["files"])
    terminal["command"] = ["unrelated"]
    write(terminal_path, terminal)
    with pytest.raises(ValueError, match="proof binding"):
        retrieve.collect(root)


@pytest.mark.parametrize("mutation", ["manifest", "result_binding"])
def test_local_install_rejects_rebound_unpinned_metadata_before_write(tmp_path, monkeypatch, mutation):
    deploy, retrieve, root, _ = completed_fixture(tmp_path, monkeypatch)
    result = copy.deepcopy(retrieve.collect(root))
    name = f"{deploy.SOURCE}/deployment-manifest.json" if mutation == "manifest" else f"{deploy.OUTPUT}/DONE.json"
    value = json.loads(base64.b64decode(result["files"][name]["base64"]))
    if mutation == "manifest":
        value["files"] = {}
    else:
        value["result_sha256"] = "0" * 64
    raw = (json.dumps(value, sort_keys=True) + "\n").encode()
    result["files"][name] = {"base64": base64.b64encode(raw).decode(), "bytes": len(raw),
                              "sha256": deploy.hashlib.sha256(raw).hexdigest()}
    destination = tmp_path / "install-invalid"
    with pytest.raises(ValueError):
        retrieve.install_bundle(result, destination)
    assert not destination.exists()
