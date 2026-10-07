from __future__ import annotations

import base64
from contextlib import redirect_stdout
import copy
import fcntl
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import sys
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest


HERE = Path(__file__).resolve().parent


def load(name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, HERE / (name + ".py"))
    assert spec and spec.loader
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def fixture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    deploy = load("deploy_completed_expanded_facts_audits_v1")
    retrieve = load("retrieve_completed_expanded_facts_audits_v1")
    root, local = tmp_path / "host", tmp_path / "local"
    root.mkdir()
    local.mkdir()
    machine_id = b"synthetic-original-host\n"
    original_read_bytes = Path.read_bytes
    def read_bytes(path):
        return machine_id if str(path) == "/etc/machine-id" else original_read_bytes(path)
    monkeypatch.setattr(Path, "read_bytes", read_bytes)
    monkeypatch.setattr(deploy, "MACHINE_ID_SHA256", hashlib.sha256(machine_id).hexdigest())
    monkeypatch.setattr(deploy, "ROOT", str(root))
    monkeypatch.setattr(deploy, "HERE", local)
    for name in deploy.FILES:
        (local / name).write_text("def terminal_evaluation(root): return {}\ndef verify_audit_source(root): return {}\n")
    files = {name: sha(local / name) for name in deploy.FILES}
    manifest = "deployment-manifest-completed-expanded-facts-audits-v1.json"
    write(local / manifest, {"version": deploy.SOURCE, "files": files})
    for value in (deploy, retrieve):
        monkeypatch.setattr(value, "FILES", files)
        monkeypatch.setattr(value, "MANIFEST_SHA", sha(local / manifest))
    eval_manifest = root / "expanded-facts-evaluation-src-v1/deployment-manifest.json"
    write(eval_manifest, {"version": "expanded-facts-evaluation-src-v1", "files": {}})
    for value in (deploy, retrieve):
        monkeypatch.setattr(value, "EVALUATION_MANIFEST_SHA", sha(eval_manifest))
    training = root / "expanded-facts-src-v1/deployment-manifest.json"
    training.parent.mkdir()
    training.write_bytes((HERE / "deployment-manifest-expanded-facts-v1.json").read_bytes())
    done = root / retrieve.EVALUATION / "development/DONE.json"
    config = root / "expanded-facts-v1/config.json"
    config.parent.mkdir()
    write(config, {"candidate": "expanded-facts-v1", "updates": 512})
    for value in (deploy, retrieve):
        monkeypatch.setattr(value, "TRAIN_CONFIG_SHA", sha(config))
    train_done = root / "expanded-facts-v1/train/DONE.json"
    checkpoints = {f"step-{step:05d}.pt": str(index) * 64
                   for index, step in enumerate((0, 128, 256, 384, 512))}
    write(train_done, {"checkpoint_sha256": checkpoints})
    for value in (deploy, retrieve):
        monkeypatch.setattr(value, "TRAIN_DONE_SHA", sha(train_done))
        monkeypatch.setattr(value, "TRAIN_CHECKPOINT_SHA", checkpoints)
    write(done, {"raw_rows": 3840, "exit_code": 2})
    terminal = {"stage": "development", "exit_code": 2, "done_sha256": sha(done)}
    write(root / f"{retrieve.EVALUATION}-development-exit.json", terminal)
    write(root / f"{retrieve.EVALUATION}-development-supervisor.json", {
        "status": "development_rejected", "phase": "development", "campaign": retrieve.EVALUATION,
        "source_version": "expanded-facts-evaluation-src-v1",
        "evaluation_source_manifest_sha256": deploy.EVALUATION_MANIFEST_SHA,
        "training_source_manifest_sha256": deploy.TRAINING_MANIFEST_SHA,
        "verified_training": {"candidate": "expanded-facts-v1", "config_sha256": sha(config),
                              "train_done_sha256": sha(train_done), "checkpoint_sha256": checkpoints},
        "completed": [terminal],
    })
    return deploy, retrieve, root


def execute_remote(deploy, payload):
    output = io.StringIO()
    with redirect_stdout(output):
        exec(compile(deploy.render_remote(payload), "generated_cpu_deployer", "exec"), {"__name__": "__main__"})
    return json.loads(output.getvalue())


def capture_launch(root: Path, monkeypatch: pytest.MonkeyPatch, *, fail: bool = False):
    calls = []
    def popen(command, **kwargs):
        with (root / "h100-campaign.lock").open("a+") as lock:
            with pytest.raises(BlockingIOError):
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        fd = int(kwargs["env"]["EXPANDED_FACTS_LOCK_FD"])
        assert kwargs["pass_fds"] == (fd,)
        assert os.fstat(fd).st_ino == (root / "h100-campaign.lock").stat().st_ino
        assert kwargs["env"]["CUDA_VISIBLE_DEVICES"] == ""
        calls.append((command, kwargs))
        if fail:
            raise OSError("fixture spawn failure")
        return SimpleNamespace(pid=4242)
    monkeypatch.setattr(subprocess, "Popen", popen)
    return calls


def completed_fixture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    deploy, retrieve, root = fixture(tmp_path, monkeypatch)
    execute_remote(deploy, deploy.build_payload("deploy"))
    capture_launch(root, monkeypatch)
    execute_remote(deploy, deploy.build_payload("launch"))
    for index, (task, name) in enumerate(zip(
            ("tokenizer-checkpoints", "decode"), deploy.FILES, strict=True)):
        launch = {"pid": 100 + index, "started": 10.0 + index * 10,
                  "command": [str(root / "runtime-v2/bin/python"), "-u", str(root / deploy.SOURCE / name)]}
        write(root / deploy.RUN / f"{task}-launch.json", launch)
        write(root / deploy.RUN / f"{task}-exit.json", {
            "pid": launch["pid"], "started": launch["started"], "finished": launch["started"] + 5, "exit_code": 0})
    write(root / deploy.RUN / "DONE.json", {"finished": 26.0, "exit_code": 0,
                                          "tasks": ["tokenizer-checkpoints", "decode"]})
    for phase in ("completed-cpu-audits", "generated-token-decode-audit"):
        write(root / retrieve.AUDITS / f"{phase}-RESERVED.json", {"status": "reserved"})
    augmentation = {"schema_version": "scale72-expanded-facts-preparation-rehash/v1",
                    "validation_passed": True, "private_arrays_rehashed_on_original_host": True,
                    "private_arrays_transferred": False, "private_arrays_emitted": False,
                    "record_order_augmentations_sha256": "a" * 64}
    for name, schema in (
        ("development-tokenizer-audit.json", "scale72-expanded-facts-development-tokenizer-audit/v1"),
        ("checkpoint-hash-validation.json", "scale72-expanded-facts-checkpoint-hash-validation/v1"),
        ("completed-cpu-audits.json", "scale72-expanded-facts-completed-cpu-audits/v1"),
        ("generated-token-decode-audit.json", "scale72-expanded-facts-generated-token-decode-audit/v1"),
    ):
        phase = "generated-token-decode-audit" if name.startswith("generated-token") else "completed-cpu-audits"
        record = {
            "schema_version": schema, "validation_passed": True, "cpu_only": True,
            "campaign": retrieve.EVALUATION, "source_version": deploy.SOURCE,
            "source_manifest_sha256": deploy.MANIFEST_SHA, "audit_source_sha256": deploy.FILES,
            "attempt_reservation_sha256": sha(root / retrieve.AUDITS / f"{phase}-RESERVED.json"),
            "expanded_training_preparation_validation": augmentation, "final_data_bytes_read": False,
            "final_completed": False, "final_supervisor_sha256": None,
        }
        if name == "completed-cpu-audits.json":
            record.update({
                "tokenizer_audit_sha256": sha(root / retrieve.AUDITS / "development-tokenizer-audit.json"),
                "checkpoint_hash_audit_sha256": sha(root / retrieve.AUDITS / "checkpoint-hash-validation.json"),
                "evaluation_source_manifest_sha256": deploy.EVALUATION_MANIFEST_SHA,
                "training_source_manifest_sha256": deploy.TRAINING_MANIFEST_SHA,
            })
        if name == "generated-token-decode-audit.json":
            record["artifact_sha256"] = {"completed_cpu_audits": sha(root / retrieve.AUDITS / "completed-cpu-audits.json")}
        write(root / retrieve.AUDITS / name, record)
    return deploy, retrieve, root


def test_local_payload_has_only_two_frozen_auditors(tmp_path, monkeypatch):
    value, _, _ = fixture(tmp_path, monkeypatch)
    payload = value.build_payload("deploy")
    assert set(payload["source"]) == set(value.FILES)
    for name, encoded in payload["source"].items():
        assert hashlib.sha256(base64.b64decode(encoded)).hexdigest() == value.FILES[name]
    assert "source" not in value.build_payload("launch")
    compile(value.render_remote(payload), "generated", "exec")
    assert value.transfer.HOST == "ubuntu@209.20.157.40"


def test_deploy_is_exclusive_and_launch_reserves_exact_sequence(tmp_path, monkeypatch):
    deploy, _, root = fixture(tmp_path, monkeypatch)
    result = execute_remote(deploy, deploy.build_payload("deploy"))
    assert result["manifest_sha256"] == deploy.MANIFEST_SHA and result["audits_launched"] is False
    assert {path.name for path in (root / deploy.SOURCE).iterdir()} == set(deploy.FILES) | {"deployment-manifest.json"}
    assert all(path.stat().st_mode & 0o222 == 0 for path in (root / deploy.SOURCE).iterdir())
    with pytest.raises(FileExistsError):
        execute_remote(deploy, deploy.build_payload("deploy"))
    calls = capture_launch(root, monkeypatch)
    result = execute_remote(deploy, deploy.build_payload("launch"))
    assert result["pid"] == 4242 and result["cpu_only"] is True
    assert len(calls) == 1
    assert (root / deploy.RUN / "RESERVED.json").is_file()
    compile((root / deploy.RUN / "runner.py").read_text(), "rendered_runner", "exec")
    with pytest.raises(FileExistsError):
        execute_remote(deploy, deploy.build_payload("launch"))
    assert len(calls) == 1


@pytest.mark.parametrize("phase", ["deploy", "launch"])
def test_wrong_host_refuses_before_lock_or_source_mutation(tmp_path, monkeypatch, phase):
    deploy, _, root = fixture(tmp_path, monkeypatch)
    payload = deploy.build_payload(phase)
    original_files = {str(path): path.read_bytes() for path in root.rglob("*") if path.is_file()}
    monkeypatch.setattr(deploy, "MACHINE_ID_SHA256", "0" * 64)
    with pytest.raises(ValueError, match="requires the original host"):
        execute_remote(deploy, payload)
    assert not (root / "h100-campaign.lock").exists()
    assert not (root / deploy.SOURCE).exists()
    assert not (root / deploy.RUN).exists()
    assert original_files == {str(path): path.read_bytes() for path in root.rglob("*") if path.is_file()}


@pytest.mark.parametrize("mutation", ["nonterminal", "manifest", "training", "exit", "bool_exit", "final",
                                      "candidate", "config", "train_done"])
def test_admission_refuses_before_any_source_or_run_write(tmp_path, monkeypatch, mutation):
    deploy, retrieve, root = fixture(tmp_path, monkeypatch)
    path = root / f"{retrieve.EVALUATION}-development-supervisor.json"
    record = json.loads(path.read_text())
    if mutation == "nonterminal":
        record["status"] = "running"
    elif mutation == "manifest":
        record["evaluation_source_manifest_sha256"] = "0" * 64
    elif mutation == "training":
        record["training_source_manifest_sha256"] = "0" * 64
    elif mutation == "candidate":
        record["verified_training"]["candidate"] = "attention-response-v1"
    elif mutation in {"config", "train_done"}:
        target = root / "expanded-facts-v1" / ("config.json" if mutation == "config" else "train/DONE.json")
        write(target, {"changed": True})
    elif mutation in {"exit", "bool_exit"}:
        record["completed"][0]["exit_code"] = 1 if mutation == "exit" else False
        write(root / f"{retrieve.EVALUATION}-development-exit.json", record["completed"][0])
    else:
        write(root / f"{retrieve.EVALUATION}-final-launch-reserved.json", {"started": True})
    write(path, record)
    with pytest.raises(ValueError):
        execute_remote(deploy, deploy.build_payload("deploy"))
    assert not (root / deploy.SOURCE).exists() and not (root / deploy.RUN).exists()


def test_campaign_lock_blocks_mutation(tmp_path, monkeypatch):
    deploy, _, root = fixture(tmp_path, monkeypatch)
    with (root / "h100-campaign.lock").open("a+") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(BlockingIOError):
            execute_remote(deploy, deploy.build_payload("deploy"))
    assert not (root / deploy.SOURCE).exists()


@pytest.mark.parametrize("mutation", ["bytes", "manifest", "files", "private", "phase"])
def test_payload_tamper_refused_without_deploy(tmp_path, monkeypatch, mutation):
    deploy, _, root = fixture(tmp_path, monkeypatch)
    payload = deploy.build_payload("deploy")
    if mutation == "bytes":
        payload["source"][next(iter(deploy.FILES))] = base64.b64encode(b"changed").decode()
    elif mutation == "manifest":
        payload["manifest_sha256"] = "0" * 64
    elif mutation == "files":
        payload["files"] = {}
    elif mutation == "private":
        payload["source"]["checkpoint.pt"] = base64.b64encode(b"private").decode()
    else:
        payload["phase"] = "final"
    with pytest.raises(ValueError):
        execute_remote(deploy, payload)
    assert not (root / deploy.SOURCE).exists()


@pytest.mark.parametrize("failure", [None, "first", "second", "spawn"])
def test_rendered_runner_executes_cpu_phases_in_order_and_never_retries(tmp_path, monkeypatch, failure):
    deploy, _, root = fixture(tmp_path, monkeypatch)
    execute_remote(deploy, deploy.build_payload("deploy"))
    capture_launch(root, monkeypatch)
    execute_remote(deploy, deploy.build_payload("launch"))
    calls = []
    def popen(command, **kwargs):
        assert kwargs["env"]["CUDA_VISIBLE_DEVICES"] == ""
        assert kwargs["env"]["HF_HUB_OFFLINE"] == kwargs["env"]["TRANSFORMERS_OFFLINE"] == "1"
        fd = int(kwargs["env"]["EXPANDED_FACTS_LOCK_FD"])
        assert kwargs["pass_fds"] == (fd,)
        with (root / "h100-campaign.lock").open("a+") as probe:
            with pytest.raises(BlockingIOError):
                fcntl.flock(probe.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        calls.append(command)
        if failure == "spawn":
            raise OSError("fixture spawn")
        code = 1 if failure == ("first" if len(calls) == 1 else "second") else 0
        return SimpleNamespace(pid=100 + len(calls), wait=lambda: code)
    monkeypatch.setattr(subprocess, "Popen", popen)
    source = (root / deploy.RUN / "runner.py").read_text()
    def execute_runner():
        with (root / "h100-campaign.lock").open("a+") as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            monkeypatch.setenv("EXPANDED_FACTS_LOCK_FD", str(lock.fileno()))
            exec(compile(source, "cpu_wrapper_fixture", "exec"), {"__name__": "__main__"})
    if failure:
        with pytest.raises((SystemExit, OSError)):
            execute_runner()
        assert (root / deploy.RUN / "FAILED.json").exists()
        assert not (root / deploy.RUN / "DONE.json").exists()
    else:
        execute_runner()
        assert json.loads((root / deploy.RUN / "DONE.json").read_text())["tasks"] == ["tokenizer-checkpoints", "decode"]
    assert len(calls) == (1 if failure in {"first", "spawn"} else 2)
    assert [Path(command[-1]).name for command in calls] == list(deploy.FILES)[:len(calls)]


def test_ambiguous_client_failure_preserves_reservation_and_refuses_retry(tmp_path, monkeypatch):
    deploy, _, _ = fixture(tmp_path, monkeypatch)
    calls = []
    def fail(script):
        calls.append(script)
        raise RuntimeError("fixture connection lost")
    monkeypatch.setattr(deploy.transfer, "run_remote", fail)
    with pytest.raises(RuntimeError, match="connection lost"):
        deploy.main(["deploy"])
    failure = deploy.HERE / "remote-evidence/completed-expanded-facts-audits-v1-deploy-client-FAILED.json"
    assert json.loads(failure.read_text())["remote_state_must_be_inspected"] is True
    with pytest.raises(FileExistsError):
        deploy.main(["deploy"])
    assert len(calls) == 1


def test_incomplete_retrieval_returns_kind_and_no_files(tmp_path, monkeypatch):
    _, retrieve, root = fixture(tmp_path, monkeypatch)
    result = retrieve.collect(root)
    assert result["kind"] == "completed_cpu_audits"
    assert result["complete"] is False and result["files"] == {}


def test_complete_retrieval_installs_metadata_immutably_and_records_kind(tmp_path, monkeypatch):
    _, retrieve, root = completed_fixture(tmp_path, monkeypatch)
    result = retrieve.collect(root)
    assert result["complete"] is True and result["kind"] == "completed_cpu_audits"
    assert set(result["files"]) == retrieve.ALLOWED
    assert len(retrieve.ALLOWED) == 15
    assert not any(name.endswith((".pt", ".jsonl", ".safetensors")) or "/prepare/" in name for name in retrieve.ALLOWED)
    monkeypatch.setattr(retrieve.transfer, "REMOTE_ROOT", str(root))
    evidence = tmp_path / "evidence"
    path = retrieve.transfer.install_bundle(result, evidence, retrieve.ALLOWED, "transfer.json", Path(retrieve.__file__))
    receipt = json.loads(path.read_text())
    assert receipt["kind"] == "completed_cpu_audits" and receipt["private_training_arrays_transferred"] is False
    before = path.read_bytes()
    retrieve.transfer.install_bundle(result, evidence, retrieve.ALLOWED, "transfer.json", Path(retrieve.__file__))
    assert path.read_bytes() == before
    (evidence / next(iter(retrieve.ALLOWED))).write_bytes(b"preserve existing")
    with pytest.raises(ValueError, match="preserve different existing"):
        retrieve.transfer.install_bundle(result, evidence, retrieve.ALLOWED, "transfer.json", Path(retrieve.__file__))


@pytest.mark.parametrize("mutation", ["missing_exit", "failed", "bool_exit", "sequence", "command", "source",
                                      "proof", "augmentation", "final", "link", "runner", "candidate", "config", "train_done"])
def test_completed_retrieval_refuses_invalid_evidence(tmp_path, monkeypatch, mutation):
    deploy, retrieve, root = completed_fixture(tmp_path, monkeypatch)
    path = root / deploy.RUN / "decode-exit.json"
    if mutation == "missing_exit":
        path.unlink()
    elif mutation == "failed":
        write(root / deploy.RUN / "FAILED.json", {"failed": True})
    elif mutation in {"bool_exit", "sequence"}:
        record = json.loads(path.read_text())
        record["exit_code" if mutation == "bool_exit" else "started"] = False if mutation == "bool_exit" else 1.0
        write(path, record)
    elif mutation == "command":
        path = root / deploy.RUN / "decode-launch.json"
        record = json.loads(path.read_text())
        record["command"] = ["unexpected"]
        write(path, record)
    elif mutation == "source":
        path = root / deploy.SOURCE / next(iter(deploy.FILES))
        path.chmod(0o644)
        path.write_text("changed")
    elif mutation == "candidate":
        path = root / f"{retrieve.EVALUATION}-development-supervisor.json"
        record = json.loads(path.read_text())
        record["verified_training"]["candidate"] = "attention-response-v1"
        write(path, record)
    elif mutation in {"config", "train_done"}:
        target = root / "expanded-facts-v1" / ("config.json" if mutation == "config" else "train/DONE.json")
        write(target, {"changed": True})
    elif mutation in {"proof", "augmentation", "link"}:
        path = root / retrieve.AUDITS / "completed-cpu-audits.json"
        record = json.loads(path.read_text())
        if mutation == "proof":
            record["validation_passed"] = False
        elif mutation == "augmentation":
            record["expanded_training_preparation_validation"]["private_arrays_transferred"] = True
        else:
            record["checkpoint_hash_audit_sha256"] = "0" * 64
        write(path, record)
    elif mutation == "final":
        write(root / f"{retrieve.EVALUATION}-final-launch-reserved.json", {"started": True})
    else:
        path = root / deploy.RUN / "runner.py"
        path.write_bytes(path.read_bytes() + b"# changed\n")
    with pytest.raises(ValueError):
        retrieve.collect(root)


def test_collection_detects_evidence_change_during_bundle(tmp_path, monkeypatch):
    _, retrieve, root = completed_fixture(tmp_path, monkeypatch)
    original = retrieve.transfer.bundle_files
    def mutate(root, allowed):
        bundle = original(root, allowed)
        path = root / retrieve.AUDITS / "completed-cpu-audits.json"
        path.write_bytes(path.read_bytes() + b"\n")
        return bundle
    monkeypatch.setattr(retrieve.transfer, "bundle_files", mutate)
    with pytest.raises(ValueError, match="changed during retrieval"):
        retrieve.collect(root)


def test_rendered_collector_executes_with_required_sys_import_and_kind(tmp_path, monkeypatch):
    _, retrieve, root = completed_fixture(tmp_path, monkeypatch)
    monkeypatch.setattr(retrieve.transfer, "REMOTE_ROOT", str(root))
    # The generated collector includes transport helpers but must never invoke SSH.
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=0, stdout="fixture hardware", stderr=""))
    script = retrieve.remote_script()
    remote = ModuleType("record_order_rendered_cpu_collector")
    monkeypatch.setitem(sys.modules, remote.__name__, remote)
    remote.__dict__["__file__"] = str(HERE / "retrieve_record_order_training_v1.py")
    output = io.StringIO()
    with redirect_stdout(output):
        exec(compile(script, "generated_cpu_collector", "exec"), remote.__dict__)
    result = json.loads(output.getvalue())
    assert result["kind"] == "completed_cpu_audits" and result["complete"] is True
    assert set(result["files"]) == retrieve.ALLOWED


def test_transfer_rejects_extra_private_file_before_any_local_write(tmp_path, monkeypatch):
    _, retrieve, root = completed_fixture(tmp_path, monkeypatch)
    result = copy.deepcopy(retrieve.collect(root))
    result["files"]["expanded-facts-v1/train/checkpoints/step-00000.pt"] = {
        "base64": base64.b64encode(b"private").decode(), "sha256": hashlib.sha256(b"private").hexdigest(), "bytes": 7}
    monkeypatch.setattr(retrieve.transfer, "REMOTE_ROOT", str(root))
    evidence = tmp_path / "evidence"
    with pytest.raises(ValueError, match="non-allowlisted"):
        retrieve.transfer.install_bundle(result, evidence, retrieve.ALLOWED, "transfer.json", Path(retrieve.__file__))
    assert not evidence.exists()


@pytest.mark.parametrize("pin", ["MANIFEST_SHA", "EVALUATION_MANIFEST_SHA", "TRAIN_DONE_SHA",
                                  "TRAIN_CHECKPOINT_SHA", "FILES"])
def test_unresolved_pins_refuse_before_host_io_and_network(tmp_path, monkeypatch, pin):
    deploy, retrieve, root = fixture(tmp_path, monkeypatch)
    for value in (deploy, retrieve):
        monkeypatch.setattr(value, pin, {name: None for name in value.FILES} if pin == "FILES" else None)
        with pytest.raises(ValueError, match="pins are unresolved"):
            value.require_pins()
    monkeypatch.setattr(deploy.transfer, "run_remote", lambda code: pytest.fail("unresolved phase attempted SSH"))
    for phase in ("deploy", "launch"):
        with pytest.raises(ValueError, match="pins are unresolved"):
            deploy.main([phase])
    with pytest.raises(ValueError, match="pins are unresolved"):
        retrieve.main()
    with pytest.raises(ValueError, match="pins are unresolved"):
        deploy.remote_action({"phase": "deploy"})
    with pytest.raises(ValueError, match="pins are unresolved"):
        retrieve.collect(root)
    assert not (root / "h100-campaign.lock").exists()
    assert not (root / deploy.SOURCE).exists()
    assert not (deploy.HERE / "remote-evidence").exists()


def test_actual_training_and_frozen_cpu_source_pins():
    deploy = load("deploy_completed_expanded_facts_audits_v1")
    retrieve = load("retrieve_completed_expanded_facts_audits_v1")
    for value in (deploy, retrieve):
        assert value.TRAINING_MANIFEST_SHA == sha(HERE / "deployment-manifest-expanded-facts-v1.json")
        evidence = HERE / "remote-evidence/expanded-facts-v1"
        assert value.TRAIN_CONFIG_SHA == sha(evidence / "config.json")
        assert value.TRAIN_DONE_SHA == sha(evidence / "train/DONE.json")
        assert value.EVALUATION_MANIFEST_SHA == sha(HERE / "deployment-manifest-expanded-facts-evaluation-v1.json")
        assert value.TRAIN_CHECKPOINT_SHA == json.loads((evidence / "train/DONE.json").read_text())["checkpoint_sha256"]
        manifest_path = HERE / "deployment-manifest-completed-expanded-facts-audits-v1.json"
        assert value.MANIFEST_SHA == sha(manifest_path)
        assert json.loads(manifest_path.read_text()) == {"version": value.SOURCE, "files": value.FILES}
        assert set(value.TRAIN_CHECKPOINT_SHA) == {f"step-{step:05d}.pt" for step in (0, 128, 256, 384, 512)}
        assert all(pin == sha(HERE / name) for name, pin in value.FILES.items())
        value.require_pins()


@pytest.mark.parametrize("artifact", ["train_done", "checkpoint_map"])
def test_coherent_training_rebinding_is_refused(tmp_path, monkeypatch, artifact):
    deploy, retrieve, root = fixture(tmp_path, monkeypatch)
    done = root / "expanded-facts-v1/train/DONE.json"
    record = json.loads(done.read_text())
    if artifact == "checkpoint_map":
        record["checkpoint_sha256"]["step-00128.pt"] = "a" * 64
    else:
        record["unknown_revision"] = True
    write(done, record)
    supervisor = root / f"{retrieve.EVALUATION}-development-supervisor.json"
    receipt = json.loads(supervisor.read_text())
    receipt["verified_training"]["train_done_sha256"] = sha(done)
    receipt["verified_training"]["checkpoint_sha256"] = record["checkpoint_sha256"]
    write(supervisor, receipt)
    payload = deploy.build_payload("deploy")
    with pytest.raises(ValueError, match="terminal evaluation evidence"):
        execute_remote(deploy, payload)
    assert not (root / deploy.SOURCE).exists()


def test_completed_retrieval_never_reads_unapproved_raw_logs(tmp_path, monkeypatch):
    _, retrieve, root = completed_fixture(tmp_path, monkeypatch)
    for name in ("runner.log", "tokenizer-checkpoints.log", "decode.log"):
        (root / retrieve.RUN / name).write_text("PRIVATE-TRAINING-PREFIX-WOULD-LEAK")
    original = Path.read_text
    def forbid_log_read(path, *args, **kwargs):
        if path.suffix == ".log":
            pytest.fail("read an unapproved log")
        return original(path, *args, **kwargs)
    monkeypatch.setattr(Path, "read_text", forbid_log_read)
    result = retrieve.collect(root)
    assert result["logs"] == {} and result["logs_transferred"] is False
    assert "PRIVATE-TRAINING-PREFIX" not in json.dumps(result)


@pytest.mark.parametrize("field", ["prefix", "base_id", "generated_ids", "permutation", "state_dict", "error"])
def test_allowed_filename_cannot_hide_private_payload(tmp_path, monkeypatch, field):
    _, retrieve, root = completed_fixture(tmp_path, monkeypatch)
    result = retrieve.collect(root)
    name = f"{retrieve.AUDITS}/checkpoint-hash-validation.json"
    path = root / name
    record = json.loads(path.read_text())
    record["nested"] = {field: "private-fixture-value"}
    raw = json.dumps(record).encode()
    result["files"][name] = {"base64": base64.b64encode(raw).decode(), "sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw)}
    with pytest.raises(ValueError, match="private payload"):
        retrieve.verify_received_metadata(result)
    # The same recursive check runs before remote collection bundles a file.
    write(path, record)
    with pytest.raises(ValueError, match="private payload"):
        retrieve.metadata_only(retrieve.transfer.read_json(root, name))


def test_public_eos_scalar_metadata_and_prior_actual_proofs_remain_compatible():
    value = load("retrieve_completed_expanded_facts_audits_v1")
    value.metadata_only({"terminal_eos_ids": [151645, 151643], "supervised_eos_id": 151645})
    prior = HERE / "remote-evidence/record-order-evaluation-v2/audits-v2"
    for name in ("development-tokenizer-audit.json", "checkpoint-hash-validation.json",
                 "completed-cpu-audits.json", "generated-token-decode-audit.json"):
        value.metadata_only(json.loads((prior / name).read_text()))


def test_retrieval_rechecks_training_config_after_bundling(tmp_path, monkeypatch):
    _, retrieve, root = completed_fixture(tmp_path, monkeypatch)
    original = retrieve.transfer.bundle_files
    def mutate(actual_root, allowed):
        result = original(actual_root, allowed)
        path = actual_root / "expanded-facts-v1/config.json"
        path.write_bytes(path.read_bytes() + b" ")
        return result
    monkeypatch.setattr(retrieve.transfer, "bundle_files", mutate)
    with pytest.raises(ValueError, match="changed during retrieval"):
        retrieve.collect(root)


@pytest.mark.parametrize("change", ["missing", "extra"])
def test_source_inventory_cannot_drop_unresolved_pins(tmp_path, monkeypatch, change):
    deploy, retrieve, _ = fixture(tmp_path, monkeypatch)
    for value in (deploy, retrieve):
        files = dict(value.FILES)
        if change == "missing":
            files.pop(next(iter(files)))
        else:
            files["extra.py"] = "a" * 64
        monkeypatch.setattr(value, "FILES", files)
        with pytest.raises(ValueError, match="pins are unresolved"):
            value.require_pins()
