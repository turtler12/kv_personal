from __future__ import annotations

import base64
from contextlib import redirect_stdout
import copy
import fcntl
import hashlib
import importlib.util
import io
import json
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
    deploy = load("deploy_completed_record_order_audits_v1")
    retrieve = load("retrieve_completed_record_order_audits_v1")
    root, local = tmp_path / "host", tmp_path / "local"
    root.mkdir()
    local.mkdir()
    monkeypatch.setattr(deploy, "ROOT", str(root))
    monkeypatch.setattr(deploy, "HERE", local)
    for name in deploy.FILES:
        (local / name).write_bytes((HERE / name).read_bytes())
    manifest = "deployment-manifest-completed-record-order-audits-v1.json"
    (local / manifest).write_bytes((HERE / manifest).read_bytes())
    for directory, source in (
        ("record-order-evaluation-src-v1", HERE / "deployment-manifest-record-order-evaluation-v1.json"),
        ("record-order-src-v1", HERE / "remote-evidence/record-order-src-v1/deployment-manifest.json"),
    ):
        (root / directory).mkdir()
        (root / directory / "deployment-manifest.json").write_bytes(source.read_bytes())
    done = root / retrieve.EVALUATION / "development/DONE.json"
    config = root / "record-order-v1/config.json"
    config.parent.mkdir()
    config.write_bytes((HERE / "remote-evidence/record-order-v1/config.json").read_bytes())
    train_done = root / "record-order-v1/train/DONE.json"
    write(train_done, {"fixture": "completed train"})
    write(done, {"raw_rows": 3840, "exit_code": 2})
    terminal = {"stage": "development", "exit_code": 2, "done_sha256": sha(done)}
    write(root / f"{retrieve.EVALUATION}-development-exit.json", terminal)
    write(root / f"{retrieve.EVALUATION}-development-supervisor.json", {
        "status": "development_rejected", "phase": "development", "campaign": retrieve.EVALUATION,
        "source_version": "record-order-evaluation-src-v1",
        "evaluation_source_manifest_sha256": deploy.EVALUATION_MANIFEST_SHA,
        "training_source_manifest_sha256": deploy.TRAINING_MANIFEST_SHA,
        "verified_training": {"candidate": "record-order-v1", "config_sha256": sha(config),
                              "train_done_sha256": sha(train_done)},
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
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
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
    augmentation = {"validation_passed": True, "private_arrays_rehashed_on_original_host": True,
                    "private_arrays_transferred": False, "private_arrays_emitted": False,
                    "record_order_augmentations_sha256": "a" * 64}
    for name, schema in (
        ("development-tokenizer-audit.json", "scale72-record-order-development-tokenizer-audit/v1"),
        ("checkpoint-hash-validation.json", "scale72-record-order-checkpoint-hash-validation/v1"),
        ("completed-cpu-audits.json", "scale72-record-order-completed-cpu-audits/v1"),
        ("generated-token-decode-audit.json", "scale72-record-order-generated-token-decode-audit/v1"),
    ):
        phase = "generated-token-decode-audit" if name.startswith("generated-token") else "completed-cpu-audits"
        record = {
            "schema_version": schema, "validation_passed": True, "cpu_only": True,
            "campaign": retrieve.EVALUATION, "source_version": deploy.SOURCE,
            "source_manifest_sha256": deploy.MANIFEST_SHA, "audit_source_sha256": deploy.FILES,
            "attempt_reservation_sha256": sha(root / retrieve.AUDITS / f"{phase}-RESERVED.json"),
            "record_order_augmentation_validation": augmentation, "final_data_bytes_read": False,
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


def test_local_payload_has_only_two_frozen_auditors():
    value = load("deploy_completed_record_order_audits_v1")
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
        target = root / "record-order-v1" / ("config.json" if mutation == "config" else "train/DONE.json")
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
        calls.append(command)
        if failure == "spawn":
            raise OSError("fixture spawn")
        code = 1 if failure == ("first" if len(calls) == 1 else "second") else 0
        return SimpleNamespace(pid=100 + len(calls), wait=lambda: code)
    monkeypatch.setattr(subprocess, "Popen", popen)
    source = (root / deploy.RUN / "runner.py").read_text()
    if failure:
        with pytest.raises((SystemExit, OSError)):
            exec(compile(source, "cpu_wrapper_fixture", "exec"), {"__name__": "__main__"})
        assert (root / deploy.RUN / "FAILED.json").exists()
        assert not (root / deploy.RUN / "DONE.json").exists()
    else:
        exec(compile(source, "cpu_wrapper_fixture", "exec"), {"__name__": "__main__"})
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
    failure = deploy.HERE / "remote-evidence/completed-record-order-audits-v1-deploy-client-FAILED.json"
    assert json.loads(failure.read_text())["remote_state_must_be_inspected"] is True
    with pytest.raises(FileExistsError):
        deploy.main(["deploy"])
    assert len(calls) == 1


def test_incomplete_retrieval_returns_kind_and_no_files(tmp_path):
    retrieve = load("retrieve_completed_record_order_audits_v1")
    result = retrieve.collect(tmp_path)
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
        target = root / "record-order-v1" / ("config.json" if mutation == "config" else "train/DONE.json")
        write(target, {"changed": True})
    elif mutation in {"proof", "augmentation", "link"}:
        path = root / retrieve.AUDITS / "completed-cpu-audits.json"
        record = json.loads(path.read_text())
        if mutation == "proof":
            record["validation_passed"] = False
        elif mutation == "augmentation":
            record["record_order_augmentation_validation"]["private_arrays_transferred"] = True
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
    result["files"]["record-order-v1/train/checkpoints/step-00000.pt"] = {
        "base64": base64.b64encode(b"private").decode(), "sha256": hashlib.sha256(b"private").hexdigest(), "bytes": 7}
    monkeypatch.setattr(retrieve.transfer, "REMOTE_ROOT", str(root))
    evidence = tmp_path / "evidence"
    with pytest.raises(ValueError, match="non-allowlisted"):
        retrieve.transfer.install_bundle(result, evidence, retrieve.ALLOWED, "transfer.json", Path(retrieve.__file__))
    assert not evidence.exists()
