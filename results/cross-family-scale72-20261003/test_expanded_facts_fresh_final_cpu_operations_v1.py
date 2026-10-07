from __future__ import annotations

import base64
import copy
import fcntl
import hashlib
import inspect
import json
from pathlib import Path
import shutil
import subprocess
import sys
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

import deploy_completed_expanded_facts_fresh_final_audit_v1 as deploy
import retrieve_completed_expanded_facts_fresh_final_audit_v1 as retrieve

ORIGINAL_HOST_CHECK = deploy.require_host


def reviewed_runner(monkeypatch: pytest.MonkeyPatch) -> str:
    with monkeypatch.context() as patch:
        patch.setattr(deploy, "require_host", ORIGINAL_HOST_CHECK)
        return deploy.render_runner()


def write(root: Path, relative: str, value: Any) -> Path:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True) + "\n")
    return path


def digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def final_fixture(
    root: Path, monkeypatch: pytest.MonkeyPatch, passed: bool = False
) -> None:
    monkeypatch.setattr(deploy, "ROOT", str(root))
    monkeypatch.setattr(deploy, "require_host", lambda: None)
    for field, path in (
        ("CONFIG_SHA256", "expanded-facts-v1/config.json"),
        ("TRAIN_DONE_SHA256", "expanded-facts-v1/train/DONE.json"),
    ):
        monkeypatch.setattr(
            deploy, field, deploy.sha(write(root, path, {"fixture": path}))
        )
    source = {}
    for name in deploy.FRESH_FINAL_SOURCE_SHA256:
        path = root / "expanded-facts-fresh-final-src-v1" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}\n" if name.endswith(".json") else "# fixture source\n")
        source[name] = deploy.sha(path)
    monkeypatch.setattr(deploy, "FRESH_FINAL_SOURCE_SHA256", source)
    monkeypatch.setattr(
        deploy,
        "ADMISSION_PROOF_SHA256",
        {
            name: deploy.sha(write(root, name, {"fixture": name}))
            for name in deploy.ADMISSION_PROOF_SHA256
        },
    )
    stage = f"{deploy.FINAL}/final"
    write(root, f"{stage}/warmup-8k.json", {})
    write(root, f"{stage}/summary.json", {})
    (root / stage / "rows.jsonl").write_text(
        "".join(
            json.dumps({"case": f"final-{i:03d}"}) + "\n"
            for i in range(256)
            for _ in range(15)
        )
    )
    provenance = {
        "verified_training": {
            "config_sha256": deploy.CONFIG_SHA256,
            "train_done_sha256": deploy.TRAIN_DONE_SHA256,
            "checkpoint_sha256": {"step-00512.pt": deploy.CHECKPOINT_SHA256},
        }
    }
    write(root, f"{deploy.FINAL}/provenance.json", provenance)
    artifacts = {
        key: deploy.sha(root / name)
        for key, name in {
            "rows": f"{stage}/rows.jsonl",
            "summary": f"{stage}/summary.json",
            "warmup": f"{stage}/warmup-8k.json",
            "provenance": f"{deploy.FINAL}/provenance.json",
        }.items()
    }
    artifacts["final_data"] = "f" * 64
    done = {
        "status": "complete",
        "exit_code": 0,
        "evaluation_completed": True,
        "quality_passed": passed,
        "quality_gates": {f"gate{i}": passed or i != 0 for i in range(79)},
        "raw_rows": 3840,
        "cases": 256,
        "selected_step": 512,
        "checkpoint_sha256": deploy.CHECKPOINT_SHA256,
        "artifact_sha256": artifacts,
    }
    path = write(root, f"{stage}/DONE.json", done)
    exit_record = {
        "stage": "final",
        "exit_code": 0,
        "worker_pid": 123,
        "done_sha256": deploy.sha(path),
    }
    write(root, f"{deploy.FINAL}-final-exit.json", exit_record)
    write(
        root,
        f"{deploy.FINAL}-final-supervisor.json",
        {
            "status": "complete",
            "campaign": deploy.FINAL,
            "phase": "final",
            "retry_allowed": False,
            "exit": exit_record,
            "worker_pid": 123,
            "final_done_sha256": deploy.sha(path),
            "final_artifact_sha256": artifacts,
            "quality_passed": passed,
        },
    )
    monkeypatch.setattr(
        deploy,
        "FINAL_ARTIFACT_SHA256",
        {name: deploy.sha(root / name) for name in deploy.FINAL_ARTIFACT_SHA256},
    )


def auditor_source(root: Path) -> bytes:
    return f"""from pathlib import Path
import fcntl,hashlib,json,os,sys
FINAL_ARTIFACT_SHA256={deploy.FINAL_ARTIFACT_SHA256!r}
FRESH_FINAL_SOURCE_SHA256={deploy.FRESH_FINAL_SOURCE_SHA256!r}
ADMISSION_PROOF_SHA256={deploy.ADMISSION_PROOF_SHA256!r}
def require_pins(): pass
def require_cpu_admission(root):
    assert sys.dont_write_bytecode is True
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    fd=int(os.environ[{deploy.LOCK_ENV!r}])
    assert os.fstat(fd).st_ino==(root/'h100-campaign.lock').stat().st_ino
    with (root/'h100-campaign.lock').open('a+') as probe:
        try: fcntl.flock(probe.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError: pass
        else: raise AssertionError('lock released')
    return os.fstat(fd).st_ino
def verify_source(root):
    source=root/{deploy.SOURCE!r}
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    return {{'source_version':{deploy.SOURCE!r},'source_manifest_sha256':sha(source/'deployment-manifest.json'),'auditor_sha256':sha(source/{deploy.AUDITOR!r})}}
def verify_terminal(root):
    assert not (root/{deploy.AUDITS!r}).exists()
    return {{}}
""".encode()


def fixture(
    root: Path, monkeypatch: pytest.MonkeyPatch, passed: bool = False
) -> dict[str, Any]:
    final_fixture(root, monkeypatch, passed)
    raw = auditor_source(root)
    monkeypatch.setattr(deploy, "AUDITOR_SHA256", digest(raw))
    manifest = (
        json.dumps(
            {"version": deploy.SOURCE, "files": {deploy.AUDITOR: digest(raw)}},
            sort_keys=True,
        )
        + "\n"
    ).encode()
    monkeypatch.setattr(deploy, "MANIFEST_SHA256", digest(manifest))
    return {
        "phase": "deploy",
        "manifest_sha256": digest(manifest),
        "auditor_sha256": digest(raw),
        "manifest": base64.b64encode(manifest).decode(),
        "auditor": base64.b64encode(raw).decode(),
    }


def launch_fixture(
    root: Path, monkeypatch: pytest.MonkeyPatch, passed: bool = False
) -> None:
    payload = fixture(root, monkeypatch, passed)
    deploy.remote_action(payload)
    runner = reviewed_runner(monkeypatch)
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: SimpleNamespace(pid=222))
    deploy.remote_action(
        {
            **payload,
            "phase": "launch",
            "runner": runner,
            "runner_sha256": digest(runner.encode()),
        }
    )


def proof_fixture(root: Path, pid: int = 223) -> dict[str, Any]:
    audits = root / deploy.AUDITS
    audits.mkdir()
    source = deploy.source_binding(root)
    lock_inode = (root / "h100-campaign.lock").stat().st_ino
    write(
        root,
        f"{deploy.AUDITS}/final-cpu-audit-RESERVED.json",
        {
            "schema_version": "scale72-expanded-facts-fresh-final-cpu-audit-reservation/v1",
            "status": "reserved",
            "pid": pid,
            "time": 0,
            "lock_inode": lock_inode,
            **source,
            "terminal_sha256": deploy.FINAL_ARTIFACT_SHA256,
        },
    )
    projection = [
        {
            "case_id": f"final-{i:03d}",
            "bucket": (1024, 2048, 4096, 8192)[i // 64],
            "base_id_sha256": digest(f"base{i % 64}".encode()),
            "original_identity_sha256": digest(f"original{i % 64}".encode()),
            "wrong_identity_sha256": digest(f"wrong{i % 64}".encode()),
        }
        for i in range(256)
    ]
    proof = {
        "schema_version": "scale72-expanded-facts-fresh-final-cpu-audit/v1",
        "validation_passed": True,
        "cpu_only": True,
        "cuda_initialized": False,
        "campaign": deploy.FINAL,
        "config_sha256": deploy.CONFIG_SHA256,
        "train_done_sha256": deploy.TRAIN_DONE_SHA256,
        "checkpoint_sha256": deploy.CHECKPOINT_SHA256,
        "terminal_sha256": deploy.FINAL_ARTIFACT_SHA256,
        "admission_proof_sha256": deploy.ADMISSION_PROOF_SHA256,
        "source": source,
        "reservation_sha256": deploy.sha(audits / "final-cpu-audit-RESERVED.json"),
        "private_final_cases_exported": False,
        "private_token_arrays_exported": False,
        "final_data_sha256": "f" * 64,
        "case_projection": projection,
        "case_projection_sha256": digest(
            json.dumps(
                projection, sort_keys=True, separators=(",", ":"), ensure_ascii=False
            ).encode()
        ),
        "decode_audit": {
            "rows": 3840,
            "cases": 256,
            "rows_per_case": 15,
            "rows_sha256": deploy.FINAL_ARTIFACT_SHA256[
                f"{deploy.FINAL}/final/rows.jsonl"
            ],
            "cases_sha256": "f" * 64,
            "all_answers_redecoded_exactly": True,
            "all_correctness_recomputed": True,
            "no_terminal_eos_ids_retained": True,
            "termination_trace_geometry_valid": True,
        },
    }
    write(root, f"{deploy.AUDITS}/final-cpu-audit.json", proof)
    write(
        root,
        f"{deploy.AUDITS}/DONE.json",
        {
            "schema_version": "scale72-expanded-facts-fresh-final-cpu-audit-done/v1",
            "status": "complete",
            "exit_code": 0,
            "cpu_only": True,
            "cuda_initialized": False,
            "proof_sha256": deploy.sha(audits / "final-cpu-audit.json"),
            "reservation_sha256": deploy.sha(audits / "final-cpu-audit-RESERVED.json"),
            **source,
        },
    )
    return proof


def complete_fixture(
    root: Path, monkeypatch: pytest.MonkeyPatch, passed: bool = False
) -> dict[str, Any]:
    launch_fixture(root, monkeypatch, passed)
    source, terminal = deploy.source_binding(root), deploy.verify_final(root)
    launch = deploy.read(root / deploy.RUN / "launch.json")
    started = launch["started"] + 1
    proof_fixture(root)
    reservation_path = root / deploy.AUDITS / "final-cpu-audit-RESERVED.json"
    reservation = deploy.read(reservation_path)
    reservation["time"] = started + 1
    write(root, f"{deploy.AUDITS}/final-cpu-audit-RESERVED.json", reservation)
    for name in ("final-cpu-audit.json", "DONE.json"):
        value = deploy.read(root / deploy.AUDITS / name)
        value["reservation_sha256"] = deploy.sha(reservation_path)
        if name == "DONE.json":
            value["proof_sha256"] = deploy.sha(
                root / deploy.AUDITS / "final-cpu-audit.json"
            )
        write(root, f"{deploy.AUDITS}/{name}", value)
    worker = {
        "schema_version": deploy.SCHEMA,
        "pid": 223,
        "started": started,
        "command": deploy.auditor_command(root),
        "cpu_only": True,
        **source,
        **terminal,
    }
    write(root, f"{deploy.RUN}/auditor-launch.json", worker)
    write(
        root,
        f"{deploy.RUN}/auditor-exit.json",
        {**worker, "finished": started + 2, "exit_code": 0},
    )
    write(
        root,
        f"{deploy.RUN}/DONE.json",
        {
            "schema_version": deploy.SCHEMA,
            "status": "complete",
            "task": "final-cpu-audit",
            "finished": started + 3,
            "exit_code": 0,
            "cpu_only": True,
            "proof_sha256": deploy.sha(root / deploy.AUDITS / "final-cpu-audit.json"),
            "audit_done_sha256": deploy.sha(root / deploy.AUDITS / "DONE.json"),
            **source,
            **terminal,
        },
    )
    return retrieve.collect(root)


def test_missing_pins_refuse_before_remote(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(deploy, "MANIFEST_SHA256", None)
    monkeypatch.setattr(
        deploy.host_ops, "ssh_transport", lambda *a: pytest.fail("network")
    )
    with pytest.raises(RuntimeError, match="unresolved"):
        deploy.build_payload("deploy")
    with pytest.raises(RuntimeError, match="unresolved"):
        retrieve.main()


@pytest.mark.parametrize("field", ["MANIFEST_SHA256", "AUDITOR_SHA256"])
def test_source_pin_missing(
    field: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixture(tmp_path, monkeypatch)
    monkeypatch.setattr(deploy, field, None)
    with pytest.raises(RuntimeError, match="unresolved"):
        deploy.require_pins()


def test_every_terminal_pin_and_inventory_required(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixture(tmp_path, monkeypatch)
    original = deploy.FINAL_ARTIFACT_SHA256
    for name in original:
        monkeypatch.setattr(deploy, "FINAL_ARTIFACT_SHA256", {**original, name: None})
        with pytest.raises(RuntimeError, match="unresolved"):
            deploy.require_pins()
    monkeypatch.setattr(
        deploy, "FINAL_ARTIFACT_SHA256", dict(list(original.items())[1:])
    )
    with pytest.raises(RuntimeError, match="unresolved"):
        deploy.require_pins()


@pytest.mark.parametrize("passed", [False, True])
def test_terminal_gate_admits_both_quality_outcomes(
    passed: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = fixture(tmp_path, monkeypatch, passed)
    assert (
        deploy.verify_final(tmp_path)["final_artifact_sha256"]
        == deploy.FINAL_ARTIFACT_SHA256
    )
    deploy.remote_action(payload)
    assert not (tmp_path / deploy.AUDITS).exists()
    with pytest.raises(FileExistsError, match="already attempted"):
        deploy.remote_action(payload)


def test_terminal_running_or_mutated_refuses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = fixture(tmp_path, monkeypatch)
    path = f"{deploy.FINAL}-final-supervisor.json"
    value = deploy.read(tmp_path / path)
    value["status"] = "running"
    write(tmp_path, path, value)
    monkeypatch.setattr(
        deploy,
        "FINAL_ARTIFACT_SHA256",
        {**deploy.FINAL_ARTIFACT_SHA256, path: deploy.sha(tmp_path / path)},
    )
    with pytest.raises(ValueError, match="terminal receipt"):
        deploy.remote_action(payload)
    assert not (tmp_path / deploy.SOURCE).exists()


def test_launch_keeps_lock_hidden_cuda_and_auditor_owns_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = fixture(tmp_path, monkeypatch)
    deploy.remote_action(payload)
    runner = reviewed_runner(monkeypatch)
    called = []

    def spawn(command: list[str], **kwargs: Any) -> SimpleNamespace:
        fd = int(kwargs["env"][deploy.LOCK_ENV])
        assert kwargs["pass_fds"] == (fd,)
        assert kwargs["env"]["CUDA_VISIBLE_DEVICES"] == ""
        assert kwargs["env"]["PYTHONPATH"] == str(tmp_path / "src-v10/research")
        assert not (tmp_path / deploy.AUDITS).exists()
        with (tmp_path / "h100-campaign.lock").open("a+") as probe:
            with pytest.raises(BlockingIOError):
                fcntl.flock(probe.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert command == [
            str(tmp_path / "runtime-v2/bin/python"),
            "-u",
            str(tmp_path / deploy.RUN / "runner.py"),
        ]
        called.append(command)
        return SimpleNamespace(pid=222)

    monkeypatch.setattr(subprocess, "Popen", spawn)
    launch = {
        **payload,
        "phase": "launch",
        "runner": runner,
        "runner_sha256": digest(runner.encode()),
    }
    deploy.remote_action(launch)
    assert len(called) == 1
    assert not (tmp_path / deploy.AUDITS).exists()
    with pytest.raises(FileExistsError):
        deploy.remote_action(launch)


def test_runner_passes_held_lock_and_never_precreates_audit_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    launch_fixture(tmp_path, monkeypatch)

    def spawn(command: list[str], **kwargs: Any) -> SimpleNamespace:
        assert command == deploy.auditor_command(tmp_path)
        assert kwargs["env"]["CUDA_VISIBLE_DEVICES"] == ""
        fd = int(kwargs["env"][deploy.LOCK_ENV])
        assert kwargs["pass_fds"] == (fd,)
        assert not (tmp_path / deploy.AUDITS).exists()
        proof_fixture(tmp_path)
        return SimpleNamespace(pid=223, wait=lambda: 0)

    monkeypatch.setattr(subprocess, "Popen", spawn)
    with (tmp_path / "h100-campaign.lock").open("a+") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        monkeypatch.setenv(deploy.LOCK_ENV, str(lock.fileno()))
        deploy.run_wrapper()
    assert deploy.read(tmp_path / deploy.RUN / "DONE.json")["exit_code"] == 0


def test_auditor_failure_preserves_once_only_wrapper(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    launch_fixture(tmp_path, monkeypatch)
    monkeypatch.setattr(
        subprocess, "Popen", lambda *a, **k: SimpleNamespace(pid=223, wait=lambda: 9)
    )
    with (tmp_path / "h100-campaign.lock").open("a+") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        monkeypatch.setenv(deploy.LOCK_ENV, str(lock.fileno()))
        with pytest.raises(RuntimeError, match="unsuccessfully"):
            deploy.run_wrapper()
    failure = deploy.read(tmp_path / deploy.RUN / "FAILED.json")
    assert "error" not in failure and "traceback" not in failure
    assert failure["retry_allowed"] is False
    assert not (tmp_path / deploy.RUN / "DONE.json").exists()


@pytest.mark.parametrize("passed", [False, True])
def test_collect_and_install_exact_twelve_metadata_artifacts(
    passed: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "remote"
    root.mkdir()
    result = complete_fixture(root, monkeypatch, passed)
    assert result["complete"] is True and len(result["files"]) == 12
    assert set(result["files"]) == retrieve.allowed_files()
    evidence = tmp_path / "evidence"
    rows = evidence / deploy.FINAL / "final/rows.jsonl"
    rows.parent.mkdir(parents=True)
    shutil.copyfile(root / deploy.FINAL / "final/rows.jsonl", rows)
    receipt = retrieve.install_bundle(result, evidence)
    value = deploy.read(receipt)
    assert value["private_final_text_transferred"] is False
    assert value["private_token_arrays_transferred"] is False
    assert value["case_ids_already_in_final_results_transferred"] is True
    assert retrieve.install_bundle(result, evidence) == receipt
    assert all(
        not name.endswith((".log", ".pt", "final.json", "cases.json"))
        for name in result["files"]
    )


def test_exact_schedule_digest_exception_and_case_projection() -> None:
    retrieve.metadata_only({"artifact_sha256": {"schedule": "a" * 64}}, set())
    retrieve.metadata_only(
        {"case_projection": [{"case_id": "already-public"}]}, {"already-public"}
    )
    for value in (
        {"schedule": "a" * 64},
        {"artifact_sha256": {"schedule": [1, 2]}},
        {"nested": {"artifact_sha256": {"schedule": "a" * 64}}},
        {"case_id": "already-public"},
        {"case_projection": [{"case_id": "private-id"}]},
    ):
        with pytest.raises(ValueError, match="private payload"):
            retrieve.metadata_only(value, {"already-public"})


@pytest.mark.parametrize(
    "key",
    [
        "prefix",
        "wrong_prefix",
        "answer",
        "input_ids",
        "generated_ids",
        "tensors",
        "labels",
        "state_dict",
    ],
)
def test_private_payload_fields_rejected(key: str) -> None:
    with pytest.raises(ValueError, match="private payload"):
        retrieve.metadata_only({"nested": [{key: "private"}]}, set())


def test_incomplete_failure_status_does_not_export_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixture(tmp_path, monkeypatch)
    write(
        tmp_path,
        f"{deploy.RUN}/FAILED.json",
        {"status": "failed", "error": "private text", "traceback": "private traceback"},
    )
    result = retrieve.collect(tmp_path)
    assert result["complete"] is False and result["files"] == {}
    assert result["receipts"]["FAILED.json"] == {"status": "failed", "has_error": True}
    assert "private text" not in json.dumps(result)


@pytest.mark.parametrize(
    "mutation",
    [
        "wrong_pid",
        "wrong_command",
        "nonzero_exit",
        "changed_source",
        "failed_marker",
        "wrong_proof_hash",
    ],
)
def test_completed_chain_mutations_refuse(
    mutation: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    complete_fixture(tmp_path, monkeypatch)
    if mutation == "failed_marker":
        write(tmp_path, f"{deploy.AUDITS}/final-cpu-audit-FAILED.json", {})
    elif mutation == "changed_source":
        (tmp_path / deploy.SOURCE / deploy.AUDITOR).chmod(0o644)
        (tmp_path / deploy.SOURCE / deploy.AUDITOR).write_text("# changed\n")
    else:
        name = "DONE.json" if mutation == "wrong_proof_hash" else "auditor-exit.json"
        path = f"{deploy.RUN}/{name}"
        value = deploy.read(tmp_path / path)
        field, replacement = {
            "wrong_pid": ("pid", 999),
            "wrong_command": ("command", ["python", "other.py"]),
            "nonzero_exit": ("exit_code", 1),
            "wrong_proof_hash": ("proof_sha256", "0" * 64),
        }[mutation]
        value[field] = replacement
        write(tmp_path, path, value)
    with pytest.raises(ValueError):
        retrieve.collect(tmp_path)


def test_transfer_private_projection_refuses_before_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "remote"
    root.mkdir()
    result = copy.deepcopy(complete_fixture(root, monkeypatch))
    name = f"{deploy.AUDITS}/final-cpu-audit.json"
    item = result["files"][name]
    value = json.loads(base64.b64decode(item["base64"]))
    value["case_projection"][0]["prefix"] = "private final text"
    raw = json.dumps(value).encode()
    item.update(
        base64=base64.b64encode(raw).decode(), sha256=digest(raw), bytes=len(raw)
    )
    evidence = tmp_path / "evidence"
    rows = evidence / deploy.FINAL / "final/rows.jsonl"
    rows.parent.mkdir(parents=True)
    shutil.copyfile(root / deploy.FINAL / "final/rows.jsonl", rows)
    with pytest.raises(ValueError, match="private payload"):
        retrieve.install_bundle(result, evidence)
    assert not (evidence / deploy.SOURCE).exists()


def test_generated_remote_runner_and_collector_compile_and_execute(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    payload = fixture(tmp_path, monkeypatch)
    namespace: dict[str, Any] = {}
    with monkeypatch.context() as patch:
        patch.setattr(deploy, "require_host", ORIGINAL_HOST_CHECK)
        prelude = deploy.remote_prelude()
    exec(prelude + "\n" + inspect.getsource(deploy.remote_action), namespace)
    namespace["require_host"] = lambda: None
    assert namespace["remote_action"](payload)["status"] == "deployed"
    compile(reviewed_runner(monkeypatch), "runner", "exec")
    module = ModuleType("fresh_final_cpu_collector_fixture")
    monkeypatch.setitem(sys.modules, module.__name__, module)
    with monkeypatch.context() as patch:
        patch.setattr(deploy, "require_host", ORIGINAL_HOST_CHECK)
        script = retrieve.remote_script()
    exec(script, module.__dict__)
    assert json.loads(capsys.readouterr().out)["complete"] is False


def test_host_hash_keeps_machine_id_newline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path
    monkeypatch.setattr(deploy, "ROOT", str(root))
    monkeypatch.setattr(sys, "executable", str(root / "runtime-v2/bin/python"))
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    seen = []

    def sha(path: Path) -> str:
        seen.append(str(path))
        return digest(b"host-id\n")

    monkeypatch.setattr(deploy, "sha", sha)
    monkeypatch.setattr(deploy, "MACHINE_ID_SHA256", digest(b"host-id\n"))
    deploy.require_host()
    assert seen == ["/etc/machine-id"]
    monkeypatch.setattr(deploy, "MACHINE_ID_SHA256", digest(b"host-id"))
    with pytest.raises(ValueError, match="original host"):
        deploy.require_host()


def test_payloads_render_both_phases_with_exact_public_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = fixture(tmp_path, monkeypatch)
    deploy.remote_action(payload)
    monkeypatch.setattr(deploy, "HERE", tmp_path / deploy.SOURCE)
    monkeypatch.setattr(
        deploy, "MANIFEST_FILE", tmp_path / deploy.SOURCE / "deployment-manifest.json"
    )
    with monkeypatch.context() as patch:
        patch.setattr(deploy, "require_host", ORIGINAL_HOST_CHECK)
        for phase in ("deploy", "launch"):
            rendered = deploy.build_payload(phase)
            compile(deploy.render_remote(rendered), phase, "exec")
            assert ("auditor" in rendered) is (phase == "deploy")
            assert ("runner" in rendered) is (phase == "launch")


def test_generated_runner_executes_cpu_receipt_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    launch_fixture(tmp_path, monkeypatch)
    namespace: dict[str, Any] = {}
    exec(reviewed_runner(monkeypatch).removesuffix("run_wrapper()\n"), namespace)
    namespace["require_host"] = lambda: None

    def spawn(command: list[str], **kwargs: Any) -> SimpleNamespace:
        assert command == deploy.auditor_command(tmp_path)
        assert kwargs["env"]["CUDA_VISIBLE_DEVICES"] == ""
        assert not (tmp_path / deploy.AUDITS).exists()
        proof_fixture(tmp_path)
        return SimpleNamespace(pid=223, wait=lambda: 0)

    monkeypatch.setattr(subprocess, "Popen", spawn)
    with (tmp_path / "h100-campaign.lock").open("a+") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        monkeypatch.setenv(deploy.LOCK_ENV, str(lock.fileno()))
        namespace["run_wrapper"]()
    assert deploy.read(tmp_path / deploy.RUN / "DONE.json")["exit_code"] == 0


def test_failed_admission_reservation_prevents_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import importlib.util

    payload = fixture(tmp_path, monkeypatch)
    deploy.remote_action(payload)
    runner = reviewed_runner(monkeypatch)
    launch = {
        **payload,
        "phase": "launch",
        "runner": runner,
        "runner_sha256": digest(runner.encode()),
    }
    monkeypatch.setattr(importlib.util, "spec_from_file_location", lambda *args: None)
    with pytest.raises(RuntimeError, match="cannot import"):
        deploy.remote_action(launch)
    assert (tmp_path / deploy.RUN / "RESERVED.json").is_file()
    assert (tmp_path / deploy.RUN / "FAILED.json").is_file()
    assert not (tmp_path / deploy.AUDITS).exists()
    with pytest.raises(FileExistsError, match="already attempted"):
        deploy.remote_action(launch)
