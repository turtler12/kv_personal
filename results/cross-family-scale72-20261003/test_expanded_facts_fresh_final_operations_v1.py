from __future__ import annotations

import base64
import copy
import fcntl
import hashlib
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

import deploy_expanded_facts_fresh_final_v1 as deploy
import inspect_expanded_facts_fresh_final_v1 as collector


def write(root: Path, relative: str, value: Any) -> Path:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True) + "\n")
    return path


def digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def metadata_fixture(root: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    monkeypatch.setattr(deploy, "ROOT", str(root))
    monkeypatch.setattr(deploy, "verify_machine", lambda: None)
    for field, relative in (
        ("TRAINING_SOURCE_SHA256", f"{deploy.TRAIN_SOURCE}/deployment-manifest.json"),
        ("BASE_MANIFEST_SHA256", f"{deploy.BASE_SOURCE}/deployment-manifest.json"),
        ("TRAINING_CONFIG_SHA256", f"{deploy.TRAIN_OUTPUT}/config.json"),
        ("TRAINING_DONE_SHA256", f"{deploy.TRAIN_OUTPUT}/train/DONE.json"),
    ):
        monkeypatch.setattr(deploy, field, deploy.sha(write(root, relative, {"name": relative})))
    for field in ("TRAINING_PROOF_SHA256", "CPU_AUDIT_SHA256"):
        monkeypatch.setattr(deploy, field, {
            name: deploy.sha(write(root, name, {"name": name})) for name in getattr(deploy, field)})
    canonical = {"campaign": deploy.BASE_OUTPUT, "protocol_valid": True,
                 "scientific_acceptance_passed": True,
                 "acceptance_gates": {f"gate{index}": True for index in range(79)}}
    path = write(root, deploy.CANONICAL_AUDIT_PATH, canonical)
    monkeypatch.setattr(deploy, "INDEPENDENT_DEVELOPMENT_SHA256", deploy.sha(path))
    for name in ("development/ACCEPTED.json", "development/DONE.json",
                 "development/selection.json", "provenance.json"):
        write(root, f"{deploy.BASE_OUTPUT}/{name}", {"name": name})
    admission = {
        "verified_training": {"candidate": deploy.TRAIN_OUTPUT,
                              "config_sha256": deploy.TRAINING_CONFIG_SHA256,
                              "train_done_sha256": deploy.TRAINING_DONE_SHA256,
                              "checkpoint_sha256": deploy.TRAINING_CHECKPOINT_SHA256},
        "accepted_development": {"campaign": deploy.BASE_OUTPUT, "selected_step": 512,
                                 "selected_checkpoint_sha256": deploy.SELECTED_CHECKPOINT_SHA256,
                                 "accepted_sha256": deploy.sha(root / deploy.BASE_OUTPUT / "development/ACCEPTED.json")},
        "independent_development_audit": {"sha256": deploy.INDEPENDENT_DEVELOPMENT_SHA256,
                                          "acceptance_gate_count": 79},
        "completed_cpu_audits": deploy.CPU_AUDIT_SHA256,
        "pinned_admission_sha256": deploy.expected_admission_hashes(root), "final_data_read": False,
    }
    write(root, "fixture-admission.json", admission)
    return admission


def supervisor_source(root: Path) -> bytes:
    return f'''from pathlib import Path
import fcntl,json,os,sys
from types import SimpleNamespace
ROOT=Path({str(root)!r})
SOURCE=ROOT/{deploy.SOURCE!r}
OUTPUT=ROOT/{deploy.OUTPUT!r}
SOURCE_FILES={set(deploy.SOURCE_HASHES)!r}
BASE_MANIFEST_SHA256={deploy.BASE_MANIFEST_SHA256!r}
SELECTED_CHECKPOINT_SHA256={deploy.SELECTED_CHECKPOINT_SHA256!r}
def guard():
    assert sys.dont_write_bytecode is True
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    assert os.environ['HF_HUB_OFFLINE']=='1'
    fd=int(os.environ[{deploy.LOCK_ENV!r}])
    assert os.fstat(fd).st_ino==(ROOT/'h100-campaign.lock').stat().st_ino
    with (ROOT/'h100-campaign.lock').open('a+') as probe:
        try:
            fcntl.flock(probe.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            pass
        else:
            raise AssertionError('campaign lock released')
    return fd
def inherited_lock_fd(): return guard()
def verify_sources():
    guard()
    import hashlib
    return {{'fresh_final_source_manifest_sha256':hashlib.sha256((SOURCE/'deployment-manifest.json').read_bytes()).hexdigest()}}
def evaluator_module():
    guard()
    def forbidden(*a): raise AssertionError('final data opened during metadata admission')
    return SimpleNamespace(INDEPENDENT_DEVELOPMENT_SHA256={deploy.INDEPENDENT_DEVELOPMENT_SHA256!r},CPU_AUDIT_SHA256={deploy.CPU_AUDIT_SHA256!r},bind_fresh_final_cases=forbidden)
def metadata_admission(evaluator):
    guard()
    return json.loads((ROOT/'fixture-admission.json').read_text())
def require_fresh(): guard()
def gpu_admission():
    guard()
    return {{'gpus':[[str(i),'GPU-'+str(i),'81000'] for i in range(4)]}}
'''.encode()


def deployment_fixture(root: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[dict[str, Any], dict[str, Any]]:
    admission = metadata_fixture(root, monkeypatch)
    raws = {"evaluate_expanded_facts_fresh_final_v1.py": b"# fixture evaluator\n",
            "supervise_expanded_facts_fresh_final_v1.py": supervisor_source(root)}
    source_hashes = {name: digest(raw) for name, raw in raws.items()}
    monkeypatch.setattr(deploy, "SOURCE_HASHES", source_hashes)
    manifest_raw = (json.dumps({"version": deploy.SOURCE, "files": source_hashes}, sort_keys=True) + "\n").encode()
    monkeypatch.setattr(deploy, "MANIFEST_SHA256", digest(manifest_raw))
    payload = {"phase": "deploy", "files": source_hashes, "manifest_sha256": digest(manifest_raw),
               "manifest": base64.b64encode(manifest_raw).decode(),
               "source": {name: base64.b64encode(raw).decode() for name, raw in raws.items()},
               "canonical_audit": base64.b64encode((root / deploy.CANONICAL_AUDIT_PATH).read_bytes()).decode()}
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=SimpleNamespace(is_initialized=lambda: False)))
    return payload, admission


def launch_fixture(root: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    payload, admission = deployment_fixture(root, monkeypatch)
    deploy.remote_action(payload)
    deploy.remote_action({**payload, "phase": "preflight"})
    monkeypatch.setattr(subprocess, "Popen", lambda *args, **kwargs: SimpleNamespace(pid=555))
    deploy.remote_action({**payload, "phase": "final"})
    return admission


def complete_fixture(root: Path, monkeypatch: pytest.MonkeyPatch, passed: bool = True) -> dict[str, Any]:
    admission = launch_fixture(root, monkeypatch)
    stage = f"{deploy.OUTPUT}/final"
    write(root, f"{stage}/summary.json", {"test": "summary"})
    write(root, f"{stage}/warmup-8k.json", {"test": "warmup"})
    (root / stage / "rows.jsonl").write_text('{}\n' * 3840)
    provenance = {
        "schema_version": "scale72-expanded-facts-fresh-final-provenance/v1",
        "base_evaluation_source_manifest_sha256": deploy.BASE_MANIFEST_SHA256,
        "independent_development_validation_sha256": deploy.INDEPENDENT_DEVELOPMENT_SHA256,
        "completed_cpu_audit_sha256": deploy.CPU_AUDIT_SHA256,
        "pinned_admission_sha256": admission["pinned_admission_sha256"],
        "development_accepted_sha256": admission["accepted_development"]["accepted_sha256"],
        "selected_checkpoint_sha256": deploy.SELECTED_CHECKPOINT_SHA256,
        "selected_checkpoint": "step-00512.pt", "final_data_sha256": "f" * 64,
        "final_data_read_during_admission": False, "final_data_read_after_admission": True,
        "final_cases_copied": False, "no_tuning_or_retry": True,
    }
    write(root, f"{deploy.OUTPUT}/provenance.json", provenance)
    artifacts = {key: deploy.sha(root / relative) for key, relative in {
        "rows": f"{stage}/rows.jsonl", "summary": f"{stage}/summary.json",
        "warmup": f"{stage}/warmup-8k.json", "provenance": f"{deploy.OUTPUT}/provenance.json"}.items()}
    artifacts["final_data"] = "f" * 64
    gates = {f"gate{index}": (passed or index != 0) for index in range(79)}
    done = {
        "schema_version": "scale72-expanded-facts-fresh-final/v1", "status": "complete", "exit_code": 0,
        "evaluation_completed": True, "quality_passed": passed, "quality_gates": gates,
        "failed_quality_gates": [] if passed else ["gate0"], "raw_rows": 3840, "cases": 256,
        "selected_step": 512, "checkpoint_sha256": deploy.SELECTED_CHECKPOINT_SHA256,
        "artifact_sha256": artifacts, "selection_or_tuning_on_final": False,
    }
    done_path = write(root, f"{stage}/DONE.json", done)
    launch = deploy.read(root / f"{deploy.OUTPUT}-final-launch.json")
    started = launch["finished"] + 1
    exit_record = {"stage": "final", "worker_pid": 556, "exit_code": 0,
                   "started": started + 1, "finished": started + 3, "done_sha256": deploy.sha(done_path)}
    write(root, f"{deploy.OUTPUT}-final-exit.json", exit_record)
    sources = {"fresh_final_source_manifest_sha256": deploy.MANIFEST_SHA256,
               "development_source_manifest_sha256": deploy.BASE_MANIFEST_SHA256,
               "fresh_final_evaluator_sha256": deploy.SOURCE_HASHES["evaluate_expanded_facts_fresh_final_v1.py"]}
    receipt = {
        "campaign": deploy.OUTPUT, "phase": "final", "status": "complete", "pid": 555,
        "worker_pid": 556, "started": started, "finished": started + 4,
        "source_version": deploy.SOURCE, **sources, **admission,
        "attempt": 1, "retry_allowed": False, "exit": exit_record,
        "final_done_sha256": deploy.sha(done_path), "final_artifact_sha256": artifacts,
        "quality_passed": passed, "postrun_source_recheck": sources,
        "postrun_admission_recheck": admission["pinned_admission_sha256"],
    }
    write(root, f"{deploy.OUTPUT}-final-supervisor.json", receipt)
    return collector.collect_final(root)


def test_unresolved_pins_refuse_before_network(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(deploy, "MANIFEST_SHA256", None)
    monkeypatch.setattr(deploy, "ssh_transport", lambda *args: pytest.fail("network attempted"))
    with pytest.raises(RuntimeError, match="unresolved"):
        deploy.build_bundle("deploy")
    with pytest.raises(RuntimeError, match="unresolved"):
        collector.main()


@pytest.mark.parametrize("field", ["MANIFEST_SHA256", "INDEPENDENT_DEVELOPMENT_SHA256"])
def test_each_scalar_future_pin_is_required(field: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    deployment_fixture(tmp_path, monkeypatch)
    monkeypatch.setattr(deploy, field, None)
    with pytest.raises(RuntimeError, match="unresolved"):
        deploy.require_pins()


@pytest.mark.parametrize("mapping", ["SOURCE_HASHES", "CPU_AUDIT_SHA256"])
def test_every_future_mapping_pin_is_required(mapping: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    deployment_fixture(tmp_path, monkeypatch)
    original = getattr(deploy, mapping)
    for name in original:
        monkeypatch.setattr(deploy, mapping, {**original, name: None})
        with pytest.raises(RuntimeError, match="unresolved"):
            deploy.require_pins()


@pytest.mark.parametrize("phase", ["development", "train", "audit", "gpu"])
def test_only_authorized_phases(phase: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(deploy, "require_pins", lambda: None)
    with pytest.raises(ValueError, match="only fresh-final"):
        deploy.build_bundle(phase)


def test_metadata_admission_accepts_actual_core_four_field_shape(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    admission = metadata_fixture(tmp_path, monkeypatch)
    assert len(admission["verified_training"]) == 4
    deploy.validate_admission(tmp_path, admission)
    write(tmp_path, f"{deploy.TRAIN_OUTPUT}-audit-exit.json", {"changed": True})
    with pytest.raises(ValueError, match="admission differs"):
        deploy.validate_admission(tmp_path, admission)


def test_deploy_stages_exact_source_and_canonical_aggregate_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    payload, _ = deployment_fixture(tmp_path, monkeypatch)
    canonical = tmp_path / deploy.CANONICAL_AUDIT_PATH
    raw = canonical.read_bytes()
    canonical.unlink()
    result = deploy.remote_action(payload)
    assert result["status"] == "deployed" and canonical.read_bytes() == raw
    assert {path.name for path in (tmp_path / deploy.SOURCE).iterdir()} == {*deploy.SOURCE_HASHES, "deployment-manifest.json"}
    assert result["checkpoint_payloads_transferred"] is False
    with pytest.raises(FileExistsError, match="already attempted"):
        deploy.remote_action(payload)


def test_existing_identical_canonical_is_preserved(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    payload, _ = deployment_fixture(tmp_path, monkeypatch)
    canonical = tmp_path / deploy.CANONICAL_AUDIT_PATH
    before = canonical.stat()
    deploy.remote_action(payload)
    assert canonical.stat().st_ino == before.st_ino
    assert canonical.stat().st_mtime_ns == before.st_mtime_ns


def test_conflicting_canonical_refuses_before_any_deployment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    payload, _ = deployment_fixture(tmp_path, monkeypatch)
    write(tmp_path, deploy.CANONICAL_AUDIT_PATH, {"different": True})
    with pytest.raises(ValueError, match="preserve different"):
        deploy.remote_action(payload)
    assert not (tmp_path / deploy.SOURCE).exists()
    assert not (tmp_path / f"{deploy.SOURCE}-deploy-RESERVED.json").exists()


def test_preflight_never_binds_final_data_and_keeps_lock_no_bytecode(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    payload, admission = deployment_fixture(tmp_path, monkeypatch)
    deploy.remote_action(payload)
    result = deploy.remote_action({**payload, "phase": "preflight"})
    assert result["admission"] == admission
    assert result["cpu_only"] is True and result["cuda_initialized"] is False
    assert not (tmp_path / deploy.OUTPUT).exists()
    assert not (tmp_path / deploy.SOURCE / "__pycache__").exists()
    with pytest.raises(FileExistsError, match="preflight already attempted"):
        deploy.remote_action({**payload, "phase": "preflight"})


def test_final_requires_preflight(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    payload, _ = deployment_fixture(tmp_path, monkeypatch)
    deploy.remote_action(payload)
    with pytest.raises(RuntimeError, match="preflight is required"):
        deploy.remote_action({**payload, "phase": "final"})


def test_final_passes_same_held_lock_fd_to_supervisor(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    payload, _ = deployment_fixture(tmp_path, monkeypatch)
    deploy.remote_action(payload)
    deploy.remote_action({**payload, "phase": "preflight"})
    called = []

    def spawn(command: list[str], **kwargs: Any) -> SimpleNamespace:
        fd = int(kwargs["env"][deploy.LOCK_ENV])
        assert kwargs["pass_fds"] == (fd,)
        assert kwargs["env"]["CUDA_VISIBLE_DEVICES"] == "0,1,2,3"
        assert kwargs["env"]["PYTHONPATH"] == str(tmp_path / "src-v10/research")
        assert os.fstat(fd).st_ino == (tmp_path / "h100-campaign.lock").stat().st_ino
        with (tmp_path / "h100-campaign.lock").open("a+") as probe:
            with pytest.raises(BlockingIOError):
                fcntl.flock(probe.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert command == [str(tmp_path / "runtime-v2/bin/python"), "-u",
                           str(tmp_path / deploy.SOURCE / "supervise_expanded_facts_fresh_final_v1.py"), "--phase", "final"]
        called.append(command)
        return SimpleNamespace(pid=777)

    monkeypatch.setattr(subprocess, "Popen", spawn)
    assert deploy.remote_action({**payload, "phase": "final"})["pid"] == 777
    assert len(called) == 1
    with pytest.raises(FileExistsError, match="already exists"):
        deploy.remote_action({**payload, "phase": "final"})


def test_changed_admission_blocks_launch_and_records_failed_phase(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    payload, _ = deployment_fixture(tmp_path, monkeypatch)
    deploy.remote_action(payload)
    deploy.remote_action({**payload, "phase": "preflight"})
    write(tmp_path, f"{deploy.TRAIN_OUTPUT}/train/DONE.json", {"changed": True})
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: pytest.fail("must not launch"))
    with pytest.raises(ValueError, match="admission differs"):
        deploy.remote_action({**payload, "phase": "final"})
    assert (tmp_path / f"{deploy.OUTPUT}-final-launch-FAILED.json").is_file()
    with pytest.raises(FileExistsError):
        deploy.remote_action({**payload, "phase": "final"})


def test_actual_local_development_and_training_pins_match_metadata() -> None:
    evidence = Path(__file__).resolve().parent / "remote-evidence"
    assert deploy.TRAINING_CONFIG_SHA256 == deploy.sha(evidence / "expanded-facts-v1/config.json")
    assert deploy.TRAINING_DONE_SHA256 == deploy.sha(evidence / "expanded-facts-v1/train/DONE.json")
    assert deploy.TRAINING_PROOF_SHA256 == {name: deploy.sha(evidence / name) for name in deploy.TRAINING_PROOF_SHA256}
    assert deploy.TRAINING_CHECKPOINT_SHA256 == deploy.read(evidence / "expanded-facts-v1/train/DONE.json")["checkpoint_sha256"]
    assert deploy.BASE_MANIFEST_SHA256 == deploy.sha(evidence / "expanded-facts-evaluation-src-v1/deployment-manifest.json")


@pytest.mark.parametrize("passed", [True, False])
def test_complete_final_result_collection_and_truthful_install(passed: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = tmp_path / "remote"
    root.mkdir()
    result = complete_fixture(root, monkeypatch, passed)
    assert result["kind"] == "fresh_final" and result["complete"] is True
    assert result["quality_passed"] is passed
    assert set(result["files"]) == collector.final_files() and len(result["files"]) == 14
    evidence = tmp_path / "evidence"
    manifest = collector.install_bundle(result, evidence)
    value = deploy.read(manifest)
    assert value["final_result_artifacts_transferred"] is True
    assert value["final_input_data_transferred"] is False
    assert value["frozen_dataset_contents_transferred"] is False
    assert collector.install_bundle(result, evidence) == manifest
    assert all(not name.endswith((".pt", ".log", "final.json", "paired-cases.json")) for name in value["artifact_sha256"])


def test_incomplete_status_contains_no_private_outputs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    deployment_fixture(tmp_path, monkeypatch)
    write(tmp_path, f"{deploy.OUTPUT}-final-supervisor.json", {
        "status": "failed", "pid": 45, "error": "private exception",
        "traceback": "private stack", "case_id": "private-id"})
    result = collector.collect_final(tmp_path)
    assert result["complete"] is False and result["files"] == {}
    assert result["supervisor"] == {"status": "failed", "pid": 45, "has_error": True}
    assert all(value not in json.dumps(result) for value in ("private exception", "private stack", "private-id"))


@pytest.mark.parametrize("relative", [
    "expanded-facts-fresh-final-v1-final-FAILED.json",
    "expanded-facts-fresh-final-v1-preflight-FAILED.json",
    "expanded-facts-evaluation-v1-final-supervisor.json",
    "expanded-facts-evaluation-v1/final/DONE.json",
])
def test_complete_refuses_conflicting_failure_or_old_final(relative: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    complete_fixture(tmp_path, monkeypatch)
    write(tmp_path, relative, {})
    with pytest.raises(ValueError, match="conflicting"):
        collector.collect_final(tmp_path)


def rebind_done(root: Path, mutation: dict[str, Any]) -> None:
    done_name = f"{deploy.OUTPUT}/final/DONE.json"
    done = deploy.read(root / done_name)
    done.update(mutation)
    write(root, done_name, done)
    exit_name = f"{deploy.OUTPUT}-final-exit.json"
    exit_record = deploy.read(root / exit_name)
    exit_record["done_sha256"] = deploy.sha(root / done_name)
    write(root, exit_name, exit_record)
    sup_name = f"{deploy.OUTPUT}-final-supervisor.json"
    receipt = deploy.read(root / sup_name)
    receipt.update(exit=exit_record, final_done_sha256=deploy.sha(root / done_name))
    write(root, sup_name, receipt)


@pytest.mark.parametrize("mutation", [
    {"exit_code": False}, {"quality_passed": 1}, {"cases": True}, {"raw_rows": 3839},
    {"selected_step": 384}, {"checkpoint_sha256": "0" * 64},
    {"quality_gates": {f"gate{i}": 1 for i in range(79)}},
    {"quality_gates": {f"gate{i}": True for i in range(78)}},
    {"selection_or_tuning_on_final": True},
])
def test_done_mutations_fail_closed(mutation: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    complete_fixture(tmp_path, monkeypatch)
    rebind_done(tmp_path, mutation)
    with pytest.raises(ValueError, match="output or quality-gate"):
        collector.collect_final(tmp_path)


def test_missing_postrun_recheck_refuses(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    complete_fixture(tmp_path, monkeypatch)
    path = f"{deploy.OUTPUT}-final-supervisor.json"
    value = deploy.read(tmp_path / path)
    del value["postrun_admission_recheck"]
    write(tmp_path, path, value)
    with pytest.raises(ValueError, match="receipt chain"):
        collector.collect_final(tmp_path)


@pytest.mark.parametrize("mutation", ["wrong_kind", "extra_private_file", "hash", "missing"])
def test_transfer_rejects_bad_bundle_before_writes(mutation: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = tmp_path / "remote"
    root.mkdir()
    result = copy.deepcopy(complete_fixture(root, monkeypatch))
    if mutation == "wrong_kind":
        result["kind"] = "development"
    elif mutation == "extra_private_file":
        result["files"]["campaign-v13/data/final.json"] = {"base64": "e30=", "bytes": 2, "sha256": digest(b"{}")}
    elif mutation == "hash":
        next(iter(result["files"].values()))["sha256"] = "0" * 64
    else:
        result["files"].pop(next(iter(result["files"])))
    evidence = tmp_path / "evidence"
    with pytest.raises(ValueError):
        collector.install_bundle(result, evidence)
    assert not evidence.exists()


def test_rendered_deploy_and_collector_execute_locally(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    payload, _ = deployment_fixture(tmp_path, monkeypatch)
    namespace: dict[str, Any] = {}
    exec(deploy.remote_prelude() + "\n" + inspect.getsource(deploy.remote_action), namespace)
    namespace["verify_machine"] = lambda: None
    assert namespace["remote_action"](payload)["status"] == "deployed"
    module = ModuleType("fixture_final_collector")
    monkeypatch.setitem(sys.modules, module.__name__, module)
    exec(collector.final_remote_script(), module.__dict__)
    assert json.loads(capsys.readouterr().out)["complete"] is False


@pytest.mark.parametrize("phase,timeout", [("deploy", 180), ("preflight", 900), ("final", 900)])
def test_pinned_runtime_and_metadata_timeout(phase: str, timeout: int, monkeypatch: pytest.MonkeyPatch) -> None:
    def run(command: list[str], **kwargs: Any) -> SimpleNamespace:
        assert command[-3:] == [deploy.HOST, f"{deploy.ROOT}/runtime-v2/bin/python", "-"]
        assert kwargs["timeout"] == timeout
        return SimpleNamespace(returncode=0, stdout='{"ok":true}', stderr="")
    monkeypatch.setattr(subprocess, "run", run)
    assert deploy.run_remote("pass", phase) == {"ok": True}


def test_remote_errors_do_not_echo_private_traceback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=1, stdout="", stderr="private traceback"))
    with pytest.raises(RuntimeError, match="stderr_sha256") as error:
        deploy.run_remote("pass", "preflight")
    assert "private traceback" not in str(error.value)


def test_actual_core_metadata_admission_schema_matches_ops(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import supervise_expanded_facts_fresh_final_v1 as core
    admission = metadata_fixture(tmp_path, monkeypatch)
    monkeypatch.setattr(core, "ROOT", tmp_path)
    lineage = {
        "verified_training": admission["verified_training"],
        "development_accepted_sha256": admission["accepted_development"]["accepted_sha256"],
        "independent_development_validation_sha256": deploy.INDEPENDENT_DEVELOPMENT_SHA256,
        "independent_acceptance_gate_count": 79,
        "completed_cpu_audit_sha256": deploy.CPU_AUDIT_SHA256,
        "pinned_admission_sha256": admission["pinned_admission_sha256"],
    }
    evaluator = SimpleNamespace(verify_final_inputs=lambda root: (
        None, {"candidate": deploy.TRAIN_OUTPUT},
        {"step": 512, "checkpoint_sha256": deploy.SELECTED_CHECKPOINT_SHA256}, lineage))
    actual = core.metadata_admission(evaluator)
    assert actual == admission
    deploy.validate_admission(tmp_path, actual)


def test_progress_is_actual_base_path_and_strictly_allowlisted(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    deployment_fixture(tmp_path, monkeypatch)
    path = tmp_path / deploy.OUTPUT / "progress.jsonl"
    path.parent.mkdir()
    path.write_text(json.dumps({"stage": "fresh_final", "completed": 17, "total": 256,
                               "case_id": "private-id", "answer": "private-answer"}) + '\n{"partial":')
    result = collector.collect_final(tmp_path)
    assert result["progress"] == {"stage": "fresh_final", "completed": 17, "total": 256}
    assert "private-id" not in json.dumps(result) and "private-answer" not in json.dumps(result)
    assert f"{deploy.OUTPUT}/progress.jsonl" not in collector.final_files()


@pytest.mark.parametrize("value", [
    {"stage": "private-id", "completed": 1, "total": 256},
    {"stage": "fresh_final", "completed": True, "total": 256},
    {"stage": "fresh_final", "completed": 257, "total": 256},
    {"stage": "fresh_final", "completed": -1, "total": 256},
    {"stage": "fresh_final", "completed": 1, "total": 4000},
])
def test_progress_rejects_wrong_types_or_geometry(value: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    deployment_fixture(tmp_path, monkeypatch)
    path = tmp_path / deploy.OUTPUT / "progress.jsonl"
    path.parent.mkdir()
    path.write_text(json.dumps(value) + "\n")
    assert collector.latest_progress(tmp_path) is None


def test_bound_admission_pins_and_all_rendered_phases_match_actual_bytes() -> None:
    import evaluate_expanded_facts_fresh_final_v1 as core
    deploy.require_pins()
    evidence = deploy.HERE / "remote-evidence"
    assert deploy.MANIFEST_SHA256 == deploy.sha(deploy.MANIFEST_FILE)
    assert deploy.SOURCE_HASHES == {name: deploy.sha(deploy.HERE / name) for name in deploy.SOURCE_HASHES}
    assert deploy.INDEPENDENT_DEVELOPMENT_SHA256 == core.INDEPENDENT_DEVELOPMENT_SHA256
    assert deploy.INDEPENDENT_DEVELOPMENT_SHA256 == deploy.sha(evidence / deploy.CANONICAL_AUDIT_PATH)
    assert deploy.CPU_AUDIT_SHA256 == core.CPU_AUDIT_SHA256
    assert deploy.CPU_AUDIT_SHA256 == {name: deploy.sha(evidence / name) for name in deploy.CPU_AUDIT_SHA256}
    for phase in ("deploy", "preflight", "final"):
        payload = deploy.build_bundle(phase)
        compile(deploy.render_remote(payload), phase, "exec")
        if phase == "deploy":
            assert set(payload["source"]) == set(deploy.SOURCE_HASHES)
            assert digest(base64.b64decode(payload["canonical_audit"])) == deploy.INDEPENDENT_DEVELOPMENT_SHA256
        else:
            assert "source" not in payload and "canonical_audit" not in payload


def test_admission_rehashes_real_retrieved_aggregate_metadata() -> None:
    root = deploy.HERE / "remote-evidence"
    admission = {
        "verified_training": {"candidate": deploy.TRAIN_OUTPUT,
                              "config_sha256": deploy.TRAINING_CONFIG_SHA256,
                              "train_done_sha256": deploy.TRAINING_DONE_SHA256,
                              "checkpoint_sha256": deploy.TRAINING_CHECKPOINT_SHA256},
        "accepted_development": {"campaign": deploy.BASE_OUTPUT, "selected_step": 512,
                                 "selected_checkpoint_sha256": deploy.SELECTED_CHECKPOINT_SHA256,
                                 "accepted_sha256": deploy.sha(root / deploy.BASE_OUTPUT / "development/ACCEPTED.json")},
        "independent_development_audit": {"sha256": deploy.INDEPENDENT_DEVELOPMENT_SHA256,
                                          "acceptance_gate_count": 79},
        "completed_cpu_audits": deploy.CPU_AUDIT_SHA256,
        "pinned_admission_sha256": deploy.expected_admission_hashes(root), "final_data_read": False,
    }
    deploy.validate_admission(root, admission)
