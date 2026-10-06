from __future__ import annotations

import base64
from contextlib import redirect_stdout
import fcntl
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from typing import Any

import pytest

import inspect_hardest_record_color_evaluation_v1 as inspector
import retrieve_record_order_training_v1 as transfer


HERE = Path(__file__).resolve().parent
DEPLOY = HERE / "deploy_hardest_record_color_evaluation_v1.py"


def deployer() -> Any:
    spec = importlib.util.spec_from_file_location("hardest_color_evaluation_deployer_tested", DEPLOY)
    assert spec and spec.loader
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


def write(root: Path, relative: str, value: Any) -> None:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True) + "\n")


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pin_deployer(value: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root, source = tmp_path / "remote", tmp_path / "source"
    root.mkdir()
    source.mkdir()
    evaluator = source / "evaluate_hardest_record_color_v1.py"
    supervisor = source / "supervise_hardest_record_color_evaluation_v1.py"
    evaluator.write_text('"""fixture evaluator"""\n')
    supervisor.write_text(
        "import fcntl, hashlib, json, os\nfrom pathlib import Path\n"
        f"ROOT=Path({str(root)!r})\n"
        "SOURCE=ROOT/'hardest-record-color-evaluation-src-v1'\n"
        "OUTPUT=ROOT/'hardest-record-color-evaluation-v1'\n"
        "def record(name):\n"
        " with (ROOT/'h100-campaign.lock').open('a+') as stream:\n"
        "  try: fcntl.flock(stream.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)\n"
        "  except BlockingIOError: pass\n"
        "  else: raise AssertionError('guard ran without campaign lock')\n"
        " with (ROOT/'events.jsonl').open('a') as stream: stream.write(json.dumps(name)+chr(10))\n"
        "def require_unset_numerical_overrides(): pass\n"
        "def verify_sources():\n"
        " record('source')\n"
        " return {'evaluation_source_manifest_sha256':hashlib.sha256((SOURCE/'deployment-manifest.json').read_bytes()).hexdigest(),"
        f"'training_source_manifest_sha256':{value.TRAINING_MANIFEST_SHA256!r},"
        f"'production_source_manifest_sha256':{value.PRODUCTION_MANIFEST_SHA256!r},"
        "'evaluator_sha256':hashlib.sha256((SOURCE/'evaluate_hardest_record_color_v1.py').read_bytes()).hexdigest()}\n"
        "def require_fresh_phase(phase):\n"
        " record('fresh')\n"
        " if phase!='development': raise AssertionError('wrong phase')\n"
        " if OUTPUT.exists(): raise FileExistsError('preserve evaluation')\n"
        "def evaluator_module(): return object()\n"
        "def verify_completed_training(evaluator):\n"
        " record('training')\n"
        " value=json.loads((ROOT/'training-evidence.json').read_text())\n"
        " if value.get('status')!='complete': raise RuntimeError('training incomplete')\n"
        " return value['verified_training']\n"
        "def gpu_admission():\n"
        " record('gpu')\n"
        " value=json.loads((ROOT/'gpu-admission.json').read_text())\n"
        " if not value.get('idle'): raise RuntimeError('selected GPUs occupied')\n"
        " return value\n"
    )
    files = {path.name: path for path in (evaluator, supervisor)}
    hashes = {name: sha(path) for name, path in files.items()}
    manifest = {"version": value.SOURCE, "files": hashes}
    manifest_sha = hashlib.sha256(
        (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode()
    ).hexdigest()
    checkpoints = {f"step-{step:05d}.pt": str(step).zfill(64) for step in (0, 32, 64, 96, 128)}
    monkeypatch.setattr(value, "ROOT", str(root))
    monkeypatch.setattr(value, "HERE", source)
    monkeypatch.setattr(value, "FILES", files)
    monkeypatch.setattr(value, "SOURCE_HASHES", hashes)
    monkeypatch.setattr(value, "EVALUATION_MANIFEST_SHA256", manifest_sha)
    monkeypatch.setattr(value, "TRAINING_CONFIG_SHA256", "a" * 64)
    monkeypatch.setattr(value, "TRAINING_DONE_SHA256", "b" * 64)
    monkeypatch.setattr(value, "TRAINING_CHECKPOINT_SHA256", checkpoints)
    write(root, value.HISTORICAL_CANONICAL_AUDIT, {
        "campaign": "record-order-evaluation-v2", "protocol_valid": True,
        "scientific_acceptance_passed": False, "verdict": "REJECTED.json",
    })
    monkeypatch.setattr(value, "HISTORICAL_CANONICAL_AUDIT_SHA256",
                        sha(root / value.HISTORICAL_CANONICAL_AUDIT))
    write(root, "training-evidence.json", {"status": "complete", "verified_training": {
        "candidate": "hardest-record-color-v1", "config_sha256": "a" * 64,
        "train_done_sha256": "b" * 64, "checkpoint_sha256": checkpoints,
    }})
    write(root, "gpu-admission.json", {"idle": True, "gpus": [0, 1, 2, 3]})
    return root


def execute_remote(value: Any, phase: str, monkeypatch: pytest.MonkeyPatch,
                   *, bundle: dict[str, Any] | None = None) -> dict[str, Any]:
    script = value.render_remote(value.build_bundle(phase) if bundle is None else bundle)
    environment, old_bytecode = dict(os.environ), sys.dont_write_bytecode
    cuda = SimpleNamespace(is_initialized=lambda: False)
    namespace: dict[str, Any] = {"__name__": "__main__", "__file__": "remote_inspector"}
    output = io.StringIO()
    try:
        with monkeypatch.context() as patch:
            patch.setitem(sys.modules, "torch", SimpleNamespace(cuda=cuda))
            with redirect_stdout(output):
                exec(compile(script, "remote", "exec"), namespace)
        return json.loads(output.getvalue())
    finally:
        if "lock" in namespace:
            namespace["lock"].close()
        os.environ.clear()
        os.environ.update(environment)
        sys.dont_write_bytecode = old_bytecode


def events(root: Path) -> list[str]:
    path = root / "events.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def test_deployer_identity_and_unresolved_pins_fail_closed_before_io(monkeypatch):
    value = deployer()
    assert value.HOST == "ubuntu@209.20.157.40"
    assert value.SOURCE == "hardest-record-color-evaluation-src-v1"
    assert value.CANDIDATE == "hardest-record-color-evaluation-v1"
    assert value.TRAINING_MANIFEST_SHA256 == (
        "06565608728663d20a3c27aa3e07f6a679faa989eeee91b79dfa0d8e5b761184"
    )
    assert value.HISTORICAL_CANONICAL_AUDIT_SHA256 == (
        "1ef88650fffb6849da27e15b02c78a8de4386e4be36278ada97f6cb1035e3f88"
    )
    monkeypatch.setattr(value, "TRAINING_CHECKPOINT_SHA256", None)
    monkeypatch.setattr(value, "SOURCE_HASHES", {name: None for name in value.SOURCE_HASHES})
    with pytest.raises(RuntimeError, match="unresolved immutable evaluation pins") as exc:
        value.build_bundle("deploy")
    assert "training_checkpoint_sha256" in str(exc.value)
    assert "source_hashes.evaluate_hardest_record_color_v1.py" in str(exc.value)


@pytest.mark.parametrize("phase", ["final", "gpu", "prepare", "audit"])
def test_deployer_exposes_no_final_or_generic_gpu_phase(phase: str):
    with pytest.raises(ValueError, match="only deploy, preflight, and development"):
        deployer().build_bundle(phase)


def test_pinned_bundle_is_code_only_and_uses_fixed_five_checkpoints(tmp_path, monkeypatch):
    value = deployer()
    pin_deployer(value, tmp_path, monkeypatch)
    bundle = value.build_bundle("deploy")
    assert set(bundle["files"]) == {
        "evaluate_hardest_record_color_v1.py",
        "supervise_hardest_record_color_evaluation_v1.py",
    }
    assert set(bundle["pins"]["training_checkpoint_sha256"]) == {
        f"step-{step:05d}.pt" for step in (0, 32, 64, 96, 128)
    }
    assert bundle["pins"]["historical_canonical_audit"] == (
        "record-order-evaluation-v2/independent-development-validation.json"
    )
    assert "runtime_recovery" not in json.dumps(bundle)


def test_deploy_binds_historical_canonical_audit_without_failed_candidate_receipts(
        tmp_path, monkeypatch):
    value = deployer()
    root = pin_deployer(value, tmp_path, monkeypatch)
    receipt = execute_remote(value, "deploy", monkeypatch)
    assert receipt["status"] == "deployed"
    assert receipt["private_tensors_transferred"] is False
    assert receipt["frozen_datasets_transferred"] is False
    assert receipt["historical_canonical_audit"]["campaign"] == "record-order-evaluation-v2"
    assert not any("evaluation-v1-preflight-FAILED" in path.name for path in root.iterdir())


def test_changed_historical_audit_refuses_deploy_before_source_creation(tmp_path, monkeypatch):
    value = deployer()
    root = pin_deployer(value, tmp_path, monkeypatch)
    write(root, value.HISTORICAL_CANONICAL_AUDIT, {"changed": True})
    with pytest.raises(RuntimeError, match="historical canonical audit differs"):
        execute_remote(value, "deploy", monkeypatch)
    assert not (root / value.SOURCE).exists()


def test_shared_campaign_lock_blocks_every_phase_before_writes(tmp_path, monkeypatch):
    value = deployer()
    root = pin_deployer(value, tmp_path, monkeypatch)
    with (root / "h100-campaign.lock").open("a+") as stream:
        fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(BlockingIOError):
            execute_remote(value, "deploy", monkeypatch)
    assert not (root / value.SOURCE).exists()


def test_preflight_is_cpu_only_under_lock_and_duplicate_is_preserved(tmp_path, monkeypatch):
    value = deployer()
    root = pin_deployer(value, tmp_path, monkeypatch)
    execute_remote(value, "deploy", monkeypatch)
    receipt = execute_remote(value, "preflight", monkeypatch)
    assert receipt["status"] == "complete" and receipt["cpu_only"] is True
    assert receipt["cuda_initialized"] is False
    assert receipt["verified_training"]["candidate"] == "hardest-record-color-v1"
    assert events(root) == ["source", "fresh", "training", "source"]
    completed = root / f"{value.CANDIDATE}-preflight.json"
    original = completed.read_bytes()
    with pytest.raises(FileExistsError, match="preserve prior"):
        execute_remote(value, "preflight", monkeypatch)
    assert completed.read_bytes() == original and "gpu" not in events(root)


def test_deployed_source_mutation_refuses_preflight_before_reservation(tmp_path, monkeypatch):
    value = deployer()
    root = pin_deployer(value, tmp_path, monkeypatch)
    execute_remote(value, "deploy", monkeypatch)
    evaluator = root / value.SOURCE / "evaluate_hardest_record_color_v1.py"
    evaluator.chmod(0o644)
    evaluator.write_text("# changed\n")
    with pytest.raises(ValueError, match="deployed evaluation source differs"):
        execute_remote(value, "preflight", monkeypatch)
    assert not (root / f"{value.CANDIDATE}-preflight-reserved.json").exists()


def test_failed_cpu_preflight_is_immutable_and_never_queries_gpu(tmp_path, monkeypatch):
    value = deployer()
    root = pin_deployer(value, tmp_path, monkeypatch)
    execute_remote(value, "deploy", monkeypatch)
    write(root, "training-evidence.json", {"status": "running"})
    with pytest.raises(RuntimeError, match="training incomplete"):
        execute_remote(value, "preflight", monkeypatch)
    failed = root / f"{value.CANDIDATE}-preflight-FAILED.json"
    original = failed.read_bytes()
    assert json.loads(original)["status"] == "failed" and "gpu" not in events(root)
    with pytest.raises(FileExistsError):
        execute_remote(value, "preflight", monkeypatch)
    assert failed.read_bytes() == original


def test_development_requires_completed_preflight_before_gpu_admission(tmp_path, monkeypatch):
    value = deployer()
    root = pin_deployer(value, tmp_path, monkeypatch)
    execute_remote(value, "deploy", monkeypatch)
    with pytest.raises(FileNotFoundError):
        execute_remote(value, "development", monkeypatch)
    assert "gpu" not in events(root)
    assert not list(root.glob(f"{value.CANDIDATE}-development-launch*"))


def test_development_preserves_gpu_admission_failure_without_reservation(tmp_path, monkeypatch):
    value = deployer()
    root = pin_deployer(value, tmp_path, monkeypatch)
    execute_remote(value, "deploy", monkeypatch)
    execute_remote(value, "preflight", monkeypatch)
    write(root, "gpu-admission.json", {"idle": False})
    with pytest.raises(RuntimeError, match="selected GPUs occupied"):
        execute_remote(value, "development", monkeypatch)
    assert events(root)[-5:] == ["source", "fresh", "training", "source", "gpu"]
    assert not list(root.glob(f"{value.CANDIDATE}-development-launch*"))


def test_development_launch_is_single_use_and_failure_receipts_are_preserved(tmp_path, monkeypatch):
    value = deployer()
    root = pin_deployer(value, tmp_path, monkeypatch)
    execute_remote(value, "deploy", monkeypatch)
    execute_remote(value, "preflight", monkeypatch)
    calls: list[list[str]] = []

    def fail_launch(command: list[str], **kwargs: Any) -> Any:
        calls.append(command)
        raise OSError("fixture launch failure")

    monkeypatch.setattr(value.subprocess, "Popen", fail_launch)
    with pytest.raises(OSError, match="fixture launch failure"):
        execute_remote(value, "development", monkeypatch)
    expected = [str(root / "runtime-v2/bin/python"), "-u",
                str(root / value.SOURCE / "supervise_hardest_record_color_evaluation_v1.py"),
                "--phase", "development"]
    assert calls == [expected]
    reserved = root / f"{value.CANDIDATE}-development-launch-reserved.json"
    failed = root / f"{value.CANDIDATE}-development-launch-FAILED.json"
    assert reserved.is_file() and failed.is_file()
    originals = reserved.read_bytes(), failed.read_bytes()
    with pytest.raises(FileExistsError, match="preserve prior"):
        execute_remote(value, "development", monkeypatch)
    assert (reserved.read_bytes(), failed.read_bytes()) == originals


def test_inspector_incomplete_status_is_available_while_pins_are_unresolved(tmp_path, monkeypatch):
    monkeypatch.setattr(inspector, "TRAIN_DONE_SHA256", None)
    write(tmp_path, f"{inspector.EVALUATION}-development-supervisor.json", {"status": "running"})
    result = inspector.collect_evaluation(tmp_path)
    assert result["complete"] is False and result["files"] == {}


def test_incomplete_failure_returns_only_safe_receipt_log_and_progress_summaries(tmp_path):
    supervisor = {
        "status": "failed", "stage": "development", "phase": "development",
        "pid": 123, "worker_pid": 456, "error": "secret exception detail",
        "traceback": "private traceback", "case_id": "private-case",
        "base_id": "private-base", "input_ids": [1, 2, 3],
    }
    write(tmp_path, f"{inspector.EVALUATION}-development-supervisor.json", supervisor)
    supervisor_log = tmp_path / f"{inspector.EVALUATION}-development-supervisor.log"
    worker_log = tmp_path / f"{inspector.EVALUATION}-development.log"
    supervisor_log.write_text("secret exception detail\nprivate-case\n")
    worker_log.write_text("private traceback\nprivate-base\n")
    progress = tmp_path / inspector.EVALUATION / "progress.jsonl"
    progress.parent.mkdir(parents=True)
    progress.write_text(json.dumps({
        "status": "running", "stage": "development", "completed": 8, "total": 20,
        "case_id": "private-progress-case", "generated_tokens": [7, 8],
    }) + "\n")
    result = inspector.collect_evaluation(tmp_path)
    assert result["supervisor"] == {
        "status": "failed", "stage": "development", "phase": "development",
        "pid": 123, "worker_pid": 456, "sha256": sha(
            tmp_path / f"{inspector.EVALUATION}-development-supervisor.json"),
        "has_error": True,
    }
    assert result["logs"] == {
        supervisor_log.name: {"bytes": supervisor_log.stat().st_size,
                              "sha256": sha(supervisor_log)},
        worker_log.name: {"bytes": worker_log.stat().st_size, "sha256": sha(worker_log)},
    }
    assert result["progress"][0]["completed"] == 8
    serialized = json.dumps(result, sort_keys=True)
    for private in ("secret exception detail", "private traceback", "private-case",
                    "private-base", "private-progress-case", "generated_tokens", "input_ids"):
        assert private not in serialized


def test_rendered_remote_incomplete_failure_does_not_return_private_text(tmp_path, monkeypatch):
    write(tmp_path, f"{inspector.EVALUATION}-development-supervisor.json", {
        "status": "failed", "pid": 99, "error": "remote secret", "case_id": "remote-private",
    })
    log = tmp_path / f"{inspector.EVALUATION}-development.log"
    log.write_text("remote secret remote-private\n")
    monkeypatch.setattr(transfer, "REMOTE_ROOT", str(tmp_path))
    call = subprocess.run([sys.executable, "-"], input=inspector.evaluation_remote_script(),
                          text=True, capture_output=True, timeout=20, check=True)
    result = json.loads(call.stdout)
    assert result["supervisor"]["status"] == "failed"
    assert result["logs"][log.name]["bytes"] == log.stat().st_size
    assert "remote secret" not in call.stdout and "remote-private" not in call.stdout


def test_inspector_terminal_status_fails_closed_on_unresolved_pins(tmp_path, monkeypatch):
    monkeypatch.setattr(inspector, "TRAIN_DONE_SHA256", None)
    write(tmp_path, f"{inspector.EVALUATION}-development-supervisor.json", {
        "status": "development_rejected",
    })
    write(tmp_path, f"{inspector.EVALUATION}/development/DONE.json", {})
    with pytest.raises(RuntimeError, match="unresolved immutable evaluation pins"):
        inspector.collect_evaluation(tmp_path)


def completed_fixture(root: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    verdict, stage = "REJECTED.json", f"{inspector.EVALUATION}/development"
    for relative in inspector.evaluation_files(verdict):
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        if relative.endswith(".jsonl"):
            count = 3840 if relative.endswith("paired-rows.jsonl") else 512
            authorized = json.dumps({"case_id": "authorized-completed-row",
                                     "generated_tokens": [11, 12]}) + "\n"
            path.write_text(authorized + "{}\n" * (count - 1))
        else:
            write(root, relative, {})
    config = root / inspector.TRAIN_CANDIDATE / "config.json"
    done_path = root / inspector.TRAIN_CANDIDATE / "train/DONE.json"
    write(root, str(config.relative_to(root)), {"candidate": inspector.TRAIN_CANDIDATE})
    write(root, str(done_path.relative_to(root)), {"updates": 128})
    eval_manifest = root / inspector.EVAL_SOURCE / "deployment-manifest.json"
    checkpoints = {f"step-{step:05d}.pt": str(step).zfill(64) for step in (0, 32, 64, 96, 128)}
    monkeypatch.setattr(inspector, "EVAL_SOURCE_SHA256", sha(eval_manifest))
    monkeypatch.setattr(inspector, "TRAIN_CONFIG_SHA256", sha(config))
    monkeypatch.setattr(inspector, "TRAIN_DONE_SHA256", sha(done_path))
    monkeypatch.setattr(inspector, "TRAIN_CHECKPOINT_SHA256", checkpoints)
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
        "campaign": inspector.EVALUATION, "phase": "development",
        "source_version": inspector.EVAL_SOURCE, "training_campaign": inspector.TRAIN_CANDIDATE,
        "training_source_manifest_sha256": inspector.TRAIN_SOURCE_SHA256,
        "evaluation_source_manifest_sha256": sha(eval_manifest),
        "status": "development_rejected", "completed": [exit_record],
        "verified_training": {"candidate": inspector.TRAIN_CANDIDATE,
                              "config_sha256": sha(config), "train_done_sha256": sha(done_path),
                              "checkpoint_sha256": checkpoints},
    })
    return inspector.collect_evaluation(root)


def test_completed_inspection_retrieves_exact_20_metadata_artifacts(tmp_path, monkeypatch):
    result = completed_fixture(tmp_path, monkeypatch)
    assert result["complete"] is True and result["verdict"] == "REJECTED.json"
    assert set(result["files"]) == inspector.evaluation_files("REJECTED.json")
    assert len(result["files"]) == 20
    assert not any("/final/" in name or name.endswith("paired-cases.json")
                   for name in result["files"])
    paired = result["files"][
        f"{inspector.EVALUATION}/development/paired-rows.jsonl"
    ]
    assert b"authorized-completed-row" in base64.b64decode(paired["base64"])


def test_completed_inspection_rejects_nonfixed_checkpoint_set(tmp_path, monkeypatch):
    completed_fixture(tmp_path, monkeypatch)
    monkeypatch.setattr(inspector, "TRAIN_CHECKPOINT_SHA256", {"step-00000.pt": "0" * 64})
    with pytest.raises(ValueError, match="five-checkpoint"):
        inspector.collect_evaluation(tmp_path)
