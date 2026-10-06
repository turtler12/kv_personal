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
import sys
from types import SimpleNamespace
from typing import Any

import pytest


SCRIPT = Path(__file__).with_name("deploy_record_order_evaluation_v2.py")


def module() -> Any:
    spec = importlib.util.spec_from_file_location("record_order_evaluation_deployer_tested", SCRIPT)
    assert spec and spec.loader
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


def write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True) + "\n")


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fixture(value: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The remote script runs locally against a contract double; it never invokes SSH."""
    root = tmp_path / "original-host"
    root.mkdir()
    for name in ("record-order-evaluation-v1-deployment.json",
                 "record-order-evaluation-v1-preflight-reserved.json",
                 "record-order-evaluation-v1-preflight-FAILED.json"):
        (root / name).write_bytes((SCRIPT.parent / "remote-evidence" / name).read_bytes())
    local = tmp_path / "local-source"
    local.mkdir()
    monkeypatch.setattr(value, "ROOT", str(root))
    monkeypatch.setattr(value, "HERE", local)
    supervisor = local / "supervise_record_order_evaluation_v2.py"
    supervisor.write_text(
        "import fcntl, hashlib, json, os\nfrom pathlib import Path\n"
        f"ROOT = Path({str(root)!r})\n"
        "SOURCE = ROOT / 'record-order-evaluation-src-v2'\n"
        "OUTPUT = ROOT / 'record-order-evaluation-v2'\n"
        "def record(name):\n"
        "    with (ROOT / 'h100-campaign.lock').open('a+') as other:\n"
        "        try: fcntl.flock(other.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)\n"
        "        except BlockingIOError: pass\n"
        "        else: raise AssertionError('admission guard ran without campaign lock')\n"
        "    with (ROOT / 'guard-events.jsonl').open('a') as stream:\n"
        "        stream.write(json.dumps({'guard': name}) + chr(10))\n"
        "def require_unset_numerical_overrides():\n"
        "    assert not any(key in os.environ for key in "
        "('CUBLAS_WORKSPACE_CONFIG', 'CUDA_LAUNCH_BLOCKING', 'NVIDIA_TF32_OVERRIDE'))\n"
        "def verify_sources():\n"
        "    record('source')\n"
        "    return {'evaluation_source_manifest_sha256': hashlib.sha256("
        "(SOURCE / 'deployment-manifest.json').read_bytes()).hexdigest(), "
        f"'training_source_manifest_sha256': {value.TRAINING_MANIFEST_SHA256!r}}}\n"
        "def require_fresh_phase(phase):\n"
        "    assert phase == 'development'\n"
        "    record('fresh')\n"
        "    paths = [OUTPUT] + [ROOT / ('record-order-evaluation-v2-development' + suffix)\n"
        "        for suffix in ('-supervisor.json', '-FAILED.json', '.log', '-exit.json')]\n"
        "    if any(path.exists() for path in paths): raise FileExistsError('preserve evaluation')\n"
        "def evaluator_module(): return object()\n"
        "def verify_completed_training(evaluator):\n"
        "    record('training')\n"
        "    assert os.environ['CUDA_VISIBLE_DEVICES'] == ''\n"
        "    data = json.loads((ROOT / 'training-evidence.json').read_text())\n"
        "    if data['status'] != 'complete': raise RuntimeError('training has not completed')\n"
        "    if data.get('initialize_cuda'):\n"
        "        import torch\n"
        "        torch.cuda.initialized = True\n"
        "    return data['verified_training']\n"
        "def gpu_admission():\n"
        "    record('gpu')\n"
        "    data = json.loads((ROOT / 'gpu-admission.json').read_text())\n"
        "    if not data['idle']: raise RuntimeError('selected GPUs occupied')\n"
        "    return data\n"
    )
    evaluator = local / "evaluate_record_order_v2.py"
    evaluator.write_text('"""Fixture evaluator; no GPU or model actions."""\n')
    files = {path.name: path for path in (supervisor, evaluator)}
    monkeypatch.setattr(value, "FILES", files)
    monkeypatch.setattr(value, "SOURCE_HASHES", {name: sha(path) for name, path in files.items()})
    manifest = {"version": value.SOURCE, "files": value.SOURCE_HASHES}
    manifest_bytes = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode()
    monkeypatch.setattr(value, "EVALUATION_MANIFEST_SHA256", hashlib.sha256(manifest_bytes).hexdigest())
    write(root / "training-evidence.json", {
        "status": "complete", "verified_training": {
            "candidate": "record-order-v1", "train_done_sha256": "a" * 64,
            "config_sha256": value.TRAINING_CONFIG_SHA256,
            "checkpoint_sha256": {"step-00128.pt": "b" * 64},
        },
    })
    write(root / "gpu-admission.json", {"idle": True, "preserved_other_gpu_process": 99})
    return root


def execute_remote(value, phase, monkeypatch, *, bundle=None, cuda_initialized=False):
    script = value.render_remote(value.build_bundle(phase) if bundle is None else bundle)
    environment = dict(os.environ)
    old_bytecode = sys.dont_write_bytecode
    state = SimpleNamespace(initialized=cuda_initialized)
    state.is_initialized = lambda: state.initialized
    namespace: dict[str, Any] = {"__name__": "__main__"}
    stdout = io.StringIO()
    try:
        with monkeypatch.context() as patch:
            patch.setitem(sys.modules, "torch", SimpleNamespace(cuda=state))
            with redirect_stdout(stdout):
                exec(compile(script, "local_remote_script_test", "exec"), namespace)
        return json.loads(stdout.getvalue())
    finally:
        if "lock" in namespace:
            namespace["lock"].close()
        os.environ.clear()
        os.environ.update(environment)
        sys.dont_write_bytecode = old_bytecode


def events(root):
    path = root / "guard-events.jsonl"
    return [json.loads(line)["guard"] for line in path.read_text().splitlines()] if path.exists() else []


def test_real_source_bundle_is_exact_frozen_code_only():
    value = module()
    bundle = value.build_bundle("deploy")
    assert set(bundle["files"]) == {
        "evaluate_record_order_v2.py", "supervise_record_order_evaluation_v2.py",
    }
    assert bundle["manifest"]["files"] == value.SOURCE_HASHES
    assert set(bundle) == {"root", "source", "candidate", "phase", "manifest", "files", "pins"}
    assert bundle["pins"] == {
        "evaluation_manifest_sha256": "4455c86b3fd167582504d88b555eb682eeca9ec3175399d3155586c4938944e9",
        "training_manifest_sha256": "fc3d560b98b8cb164fdb7e1865c4cf3fe5f14d6267126e51b5d76a7f8bf5ef66",
        "training_config_sha256": "c1a468265c3c8241c66c8b15676d3512546bb05ba31b5f5ccf584ea9abc260c5",
    }
    assert (json.dumps(bundle["manifest"], indent=2, sort_keys=True) + "\n").encode() == (
        SCRIPT.with_name("deployment-manifest-record-order-evaluation-v2.json").read_bytes()
    )
    assert value.HOST == "ubuntu@209.20.157.40"


@pytest.mark.parametrize("phase", ["final", "gpu", "launch", "prepare"])
def test_no_final_or_generic_gpu_entrypoint(phase):
    value = module()
    with pytest.raises(ValueError, match="only deploy, preflight, and development"):
        value.build_bundle(phase)
    with pytest.raises(SystemExit) as exc:
        value.main([phase])
    assert exc.value.code == 2


def test_local_source_hash_change_is_refused_before_remote_call(tmp_path, monkeypatch):
    value = module()
    fixture(value, tmp_path, monkeypatch)
    value.FILES["evaluate_record_order_v2.py"].write_text("# changed\n")
    with pytest.raises(ValueError, match="frozen local evaluation source differs"):
        value.build_bundle("deploy")


def test_local_manifest_pin_change_is_refused_before_remote_call(tmp_path, monkeypatch):
    value = module()
    fixture(value, tmp_path, monkeypatch)
    monkeypatch.setattr(value, "EVALUATION_MANIFEST_SHA256", "0" * 64)
    monkeypatch.setattr(
        value.subprocess, "run", lambda *args, **kwargs: pytest.fail("unexpected network call")
    )
    with pytest.raises(ValueError, match="frozen local evaluation manifest"):
        value.main(["deploy"])


def test_deploy_only_writes_two_source_files_manifest_and_receipt(tmp_path, monkeypatch):
    value = module()
    root = fixture(value, tmp_path, monkeypatch)
    receipt = execute_remote(value, "deploy", monkeypatch)
    source = root / value.SOURCE
    assert {path.name for path in source.iterdir()} == set(value.SOURCE_HASHES) | {"deployment-manifest.json"}
    assert all(path.stat().st_mode & 0o222 == 0 for path in source.iterdir())
    assert receipt["status"] == "deployed"
    assert receipt["private_tensors_transferred"] is False
    assert receipt["frozen_datasets_transferred"] is False
    assert receipt["source_manifest_sha256"] == sha(source / "deployment-manifest.json")
    assert events(root) == []
    assert not (root / value.CANDIDATE).exists()
    original = (source / "deployment-manifest.json").read_bytes()
    with pytest.raises(FileExistsError, match="preserve prior"):
        execute_remote(value, "deploy", monkeypatch)
    assert (source / "deployment-manifest.json").read_bytes() == original


@pytest.mark.parametrize("mutation", ["hash", "extra_file", "phase", "version", "syntax"])
def test_remote_upload_refuses_invalid_bundle_without_source_creation(tmp_path, monkeypatch, mutation):
    value = module()
    root = fixture(value, tmp_path, monkeypatch)
    bundle = value.build_bundle("deploy")
    name = "evaluate_record_order_v2.py"
    if mutation == "hash":
        bundle["files"][name] = base64.b64encode(b"# changed\n").decode()
    elif mutation == "extra_file":
        bundle["files"]["private.pt"] = base64.b64encode(b"private").decode()
    elif mutation == "phase":
        bundle["phase"] = "final"
    elif mutation == "version":
        bundle["manifest"]["version"] = "other-version"
    else:
        raw = b"invalid python ("
        bundle["files"][name] = base64.b64encode(raw).decode()
        bundle["manifest"]["files"][name] = hashlib.sha256(raw).hexdigest()
    with pytest.raises((ValueError, SyntaxError)):
        execute_remote(value, "deploy", monkeypatch, bundle=bundle)
    assert not (root / value.SOURCE).exists()


def test_remote_manifest_pin_is_required_before_any_source_write(tmp_path, monkeypatch):
    value = module()
    root = fixture(value, tmp_path, monkeypatch)
    bundle = value.build_bundle("deploy")
    bundle["pins"]["evaluation_manifest_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="frozen evaluation manifest"):
        execute_remote(value, "deploy", monkeypatch, bundle=bundle)
    assert not (root / value.SOURCE).exists()
    assert not (root / (value.CANDIDATE + "-deployment.json")).exists()


def test_preflight_reuses_cpu_training_guard_under_lock_without_gpu_query(tmp_path, monkeypatch):
    value = module()
    root = fixture(value, tmp_path, monkeypatch)
    execute_remote(value, "deploy", monkeypatch)
    receipt = execute_remote(value, "preflight", monkeypatch)
    assert receipt["status"] == "complete" and receipt["phase"] == "preflight"
    assert receipt["cpu_only"] is True and receipt["cuda_initialized"] is False
    assert receipt["verified_training"]["candidate"] == "record-order-v1"
    assert events(root) == ["source", "fresh", "training", "source"]
    assert receipt["reservation_sha256"] == sha(root / (value.CANDIDATE + "-preflight-reserved.json"))
    assert receipt["deployment_receipt_sha256"] == sha(root / (value.CANDIDATE + "-deployment.json"))
    assert not (root / value.CANDIDATE).exists()
    with pytest.raises(FileExistsError, match="preserve prior"):
        execute_remote(value, "preflight", monkeypatch)


@pytest.mark.parametrize("mutation", ["missing", "manifest", "files", "transfer_claim"])
def test_incomplete_deployment_cannot_be_promoted_to_preflight(tmp_path, monkeypatch, mutation):
    value = module()
    root = fixture(value, tmp_path, monkeypatch)
    execute_remote(value, "deploy", monkeypatch)
    path = root / (value.CANDIDATE + "-deployment.json")
    if mutation == "missing":
        path.unlink()
    else:
        data = json.loads(path.read_text())
        if mutation == "manifest":
            data["source_manifest_sha256"] = "0" * 64
        elif mutation == "files":
            data["files"] = {}
        else:
            data["frozen_datasets_transferred"] = True
        write(path, data)
    with pytest.raises((FileNotFoundError, RuntimeError)):
        execute_remote(value, "preflight", monkeypatch)
    assert events(root) == []
    assert not (root / (value.CANDIDATE + "-preflight-reserved.json")).exists()


def test_preflight_rejects_wrong_training_manifest_before_reservation(tmp_path, monkeypatch):
    value = module()
    root = fixture(value, tmp_path, monkeypatch)
    execute_remote(value, "deploy", monkeypatch)
    bundle = value.build_bundle("preflight")
    bundle["pins"]["training_manifest_sha256"] = "0" * 64
    with pytest.raises((ValueError, RuntimeError), match="evaluation/training manifest|predecessor failure receipt chain"):
        execute_remote(value, "preflight", monkeypatch, bundle=bundle)
    assert events(root) == []  # Recovery binding now refuses before source admission.
    assert not (root / (value.CANDIDATE + "-preflight-reserved.json")).exists()


@pytest.mark.parametrize("field", ["candidate", "config_sha256"])
def test_preflight_rejects_wrong_completed_training_binding(tmp_path, monkeypatch, field):
    value = module()
    root = fixture(value, tmp_path, monkeypatch)
    execute_remote(value, "deploy", monkeypatch)
    path = root / "training-evidence.json"
    evidence = json.loads(path.read_text())
    evidence["verified_training"][field] = "attention-response-v1" if field == "candidate" else "0" * 64
    write(path, evidence)
    with pytest.raises(RuntimeError, match="completed training identity/config"):
        execute_remote(value, "preflight", monkeypatch)
    assert (root / (value.CANDIDATE + "-preflight-FAILED.json")).is_file()
    assert not (root / (value.CANDIDATE + "-preflight.json")).exists()
    assert "gpu" not in events(root)


@pytest.mark.parametrize("mutation", ["incomplete", "cuda_before", "cuda_during"])
def test_failed_cpu_preflight_is_preserved_and_cannot_be_retried(tmp_path, monkeypatch, mutation):
    value = module()
    root = fixture(value, tmp_path, monkeypatch)
    execute_remote(value, "deploy", monkeypatch)
    evidence = json.loads((root / "training-evidence.json").read_text())
    if mutation == "incomplete":
        evidence["status"] = "running"
    elif mutation == "cuda_during":
        evidence["initialize_cuda"] = True
    write(root / "training-evidence.json", evidence)
    with pytest.raises(RuntimeError, match="completed|CUDA"):
        execute_remote(value, "preflight", monkeypatch, cuda_initialized=mutation == "cuda_before")
    failed = root / (value.CANDIDATE + "-preflight-FAILED.json")
    original = failed.read_bytes()
    assert json.loads(original)["status"] == "failed"
    assert not (root / (value.CANDIDATE + "-preflight.json")).exists()
    assert "gpu" not in events(root)
    with pytest.raises(FileExistsError):
        execute_remote(value, "preflight", monkeypatch)
    assert failed.read_bytes() == original


def install_launch_double(value, root, monkeypatch, *, fail=False):
    calls = []

    def launch(command, **kwargs):
        calls.append(command)
        assert command == [str(root / "runtime-v2/bin/python"), "-u",
                           str(root / value.SOURCE / "supervise_record_order_evaluation_v2.py"),
                           "--phase", "development"]
        assert kwargs["cwd"] == root / value.SOURCE
        assert kwargs["env"]["CUDA_VISIBLE_DEVICES"] == ""
        assert kwargs["env"]["PYTHONPATH"] == str(root / "src-v10/research")
        assert kwargs["start_new_session"] is True
        with (root / "h100-campaign.lock").open("a+") as inherited:
            fcntl.flock(inherited.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        if fail:
            raise OSError("launch fixture failure")
        return SimpleNamespace(pid=12345)

    monkeypatch.setattr(value.subprocess, "Popen", launch)
    return calls


def test_development_rechecks_and_reserves_exactly_one_launch(tmp_path, monkeypatch):
    value = module()
    root = fixture(value, tmp_path, monkeypatch)
    execute_remote(value, "deploy", monkeypatch)
    execute_remote(value, "preflight", monkeypatch)
    calls = install_launch_double(value, root, monkeypatch)
    receipt = execute_remote(value, "development", monkeypatch)
    assert len(calls) == 1 and receipt["worker_pid"] == 12345
    assert receipt["status"] == "launched"
    assert events(root)[-5:] == ["source", "fresh", "training", "source", "gpu"]
    assert receipt["admission"]["preserved_other_gpu_process"] == 99
    assert receipt["preflight_sha256"] == sha(root / (value.CANDIDATE + "-preflight.json"))
    reserved = root / (value.CANDIDATE + "-development-launch-reserved.json")
    assert receipt["reservation_sha256"] == sha(reserved)
    original = reserved.read_bytes()
    with pytest.raises(FileExistsError):
        execute_remote(value, "development", monkeypatch)
    assert len(calls) == 1 and reserved.read_bytes() == original
    assert not (root / value.CANDIDATE / "final").exists()


@pytest.mark.parametrize("mutation", ["missing", "not_complete", "cuda_claim", "training_changed",
                                     "source_changed", "busy_gpu"])
def test_development_refuses_bad_admission_before_launch(tmp_path, monkeypatch, mutation):
    value = module()
    root = fixture(value, tmp_path, monkeypatch)
    execute_remote(value, "deploy", monkeypatch)
    if mutation != "missing":
        execute_remote(value, "preflight", monkeypatch)
    if mutation in ("not_complete", "cuda_claim"):
        path = root / (value.CANDIDATE + "-preflight.json")
        data = json.loads(path.read_text())
        data["status" if mutation == "not_complete" else "cuda_initialized"] = "running" if mutation == "not_complete" else True
        write(path, data)
    elif mutation == "training_changed":
        path = root / "training-evidence.json"
        data = json.loads(path.read_text())
        data["verified_training"]["train_done_sha256"] = "c" * 64
        write(path, data)
    elif mutation == "source_changed":
        path = root / value.SOURCE / "evaluate_record_order_v2.py"
        path.chmod(0o644)
        path.write_text("# modified remotely\n")
    elif mutation == "busy_gpu":
        write(root / "gpu-admission.json", {"idle": False})
    calls = install_launch_double(value, root, monkeypatch)
    with pytest.raises((FileNotFoundError, RuntimeError, ValueError)):
        execute_remote(value, "development", monkeypatch)
    assert calls == []
    assert not (root / (value.CANDIDATE + "-development-launch-reserved.json")).exists()


def test_worker_launch_failure_preserves_reservation_and_failure(tmp_path, monkeypatch):
    value = module()
    root = fixture(value, tmp_path, monkeypatch)
    execute_remote(value, "deploy", monkeypatch)
    execute_remote(value, "preflight", monkeypatch)
    calls = install_launch_double(value, root, monkeypatch, fail=True)
    with pytest.raises(OSError, match="launch fixture failure"):
        execute_remote(value, "development", monkeypatch)
    assert len(calls) == 1
    assert (root / (value.CANDIDATE + "-development-launch-FAILED.json")).is_file()
    assert not (root / (value.CANDIDATE + "-development-launch.json")).exists()
    with pytest.raises(FileExistsError):
        execute_remote(value, "development", monkeypatch)
    assert len(calls) == 1


@pytest.mark.parametrize("phase", ["deploy", "preflight", "development"])
def test_every_remote_phase_refuses_busy_campaign_lock(tmp_path, monkeypatch, phase):
    value = module()
    root = fixture(value, tmp_path, monkeypatch)
    with (root / "h100-campaign.lock").open("a+") as existing:
        fcntl.flock(existing.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(BlockingIOError):
            execute_remote(value, phase, monkeypatch)
    assert not (root / value.SOURCE).exists()


def test_cli_uses_original_host_runtime_and_preserves_local_receipt(tmp_path, monkeypatch):
    value = module()
    fixture(value, tmp_path, monkeypatch)
    calls = []

    def run(command, **kwargs):
        calls.append(command)
        assert "ubuntu@209.20.157.40" in command
        assert command[-1] == "-" and command[-2] == f"{value.ROOT}/runtime-v2/bin/python"
        assert "CUDA_VISIBLE_DEVICES=" in command and "PYTHONHASHSEED=0" in command
        assert "subprocess.Popen" in kwargs["input"]
        return SimpleNamespace(returncode=0, stdout=json.dumps({"status": "deployed"}), stderr="")

    monkeypatch.setattr(value.subprocess, "run", run)
    value.main(["deploy"])
    assert len(calls) == 1
    receipt = value.HERE / "remote-evidence" / f"{value.CANDIDATE}-deploy-receipt.json"
    assert json.loads(receipt.read_text())["status"] == "deployed"
    with pytest.raises(FileExistsError, match="local phase receipt"):
        value.main(["deploy"])
    assert len(calls) == 1


@pytest.mark.parametrize("mutation", ["failed_hash", "prior_output", "prior_final", "prior_development", "preflight_completed"])
def test_v2_preserves_failed_v1_and_refuses_changed_recovery(tmp_path, monkeypatch, mutation):
    value = module()
    root = fixture(value, tmp_path, monkeypatch)
    if mutation == "failed_hash":
        write(root / "record-order-evaluation-v1-preflight-FAILED.json", {"changed": True})
    else:
        names = {"prior_output": "record-order-evaluation-v1/something.json",
                 "prior_final": "record-order-evaluation-v1-final-launch.json",
                 "prior_development": "record-order-evaluation-v1-development-supervisor.json",
                 "preflight_completed": "record-order-evaluation-v1-preflight.json"}
        write(root / names[mutation], {"must_preserve": True})
    with pytest.raises((RuntimeError, FileExistsError)):
        execute_remote(value, "deploy", monkeypatch)
    assert not (root / value.SOURCE).exists()


def test_v2_deployment_records_exact_failed_predecessor_lineage(tmp_path, monkeypatch):
    value = module()
    root = fixture(value, tmp_path, monkeypatch)
    originals = {n: (root / n).read_bytes() for n in ("record-order-evaluation-v1-deployment.json",
                 "record-order-evaluation-v1-preflight-reserved.json",
                 "record-order-evaluation-v1-preflight-FAILED.json")}
    receipt = execute_remote(value, "deploy", monkeypatch)
    expected = json.loads((SCRIPT.parent / "record-order-runtime-recovery-v2.json").read_text())
    assert receipt["runtime_recovery"] == expected
    assert all((root / n).read_bytes() == raw for n, raw in originals.items())
