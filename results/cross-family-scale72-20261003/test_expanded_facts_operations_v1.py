"""Focused once-only, lock, privacy, and source-binding tests for expanded-facts ops."""
from __future__ import annotations

import base64
import fcntl
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
from types import SimpleNamespace
from typing import Any

import pytest


HERE = Path(__file__).resolve().parent


def load(name: str):
    path = HERE / name
    spec = importlib.util.spec_from_file_location(name.removesuffix(".py") + "_tested", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def configure_deployer(value: Any, root: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    rows_raw = b"row\n"
    provenance_raw = b"{}\n"
    done_value = {"requests": 2816, "rows_sha256": digest(rows_raw),
                  "provenance_sha256": digest(provenance_raw)}
    done_raw = (json.dumps(done_value, sort_keys=True) + "\n").encode()
    audit = {"protocol_valid": True, "diagnostic_only": True, "final_data_used": False,
             "diagnostic_done_sha256": digest(done_raw), "rows_sha256": digest(rows_raw)}
    audit_raw = (json.dumps(audit, sort_keys=True) + "\n").encode()
    policy = {"schema_version": "scale72-expanded-facts-policy/v1",
              "candidate": value.OUTPUT, "source_version": value.SOURCE}
    files: dict[str, bytes] = {}
    for name in value.SOURCE_HASHES:
        if name == "policy.json":
            continue
        if name == "independent-early-layer-validation.json":
            files[name] = audit_raw
        elif name == "supervise_expanded_facts_v1.py":
            files[name] = (
                "from pathlib import Path\n"
                f"ROOT=Path({str(root)!r})\nSOURCE=ROOT/{value.SOURCE!r}\nOUTPUT=ROOT/{value.OUTPUT!r}\n"
                f"MANIFEST_FILES={set(value.SOURCE_HASHES)!r}\n"
                "def verify_source(): return ({}, {})\n"
                "def refuse_forbidden_artifacts(): return None\n"
                "def require_fresh_stage(stage): return None\n"
            ).encode()
        else:
            files[name] = ("# fixture " + name + "\n").encode()
    plan_hash = digest(files["dev-next-iteration-analysis-v15.md"])
    audit_hash = digest(audit_raw)
    preliminary = {name: digest(raw) for name, raw in files.items()}
    hard = {"protocol_valid": True, "scientific_acceptance_passed": False}
    hard_raw = (json.dumps(hard, sort_keys=True) + "\n").encode()
    hard_hash = digest(hard_raw)
    policy.update(plan_sha256=plan_hash, input_sha256={value.EARLY_LAYER_AUDIT: audit_hash,
                                                       value.HARDEST_AUDIT: hard_hash},
                  source_files_sha256=preliminary)
    policy_raw = (json.dumps(policy, sort_keys=True) + "\n").encode()
    files["policy.json"] = policy_raw
    hashes = {name: digest(raw) for name, raw in files.items()}
    manifest_raw = (json.dumps({"files": hashes, "version": value.SOURCE},
                               indent=2, sort_keys=True) + "\n").encode()
    manifest_hash = digest(manifest_raw)
    monkeypatch.setattr(value, "ROOT", str(root))
    monkeypatch.setattr(value, "PLAN_SHA256", plan_hash)
    monkeypatch.setattr(value, "EARLY_LAYER_AUDIT_SHA256", audit_hash)
    monkeypatch.setattr(value, "HARDEST_AUDIT_SHA256", hard_hash)
    monkeypatch.setattr(value, "SOURCE_HASHES", hashes)
    monkeypatch.setattr(value, "MANIFEST_SHA256", manifest_hash)
    monkeypatch.setattr(value, "verify_machine", lambda: None)
    hard_path = root / value.HARDEST_AUDIT
    hard_path.parent.mkdir(parents=True, exist_ok=True)
    hard_path.write_bytes(hard_raw)
    diagnostic = root / "early-layer-paired-v1"
    diagnostic.mkdir(exist_ok=True)
    (diagnostic / "DONE.json").write_bytes(done_raw)
    (diagnostic / "rows.jsonl").write_bytes(rows_raw)
    (diagnostic / "provenance.json").write_bytes(provenance_raw)
    (root / "h100-campaign.lock").touch()
    return {
        "phase": "deploy", "manifest": base64.b64encode(manifest_raw).decode(),
        "manifest_sha256": manifest_hash, "files": hashes,
        "policy": base64.b64encode(policy_raw).decode(), "audit": base64.b64encode(audit_raw).decode(),
        "source": {name: base64.b64encode(raw).decode() for name, raw in files.items()},
    }


def test_source_inventory_is_exact_and_pins_are_resolved():
    deploy = load("deploy_expanded_facts_v1.py")
    supervise = load("supervise_expanded_facts_v1.py")
    assert len(deploy.SOURCE_HASHES) == 9
    assert set(deploy.SOURCE_HASHES) == supervise.MANIFEST_FILES
    assert not any(name.endswith((".pt", ".safetensors", ".jsonl")) for name in deploy.SOURCE_HASHES)
    deploy.require_pins()
    bundle = deploy.build_bundle("deploy")
    assert bundle["manifest_sha256"] == deploy.MANIFEST_SHA256
    assert set(bundle["source"]) == set(deploy.SOURCE_HASHES)
    assert not hasattr(supervise, "SOURCE_MANIFEST_SHA256")


def test_deploy_is_exclusive_immutable_and_metadata_only(tmp_path, monkeypatch):
    value = load("deploy_expanded_facts_v1.py")
    payload = configure_deployer(value, tmp_path, monkeypatch)
    result = value.remote_action(payload)
    source = tmp_path / value.SOURCE
    assert result["status"] == "deployed"
    assert set(path.name for path in source.iterdir()) == {*value.SOURCE_HASHES, "deployment-manifest.json"}
    assert all(path.stat().st_mode & 0o222 == 0 for path in source.iterdir())
    assert result["private_training_arrays_transferred"] is False
    assert result["checkpoint_payloads_transferred"] is False
    assert not (tmp_path / value.OUTPUT).exists()
    with pytest.raises(FileExistsError):
        value.remote_action(payload)


def test_campaign_lock_blocks_deploy_before_reservation(tmp_path, monkeypatch):
    value = load("deploy_expanded_facts_v1.py")
    payload = configure_deployer(value, tmp_path, monkeypatch)
    with (tmp_path / "h100-campaign.lock").open("a+") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(BlockingIOError):
            value.remote_action(payload)
    assert not (tmp_path / value.SOURCE).exists()


def test_launch_passes_one_continuously_held_lock(tmp_path, monkeypatch):
    value = load("deploy_expanded_facts_v1.py")
    payload = configure_deployer(value, tmp_path, monkeypatch)
    value.remote_action(payload)
    calls = []

    def popen(command, **kwargs):
        assert kwargs["env"][value.LOCK_ENV].isdecimal()
        fd = int(kwargs["env"][value.LOCK_ENV])
        assert kwargs["pass_fds"] == (fd,)
        assert kwargs["env"]["SCALE72_IDENTITY_REGISTRY_LOCK_FD"] == str(fd)
        with (tmp_path / "h100-campaign.lock").open("a+") as probe:
            with pytest.raises(BlockingIOError):
                fcntl.flock(probe.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        calls.append(command)
        return SimpleNamespace(pid=321)

    monkeypatch.setattr(subprocess, "Popen", popen)
    payload = {key: item for key, item in payload.items() if key != "source"}
    payload["phase"] = "launch"
    result = value.remote_action(payload)
    assert result["status"] == "launched" and result["pid"] == 321
    assert len(calls) == 1
    with pytest.raises(FileExistsError):
        value.remote_action(payload)


def test_remote_script_compiles_with_resolved_fixture(tmp_path, monkeypatch):
    value = load("deploy_expanded_facts_v1.py")
    payload = configure_deployer(value, tmp_path, monkeypatch)
    compile(value.render_remote(payload), "expanded-facts-remote-test", "exec")


def test_supervisor_commands_and_lock_env_are_stage_specific():
    value = load("supervise_expanded_facts_v1.py")
    assert value.command_for("registry")[2].endswith("build_training_identity_registry_v1.py")
    assert value.command_for("registry")[-2:] == ["--root", str(value.ROOT)]
    assert value.command_for("prepare")[3] == "prepare"
    assert value.command_for("audit")[2].endswith("prepare_expanded_facts_v1.py")
    assert value.command_for("audit")[3] == "audit"
    assert "--root" in value.command_for("audit") and "--output" in value.command_for("audit")
    assert value.command_for("smoke")[3] == "smoke"
    assert value.command_for("train")[3] == "train"


def test_supervisor_requires_locked_inherited_descriptor(tmp_path, monkeypatch):
    value = load("supervise_expanded_facts_v1.py")
    monkeypatch.setattr(value, "ROOT", tmp_path)
    lock_path = tmp_path / "h100-campaign.lock"
    lock_path.touch()
    with lock_path.open("a+") as lock:
        monkeypatch.setenv(value.LOCK_ENV, str(lock.fileno()))
        with pytest.raises(RuntimeError, match="not held"):
            value.inherited_lock_fd()
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert value.inherited_lock_fd() == lock.fileno()


@pytest.mark.parametrize("memory,processes,allowed", [
    (74000, "", True), (73999, "", False), (80000, "55, gpu-0, python\n", False),
])
def test_gpu_admission_is_strictly_0_to_3(memory, processes, allowed, monkeypatch):
    value = load("supervise_expanded_facts_v1.py")
    inventory = "\n".join(f"{index}, gpu-{index}, {memory}" for index in range(8)) + "\n"
    calls = iter((inventory, processes))
    monkeypatch.setattr(value.subprocess, "run", lambda *args, **kwargs: SimpleNamespace(stdout=next(calls)))
    if allowed:
        assert len(value.gpu_admission()["gpus"]) == 8
    else:
        with pytest.raises(RuntimeError):
            value.gpu_admission()


def test_inspector_incomplete_state_never_returns_logs_or_exception_text(tmp_path):
    value = load("inspect_expanded_facts_v1.py")
    secret = "SECRET_PRIVATE_ID_AND_TRACEBACK"
    (tmp_path / f"{value.OUTPUT}-supervisor.json").write_text(json.dumps(
        {"pid": 10, "status": "failed", "stage": "prepare", "error": secret, "traceback": secret}))
    (tmp_path / f"{value.OUTPUT}-prepare.log").write_text(secret)
    result = value.collect(tmp_path)
    encoded = json.dumps(result)
    assert secret not in encoded
    assert result["supervisor"]["has_error"] is True
    assert result["logs"][f"{value.OUTPUT}-prepare.log"]["bytes"] == len(secret)
    assert result["files"] == {}


@pytest.mark.parametrize("key,payload", [
    ("base_id", "secret"), ("records", [{"name": "secret"}]),
    ("candidate_token_ids", [1, 2]), ("question_text", "secret"),
])
def test_inspector_refuses_private_metadata(key, payload):
    with pytest.raises(ValueError, match="private"):
        load("inspect_expanded_facts_v1.py").private_free({"nested": {key: payload}})


def test_inspector_progress_counts_lines_without_reading_payload(tmp_path):
    value = load("inspect_expanded_facts_v1.py")
    path = tmp_path / "events.jsonl"
    path.write_text("SECRET ONE\nSECRET TWO\n")
    result = value.line_count(path, 512)
    assert result["count"] == 2 and "SECRET" not in json.dumps(result)
    path.write_text("x\n" * 513)
    with pytest.raises(ValueError, match="maximum"):
        value.line_count(path, 512)


def test_complete_allowlist_excludes_private_training_artifacts():
    files = load("inspect_expanded_facts_v1.py").completed_files()
    assert not any(name.endswith(("schedule.json", "record-order-augmentations.json",
                                  "hardest-color-negatives.json", ".pt", ".jsonl", ".log"))
                   for name in files)
    assert all("checkpoint" not in name and "/final" not in name for name in files)


def test_inspector_remote_script_compiles():
    compile(load("inspect_expanded_facts_v1.py").remote_script(), "expanded-inspect", "exec")
