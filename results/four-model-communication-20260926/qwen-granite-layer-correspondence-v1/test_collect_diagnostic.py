from __future__ import annotations

import argparse
import base64
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import types

import pytest

HERE = Path(__file__).resolve().parent


def load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


def module():
    return load(HERE / "collect_diagnostic.py", "layer_collector")


def binding(path: Path) -> dict[str, object]:
    raw = path.read_bytes()
    return {
        "path": str(path),
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def actual_evidence():
    fixture = load(HERE / "test_validate_diagnostic.py", "validator_fixture")
    return fixture.make_evidence()


def local_context(tmp_path: Path):
    subject = module()
    protocol, edge, files, closure = actual_evidence()
    protocol["output"] = str(subject.ROOT / "attempt-v1/run-v1")
    collector = HERE / "collect_diagnostic.py"
    validator = HERE / "validate_diagnostic.py"
    local_validator = tmp_path / "validate_diagnostic.py"
    local_validator.write_bytes(validator.read_bytes())
    data = tmp_path / "cases-v1.json"
    data.write_text(json.dumps({"edges": {"qwen3_to_granite": edge}}))
    protocol["data"] = binding(data)
    protocol["code"]["collect_diagnostic.py"] = binding(collector)
    protocol["code"]["validate_diagnostic.py"] = binding(local_validator)
    config = tmp_path / "protocol-gh200-v1.json"
    config.write_text(json.dumps(protocol, sort_keys=True))
    config_sha = hashlib.sha256(config.read_bytes()).hexdigest()
    _, _, dispatch, monitor, launch, exit_row = lifecycle(subject, config_sha)
    files["dispatch.json"] = (json.dumps(dispatch, sort_keys=True) + "\n").encode()
    files["monitor-launch.json"] = (json.dumps(monitor, sort_keys=True) + "\n").encode()
    files["launch.json"] = (json.dumps(launch, sort_keys=True) + "\n").encode()
    files["exit.json"] = (json.dumps(exit_row, sort_keys=True) + "\n").encode()
    run = json.loads(files["run-v1/RUN.json"])
    run["protocol_sha256"] = config_sha
    files["run-v1/RUN.json"] = (json.dumps(run, sort_keys=True) + "\n").encode()
    collector_raw = collector.read_bytes()
    remote_sha = subject._sha(subject._remote_source(collector_raw.decode()).encode())
    collector_sha = subject._sha(collector_raw)
    closure["collector_sha256"] = collector_sha
    closure["remote_script_sha256"] = remote_sha
    closure["protocol_sha256"] = config_sha
    closure["owned_pids_absent"] = [4242, 4241]
    closure["exit"] = exit_row
    closure["metadata_files"] = {
        name: {"bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
        for name, raw in files.items()
    }
    validate = subject._compile_validator(
        local_validator.read_bytes(), str(local_validator)
    )
    accepted = validate(protocol, edge, files, closure)
    response = {
        "closure": closure,
        "files": {name: base64.b64encode(raw).decode() for name, raw in files.items()},
        "validation": accepted,
        "collector_sha256": collector_sha,
        "remote_script_sha256": remote_sha,
    }
    return subject, config, response


def lifecycle(subject, config_sha="a" * 64):
    config_path = subject.ROOT / "code-v1/protocol-gh200-v1.json"
    dispatch = {
        "schema": "qwen-granite-layer-diagnostic-dispatch/v1",
        "monitor_pid": 4241,
        "unix": 0.25,
        "config_sha256": config_sha,
        "output": str(subject.ROOT / "attempt-v1/run-v1"),
        **subject.FLAGS,
    }
    monitor = {
        **dispatch,
        "schema": "qwen-granite-layer-diagnostic-monitor-launch/v1",
        "arguments": subject._expected_monitor_arguments(config_path, config_sha),
    }
    launch = {
        "pid": 4242,
        "monitor_pid": 4241,
        "started_unix": 0.5,
        "timeout_seconds": 900,
        "config_sha256": config_sha,
        "cublas_workspace_config": ":4096:8",
        **subject.FLAGS,
    }
    exit_row = {
        **launch,
        "finished_unix": 250.0,
        "returncode": 0,
        "timed_out": False,
        "signals_received": [],
        "signals_sent": [],
        "child_reaped": True,
    }
    return config_path, config_sha, dispatch, monitor, launch, exit_row


def test_exact_lifecycle_and_hostiles():
    subject = module()
    config_path, sha, dispatch, monitor, launch, exit_row = lifecycle(subject)
    assert subject.validate_lifecycle(
        dispatch, monitor, launch, exit_row, config_path=config_path, config_sha256=sha
    ) == [4242, 4241]
    for index, key, value in (
        (1, "arguments", ["python", "wrong.py"]),
        (2, "monitor_pid", 4242),
        (3, "config_sha256", "b" * 64),
        (3, "finished_unix", 0.1),
    ):
        values = [dispatch, monitor, launch, exit_row]
        values[index] = {**values[index], key: value}
        with pytest.raises(ValueError):
            subject.validate_lifecycle(
                *values, config_path=config_path, config_sha256=sha
            )


def test_actual_producer_response_decodes_with_verified_validator(tmp_path):
    subject, config, response = local_context(tmp_path)
    protocol = json.loads(config.read_text())
    edge = json.loads((tmp_path / "cases-v1.json").read_text())["edges"][
        "qwen3_to_granite"
    ]
    files, closure, accepted = subject._decode_response(
        json.dumps(response, sort_keys=True).encode(),
        protocol,
        edge,
        (tmp_path / "validate_diagnostic.py").read_bytes(),
        hashlib.sha256(config.read_bytes()).hexdigest(),
        response["collector_sha256"],
        response["remote_script_sha256"],
    )
    assert len(files) == 147
    assert closure["new_tensor_files"] == 0
    assert accepted["cases"] == 128


def test_fresh_raw_is_durable_before_decode_and_recovery_never_uses_ssh(
    tmp_path, monkeypatch
):
    subject, config, response = local_context(tmp_path)
    output = tmp_path / "retrieval"
    completed = types.SimpleNamespace(
        returncode=0, stdout=json.dumps(response, sort_keys=True).encode(), stderr=b""
    )
    calls = []
    monkeypatch.setattr(
        subject.subprocess, "run", lambda *a, **k: calls.append((a, k)) or completed
    )
    original_decode = subject._decode_response
    monkeypatch.setattr(
        subject,
        "_decode_response",
        lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("late decoder failure")),
    )
    with pytest.raises(RuntimeError, match="late decoder"):
        subject._collect(
            argparse.Namespace(protocol=config, output=output, recover_from_raw=False)
        )
    assert (output / "raw.stdout").read_bytes() == completed.stdout
    assert (output / "remote-result-v1.json").exists()
    monkeypatch.setattr(subject, "_decode_response", original_decode)
    monkeypatch.setattr(
        subject.subprocess,
        "run",
        lambda *_a, **_k: pytest.fail("recovery attempted SSH"),
    )
    published = subject._collect(
        argparse.Namespace(protocol=config, output=output, recover_from_raw=True)
    )
    assert published == output / subject.PUBLICATION
    assert (published / "validation.json").exists()
    assert len(calls) == 1


def test_recovery_rejects_claim_replacement(tmp_path, monkeypatch):
    subject, config, response = local_context(tmp_path)
    output = tmp_path / "retrieval"
    completed = types.SimpleNamespace(
        returncode=0, stdout=json.dumps(response, sort_keys=True).encode(), stderr=b""
    )
    monkeypatch.setattr(subject.subprocess, "run", lambda *_a, **_k: completed)
    monkeypatch.setattr(
        subject,
        "_decode_response",
        lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("stop")),
    )
    with pytest.raises(RuntimeError, match="stop"):
        subject._collect(
            argparse.Namespace(protocol=config, output=output, recover_from_raw=False)
        )
    claim = output / "collector-claim-v1.json"
    replacement = output / "replacement.json"
    replacement.write_bytes(claim.read_bytes().replace(b"false", b"true ", 1))
    os.replace(replacement, claim)
    with pytest.raises((ValueError, RuntimeError)):
        subject._collect(
            argparse.Namespace(protocol=config, output=output, recover_from_raw=True)
        )


def test_publication_swap_preserves_competitor(tmp_path, monkeypatch):
    subject = module()
    output = tmp_path / "output"
    output.mkdir()
    original = subject._tree_bytes
    moved = output / "owned-hidden"

    def swap(path):
        os.rename(path, moved)
        path.mkdir()
        (path / "competitor.txt").write_text("competitor")
        return original(path)

    monkeypatch.setattr(subject, "_tree_bytes", swap)
    with pytest.raises(RuntimeError, match="changed"):
        subject.publish_tree(output, {"metadata/a.json": b"{}\n"})
    assert (output / subject.PUBLICATION / "competitor.txt").read_text() == "competitor"


def test_metadata_reader_rejects_tensor_and_symlink(tmp_path):
    subject = module()
    tensor = tmp_path / "x.pt"
    tensor.write_bytes(b"unread")
    link = tmp_path / "x.json"
    link.symlink_to(tensor)
    with pytest.raises(ValueError):
        subject.read_metadata(tensor)
    with pytest.raises(OSError):
        subject.read_metadata(link)


def test_remote_entrypoint_is_single_exact_transform():
    source = (HERE / "collect_diagnostic.py").read_text()
    assert source.count("    main()\n") == 1
    compile(module()._remote_source(source), "remote-collector.py", "exec")
