from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent


def load():
    spec = importlib.util.spec_from_file_location(
        "coverage_eval_builder", HERE / "build_evaluation_protocols.py"
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write(path: Path, value: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))
    return path


def bind(path: Path) -> dict:
    return {
        "path": str(path),
        "bytes": path.stat().st_size,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def test_expectation_requires_complete_endpoint_lineage():
    builder = load()
    result = {
        "training_protocol_sha256": "a" * 64,
        "plan_sha256": "b" * 64,
        "prepared_sha256": "c" * 64,
        "capture_manifest_sha256": "d" * 64,
    }
    value = builder._expectation("broad", result)
    assert value["arm"] == "broad"
    assert value["step"] == 116
    assert value["parent_checkpoint_sha256"] == builder.PARENT_SHA256
    with pytest.raises(ValueError):
        builder._expectation("broad", {**result, "prepared_sha256": None})


def test_builder_rejects_parent_or_incomplete_endpoint(tmp_path: Path):
    builder = load()
    with pytest.raises(ValueError, match="invalid arm"):
        builder.build_protocol(
            arm="parent", output=tmp_path / "p", checkpoint=tmp_path / "c",
            remote_checkpoint=Path("/r"),
        )
    checkpoint = write(tmp_path / "checkpoint.pt", {"x": 1})
    with pytest.raises(ValueError, match="required"):
        builder.build_protocol(
            arm="broad", output=tmp_path / "p", checkpoint=checkpoint,
            remote_checkpoint=Path("/r"),
        )


def test_builder_emits_two_endpoint_only_dev_protocols(
    tmp_path: Path, monkeypatch
):
    builder = load()
    protocol = write(tmp_path / "training.json", {"arm": "broad"})
    checkpoint = write(tmp_path / "endpoint.pt", {"x": 1})
    result = write(tmp_path / "result.json", {
        "arm": "broad",
        "training_protocol_sha256": bind(protocol)["sha256"],
        "parent_checkpoint_sha256": builder.PARENT_SHA256,
        "plan_sha256": "a" * 64, "prepared_sha256": "b" * 64,
        "capture_manifest_sha256": "c" * 64,
        "checkpoint": {**bind(checkpoint), "path": "/remote/endpoint.pt"},
    })
    done = write(tmp_path / "DONE.json", {})
    exited = write(tmp_path / "exit.json", {})
    release = write(tmp_path / "release.json", {})
    monkeypatch.setattr(
        builder, "binding", lambda local, remote: {**bind(local), "path": str(remote)}
    )
    monkeypatch.setattr(builder, "OLD_EVALUATION", tmp_path)
    write(tmp_path / "capture-protocol-v1.json", {
        "code": {"capture_driver": bind(done)},
        "base": {"driver": bind(done), "plan": bind(done), "review": bind(done)},
    })
    old_local = tmp_path / "old"
    write(old_local / "source/sources/manifest.json", {"cases": {}})
    write(old_local / "source-DONE.json", {})
    write(old_local / "source/result.json", {})
    write(old_local / "stage-source-result.json", {})
    monkeypatch.setattr(builder, "OLD_LOCAL", old_local)
    monkeypatch.setattr(builder, "OLD_RELEASE", release)
    emitted = builder.build_protocol(
        arm="broad", output=tmp_path / "protocol.json", checkpoint=checkpoint,
        remote_checkpoint=Path("/remote/endpoint.pt"), endpoint_result=result,
        endpoint_done=done, endpoint_exit=exited, endpoint_release=release,
        training_protocol=protocol,
        remote_endpoint_root=Path("/remote/train-broad-v1"),
    )
    assert emitted["schema"] == "paired-source-coverage-evaluation-protocol/v1"
    assert emitted["arm"] == "broad"
    assert emitted["case_count"] == 32 and emitted["expected_rows"] == 384
    assert emitted["timeout_seconds"] == 8100
    assert emitted["checkpoint_expectation"]["step"] == 116
    assert emitted["code"]["capture_driver"] == bind(done)
    assert emitted["output"].endswith("evaluate-broad-v1")


def test_builder_rejects_endpoint_checkpoint_crosslink_drift(
    tmp_path: Path, monkeypatch
):
    builder = load()
    checkpoint = write(tmp_path / "endpoint.pt", {"x": 1})
    protocol = write(tmp_path / "training.json", {"arm": "repetition"})
    result = write(tmp_path / "result.json", {
        "arm": "repetition", "training_protocol_sha256": bind(protocol)["sha256"],
        "parent_checkpoint_sha256": builder.PARENT_SHA256,
        "checkpoint": {**bind(checkpoint), "path": "/wrong/endpoint.pt"},
    })
    evidence = write(tmp_path / "evidence.json", {})
    monkeypatch.setattr(builder, "OLD_EVALUATION", tmp_path)
    write(tmp_path / "capture-protocol-v1.json", {
        "code": {"capture_driver": bind(evidence)},
        "base": {"driver": bind(evidence), "plan": bind(evidence),
                 "review": bind(evidence)},
    })
    old_local = tmp_path / "old"
    write(old_local / "source/sources/manifest.json", {})
    write(old_local / "source-DONE.json", {})
    write(old_local / "source/result.json", {})
    write(old_local / "stage-source-result.json", {})
    monkeypatch.setattr(builder, "OLD_LOCAL", old_local)
    monkeypatch.setattr(builder, "OLD_RELEASE", evidence)
    with pytest.raises(ValueError, match="checkpoint binding differ"):
        builder.build_protocol(
            arm="repetition", output=tmp_path / "protocol.json",
            checkpoint=checkpoint, remote_checkpoint=Path("/remote/endpoint.pt"),
            endpoint_result=result, endpoint_done=evidence, endpoint_exit=evidence,
            endpoint_release=evidence, training_protocol=protocol,
            remote_endpoint_root=Path("/remote/train-repetition-v1"),
        )
    assert not (tmp_path / "protocol.json").exists()
