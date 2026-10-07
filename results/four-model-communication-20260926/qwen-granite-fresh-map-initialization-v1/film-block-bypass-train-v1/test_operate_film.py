from __future__ import annotations

import hashlib
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import sys
import tarfile
from typing import Any
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parent


def operator() -> Any:
    spec = importlib.util.spec_from_file_location(
        "tested_film_operator", ROOT / "operate_film.py"
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def archive_fixture(root, name="safe.json", symlink=False):
    raw = b'{"hello":"fixture"}'
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as archive:
        entry = tarfile.TarInfo(name)
        if symlink:
            entry.type = tarfile.SYMTYPE
            entry.linkname = "../outside.json"
        else:
            entry.size = len(raw)
        archive.addfile(entry, io.BytesIO(raw) if not symlink else None)
    contents = buffer.getvalue()
    (root / "payload-v1.tar").write_bytes(contents)
    return {
        "archive": {
            "bytes": len(contents),
            "sha256": hashlib.sha256(contents).hexdigest(),
        },
        "files": {name: {"bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}},
    }


def publish(op, root, expected):
    return subprocess.run(
        [sys.executable, "-c", op.PUBLISH, str(root), json.dumps(expected)],
        capture_output=True,
        timeout=10,
    )


def test_actual_publish_verifies_metadata_and_refuses_overwrite(tmp_path):
    op = operator()
    expected = archive_fixture(tmp_path)
    result = publish(op, tmp_path, expected)
    assert result.returncode == 0, result.stderr.decode()
    assert json.loads(result.stdout) == {
        "files": 1,
        "tensor_files": 0,
        "archive_sha256": expected["archive"]["sha256"],
    }
    assert (tmp_path / "code-v1/safe.json").read_bytes() == b'{"hello":"fixture"}'
    assert publish(op, tmp_path, expected).returncode != 0


@pytest.mark.parametrize(
    "name,symlink",
    [("../escape.json", False), ("historical.pt", False), ("safe.json", True)],
)
def test_payload_path_tensor_symlink_rejected_before_write(tmp_path, name, symlink):
    op = operator()
    expected = archive_fixture(tmp_path, name, symlink)
    assert publish(op, tmp_path, expected).returncode != 0
    assert not (tmp_path / "code-v1").exists()


def test_changed_archive_is_rejected_before_write(tmp_path):
    op = operator()
    expected = archive_fixture(tmp_path)
    with (tmp_path / "payload-v1.tar").open("ab") as stream:
        stream.write(b"changed")
    assert publish(op, tmp_path, expected).returncode != 0
    assert not (tmp_path / "code-v1").exists()


def test_failed_transport_preserves_actual_raw_evidence(tmp_path, monkeypatch):
    op = operator()
    op.ROOT = tmp_path
    monkeypatch.setattr(
        op.subprocess,
        "run",
        lambda *a, **k: subprocess.CompletedProcess(a, 1, b"partial", b"failure"),
    )
    with pytest.raises(RuntimeError, match="failurepartial"):
        op.remote("pass")
    assert [p.read_bytes() for p in tmp_path.glob("*.stdout")] == [b"partial"]
    assert [p.read_bytes() for p in tmp_path.glob("*.stderr")] == [b"failure"]


@pytest.mark.parametrize("failure_call", [1, 2])
def test_atomic_file_fsync_failure_rolls_back_only_owned_output(
    tmp_path, monkeypatch, failure_call
):
    op = operator()
    calls = 0
    original = op.os.fsync

    def fail(fd):
        nonlocal calls
        calls += 1
        if calls == failure_call:
            raise OSError("injected fsync failure")
        return original(fd)

    monkeypatch.setattr(op.os, "fsync", fail)
    with pytest.raises(OSError, match="injected"):
        op.write_atomic(tmp_path / "new.json", b"new")
    assert list(tmp_path.iterdir()) == []


def test_atomic_publication_preserves_competing_file(tmp_path, monkeypatch):
    op = operator()
    target = tmp_path / "new.json"
    original = op.os.link

    def race(source, destination):
        target.write_bytes(b"peer")
        original(source, destination)

    monkeypatch.setattr(op.os, "link", race)
    with pytest.raises(FileExistsError):
        op.write_atomic(target, b"ours")
    assert target.read_bytes() == b"peer"
    assert list(tmp_path.iterdir()) == [target]


@pytest.mark.parametrize("failure_call", [1, 2, 3])
def test_remote_publication_fsync_failure_removes_only_own_tree(tmp_path, failure_call):
    op = operator()
    expected = archive_fixture(tmp_path)
    prefix = f"""import os
calls=0
real_fsync=os.fsync
def fail(fd):
 global calls
 calls+=1
 if calls=={failure_call}:raise OSError('injected fsync')
 return real_fsync(fd)
os.fsync=fail
"""
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            prefix + op.PUBLISH,
            str(tmp_path),
            json.dumps(expected),
        ],
        capture_output=True,
        timeout=10,
    )
    assert result.returncode != 0
    assert b"injected fsync" in result.stderr
    assert sorted(p.name for p in tmp_path.iterdir()) == ["payload-v1.tar"]


def test_bad_local_preconditions_do_not_consume_run_claim(tmp_path, monkeypatch):
    op = operator()
    op.ROOT = tmp_path
    monkeypatch.setattr(op, "bundle", lambda: {"config": {"sha256": "a" * 64}})

    def fail(_value):
        raise ValueError("bad CPU receipt")

    monkeypatch.setattr(op, "validate_run_prerequisites", fail)
    monkeypatch.setattr(
        op, "remote", lambda *_a, **_k: pytest.fail("must not transport")
    )
    with pytest.raises(ValueError, match="bad CPU"):
        op.action("run")
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    "change",
    [None, "missing", "extra", "conditions", "forwards", "types", "helpers", "flags"],
)
def test_run_requires_exact_cpu_contract(tmp_path, monkeypatch, change):
    op = operator()
    op.ROOT = tmp_path
    flags = dict.fromkeys(
        (
            "quality_certified",
            "qualification_allowed",
            "route_qualified",
            "promotion_allowed",
            "winner_selected",
        ),
        False,
    )
    receipt = {
        "schema": "qwen-granite-film-block-bypass-train-cpu-validation/v1",
        "config_sha256": "a" * 64,
        "cpu_validation_passed": True,
        "cases": 32,
        "buckets": {"approximately-256": 16, "approximately-512": 16},
        "conditions": ["LEARNED_FILM_BLOCK", "FILM_BLOCK_BYPASS"],
        "forwards": 416,
        "resource_rows": 102,
        "historical_tensor_files_statted": 33,
        "tensor_values_loaded": 0,
        "historical_tensor_files_hashed": 0,
        "gpu_started": False,
        "imported_helpers": ["a", "b"],
        "torch_imported": True,
        "cuda_initialized": False,
        **flags,
    }
    if change == "missing":
        receipt.pop("gpu_started")
    if change == "extra":
        receipt["unknown"] = True
    if change == "conditions":
        receipt["conditions"] = ["LEARNED_FILM_BLOCK"]
    if change == "forwards":
        receipt["forwards"] = 400
    if change == "types":
        receipt["cases"] = 32.0
    if change == "helpers":
        receipt["imported_helpers"] = ["a"]
    if change == "flags":
        receipt["quality_certified"] = True
    for name in ("validate-response-v1.json", "validate-raw-response-v1.json"):
        (tmp_path / name).write_text(json.dumps(receipt))
    capacity = {"unix": op.time.time()}
    for name in ("capacity-response-v1.json", "capacity-raw-response-v1.json"):
        (tmp_path / name).write_text(json.dumps(capacity))
    builder = SimpleNamespace(
        FLAGS=flags,
        read_metadata=lambda p: p.read_bytes(),
        encode=lambda v: json.dumps(v, sort_keys=True).encode(),
        build_payload=lambda _: {"config": {"helpers": {"a": 1, "b": 2}}},
        snapshot_sources=lambda: {},
    )
    monkeypatch.setattr(op, "module", lambda _: builder)
    if change is None:
        op.validate_run_prerequisites({"config": {"sha256": "a" * 64}})
    else:
        with pytest.raises(ValueError, match="Exact actual CPU"):
            op.validate_run_prerequisites({"config": {"sha256": "a" * 64}})
