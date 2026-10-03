from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
import tarfile
from types import SimpleNamespace

import pytest


HERE = Path(__file__).parent


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


DRIVER = load_module("supervised_smoke_driver", HERE / "smoke_driver.py")
QUEUE = load_module("supervised_smoke_queue", HERE / "queue_job.py")
BUILDER = load_module("supervised_smoke_builder", HERE / "build_bundle.py")


def test_built_protocol_validates_without_importing_torch() -> None:
    BUILDER.build()
    protocol_path = HERE / "upload-v1/protocol-gh200-v1.json"
    protocol = json.loads(protocol_path.read_text())
    before = set(sys.modules)
    DRIVER.validate_protocol(protocol, protocol_path, DRIVER.sha256(protocol_path))
    assert "torch" not in set(sys.modules) - before
    assert protocol["shape"] == DRIVER.EXPECTED
    assert protocol["timeout_seconds"] == 600
    assert protocol["cuda"]["allocator_limit_bytes"] == 12 * 1024**3


def test_bundle_is_deterministic_regular_and_tensor_free() -> None:
    first = BUILDER.build()
    first_sha = first["archive"]["sha256"]
    second = BUILDER.build()
    assert second["archive"]["sha256"] == first_sha
    assert second["contains_tensors"] is False
    with tarfile.open(HERE / "code-config-data-v1.tar.gz", "r:gz") as bundle:
        members = bundle.getmembers()
        assert [member.name for member in members] == [
            "protocol-gh200-v1.json",
            "queue_job.py",
            "smoke_driver.py",
            "supervised_initializer.py",
        ]
        assert all(
            member.isfile() and not member.issym() and not member.islnk()
            for member in members
        )


def test_admission_holds_lock_and_requires_only_protected_owner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lock = tmp_path / "lock"
    lock.write_bytes(b"")
    stat = lock.stat()
    protocol = {
        "lock": {"path": str(lock), "device": stat.st_dev, "inode": stat.st_ino},
        "cuda": {
            "gpu_uuid": "gpu",
            "protected_pid": 25085,
            "minimum_free_bytes": 50 * 1024**3,
        },
    }
    monkeypatch.setattr(
        DRIVER,
        "query_gpu",
        lambda: (60 * 1024**3, [{"gpu_uuid": "gpu", "pid": 25085, "memory_mib": 1}]),
    )
    stream, receipt = DRIVER.acquire_and_admit(protocol)
    assert receipt["free_bytes"] == 60 * 1024**3
    stream.close()
    monkeypatch.setattr(
        DRIVER,
        "query_gpu",
        lambda: (
            60 * 1024**3,
            [
                {"gpu_uuid": "gpu", "pid": 25085, "memory_mib": 1},
                {"gpu_uuid": "gpu", "pid": 99, "memory_mib": 1},
            ],
        ),
    )
    with pytest.raises(RuntimeError, match="owner admission"):
        DRIVER.acquire_and_admit(protocol)


def test_queue_resource_guards_are_inclusive() -> None:
    cuda = {"process_ceiling_bytes": 16, "host_rss_ceiling_bytes": 32}
    assert QUEUE.within_bounds({"process_bytes": 16, "host_rss_bytes": 32}, cuda)
    assert not QUEUE.within_bounds({"process_bytes": 17, "host_rss_bytes": 1}, cuda)
    assert not QUEUE.within_bounds({"process_bytes": 1, "host_rss_bytes": 33}, cuda)
    protected = {"gpu_uuid": "gpu", "pid": 25085, "memory_mib": 1}
    child = {"gpu_uuid": "gpu", "pid": 42, "memory_mib": 2}
    foreign = {"gpu_uuid": "gpu", "pid": 99, "memory_mib": 3}
    assert QUEUE.owners_valid([protected], 42, 25085)
    assert QUEUE.owners_valid([protected, child], 42, 25085)
    assert not QUEUE.owners_valid([child], 42, 25085)
    assert not QUEUE.owners_valid([protected, child, foreign], 42, 25085)


def test_cleanup_order_clears_cublas_before_empty_cache() -> None:
    calls = []
    fake = SimpleNamespace(
        cuda=SimpleNamespace(
            synchronize=lambda: calls.append("sync"),
            empty_cache=lambda: calls.append("empty"),
            memory_allocated=lambda: 0,
            memory_reserved=lambda: 0,
        ),
        _C=SimpleNamespace(_cuda_clearCublasWorkspaces=lambda: calls.append("clear")),
    )
    result = DRIVER.cleanup(fake)
    assert calls == ["sync", "clear", "empty", "sync"]
    assert result == {"allocated_bytes": 0, "reserved_bytes": 0, "strict_zero": True}


def test_primary_failure_still_runs_cleanup_and_remains_authoritative(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lock_path = tmp_path / "lock"
    lock_path.write_bytes(b"")
    stream = lock_path.open("rb")
    protocol = {"output_root": str(tmp_path / "output")}
    fake_torch = object()
    cleaned = []

    def fail(_protocol, holder):
        holder["torch"] = fake_torch
        raise ValueError("numerical-primary")

    monkeypatch.setattr(
        DRIVER, "acquire_and_admit", lambda _protocol: (stream, {**DRIVER.FLAGS})
    )
    monkeypatch.setattr(DRIVER, "run_cuda", fail)
    monkeypatch.setattr(
        DRIVER,
        "cleanup",
        lambda value: cleaned.append(value)
        or {"allocated_bytes": 0, "reserved_bytes": 0, "strict_zero": True},
    )
    with pytest.raises(ValueError, match="numerical-primary"):
        DRIVER.execute(protocol, "a" * 64)
    assert cleaned == [fake_torch]
    assert (
        json.loads((tmp_path / "output/run-v1/primary-error.json").read_text())[
            "message"
        ]
        == "numerical-primary"
    )
    assert (
        json.loads((tmp_path / "output/run-v1/cleanup.json").read_text())["strict_zero"]
        is True
    )


def test_final_math_pin_is_exact() -> None:
    assert (
        DRIVER.sha256(HERE / "supervised_initializer.py")
        == "5596ccad9e717917fd309e73fed78f3795c452adb0b3e3a99b4118a289cb52e6"
    )
