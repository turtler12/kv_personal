from __future__ import annotations

import importlib.util
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest


ROOT = Path(__file__).resolve().parent


def load(name: str, filename: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, ROOT / filename)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


producer = load("evaluation_resource_retry", "eval_phase.py")
builder = load("evaluation_resource_retry_builder", "build_evaluation_bundle.py")
BASE = ROOT.parent.parent / "qwen-granite-generalization-v1/upload-v1"


def config(tmp_path: Path) -> dict[str, Any]:
    return {
        "output_root": str(tmp_path / "attempt-v1"),
        "cuda": {
            "gpu_uuid": "GPU-test",
            "external_owner_baseline": [],
            "minimum_free_bytes": 1,
            "allocator_limit_bytes": 44 << 30,
            "process_ceiling_bytes": 43 << 30,
            "minimum_host_available_bytes": 1,
            "process_rss_ceiling_bytes": 64 << 30,
            "disk_reserve_bytes": 30 << 30,
        },
        "tensor_budget": {"native_reference_bytes_maximum": 1 << 30},
    }


def install_nvidia(
    monkeypatch: pytest.MonkeyPatch, process_rows: str
) -> None:
    def output(argv: list[str], **_kwargs: Any) -> str:
        query = " ".join(argv)
        if "query-compute-apps" in query:
            return process_rows
        if "query-gpu" in query:
            return "GPU-test, 60000, 80000\n"
        raise AssertionError(query)

    monkeypatch.setattr(producer.subprocess, "check_output", output)
    monkeypatch.setattr(
        producer.shutil,
        "disk_usage",
        lambda _path: SimpleNamespace(free=40 << 30),
    )
    original = Path.read_text

    def read_text(path: Path, *args: Any, **kwargs: Any) -> str:
        if str(path) == "/proc/meminfo":
            return "MemAvailable: 1000000000 kB\n"
        if str(path) == "/proc/self/status":
            return "VmRSS: 1000 kB\n"
        return original(path, *args, **kwargs)

    monkeypatch.setattr(producer.Path, "read_text", read_text)


def test_empty_owner_admission_and_single_owner_active_contract(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    install_nvidia(monkeypatch, "")
    admitted = producer.resource_snapshot(config(tmp_path), admission=True)
    assert admitted["processes"] == []
    assert admitted["own_bytes"] == 0

    install_nvidia(monkeypatch, f"GPU-test, {os.getpid()}, 4096\n")
    active = producer.resource_snapshot(config(tmp_path), admission=False)
    assert active["processes"] == [
        {"pid": os.getpid(), "used_bytes": 4096 << 20}
    ]
    assert active["own_bytes"] == 4096 << 20


def test_foreign_owner_and_missing_active_owner_fail_closed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    install_nvidia(monkeypatch, "GPU-test, 999999, 1\n")
    with pytest.raises(producer.EvaluationPhaseError, match="external GH200 owner"):
        producer.resource_snapshot(config(tmp_path), admission=False)

    install_nvidia(monkeypatch, "")

    class Cuda:
        @staticmethod
        def memory_allocated() -> int:
            return 0

        memory_reserved = memory_allocated
        max_memory_allocated = memory_allocated
        max_memory_reserved = memory_allocated

    with pytest.raises(producer.EvaluationPhaseError, match="resource ceiling"):
        producer.resource_row(config(tmp_path), SimpleNamespace(cuda=Cuda()), "case")


def test_retry_uses_local_resource_adapter_and_binds_original_failure() -> None:
    source = (ROOT / "eval_phase.py").read_text()
    assert 'guard.resources(dict(config)' not in source
    assert 'mods["fit_probe"].resource_row' not in source
    assert '"original_failure_closure"' in source
    assert builder.REMOTE_ROOT.as_posix().endswith(
        "/qwen-granite-coverage-extension-v1/evaluation-resource-retry-v1"
    )
    failure = ROOT.parent / "evaluation-v1/failure-physical-closure-v1.json"
    assert builder.digest(failure) == (
        "8b8fced7485c1291206c130bb008f80176528b2191c5ab0e58e5a90515f57fa3"
    )
    builder_source = (ROOT / "build_evaluation_bundle.py").read_text()
    assert '"original_failure_closure": binding(' in builder_source
    assert '"original-failure-physical-closure-v1.json"' in builder_source


def test_execute_reaches_retry_admission_without_legacy_guard(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    config_path = tmp_path / "config.json"
    config_path.write_text("{}")
    output = tmp_path / "run-v1"
    monkeypatch.setattr(producer, "validate_config", lambda *_args: {})
    monkeypatch.setattr(producer, "load_helpers", lambda _config: {})

    def reached(_config: dict[str, Any], *, admission: bool) -> dict[str, Any]:
        assert admission is True
        raise RuntimeError("retry admission reached")

    monkeypatch.setattr(producer, "resource_snapshot", reached)
    with pytest.raises(RuntimeError, match="retry admission reached"):
        producer.execute(config_path, "a" * 64, output)
    assert (output / "RUN.json").is_file()


def test_actual_legacy_fit_resource_seam_reproduces_protected_pid_failure(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    fit = load("accepted_qwen_fit_probe", str(BASE / "fit_probe.py"))
    guard = load("accepted_qwen_resource_guard", str(BASE / "resource_guard.py"))

    def output(argv: list[str], **_kwargs: Any) -> str:
        query = " ".join(argv)
        if "query-compute-apps" in query:
            return f"GPU-test, {os.getpid()}, 1\n"
        if "query-gpu" in query:
            return "GPU-test, 60000, 80000\n"
        raise AssertionError(query)

    monkeypatch.setattr(guard.subprocess, "check_output", output)
    monkeypatch.setattr(
        guard,
        "host_memory",
        lambda: {"available_bytes": 100 << 30, "process_rss_bytes": 1},
    )
    monkeypatch.setattr(
        guard.shutil, "disk_usage", lambda _path: SimpleNamespace(free=40 << 30)
    )

    class Cuda:
        @staticmethod
        def memory_allocated() -> int:
            return 0

        memory_reserved = memory_allocated
        max_memory_allocated = memory_allocated
        max_memory_reserved = memory_allocated

    with pytest.raises(KeyError, match="protected_pid"):
        fit.resource_row(config(tmp_path), guard, SimpleNamespace(cuda=Cuda()), "loaded")
