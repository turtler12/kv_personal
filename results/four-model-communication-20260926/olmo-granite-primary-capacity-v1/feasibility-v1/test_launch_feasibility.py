from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from typing import Any

import pytest


ROOT = Path(__file__).resolve().parent


def load_launcher():
    path = ROOT / "launch_feasibility.py"
    spec = importlib.util.spec_from_file_location(
        "capacity_feasibility_launcher_tested", path
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def bound(path: Path) -> dict[str, Any]:
    raw = path.read_bytes()
    return {
        "path": str(path),
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def test_execute_reaps_failed_child_and_preserves_original_lock(tmp_path: Path) -> None:
    launcher = load_launcher()
    lock = tmp_path / "lock"
    lock.write_text("lock")
    identity = lock.stat()
    output = tmp_path / "attempt"
    with pytest.raises(ChildProcessError):
        launcher.execute(
            [sys.executable, "-c", "raise SystemExit(7)"],
            output,
            {"PROBE_CONFIG_SHA256": "a" * 64, "CUBLAS_WORKSPACE_CONFIG": ":4096:8"},
            lock,
            identity.st_dev,
            identity.st_ino,
            timeout_seconds=5,
        )
    receipt = json.loads((output / "exit.json").read_text())
    assert receipt["child_reaped"] is True and receipt["returncode"] == 7
    assert lock.stat().st_ino == identity.st_ino


def test_execute_refuses_existing_producer_output(tmp_path: Path) -> None:
    launcher = load_launcher()
    lock = tmp_path / "lock"
    lock.write_text("lock")
    identity = lock.stat()
    output = tmp_path / "attempt"
    (output / "run-v1").mkdir(parents=True)
    with pytest.raises(FileExistsError, match="existing producer output"):
        launcher.execute(
            [sys.executable, "-c", "pass"],
            output,
            {"PROBE_CONFIG_SHA256": "b" * 64},
            lock,
            identity.st_dev,
            identity.st_ino,
            timeout_seconds=5,
        )


def test_main_constructs_exact_probe_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    launcher = load_launcher()
    builder_path = ROOT / "build_bundle.py"
    builder_spec = importlib.util.spec_from_file_location(
        "primary_capacity_builder_for_launcher", builder_path
    )
    assert builder_spec and builder_spec.loader
    builder = importlib.util.module_from_spec(builder_spec)
    builder_spec.loader.exec_module(builder)
    code = tmp_path / "code-v1"
    code.mkdir()
    driver = code / "probe_phase.py"
    driver.write_text("driver")
    copied_launcher = code / "launch_feasibility.py"
    copied_launcher.write_bytes((ROOT / "launch_feasibility.py").read_bytes())
    predecessor = json.loads(
        (builder.PREDECESSOR / "protocol-h100-v1.json").read_bytes()
    )
    payloads = {
        name: path.read_bytes() if path.is_file() else b"{}\n"
        for name, path in builder.file_sources().items()
    }
    config, _ = builder.protocol({"predecessor": predecessor, "payloads": payloads})
    config["code"]["driver"] = bound(driver)
    config["code"]["launcher"] = bound(copied_launcher)
    config_path = code / "protocol-h100-v1.json"
    config_path.write_text(json.dumps(config))
    digest = hashlib.sha256(config_path.read_bytes()).hexdigest()
    observed: dict[str, Any] = {}

    def fake_execute(*args: Any, **kwargs: Any) -> dict[str, Any]:
        observed.update(args=args, kwargs=kwargs)
        return {"returncode": 0}

    monkeypatch.setattr(launcher, "execute", fake_execute)
    monkeypatch.setattr(launcher, "__file__", str(copied_launcher))
    launcher.main(
        ["--config", str(config_path), "--config-sha256", digest, "--monitor"]
    )
    assert observed["args"][0] == [
        launcher.PYTHON,
        str(driver),
        "--config",
        str(config_path),
        "--config-sha256",
        digest,
        "--output",
        launcher.REMOTE_ROOT + "/attempt-v1/run-v1",
    ]
    assert observed["kwargs"]["timeout_seconds"] == 900.0


def test_pre_spawn_recheck_rejects_changed_driver_before_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    launcher = load_launcher()
    driver = tmp_path / "probe_phase.py"
    driver.write_bytes(b"pass\n")
    expected = bound(driver)
    driver.write_bytes(b"exit\n")
    lock = tmp_path / "lock"
    lock.write_text("lock")
    identity = lock.stat()

    def forbidden_spawn(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("must not spawn unverified driver")

    monkeypatch.setattr(launcher.subprocess, "Popen", forbidden_spawn)
    with pytest.raises(RuntimeError, match="bound code changed"):
        launcher.execute(
            [sys.executable, str(driver)],
            tmp_path / "attempt",
            {"PROBE_CONFIG_SHA256": "c" * 64},
            lock,
            identity.st_dev,
            identity.st_ino,
            timeout_seconds=5,
            pre_spawn=lambda: launcher._bound_file(expected, driver),
        )
    receipt = json.loads((tmp_path / "attempt/exit.json").read_text())
    assert receipt["pid"] is None and receipt["child_reaped"] is True


def test_config_single_read_rejects_same_size_atomic_replacement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    launcher = load_launcher()
    path = tmp_path / "config.json"
    replacement = tmp_path / "replacement.json"
    path.write_bytes(b'{"value":1}')
    replacement.write_bytes(b'{"value":2}')
    original = launcher.os.fstat
    calls = 0

    def replace_after_read(descriptor: int):
        nonlocal calls
        calls += 1
        value = original(descriptor)
        if calls == 2:
            replacement.replace(path)
        return value

    monkeypatch.setattr(launcher.os, "fstat", replace_after_read)
    with pytest.raises(RuntimeError, match="changed during read"):
        launcher.read_regular(path)
