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
    spec = importlib.util.spec_from_file_location(
        "cache_eval_launcher", ROOT / "launch_evaluation.py"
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


def test_execute_reaps_failed_child_and_preserves_lock(tmp_path: Path) -> None:
    launcher = load_launcher()
    lock = tmp_path / "lock"
    lock.write_text("lock")
    identity = lock.stat()
    output = tmp_path / "attempt"
    with pytest.raises(ChildProcessError):
        launcher.execute(
            [sys.executable, "-c", "raise SystemExit(7)"],
            output,
            {"PROBE_CONFIG_SHA256": "a" * 64},
            lock,
            identity.st_dev,
            identity.st_ino,
            timeout_seconds=5,
        )
    receipt = json.loads((output / "exit.json").read_text())
    assert receipt["child_reaped"] is True and receipt["returncode"] == 7
    assert lock.stat().st_ino == identity.st_ino


def test_main_constructs_exact_evaluation_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    launcher = load_launcher()
    code = tmp_path / "code-v1"
    code.mkdir()
    driver = code / "evaluate_phase.py"
    driver.write_text("driver")
    copied = code / "launch_evaluation.py"
    copied.write_bytes((ROOT / "launch_evaluation.py").read_bytes())
    config = {
        "schema": "olmo-granite-cache-supervision-evaluation-config/v1",
        "timeout_seconds": 1800,
        "lock": {
            "path": str(launcher.LOCK_PATH),
            "device": launcher.LOCK_DEVICE,
            "inode": launcher.LOCK_INODE,
        },
        "cuda": {"gpu_uuid": launcher.GPU_UUID},
        "output_root": launcher.REMOTE_ROOT + "/attempt-v1",
        "flags": launcher.FLAGS,
        "code": {"driver": bound(driver), "launcher": bound(copied)},
    }
    config_path = code / "protocol-h100-v1.json"
    config_path.write_text(json.dumps(config))
    digest = hashlib.sha256(config_path.read_bytes()).hexdigest()
    observed: dict[str, Any] = {}

    def fake_execute(*args: Any, **kwargs: Any) -> dict[str, Any]:
        observed.update(args=args, kwargs=kwargs)
        return {"returncode": 0}

    monkeypatch.setattr(launcher, "execute", fake_execute)
    monkeypatch.setattr(launcher, "__file__", str(copied))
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
    assert observed["kwargs"]["timeout_seconds"] == 1800.0


def test_config_read_rejects_atomic_replacement(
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
