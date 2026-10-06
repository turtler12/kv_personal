from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
from typing import Any

import pytest


HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("train_fit_launcher", HERE / "launch_evaluation.py")
assert SPEC and SPEC.loader
launcher = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(launcher)


def bound(path: Path) -> dict[str, Any]:
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def config(code: Path) -> tuple[Path, str]:
    driver = code / "train_fit_phase.py"
    driver.write_text("driver")
    collector = code / "collect_train_fit.py"
    collector.write_text("collector")
    copied = code / "launch_evaluation.py"
    copied.write_bytes((HERE / "launch_evaluation.py").read_bytes())
    value = {"schema": "qwen-granite-1536-train-fit-config/v1", "timeout_seconds": 1800, "output_root": launcher.REMOTE_ROOT + "/attempt-v1", "flags": launcher.FLAGS, "code": {"driver": bound(driver), "launcher": bound(copied), "collector": bound(collector)}}
    path = code / "protocol-gh200-v1.json"
    path.write_text(json.dumps(value))
    return path, hashlib.sha256(path.read_bytes()).hexdigest()


def test_main_constructs_exact_train_fit_command(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    code = tmp_path / "code-v1"
    code.mkdir()
    path, digest = config(code)
    observed: dict[str, Any] = {}
    monkeypatch.setattr(launcher, "__file__", str(code / "launch_evaluation.py"))
    monkeypatch.setattr(launcher, "execute", lambda *a, **k: observed.update(arguments=a[0], output=a[1], kwargs=k) or {"returncode": 0})
    launcher.main(["--config", str(path), "--config-sha256", digest, "--monitor"])
    assert observed["arguments"][1].endswith("train_fit_phase.py")
    assert observed["arguments"][-1] == launcher.REMOTE_ROOT + "/attempt-v1/run-v1"
    assert observed["kwargs"]["timeout_seconds"] == 1800.0


@pytest.mark.parametrize("field,value", [("timeout_seconds", 1799), ("output_root", "/tmp/wrong"), ("schema", "wrong")])
def test_main_rejects_runtime_contract(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, field: str, value: Any) -> None:
    code = tmp_path / "code-v1"
    code.mkdir()
    path, _ = config(code)
    payload = json.loads(path.read_text())
    payload[field] = value
    path.write_text(json.dumps(payload))
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    monkeypatch.setattr(launcher, "__file__", str(code / "launch_evaluation.py"))
    with pytest.raises(RuntimeError, match="launcher config contract"):
        launcher.main(["--config", str(path), "--config-sha256", digest])


def test_execute_reaps_child_and_preserves_lock(tmp_path: Path) -> None:
    lock = tmp_path / "lock"
    lock.write_text("")
    stat = lock.stat()
    result = launcher.execute([sys.executable, "-c", "pass"], tmp_path / "attempt-v1", {"PATH": os.defpath, "PROBE_CONFIG_SHA256": "a" * 64}, lock, stat.st_dev, stat.st_ino, timeout_seconds=5)
    assert result["returncode"] == 0
    assert result["child_reaped"] is True

