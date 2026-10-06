from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import pytest


ROOT = Path(__file__).resolve().parent


def load_launcher():
    path = ROOT / "launch_training.py"
    spec = importlib.util.spec_from_file_location("selected_layer_training_launcher_tested", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_launcher_reaps_failed_child_and_keeps_original_lock(tmp_path: Path) -> None:
    launcher = load_launcher()
    lock = tmp_path / "lock"
    lock.write_text("lock")
    identity = lock.stat()
    output = tmp_path / "attempt"
    env = {"PROBE_CONFIG_SHA256": "a" * 64, "CUBLAS_WORKSPACE_CONFIG": ":4096:8"}
    with pytest.raises(ChildProcessError):
        launcher.execute(
            [sys.executable, "-c", "raise SystemExit(7)"],
            output,
            env,
            lock,
            identity.st_dev,
            identity.st_ino,
            timeout_seconds=5,
        )
    assert (output / "exit.json").is_file()
    assert lock.stat().st_ino == identity.st_ino


def test_launcher_refuses_existing_run_directory(tmp_path: Path) -> None:
    launcher = load_launcher()
    lock = tmp_path / "lock"
    lock.write_text("lock")
    output = tmp_path / "attempt"
    (output / "run-v1").mkdir(parents=True)
    identity = lock.stat()
    with pytest.raises(FileExistsError):
        launcher.execute(
            [sys.executable, "-c", "pass"],
            output,
            {"PROBE_CONFIG_SHA256": "b" * 64},
            lock,
            identity.st_dev,
            identity.st_ino,
            timeout_seconds=5,
        )
