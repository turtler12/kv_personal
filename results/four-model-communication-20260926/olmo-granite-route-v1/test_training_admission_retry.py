from __future__ import annotations

import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
from typing import Any

import pytest


HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location(
    "route_training_admission_retry_launch",
    HERE / "launch_training_admission_retry.py",
)
assert SPEC and SPEC.loader
launcher = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(launcher)


ORIGINAL_ROOT = (
    "/home/ubuntu/model-mesh-20260926/olmo-granite-route-v1/training-v1"
)
RETRY_ROOT = (
    "/home/ubuntu/model-mesh-20260926/olmo-granite-route-v1/"
    "training-admission-retry-v1"
)


def _lock(tmp_path: Path) -> tuple[Path, int, int]:
    path = tmp_path / "lock"
    path.write_text("")
    value = path.stat()
    return path, value.st_dev, value.st_ino


def _environment() -> dict[str, str]:
    return {**os.environ, "PROBE_CONFIG_SHA256": "a" * 64}


def _bound(path: Path) -> dict[str, Any]:
    return {
        "path": str(path),
        "bytes": path.stat().st_size,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def test_retry_sources_have_only_the_sanctioned_root_changes() -> None:
    original_driver = (HERE / "train_phase.py").read_text()
    retry_driver = (HERE / "train_phase_admission_retry.py").read_text()
    assert original_driver.count("training-v1/attempt-v1") == 1
    assert retry_driver == original_driver.replace(
        "training-v1/attempt-v1",
        "training-admission-retry-v1/attempt-v1",
    )

    original_launcher = (HERE / "launch_training.py").read_text()
    retry_launcher = (HERE / "launch_training_admission_retry.py").read_text()
    old = f'REMOTE_ROOT = "{ORIGINAL_ROOT}"'
    new = f'REMOTE_ROOT = "{RETRY_ROOT}"'
    assert original_launcher.count(old) == 1
    assert retry_launcher == original_launcher.replace(old, new)
    assert launcher.REMOTE_ROOT == RETRY_ROOT
    assert launcher.TIMEOUT_SECONDS == 5400


def test_retry_lock_contention_spawns_no_child(tmp_path: Path) -> None:
    lock, device, inode = _lock(tmp_path)
    parent = tmp_path / "attempt-v1"
    parent.mkdir()  # The dispatch process creates the parent before the monitor starts.
    with lock.open("r") as holder:
        fcntl.flock(holder.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(BlockingIOError):
            launcher.execute(
                [sys.executable, "-c", "raise AssertionError('must not run')"],
                parent,
                _environment(),
                lock,
                device,
                inode,
                timeout_seconds=5,
            )
    receipt = json.loads((parent / "exit.json").read_text())
    assert receipt["pid"] is None
    assert receipt["child_reaped"] is True
    assert receipt["error_type"] == "BlockingIOError"
    assert not (parent / "launch.json").exists()
    assert not (parent / "run-v1").exists()


def test_retry_free_lock_runs_exactly_one_child(tmp_path: Path) -> None:
    lock, device, inode = _lock(tmp_path)
    parent = tmp_path / "attempt-v1"
    child = parent / "run-v1"
    marker = tmp_path / "count"
    program = (
        "import pathlib,sys; output=pathlib.Path(sys.argv[1]); "
        "marker=pathlib.Path(sys.argv[2]); assert not output.exists(); "
        "output.mkdir(); marker.write_text(str(int(marker.read_text())+1) "
        "if marker.exists() else '1')"
    )
    receipt = launcher.execute(
        [sys.executable, "-c", program, str(child), str(marker)],
        parent,
        _environment(),
        lock,
        device,
        inode,
        timeout_seconds=5,
    )
    assert receipt["returncode"] == 0
    assert receipt["child_reaped"] is True
    assert marker.read_text() == "1"
    assert (parent / "launch.json").is_file()


def test_retry_main_constructs_isolated_driver_command(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    code = tmp_path / "code-v1"
    code.mkdir()
    driver = code / "train_phase.py"
    driver.write_bytes((HERE / "train_phase_admission_retry.py").read_bytes())
    copied_launcher = code / "launch_training.py"
    copied_launcher.write_bytes(
        (HERE / "launch_training_admission_retry.py").read_bytes()
    )
    config = {
        "schema": "olmo-granite-route-training-config/v1",
        "timeout_seconds": 5400,
        "lock": {
            "path": str(launcher.LOCK_PATH),
            "device": launcher.LOCK_DEVICE,
            "inode": launcher.LOCK_INODE,
        },
        "cuda": {"gpu_uuid": launcher.GPU_UUID},
        "output_root": RETRY_ROOT + "/attempt-v1",
        "flags": launcher.FLAGS,
        "code": {"driver": _bound(driver), "launcher": _bound(copied_launcher)},
    }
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
        RETRY_ROOT + "/attempt-v1/run-v1",
    ]
    assert observed["args"][1] == Path(RETRY_ROOT + "/attempt-v1")
    assert observed["kwargs"]["timeout_seconds"] == 5400.0


def test_retry_launcher_rejects_original_output_root(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    code = tmp_path / "code-v1"
    code.mkdir()
    driver = code / "train_phase.py"
    driver.write_text("driver")
    copied_launcher = code / "launch_training.py"
    copied_launcher.write_bytes(
        (HERE / "launch_training_admission_retry.py").read_bytes()
    )
    config = {
        "schema": "olmo-granite-route-training-config/v1",
        "timeout_seconds": 5400,
        "lock": {
            "path": str(launcher.LOCK_PATH),
            "device": launcher.LOCK_DEVICE,
            "inode": launcher.LOCK_INODE,
        },
        "cuda": {"gpu_uuid": launcher.GPU_UUID},
        "output_root": ORIGINAL_ROOT + "/attempt-v1",
        "flags": launcher.FLAGS,
        "code": {"driver": _bound(driver), "launcher": _bound(copied_launcher)},
    }
    config_path = code / "protocol-h100-v1.json"
    config_path.write_text(json.dumps(config))
    digest = hashlib.sha256(config_path.read_bytes()).hexdigest()
    monkeypatch.setattr(launcher, "__file__", str(copied_launcher))
    with pytest.raises(RuntimeError, match="launcher config contract"):
        launcher.main(["--config", str(config_path), "--config-sha256", digest])
