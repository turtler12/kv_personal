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
    path = ROOT / "bounded_launcher.py"
    spec = importlib.util.spec_from_file_location(
        "direct_map_evaluation_launcher_tested", path
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_builder():
    path = ROOT / "build_evaluation_bundle.py"
    spec = importlib.util.spec_from_file_location(
        "fresh_eval_builder_for_launcher", path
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


def _config(launcher: Any, driver: Path, copied_launcher: Path) -> dict[str, Any]:
    return {
        "schema": "qwen-granite-fresh-map-initialization-fresh-dev-evaluation-config/v1",
        "timeout_seconds": 600,
        "lock": {
            "path": str(launcher.LOCK_PATH),
            "device": launcher.LOCK_DEVICE,
            "inode": launcher.LOCK_INODE,
        },
        "cuda": {"gpu_uuid": launcher.GPU_UUID},
        "output_root": launcher.REMOTE_ROOT + "/attempt-v1",
        "flags": launcher.FLAGS,
        "code": {"driver": bound(driver), "launcher": bound(copied_launcher)},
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


def test_dispatch_writes_fresh_map_receipt_schemas(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    launcher = load_launcher()

    class Monitor:
        pid = 1234

    monkeypatch.setattr(
        launcher.subprocess, "Popen", lambda *_args, **_kwargs: Monitor()
    )
    output = tmp_path / "attempt"
    receipt = launcher._dispatch(
        tmp_path / "launch_evaluation.py",
        tmp_path / "protocol-gh200-v1.json",
        "a" * 64,
        output,
    )
    monitor = json.loads((output / "monitor-launch.json").read_text())
    assert receipt["schema"] == (
        "qwen-granite-fresh-map-initialization-fresh-dev-evaluation-dispatch/v1"
    )
    assert monitor["schema"] == (
        "qwen-granite-fresh-map-initialization-fresh-dev-evaluation-monitor-launch/v1"
    )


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


def test_main_constructs_exact_evaluation_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    launcher = load_launcher()
    code = tmp_path / "code-v1"
    code.mkdir()
    driver = code / "evaluate_phase.py"
    driver.write_text("driver")
    copied_launcher = code / "launch_evaluation.py"
    copied_launcher.write_bytes((ROOT / "bounded_launcher.py").read_bytes())
    config = _config(launcher, driver, copied_launcher)
    config_path = code / "protocol-gh200-v1.json"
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
    child = observed["args"][0]
    assert child[0] == launcher.PYTHON
    assert child[1].startswith("/proc/self/fd/")
    assert child[2:] == [
        "--config",
        str(config_path),
        "--config-sha256",
        digest,
        "--output",
        launcher.REMOTE_ROOT + "/attempt-v1/run-v1",
    ]
    assert observed["kwargs"]["timeout_seconds"] == 600.0
    assert len(observed["kwargs"]["pass_fds"]) == 1


def test_actual_builder_payload_passes_launcher_preflight(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    launcher = load_launcher()
    builder = load_builder()
    built = builder.build_payload(builder.snapshot_sources())
    code = tmp_path / "code-v1"
    code.mkdir()
    for name, raw in built["files"].items():
        (code / name).write_bytes(raw)
    config_path = code / "protocol-gh200-v1.json"
    config = json.loads(config_path.read_bytes())
    for role, name in (
        ("driver", "evaluate_phase.py"),
        ("launcher", "launch_evaluation.py"),
    ):
        config["code"][role] = bound(code / name)
    config_path.write_text(json.dumps(config))
    digest = hashlib.sha256(config_path.read_bytes()).hexdigest()
    observed: dict[str, Any] = {}

    def fake_execute(*args: Any, **kwargs: Any) -> dict[str, Any]:
        observed.update(args=args, kwargs=kwargs)
        return {"returncode": 0}

    monkeypatch.setattr(launcher, "execute", fake_execute)
    launcher.main(
        ["--config", str(config_path), "--config-sha256", digest, "--monitor"]
    )
    assert observed["args"][0][2:] == [
        "--config",
        str(config_path),
        "--config-sha256",
        digest,
        "--output",
        launcher.REMOTE_ROOT + "/attempt-v1/run-v1",
    ]


def test_descriptor_recheck_rejects_in_place_driver_change_before_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    launcher = load_launcher()
    driver = tmp_path / "evaluate_phase.py"
    driver.write_bytes(b"pass\n")
    expected = bound(driver)
    descriptor, identity = launcher._open_bound_file(expected, driver)
    driver.write_bytes(b"exit\n")
    lock = tmp_path / "lock"
    lock.write_text("lock")
    identity = lock.stat()

    def forbidden_spawn(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("must not spawn unverified driver")

    monkeypatch.setattr(launcher.subprocess, "Popen", forbidden_spawn)
    try:
        with pytest.raises(RuntimeError, match="verified executable changed"):
            launcher.execute(
                [sys.executable, launcher._descriptor_path(descriptor)],
                tmp_path / "attempt",
                {"PROBE_CONFIG_SHA256": "c" * 64},
                lock,
                lock.stat().st_dev,
                lock.stat().st_ino,
                timeout_seconds=5,
                pre_spawn=lambda: launcher._recheck_descriptor(descriptor, identity),
                pass_fds=(descriptor,),
            )
    finally:
        launcher.os.close(descriptor)
    receipt = json.loads((tmp_path / "attempt/exit.json").read_text())
    assert receipt["pid"] is None and receipt["child_reaped"] is True


def test_inner_driver_swap_at_spawn_keeps_verified_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    launcher = load_launcher()
    code = tmp_path / "code-v1"
    code.mkdir()
    driver = code / "evaluate_phase.py"
    driver.write_bytes(b"trusted-driver\n")
    replacement = code / "replacement.py"
    replacement.write_bytes(b"hostile-driver\n")
    copied_launcher = code / "launch_evaluation.py"
    copied_launcher.write_bytes((ROOT / "bounded_launcher.py").read_bytes())
    config = _config(launcher, driver, copied_launcher)
    config_path = code / "protocol-gh200-v1.json"
    config_path.write_text(json.dumps(config))
    digest = hashlib.sha256(config_path.read_bytes()).hexdigest()
    observed: dict[str, bytes] = {}

    def fake_execute(*_args: Any, **kwargs: Any) -> dict[str, Any]:
        replacement.replace(driver)
        kwargs["pre_spawn"]()
        descriptor = kwargs["pass_fds"][0]
        launcher.os.lseek(descriptor, 0, launcher.os.SEEK_SET)
        observed["raw"] = launcher.os.read(descriptor, 1024)
        return {"returncode": 0}

    monkeypatch.setattr(launcher, "execute", fake_execute)
    launcher.main(
        ["--config", str(config_path), "--config-sha256", digest, "--monitor"]
    )
    assert observed["raw"] == b"trusted-driver\n"


def test_outer_launcher_swap_at_spawn_keeps_verified_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    launcher = load_launcher()
    code = tmp_path / "code-v1"
    code.mkdir()
    driver = code / "evaluate_phase.py"
    driver.write_bytes(b"trusted-driver\n")
    copied_launcher = code / "launch_evaluation.py"
    trusted = (ROOT / "bounded_launcher.py").read_bytes()
    copied_launcher.write_bytes(trusted)
    replacement = code / "replacement.py"
    replacement.write_bytes(b"x" * len(trusted))
    config = _config(launcher, driver, copied_launcher)
    config_path = code / "protocol-gh200-v1.json"
    config_path.write_text(json.dumps(config))
    digest = hashlib.sha256(config_path.read_bytes()).hexdigest()
    observed: dict[str, bytes] = {}

    def fake_dispatch(*_args: Any, **kwargs: Any) -> dict[str, Any]:
        replacement.replace(copied_launcher)
        kwargs["pre_spawn"]()
        descriptor = kwargs["pass_fds"][0]
        launcher.os.lseek(descriptor, 0, launcher.os.SEEK_SET)
        observed["raw"] = launcher.os.read(descriptor, len(trusted) + 1)
        return {"returncode": 0}

    monkeypatch.setattr(launcher, "_dispatch", fake_dispatch)
    launcher.main(["--config", str(config_path), "--config-sha256", digest])
    assert observed["raw"] == trusted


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
