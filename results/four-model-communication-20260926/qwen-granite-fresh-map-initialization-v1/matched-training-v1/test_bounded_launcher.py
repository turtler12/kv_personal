from __future__ import annotations

import ast
import hashlib
import importlib.util
import inspect
import json
from pathlib import Path
import sys
from typing import Any

import pytest


ROOT = Path(__file__).resolve().parent
PARENT = (
    ROOT.parent.parent
    / "qwen-granite-direct-map-quality-v1/training-v1/bounded_launcher.py"
)
PARENT_SHA256 = "ea473a57b006f0a4ebd691d39da1d7925e42dde1852c2049cc403fdef73a262e"


def load_launcher():
    path = ROOT / "bounded_launcher.py"
    spec = importlib.util.spec_from_file_location(
        "fresh_map_training_launcher_tested", path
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


def signature_shape(value: Any) -> tuple[Any, ...]:
    signature = inspect.signature(value)
    parameters = []
    for parameter in signature.parameters.values():
        default = parameter.default
        if callable(default):
            default = getattr(default, "__name__", type(default).__name__)
        parameters.append(
            (
                parameter.name,
                parameter.kind,
                str(parameter.annotation),
                default,
            )
        )
    return tuple(parameters), str(signature.return_annotation)


def _config(launcher: Any, driver: Path, copied_launcher: Path) -> dict[str, Any]:
    return {
        "schema": "qwen-granite-fresh-map-initialization-paired-training-config/v1",
        "timeout_seconds": 3600,
        "inner_timeout_seconds": 3480,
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


def test_is_exact_bounded_parent_adaptation_and_keeps_helper_signatures() -> None:
    parent = PARENT.read_text()
    assert hashlib.sha256(parent.encode()).hexdigest() == PARENT_SHA256
    replacements = (
        (
            '"""Verified-file-descriptor launcher for fixed direct-map training."""',
            '"""Verified-file-descriptor launcher for fresh-map paired training."""',
        ),
        (
            "/home/ubuntu/model-mesh-20260926/"
            "qwen-granite-direct-map-quality-v1/training-v1",
            "/home/ubuntu/model-mesh-20260926/"
            "qwen-granite-fresh-map-initialization-v1/matched-training-v1",
        ),
        (
            "TIMEOUT_SECONDS = 1200",
            "TIMEOUT_SECONDS = 3600\nINNER_TIMEOUT_SECONDS = 3480",
        ),
        (
            "qwen-granite-direct-map-quality-training-dispatch/v1",
            "qwen-granite-fresh-map-initialization-paired-training-dispatch/v1",
        ),
        (
            "qwen-granite-direct-map-quality-training-monitor-launch/v1",
            "qwen-granite-fresh-map-initialization-paired-training-monitor-launch/v1",
        ),
        (
            'config.get("schema") '
            '!= "qwen-granite-direct-map-quality-training-config/v1"\n'
            "        or timeout != TIMEOUT_SECONDS",
            'config.get("schema")\n'
            '        != "qwen-granite-fresh-map-initialization-paired-training-config/v1"\n'
            "        or timeout != TIMEOUT_SECONDS\n"
            '        or config.get("inner_timeout_seconds") '
            "!= INNER_TIMEOUT_SECONDS",
        ),
    )
    expected = parent
    for old, new in replacements:
        assert expected.count(old) == 1
        expected = expected.replace(old, new)
    assert ast.dump(ast.parse((ROOT / "bounded_launcher.py").read_text())) == ast.dump(
        ast.parse(expected)
    )

    launcher = load_launcher()
    spec = importlib.util.spec_from_file_location("accepted_parent_launcher", PARENT)
    assert spec and spec.loader
    accepted = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(accepted)
    for name in (
        "read_regular",
        "write_json",
        "_stop",
        "_stop_monitor",
        "execute",
        "_open_bound_file",
        "_recheck_descriptor",
        "_descriptor_path",
        "_dispatch",
        "main",
    ):
        assert signature_shape(getattr(launcher, name)) == signature_shape(
            getattr(accepted, name)
        )


def test_main_rejects_inner_timeout_drift_before_opening_code(
    tmp_path: Path,
) -> None:
    launcher = load_launcher()
    code = tmp_path / "code-v1"
    code.mkdir()
    driver = code / "training_phase.py"
    driver.write_text("driver")
    copied_launcher = code / "bounded_launcher.py"
    copied_launcher.write_bytes((ROOT / "bounded_launcher.py").read_bytes())
    config = _config(launcher, driver, copied_launcher)
    config["inner_timeout_seconds"] = 3481
    config_path = code / "protocol-gh200-v1.json"
    config_path.write_text(json.dumps(config))
    digest = hashlib.sha256(config_path.read_bytes()).hexdigest()
    with pytest.raises(RuntimeError, match="launcher config contract changed"):
        launcher.main(["--config", str(config_path), "--config-sha256", digest])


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


def test_main_constructs_exact_training_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    launcher = load_launcher()
    code = tmp_path / "code-v1"
    code.mkdir()
    driver = code / "training_phase.py"
    driver.write_text("driver")
    copied_launcher = code / "bounded_launcher.py"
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
    assert observed["kwargs"]["timeout_seconds"] == 3600.0
    assert len(observed["kwargs"]["pass_fds"]) == 1


def test_descriptor_recheck_rejects_in_place_driver_change_before_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    launcher = load_launcher()
    driver = tmp_path / "training_phase.py"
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
    driver = code / "training_phase.py"
    driver.write_bytes(b"trusted-driver\n")
    replacement = code / "replacement.py"
    replacement.write_bytes(b"hostile-driver\n")
    copied_launcher = code / "bounded_launcher.py"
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
    driver = code / "training_phase.py"
    driver.write_bytes(b"trusted-driver\n")
    copied_launcher = code / "bounded_launcher.py"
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
