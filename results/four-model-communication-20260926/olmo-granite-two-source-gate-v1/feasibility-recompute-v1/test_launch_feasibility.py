from __future__ import annotations

import importlib.util
import hashlib
import json
from pathlib import Path
import sys

import pytest


ROOT = Path(__file__).resolve().parent


def load_launcher():
    path = ROOT / "launch_feasibility.py"
    spec = importlib.util.spec_from_file_location(
        "selected_layer_training_launcher_tested", path
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def load_builder():
    path = ROOT / "build_bundle.py"
    spec = importlib.util.spec_from_file_location(
        "bit_preserving_feasibility_builder_for_launcher", path
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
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


def test_pre_spawn_recheck_rejects_changed_driver_before_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    launcher = load_launcher()
    driver = tmp_path / "feasibility_phase.py"
    driver.write_bytes(b"pass\n")
    bound = {
        "path": str(driver),
        "bytes": 5,
        "sha256": hashlib.sha256(b"pass\n").hexdigest(),
    }
    launcher._bound_file(bound, driver)
    driver.write_bytes(b"exit\n")
    lock = tmp_path / "lock"
    lock.write_text("lock")
    identity = lock.stat()

    def forbidden_spawn(*_args, **_kwargs):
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
            pre_spawn=lambda: launcher._bound_file(bound, driver),
        )
    end = json.loads((tmp_path / "attempt/exit.json").read_text())
    assert end["pid"] is None and end["child_reaped"] is True
    assert lock.stat().st_ino == identity.st_ino


def test_main_rejects_symlinked_config_before_dispatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    launcher = load_launcher()
    target = tmp_path / "real.json"
    target.write_bytes(b"{}\n")
    link = tmp_path / "protocol.json"
    link.symlink_to(target)
    monkeypatch.setattr(
        launcher.subprocess,
        "Popen",
        lambda *_a, **_k: pytest.fail("symlinked config must never launch"),
    )
    with pytest.raises(OSError):
        launcher.main(
            [
                "--config",
                str(link),
                "--config-sha256",
                hashlib.sha256(target.read_bytes()).hexdigest(),
            ]
        )


def test_builder_protocol_reaches_launcher_popen_boundary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    builder = load_builder()
    launcher = load_launcher()
    predecessor = json.loads(
        (builder.PREDECESSOR / "protocol-h100-v1.json").read_bytes()
    )
    prospective = json.loads(
        (builder.STUDY / "prospective-inputs-v1.json").read_bytes()
    )
    amendment = json.loads(
        (builder.STUDY / "feasibility-resource-amendment-v1.json").read_bytes()
    )
    sources = builder.file_sources()
    files = {name: b"{}\n" for name in sources}
    files["calibration-result.json"] = b"{}\n"
    files["feasibility_phase.py"] = sources["feasibility_phase.py"].read_bytes()
    files["launch_feasibility.py"] = (ROOT / "launch_feasibility.py").read_bytes()
    config, _ = builder.protocol(
        {
            "predecessor": predecessor,
            "prospective": prospective,
            "amendment": amendment,
            "payloads": files,
        }
    )

    code = tmp_path / "code-v1"
    code.mkdir()
    driver = code / "feasibility_phase.py"
    driver.write_bytes(files["feasibility_phase.py"])
    launcher_path = ROOT / "launch_feasibility.py"

    def bound(path: Path) -> dict[str, object]:
        raw = path.read_bytes()
        return {
            "path": str(path),
            "bytes": len(raw),
            "sha256": hashlib.sha256(raw).hexdigest(),
        }

    remote_root = tmp_path / "remote"
    lock = tmp_path / "lock"
    lock.write_text("original lock")
    lock_identity = lock.stat()
    config["code"]["driver"] = bound(driver)
    config["code"]["launcher"] = bound(launcher_path)
    config["lock"] = {
        "path": str(lock),
        "device": lock_identity.st_dev,
        "inode": lock_identity.st_ino,
    }
    config["cuda"]["gpu_uuid"] = "GPU-test"
    config["output_root"] = str(remote_root / "attempt-v1")
    config_raw = (json.dumps(config, sort_keys=True) + "\n").encode()
    config_path = code / "protocol-h100-v1.json"
    config_path.write_bytes(config_raw)
    config_sha256 = hashlib.sha256(config_raw).hexdigest()

    monkeypatch.setattr(launcher, "REMOTE_ROOT", str(remote_root))
    monkeypatch.setattr(launcher, "LOCK_PATH", lock)
    monkeypatch.setattr(launcher, "LOCK_DEVICE", lock_identity.st_dev)
    monkeypatch.setattr(launcher, "LOCK_INODE", lock_identity.st_ino)
    monkeypatch.setattr(launcher, "GPU_UUID", "GPU-test")

    class ReachedPopen(RuntimeError):
        pass

    observed: list[list[str]] = []

    def stop_at_popen(arguments, **_kwargs):
        observed.append(list(arguments))
        raise ReachedPopen("process boundary reached")

    monkeypatch.setattr(launcher.subprocess, "Popen", stop_at_popen)
    with pytest.raises(ReachedPopen, match="process boundary reached"):
        launcher.main(
            [
                "--config",
                str(config_path),
                "--config-sha256",
                config_sha256,
                "--monitor",
            ]
        )

    assert observed and observed[0][1] == str(driver)
    assert observed[0][-2:] == ["--output", str(remote_root / "attempt-v1/run-v1")]
