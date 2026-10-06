from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parent


def load(name: str):
    path = ROOT / name
    spec = importlib.util.spec_from_file_location("paired_" + path.stem, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def bound(path: Path) -> dict[str, object]:
    raw = path.read_bytes()
    return {
        "path": str(path),
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def synthetic_resolved(builder, tmp_path: Path):
    paths = {
        "base_config": builder.FEASIBILITY / "protocol-h100-v1.json",
        "predecessor_config": builder.PREDECESSOR / "protocol-h100-v1.json",
        "paired_resource_amendment": ROOT / "RESOURCE-AMENDMENT.md",
        "paired_resource_review": ROOT / "resource-plan-review-v1.json",
        "feasibility_acceptance": builder.FEASIBILITY
        / "feasibility-independent-acceptance-v1.json",
        "feasibility_result": builder.FEASIBILITY
        / "retrieved-feasibility-allocator42-v1/run-v1/result.json",
        "feasibility_physical_closure": builder.FEASIBILITY
        / "feasibility-allocator42-physical-closure-v1.json",
        "code_review": tmp_path / "code-review-v1.json",
    }
    paths["code_review"].write_text("{}\n")
    snapshots = {path: builder.read_bound(path) for path in paths.values()}
    for name in (*builder.CODE.values(), "exact_zero_gate.py"):
        path = ROOT / name
        if path.is_file():
            snapshots[path] = builder.read_bound(path)
        else:
            raw = b"# future reviewed collector\n"
            snapshots[path] = (raw, builder.binding(raw, path))
    return {
        "paths": paths,
        "snapshots": snapshots,
        "values": {"base_config": json.loads(snapshots[paths["base_config"]][0])},
    }


def test_launcher_reaps_failed_child_and_preserves_lock(tmp_path: Path) -> None:
    launcher = load("launch_training.py")
    lock = tmp_path / "lock"
    lock.write_text("lock")
    identity = lock.stat()
    with pytest.raises(ChildProcessError):
        launcher.execute(
            [sys.executable, "-c", "raise SystemExit(7)"],
            tmp_path / "attempt",
            {"PROBE_CONFIG_SHA256": "a" * 64},
            lock,
            identity.st_dev,
            identity.st_ino,
            timeout_seconds=5,
        )
    receipt = json.loads((tmp_path / "attempt/exit.json").read_text())
    assert receipt["returncode"] == 7 and receipt["child_reaped"] is True
    assert lock.stat().st_ino == identity.st_ino


def test_launcher_refuses_existing_run_and_symlink_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    launcher = load("launch_training.py")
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
    target = tmp_path / "real.json"
    target.write_text("{}\n")
    link = tmp_path / "protocol.json"
    link.symlink_to(target)
    monkeypatch.setattr(
        launcher.subprocess, "Popen", lambda *_a, **_k: pytest.fail("must not launch")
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


def test_builder_protocol_reaches_actual_launcher_child_boundary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    builder = load("build_training_bundle.py")
    launcher = load("launch_training.py")
    config, _ = builder.protocol(synthetic_resolved(builder, tmp_path))
    code = tmp_path / "code-v1"
    code.mkdir()
    driver = code / "training_phase.py"
    driver.write_bytes((ROOT / "training_phase.py").read_bytes())
    assert launcher.__file__ is not None
    launcher_path = Path(launcher.__file__).resolve()
    lock = tmp_path / "lock"
    lock.write_text("original lock")
    identity = lock.stat()
    remote_root = tmp_path / "remote"
    config["code"]["driver"] = bound(driver)
    config["code"]["launcher"] = bound(launcher_path)
    config["lock"] = {
        "path": str(lock),
        "device": identity.st_dev,
        "inode": identity.st_ino,
    }
    config["cuda"]["gpu_uuid"] = "GPU-test"
    config["output_root"] = str(remote_root / "attempt-v1")
    raw = (json.dumps(config, sort_keys=True) + "\n").encode()
    config_path = code / "protocol-h100-v1.json"
    config_path.write_bytes(raw)
    config_sha = hashlib.sha256(raw).hexdigest()
    monkeypatch.setattr(launcher, "REMOTE_ROOT", str(remote_root))
    monkeypatch.setattr(launcher, "LOCK_PATH", lock)
    monkeypatch.setattr(launcher, "LOCK_DEVICE", identity.st_dev)
    monkeypatch.setattr(launcher, "LOCK_INODE", identity.st_ino)
    monkeypatch.setattr(launcher, "GPU_UUID", "GPU-test")

    class BoundaryReached(RuntimeError):
        pass

    observed: list[list[str]] = []

    def stop_at_spawn(arguments, **_kwargs):
        observed.append(list(arguments))
        raise BoundaryReached("child boundary reached")

    monkeypatch.setattr(launcher.subprocess, "Popen", stop_at_spawn)
    with pytest.raises(BoundaryReached, match="child boundary"):
        launcher.main(
            ["--config", str(config_path), "--config-sha256", config_sha, "--monitor"]
        )
    assert observed[0][1] == str(driver)
    assert observed[0][-2:] == ["--output", str(remote_root / "attempt-v1/run-v1")]
