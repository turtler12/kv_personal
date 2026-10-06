from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

import pytest

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
MODEL_IDENTITY = (
    "ibm-granite/granite-3.3-8b-instruct@51dd4bc2ade4059a6bd87649d68aa11e4fb2529b"
)


def load(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_failure_evidence_and_patch_are_exact() -> None:
    recovery = load("alpha_zero_recovery", HERE / "collect_diagnostic_recovery.py")
    original, script = recovery.recovered_remote_check()
    assert recovery.validate_failure()["normal_collector_runs"] == 1
    assert original.REMOTE_CHECK != script
    assert "'granite',validated['base'].TARGET_ARTIFACT" in script
    assert (
        "validated['base'].TARGET_IDENTITY,validated['base'].TARGET_ARTIFACT"
        not in script
    )


def test_failure_evidence_mutation_rejects(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recovery = load(
        "alpha_zero_recovery_tamper", HERE / "collect_diagnostic_recovery.py"
    )
    value = json.loads(recovery.ERROR.read_text())
    value["gpu_phase_rerun"] = True
    changed = tmp_path / "collector-error-v1.json"
    changed.write_text(json.dumps(value))
    monkeypatch.setattr(recovery, "ERROR", changed)
    with pytest.raises(RuntimeError, match="failure evidence changed"):
        recovery.validate_failure()


def test_verified_read_rejects_symlink_and_same_size_replacement(
    tmp_path: Path,
) -> None:
    recovery = load("alpha_zero_recovery_read", HERE / "collect_diagnostic_recovery.py")
    original = tmp_path / "original.py"
    original.write_bytes(b"same bytes\n")
    link = tmp_path / "link.py"
    link.symlink_to(original)
    with pytest.raises(OSError):
        recovery.read_regular(link)

    replacement = tmp_path / "replacement.py"
    replacement.write_bytes(b"new! bytes\n")
    assert replacement.stat().st_size == original.stat().st_size
    with pytest.raises(RuntimeError, match="changed during read"):
        recovery.read_regular(original, lambda: os.replace(replacement, original))


def test_publication_rolls_back_after_directory_publish(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recovery = load(
        "alpha_zero_recovery_publish", HERE / "collect_diagnostic_recovery.py"
    )
    monkeypatch.setattr(recovery, "STUDY", tmp_path)
    receipt = tmp_path / "diagnostic-physical-closure-v1.json"
    original_open = Path.open

    def fail_receipt(path: Path, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
        if path == receipt and mode == "xb":
            raise OSError("forced receipt publication failure")
        return original_open(path, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", fail_receipt)
    with pytest.raises(OSError, match="forced receipt"):
        recovery.publish({"run-v1/RUN.json": b"{}\n"}, {"schema": "test"})
    assert not (tmp_path / "retrieved-diagnostic-v1").exists()
    assert not receipt.exists()
    assert not (tmp_path / ".collector-recovery-publish.lock").exists()
    assert not list(tmp_path.glob(".collector-recovery-*"))


def test_actual_embedded_checker_reproduces_alias_failure_and_recovers(
    tmp_path: Path,
) -> None:
    recovery = load("alpha_zero_recovery_exec", HERE / "collect_diagnostic_recovery.py")
    parent_test = load(
        "alpha_zero_parent_remote_fixture", STUDY / "test_collect_diagnostic.py"
    )
    root, environment = parent_test.stage_remote(tmp_path)
    phase_path = root / "code-v1/diagnostic_phase.py"
    phase = phase_path.read_text().replace(
        'TARGET_IDENTITY="granite"', f"TARGET_IDENTITY={MODEL_IDENTITY!r}"
    )
    phase_path.write_text(phase)
    original = subprocess.run(
        [
            sys.executable,
            "-c",
            load("frozen_collector_test", STUDY / "collect_diagnostic.py").REMOTE_CHECK,
            str(root),
        ],
        text=True,
        capture_output=True,
        env=environment,
        check=False,
    )
    assert original.returncode != 0
    assert "execution token proof changed" in original.stderr
    _, script = recovery.recovered_remote_check()
    repaired = subprocess.run(
        [sys.executable, "-c", script, str(root)],
        text=True,
        capture_output=True,
        env=environment,
        check=False,
    )
    assert repaired.returncode == 0, repaired.stderr
    payload = json.loads(repaired.stdout)
    decoded, closure = recovery.validate_payload(
        payload, load("frozen_collector_validation", STUDY / "collect_diagnostic.py")
    )
    assert set(decoded) == set(payload["files"])
    assert closure == payload["closure"]
    assert len(payload["files"]) == 16
    assert len(payload["closure"]["files"]) == 10
    assert payload["closure"]["historical_tensor_files_rehashed"] == 0
    assert payload["closure"]["new_tensor_files"] == 0
    tampered = json.loads(repaired.stdout)
    last = sorted(tampered["bindings"])[-1]
    tampered["bindings"][last]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="byte transport changed"):
        recovery.validate_payload(
            tampered, load("frozen_collector_tamper", STUDY / "collect_diagnostic.py")
        )
