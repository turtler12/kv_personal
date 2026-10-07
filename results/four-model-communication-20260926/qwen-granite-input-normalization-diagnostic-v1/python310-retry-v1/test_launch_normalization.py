from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path
from typing import Any

import pytest


ROOT = Path(__file__).resolve().parent
REFERENCE_TEST_SHA = "74f24ece063dba8e0ac4efb4497fc33b483688d4eec27b5a3b4c92a0beb13023"


def load(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


subject = load("normalization_launcher_subject", ROOT / "launch_normalization.py")
reference_tests = ROOT.parents[1] / (
    "qwen-granite-direct-map-quality-v1/evaluation-v1/test_launch_evaluation.py"
)
assert hashlib.sha256(reference_tests.read_bytes()).hexdigest() == REFERENCE_TEST_SHA
original = load("accepted_launcher_mechanics_tests", reference_tests)
original_config = original._config


def config(*args: Any) -> dict[str, Any]:
    value = original_config(*args)
    value["schema"] = "qwen-granite-input-normalization-diagnostic-config/v1"
    return value


original.load_launcher = subject.load_launcher
original._config = config
# Re-run all accepted process/lock/verified-FD tests against the adapted module.
for test_name, test_function in vars(original).items():
    if test_name.startswith("test_"):
        globals()[test_name] = test_function


def test_only_four_literal_labels_change() -> None:
    raw = subject.reference_path().read_bytes()
    observed = subject.diagnostic_source(raw)
    expected = (
        raw.decode()
        .replace(subject.OLD_ROOT, subject.NEW_ROOT)
        .replace(subject.OLD_SCHEMA, subject.NEW_SCHEMA)
    )
    assert observed == expected
    launcher = subject.load_launcher()
    assert launcher.REMOTE_ROOT == subject.NEW_ROOT
    assert launcher.TIMEOUT_SECONDS == 600
    assert launcher.LOCK_INODE == 19190451


def test_modified_reference_rejected_before_execution(tmp_path: Path) -> None:
    path = tmp_path / "reference.py"
    path.write_text("raise AssertionError('must never execute')\n")
    with pytest.raises(ValueError, match="reference changed"):
        subject.load_launcher(path)


def test_symlink_reference_rejected(tmp_path: Path) -> None:
    path = tmp_path / "reference.py"
    path.symlink_to(subject.reference_path())
    with pytest.raises(OSError):
        subject.load_launcher(path)
