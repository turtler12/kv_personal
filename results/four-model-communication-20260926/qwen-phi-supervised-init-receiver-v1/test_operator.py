"""Exercise exclusive full-study upload alongside a completed resource smoke."""

import importlib.util
from pathlib import Path
import subprocess
import sys

import pytest


spec = importlib.util.spec_from_file_location("supervised_operator", Path(__file__).with_name("operate.py"))
assert spec and spec.loader
operator = importlib.util.module_from_spec(spec)
spec.loader.exec_module(operator)


def prepare(root):
    return subprocess.run(
        [sys.executable, "-c", operator.REMOTE_PREPARE, str(root)],
        capture_output=True, text=True, timeout=10,
    )


@pytest.mark.parametrize("with_smoke", [False, True])
def test_exclusive_upload_with_optional_smoke(tmp_path, with_smoke):
    root = tmp_path / "study"
    if with_smoke:
        smoke = root / "resource-smoke-v1"
        smoke.mkdir(parents=True)
        (smoke / "result.json").write_text("preserved")
    assert prepare(root).returncode == 0
    assert (root / ".full-upload-claimed-v1").is_file()
    assert prepare(root).returncode != 0
    if with_smoke:
        assert (root / "resource-smoke-v1/result.json").read_text() == "preserved"


@pytest.mark.parametrize("existing", ["code-v1", "attempt-v1", "upload-manifest-v1.json"])
def test_refuses_existing_payload(tmp_path, existing):
    root = tmp_path / "study"
    root.mkdir()
    (root / existing).write_text("preserved")
    assert prepare(root).returncode != 0
    assert (root / existing).read_text() == "preserved"
    assert not (root / ".full-upload-claimed-v1").exists()


def test_refuses_smoke_symlink(tmp_path):
    root = tmp_path / "study"
    root.mkdir()
    foreign = tmp_path / "foreign"
    foreign.mkdir()
    (root / "resource-smoke-v1").symlink_to(foreign, target_is_directory=True)
    assert prepare(root).returncode != 0
    assert not list(foreign.iterdir())
