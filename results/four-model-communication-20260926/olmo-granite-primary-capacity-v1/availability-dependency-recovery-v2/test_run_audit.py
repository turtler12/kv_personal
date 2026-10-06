from pathlib import Path
import hashlib
import importlib.util
import os
import pytest

spec = importlib.util.spec_from_file_location(
    "h_dependency_recovery", Path(__file__).with_name("run_audit.py")
)
assert spec and spec.loader
subject = importlib.util.module_from_spec(spec)
spec.loader.exec_module(subject)


def test_exact_file_and_changed_hash(tmp_path):
    path = tmp_path / "prerequisite.py"
    path.write_bytes(b"known bytes")
    assert (
        subject.read_exact(path, hashlib.sha256(b"known bytes").hexdigest())
        == b"known bytes"
    )
    with pytest.raises(ValueError, match="prerequisite changed"):
        subject.read_exact(path, "0" * 64)


def test_symlink_is_rejected(tmp_path):
    path = tmp_path / "prerequisite.py"
    target = tmp_path / "target.py"
    target.write_bytes(b"known bytes")
    path.symlink_to(target)
    with pytest.raises(OSError):
        subject.read_exact(path, hashlib.sha256(b"known bytes").hexdigest())


def test_same_size_atomic_replacement_is_rejected(tmp_path, monkeypatch):
    path = tmp_path / "prerequisite.py"
    replacement = tmp_path / "replacement.py"
    path.write_bytes(b"known bytes")
    replacement.write_bytes(b"known bytes")
    original = os.read
    swapped = False

    def replacing_read(fd, length):
        nonlocal swapped
        result = original(fd, length)
        if not swapped:
            os.replace(replacement, path)
            swapped = True
        return result

    monkeypatch.setattr(subject.os, "read", replacing_read)
    with pytest.raises(ValueError, match="changed during read"):
        subject.read_exact(path, hashlib.sha256(b"known bytes").hexdigest())
