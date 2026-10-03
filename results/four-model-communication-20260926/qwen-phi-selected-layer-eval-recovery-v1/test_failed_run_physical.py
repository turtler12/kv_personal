"""Fail-closed file integrity and authorized transport checks."""

import hashlib
import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "failed_closure", Path(__file__).with_name("verify_failed_run.py")
)
assert spec and spec.loader
v = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v)


def binding(path):
    return dict(
        path=str(path.resolve()),
        bytes=path.stat().st_size,
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
    )


def test_hash_and_stat_distinction(tmp_path):
    p = tmp_path / "cache.pt"
    p.write_bytes(b"abc")
    b = binding(p)
    assert v.physical(b, rehash=True)["rehashed"] is True
    p.write_bytes(b"def")
    assert v.physical(b, rehash=False)["rehashed"] is False
    with pytest.raises(ValueError, match="content changed"):
        v.physical(b, rehash=True)


def test_size_and_symlink_rejection(tmp_path):
    p = tmp_path / "cache.pt"
    p.write_bytes(b"abc")
    b = binding(p)
    p.write_bytes(b"longer")
    with pytest.raises(ValueError, match="resized"):
        v.physical(b, rehash=False)
    link = tmp_path / "alias.pt"
    link.symlink_to(p)
    with pytest.raises(ValueError, match="symlink"):
        v.physical({**binding(p), "path": str(link)}, rehash=True)


def test_exact_authorized_ssh_and_quoted_payload():
    argv = v.command({"metadata": {}})
    assert argv[-2] == "ubuntu@192.222.58.253"
    assert "StrictHostKeyChecking=yes" in argv
    import shlex

    remote = shlex.split(argv[-1])
    assert len(remote) == 4
    assert remote[0] == "/home/ubuntu/model-mesh-20260926/runtime/bin/python"
    assert remote[-1] == '{"metadata": {}}'
