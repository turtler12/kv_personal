"""kvt.store.atomic: atomic writes (incl. a writer SIGKILLed mid-write), robust reads with transient retries,
safetensors parse = safetensors.load_file, sidecars."""

from __future__ import annotations

import errno
import signal

import pytest
import torch
from _store_proc import spawn, wait_for
from safetensors.torch import load_file

from kvt.store import atomic


def test_write_read_roundtrip(tmp_path):
    p = tmp_path / "a" / "b.json"
    atomic.write_json_atomic(p, {"b": 1, "a": [1.5, "é"]})
    assert atomic.read_json(p) == {"a": [1.5, "é"], "b": 1}
    assert p.read_text().endswith("\n")
    assert [x.name for x in p.parent.iterdir()] == ["b.json"]  # no tmp left behind
    with pytest.raises(ValueError):
        atomic.write_json_atomic(p, {"x": float("nan")})
    assert atomic.read_json(p) == {"a": [1.5, "é"], "b": 1}  # failed write left the old file


def test_atomic_target_exception_keeps_old(tmp_path):
    p = tmp_path / "f.bin"
    atomic.write_bytes_atomic(p, b"old")
    with pytest.raises(RuntimeError), atomic.atomic_target(p) as tmp:
        tmp.write_bytes(b"new-partial")
        raise RuntimeError("boom")
    assert p.read_bytes() == b"old"
    assert sorted(x.name for x in tmp_path.iterdir()) == ["f.bin"]


def test_tmp_names_have_host_and_pid(tmp_path):
    import os
    import socket

    t = atomic.tmp_path(tmp_path / "x.json")
    assert t.parent == tmp_path and t.name.startswith(f".x.json.{socket.gethostname()}.{os.getpid()}.")
    assert t.name.endswith(".tmp") and t != atomic.tmp_path(tmp_path / "x.json")


def test_sigkill_mid_write_keeps_old_file(tmp_path):
    p = tmp_path / "big.bin"
    atomic.write_bytes_atomic(p, b"OLD" * 10)
    proc = spawn(f"""
        import time
        from pathlib import Path
        from kvt.store import atomic
        with atomic.atomic_target(Path({str(p)!r})) as tmp:
            with open(tmp, "wb") as fh:
                fh.write(b"N" * 1_000_000)
                fh.flush()
                print("MID", flush=True)
                time.sleep(60)
    """)
    wait_for(proc, "MID")
    proc.send_signal(signal.SIGKILL)
    proc.wait(timeout=30)
    assert proc.returncode == -signal.SIGKILL
    assert p.read_bytes() == b"OLD" * 10
    leftovers = [x for x in tmp_path.iterdir() if x.name != "big.bin"]
    assert len(leftovers) == 1 and leftovers[0].name.startswith(".big.bin.") and leftovers[0].name.endswith(".tmp")


class _Flaky:
    """Wraps ``open`` so the first ``fails`` reads raise ``err`` (as geesefs does under load)."""

    def __init__(self, fails: int, err: int) -> None:
        self.fails, self.err, self.calls = fails, err, 0

    def wrap(self, fh):
        outer = self

        class F:
            def __enter__(self):
                return self

            def __exit__(self, *a):
                fh.close()

            def seek(self, n):
                fh.seek(n)

            def _maybe_fail(self):
                outer.calls += 1
                if outer.fails > 0:
                    outer.fails -= 1
                    raise OSError(outer.err, "transient")

            def read(self, n):
                self._maybe_fail()
                return fh.read(min(n, 7))

            def readinto(self, view):
                self._maybe_fail()
                return fh.readinto(view[:7])

        return F()


@pytest.mark.parametrize("err", [errno.ENOMEM, errno.EIO])
def test_robust_read_retries_transient(tmp_path, monkeypatch, err):
    p = tmp_path / "d.bin"
    data = bytes(range(256)) * 3
    p.write_bytes(data)
    real_open = open
    flaky = _Flaky(3, err)
    monkeypatch.setattr("builtins.open", lambda *a, **k: flaky.wrap(real_open(*a, **k)))
    assert bytes(atomic.read_bytes(p, backoff_s=0.0, chunk_size=7)) == data
    flaky.fails = 2
    assert b"".join(atomic.iter_chunks(p, backoff_s=0.0, chunk_size=7)) == data


def test_robust_read_gives_up(tmp_path, monkeypatch):
    p = tmp_path / "d.bin"
    p.write_bytes(b"x" * 100)
    real_open = open
    monkeypatch.setattr("builtins.open", lambda *a, **k: _Flaky(10, errno.EIO).wrap(real_open(*a, **k)))
    with pytest.raises(OSError):
        atomic.read_bytes(p, retries=2, backoff_s=0.0)
    monkeypatch.setattr("builtins.open", lambda *a, **k: _Flaky(1, errno.ENOENT).wrap(real_open(*a, **k)))
    with pytest.raises(OSError):  # not transient: no retry
        atomic.read_bytes(p, retries=5, backoff_s=0.0)


def test_safetensors_roundtrip_matches_load_file(tmp_path):
    p = tmp_path / "t.safetensors"
    x = torch.randn(4, 5, dtype=torch.float64)
    ts = {"a": x, "b": torch.arange(6, dtype=torch.int32).reshape(2, 3), "c": torch.randn(3).to(torch.bfloat16),
          "same": x, "view": x[1], "empty": torch.empty(0, 3), "fp8": torch.randn(4).to(torch.float8_e4m3fn)}
    atomic.save_safetensors_atomic(p, ts, {"k": "v"})
    got, meta = atomic.load_safetensors(p)
    ref = load_file(str(p))
    assert meta == {"k": "v"}
    assert set(got) == set(ts) == set(ref)
    for k in ts:
        assert got[k].dtype == ref[k].dtype and got[k].shape == ref[k].shape
        assert torch.equal(got[k].view(torch.uint8), ref[k].view(torch.uint8))
    assert torch.equal(got["view"], x[1])


def test_map_bytes_parse_is_bitwise_and_private(tmp_path, monkeypatch):
    """A mapped safetensors file parses to the read file's bits; the tensors are views of the private mapping (alive
    after the mapping object is dropped; a write never reaches the file); a FUSE path / an empty file is read whole."""
    import gc
    import mmap

    p = tmp_path / "m.safetensors"
    ts = {"G": torch.randn(64, 64, dtype=torch.float64), "xs": torch.randn(64, dtype=torch.float64)}
    atomic.save_safetensors_atomic(p, ts, {"kvt": "{}"})
    before = p.read_bytes()
    buf = atomic.map_bytes(p)
    assert isinstance(buf, mmap.mmap) and not atomic.on_fuse(p)
    got, meta = atomic.parse_safetensors(buf, name=str(p))
    ref, _ = atomic.load_safetensors(p)
    del buf
    gc.collect()
    assert meta == {"kvt": "{}"} and all(torch.equal(got[k], ref[k]) and torch.equal(got[k], ts[k]) for k in ts)
    got["G"].add_(1.0)                              # copy-on-write: the file keeps its bytes
    assert p.read_bytes() == before and torch.equal(got["G"], ts["G"] + 1.0)
    monkeypatch.setattr(atomic, "on_fuse", lambda path: True)
    assert isinstance(atomic.map_bytes(p), bytearray)
    (tmp_path / "empty").write_bytes(b"")
    monkeypatch.undo()
    assert atomic.map_bytes(tmp_path / "empty") == bytearray()


def test_on_fuse_reads_the_mount_table(tmp_path, monkeypatch):
    table = "rootfs / overlay rw 0 0\ns3 /kvt-fuse-test fuse.geesefs rw 0 0\ntmpfs /dev/shm tmpfs rw 0 0\n"
    real = atomic.Path.read_text
    monkeypatch.setattr(atomic.Path, "read_text", lambda self, *a, **k: table if str(self) == "/proc/self/mounts"
                        else real(self, *a, **k))
    assert atomic.on_fuse(atomic.Path("/kvt-fuse-test/kvt/stats/x"))
    assert not atomic.on_fuse(atomic.Path("/kvt-fuse-testx/y")) and not atomic.on_fuse(atomic.Path("/dev/shm/z"))


def test_parse_torn_safetensors_raises(tmp_path):
    p = tmp_path / "t.safetensors"
    atomic.save_safetensors_atomic(p, {"a": torch.randn(100)}, {})
    buf = atomic.read_bytes(p)
    with pytest.raises(ValueError, match="torn"):
        atomic.parse_safetensors(buf[: len(buf) - 10])


def test_sidecar(tmp_path):
    import hashlib

    p = tmp_path / "f.bin"
    p.write_bytes(b"hello")
    assert atomic.read_sidecar(p) is None
    sha = atomic.write_sidecar(p)
    assert sha == hashlib.sha256(b"hello").hexdigest() == atomic.sha256_file(p)
    assert atomic.sidecar_path(p).read_text() == f"{sha}  f.bin\n"
    assert atomic.read_sidecar(p) == atomic.sha256_file(p)
    p.write_bytes(b"hellO")
    assert atomic.read_sidecar(p) != atomic.sha256_file(p)
    assert atomic.write_sidecar(p, atomic.sha256_bytes(b"hellO")) == atomic.sha256_file(p)
    assert atomic.read_sidecar(p) == atomic.sha256_file(p)
    with pytest.raises(ValueError):
        atomic.write_sidecar(p, "nothex")
