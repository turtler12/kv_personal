from __future__ import annotations

import hashlib
import importlib.util
import os
import zlib
from pathlib import Path
from typing import Any

import pytest


HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("future_capture_codec", HERE / "capture_codec.py")
assert SPEC is not None and SPEC.loader is not None
CODEC = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(CODEC)


def encoded(tmp_path: Path, value: bytes, *, chunk_bytes: int = 31) -> tuple[Path, Path, dict[str, Any]]:
    raw, compressed = tmp_path / "raw.pt", tmp_path / "raw.pt.zlib"
    raw.write_bytes(value)
    metadata = CODEC.encode_file(raw, compressed, chunk_bytes=chunk_bytes)
    return raw, compressed, metadata


def test_byte_roundtrip_metadata_and_context_cleanup(tmp_path: Path) -> None:
    value = bytes(range(256)) * 37 + b"tail"
    raw, compressed, metadata = encoded(tmp_path, value)
    assert metadata["schema"] == CODEC.SCHEMA
    assert raw.read_bytes() == value
    assert metadata["raw"] == {"bytes": len(value), "sha256": hashlib.sha256(value).hexdigest()}
    assert metadata["compressed"]["bytes"] == compressed.stat().st_size
    with CODEC.decode_to_verified_spool(compressed, metadata, spool_dir=tmp_path) as spool:
        assert spool.read_bytes() == value
        assert spool != raw and spool != compressed
        name = spool
    assert not name.exists()


def test_consumer_failure_cleans_only_its_verified_spool(tmp_path: Path) -> None:
    _, compressed, metadata = encoded(tmp_path, b"consumer lifetime" * 200)
    unrelated = tmp_path / ".capture-decoded-unrelated.spool"
    unrelated.write_bytes(b"preserve")
    spool: Path | None = None
    with pytest.raises(RuntimeError, match="consumer failed"):
        with CODEC.decode_to_verified_spool(compressed, metadata, spool_dir=tmp_path) as value:
            spool = value
            raise RuntimeError("consumer failed")
    assert spool is not None and not spool.exists()
    assert unrelated.read_bytes() == b"preserve"


def test_tiny_cpu_torch_tensor_roundtrip(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    raw = tmp_path / "tensor.pt"
    values = {
        "bf16": torch.arange(24, dtype=torch.bfloat16).reshape(2, 3, 4),
        "fp32": torch.linspace(-1, 1, 15, dtype=torch.float32).reshape(3, 5),
    }
    torch.save(values, raw)
    compressed = tmp_path / "tensor.pt.zlib"
    metadata = CODEC.encode_file(raw, compressed, chunk_bytes=43)
    with CODEC.decode_to_verified_spool(compressed, metadata, spool_dir=tmp_path) as spool:
        restored = torch.load(spool, map_location="cpu", weights_only=True)
    for key, tensor in values.items():
        assert restored[key].dtype == tensor.dtype
        assert restored[key].shape == tensor.shape
        assert torch.equal(restored[key], tensor)


@pytest.mark.parametrize("mutation", ["corrupt", "truncate", "trailing"])
def test_rejects_corruption_truncation_and_trailing_bytes(tmp_path: Path, mutation: str) -> None:
    _, compressed, metadata = encoded(tmp_path, b"capture" * 10_000)
    value = bytearray(compressed.read_bytes())
    if mutation == "corrupt":
        value[len(value) // 2] ^= 0x80
    elif mutation == "truncate":
        del value[-3:]
    else:
        value.extend(b"trailing")
    compressed.write_bytes(value)
    before = set(tmp_path.iterdir())
    with pytest.raises((ValueError, zlib_error())):
        with CODEC.decode_to_verified_spool(compressed, metadata, spool_dir=tmp_path):
            pytest.fail("invalid stream was published")
    assert set(tmp_path.iterdir()) == before


def zlib_error() -> type[Exception]:
    return zlib.error


def test_truncated_highly_compressible_stream_chunk_one_has_no_unbounded_flush(tmp_path: Path) -> None:
    raw = b"x" * 2_000_000
    compressed = zlib.compress(raw, level=1)[:-10]
    path = tmp_path / "truncated.zlib"
    path.write_bytes(compressed)
    metadata = CODEC._metadata(  # noqa: SLF001 - exact malformed-stream regression fixture
        len(raw), hashlib.sha256(raw).hexdigest(), len(compressed),
        hashlib.sha256(compressed).hexdigest(), 1,
    )
    with pytest.raises(ValueError, match="truncated"):
        with CODEC.decode_to_verified_spool(path, metadata, spool_dir=tmp_path):
            pytest.fail("truncated stream was published")
    assert not list(tmp_path.glob(".capture-decoded-*.spool"))


@pytest.mark.parametrize("field,value", [("raw_sha", "0" * 64), ("raw_bytes", 2),
                                           ("compressed_sha", "f" * 64), ("compressed_bytes", 1)])
def test_rejects_wrong_declared_hashes_and_sizes(tmp_path: Path, field: str, value: Any) -> None:
    _, compressed, metadata = encoded(tmp_path, b"bounded-output" * 5000)
    changed = {**metadata, "raw": dict(metadata["raw"]), "compressed": dict(metadata["compressed"])}
    group, key = field.split("_", 1)
    changed[group]["sha256" if key == "sha" else key] = value
    with pytest.raises(ValueError):
        with CODEC.decode_to_verified_spool(compressed, changed, spool_dir=tmp_path):
            pytest.fail("invalid metadata was accepted")
    assert not list(tmp_path.glob(".capture-decoded-*.spool"))


def test_raw_size_cap_stops_decompression_overrun_and_cleans_spool(tmp_path: Path) -> None:
    _, compressed, metadata = encoded(tmp_path, b"x" * 2_000_000, chunk_bytes=127)
    changed = {**metadata, "raw": {**metadata["raw"], "bytes": 128}}
    with pytest.raises(ValueError, match="exceeds declared raw bytes"):
        with CODEC.decode_to_verified_spool(compressed, changed, spool_dir=tmp_path):
            pytest.fail("oversize raw stream was published")
    assert not list(tmp_path.glob(".capture-decoded-*.spool"))


def test_encode_never_overwrites_destination(tmp_path: Path) -> None:
    raw, destination = tmp_path / "raw", tmp_path / "existing.zlib"
    raw.write_bytes(b"new capture")
    destination.write_bytes(b"preserve me")
    with pytest.raises(FileExistsError):
        CODEC.encode_file(raw, destination)
    assert destination.read_bytes() == b"preserve me"
    assert raw.read_bytes() == b"new capture"


def test_encode_failure_leaves_no_published_or_partial_output(tmp_path: Path) -> None:
    missing, destination = tmp_path / "missing", tmp_path / "future.zlib"
    unrelated = tmp_path / ".unrelated.partial"
    unrelated.write_bytes(b"preserve")
    with pytest.raises(FileNotFoundError):
        CODEC.encode_file(missing, destination)
    assert not destination.exists()
    assert unrelated.read_bytes() == b"preserve"
    assert list(tmp_path.glob(".*.partial")) == [unrelated]


def test_postcommit_cleanup_never_deletes_concurrent_destination_replacement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw, destination = tmp_path / "raw", tmp_path / "future.zlib"
    raw.write_bytes(b"new capture" * 100)
    original_unlink = CODEC.os.unlink
    failed = False

    def fail_after_replacing_destination(path: Any, *args: Any, **kwargs: Any) -> None:
        nonlocal failed
        candidate = Path(path)
        if not failed and candidate.suffix == ".partial":
            failed = True
            original_unlink(destination)
            destination.write_bytes(b"unrelated replacement")
            raise OSError("injected temp unlink failure")
        original_unlink(path, *args, **kwargs)

    monkeypatch.setattr(CODEC.os, "unlink", fail_after_replacing_destination)
    with pytest.raises(CODEC.CommittedCaptureCleanupError) as raised:
        CODEC.encode_file(raw, destination, chunk_bytes=17)
    assert raised.value.committed is True
    assert raised.value.destination == destination
    assert isinstance(raised.value.__cause__, OSError)
    assert destination.read_bytes() == b"unrelated replacement"
    assert raised.value.temporary.exists()
    original_unlink(raised.value.temporary)


def test_postcommit_cleanup_failure_reports_committed_destination_and_owned_temp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw, destination = tmp_path / "raw", tmp_path / "future.zlib"
    raw.write_bytes(b"new capture" * 100)
    original_unlink = CODEC.os.unlink
    failed = False

    def fail_once(path: Any, *args: Any, **kwargs: Any) -> None:
        nonlocal failed
        if not failed and Path(path).suffix == ".partial":
            failed = True
            raise OSError("injected temp unlink failure")
        original_unlink(path, *args, **kwargs)

    monkeypatch.setattr(CODEC.os, "unlink", fail_once)
    with pytest.raises(CODEC.CommittedCaptureCleanupError) as raised:
        CODEC.encode_file(raw, destination, chunk_bytes=17)
    error = raised.value
    assert error.committed is True and error.destination == destination
    assert destination.exists() and error.temporary.exists()
    assert error.metadata["compressed"]["bytes"] == destination.stat().st_size
    with CODEC.decode_to_verified_spool(destination, error.metadata, spool_dir=tmp_path) as spool:
        assert spool.read_bytes() == raw.read_bytes()
    original_unlink(error.temporary)


@pytest.mark.parametrize("failure_point", ["compressobj", "fdopen"])
def test_encode_closes_mkstemp_descriptor_before_context_ownership(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure_point: str,
) -> None:
    raw = tmp_path / "raw"
    raw.write_bytes(b"capture")
    original_mkstemp = CODEC.tempfile.mkstemp
    descriptors: list[int] = []

    def tracked_mkstemp(*args: Any, **kwargs: Any) -> tuple[int, str]:
        descriptor, name = original_mkstemp(*args, **kwargs)
        descriptors.append(descriptor)
        return descriptor, name

    monkeypatch.setattr(CODEC.tempfile, "mkstemp", tracked_mkstemp)
    if failure_point == "compressobj":
        monkeypatch.setattr(CODEC.zlib, "compressobj", lambda **_kwargs: (_ for _ in ()).throw(OSError("compressobj")))
    else:
        monkeypatch.setattr(CODEC.os, "fdopen", lambda *_args, **_kwargs: (_ for _ in ()).throw(OSError("fdopen")))
    with pytest.raises(OSError, match=failure_point):
        CODEC.encode_file(raw, tmp_path / "future.zlib")
    assert len(descriptors) == 1
    with pytest.raises(OSError):
        os.fstat(descriptors[0])
    assert not list(tmp_path.glob(".*.partial"))


def test_missing_compressed_source_cleans_private_spool(tmp_path: Path) -> None:
    _, compressed, metadata = encoded(tmp_path, b"temporary")
    compressed.unlink()
    with pytest.raises(FileNotFoundError):
        with CODEC.decode_to_verified_spool(compressed, metadata, spool_dir=tmp_path):
            pytest.fail("missing source was published")
    assert not list(tmp_path.glob(".capture-decoded-*.spool"))


@pytest.mark.parametrize("chunk", [0, -1, CODEC.MAX_CHUNK_BYTES + 1, True])
def test_chunk_bound_is_strict(tmp_path: Path, chunk: Any) -> None:
    raw = tmp_path / "raw"
    raw.write_bytes(b"x")
    with pytest.raises(ValueError, match="chunk_bytes"):
        CODEC.encode_file(raw, tmp_path / "out", chunk_bytes=chunk)
