"""Bounded, lossless zlib storage for future disk-backed capture shards."""

from __future__ import annotations

import hashlib
import os
import tempfile
import zlib
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Mapping


SCHEMA = "cross-family-lossless-capture/v1"
DEFAULT_CHUNK_BYTES = 512 * 1024
MAX_CHUNK_BYTES = 1024 * 1024


class CommittedCaptureCleanupError(RuntimeError):
    """The destination is committed, but its operation-owned temp link remains."""

    committed = True

    def __init__(self, destination: Path, temporary: Path, metadata: dict[str, Any]) -> None:
        super().__init__(f"capture committed at {destination}; temporary link cleanup failed: {temporary}")
        self.destination = destination
        self.temporary = temporary
        self.metadata = metadata


def _chunk_size(value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= MAX_CHUNK_BYTES:
        raise ValueError(f"chunk_bytes must be an integer in [1, {MAX_CHUNK_BYTES}]")
    return value


def _metadata(raw_bytes: int, raw_sha: str, compressed_bytes: int, compressed_sha: str,
              chunk_bytes: int) -> dict[str, Any]:
    return {
        "schema": SCHEMA,
        "codec": {"name": "zlib", "level": 1, "wbits": zlib.MAX_WBITS,
                  "runtime_version": zlib.ZLIB_RUNTIME_VERSION},
        "chunk_bytes": chunk_bytes,
        "raw": {"bytes": raw_bytes, "sha256": raw_sha},
        "compressed": {"bytes": compressed_bytes, "sha256": compressed_sha},
    }


def _validate_metadata(value: Mapping[str, Any]) -> tuple[int, str, int, str, int]:
    codec = value.get("codec")
    if (value.get("schema") != SCHEMA or not isinstance(codec, Mapping)
            or codec.get("name") != "zlib" or codec.get("level") != 1
            or codec.get("wbits") != zlib.MAX_WBITS
            or not isinstance(codec.get("runtime_version"), str)):
        raise ValueError("capture codec metadata changed")
    declared_chunk: Any = value.get("chunk_bytes")
    chunk_bytes = _chunk_size(declared_chunk)
    raw, compressed = value.get("raw"), value.get("compressed")
    if not isinstance(raw, Mapping) or not isinstance(compressed, Mapping):
        raise ValueError("capture byte/hash metadata is missing")
    values = (raw.get("bytes"), raw.get("sha256"), compressed.get("bytes"), compressed.get("sha256"))
    raw_bytes, raw_sha, compressed_bytes, compressed_sha = values
    if (isinstance(raw_bytes, bool) or not isinstance(raw_bytes, int) or raw_bytes < 0
            or isinstance(compressed_bytes, bool) or not isinstance(compressed_bytes, int)
            or compressed_bytes <= 0 or not isinstance(raw_sha, str) or len(raw_sha) != 64
            or not isinstance(compressed_sha, str) or len(compressed_sha) != 64):
        raise ValueError("capture byte/hash metadata is invalid")
    return raw_bytes, raw_sha, compressed_bytes, compressed_sha, chunk_bytes


def encode_file(source: Path, destination: Path, *, chunk_bytes: int = DEFAULT_CHUNK_BYTES) -> dict[str, Any]:
    """Encode source to a new path atomically; never replace source or destination."""
    chunk_bytes = _chunk_size(chunk_bytes)
    source, destination = Path(source), Path(destination)
    if destination.exists():
        raise FileExistsError(destination)
    if not destination.parent.is_dir():
        raise FileNotFoundError(destination.parent)
    raw_hash, compressed_hash = hashlib.sha256(), hashlib.sha256()
    raw_bytes = compressed_bytes = 0
    temporary: Path | None = None
    descriptor = -1
    committed = False
    try:
        descriptor, name = tempfile.mkstemp(prefix=f".{destination.name}.", suffix=".partial",
                                             dir=destination.parent)
        temporary = Path(name)
        compressor = zlib.compressobj(level=1, wbits=zlib.MAX_WBITS)
        output_stream = os.fdopen(descriptor, "wb")
        descriptor = -1
        with output_stream as output, source.open("rb") as input_stream:
            while block := input_stream.read(chunk_bytes):
                raw_hash.update(block)
                raw_bytes += len(block)
                encoded = compressor.compress(block)
                if encoded:
                    output.write(encoded)
                    compressed_hash.update(encoded)
                    compressed_bytes += len(encoded)
            encoded = compressor.flush(zlib.Z_FINISH)
            output.write(encoded)
            compressed_hash.update(encoded)
            compressed_bytes += len(encoded)
            output.flush()
            os.fsync(output.fileno())
        metadata = _metadata(raw_bytes, raw_hash.hexdigest(), compressed_bytes,
                             compressed_hash.hexdigest(), chunk_bytes)
        # A successful link is the commit point. Never unlink destination afterward: it may be replaced.
        os.link(temporary, destination)
        committed = True
        try:
            os.unlink(temporary)
        except BaseException as error:
            raise CommittedCaptureCleanupError(destination, temporary, metadata) from error
        temporary = None
        return metadata
    finally:
        if descriptor >= 0:
            os.close(descriptor)
        if temporary is not None and not committed:
            temporary.unlink(missing_ok=True)


def _write_bounded(output: Any, decompressor: Any, encoded: bytes | memoryview,
                   raw_hash: Any, raw_bytes: int, declared_bytes: int,
                   chunk_bytes: int) -> int:
    pending = encoded
    while pending:
        remaining = declared_bytes - raw_bytes
        restored = decompressor.decompress(pending, min(chunk_bytes, max(1, remaining + 1)))
        pending = decompressor.unconsumed_tail
        if raw_bytes + len(restored) > declared_bytes:
            raise ValueError("decompressed capture exceeds declared raw bytes")
        if restored:
            output.write(restored)
            raw_hash.update(restored)
            raw_bytes += len(restored)
    return raw_bytes


@contextmanager
def decode_to_verified_spool(
    source: Path,
    metadata: Mapping[str, Any],
    *,
    spool_dir: Path | None = None,
) -> Iterator[Path]:
    """Yield a private decoded spool only after strict stream and metadata verification."""
    declared_raw, declared_raw_sha, declared_compressed, declared_compressed_sha, chunk_bytes = (
        _validate_metadata(metadata)
    )
    source = Path(source)
    directory = Path(spool_dir) if spool_dir is not None else source.parent
    if not directory.is_dir():
        raise FileNotFoundError(directory)
    spool: Path | None = None
    descriptor = -1
    try:
        descriptor, name = tempfile.mkstemp(prefix=".capture-decoded-", suffix=".spool", dir=directory)
        spool = Path(name)
        raw_hash, compressed_hash = hashlib.sha256(), hashlib.sha256()
        raw_bytes = compressed_bytes = 0
        decompressor = zlib.decompressobj(wbits=zlib.MAX_WBITS)
        output_stream = os.fdopen(descriptor, "wb")
        descriptor = -1
        with output_stream as output, source.open("rb") as input_stream:
            while block := input_stream.read(chunk_bytes):
                if decompressor.eof:
                    raise ValueError("compressed capture contains trailing bytes")
                compressed_hash.update(block)
                compressed_bytes += len(block)
                if compressed_bytes > declared_compressed:
                    raise ValueError("compressed capture exceeds declared bytes")
                raw_bytes = _write_bounded(output, decompressor, block, raw_hash, raw_bytes,
                                           declared_raw, chunk_bytes)
                if decompressor.unused_data:
                    raise ValueError("compressed capture contains trailing bytes")
            while True:
                remaining = declared_raw - raw_bytes
                tail = decompressor.decompress(b"", min(chunk_bytes, max(1, remaining + 1)))
                if not tail:
                    break
                if raw_bytes + len(tail) > declared_raw:
                    raise ValueError("decompressed capture exceeds declared raw bytes")
                output.write(tail)
                raw_hash.update(tail)
                raw_bytes += len(tail)
            output.flush()
            os.fsync(output.fileno())
        if not decompressor.eof or decompressor.unused_data:
            raise ValueError("compressed capture is truncated or has trailing bytes")
        if compressed_bytes != declared_compressed or compressed_hash.hexdigest() != declared_compressed_sha:
            raise ValueError("compressed capture length or SHA256 differs from metadata")
        if raw_bytes != declared_raw or raw_hash.hexdigest() != declared_raw_sha:
            raise ValueError("decoded capture length or SHA256 differs from metadata")
        yield spool
    finally:
        if descriptor >= 0:
            os.close(descriptor)
        if spool is not None:
            spool.unlink(missing_ok=True)


__all__ = [
    "CommittedCaptureCleanupError", "DEFAULT_CHUNK_BYTES", "MAX_CHUNK_BYTES", "SCHEMA",
    "decode_to_verified_spool", "encode_file",
]
