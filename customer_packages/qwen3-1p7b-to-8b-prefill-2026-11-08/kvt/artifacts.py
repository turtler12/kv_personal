"""Atomic artifact writers and SHA-256 manifests for KV-transfer runs."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast


@dataclass(frozen=True, slots=True)
class ChecksumEntry:
    """Digest metadata for one artifact file."""

    path: str
    sha256: str
    size_bytes: int

    def to_dict(self) -> dict[str, str | int]:
        return {"path": self.path, "sha256": self.sha256, "size_bytes": self.size_bytes}


@dataclass(frozen=True, slots=True)
class ChecksumManifest:
    """Deterministic SHA-256 manifest for a set of artifact files."""

    algorithm: str
    entries: tuple[ChecksumEntry, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "algorithm": self.algorithm,
            "entries": [entry.to_dict() for entry in self.entries],
        }


def stable_json_bytes(value: Any) -> bytes:
    """Serialize JSON deterministically for artifact hashing and audit diffs."""

    return json.dumps(
        _jsonable(value),
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")


def sha256_bytes(value: bytes) -> str:
    """Return the SHA-256 hex digest for bytes."""

    return hashlib.sha256(value).hexdigest()


def sha256_file(path: str | Path, *, chunk_size: int = 1024 * 1024) -> str:
    """Return the SHA-256 hex digest for a local file (transient read errors on the network volume are retried)."""

    digest = hashlib.sha256()
    for chunk in iter_file_chunks(path, chunk_size=chunk_size):
        digest.update(chunk)
    return digest.hexdigest()


# ------------------------------------------------------------------------------------------------------------------
# Robust reads on the network volume. /workspace is geesefs (FUSE over S3): under load a read can fail transiently
# with ENOMEM / EIO, and a memory-mapped file can raise SIGBUS (which kills the process -- not catchable). So files on
# it are never mmapped for long: they are read fully into memory with plain read() calls, chunk by chunk, retrying a
# failed chunk a few times with backoff (KVT_READ_RETRIES, default 5; 1, 2, 4, 8, 16 s). Same bytes as any other read.
# ------------------------------------------------------------------------------------------------------------------
def _transient(e: OSError) -> bool:
    import errno

    return e.errno in {errno.ENOMEM, errno.EIO, errno.EAGAIN, errno.EINTR, errno.EBUSY, errno.ETIMEDOUT,
                       getattr(errno, "ESTALE", -1), getattr(errno, "ECONNRESET", -1)}


def _retries() -> int:
    return int(os.environ.get("KVT_READ_RETRIES", "5"))


def _backoff(attempt: int, path: Any, e: OSError) -> None:
    import time

    delay = float(os.environ.get("KVT_READ_BACKOFF_S", "1")) * 2 ** (attempt - 1)
    print(f"[warn] read of {path} failed ({e!r}); retry {attempt}/{_retries()} in {delay:g}s", flush=True)
    time.sleep(delay)


def iter_file_chunks(path: str | Path, *, chunk_size: int = 64 * 1024 * 1024):
    """Yield the file's bytes in order, chunk by chunk; a chunk whose read fails transiently is re-read (file reopened,
    same offset) up to KVT_READ_RETRIES times."""

    offset, attempt = 0, 0
    while True:
        try:
            with open(path, "rb", buffering=0) as handle:
                handle.seek(offset)
                while True:
                    chunk = handle.read(chunk_size)
                    if not chunk:
                        return
                    offset += len(chunk)
                    attempt = 0
                    yield chunk
        except OSError as e:
            if not _transient(e) or attempt >= _retries():
                raise
            attempt += 1
            _backoff(attempt, path, e)


def read_bytes_robust(path: str | Path, *, chunk_size: int = 64 * 1024 * 1024) -> bytearray:
    """The whole file in one writable bytearray (read(), never mmap), with per-chunk transient-error retries."""

    size = os.stat(path).st_size
    buf = bytearray(size)
    view = memoryview(buf)
    offset, attempt = 0, 0
    while offset < size:
        try:
            with open(path, "rb", buffering=0) as handle:
                handle.seek(offset)
                while offset < size:
                    n = handle.readinto(view[offset:offset + chunk_size])
                    if not n:
                        raise OSError(5, f"short read at {offset}/{size} bytes", str(path))  # EIO: file truncated?
                    offset += n
                    attempt = 0
        except OSError as e:
            if not _transient(e) or attempt >= _retries():
                raise
            attempt += 1
            _backoff(attempt, path, e)
    view.release()
    return buf


def read_text_robust(path: str | Path, encoding: str = "utf-8") -> str:
    """``Path.read_text`` with transient-error retries (no mmap)."""

    return bytes(read_bytes_robust(path)).decode(encoding)


_ST_DTYPES = {"F64": "float64", "F32": "float32", "F16": "float16", "BF16": "bfloat16", "I64": "int64",
              "I32": "int32", "I16": "int16", "I8": "int8", "U8": "uint8", "BOOL": "bool",
              "F8_E4M3": "float8_e4m3fn", "F8_E5M2": "float8_e5m2"}


def load_safetensors_robust(path: str | Path, *, device: Any = "cpu") -> tuple[dict[str, Any], dict[str, str]]:
    """(tensors, metadata) of a safetensors file, read fully into host memory with :func:`read_bytes_robust` (no
    mmap of the file: geesefs SIGBUS) and parsed here (safetensors format: u64 header length, JSON header, raw
    little-endian data). Bit-identical tensors to ``safetensors.torch.load_file(path, device=device)``. On CPU the
    tensors are views of one private writable buffer; otherwise they are copied to ``device``."""

    import sys

    if sys.byteorder != "little":  # pragma: no cover - x86/arm hosts only
        from safetensors.torch import load_file

        return load_file(str(path), device=str(device)), {}
    return parse_safetensors(read_bytes_robust(path), device=device, name=str(path))


def parse_safetensors(buf: bytearray, *, device: Any = "cpu", name: str = "<buffer>") -> tuple[dict[str, Any],
                                                                                             dict[str, str]]:
    """(tensors, metadata) of an in-memory safetensors file (see :func:`load_safetensors_robust`)."""
    import torch

    path = name
    if len(buf) < 8:
        raise ValueError(f"{path}: not a safetensors file ({len(buf)} bytes)")
    n = int.from_bytes(buf[:8], "little")
    header = json.loads(bytes(buf[8:8 + n]).decode("utf-8"))
    metadata = dict(header.pop("__metadata__", None) or {})
    start = 8 + n
    tensors: dict[str, Any] = {}
    for key, info in header.items():
        dtype = getattr(torch, _ST_DTYPES[info["dtype"]])
        shape = [int(s) for s in info["shape"]]
        lo, hi = (int(x) for x in info["data_offsets"])
        if start + hi > len(buf):
            raise ValueError(f"{path}: tensor {key} past the end of the file (torn write?)")
        if hi == lo:
            t = torch.empty(shape, dtype=dtype)
        else:
            item = torch.empty((), dtype=dtype).element_size()
            t = torch.frombuffer(buf, dtype=dtype, count=(hi - lo) // item, offset=start + lo).reshape(shape)
        tensors[key] = t if torch.device(device).type == "cpu" else t.to(device)
    return tensors, metadata


def cached_sha256(path: str | Path) -> str:
    """sha256 of a (large, immutable-once-written) file, memoised by (absolute path, size, mtime_ns) in a small local
    JSON ($KVT_SHA_CACHE, default ~/.cache/kvt/sha256.json). A changed file (size or mtime) is re-hashed, so the
    integrity check is kept; only the repeated multi-GB reads over network storage (every store lookup) go away."""
    import os

    p = Path(path).resolve()
    st = p.stat()
    key = f"{p}|{st.st_size}|{st.st_mtime_ns}"
    memo_path = Path(os.environ.get("KVT_SHA_CACHE", str(Path.home() / ".cache" / "kvt" / "sha256.json")))
    try:
        memo = json.loads(memo_path.read_text()) if memo_path.exists() else {}
    except (OSError, json.JSONDecodeError):
        memo = {}
    if key in memo:
        return memo[key]
    digest = sha256_file(p)
    try:  # best effort: a lost race only costs a re-hash later
        memo[key] = digest
        memo_path.parent.mkdir(parents=True, exist_ok=True)
        write_json_atomic(memo_path, memo)
    except OSError:
        pass
    return digest


class shared_write_lock:
    """Optional cross-process lock for read-modify-write of shared JSON files (eval caches, mapper
    manifests). Active only when env KVT_SHARED_LOCK names a file on a LOCAL filesystem (fcntl locks are
    unreliable on NFS/geesefs); several queue workers on one machine then serialise their merges.
    Unset (default) = no-op, i.e. the previous single-runner behaviour."""

    def __init__(self, key: Any = None) -> None:
        # KVT_LOCK_PER_FILE=1: one lock per target file (``key``) instead of one global lock, so writers of
        # different caches/manifests never wait on each other (opt-in: every process sharing a file must agree)
        self._key = key

    def __enter__(self) -> "shared_write_lock":
        import os

        self._fh = None
        lock = os.environ.get("KVT_SHARED_LOCK")
        if lock and self._key is not None and os.environ.get("KVT_LOCK_PER_FILE"):
            import hashlib

            lock = f"{lock}.{hashlib.sha1(str(self._key).encode()).hexdigest()[:16]}"
        if lock:
            import fcntl

            self._fh = open(lock, "a")
            fcntl.flock(self._fh, fcntl.LOCK_EX)
        return self

    def __exit__(self, *exc: Any) -> None:
        if self._fh is not None:
            import fcntl

            fcntl.flock(self._fh, fcntl.LOCK_UN)
            self._fh.close()


def write_json_atomic(path: str | Path, payload: Any) -> Path:
    """Atomically write deterministic JSON to ``path``."""

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    data = stable_json_bytes(payload) + b"\n"
    temporary_path: Path | None = None
    with tempfile.NamedTemporaryFile(
        mode="wb",
        delete=False,
        dir=destination.parent,
        prefix=f".{destination.name}.",
        suffix=".tmp",
    ) as handle:
        temporary_path = Path(handle.name)
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary_path, destination)
    temporary_path = None
    _fsync_directory(destination.parent)
    return destination


def write_artifact_json(
    path: str | Path,
    payload: Any,
    *,
    checksum_manifest_path: str | Path | None = None,
) -> Path:
    """Write an artifact JSON file and optionally a manifest covering it."""

    destination = write_json_atomic(path, payload)
    write_sha256_sidecar(destination)
    if checksum_manifest_path is not None:
        write_checksum_manifest(
            base_dir=destination.parent,
            paths=(destination,),
            manifest_path=checksum_manifest_path,
        )
    return destination


def build_checksum_manifest(
    *,
    base_dir: str | Path,
    paths: Sequence[str | Path] | None = None,
) -> ChecksumManifest:
    """Build a deterministic SHA-256 manifest for local artifact files."""

    base = Path(base_dir)
    selected_paths = _manifest_paths(base, paths)
    entries = tuple(
        ChecksumEntry(
            path=_relative_manifest_path(base, path),
            sha256=sha256_file(path),
            size_bytes=path.stat().st_size,
        )
        for path in selected_paths
    )
    return ChecksumManifest(algorithm="sha256", entries=entries)


def write_checksum_manifest(
    *,
    base_dir: str | Path,
    paths: Sequence[str | Path] | None = None,
    manifest_path: str | Path,
) -> Path:
    """Write a checksum manifest as atomic JSON."""

    manifest = build_checksum_manifest(base_dir=base_dir, paths=paths)
    return write_json_atomic(manifest_path, manifest.to_dict())


def verify_checksum_manifest(
    manifest_path: str | Path,
    *,
    base_dir: str | Path | None = None,
) -> ChecksumManifest:
    """Verify every size and SHA-256 in a manifest, rejecting path traversal."""

    manifest_file = Path(manifest_path)
    payload = json.loads(manifest_file.read_text())
    if payload.get("algorithm") != "sha256":
        raise ValueError("checksum manifest algorithm must be sha256")
    root = Path(base_dir) if base_dir is not None else manifest_file.parent
    root = root.resolve()
    entries: list[ChecksumEntry] = []
    for raw in payload.get("entries", []):
        relative = Path(str(raw["path"]))
        candidate = (root / relative).resolve()
        try:
            candidate.relative_to(root)
        except ValueError as error:
            raise ValueError(f"manifest path escapes base directory: {relative}") from error
        if not candidate.is_file():
            raise FileNotFoundError(candidate)
        expected_size = int(raw["size_bytes"])
        actual_size = candidate.stat().st_size
        if actual_size != expected_size:
            raise ValueError(
                f"artifact size mismatch for {relative}: expected {expected_size}, got {actual_size}"
            )
        expected_digest = str(raw["sha256"])
        actual_digest = sha256_file(candidate)
        if actual_digest != expected_digest:
            raise ValueError(f"artifact checksum mismatch for {relative}")
        entries.append(ChecksumEntry(relative.as_posix(), actual_digest, actual_size))
    if not entries:
        raise ValueError("checksum manifest requires at least one entry")
    return ChecksumManifest(algorithm="sha256", entries=tuple(entries))


def write_sha256_sidecar(path: str | Path) -> Path:
    """Write a standard ``.sha256`` sidecar for one artifact file."""

    artifact_path = Path(path)
    sidecar = artifact_path.with_name(f"{artifact_path.name}.sha256")
    payload = f"{sha256_file(artifact_path)}  {artifact_path.name}\n".encode()
    temporary_path: Path | None = None
    with tempfile.NamedTemporaryFile(
        mode="wb",
        delete=False,
        dir=artifact_path.parent,
        prefix=f".{sidecar.name}.",
        suffix=".tmp",
    ) as handle:
        temporary_path = Path(handle.name)
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary_path, sidecar)
    temporary_path = None
    _fsync_directory(artifact_path.parent)
    return sidecar


def _manifest_paths(base: Path, paths: Sequence[str | Path] | None) -> tuple[Path, ...]:
    if paths is None:
        selected = tuple(sorted(path for path in base.rglob("*") if path.is_file()))
    else:
        selected = tuple(Path(path) for path in paths)
    if not selected:
        raise ValueError("checksum manifest requires at least one file")
    for path in selected:
        if not path.is_file():
            raise FileNotFoundError(path)
    return selected


def _relative_manifest_path(base: Path, path: Path) -> str:
    try:
        return path.resolve().relative_to(base.resolve()).as_posix()
    except ValueError:
        return path.name


def _fsync_directory(path: Path) -> None:
    if not hasattr(os, "O_DIRECTORY"):
        return
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _jsonable(value: Any) -> Any:
    to_dict = getattr(value, "to_dict", None)
    if callable(to_dict):
        return _jsonable(to_dict())
    if isinstance(value, Mapping):
        mapping = cast(Mapping[object, object], value)
        return {
            str(key): _jsonable(item)
            for key, item in sorted(mapping.items(), key=lambda pair: str(pair[0]))
        }
    if isinstance(value, Sequence) and not isinstance(value, str | bytes | bytearray):
        sequence = cast(Sequence[object], value)
        return [_jsonable(item) for item in sequence]
    if isinstance(value, Path):
        return str(value)
    return value
