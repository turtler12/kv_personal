"""File primitives every writer and reader uses.

* **Atomic local writes.** A file is written to a sibling temporary name ``.<name>.<host>.<pid>.<token>.tmp``, fsynced,
  then moved over the final name with ``os.replace``, so a reader (or the push) never sees a half-written file. A
  killed writer leaves only its ``.tmp`` file behind, which push / restore must skip.
* **geesefs-robust reads.** ``/workspace`` is geesefs (FUSE over S3). Under load a read can fail transiently with
  ENOMEM / EIO, and a long-lived mmap can raise SIGBUS, which kills the process and cannot be caught. Files are
  therefore read with plain ``read()`` calls into one private buffer, chunk by chunk, and a chunk whose read fails
  transiently is re-read from the same offset (file reopened) with exponential backoff. Safetensors files are parsed
  from that buffer instead of being mmapped.
* **``.sha256`` sidecars.** ``<file>.sha256`` holds ``"<64-hex sha256>  <file name>\\n"`` (the ``sha256sum`` line
  format). It is written last, after the file it describes, so its presence means the file was complete.
"""

from __future__ import annotations

import contextlib
import errno
import hashlib
import json
import logging
import mmap
import os
import secrets
import socket
import sys
import time
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # torch is imported lazily: RowLog / JSON users (scoring, the runner) need no torch
    import torch
    from torch import Tensor

log = logging.getLogger(__name__)

CHUNK = 64 * 1024 * 1024
"""Bytes per ``read()`` call of the robust reader."""

_TRANSIENT = frozenset(
    e for e in (errno.ENOMEM, errno.EIO, errno.EAGAIN, errno.EINTR, errno.EBUSY, errno.ETIMEDOUT,
                getattr(errno, "ESTALE", None), getattr(errno, "ECONNRESET", None)) if e is not None)


def is_transient(e: OSError) -> bool:
    """True for the errno values geesefs returns transiently under load (worth a retry)."""
    return e.errno in _TRANSIENT


def _backoff(attempt: int, retries: int, backoff_s: float, path: Path, e: OSError) -> None:
    delay = backoff_s * 2 ** (attempt - 1)
    log.warning("read of %s failed (%r); retry %d/%d in %gs", path, e, attempt, retries, delay)
    time.sleep(delay)


# ---------------------------------------------------------------------------------------------------------------------
# robust reads
# ---------------------------------------------------------------------------------------------------------------------
def iter_chunks(path: Path, *, retries: int = 5, backoff_s: float = 1.0, chunk_size: int = CHUNK) -> Iterator[bytes]:
    """The file's bytes in order, chunk by chunk; a chunk whose read fails transiently is re-read (file reopened at the
    same offset) up to ``retries`` times, waiting ``backoff_s * 2**(attempt-1)`` seconds before each retry."""
    offset, attempt = 0, 0
    while True:
        try:
            with open(path, "rb", buffering=0) as fh:
                fh.seek(offset)
                while True:
                    chunk = fh.read(chunk_size)
                    if not chunk:
                        return
                    offset += len(chunk)
                    attempt = 0
                    yield chunk
        except OSError as e:
            if not is_transient(e) or attempt >= retries:
                raise
            attempt += 1
            _backoff(attempt, retries, backoff_s, Path(path), e)


def read_bytes(path: Path, *, retries: int = 5, backoff_s: float = 1.0, chunk_size: int = CHUNK) -> bytearray:
    """The whole file in one writable ``bytearray`` (``readinto``, never mmap), with per-chunk transient-error retries
    (see :func:`iter_chunks`). A file that ends before its stat size is a short read (EIO, retried)."""
    path = Path(path)
    size = os.stat(path).st_size
    buf = bytearray(size)
    view = memoryview(buf)
    offset, attempt = 0, 0
    try:
        while offset < size:
            try:
                with open(path, "rb", buffering=0) as fh:
                    fh.seek(offset)
                    while offset < size:
                        n = fh.readinto(view[offset:offset + chunk_size])
                        if not n:
                            raise OSError(errno.EIO, f"short read at {offset}/{size} bytes", str(path))
                        offset += n
                        attempt = 0
            except OSError as e:
                if not is_transient(e) or attempt >= retries:
                    raise
                attempt += 1
                _backoff(attempt, retries, backoff_s, path, e)
    finally:
        view.release()
    return buf


def on_fuse(path: Path) -> bool:
    """True when ``path`` lies on a FUSE mount (the geesefs durable volume) or the mount table is unreadable."""
    try:
        mounts = Path("/proc/self/mounts").read_text().splitlines()
    except OSError:
        return True
    real, best, kind = str(Path(path).resolve()), "", ""
    for line in mounts:
        parts = line.split()
        if len(parts) < 3:
            continue
        mnt = parts[1].replace("\\040", " ")
        if (real == mnt or real.startswith(mnt.rstrip("/") + "/")) and len(mnt) > len(best):
            best, kind = mnt, parts[2]
    return kind.startswith("fuse")


def map_bytes(path: Path) -> bytearray | mmap.mmap:
    """The file as a private copy-on-write mapping (``mmap.ACCESS_COPY``) when it is on local disk / tmpfs: processes
    mapping the same file (the ranks of a tensor-parallel fit) share ONE reclaimable page-cache copy and fault in only
    the pages they read, and a write never reaches the file. A file on a FUSE mount (geesefs: a long-lived mmap can
    SIGBUS under load, module doc) or an empty one is read whole with :func:`read_bytes`. Safe for files written by
    atomic rename (a replaced file keeps its old inode mapped); never map a file that is truncated in place."""
    path = Path(path)
    if on_fuse(path) or os.stat(path).st_size == 0:
        return read_bytes(path)
    with open(path, "rb") as fh:
        return mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_COPY)


def read_text(path: Path, *, retries: int = 5) -> str:
    return bytes(read_bytes(path, retries=retries)).decode("utf-8")


def read_json(path: Path, *, retries: int = 5) -> object:
    return json.loads(read_text(path, retries=retries))


# ---------------------------------------------------------------------------------------------------------------------
# atomic writes
# ---------------------------------------------------------------------------------------------------------------------
def tmp_path(path: Path) -> Path:
    """A fresh sibling temporary name: ``.<name>.<host>.<pid>.<token>.tmp`` (unique across hosts, processes, threads)."""
    path = Path(path)
    return path.with_name(f".{path.name}.{socket.gethostname()}.{os.getpid()}.{secrets.token_hex(4)}.tmp")


def _fsync_path(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def fsync_dir(path: Path) -> None:
    """fsync a directory so a rename inside it is durable. Filesystems that refuse it (FUSE) are ignored."""
    if not hasattr(os, "O_DIRECTORY"):
        return
    try:
        fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


@contextlib.contextmanager
def atomic_target(path: Path) -> Iterator[Path]:
    """Yield a temporary sibling path for a writer that needs a file name (``safetensors.save_file``, ``torch.save``).
    On a clean exit the temporary file is fsynced and moved over ``path``; on an exception it is removed and ``path``
    is untouched. A SIGKILL leaves the ``.tmp`` file and the old ``path``."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = tmp_path(path)
    try:
        yield tmp
        _fsync_path(tmp)
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(tmp)
        raise
    fsync_dir(path.parent)


def write_bytes_atomic(path: Path, data: bytes | bytearray | memoryview) -> None:
    with atomic_target(path) as tmp:
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
        try:
            view = memoryview(data)
            while view:
                view = view[os.write(fd, view):]
        finally:
            os.close(fd)


def write_text_atomic(path: Path, text: str) -> None:
    write_bytes_atomic(path, text.encode("utf-8"))


def dumps_json(obj: object, *, indent: int | None = 1, allow_nan: bool = False) -> str:
    """Deterministic JSON text (sorted keys, UTF-8 kept, trailing newline)."""
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, indent=indent, allow_nan=allow_nan) + "\n"


def write_json_atomic(path: Path, obj: object, *, indent: int | None = 1, allow_nan: bool = False) -> None:
    """Deterministic JSON (:func:`dumps_json`) written atomically. NaN / inf are refused unless ``allow_nan``."""
    write_text_atomic(path, dumps_json(obj, indent=indent, allow_nan=allow_nan))


# ---------------------------------------------------------------------------------------------------------------------
# safetensors
# ---------------------------------------------------------------------------------------------------------------------
_ST_DTYPES = {"F64": "float64", "F32": "float32", "F16": "float16", "BF16": "bfloat16", "I64": "int64",
              "I32": "int32", "I16": "int16", "I8": "int8", "U8": "uint8", "U16": "uint16", "U32": "uint32",
              "U64": "uint64", "BOOL": "bool", "F8_E4M3": "float8_e4m3fn", "F8_E5M2": "float8_e5m2",
              "F8_E8M0": "float8_e8m0fnu"}


def _savable(tensors: Mapping[str, Tensor]) -> dict[str, Tensor]:
    """Detached, contiguous CPU tensors; a tensor whose storage another entry already uses is cloned (safetensors
    refuses shared storage)."""
    out: dict[str, Tensor] = {}
    seen: set[int] = set()
    for name, t in tensors.items():
        t = t.detach().to("cpu").contiguous()
        ptr = t.untyped_storage().data_ptr()
        if ptr in seen and t.numel():
            t = t.clone()
            ptr = t.untyped_storage().data_ptr()
        seen.add(ptr)
        out[name] = t
    return out


def save_safetensors_atomic(path: Path, tensors: Mapping[str, Tensor], metadata: Mapping[str, str]) -> None:
    """Write ``tensors`` (moved to CPU, made contiguous) with string ``metadata`` atomically. safetensors' Rust writer
    goes through a ``tempfile`` sibling (``.tmpXXXXXX``, mode 0600; the push skips dot names) that it renames onto
    ``tmp``; the file is given the usual 0644 here, like every other atomic write."""
    from safetensors.torch import save_file

    meta = {str(k): str(v) for k, v in metadata.items()}
    with atomic_target(path) as tmp:
        save_file(_savable(tensors), str(tmp), metadata=meta or None)
        with contextlib.suppress(OSError):   # a filesystem without chmod (geesefs) keeps what it has
            os.chmod(tmp, 0o644)


def parse_safetensors(buf: bytearray, *, device: str | torch.device = "cpu",
                      name: str = "<buffer>") -> tuple[dict[str, Tensor], dict[str, str]]:
    """(tensors, metadata) of an in-memory safetensors file (u64 header length, JSON header, raw little-endian data).
    Bit-identical to ``safetensors.torch.load_file``. On CPU the tensors are views of ``buf``; otherwise copies on
    ``device``. A tensor that runs past the end of the buffer (torn write) raises ``ValueError``."""
    import torch

    if sys.byteorder != "little":  # pragma: no cover - x86 / arm hosts only
        raise RuntimeError("parse_safetensors supports little-endian hosts only")
    if len(buf) < 8:
        raise ValueError(f"{name}: not a safetensors file ({len(buf)} bytes)")
    n = int.from_bytes(buf[:8], "little")
    if 8 + n > len(buf):
        raise ValueError(f"{name}: header past the end of the file (torn write?)")
    header = json.loads(bytes(buf[8:8 + n]).decode("utf-8"))
    metadata = {str(k): str(v) for k, v in (header.pop("__metadata__", None) or {}).items()}
    start = 8 + n
    on_cpu = torch.device(device).type == "cpu"
    tensors: dict[str, Tensor] = {}
    for key, info in header.items():
        dtype = getattr(torch, _ST_DTYPES[info["dtype"]])
        shape = [int(s) for s in info["shape"]]
        lo, hi = (int(x) for x in info["data_offsets"])
        if start + hi > len(buf):
            raise ValueError(f"{name}: tensor {key} past the end of the file (torn write?)")
        if hi == lo:
            t = torch.empty(shape, dtype=dtype)
        else:
            item = torch.empty((), dtype=dtype).element_size()
            t = torch.frombuffer(buf, dtype=dtype, count=(hi - lo) // item, offset=start + lo).reshape(shape)
        tensors[key] = t if on_cpu else t.to(device)
    return tensors, metadata


def load_safetensors(path: Path, device: str | torch.device = "cpu", *,
                     retries: int = 5) -> tuple[dict[str, Tensor], dict[str, str]]:
    """(tensors, metadata) read fully into host memory with :func:`read_bytes` (no mmap: geesefs SIGBUS)."""
    return parse_safetensors(read_bytes(path, retries=retries), device=device, name=str(path))


# ---------------------------------------------------------------------------------------------------------------------
# sha256 and sidecars
# ---------------------------------------------------------------------------------------------------------------------
def sha256_bytes(data: bytes | bytearray | memoryview) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path, *, retries: int = 5) -> str:
    """64-hex sha256 of a file (robust chunked reads)."""
    h = hashlib.sha256()
    for chunk in iter_chunks(path, retries=retries, chunk_size=8 * 1024 * 1024):
        h.update(chunk)
    return h.hexdigest()


def sidecar_path(path: Path) -> Path:
    path = Path(path)
    return path.with_name(f"{path.name}.sha256")


def write_sidecar(path: Path, sha: str | None = None) -> str:
    """Write ``<path>.sha256`` atomically and return the sha. ``sha`` = the already-known sha256 of the file's bytes
    (e.g. hashed from the local snapshot the push copied), else the file is hashed. Call it LAST, after ``path`` is
    complete."""
    path = Path(path)
    if sha is None:
        sha = sha256_file(path)
    if len(sha) != 64 or any(c not in "0123456789abcdef" for c in sha):
        raise ValueError(f"not a sha256 hex digest: {sha!r}")
    write_text_atomic(sidecar_path(path), f"{sha}  {path.name}\n")
    return sha


def read_sidecar(path: Path) -> str | None:
    """The sha recorded in ``<path>.sha256``, or None if there is no (readable, well-formed) sidecar."""
    try:
        text = read_text(sidecar_path(path))
    except (FileNotFoundError, UnicodeDecodeError):
        return None
    parts = text.split()
    if not parts or len(parts[0]) != 64:
        return None
    return parts[0].lower()


def check_sidecar(path: Path) -> bool:
    """True iff ``path`` and its sidecar exist and the file's sha256 equals the recorded one."""
    want = read_sidecar(path)
    if want is None or not Path(path).exists():
        return False
    return sha256_file(path) == want
