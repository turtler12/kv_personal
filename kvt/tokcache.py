"""Persistent, content-keyed token-count cache for calibration document selection (CPU speed-up only).

Every ``kvt learn`` used to stream up to 160k FineWeb rows and fully tokenize every one of them (and, with
``-x``, rank + tokenize the 1.35 GB long-doc pool) just to learn WHICH
docs reach the eligibility length -- ~10 minutes of CPU per fit, identical across fits. This module stores,
per source, every candidate row's coordinates (row, id, content sha256), its Qwen3 token count and its
(stripped) text, so a selection only:

  1. recomputes the namespace-dependent selection keys (sha256 per row, < 1 s) and sorts them,
  2. keeps the docs whose cached count reaches the eligibility length, in the original order, and
  3. tokenizes ONLY the docs it returns, with the caller's own tokenizer, via ``data.tokenize_samples``
     (or reads their ids back from the per-doc id cache below, written by that same call).

So the returned token arrays come from exactly the code path as before; the cache only skips tokenizing
docs that would have been dropped. A returned doc whose fresh tokenization falls short of the
eligibility length (an inconsistent count) aborts the cached path and the caller runs the original one.

Keys (one file per source, ``<label>-<sha256[:20]>.kvtok``):
  - HF stream (FineWeb): dataset id/config/split/pinned revision/text_key/id_key + tokenizer digest +
    normalisation (``strip``, ``min_chars=1``, ``add_special_tokens=False``). The entry covers rows
    [0, rows_scanned) (whole stream if ``exhausted``); a larger request rebuilds it (reusing counts).
  (Local corpora -- domain / eval-matched pools -- are not routed here: domain pools carry their own stored
  Qwen3 counts, kvt/domain.py ``eligible_records``; eval-matched corpora are small.)
  - ``-x`` long-doc pool: pool name + row range + sidecar sha256 + FineWeb pin + tokenizer + normalisation.
Tokenizer digest = sha256 of the backend tokenizer's serialized JSON (vocab, merges, normaliser, added
tokens, ...) + class name; tokenizers without one are not cached (unless they define ``kvt_cache_id``).

Location: ``$KVT_TOKCACHE_DIR`` (default ``~/.cache/kvt-tokcache``; use LOCAL disk); ``KVT_TOKCACHE_DIR=off``
disables the cache. Writes are atomic (temp file + fsync + rename) and one builder per entry holds an
``fcntl`` lock while other workers wait for it. Building counts uses ``$KVT_TOKCACHE_PROCS`` (default
min(8, cpus)) worker subprocesses running the backend tokenizer (cross-checked against the caller's).

Per-doc token ids: the docs a selection returns are also stored (``<entry>.kvtok.ids/<content sha256>.u32``,
a prefix of the doc's full encoding at least as long as the eligibility length it was produced for), so a
repeated selection tokenizes nothing.

Warm (CPU only, a separate step before the GPU fits; never loads a model):
  python -m kvt.tokcache warm --calibration <preset> [<preset> ...]      # base selections
  python -m kvt.tokcache warm --learn "<kvt learn args>"                  # + HeteroFold/KVLingo draw (repeatable)
  python -m kvt.tokcache warm --jobs-file jobs.txt                         # every `kvt learn` in a queue file
Runs at nice 19, sequentially (one builder); counting uses $KVT_TOKCACHE_PROCS (default 8) subprocesses.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import mmap
import os
import struct
import subprocess
import sys
import time
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any, NamedTuple

from .data import DatasetExample, build_selection_key, content_sha256, tokenize_samples

VERSION = 1
MAGIC = b"KVTTOK1\n"
NORMALIZATION = "text.strip(); skip non-str and empty; encode(add_special_tokens=False)"
FINEWEB_MIN_ROWS = 160_000  # one FineWeb entry serves every primary scan window (all presets stay in [0, 160k))


def cache_dir() -> Path | None:
    raw = os.environ.get("KVT_TOKCACHE_DIR", "")
    if raw.lower() in ("off", "0", "none", "false"):
        return None
    return Path(raw) if raw else Path.home() / ".cache" / "kvt-tokcache"


def _log(msg: str) -> None:
    print(f"[tokcache] {msg}", file=sys.stderr, flush=True)


# ---- tokenizer identity ----

_TOKID: dict[int, tuple[Any, str | None]] = {}


def _backend_json(tokenizer: Any) -> str | None:
    backend = getattr(tokenizer, "backend_tokenizer", None)
    if backend is None or not hasattr(backend, "to_str"):
        return None
    return backend.to_str()


def tokenizer_id(tokenizer: Any) -> str | None:
    """Content digest of the tokenizer (None = not cacheable)."""
    hit = _TOKID.get(id(tokenizer))
    if hit is not None and hit[0] is tokenizer:
        return hit[1]
    explicit = getattr(tokenizer, "kvt_cache_id", None)
    if explicit:
        tid: str | None = f"explicit:{explicit}"
    else:
        blob = _backend_json(tokenizer)
        tid = None if blob is None else hashlib.sha256(
            f"{type(tokenizer).__module__}.{type(tokenizer).__qualname__}\0{blob}".encode()).hexdigest()
    _TOKID[id(tokenizer)] = (tokenizer, tid)
    return tid


# ---- token counting (parallel, backend tokenizer; cross-checked against the caller's tokenizer) ----

# Self-contained worker (no kvt / __main__ import, unlike multiprocessing spawn, which would re-run an
# unguarded calling script): backend tokenizer from a JSON file, texts as a JSON list on stdin.
_WORKER = """
import json, os, sys
os.environ["TOKENIZERS_PARALLELISM"] = "false"
from tokenizers import Tokenizer
tok = Tokenizer.from_file(sys.argv[1])
texts = json.loads(sys.stdin.buffer.read())
sys.stdout.write(json.dumps([len(tok.encode(t, add_special_tokens=False).ids) for t in texts]))
"""


def _encode_len(tokenizer: Any, text: str) -> int:
    from .data import _encode

    return len(_encode(tokenizer, text, add_special_tokens=False))


def count_tokens(texts: list[str], tokenizer: Any, *, procs: int | None = None) -> list[int]:
    """len(encode(text, add_special_tokens=False)) for every text, identical to ``data._encode``."""
    blob = _backend_json(tokenizer)
    procs = procs or int(os.environ.get("KVT_TOKCACHE_PROCS", 0) or min(8, os.cpu_count() or 1))
    if blob is None or procs <= 1 or len(texts) < 256:
        return [_encode_len(tokenizer, t) for t in texts]
    import tempfile
    from concurrent.futures import ThreadPoolExecutor

    # ~8 contiguous chunks per worker, balanced by characters
    per = sum(map(len, texts)) / (8 * procs) + 1
    bounds, size = [0], 0
    for i, t in enumerate(texts):
        size += len(t)
        if size >= per:
            bounds.append(i + 1)
            size = 0
    if bounds[-1] != len(texts):
        bounds.append(len(texts))
    env = dict(os.environ, TOKENIZERS_PARALLELISM="false", RAYON_NUM_THREADS="1", OMP_NUM_THREADS="1")
    with tempfile.TemporaryDirectory(prefix="kvt-tokcount-") as tmp:
        tok_file = Path(tmp) / "tokenizer.json"
        tok_file.write_text(blob, encoding="utf-8")

        def run(lo_hi: tuple[int, int]) -> list[int]:
            lo, hi = lo_hi
            res = subprocess.run([sys.executable, "-I", "-c", _WORKER, str(tok_file)], env=env, check=True,
                                 input=json.dumps(texts[lo:hi]).encode(), stdout=subprocess.PIPE)
            out = json.loads(res.stdout)
            if len(out) != hi - lo:
                raise RuntimeError("token-count worker returned a wrong number of counts")
            return out

        with ThreadPoolExecutor(procs) as ex:
            counts = [n for part in ex.map(run, zip(bounds, bounds[1:])) for n in part]
    # cross-check the backend against the caller's tokenizer (first, longest and a spread of docs)
    probe = set(range(min(64, len(texts))))
    probe |= set(sorted(range(len(texts)), key=lambda i: -len(texts[i]))[:16])
    probe |= set(range(0, len(texts), max(1, len(texts) // 64)))
    bad = [i for i in sorted(probe) if _encode_len(tokenizer, texts[i]) != counts[i]]
    if bad:
        raise RuntimeError(f"backend tokenizer counts disagree with the caller's tokenizer on rows {bad[:5]}")
    return counts


# ---- entry file: MAGIC | u64 header length | JSON header | texts blob ----

class Entry:
    def __init__(self, path: Path):
        self.path = path
        with path.open("rb") as f:
            if f.read(len(MAGIC)) != MAGIC:
                raise ValueError(f"{path}: not a tokcache file")
            (n,) = struct.unpack("<Q", f.read(8))
            self.meta = json.loads(f.read(n))
            self.base = len(MAGIC) + 8 + n
            self._mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        cols = self.meta.pop("columns")
        self.row, self.ids, self.digest, self.ntok, self.off, self.nbytes = (
            cols["row"], cols["id"], cols["digest"], cols["ntok"], cols["off"], cols["nbytes"])
        self._orders: dict[tuple[Any, ...], tuple[list[int], list[str]]] = {}

    def text(self, i: int) -> str:
        start = self.base + self.off[i]
        return self._mm[start:start + self.nbytes[i]].decode("utf-8")

    def ordered(self, namespace: str, dataset_name: str, split: str,
                max_rows: int | None) -> tuple[list[int], list[str]]:
        """(indices, selection keys) of rows < max_rows sorted by selection key (the original order)."""
        k = (namespace, dataset_name, split, max_rows)
        if k not in self._orders:
            keys = [build_selection_key(namespace=namespace, dataset_name=dataset_name, split=split,
                                        row_index=r, example_id=e, content_hash=d)
                    for r, e, d in zip(self.row, self.ids, self.digest)]
            idx = [i for i in range(len(keys)) if max_rows is None or self.row[i] < max_rows]
            idx.sort(key=keys.__getitem__)
            self._orders[k] = (idx, keys)
        return self._orders[k]


def _write_entry(path: Path, meta: dict[str, Any], rows: list[tuple[int, str, str, int]],
                 texts: list[str]) -> None:
    blobs = [t.encode("utf-8") for t in texts]
    offs, pos = [], 0
    for b in blobs:
        offs.append(pos)
        pos += len(b)
    header = dict(meta)
    header["columns"] = {"row": [r[0] for r in rows], "id": [r[1] for r in rows], "digest": [r[2] for r in rows],
                         "ntok": [r[3] for r in rows], "off": offs, "nbytes": [len(b) for b in blobs]}
    head = json.dumps(header, separators=(",", ":")).encode()
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with tmp.open("wb") as f:
            f.write(MAGIC + struct.pack("<Q", len(head)) + head)
            for b in blobs:
                f.write(b)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


@contextlib.contextmanager
def _locked(path: Path):
    import fcntl

    lock = path.with_name(path.name + ".lock")
    with lock.open("a") as fh:
        t0 = time.time()
        try:
            fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            _log(f"waiting for another worker building {path.name} ...")
            fcntl.flock(fh, fcntl.LOCK_EX)
            _log(f"lock acquired after {time.time() - t0:.0f}s")
        try:
            yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


_LOADED: dict[Path, tuple[float, int, Entry]] = {}


def _open(path: Path) -> Entry | None:
    try:
        st = path.stat()
    except FileNotFoundError:
        return None
    hit = _LOADED.get(path)
    if hit and hit[:2] == (st.st_mtime, st.st_size):
        return hit[2]
    entry = Entry(path)
    if len(_LOADED) >= 4:
        _LOADED.pop(next(iter(_LOADED)))
    _LOADED[path] = (st.st_mtime, st.st_size, entry)
    return entry


def _entry_path(label: str, payload: dict[str, Any]) -> Path | None:
    root = cache_dir()
    if root is None:
        return None
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:20]
    safe = "".join(c if c.isalnum() or c in "-." else "_" for c in label)[:60]
    return root / f"{safe}-{digest}.kvtok"


def _get(path: Path, covers: Callable[[Entry], bool], build: Callable[[Entry | None], None]) -> Entry:
    entry = _open(path)
    if entry is not None and covers(entry):
        return entry
    path.parent.mkdir(parents=True, exist_ok=True)
    with _locked(path):
        entry = _open(path)  # another worker may have built it while we waited
        if entry is not None and covers(entry):
            return entry
        build(entry)
    entry = _open(path)
    if entry is None or not covers(entry):
        raise RuntimeError(f"{path}: entry missing or incomplete after build")
    return entry


# ---- sources ----

def _dataset_payload(dataset: Any, tid: str) -> dict[str, Any]:
    return {"v": VERSION, "kind": "dataset", "dataset_id": dataset.dataset_id, "name": dataset.name,
            "split": dataset.split, "revision": dataset.revision, "text_key": dataset.text_key,
            "id_key": dataset.id_key, "tokenizer": tid, "normalization": NORMALIZATION}


def dataset_entry(dataset: Any, tokenizer: Any, *, max_rows: int,
                  dataset_loader: Callable[..., Iterable[Any]] | None = None) -> Entry | None:
    """Entry covering rows [0, max_rows) of ``dataset`` (built under the lock on a miss)."""
    from .registry import FINEWEB

    tid = tokenizer_id(tokenizer)
    path = None if tid is None else _entry_path(f"{dataset.dataset_id}-{dataset.name}", _dataset_payload(dataset, tid))
    if path is None:
        return None
    target = max(max_rows, FINEWEB_MIN_ROWS) if dataset == FINEWEB else max_rows

    def covers(e: Entry) -> bool:
        return e.meta["exhausted"] or e.meta["rows_scanned"] >= max_rows

    def build(old: Entry | None) -> None:
        t0 = time.time()
        if dataset_loader is None:
            from datasets import load_dataset

            loader: Callable[..., Iterable[Any]] = load_dataset
        else:
            loader = dataset_loader
        stream = loader(dataset.dataset_id, name=dataset.name, split=dataset.split, streaming=True,
                        revision=dataset.revision)
        rows: list[tuple[int, str, str]] = []
        texts: list[str] = []
        scanned, exhausted = 0, True
        for row_index, record in enumerate(stream):  # same per-row logic as data.select_deterministic_samples
            if row_index >= target:
                exhausted = False
                break
            scanned = row_index + 1
            raw = record.get(dataset.text_key)
            if not isinstance(raw, str):
                continue
            text = raw.strip()
            if len(text) < 1:
                continue
            raw_id = record.get(dataset.id_key) if dataset.id_key else None
            rows.append((row_index, str(raw_id if raw_id is not None else row_index), content_sha256(text)))
            texts.append(text)
        t1 = time.time()
        known = {} if old is None else dict(zip(old.digest, old.ntok))
        todo = [i for i, r in enumerate(rows) if r[2] not in known]
        fresh = dict(zip(todo, count_tokens([texts[i] for i in todo], tokenizer)))
        full = [(r, e, d, known[d] if d in known else fresh[i]) for i, (r, e, d) in enumerate(rows)]
        meta = _dataset_payload(dataset, tid) | {"rows_scanned": scanned, "exhausted": exhausted,
                                                 "built": time.strftime("%Y-%m-%dT%H:%M:%S"),
                                                 "seconds": {"read": round(t1 - t0, 1),
                                                             "count": round(time.time() - t1, 1)}}
        _write_entry(path, meta, full, texts)
        _log(f"built {path.name}: {len(rows)} docs of rows [0, {scanned}) "
             f"(read {t1 - t0:.0f}s, counted {len(todo)} docs in {time.time() - t1:.0f}s)")

    return _get(path, covers, build)


def _pool_payload(name: str, info: dict[str, Any], dataset: Any, tid: str) -> dict[str, Any]:
    return {"v": VERSION, "kind": "fineweb_long", "pool": name, "rows": info["rows"], "sha256": info["sha256"],
            "docs": info["docs"], "min_chars": info["min_chars"], "dataset_id": dataset.dataset_id,
            "name": dataset.name, "split": dataset.split, "revision": dataset.revision, "tokenizer": tid,
            "normalization": NORMALIZATION}


def pool_entry(name: str, dataset: Any, tokenizer: Any, info: dict[str, Any]) -> Entry | None:
    """Entry of a ``kvt/fineweb_long.py`` pool (``info`` = its validated sidecar)."""
    from . import fineweb_long

    tid = tokenizer_id(tokenizer)
    path = None if tid is None else _entry_path(f"fineweb-long-{name}", _pool_payload(name, info, dataset, tid))
    if path is None:
        return None

    def build(_old: Entry | None) -> None:
        t0 = time.time()
        rows: list[tuple[int, str, str]] = []
        texts: list[str] = []
        with fineweb_long.pool_path(name).open("rb") as f:  # same line reader + fields as fineweb_long.examples
            for line in iter(f.readline, b""):
                rec = json.loads(line)
                text = rec["text"].strip()
                rows.append((rec["row"], str(rec["id"] if rec.get("id") is not None else rec["row"]),
                             content_sha256(text)))
                texts.append(text)
        if len(rows) != info["docs"]:
            raise ValueError(f"extra pool {name}: {len(rows)} docs on disk, sidecar says {info['docs']}")
        t1 = time.time()
        counts = count_tokens(texts, tokenizer)
        meta = _pool_payload(name, info, dataset, tid) | {"rows_scanned": len(rows), "exhausted": True,
                                                          "built": time.strftime("%Y-%m-%dT%H:%M:%S"),
                                                          "seconds": {"read": round(t1 - t0, 1),
                                                                      "count": round(time.time() - t1, 1)}}
        _write_entry(path, meta, [(*r, n) for r, n in zip(rows, counts)], texts)
        _log(f"built {path.name}: {len(rows)} pool docs (read {t1 - t0:.0f}s, counted in {time.time() - t1:.0f}s)")

    return _get(path, lambda e: True, build)


# ---- cached selection (used by kvt/calibration.py; None = cache unavailable -> original path) ----

class Candidate(NamedTuple):
    row_index: int
    example_id: str
    content_hash: str
    selection_key: str


class _Inconsistent(RuntimeError):
    pass


def _ids_path(entry: Entry, digest: str) -> Path:
    # per-doc token ids (a prefix of the full encoding, >= the eligibility length it was produced for); the
    # entry path already carries the tokenizer digest, the file name the doc's content sha256
    return entry.path.with_name(entry.path.name + ".ids") / f"{digest}.u32"


def _read_ids(entry: Entry, digest: str, elig: int) -> tuple[int, ...] | None:
    from array import array

    try:
        raw = _ids_path(entry, digest).read_bytes()
    except OSError:
        return None
    ids = array("I")
    if len(raw) % ids.itemsize or len(raw) // ids.itemsize < elig:
        return None
    ids.frombytes(raw)
    return tuple(ids[:elig])


def _write_ids(entry: Entry, digest: str, ids: tuple[int, ...]) -> None:
    from array import array

    path = _ids_path(entry, digest)
    try:
        path.parent.mkdir(exist_ok=True)
        tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        tmp.write_bytes(array("I", ids).tobytes())
        os.replace(tmp, path)  # idempotent content: concurrent writers race harmlessly
    except OSError:
        pass


def _tokenize(entry: Entry, idx: list[int], keys: list[str], tokenizer: Any, *, dataset_name: str, split: str,
              elig: int) -> tuple[Any, ...]:
    """TokenizedSamples of rows ``idx`` at ``elig`` -- from the per-doc id cache, else via
    ``data.tokenize_samples`` with the caller's tokenizer (exactly the original computation)."""
    from .data import TokenizedSample, token_sha256

    out: list[Any] = [None] * len(idx)
    examples, slots = [], []
    for j, i in enumerate(idx):
        ids = _read_ids(entry, entry.digest[i], elig)
        if ids is not None:
            out[j] = TokenizedSample(
                exact_id=f"{dataset_name}:{split}:{entry.row[i]}:{entry.ids[i]}:{entry.digest[i]}",
                content_hash=entry.digest[i], token_hash=token_sha256(ids), token_ids=ids, sequence_length=len(ids))
            continue
        slots.append(j)
        examples.append(DatasetExample(dataset_name=dataset_name, split=split, row_index=entry.row[i],
                                       example_id=entry.ids[i], content_hash=entry.digest[i],
                                       selection_key=keys[i], text=entry.text(i)))
    if not examples:
        return tuple(out)
    # one tokenizer per entry at a time: a concurrent worker needing the same docs waits, then reads them
    with _locked(entry.path.with_name(entry.path.name + ".ids")):
        todo = []
        for j, ex in zip(slots, examples):
            ids = _read_ids(entry, ex.content_hash, elig)
            if ids is None:
                todo.append((j, ex))
            else:
                out[j] = TokenizedSample(exact_id=ex.exact_id, content_hash=ex.content_hash,
                                         token_hash=token_sha256(ids), token_ids=ids, sequence_length=len(ids))
        fresh = tokenize_samples([ex for _, ex in todo], tokenizer, sequence_length=elig, add_special_tokens=False,
                                 require_exact_length=True, allow_empty=True) if todo else ()
        if len(fresh) != len(todo):
            raise _Inconsistent(f"{entry.path.name}: cached token counts disagree with the tokenizer")
        for (j, _), sample in zip(todo, fresh):
            out[j] = sample
            _write_ids(entry, sample.content_hash, sample.token_ids)
    return tuple(out)


def _guard(fn: Callable[[], Any]) -> Any:
    """Run a cached selection; infrastructure failures -> None (caller falls back to the original path)."""
    try:
        return fn()
    except (_Inconsistent, OSError, RuntimeError, KeyError, struct.error, json.JSONDecodeError,
            subprocess.SubprocessError) as exc:
        _log(f"disabled for this call ({type(exc).__name__}: {exc}); using the uncached path")
        return None


def select_primary(dataset: Any, tokenizer: Any, *, count: int, max_rows: int, namespace: str, dedupe: bool,
                   elig: int, limit: int, allow_empty: bool,
                   dataset_loader: Callable[..., Iterable[Any]] | None = None) -> tuple[Any, Any] | None:
    """Cached equivalent of calibration.select_calibration_tokens' ``primary(count)``: returns
    (candidates in selection order -- after dedupe, tokenized docs reaching ``elig``), where the tokenized
    list holds the first ``min(limit, all eligible)`` eligible docs (callers only use ``[:limit]`` and
    compare its length with ``limit``)."""
    if count <= 0:
        raise ValueError("count must be positive")
    if max_rows < count:
        raise ValueError("max_rows must be at least count")
    if tokenizer_id(tokenizer) is None or cache_dir() is None:
        return None
    entry = _guard(lambda: dataset_entry(dataset, tokenizer, max_rows=max_rows, dataset_loader=dataset_loader))
    if entry is None:
        return None
    dataset_name = dataset.dataset_id if dataset.name is None else f"{dataset.dataset_id}/{dataset.name}"
    order, keys = entry.ordered(namespace, dataset_name, dataset.split, max_rows)
    if len(order) < count:
        raise ValueError(f"requested {count} samples but only found {len(order)} eligible rows")
    chosen = order[:count]
    if dedupe:
        seen: set[str] = set()
        chosen = [i for i in chosen if not (entry.digest[i] in seen or seen.add(entry.digest[i]))]
    eligible = [i for i in chosen if entry.ntok[i] >= elig][:limit]
    tokenized = _guard(lambda: _tokenize(entry, eligible, keys, tokenizer, dataset_name=dataset_name,
                                         split=dataset.split, elig=elig))
    if tokenized is None:
        return None
    if not tokenized and not allow_empty:
        raise ValueError("no samples remained after tokenization")
    cands = [Candidate(entry.row[i], entry.ids[i], entry.digest[i], keys[i]) for i in chosen]
    return cands, tokenized


def select_pool(name: str, dataset: Any, tokenizer: Any, *, namespace: str, elig: int, need: int,
                exclude: set[str], dedupe: bool) -> tuple[Any, ...] | None:
    """Cached equivalent of calibration._extra_tier (first ``need`` eligible, non-excluded pool docs)."""
    from . import fineweb_long

    if tokenizer_id(tokenizer) is None or cache_dir() is None:
        return None
    info = fineweb_long.load(name, dataset)
    if elig < info["complete_for_tokens"]:
        raise ValueError(f"extra pool {name} only holds docs >= {info['min_chars']} chars, complete for "
                         f">= {info['complete_for_tokens']} tokens; eligibility length {elig} is shorter")
    entry = _guard(lambda: pool_entry(name, dataset, tokenizer, info))
    if entry is None:
        return None
    dataset_name = dataset.dataset_id if dataset.name is None else f"{dataset.dataset_id}/{dataset.name}"
    order, keys = entry.ordered(namespace, dataset_name, dataset.split, None)
    seen = set(exclude)
    take: list[int] = []
    for i in order:
        if len(take) >= need:
            break
        d = entry.digest[i]
        if d in seen:
            continue
        if dedupe:
            seen.add(d)
        if entry.ntok[i] >= elig:
            take.append(i)
    return _guard(lambda: _tokenize(entry, take, keys, tokenizer, dataset_name=dataset_name,
                                    split=dataset.split, elig=elig))


# ---- CLI: pre-warm (CPU only, a separate step before the GPU fits) ----

def _learn_args(cmd: str) -> list[str] | None:
    """The `kvt learn` arguments of a shell command line (None if it runs no `kvt learn`)."""
    import shlex

    words = shlex.split(cmd)
    for i in range(len(words) - 1):
        if words[i] == "kvt" and words[i + 1] == "learn":
            rest = words[i + 1:]
            for j, w in enumerate(rest):
                if w in ("&&", "||", ";", "|"):
                    return rest[:j]
            return rest
    return None


_TOKENIZERS: dict[str, Any] = {}


def _tokenizer_for(model: str) -> Any:
    if model not in _TOKENIZERS:
        from transformers import AutoTokenizer

        from .registry import resolve

        pin = resolve(model)  # same loader as registry.load_model's tokenizer (AutoTokenizer, pinned revision)
        _TOKENIZERS[model] = AutoTokenizer.from_pretrained(pin.model_id, revision=pin.revision,
                                                           trust_remote_code=False)
    return _TOKENIZERS[model]


def warm_learn(argv: list[str]) -> None:
    """Fill the cache for one `kvt learn` command (``argv`` starts with "learn"): its base selection and, for HeteroFold attention
    calibration / KVLingo distillation, the learned stage's ``disjoint_docs`` draw (same arguments)."""
    from .calibration import CALIBRATIONS, disjoint_docs, select_calibration_tokens
    from .cli import build_parser, learn_stage_configs

    args = build_parser().parse_args(argv)
    rc = None
    if getattr(args, "run_config", None):  # typed config: its spec + stage configs, exactly as `kvt learn` uses them
        import json as _json

        from .runconfig import RunConfig

        rc = RunConfig.from_dict(_json.loads(open(args.run_config).read()))
        args.map_method, args.calibrate = rc.method, rc.calibrate
        spec = rc.calibration_spec()
    else:
        spec = CALIBRATIONS[args.calibration]
    tok = _tokenizer_for(args.prefill)
    t0 = time.time()
    tr, sel = select_calibration_tokens(spec, tok)
    msg = f"{args.calibration or args.run_config}: base {len(tr)}+{len(sel)} docs"
    traces = rc is not None and rc.learned is not None and getattr(rc.learned, "data", "corpus") == "traces"
    if traces:  # task stage 2 on traces (kvt/task_stage2.py): no corpus draw to warm
        msg += ", learned stage on traces (nothing to warm)"
    if not args.stream and args.calibrate and args.map_method in ("heterofold", "ridge_distill") and not traces:
        attn_cfg, distill_cfg = rc.stage_configs() if rc is not None else learn_stage_configs(args)
        if args.map_method == "heterofold":
            from .attn_calib import AttnCalibConfig

            cfg = AttnCalibConfig.resolve(attn_cfg)
            a, b = disjoint_docs(spec, tok, length=cfg.cal_seq_len or spec.sequence_length, n_train=cfg.cal_train,
                                 n_heldout=cfg.cal_heldout, heldout_first=True, overlap=cfg.doc_overlap,
                                 draw_length=cfg.cal_draw_len)
        else:
            from .distill import DistillConfig
            from .evalmatched import is_evalmatched
            from .registry import FINEWEB

            cfg = DistillConfig.resolve(distill_cfg)
            a, b = disjoint_docs(spec, tok, length=cfg.distill_seq_len, n_train=cfg.distill_docs,
                                 n_heldout=cfg.heldout_docs, draw_length=cfg.distill_draw_len, heldout_first=True,
                                 overlap=cfg.doc_overlap,
                                 dataset=spec.dataset if is_evalmatched(spec.dataset) else FINEWEB)
        msg += f", {args.map_method} draw {len(a)}+{len(b)} docs"
    _log(f"warm {msg} in {time.time() - t0:.1f}s")


def main(argv: list[str]) -> int:
    import argparse
    import traceback

    ap = argparse.ArgumentParser(prog="python -m kvt.tokcache",
                                 description="Pre-warm the calibration token cache (CPU only; no GPU, no models).")
    sub = ap.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("warm")
    w.add_argument("--calibration", nargs="+", default=[], help="presets: base selection only")
    w.add_argument("--learn", action="append", default=[], metavar="ARGS",
                   help="a quoted `kvt learn` argument string (base + learned-stage draw), repeatable")
    w.add_argument("--jobs-file", help="file of shell commands (tab-separated ok): every `kvt learn` in it")
    w.add_argument("--model", default="1.7B", help="tokenizer for --calibration (all Qwen3 sizes share one)")
    a = ap.parse_args(argv)
    with contextlib.suppress(OSError):
        os.nice(max(0, 19 - os.nice(0)))  # never compete with the fits
    jobs: list[list[str]] = [["learn", "--prefill", a.model, "--decode", a.model, "--calibration", c,
                              "--no-calibrate"] for c in a.calibration]
    import shlex

    jobs += [["learn", *shlex.split(x)] for x in a.learn]
    if a.jobs_file:
        for line in Path(a.jobs_file).read_text().splitlines():
            if line.strip() and not line.lstrip().startswith("#"):
                found = _learn_args(line)
                if found:
                    jobs.append(found)
    seen: set[tuple[str, ...]] = set()
    failed = 0
    for job in jobs:
        # the decode model never affects the docs: dedupe jobs that differ only by it (and by fit flags)
        keyed = list(job)
        if "--decode" in keyed:
            i = keyed.index("--decode")
            keyed[i + 1] = "*"
        if tuple(keyed) in seen:
            continue
        seen.add(tuple(keyed))
        try:
            warm_learn(job)
        except (Exception, SystemExit):  # noqa: BLE001 -- keep warming the other presets
            failed += 1
            _log(f"warm FAILED for {' '.join(job)}:\n{traceback.format_exc()}")
    _log(f"warm done: {len(seen)} distinct jobs, {failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    code = main(sys.argv[1:])
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)  # HF streaming threads can hang interpreter exit
