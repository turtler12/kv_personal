"""Generation on a long-lived vLLM server (``configs/vllm.toml``, ``scripts/vllm_serve.sh``): :class:`VllmGenerator`
sends token-id prompts to its ``/v1/completions`` (bounded in flight), turns replies into rows with the local engine's
finish / loop rule and asks follow-ups at once. Mapped prefixes are built ahead by :class:`PrefixProducer` into
/dev/shm cache files (a ``kvt_vllm.arch`` plugin) that the server's connector injects instead of prefilling, or an
export step wrote them with the server down (:class:`PrefixExporter`, then :class:`ExportedPrefixes` decodes them).
CLI: ``python -m kvt.gen.vllm {serve-args,heads}``."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import logging
import os
import queue
import re
import shlex
import shutil
import threading
import time
import uuid
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from kvt import paths
from kvt.config.schema import BackendId, LoopConfig, VllmServer
from kvt.gen.base import GenRequest, GenResult, Heartbeat
from kvt.gen.vllm_slots import request_line, to_result

if TYPE_CHECKING:
    import httpx

    from kvt.models.base import ModelAdapter

__all__ = ["RUN_ENV", "ExportedPrefixes", "InjectionMissing", "PrefixExporter", "PrefixProducer", "ServerMismatch",
           "ServerStateError", "VllmGenerator", "export_dir", "run_dir", "served_pgids", "served_record", "server_up"]

log = logging.getLogger(__name__)
RUN_ENV = paths.ENV_VLLM_RUN
SERVED = "served.json"
WAITING = "kvt-vllm: rank 0 still decoding"
"""Heartbeat rank 0 broadcasts while the other ranks wait for its rows (a sentinel, not a tunable)."""
CONNECTOR_LOG = "connector.jsonl"
INJECTED = re.compile(r"^vllm:external_prefix_cache_hits_total(?:\{[^}]*\})?\s+([0-9.eE+]+)", re.M)
"""vLLM's counter of prompt tokens its KV connector supplied (summed over label sets)."""


class ServerMismatch(RuntimeError):
    """The running server is not the configured one (model, limits) or runs other connector code: restart it."""


class ServerStateError(RuntimeError):
    """A vLLM server is up while a step needs its GPUs (an export), or down while a step decodes on it."""


class InjectionMissing(RuntimeError):
    """The server's injected-token counter rose by less than ``injection_min_ratio`` of a run's mapped prefix tokens:
    mapped rows may have decoded without their mapped cache."""


def run_dir(server: VllmServer) -> Path:
    """The server's run directory (``served.json``, connector log, prefix files): ``$KVT_VLLM_RUN/<name>``."""
    return paths.vllm_run_root() / server.name


def served_record(server: VllmServer) -> dict[str, str] | None:
    """The running server's ``served.json`` (None when it was never started here)."""
    path = run_dir(server) / SERVED
    return json.loads(path.read_text()) if path.is_file() else None


def server_up(name: str) -> bool:
    """Whether server ``name`` runs on this host (its ``served.json`` names a live process; starting counts)."""
    path = paths.vllm_run_root() / name / SERVED
    try:
        return path.is_file() and _alive(json.loads(path.read_text()).get("pid"))
    except (OSError, ValueError):
        return False


SHM_EXPORT = Path("/dev/shm/kvt_export")
"""The RAM-backed root of exported prefix files (beside ``<hot>/_hot/vllm_export``)."""


def export_roots(server: VllmServer) -> list[Path]:
    """Where ``server``'s exported prefix files may go: its ``export_dir`` (local only), else /dev/shm and hot disk."""
    if not server.export_dir:
        return [SHM_EXPORT, paths.hot_only() / "vllm_export"]
    root = Path(server.export_dir)
    try:
        durable = paths.durable_root().resolve()
    except paths.RootNotSet:
        durable = None
    real = root.resolve()
    if durable is not None and (real == durable or durable in real.parents):
        raise ValueError(f"vLLM server {server.name}: export_dir {root} is under the durable root {durable}; "
                         "exported prefixes stay on a local disk")
    if _fstype(real).startswith("fuse"):
        raise ValueError(f"vLLM server {server.name}: export_dir {root} is on a FUSE mount ({_fstype(real)}); "
                         "exported prefixes stay on a local disk")
    return [root]


def _fstype(path: Path) -> str:
    """The filesystem type of the mount holding ``path`` (/proc/mounts; "" when unreadable)."""
    best, kind = "", ""
    try:
        lines = Path("/proc/mounts").read_text().splitlines()
    except OSError:
        return ""
    for line in lines:
        parts = line.split()
        if len(parts) > 2 and (str(path) + "/").startswith(parts[1].rstrip("/") + "/") and len(parts[1]) >= len(best):
            best, kind = parts[1], parts[2]
    return kind


def free_bytes(path: Path) -> int:
    """Free bytes of the filesystem that holds (or would hold) ``path``."""
    p = Path(path)
    while not p.exists() and p != p.parent:
        p = p.parent
    return shutil.disk_usage(p).free


def export_dir(server: VllmServer, result: str) -> Path:
    """The exported prefix files of result ``result`` on ``server``: the candidate root that already holds them, else
    the one with the most free space now (:func:`export_roots`)."""
    roots = export_roots(server)
    for r in roots:
        if (r / server.name / result).is_dir():
            return r / server.name / result
    return max(roots, key=free_bytes) / server.name / result


def dir_bytes(d: Path) -> int:
    """Bytes of the prefix files in ``d``."""
    return sum(f.stat().st_size for f in Path(d).glob("*.safetensors")) if Path(d).is_dir() else 0


def _alive(pid: str | None) -> bool:
    try:
        os.kill(int(pid or 0), 0)
        return int(pid or 0) > 0
    except PermissionError:   # another user's live process
        return int(pid or 0) > 0
    except (OSError, ValueError):
        return False


def served_pgids() -> set[int]:
    """Process groups of this host's live vLLM servers (``served.json`` pids)."""
    root = paths.vllm_run_root()
    out: set[int] = set()
    for path in sorted(root.glob(f"*/{SERVED}")) if root.is_dir() else ():
        try:
            pid = json.loads(path.read_text()).get("pid")
            if _alive(pid):
                out.add(os.getpgid(int(pid)))
        except (OSError, ValueError):
            continue
    return out


def connect(server: VllmServer, http: httpx.Client, *, check: bool = True,
            sleep: Callable[[float], None] = time.sleep) -> dict[str, str]:
    """``served.json`` of the live server after its health check; :class:`ServerMismatch` when it is not this config
    or this connector code."""
    from kvt_vllm import code_digest

    last = ""
    for a in range(server.attempts):
        try:
            if http.get(f"{server.url}/health").status_code == 200:
                break
            last = "unhealthy"
        except Exception as e:  # noqa: BLE001 - connection refused while starting
            last = f"{type(e).__name__}: {e}"
        sleep(min(30.0, 2.0 ** a))
    else:
        raise RuntimeError(f"vLLM server {server.name} at {server.url} is not up ({last}); start it: "
                           f"scripts/vllm_serve.sh start {server.name}")
    rec = served_record(server) or {}
    if not check:
        return rec
    want = {"served_model_name": server.model, "max_model_len": str(server.max_model_len), "tp": str(server.tp),
            "connector": code_digest(), "engine_args": json.dumps(list(server.engine_args))}
    got = {"engine_args": "[]", **rec}   # a server started before engine_args existed ran none
    diff = {k: (v, got.get(k)) for k, v in want.items() if got.get(k) != v}
    if diff:
        raise ServerMismatch(f"vLLM server {server.name} differs from this checkout (want, running): {diff}; "
                             f"restart it: scripts/vllm_serve.sh stop {server.name}; scripts/vllm_serve.sh start "
                             f"{server.name}")
    return rec


# ------------------------------------------------------------------------------------------------- prefix files
@dataclass
class _Doc:
    key: str
    reqs: list[GenRequest]
    prefix: Any = None             # built when not None
    est: int = 0
    path: Path | None = None
    failed: bool = False           # a request of it ended without a row


def host_rows(rows: dict[str, list[Any]]) -> dict[str, list[Any]]:
    """``rows`` in host memory: CUDA rows copy without blocking into views of one pinned buffer (the pinned allocator
    keeps it for later documents), then one sync per device; host rows stay as they are."""
    import torch

    cuda = [x for per in rows.values() for x in per if x is not None and x.is_cuda]
    if not cuda:
        return rows
    span = [-(-x.numel() * x.element_size() // 256) * 256 for x in cuda]
    buf = torch.empty(sum(span), dtype=torch.uint8, pin_memory=True)
    out: dict[str, list[Any]] = {}
    off = 0
    for k, per in rows.items():
        out[k] = []
        for x in per:
            if x is not None and x.is_cuda:
                n = x.numel() * x.element_size()
                dst = buf[off:off + n].view(x.dtype).view(x.shape)
                x, off = dst.copy_(x, non_blocking=True), off + -(-n // 256) * 256
            out[k].append(x)
    for dev in {x.device for x in cuda}:
        torch.cuda.synchronize(dev)
    return out


@dataclass
class PrefixProducer:
    """Builds each document's prefix file in the given order while its own files plus ``others`` (the server's other
    live runs) stay within ``cap`` bytes (the plugin's ``file_bytes`` estimate; a lone document always builds). Every
    TP rank builds the same documents in the same order; only the ``write`` rank writes, waits for room and deletes."""

    receiver: ModelAdapter | None
    out: Path
    cap: int
    chunk: int | None
    write: bool = True
    plugin: Any = None
    others: Callable[[], int] = lambda: 0   # bytes other live runs hold under the same cap (the server's)
    built: list[str] = field(default_factory=list)
    released: list[str] = field(default_factory=list)
    used: int = 0
    stopped: bool = False                   # the decode failed: build nothing more (:meth:`stop`)
    _cond: threading.Condition = field(default_factory=threading.Condition)

    def docs(self, reqs: Sequence[GenRequest]) -> list[_Doc]:
        """``reqs`` grouped by document prefix (first-appearance order); a doc without a built prefix carries none."""
        from kvt.engine.padded import by_prefix

        out: dict[str, _Doc] = {}
        for r in by_prefix(list(reqs)):
            built = self.receiver is not None and r.prefix is not None
            key = r.prefix.key if built else f"row:{r.row_id}"   # type: ignore[union-attr]
            d = out.setdefault(key, _Doc(key=key, reqs=[]))
            d.reqs.append(r)
            if built and d.prefix is None:
                d.prefix = r.prefix
                d.est = self.plugin.file_bytes(self.receiver, r.prefix.length)
        return list(out.values())

    def name(self, key: str) -> str:
        return file_name(key)

    def kv(self, d: _Doc) -> str | None:
        """``d``'s file as a request names it (relative to the run directory; None: no prefix file)."""
        return None if d.path is None else d.path.name

    def build(self, d: _Doc) -> None:
        """Wait for room (writer), then build ``d``'s prefix file."""
        if d.prefix is not None:
            self._reserve(d)
            self._make(d)

    def prepare(self, d: _Doc, flush: Callable[[], None]) -> Any:
        """:meth:`build` up to the file write: ``d``'s rows (None: nothing to write), for :meth:`save`; ``flush``
        (publish the documents built so far) runs before any wait for room."""
        if d.prefix is None:
            return None
        self._reserve(d, flush)
        return self._rows(d)

    def save(self, d: _Doc, rows: Any) -> None:
        """Write ``d``'s prefix file from :meth:`prepare`'s rows (any thread)."""
        if rows is not None:
            assert self.receiver is not None and d.path is not None
            self.plugin.save(d.path, rows, extra={"prefix": d.key, "revision": str(self.receiver.spec.revision)})

    def _reserve(self, d: _Doc, flush: Callable[[], None] | None = None) -> None:
        if self.stopped:
            raise RuntimeError("prefix producer stopped")
        if self.write:
            while True:
                with self._cond:
                    if self.stopped:
                        raise RuntimeError("prefix producer stopped")
                    if self._room(d):   # one check decides: ``others`` may grow between two
                        self.used += d.est
                        break
                if flush is not None:
                    flush()      # before every wait: built documents release room only once they are served
                with self._cond:
                    if not self.stopped and not self._room(d):
                        self._cond.wait(1.0)
        self.built.append(d.key)
        d.path = self.out / self.name(d.key)

    def stop(self) -> None:
        """The decode failed: a build waiting for room or about to start raises instead (the thread exits)."""
        with self._cond:
            self.stopped = True
            self._cond.notify_all()

    def _room(self, d: _Doc) -> bool:   # a lone document builds whatever others hold: every run progresses
        return not self.used or self.used + self.others() + d.est <= self.cap

    def _rows(self, d: _Doc) -> Any:
        """``d``'s rows in host memory; a layout receiver on a GPU that runs out of memory moves to host RAM for this
        and every later document."""
        import torch

        assert self.receiver is not None and d.path is not None
        try:
            return self._built(d)
        except torch.cuda.OutOfMemoryError:
            if not self.receiver.weightless or self.receiver.input_device.type != "cuda":
                raise
        from kvt import slow
        from kvt.models import registry

        slow.report("vllm prefix on gpu", f"CUDA out of memory on a {d.prefix.length}-token prefix: this and later "
                    "documents build in host RAM", hot=False)
        self.receiver = registry.layout_only(self.receiver.spec, "cpu")
        torch.cuda.empty_cache()
        return self._built(d)

    def _built(self, d: _Doc) -> Any:
        import torch

        assert self.receiver is not None
        with torch.inference_mode():
            cache = d.prefix.build(self.receiver, self.chunk)
            if not self.write:
                return None
            rows = host_rows(self.receiver.cache_rows(cache, d.prefix.length))
        del cache
        return rows

    def _make(self, d: _Doc) -> None:
        self.save(d, self._rows(d))

    def release(self, d: _Doc) -> None:
        """Delete ``d``'s file once all its rows finished (writer)."""
        if d.prefix is None or not self.write:
            return
        assert d.path is not None
        d.path.unlink(missing_ok=True)
        with self._cond:
            self.used -= d.est
            self.released.append(d.key)
            self._cond.notify_all()


def file_name(key: str) -> str:
    """The prefix file of document prefix ``key`` (one per document)."""
    return hashlib.sha256(key.encode()).hexdigest()[:24] + ".safetensors"


def file_extra(path: Path) -> dict[str, str]:
    """The ``extra`` record (``prefix``, ``revision``) of a prefix file any cache plugin wrote."""
    from safetensors import safe_open

    with safe_open(str(path), "pt") as f:
        return dict(json.loads((f.metadata() or {}).get("extra") or "{}"))


EXPORT_INDEX = "items-{phase}.json"
"""An export step's record in its directory: ``{"files": {item id: file name}, "deferred": documents left for the
next batch}``."""


def item_of(row_id: str) -> str:
    """The eval item id of a request row id (``[<i>:]<item>|<pass>``)."""
    m = TAG.match(row_id)
    return (row_id[m.end():] if m else row_id).rsplit("|", 1)[0]


def read_index(path: Path) -> dict[str, Any]:
    """An export record (:data:`EXPORT_INDEX`), empty when absent."""
    return json.loads(path.read_text()) if path.is_file() else {"files": {}, "deferred": 0}


@dataclass
class ExportedPrefixes(PrefixProducer):
    """The prefix files an export step wrote under ``out`` (nothing is built or capped here): a missing file, or one
    of another prefix, raises; a file is deleted once its document's rows were answered, unless ``keep`` names it
    (items of another phase still need it)."""

    keep: frozenset[str] = frozenset()
    freed: int = 0                          # bytes deleted

    def _reserve(self, d: _Doc, flush: Callable[[], None] | None = None) -> None:
        if self.stopped:
            raise RuntimeError("prefix producer stopped")
        path = self.out / self.name(d.key)
        if not path.is_file():
            raise FileNotFoundError(f"{d.reqs[0].row_id}: prefix {d.key!r} was not exported to {path}: its export "
                                    "step must run first (vLLM server down)")
        got = file_extra(path).get("prefix")
        if got != d.key:
            raise ValueError(f"{path}: holds prefix {got!r}, not {d.key!r}: delete it and re-export")
        self.built.append(d.key)
        d.path = path

    def _rows(self, d: _Doc) -> Any:
        return None

    def kv(self, d: _Doc) -> str | None:
        return None if d.path is None else str(d.path.resolve())

    def release(self, d: _Doc) -> None:
        if d.prefix is None or not self.write:
            return
        assert d.path is not None
        if d.path.name in self.keep:
            log.info("vllm: %s kept: items of another phase use it", d.path)
            return
        with contextlib.suppress(OSError):
            self.freed += d.path.stat().st_size
        d.path.unlink(missing_ok=True)
        self.released.append(d.key)


class PrefixExporter:
    """The generator of an export step: writes each document's mapped-prefix file into ``out`` (``receiver``'s cache
    plugin) instead of generating; ``sink`` is never called. One batch takes documents in order while their files fit
    the store (``out``'s free space now, less :data:`~kvt.models.placement.HEADROOM`, capped by ``cap`` bytes beyond
    the files already there; a lone document in an empty store always); the rest wait for the next batch. An existing file is never
    rebuilt (resumable per document); ``index`` gets the item id -> file record. Every TP rank builds the same
    documents; only ``write`` writes, a saver thread overlapping the next build."""

    backend = BackendId(kind="hf")

    def __init__(self, out: Path, receiver: ModelAdapter, *, chunk: int | None, index: Path, cap: int = 0,
                 write: bool = True, agree: Callable[[Any], Any] | None = None,
                 log: Callable[[str], None] | None = None) -> None:
        from kvt.dist import tp
        from kvt_vllm import arch

        self.out, self.receiver, self.chunk, self.index, self.cap, self.write = Path(out), receiver, chunk, index, cap, \
            write
        self.agree = tp.agree_obj if agree is None else agree
        self.log = log or (lambda m: logging.getLogger(__name__).info("%s", m))
        self.plugin = arch.for_kind(receiver.kind)
        self.built: list[str] = []
        self.deferred = 0

    def plan(self, docs: Sequence[_Doc]) -> tuple[list[_Doc], list[_Doc], int]:
        """(documents with a file already, this batch's documents to build, its byte budget) on every rank."""
        from kvt.models.placement import HEADROOM

        have = [d for d in docs if (self.out / file_name(d.key)).is_file()]
        held = sum((self.out / file_name(d.key)).stat().st_size for d in have)
        free = int((1 - HEADROOM) * free_bytes(self.out))
        budget = self.agree(free if self.cap <= 0 else max(0, min(free, self.cap - dir_bytes(self.out))))
        there = {d.key for d in have}
        batch, used = [], 0
        for d in docs:
            if d.key not in there and ((not batch and not have) or used + d.est <= budget):
                batch.append(d)
                used += d.est
        left = [d.est for d in docs if d.key not in there]
        rest, store, batches, room = sum(left), budget + held, 0, -1
        for est in left:   # later batches: the same store, at least one document each
            if room < est:
                batches, room = batches + 1, store
            room -= est
        self.log(f"vllm export: {len(docs)} documents, {rest / 1e9:.1f} GB of prefix files to build "
                 f"({len(have)} files there, {held / 1e9:.1f} GB); store {self.out.parent.parent} has "
                 f"{budget / 1e9:.1f} GB for this batch -> {len(batch)} documents ({used / 1e9:.1f} GB) now, "
                 f"{len(docs) - len(have) - len(batch)} later; planned batches (one server swap each): "
                 f"{max(1, batches)}")
        return have, batch, budget

    def run(self, reqs: Iterable[GenRequest], sink: Callable[[GenResult], Any], *, done: frozenset[str]) -> None:
        """Export the documents of ``reqs`` (one batch) and record which items have their file."""
        todo = [r for r in reqs if r.row_id not in done]
        for r in todo:
            if r.prefix is None:   # vLLM would prefill it natively: never a map row
                raise ValueError(f"{r.row_id}: a mapped arm's request without its mapped prefix")
        producer = PrefixProducer(self.receiver, self.out, 1 << 62, self.chunk, write=self.write, plugin=self.plugin)
        docs = producer.docs(todo)
        if self.write:
            self.out.mkdir(parents=True, exist_ok=True)
            for stale in self.out.glob("*.part"):   # a killed export's unfinished file
                stale.unlink(missing_ok=True)
        have, batch, _ = self.plan(docs)
        t0, tokens = time.time(), 0
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="kvt-vllm-export") as saver:
            pending: list[Future] = []
            for i, d in enumerate(batch):
                rows = producer.prepare(d, lambda: None)
                while pending:          # one file in flight: host RAM holds at most two documents' rows
                    pending.pop().result()
                pending.append(saver.submit(self._save, producer, d, rows))
                del rows
                tokens += d.prefix.length
                dt = max(time.time() - t0, 1e-6)
                self.log(f"vllm export: {i + 1}/{len(batch)} {file_name(d.key)} ({d.prefix.length} tokens, "
                         f"{d.est / 1e9:.2f} GB) {dt:.0f}s, {tokens / dt:.0f} tokens/s")
            for f in pending:
                f.result()
        self.receiver = producer.receiver   # a GPU build that ran out of memory moved it to host RAM
        self.built += producer.built
        self.deferred = len(docs) - len(have) - len(batch)
        if self.write:
            files = {item_of(r.row_id): file_name(d.key) for d in (*have, *batch) for r in d.reqs}
            from kvt.store import atomic

            atomic.write_json_atomic(self.index, {"files": files, "deferred": self.deferred})

    def _save(self, producer: PrefixProducer, d: _Doc, rows: Any) -> None:
        if rows is None:
            return
        assert d.path is not None
        tmp = d.path.with_name(f"{d.path.name}.{os.getpid()}.part")
        self.plugin.save(tmp, rows, extra={"prefix": d.key, "revision": str(self.receiver.spec.revision)})
        os.replace(tmp, d.path)

    def close(self) -> None:
        return None


RUN_DIR = re.compile(r"(\d+)-[0-9a-f]{8}")
"""A run's prefix directory under ``kv/``: ``<pid>-<8 hex>`` (:meth:`VllmGenerator.run`)."""
TAG = re.compile(r"(\d+):")


def _started(pid: str) -> tuple[float, str] | None:
    """(start time in seconds since the epoch, state letter) of process ``pid`` from /proc; None when unreadable."""
    try:
        stat = Path(f"/proc/{int(pid)}/stat").read_text()
        rest = stat[stat.rindex(")") + 2:].split()
        btime = next(int(x.split()[1]) for x in Path("/proc/stat").read_text().splitlines() if x.startswith("btime"))
        return btime + int(rest[19]) / os.sysconf("SC_CLK_TCK"), rest[0]
    except (OSError, ValueError, IndexError, StopIteration):
        return None


def run_alive(pid: str, since: float) -> bool:
    """Whether the run that named a prefix directory for ``pid`` (last changed at ``since``) still runs: a live,
    non-zombie process that started before that change (a process started later reuses a dead run's pid)."""
    if not _alive(pid):
        return False
    st = _started(pid)
    return st is None or (st[1] != "Z" and st[0] <= since + 2.0)


def _runs(kv: Path) -> list[tuple[Path, str, float]]:
    """(directory, pid, mtime) of the run directories under ``kv`` (a directory removed meanwhile is left out)."""
    out = []
    try:
        names = sorted(kv.iterdir()) if kv.is_dir() else []
    except OSError:
        return []
    for d in names:
        m = RUN_DIR.fullmatch(d.name)
        try:
            if m is not None and d.is_dir():
                out.append((d, m.group(1), d.stat().st_mtime))
        except OSError:
            continue
    return out


def sweep(kv: Path, *, alive: Callable[[str, float], bool] = run_alive) -> list[Path]:
    """Delete prefix directories under ``kv`` left by dead runs (a killed step never cleans up); returns them."""
    gone = []
    for d, pid, since in _runs(kv):
        if not alive(pid, since):
            shutil.rmtree(d, ignore_errors=True)
            gone.append(d)
    return gone


def held_elsewhere(mine: Path, *, alive: Callable[[str, float], bool] = run_alive) -> int:
    """Bytes of the prefix files other live runs hold beside ``mine`` (the server's shm cap is shared); a run that
    died after this one's sweep holds nothing (its directory goes at the next sweep)."""
    total = 0
    for d, pid, since in _runs(mine.parent):
        if d == mine or not alive(pid, since):
            continue
        try:
            files = list(d.iterdir())
        except OSError:   # that run finished meanwhile
            continue
        for f in files:
            try:
                total += f.stat().st_size
            except OSError:   # released meanwhile
                continue
    return total


def interleave(docs: Sequence[_Doc]) -> list[_Doc]:
    """Documents of several evals (row tags ``<i>:``, :func:`kvt.evals.generate.run_plans`) round robin, each eval's
    own order kept, so every eval progresses from the start; one eval's order is unchanged."""
    groups: dict[str, list[_Doc]] = {}
    for d in docs:
        m = TAG.match(d.reqs[0].row_id)
        groups.setdefault(m.group(1) if m else "", []).append(d)
    if len(groups) < 2:
        return list(docs)
    out: list[_Doc] = []
    for i in range(max(map(len, groups.values()))):
        out += [g[i] for g in groups.values() if i < len(g)]
    return out


# ------------------------------------------------------------------------------------------------- generator
class _ConnectorLog:
    """The connector's injection records by row tag (read incrementally)."""

    def __init__(self, path: Path) -> None:
        self.path, self.pos, self.recs = path, 0, {}   # type: ignore[var-annotated]

    def get(self, tag: str) -> list[dict[str, int]]:
        if self.path.is_file():
            with open(self.path) as f:
                f.seek(self.pos)
                for line in f:
                    if line.endswith("\n") and line.strip():
                        r = json.loads(line)
                        self.recs.setdefault(r["row"], []).append(r)
                        self.pos += len(line.encode())
        return self.recs.get(tag, [])


class VllmGenerator:
    """Generator on a running vLLM server of ``server``; ``receiver`` (a layout-only adapter) builds mapped prefixes
    (None: vLLM prefills the whole prompt, as for native arms), or ``files`` names the directory an export step wrote
    them to. Under TP only rank 0 talks to the server; every rank builds the same prefixes and sees rank 0's results in
    the same order (``agree``). A mapped run checks the server's injected-token counter (:meth:`_check_injected`)."""

    backend: BackendId

    def __init__(self, server: VllmServer, *, tok: Any, loop: LoopConfig, receiver: ModelAdapter | None = None,
                 client: httpx.Client | None = None, is_main: bool | None = None,
                 agree: Callable[[Any], Any] | None = None, check: bool = True,
                 served: Mapping[str, str] | None = None, files: Path | None = None) -> None:
        from kvt.dist import tp

        self.server, self.tok, self.loop, self.receiver = server, tok, loop, receiver
        self.files = None if files is None else Path(files)
        if self.files is not None and receiver is None:
            raise ValueError("exported prefix files need the receiver's layout (a layout-only adapter)")
        self.keep: frozenset[str] = frozenset()   # exported file names never deleted here (another phase's items)
        self.freed = 0                            # bytes of exported files deleted
        self.backend = BackendId(kind="vllm", server=server)
        self.is_main = tp.is_main if is_main is None else is_main
        self.agree = tp.agree_obj if agree is None else agree
        self.world_many = agree is not None or tp.world > 1
        self._own = client is None
        self.http = client if client is not None else (self._client() if self.is_main else None)
        self.check = check
        self.dir = run_dir(server)
        self.served: dict[str, str] | None = None
        self.extra = dict(served or {})   # provenance beyond the server's (a vLLM source)
        self.plugin = None
        if receiver is not None:
            from kvt_vllm import arch

            self.plugin = arch.for_kind(receiver.kind)
        self.results = 0
        self.built: list[str] = []
        self._root = self.dir
        self.sleep: Callable[[float], None] = time.sleep
        from kvt.dist.group import timeout

        self.beat_s = timeout().total_seconds() / 4   # rank 0's "still decoding" broadcast to the waiting ranks

    @staticmethod
    def _client() -> httpx.Client:
        import httpx

        return httpx.Client(timeout=httpx.Timeout(7200.0, connect=30.0))

    # -- the server
    def _connect(self) -> dict[str, str]:
        assert self.http is not None
        return connect(self.server, self.http, check=self.check, sleep=self.sleep)

    def provenance(self) -> dict[str, str]:
        """What every row served here records."""
        from kvt_vllm import arch

        rec = dict(self.served or {})
        out = {k: rec[k] for k in ("engine", "sampler", "tp", "gpu", "torch", "model") if k in rec}
        try:
            out.update(arch.for_model_type(str(rec.get("model_type"))).served)
        except KeyError:
            if self.plugin is not None:
                out.update(self.plugin.served)
        return {**out, "server": self.server.name, **self.extra}

    def body(self, req: GenRequest, kv: str | None, root: Path) -> dict[str, Any]:
        """The ``/v1/completions`` body of ``req`` (``kv`` = its prefix file under ``root``): kvt's sampling profile,
        seed, budget and stop ids exactly as the batch driver sends them, token ids in and out."""
        from kvt_vllm.decode import sampling_kw, transfer_params

        line = request_line(req, kv)
        vocab = int((self.served or {}).get("vocab") or 1 << 62)
        b: dict[str, Any] = {"model": self.server.model, "prompt": list(req.prompt_ids), "n": 1,
                             "return_token_ids": True, "repetition_penalty": 1.0, "frequency_penalty": 0.0,
                             "stop": [], "user": f"{root.name}/{req.row_id}", **sampling_kw(line, vocab)}
        params = transfer_params(line, root)
        if params is not None:
            b["kv_transfer_params"] = params
        return b

    def _post(self, body: Mapping[str, Any]) -> tuple[Mapping[str, Any] | None, str | None]:
        assert self.http is not None
        err = None
        for a in range(self.server.attempts):
            try:
                resp = self.http.post(f"{self.server.url}/v1/completions", json=body)
                if resp.status_code == 200:
                    return resp.json(), None
                err = f"HTTP {resp.status_code}: {resp.text[:300]}"
                if resp.status_code < 500:
                    return None, err
            except Exception as e:  # noqa: BLE001 - transport errors: back off and retry
                err = f"{type(e).__name__}: {str(e)[:200]}"
            self.sleep(min(30.0, 2.0 ** a))
        return None, err

    def _result(self, req: GenRequest, d: _Doc, reply: Mapping[str, Any] | None, err: str | None,
                clog: _ConnectorLog) -> GenResult:
        if reply is None:
            return GenResult(row_id=req.row_id, ids=(), text="", finish="error", prompt_tokens=0,
                             prompt_tokens_local=len(req.prompt_ids), gen_tokens=0, served={}, error=err)
        ch = (reply.get("choices") or [{}])[0]
        if d.prefix is not None:
            tag = f"{self._root.name}/{req.row_id}"
            fills = (reply.get("kv_transfer_params") or {}).get("kvt_fills") or clog.get(tag)
            n = d.prefix.length
            if not fills or any(f["local"] != 0 or f["injected"] != n or f["n_ctx"] != n for f in fills):
                raise RuntimeError(f"{req.row_id}: prefix not injected whole (want local 0, injected {n}): {fills}")
        raw = {"ids": list(ch.get("token_ids") or ()), "finish_reason": ch.get("finish_reason"),
               "stop_reason": ch.get("stop_reason")}
        return to_result(req, raw, self.tok, self.loop, self.provenance())

    def _injected(self) -> float:
        """The server's injected-token counter (:data:`INJECTED`; 0 when it exports none)."""
        assert self.http is not None
        err = ""
        for a in range(self.server.attempts):
            try:
                resp = self.http.get(f"{self.server.url}/metrics")
                if resp.status_code == 200:
                    return sum(float(x) for x in INJECTED.findall(resp.text))
                err = f"HTTP {resp.status_code}"
            except Exception as e:  # noqa: BLE001 - transport errors: back off and retry
                err = f"{type(e).__name__}: {str(e)[:200]}"
            self.sleep(min(30.0, 2.0 ** a))
        raise RuntimeError(f"vLLM server {self.server.name}: no /metrics ({err}); the mapped-cache check reads it")

    def _check_injected(self, before: float, own: int, written: int) -> None:
        """:class:`InjectionMissing` unless the counter rose by ``injection_min_ratio`` x ``own`` (this run's injected
        prefix tokens) since ``before``; other clients' injections only raise it. Re-read while short (it may lag)."""
        ratio = self.server.injection_min_ratio
        delta = 0.0
        for a in range(self.server.attempts):
            now = self._injected()
            if now < before:   # a counter only grows: it restarted from 0 with the server
                raise ServerMismatch(f"vLLM server {self.server.name}: its injected-token counter fell from "
                                     f"{before:.0f} to {now:.0f} (the server restarted during this run); the "
                                     f"mapped-cache check cannot attribute its injections: rerun the step")
            delta = now - before
            if delta >= ratio * own:
                return
            if a + 1 < self.server.attempts:
                self.sleep(min(30.0, 2.0 ** a))
        raise InjectionMissing(
            f"vLLM server {self.server.name}: its connector injected {delta:.0f} tokens while this run sent {own} "
            f"mapped prefix tokens ({delta / own:.1%} < injection_min_ratio {ratio:.0%}); the {written} rows this run "
            f"wrote may have decoded without their mapped cache (check the server's kv_transfer config and "
            f"{CONNECTOR_LOG})")

    def _check_len(self, r: GenRequest) -> None:
        if len(r.prompt_ids) + r.max_new > self.server.max_model_len:
            raise ValueError(f"{r.row_id}: prompt {len(r.prompt_ids)} + budget {r.max_new} tokens > max_model_len "
                             f"{self.server.max_model_len} of vLLM server {self.server.name}; vLLM would cut it")

    # -- the Generator protocol
    def run(self, reqs: Iterable[GenRequest], sink: Callable[[GenResult], Iterable[GenRequest] | None], *,
            done: frozenset[str]) -> None:
        """Generate every request and every follow-up ``sink`` returns."""
        todo = [r for r in reqs if r.row_id not in done]
        for r in todo:
            self._check_len(r)
            if self.receiver is not None and r.prefix is None:   # a mapped arm decoding natively is never a map row
                raise ValueError(f"{r.row_id}: a mapped arm's request without its mapped prefix")
        from kvt.dist import tp

        tp.lockstep_check("vllm requests", [(r.row_id, len(r.prompt_ids), r.max_new, r.seed,
                                             None if r.prefix is None else r.prefix.key) for r in todo])
        out = self._root = self.dir / "kv" / f"{os.getpid()}-{uuid.uuid4().hex[:8]}"
        if self.is_main and todo and (gone := sweep(out.parent)):
            log.info("vllm %s: removed %d prefix directories of dead runs", self.server.name, len(gone))
        if self.files is not None:
            producer: PrefixProducer = ExportedPrefixes(self.receiver, self.files, 0, None, write=self.is_main,
                                                        plugin=self.plugin, keep=self.keep)
        else:
            producer = PrefixProducer(self.receiver, out, int(self.server.shm_gb * 2**30), self.server.build_chunk,
                                      write=self.is_main, plugin=self.plugin, others=lambda: held_elsewhere(out))
        docs = interleave(producer.docs(todo))
        try:
            if self.is_main:
                try:
                    if todo:
                        out.mkdir(parents=True, exist_ok=True)
                        self.served = self._connect()
                    results = self._serve(docs, producer, sink, done) if todo else []
                except BaseException as e:
                    if self.world_many:   # the other ranks fail too instead of waiting for rows
                        self.agree(f"rank 0 failed: {type(e).__name__}: {e}")
                    raise
                if self.world_many:
                    self.agree(results)
            else:
                for d in docs:
                    producer.build(d)
                results = self.agree(None)
                while results == WAITING:   # rank 0 still decoding: keeps the collective inside its timeout
                    results = self.agree(None)
                if isinstance(results, str):
                    raise RuntimeError(results)
                for res in results:
                    sink(res)
        finally:
            self.built += producer.built
            self.receiver = producer.receiver   # a GPU build that ran out of memory moved it to host RAM
            if isinstance(producer, ExportedPrefixes):
                self.freed += producer.freed
            shutil.rmtree(out, ignore_errors=True)
        self.results += len(results)

    def _serve(self, docs: list[_Doc], producer: PrefixProducer, sink: Callable[[GenResult], Any],
               done: frozenset[str]) -> list[GenResult]:
        """Rank 0: producer thread builds ahead; the pool posts; this thread runs the sink and the refcounts."""
        import torch

        ready: queue.Queue[_Doc | BaseException | None] = queue.Queue()
        device = torch.cuda.current_device() if torch.cuda.is_available() else None

        def produce() -> None:
            """Builds in order; each file is written on a saver thread while the next document builds."""
            try:
                if device is not None:
                    torch.cuda.set_device(device)
                last: list[tuple[_Doc, Future]] = []

                def flush() -> None:
                    while last:
                        d, fut = last.pop()
                        fut.result()
                        ready.put(d)

                with ThreadPoolExecutor(max_workers=1, thread_name_prefix="kvt-vllm-save") as saver:
                    for d in docs:
                        rows = producer.prepare(d, flush)
                        flush()
                        last.append((d, saver.submit(producer.save, d, rows)))
                        del rows
                    flush()
                ready.put(None)
            except BaseException as e:  # noqa: BLE001 - re-raised on the main thread
                ready.put(e)

        # read before the producer starts: an unreachable /metrics then leaves no build running
        before = self._injected() if any(d.prefix is not None for d in docs) else None
        thread = threading.Thread(target=produce, name="kvt-vllm-prefixes", daemon=True)
        thread.start()
        clog = _ConnectorLog(self.dir / CONNECTOR_LOG)
        results: list[GenResult] = []
        refs: dict[str, int] = {}
        futures: dict[Future, tuple[GenRequest, _Doc]] = {}
        produced = False
        beat = time.monotonic()
        own = mapped = 0   # this run's injected prefix tokens / mapped replies (first check after `inflight` of them)
        heart = Heartbeat(f"vllm:{self.server.name}")
        tokens = width_sum = samples = 0
        with ThreadPoolExecutor(max_workers=self.server.inflight) as pool:

            def submit(r: GenRequest, d: _Doc) -> None:
                self._check_len(r)
                futures[pool.submit(self._post, self.body(r, producer.kv(d), self._root))] = (r, d)
                refs[d.key] = refs.get(d.key, 0) + 1

            try:
                while not produced or futures:
                    while not produced:
                        try:
                            item = ready.get(block=not futures, timeout=None if not futures else 0)
                        except queue.Empty:
                            break
                        if isinstance(item, BaseException):
                            raise item
                        if item is None:
                            produced = True
                            break
                        for r in item.reqs:
                            submit(r, item)
                    if not futures:
                        continue
                    if produced and self.world_many and time.monotonic() - beat > self.beat_s:
                        thread.join()        # its builds' collectives are all issued before the first beat
                        self.agree(WAITING)
                        beat = time.monotonic()
                    finished, _ = wait(futures, timeout=1.0, return_when=FIRST_COMPLETED)
                    width_sum, samples = width_sum + len(futures), samples + 1
                    heart.tick(rows=len(results), tokens=tokens, width_sum=width_sum, samples=samples,
                               slots=self.server.inflight,
                               queued=max(0, sum(len(x.reqs) for x in docs) - len(results) - len(futures)))
                    for fut in finished:
                        r, d = futures.pop(fut)
                        reply, err = fut.result()
                        res = self._result(r, d, reply, err, clog)
                        d.failed |= res.finish == "error" or res.error is not None
                        if before is not None and reply is not None and d.prefix is not None:
                            own, mapped = own + d.prefix.length, mapped + 1
                            if mapped == self.server.inflight:
                                self._check_injected(before, own, len(results))
                        results.append(res)
                        tokens += res.gen_tokens
                        for m in sink(res) or ():
                            if m.row_id not in done:
                                submit(m, d)
                        refs[d.key] -= 1
                        if not refs[d.key]:
                            producer.release(d)
            except BaseException:
                for f in futures:
                    f.cancel()
                producer.stop()          # a producer waiting for room or about to build exits
                raise
            finally:   # its build in progress ends before the caller frees the models or removes the directory
                thread.join(timeout=5.0 if self.world_many else None)
        if before is not None and own:
            self._check_injected(before, own, len(results))
        log.info("vllm %s: %d rows, %d prefixes built", self.server.name, len(results), len(producer.built))
        return results

    def close(self) -> None:
        if self._own and self.http is not None:
            self.http.close()


# ------------------------------------------------------------------------------------------------- CLI
def _snapshot(model: str) -> Path:
    """The local snapshot directory of ``model``'s pinned revision."""
    from kvt.config.load import load_model

    spec = load_model(model)
    if Path(spec.hf_id).is_dir():
        return Path(spec.hf_id)
    org, name = spec.hf_id.split("/", 1)
    return paths.weights_cache(spec.hf_cache) / f"models--{org}--{name}" / "snapshots" / spec.revision


def serve_args(server: VllmServer) -> list[str]:
    """``kvt_vllm/serve.py`` arguments of ``server``."""
    from kvt.config.load import load_model
    from kvt.gen.vllm_source import _spec_tokenizer

    args = ["--model", str(_snapshot(server.model)), "--tokenizer", str(_spec_tokenizer(load_model(server.model))),
            "--name", server.model, "--run-dir", str(run_dir(server)),
            "--host", server.host, "--port", str(server.port), "--tp", str(server.tp),
            "--devices", ",".join(map(str, server.devices)), "--gpu-mem", str(server.gpu_memory_utilization),
            "--max-model-len", str(server.max_model_len)]
    args += ["--max-num-seqs", str(server.max_num_seqs)] if server.max_num_seqs else []
    return args + (["--engine-args", json.dumps(list(server.engine_args))] if server.engine_args else [])


def heads(model: str, *, tokens: int = 4096) -> list[Path]:
    """Store ``model``'s native head rows (every thinking mode it serves, and the raw head) from its real weights;
    re-launched under ``torchrun`` when the receiver needs tensor parallelism."""
    import sys

    from kvt.config.load import load_model
    from kvt.config.schema import SpeedConfig
    from kvt.models import registry
    from kvt.models.placement import step_layout
    from kvt.pipeline.tensor_parallel import join, launched, torchrun_argv

    join()
    spec = load_model(model)
    lay = step_layout(None, spec, tokens, train=False)
    if lay.tp > 1 and not launched():
        argv = torchrun_argv([sys.executable, "-m", "kvt.gen.vllm", "heads", "--model", model], lay.tp)
        os.execv(argv[0], argv)
    return store_heads(registry.load(spec, lay.placement("receiver"), speed=SpeedConfig()))


def store_heads(adapter: ModelAdapter) -> list[Path]:
    """:func:`heads` of a loaded receiver (collective under TP)."""
    from kvt.dist import tp
    from kvt.evals.protocol import native_head
    from kvt.maps.bridge import save_head_slots

    spec = adapter.spec
    modes = {"toggle": (True, False), "always": (True,), "never": (False,)}[spec.thinking]
    out = []
    for thinking in (*modes, None):
        head = native_head(spec, adapter.tok, thinking)
        if head:
            out.append(save_head_slots(adapter, head))
            if tp.is_main:
                print(json.dumps({"thinking": thinking, "head": list(head), "path": str(out[-1])}), flush=True)
    return out


def main(argv: Sequence[str] | None = None) -> int:
    from kvt.config.load import load_vllm_servers

    ap = argparse.ArgumentParser(prog="python -m kvt.gen.vllm", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("serve-args", help="kvt_vllm/serve.py arguments of a configs/vllm.toml server")
    s.add_argument("server")
    h = sub.add_parser("heads", help="store a receiver's native head rows (real weights: before the server starts)")
    h.add_argument("--model", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "serve-args":
        print(shlex.join(serve_args(load_vllm_servers()[a.server])))
    else:
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
        heads(a.model)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
