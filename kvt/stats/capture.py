"""Stage-1 capture with both models resident: each train doc's RoPE-free slots (source and receiver) stream into a
:class:`~kvt.stats.moments.MomentAccumulator`, checkpointed so a re-run resumes with bit-identical sums.

Slots go through the per-model slot cache (:class:`Lookup`), so a model shared by several fits prefills each doc once.
Durable writes run on one background writer (:func:`write_behind`, :func:`join_writes`). Under TP every rank sees the
whole receiver's slots (gathered) and rank 0 alone writes; see docs/TP.md."""

from __future__ import annotations

import functools
import itertools
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from kvt import paths
from kvt.config.keys import h16
from kvt.config.schema import SpeedConfig
from kvt.data.base import Doc, DocSet
from kvt.dist import tp
from kvt.maps import tokfeat
from kvt.models.base import ModelAdapter, Routing, Slots
from kvt.models.placement import free_bytes, host_copy, sync_all
from kvt.stats.base import FeatureGroup, Moments
from kvt.stats.gather import WholeView, full_cache, gather_slots, plan_of
from kvt.stats.moments import (
    MomentAccumulator,
    accumulator_bytes,
    capture_reserve,
    moments_device,
    plan_for,
    product_bytes,
    product_columns,
    round_features,
    with_tensors,
)
from kvt.stats.slot_cache import SlotCache
from kvt.store import atomic
from kvt.store.checkpoint import Checkpoint

CKPT_NAME = "moments"
CAPTURE_FORMAT = "kvt-captures-v1"
CAPTURE_SHARE = 0.8    # share of free device memory a capture's caches, slots and activations may take
HOST_SHARE = 0.25      # share of free host memory the slot-cache writes in flight may hold
SPLIT_SHARE = 0.1      # share of free device memory a split source group's slots (world docs) may hold

_PENDING: list[Future[Any]] = []


@functools.cache
def _writer() -> ThreadPoolExecutor:
    """The one background writer of stage-1 artifacts (writes land in submission order)."""
    return ThreadPoolExecutor(max_workers=1, thread_name_prefix="kvt-stage1-writer")


def write_behind(fn: Callable[..., Any], /, *args: Any) -> Future[Any]:
    """Run ``fn(*args)`` on the one background writer of stage-1 artifacts (in submission order)."""
    fut = _writer().submit(fn, *args)
    _PENDING.append(fut)
    return fut


def join_writes(*, slots: bool = True) -> None:
    """Wait for every :func:`write_behind` so far (and, with ``slots``, slot-cache entries in flight); the first failure
    raises once all have finished."""
    errors = []
    while _PENDING or (slots and _IN_FLIGHT):
        try:
            (_PENDING.pop(0) if _PENDING else _IN_FLIGHT.pop(next(iter(_IN_FLIGHT)))[0]).result()
        except Exception as e:  # noqa: BLE001 - re-raised below
            errors.append(e)
    if errors:
        raise errors[0]


def available_bytes(device: torch.device) -> int:
    """Memory this process can still take on ``device``, including the CUDA allocator's reserved-but-unused bytes."""
    if device.type != "cuda":
        return free_bytes(device)
    return free_bytes(device) + torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)


def capture_chunk(adapters: Sequence[ModelAdapter], shape: tuple[int, int], stride: int,
                  held: Sequence[bool] | None = None) -> int:
    """Query tokens per forward for ``adapters`` prefilling ``shape`` side by side: T if caches, slots and
    activations fit ``CAPTURE_SHARE`` of free memory, else a multiple of ``stride``. Sizing only; collective (TP)."""
    b, tokens = shape
    held = [True] * len(adapters) if held is None else list(held)
    costs = [a.capture_bytes() for a in adapters]
    keep = sum(b * (a.cache_bytes(tokens) + (kv * -(-tokens // stride) if whole else 0))
               for a, (kv, _), whole in zip(adapters, costs, held, strict=True))
    per = max(act for _, act in costs) + sum(-(-kv // stride) for (kv, _), whole in zip(costs, held, strict=True)
                                             if not whole)
    devices = {torch.device(d) for a in adapters for d in a.layer_devices}
    chunk = tokens if per == 0 else int((CAPTURE_SHARE * min(map(available_bytes, devices)) - keep) // (b * per))
    chunk = min([tokens, chunk, *(a.prefill_chunk for a in adapters if a.prefill_chunk)])
    if any(plan_of(a) is not None for a in adapters):
        chunk = tp.agree_min(chunk)
    return tokens if chunk >= tokens else max(stride, chunk - chunk % stride)


def doc_slots(adapter: ModelAdapter, ids: Tensor, *, stride: int, chunk: int | None = None) -> Slots:
    """RoPE-free slots of positions 0, stride, ... of unpadded ``ids`` [B, T]; a head-sharded receiver's gathered."""
    if chunk is None:
        chunk = capture_chunk([adapter], tuple(ids.shape), stride)
    with torch.no_grad():
        return gather_slots(adapter, adapter.capture_slots(ids.to(adapter.input_device), stride=stride, chunk=chunk))


@functools.cache
def _reader() -> ThreadPoolExecutor:
    """The one thread that reads slot-cache entries ahead of their use."""
    return ThreadPoolExecutor(max_workers=1, thread_name_prefix="kvt-slot-prefetch")


_IN_FLIGHT: dict[Path, tuple[Future[Any], int]] = {}   # path -> (future, bytes)


@functools.cache
def _slot_writer() -> ThreadPoolExecutor:
    """The one writer of slot-cache entries, separate from :func:`write_behind` so stats files never queue behind it."""
    return ThreadPoolExecutor(max_workers=1, thread_name_prefix="kvt-slot-writer")


@functools.cache
def _copier() -> ThreadPoolExecutor:
    """The one thread that makes the host copies of fresh slots for the slot cache, off the compute thread."""
    return ThreadPoolExecutor(max_workers=1, thread_name_prefix="kvt-slot-copy")


MAX_IN_FLIGHT = 2           # docs whose slot-cache writes may be queued at once (their GPU slots stay held)


def _host(slots: Slots) -> tuple[Future[tuple[dict[str, Tensor], list[Any]]], int]:
    """(future of host copies ``<slot>.<layer>`` -> [rows, width] of one doc's slots, their bytes); copies run on a side
    stream so compute never waits."""
    keep = [(f"{s}.{layer}", t) for s, per in slots.items() for layer, t in enumerate(per) if t is not None]
    ready = {t.device: torch.cuda.current_stream(t.device).record_event() for _n, t in keep if t.is_cuda}

    def copy() -> tuple[dict[str, Tensor], list[Any]]:
        out: dict[str, Tensor] = {}
        for name, t in keep:
            if t.is_cuda:
                side = _side(t.device)
                side.wait_event(ready[t.device])
                out[name] = h = torch.empty(t.shape[1:], dtype=t.dtype).zero_()
                with torch.cuda.stream(side):
                    h.copy_(t[0])           # pageable: returns once copied
            else:
                out[name] = t[0].clone()
        return out, [_side(d).record_event() for d in ready]

    return _copier().submit(copy), sum(t.numel() * t.element_size() for _n, t in keep)


def _write(cache: SlotCache, path: Path, copies: list[Future[tuple[dict[str, Tensor], list[Any]]]]) -> None:
    got = [f.result() for f in copies]
    cache.write(path, [h for h, _ev in got], [e for _h, ev in got for e in ev])


@functools.cache
def _side(device: torch.device) -> torch.cuda.Stream:
    return torch.cuda.Stream(device=device)


class Lookup:
    """One model's slots of docs at one stride through the slot cache; ``hits`` / ``misses`` count docs."""

    def __init__(self, adapter: ModelAdapter, stride: int) -> None:
        self.adapter, self.stride = adapter, int(stride)
        self.sharded = plan_of(adapter) is not None
        self.cache = SlotCache(adapter, stride)
        if self.sharded:            # the whole receiver's entries (TP 1's key and layout)
            self.cache.adapter = WholeView(adapter)  # type: ignore[assignment]
        self._ahead: dict[Path, Future[Any]] = {}
        self.hits = self.misses = 0

    def _agreed(self, hit: bool) -> bool:
        """A sharded receiver's hit only when every rank read the entry (collective); ``hit`` otherwise."""
        return bool(tp.agree_min(int(hit))) if self.sharded else hit

    def prefetch(self, ids: Sequence[int], chunk: int | None = None) -> None:
        path = self.cache.path(ids)
        if path not in self._ahead:
            self._ahead[path] = _reader().submit(self._open, path, chunk)

    def _open(self, path: Path, chunk: int | None) -> tuple[int, dict[str, tuple[int, int]], int, Any] | None:
        writing = _IN_FLIGHT.get(path)
        if writing is not None:          # written by this process: wait for it (cheaper than a prefill)
            writing[0].result()
        head = self.cache.header(path)
        if head is None:
            return None
        rows, layout = head
        per = rows if chunk is None else -(-chunk // self.stride)
        try:
            return rows, layout, per, self.cache.read(path, layout, 0, min(per, rows))
        except OSError:
            return None

    def _tokens(self, slots: Slots, ids: Sequence[int], row0: int) -> Slots:
        """``slots`` with the source's token features attached when switched on (never stored in the slot cache)."""
        if tokfeat.kind_of(self.adapter) is None:
            return slots
        return tokfeat.attach(slots, self.adapter, torch.tensor([list(ids)], dtype=torch.long),
                              start=row0 * self.stride, stride=self.stride)

    def pieces(self, ids: Sequence[int], chunk: int | None = None) -> Iterator[Slots]:
        """The doc's slots in pieces of ``chunk`` tokens (None = one piece), read or captured + written."""
        got = self._pieces(ids, chunk)
        return got if tokfeat.kind_of(self.adapter) is None else self._token_pieces(got, ids)

    def _token_pieces(self, got: Iterator[Slots], ids: Sequence[int]) -> Iterator[Slots]:
        row0 = 0
        for piece in got:
            rows = n_rows_of(piece)
            box = [self._tokens(piece, ids, row0)]
            del piece
            row0 += rows
            yield box.pop()

    def _pieces(self, ids: Sequence[int], chunk: int | None = None) -> Iterator[Slots]:
        """:meth:`pieces` without token features (what the slot cache holds)."""
        path = self.cache.path(ids)
        got = (self._ahead.pop(path, None) or _reader().submit(self._open, path, chunk)).result()
        if self._agreed(got is not None):
            self.hits += 1
            return self._read(path, ids, chunk, *got)
        self.misses += 1
        return self._capture(path, ids, chunk)

    def _read(self, path: Path, ids: Sequence[int], chunk: int | None, rows: int, layout: dict[str, tuple[int, int]],
              per: int, first: Any) -> Iterator[Slots]:
        box, r0 = [first], 0          # the frame never holds a piece across a yield
        while True:
            r1 = min(rows, r0 + per)
            nxt = _reader().submit(self.cache.read, path, layout, r1, min(rows, r1 + per)) if r1 < rows else None
            yield self.cache.to_slots(box.pop())
            if nxt is None:
                return
            try:
                box = [nxt.result()]
            except OSError:           # evicted (or torn) between pieces
                box = []
            if not self._agreed(bool(box)):
                box.clear()
                yield from itertools.islice(self._capture(path, ids, chunk), r1 // per, None)
                return
            r0 = r1

    def _capture(self, path: Path, ids: Sequence[int], chunk: int | None) -> Iterator[Slots]:
        t = torch.tensor([list(ids)], dtype=torch.long, device=self.adapter.input_device)
        kept = []
        for piece in self.adapter.capture_chunks(t, stride=self.stride, chunk=chunk or len(ids)):
            piece = gather_slots(self.adapter, piece)
            if tp.is_main:
                # a piece's GPU slots stay referenced until copied: wait for the previous one, so at most two are held
                if kept:
                    kept[-1][0].result()
                kept.append(_host(piece))
            box = [piece]
            del piece
            yield box.pop()
        self.put(path, kept)

    def slots(self, docs: Sequence[Doc]) -> list[Slots]:
        """Whole-doc slots of ``docs`` (equal lengths); the misses share one prefill; token features attached."""
        return [self._tokens(sl, d.ids, 0) for sl, d in zip(self._slots(docs), docs, strict=True)]

    def _slots(self, docs: Sequence[Doc]) -> list[Slots]:
        got: list[Slots | None] = []
        for d in docs:
            path = self.cache.path(d.ids)
            hit = (self._ahead.pop(path, None) or _reader().submit(self._open, path, None)).result()
            if not self._agreed(hit is not None):
                hit = None
            got.append(None if hit is None else next(self._read(path, d.ids, None, *hit)))
        miss = [k for k, g in enumerate(got) if g is None]
        self.hits += len(docs) - len(miss)
        self.misses += len(miss)
        if miss:
            fresh = doc_slots(self.adapter, torch.tensor([list(docs[k].ids) for k in miss]), stride=self.stride)
            for n, k in enumerate(miss):
                got[k] = row(fresh, n)
                if tp.is_main:
                    self.put(self.cache.path(docs[k].ids), [_host(got[k])])  # type: ignore[arg-type]
        return got  # type: ignore[return-value]

    def slots_split(self, docs: Sequence[Doc]) -> list[Slots]:
        """:meth:`_slots_split` with token features attached."""
        return [self._tokens(sl, d.ids, 0) for sl, d in zip(self._slots_split(docs), docs, strict=True)]

    def _slots_split(self, docs: Sequence[Doc]) -> list[Slots]:
        """:meth:`slots` of a replicated adapter on every TP rank (collective), the n-th miss prefilled by
        rank ``n % world`` and broadcast; bitwise the same as every rank prefilling."""
        got: list[Slots | None] = []
        for d in docs:
            path = self.cache.path(d.ids)
            hit = (self._ahead.pop(path, None) or _reader().submit(self._open, path, None)).result()
            if not tp.agree_min(int(hit is not None)):
                hit = None
            got.append(None if hit is None else next(self._read(path, d.ids, None, *hit)))
        miss = [k for k, g in enumerate(got) if g is None]
        self.hits += len(docs) - len(miss)
        self.misses += len(miss)
        chunks = [tp.agree_min(capture_chunk([self.adapter], (1, len(docs[k].ids)), self.stride)) for k in miss]
        mine = {k: {s: [None if t is None else t.contiguous() for t in per]     # contiguous for the broadcast
                    for s, per in doc_slots(self.adapter, torch.tensor([list(docs[k].ids)]),
                                            stride=self.stride, chunk=chunks[n]).items()}
                for n, k in enumerate(miss) if n % tp.world == tp.rank}
        dev = tp.device()
        for n, k in enumerate(miss):
            owner = n % tp.world
            spec = tp.agree_obj({s: [None if t is None else (tuple(t.shape), t.dtype) for t in per]
                                 for s, per in mine[k].items()} if owner == tp.rank else None, src=owner)
            here = mine.pop(k, None)
            if here is None:
                here = {s: [None if sd is None else torch.empty(sd[0], dtype=sd[1], device=dev) for sd in per]
                        for s, per in spec.items()}
            for per in here.values():
                for t in per:
                    if t is not None:
                        tp.broadcast(t, src=owner)
            got[k] = here
            if tp.is_main:
                self.put(self.cache.path(docs[k].ids), [_host(here)])
        return got  # type: ignore[return-value]

    def put(self, path: Path, host: list[tuple[Future[Any], int]]) -> None:
        """Hand one doc's host pieces to the background writer, throttled by ``HOST_SHARE``; rank 0 only."""
        if not tp.is_main:
            return
        if not self.cache.enabled:
            for f, _n in host:
                f.result()
            return
        nbytes = sum(n for _f, n in host)
        for f, _n in host:   # wait for this doc's host copies so the next doc never prefills beside its GPU slots
            f.result()
        for p in [p for p, (f, _n) in _IN_FLIGHT.items() if f.done()]:
            del _IN_FLIGHT[p]
        # at most MAX_IN_FLIGHT docs queued: queued docs keep their GPU slots alive
        while _IN_FLIGHT and (len(_IN_FLIGHT) >= MAX_IN_FLIGHT or sum(n for _f, n in _IN_FLIGHT.values()) + nbytes
                              > HOST_SHARE * free_bytes(torch.device("cpu"))):
            _IN_FLIGHT.pop(next(iter(_IN_FLIGHT)))[0].result()
        _IN_FLIGHT[path] = (_slot_writer().submit(_write, self.cache, path, [f for f, _n in host]), nbytes)


def n_rows_of(slots: Slots) -> int:
    """Rows (T') of the first slot tensor of a batch-1 piece."""
    return next(int(t.shape[1]) for per in slots.values() for t in per if t is not None)


def row(slots: Slots, b: int) -> Slots:
    """Batch row ``b`` of slots ([1, T, w] per layer)."""
    return {s: [None if t is None else t[b:b + 1] for t in per] for s, per in slots.items()}


def free_device_memory() -> None:
    """Release the captured doc's GPU memory before the next doc."""
    if torch.cuda.is_available():
        sync_all()
        torch.cuda.empty_cache()


def _batches(docs: Sequence[Doc], start: int, every: int, per_forward: int, *,
             same_length: bool = True) -> Iterator[tuple[int, int]]:
    """[i, j) runs of consecutive equal-length docs, at most ``per_forward`` long, never crossing a checkpoint."""
    i = start
    while i < len(docs):
        j = i + 1
        while (j < len(docs) and j - i < per_forward and j % every != 0
               and (not same_length or len(docs[j].ids) == len(docs[i].ids))):
            j += 1
        yield i, j
        i = j


def docs_per_forward(speed: SpeedConfig) -> int:
    """``speed.capture_docs_per_forward`` (``"auto"`` = 1); sizing only, the sums are the same."""
    return 1 if speed.capture_docs_per_forward == "auto" else int(speed.capture_docs_per_forward)


def _snapshot(tensors: Mapping[str, Tensor], into: dict[str, Tensor] | None) -> dict[str, Tensor]:
    """Host copies of ``tensors`` in the reusable buffers ``into`` (pinned for GPU sources)."""
    into = into or {}
    for k, t in tensors.items():
        into[k] = host_copy(t, pin=t.is_cuda, into=into.get(k))
    return into


def _split_source(src: ModelAdapter, tgt: ModelAdapter, docs: Sequence[Doc], stride: int) -> bool:
    """Whether :func:`capture_moments` splits the source's prefills over the TP ranks (collective)."""
    if not (tp.active and plan_of(tgt) is not None and plan_of(src) is None and docs
            and paths.tp_split_source()):
        return False
    rows = max(-(-len(d.ids) // stride) for d in docs)
    need = tp.world * src.capture_bytes()[0] * rows
    return bool(tp.agree_min(int(need <= SPLIT_SHARE * available_bytes(tp.device()))))


def capture_moments(src: ModelAdapter, tgt: ModelAdapter, docs: DocSet, route: Routing,
                    groups: tuple[FeatureGroup, ...], *, stride: int, target_cov: bool, ckpt: Checkpoint,
                    speed: SpeedConfig, log: Callable[[str], None],
                    save: Callable[[Moments], object] | None = None, keep: bool = True) -> Moments | None:
    """Moments of ``docs.train`` (or held-out docs), resuming from and checkpointing to ``ckpt``; ``save`` is handed to
    the background writer. Under TP: whole-receiver moments, rank 0 writes; without ``keep`` other ranks return None."""
    train = docs.train
    every = int(speed.moments_checkpoint_docs) or max(1, len(train))   # 0: no mid-pass checkpoint
    per_forward = docs_per_forward(speed)
    tgt_cache = full_cache(tgt)
    need = accumulator_bytes(groups, route, tgt_cache, target_cov=target_cov)
    longest = max((len(d.ids) for d in train), default=0)
    reserve = (capture_reserve((src, tgt), longest, stride, groups, route, tgt_cache)
               if speed.moments_gpu_shard else 0)
    plan = plan_for(speed, groups, route, tgt_cache, target_cov=target_cov, reserve=reserve)
    cols = None
    if plan.whole:
        dev = torch.device(plan.pieces[0].device)
        cols = product_columns(dev, need, product_bytes(groups, route, tgt_cache), max(g.n_features for g in groups))
    acc = MomentAccumulator(groups, route, tgt_cache, target_cov=target_cov, plan=plan, cols=cols,
                            batch_docs=speed.moments_batch_docs, max_rows=-(-longest // stride))
    log(f"stage-1 capture: moment sums {plan.describe()}")
    if cols is not None:
        log(f"stage-1 capture: moment products in blocks of {cols} columns (the whole ones do not fit beside the sums)")
    start = 0
    got = ckpt.load(CKPT_NAME)
    if got is not None:
        tensors, state = got
        if state.get("docs_sha") != docs.sha or state.get("stride") != stride:
            raise ValueError(f"moment checkpoint of other docs / stride ({state.get('docs_sha')}, "
                             f"{state.get('stride')}) under the same job key")
        acc.load_state(tensors, state)
        start = int(state["docs_done"])  # type: ignore[arg-type]
        log(f"stage-1 capture resumed after {start}/{len(train)} docs")
        del tensors, got
    if plan_of(tgt) is not None and tp.agree_min(start) != -tp.agree_min(-start):
        raise RuntimeError(f"tensor-parallel ranks restored moment checkpoints of different docs (this rank: {start})")
    t0 = time.time()
    snap: dict[str, Tensor] | None = None
    pending: Future[Any] | None = None
    logged_batch = False
    looks = (Lookup(src, stride), Lookup(tgt, stride))
    split = _split_source(src, tgt, train[start:], stride)
    group = max(per_forward, tp.world) if split else per_forward
    if split:
        log(f"stage-1 capture: source prefills split over {tp.world} ranks")
    try:
        for i, j in _batches(train, start, every, group, same_length=not split):
            for d in train[i:j] if i == start else ():
                for lk in looks:
                    lk.prefetch(d.ids)
            for d in train[j:j + group]:
                for lk in looks:
                    lk.prefetch(d.ids)
            if not split:
                s_rows, t_rows = (lk.slots(train[i:j]) for lk in looks)
                for s_slots, t_slots in zip(s_rows, t_rows, strict=True):
                    acc.add(s_slots, t_slots)
                del s_rows, t_rows, s_slots, t_slots
            else:
                s_rows = looks[0].slots_split(train[i:j])
                for a, b in _batches(train[:j], i, every, per_forward):
                    t_rows = looks[1].slots(train[a:b])
                    for s_slots, t_slots in zip(s_rows[a - i:b - i], t_rows, strict=True):
                        acc.add(s_slots, t_slots)
                    del t_rows, s_slots, t_slots
                del s_rows
            free_device_memory()
            if j // 10 > i // 10 or j == len(train):
                log(f"stage-1 capture {j}/{len(train)} docs, {time.time() - t0:.0f}s (slot cache hits: source "
                    f"{looks[0].hits}, receiver {looks[1].hits})")
            if j % every == 0 and j < len(train):
                acc.flush()           # every rank: K-doc adds cut at the same docs (replicated sums stay identical)
            if j % every == 0 and j < len(train) and (tp.is_main or not acc.whole):
                if pending is not None:
                    pending.result()
                host = _host_state(acc, snap)
                if tp.is_main:
                    snap = host
                    pending = _writer().submit(ckpt.save, CKPT_NAME, snap,     # awaited here, not by join_writes
                                               {"n": dict(acc.n), "docs_done": j, "docs_sha": docs.sha,
                                                "stride": stride})
            if j // 10 > i // 10 and acc.batched > 1 and not logged_batch:
                logged_batch = True
                log(f"stage-1 capture: {acc.batched} docs per add into the host-resident moment sums")
    finally:
        if pending is not None:
            pending.result()
    if acc.whole:
        m = acc.result(docs_sha=docs.sha, stride=stride, n_docs=len(train))
        if save is not None and tp.is_main:
            # host sums nobody adds to: written as they are (a snapshot would be a second whole host copy)
            snap = None if not keep and acc.device.type == "cpu" else _snapshot(acc.state()[0], snap)
            write_behind(save, m if snap is None else with_tensors(m, snap))
        return m
    # sharded: gather the whole tensors onto the host, then choose the solve device as a reload would
    host = acc.gather("cpu", main_only=not keep, into=snap if tp.is_main else None, release=True)
    snap = None
    if host is None:
        return None
    m = acc.moments(host, docs_sha=docs.sha, stride=stride, n_docs=len(train))
    if save is not None and tp.is_main:
        write_behind(save, m)
    if not keep:
        return m
    free_device_memory()
    dev = moments_device(speed, need)
    if dev.type == "cpu":
        return m
    tensors = {k: v.to(dev) for k, v in host.items()}
    del host
    return acc.moments(tensors, docs_sha=docs.sha, stride=stride, n_docs=len(train))


def _host_state(acc: MomentAccumulator, into: dict[str, Tensor] | None) -> dict[str, Tensor] | None:
    """Host snapshot of ``acc``'s whole tensors for a checkpoint (sharded: gathered onto rank 0; None elsewhere)."""
    if acc.whole:
        return _snapshot(acc.state()[0], into)
    return acc.gather("cpu", main_only=True, into=into)


# ------------------------------------------------------------------------------------------------- rwridge captures
class HotCaptureSet:
    """Per-doc rwridge captures on hot disk: [T', w] bf16 slots and ``mass`` [L, heads, T'] fp32."""

    def __init__(self, root: Path, doc_ids: Sequence[str], n_layers: tuple[int, int]) -> None:
        self.root = Path(root)
        self._ids = tuple(doc_ids)
        self._n_layers = n_layers

    def __len__(self) -> int:
        return len(self._ids)

    def __iter__(self) -> Iterator[int]:
        return iter(range(len(self._ids)))

    def doc_ids(self) -> tuple[str, ...]:
        return self._ids

    def path(self, i: int) -> Path:
        return self.root / f"doc{i:06d}.safetensors"

    def _load(self, i: int) -> dict[str, Tensor]:
        tensors, meta = atomic.load_safetensors(self.path(i))
        if meta.get("doc_id") != self._ids[i]:
            raise ValueError(f"{self.path(i)}: doc id {meta.get('doc_id')!r} != {self._ids[i]!r}")
        return tensors

    def _slots(self, i: int, side: str) -> Slots:
        n_layers = self._n_layers[0 if side == "src" else 1]
        out: Slots = {}
        for name, t in self._load(i).items():
            parts = name.split(".")
            if parts[0] != side:
                continue
            per = out.setdefault(parts[1], [None] * n_layers)
            per[int(parts[2])] = t[None]
        return out

    def source(self, i: int) -> Slots:
        return self._slots(i, "src")

    def target(self, i: int) -> Slots:
        return self._slots(i, "tgt")

    def attention_mass(self, i: int) -> Tensor:
        return self._load(i)["mass"]


def capture_set(src: ModelAdapter, tgt: ModelAdapter, docs: DocSet, *, stride: int, query_every: int, min_gap: int,
                sinks: int, speed: SpeedConfig, log: Callable[[str], None]) -> HotCaptureSet:
    """rwridge's per-doc captures of ``docs.train``, written atomically doc by doc (a re-run skips docs on disk)."""
    payload = {"format": CAPTURE_FORMAT, "source": src.spec.identity(), "receiver": tgt.spec.identity(),
               "docs_sha": docs.sha, "stride": stride, "query_every": query_every, "min_gap": min_gap,
               "sinks": sinks}
    root = paths.captures_dir() / h16(payload)
    root.mkdir(parents=True, exist_ok=True)
    header = root / "header.json"
    if not header.exists() and tp.is_main:
        atomic.write_json_atomic(header, payload)
    cs = HotCaptureSet(root, [d.id for d in docs.train], (src.cache.n_layers, tgt.cache.n_layers))
    todo = [i for i in cs if not cs.path(i).exists()]
    if tp.active:
        todo = tp.agree_obj(todo)
    if len(todo) < len(cs):
        log(f"rwridge captures: {len(cs) - len(todo)}/{len(cs)} docs already on hot disk")
    t0 = time.time()
    for n_done, i in enumerate(todo, 1):
        ids = torch.tensor([list(docs.train[i].ids)], dtype=torch.long)
        tensors: dict[str, Tensor] = {}
        for side, adapter in (("src", src), ("tgt", tgt)):
            for slot, per in doc_slots(adapter, ids, stride=stride).items():
                for layer, t in enumerate(per):
                    if t is not None:
                        tensors[f"{side}.{slot}.{layer}"] = round_features(t[0]).cpu()
        with torch.no_grad():
            tensors["mass"] = tgt.attention_mass(ids.to(tgt.input_device), query_every=query_every, min_gap=min_gap,
                                                 sinks=sinks, stride=stride,
                                                 query_block=int(speed.rw_query_block)).float().cpu()
        if tp.is_main:
            atomic.save_safetensors_atomic(cs.path(i), tensors, {"doc_id": docs.train[i].id})
        free_device_memory()
        if n_done % 10 == 0 or n_done == len(todo):
            log(f"rwridge captures {n_done}/{len(todo)} docs, {time.time() - t0:.0f}s")
    if tp.active:
        tp.agree_min(0)           # rank 0's files are written before any rank reads them
    return cs
