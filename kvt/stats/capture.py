"""Stage-1 capture with both models resident and no capture store: each train doc is captured on the source and the
receiver (``ModelAdapter.capture_slots``: RoPE-free slots of one prefill at the capture stride, in pieces sized from
free memory by :func:`capture_chunk`) and streamed into a :class:`~kvt.stats.moments.MomentAccumulator`; the moments
are checkpointed every ``SpeedConfig.moments_checkpoint_docs`` docs, so a re-run continues from the last checkpoint
with bit-identical sums (``glm5_map.capture_moments``). Every write of the sums (the checkpoints and the durable stats
file) is a host snapshot (pinned, reused) written by ONE background writer (:func:`write_behind`) while the GPU goes
on: the write + sha256 of tens of GiB would otherwise stall it for ~25-45 s per file. :func:`join_writes` waits for
the durable writes (a failed write raises).

Every model's slots of every doc go through :class:`Lookup` (the per-model slot cache on hot disk,
:mod:`kvt.stats.slot_cache`): a hit reads the slots a prefill wrote earlier (bitwise), prefetched one doc ahead on a
reader thread; a miss prefills and hands host copies (taken on a side stream) to the slot-cache writer. So a model
shared by several pairs, refits, nu sweeps or k selections prefills each doc once. rwridge instead keeps a hot
per-doc :class:`HotCaptureSet` (strided slots of both models + the receiver's retrieval attention mass), resumable
per doc.

Tensor parallelism (``docs/TP.md``): a head-sharded receiver's slots are gathered over the ranks into the WHOLE
receiver's (:mod:`kvt.stats.gather`) as they are captured, so every rank sees TP 1's slots: the slot cache holds TP
1's entries (rank 0 writes them; a hit counts only when every rank read it, since a miss is a sharded prefill every
rank joins), every rank holds the same features of the whole caches and accumulates the moment sums
(:func:`~kvt.stats.moments.plan_for`): whole on its own GPU when they fit (as before), else its 1/world share of them
on its host; sharded sums are gathered onto rank 0's host for each checkpoint and the stats file (rank 0 alone writes
them) and onto every rank when the caller solves from them.
Capture chunk sizes are agreed (:func:`capture_chunk`). The source is replicated: beside a head-sharded receiver its
slot-cache misses are split over the ranks (:meth:`Lookup.slots_split`: rank ``n % world`` prefills the n-th missed
doc of a group of ``world`` docs and broadcasts its slots; bitwise the slots every rank computed before, so the moments
are unchanged; ``KVT_TP_SPLIT_SOURCE=0`` turns it off, as for stage 2).
"""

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
    """Wait for every :func:`write_behind` so far and, with ``slots``, every slot-cache entry in flight (a fit waits
    only for its stats file: entries are best effort and a read of one in flight waits for it); the first failure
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
    """Memory this process can still take on ``device``: ``placement.free_bytes`` plus, on CUDA, what the caching
    allocator holds reserved but unused."""
    if device.type != "cuda":
        return free_bytes(device)
    return free_bytes(device) + torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)


def capture_chunk(adapters: Sequence[ModelAdapter], shape: tuple[int, int], stride: int,
                  held: Sequence[bool] | None = None) -> int:
    """Query tokens per forward when ``adapters`` prefill [B, T] = ``shape`` side by side (the held-out pass runs
    source and receiver in lockstep): T (one forward) when every KV cache (``ModelAdapter.cache_bytes``), its slots at
    ``stride`` and the largest forward's activations (``ModelAdapter.capture_bytes``) fit in ``CAPTURE_SHARE`` of the
    free memory of the devices they use, else as many tokens as fit there, a multiple of ``stride``; never above a
    ``prefill_chunk``. ``held[i]`` False = adapter i's slots are consumed piece by piece (the held-out pass's receiver):
    only one chunk of them is resident, so they cost per chunk token, not per doc token (default: every adapter's
    slots held for the whole doc, as ``doc_slots`` joins them). A per-doc count for a 32k Gemma-31B receiver at stride
    1 (~49 GB) left no room on a 141 GB H200 and fell to 1-token forwards (2026-10-23).
    Sizing only: a chunked prefill is the same causal attention on the growing cache (float noise). With a
    head-sharded adapter: the minimum over ranks (collective)."""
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
    """RoPE-free slots of positions 0, stride, ... of unpadded ``ids`` [B, T] (``ModelAdapter.capture_slots``, the
    prefill chunked by ``chunk``, default :func:`capture_chunk`); a head-sharded receiver's gathered into the whole
    receiver's."""
    if chunk is None:
        chunk = capture_chunk([adapter], tuple(ids.shape), stride)
    with torch.no_grad():
        return gather_slots(adapter, adapter.capture_slots(ids.to(adapter.input_device), stride=stride, chunk=chunk))


@functools.cache
def _reader() -> ThreadPoolExecutor:
    """The one thread that reads slot-cache entries ahead of their use."""
    return ThreadPoolExecutor(max_workers=1, thread_name_prefix="kvt-slot-prefetch")


_IN_FLIGHT: dict[Path, tuple[Future[Any], int]] = {}   # slot-cache writes handed to the writer: path -> (future, bytes)


@functools.cache
def _slot_writer() -> ThreadPoolExecutor:
    """The one writer of slot-cache entries: apart from :func:`write_behind`, so a stats file never queues behind
    them."""
    return ThreadPoolExecutor(max_workers=1, thread_name_prefix="kvt-slot-writer")


@functools.cache
def _copier() -> ThreadPoolExecutor:
    """The one thread that makes the host copies of fresh slots for the slot cache, off the compute thread."""
    return ThreadPoolExecutor(max_workers=1, thread_name_prefix="kvt-slot-copy")


MAX_IN_FLIGHT = 2           # docs whose slot-cache writes may be queued at once (their GPU slots stay held)


def _host(slots: Slots) -> tuple[Future[tuple[dict[str, Tensor], list[Any]]], int]:
    """(future of the host copies ``<slot>.<layer>`` -> [rows, width] of one doc's slots [1, rows, width] and the CUDA
    events that mark them done, their bytes). The copies run on a side stream of each GPU after the work queued so
    far, so the compute stream never waits; the slots stay referenced until they are copied. Pageable buffers, faulted
    in first (a copy into touched memory runs at full speed): pinning on another thread stalls the compute thread's
    CUDA calls (``reldepth_ridge._Spill``)."""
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
    """One model's slots of docs at one stride through the slot cache (module doc): :meth:`slots` (whole docs, train
    capture) and :meth:`pieces` (lockstep pieces, held-out pass); :meth:`prefetch` starts reading a doc's first
    piece on the reader thread. ``hits`` / ``misses`` count docs. A head-sharded receiver's slots are the whole
    receiver's (module doc)."""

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
        per = rows if chunk is None else -(-chunk // self.stride)       # the rows of one capture piece
        try:
            return rows, layout, per, self.cache.read(path, layout, 0, min(per, rows))
        except OSError:
            return None

    def _tokens(self, slots: Slots, ids: Sequence[int], row0: int) -> Slots:
        """``slots`` (rows ``row0``.. of a doc at this stride) with the source's token features when switched on
        (``kvt.maps.tokfeat``; computed from the ids, never stored in the slot cache)."""
        if tokfeat.kind_of(self.adapter) is None:
            return slots
        return tokfeat.attach(slots, self.adapter, torch.tensor([list(ids)], dtype=torch.long),
                              start=row0 * self.stride, stride=self.stride)

    def pieces(self, ids: Sequence[int], chunk: int | None = None) -> Iterator[Slots]:
        """The doc's slots in pieces of ``chunk`` tokens (None = one piece): read from its entry, else captured
        (``ModelAdapter.capture_chunks``) and written as a new entry once every piece has been produced; token
        features attached to each piece (:meth:`_tokens`)."""
        got = self._pieces(ids, chunk)       # the hit / miss is decided here, as before (collective when sharded)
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
        box, r0 = [first], 0          # the frame never holds a piece across a yield (its memory frees with its use)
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
            if not self._agreed(bool(box)):   # a miss from here on (a sharded receiver's ranks all together)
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
                # a piece's GPU slots stay referenced until its host copy ran: wait for the one before, so at most
                # this piece and the last are held (a lagging copier kept every gathered piece of a 32k doc on rank 0,
                # 8 GiB each for 4B -> 27B at 8192 tokens: OOM on GPU 0 only, 2026-10-24)
                if kept:
                    kept[-1][0].result()
                kept.append(_host(piece))
            box = [piece]
            del piece
            yield box.pop()
        self.put(path, kept)

    def slots(self, docs: Sequence[Doc]) -> list[Slots]:
        """Whole-doc slots of ``docs`` (equal lengths); the misses share one prefill (:func:`doc_slots`); token
        features attached (:meth:`_tokens`)."""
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
                if tp.is_main:      # rank 0 alone writes (:meth:`put`): no host copies on the other ranks
                    self.put(self.cache.path(docs[k].ids), [_host(got[k])])  # type: ignore[arg-type]
        return got  # type: ignore[return-value]

    def slots_split(self, docs: Sequence[Doc]) -> list[Slots]:
        """:meth:`_slots_split` with token features attached (:meth:`_tokens`; from the ids on every rank)."""
        return [self._tokens(sl, d.ids, 0) for sl, d in zip(self._slots_split(docs), docs, strict=True)]

    def _slots_split(self, docs: Sequence[Doc]) -> list[Slots]:
        """:meth:`slots` of a REPLICATED adapter on every rank of a tensor-parallel group (collective), the misses
        split over the ranks: hits are read on every rank (a hit only when every rank read it); the n-th missed doc is
        prefilled at batch 1 by rank ``n % world`` alone (chunk agreed over the ranks) and its slots broadcast from
        there. Bitwise what every rank prefilled itself before (the same replicated model, ids, batch and chunk; the
        inference forward is deterministic), so the moments do not change; ``len(docs)`` = world shares the
        prefills. Rank 0 writes every miss to the slot cache (TP 1's entries)."""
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
        mine = {k: {s: [None if t is None else t.contiguous() for t in per]     # contiguous for the broadcast (the
                    for s, per in doc_slots(self.adapter, torch.tensor([list(docs[k].ids)]),   # moments copy the
                                            stride=self.stride, chunk=chunks[n]).items()}     # features anyway)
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
        """Hand one doc's host pieces (:func:`_host`) to the background writer, first waiting for earlier slot writes
        while those in flight would hold more than ``HOST_SHARE`` of the host's free memory. Tensor parallel: rank 0
        only (every rank holds the same slots). Slot cache switched off (``KVT_SLOT_CACHE=off``): the copies are
        awaited (the GPU slots are released as before) and nothing is written."""
        if not tp.is_main:
            return
        if not self.cache.enabled:
            for f, _n in host:
                f.result()
            return
        nbytes = sum(n for _f, n in host)
        for f, _n in host:   # the doc's GPU slots stay referenced until their host copies ran: wait for them, so the
            f.result()       # next doc never prefills beside them (stride-1 held-out slots of 2B -> 9B: ~20 GiB per doc)
        for p in [p for p, (f, _n) in _IN_FLIGHT.items() if f.done()]:
            del _IN_FLIGHT[p]
        # also at most MAX_IN_FLIGHT docs queued: a doc's GPU slots stay referenced until its host copy runs on the
        # writer thread, so a writer behind a busy disk held ~1.5 GB of GPU slots per queued doc (Qwen3.5 2B -> 9B
        # held-out pass OOM on an 80 GB H100, 2026-10-22)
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
        sync_all()  # features were copied off the model GPUs; finish before their memory is released
        torch.cuda.empty_cache()


def _batches(docs: Sequence[Doc], start: int, every: int, per_forward: int, *,
             same_length: bool = True) -> Iterator[tuple[int, int]]:
    """[i, j) runs of consecutive equal-length docs (any lengths: ``same_length=False``), at most ``per_forward``
    long, never crossing a checkpoint boundary (multiples of ``every``), from doc ``start``."""
    i = start
    while i < len(docs):
        j = i + 1
        while (j < len(docs) and j - i < per_forward and j % every != 0
               and (not same_length or len(docs[j].ids) == len(docs[i].ids))):
            j += 1
        yield i, j
        i = j


def docs_per_forward(speed: SpeedConfig) -> int:
    """``speed.capture_docs_per_forward``; ``"auto"`` = 1: the 32k prefill is compute-bound, so two docs per forward
    measured exactly 2x one doc on an H200 while adding a second doc's memory. Sizing only: batched docs give the same
    sums (each doc's rows are still added on their own, in doc order)."""
    return 1 if speed.capture_docs_per_forward == "auto" else int(speed.capture_docs_per_forward)


def _snapshot(tensors: Mapping[str, Tensor], into: dict[str, Tensor] | None) -> dict[str, Tensor]:
    """Host copies of ``tensors`` in the buffers ``into`` (allocated on first use; pinned for GPU sources, so the copy
    runs at DMA speed)."""
    into = into or {}
    for k, t in tensors.items():
        into[k] = host_copy(t, pin=t.is_cuda, into=into.get(k))
    return into


def _split_source(src: ModelAdapter, tgt: ModelAdapter, docs: Sequence[Doc], stride: int) -> bool:
    """Whether :func:`capture_moments` splits the source's prefills over the ranks (:meth:`Lookup.slots_split`): a
    replicated source beside a head-sharded receiver, ``KVT_TP_SPLIT_SOURCE`` not ``"0"``, and ``world`` docs of
    source slots within ``SPLIT_SHARE`` of every rank's free device memory (agreed: collective)."""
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
    """Moments of ``docs.train`` (held-out docs: the held-out pass), each model's slots of each doc through the slot
    cache (:class:`Lookup`, the next batch prefetched while this one computes). Resumes from
    ``ckpt`` (name ``"moments"``, state ``{"docs_done", "n", "docs_sha", "stride"}``) and saves every
    ``speed.moments_checkpoint_docs`` docs in the background (module doc); not after the last doc: ``save`` = the
    durable write of the result, handed to the background writer with a host snapshot (in the checkpoint buffers), so
    the caller's solves overlap it (:func:`join_writes`). Returns once every checkpoint save has finished (a failed
    save raises). Consecutive equal-length docs share one forward, up to :func:`docs_per_forward`. A head-sharded
    ``tgt``: the moments of the whole receiver on every rank; rank 0 saves and writes (module doc).

    The sums' layout is :func:`~kvt.stats.moments.plan_for` (``SpeedConfig.moments_shard`` /
    ``moments_gpu_shard``): sharded, each rank (or GPU) accumulates its pieces and the whole tensors are gathered for
    checkpoints (sent to rank 0's host) and at the end onto the host, each piece freed once gathered (rank 0: into
    the checkpoint buffers): ``keep`` = on every rank, then moved to :func:`moments_device` chosen with no sums left
    on a GPU (the choice a reload of the stats file makes), else rank 0's host copy only (the durable write; the
    other ranks return None). A whole layout on the host without ``keep``: ``save`` writes the sums themselves (no
    snapshot copy; the caller must not add to them). ``kvt.fit.moments`` captures without ``keep`` and solves from
    the written file (mapped)."""
    every = int(speed.moments_checkpoint_docs)
    if every < 1:
        raise ValueError("moments_checkpoint_docs must be >= 1")
    train = docs.train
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
            for d in train[j:j + group]:                      # read while this batch computes
                for lk in looks:
                    lk.prefetch(d.ids)
            if not split:
                s_rows, t_rows = (lk.slots(train[i:j]) for lk in looks)
                for s_slots, t_slots in zip(s_rows, t_rows, strict=True):
                    acc.add(s_slots, t_slots)
                del s_rows, t_rows, s_slots, t_slots
            else:                                             # the group's source slots, then the receiver per batch
                s_rows = looks[0].slots_split(train[i:j])
                for a, b in _batches(train[:j], i, every, per_forward):
                    t_rows = looks[1].slots(train[a:b])
                    for s_slots, t_slots in zip(s_rows[a - i:b - i], t_rows, strict=True):
                        acc.add(s_slots, t_slots)
                    del t_rows, s_slots, t_slots
                del s_rows
            free_device_memory()
            if j // 10 > i // 10 or j == len(train):      # about every 10 docs
                log(f"stage-1 capture {j}/{len(train)} docs, {time.time() - t0:.0f}s (slot cache hits: source "
                    f"{looks[0].hits}, receiver {looks[1].hits})")
            if j % every == 0 and j < len(train):
                acc.flush()           # every rank: K-doc adds cut at the same docs (replicated sums stay identical)
            if j % every == 0 and j < len(train) and (tp.is_main or not acc.whole):
                if pending is not None:
                    pending.result()                       # the snapshot buffers are free again
                host = _host_state(acc, snap)              # collective for sharded sums
                if tp.is_main:
                    snap = host
                    pending = _writer().submit(ckpt.save, CKPT_NAME, snap,     # awaited here, not by join_writes
                                               {"n": dict(acc.n), "docs_done": j, "docs_sha": docs.sha,
                                                "stride": stride})
            if j // 10 > i // 10 and acc.batched > 1 and not logged_batch:
                logged_batch = True
                log(f"stage-1 capture: {acc.batched} docs per add into the host-resident moment sums")
    finally:                                                 # also on a crash: the last checkpoint lands
        if pending is not None:
            pending.result()
    if acc.whole:
        m = acc.result(docs_sha=docs.sha, stride=stride, n_docs=len(train))
        if save is not None and tp.is_main:
            # host sums the caller does not keep (nobody adds to them any more): written as they are; a snapshot
            # would be a SECOND whole host copy (TP 1, E4B -> 31B type bands: 2 x 225-250 GB on a 503 GB host)
            snap = None if not keep and acc.device.type == "cpu" else _snapshot(acc.state()[0], snap)
            write_behind(save, m if snap is None else with_tensors(m, snap))
        return m
    # sharded: the whole tensors onto the host (rank 0: into the checkpoint buffers; every rank with ``keep``), each
    # piece freed once copied / sent; then the GPU pieces are gone, so the solve device is chosen as a reload chooses
    host = acc.gather("cpu", main_only=not keep, into=snap if tp.is_main else None, release=True)
    snap = None
    if host is None:
        return None
    m = acc.moments(host, docs_sha=docs.sha, stride=stride, n_docs=len(train))
    if save is not None and tp.is_main:      # fresh host tensors nobody mutates: written as they are
        write_behind(save, m)
    if not keep:
        return m
    free_device_memory()
    dev = moments_device(speed, need)        # as kvt.fit.moments' reload: models resident, no sums on a GPU
    if dev.type == "cpu":
        return m
    tensors = {k: v.to(dev) for k, v in host.items()}
    del host
    return acc.moments(tensors, docs_sha=docs.sha, stride=stride, n_docs=len(train))


def _host_state(acc: MomentAccumulator, into: dict[str, Tensor] | None) -> dict[str, Tensor] | None:
    """Host snapshot of ``acc``'s whole tensors for a checkpoint, in the buffers ``into``: the whole layout's copied
    (rank 0 only calls it), a sharded layout's gathered onto rank 0's host (collective; None on the other ranks)."""
    if acc.whole:
        return _snapshot(acc.state()[0], into)
    return acc.gather("cpu", main_only=True, into=into)


# ------------------------------------------------------------------------------------------------- rwridge captures
class HotCaptureSet:
    """Per-doc captures on hot disk (:class:`kvt.stats.base.CaptureSet`): ``<root>/doc<i>.safetensors`` holds
    ``src.<slot>.<layer>`` / ``tgt.<slot>.<layer>`` [T', w] bf16 (stride-subsampled, RoPE-free; bf16 = the stage-1
    feature rounding) and ``mass`` [L, heads, T'] fp32, metadata ``{"doc_id"}``; ``header.json`` names the payload
    the directory is keyed by."""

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
    """rwridge's per-doc captures of ``docs.train`` under ``paths.captures_dir()/<h16 of (identities, docs sha,
    stride, query geometry)>``: written atomically doc by doc (a re-run skips docs already on disk). The mass is the
    receiver's ``attention_mass`` of the same doc on the same stride grid (``speed.rw_query_block`` queries per
    softmax block, a memory bound only). Tensor parallel: rank 0's to-do list, whole-receiver slots and mass on every
    rank, rank 0 writes, and every rank returns once its writes are done."""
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
