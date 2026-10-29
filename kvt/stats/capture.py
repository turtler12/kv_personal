"""Stage-1 capture with both models resident: each train doc's RoPE-free slots (source and receiver) stream into a
:class:`~kvt.stats.moments.MomentAccumulator`, checkpointed so a re-run resumes with bit-identical sums.

Durable writes run on one background writer (:func:`write_behind`, :func:`join_writes`). Under TP every rank sees the
whole receiver's slots (gathered) and rank 0 alone writes; see docs/TP.md."""

from __future__ import annotations

import functools
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any

import torch
from torch import Tensor

from kvt import paths
from kvt.config.schema import SpeedConfig
from kvt.data.base import Doc, DocSet
from kvt.dist import tp
from kvt.maps import taps, tokfeat
from kvt.models.base import ModelAdapter, Routing, Slots
from kvt.models.placement import free_bytes, host_copy, sync_all
from kvt.stats.base import FeatureGroup, Moments
from kvt.stats.gather import full_cache, gather_slots, plan_of
from kvt.stats.moments import (
    MomentAccumulator,
    accumulator_bytes,
    capture_reserve,
    moments_device,
    plan_for,
    product_bytes,
    product_columns,
    with_tensors,
)
from kvt.store.checkpoint import Checkpoint

CKPT_NAME = "moments"
CAPTURE_SHARE = 0.8    # share of free device memory a capture's caches, slots and activations may take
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


def join_writes() -> None:
    """Wait for every :func:`write_behind` so far; the first failure raises once all have finished."""
    errors = []
    while _PENDING:
        try:
            _PENDING.pop(0).result()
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


class Lookup:
    """One model's slots of docs at one stride (prefilled; token features and context taps attached when switched
    on; with taps the capture runs at stride 1 and keeps every ``stride``-th row)."""

    def __init__(self, adapter: ModelAdapter, stride: int) -> None:
        self.adapter, self.stride = adapter, int(stride)

    def _tokens(self, slots: Slots, ids: Sequence[int], row0: int) -> Slots:
        """``slots`` with the source's token features attached when switched on."""
        if tokfeat.kind_of(self.adapter) is None:
            return slots
        return tokfeat.attach(slots, self.adapter, torch.tensor([list(ids)], dtype=torch.long),
                              start=row0 * self.stride, stride=self.stride)

    def pieces(self, ids: Sequence[int], chunk: int | None = None) -> Iterator[Slots]:
        """The doc's slots in pieces of ``chunk`` tokens (None = one piece; with taps: as memory allows)."""
        if taps.of(self.adapter) is not None:
            return self._tap_pieces(ids, chunk)
        got = self._capture(ids, chunk)
        return got if tokfeat.kind_of(self.adapter) is None else self._token_pieces(got, ids)

    def _tap_pieces(self, ids: Sequence[int], chunk: int | None) -> Iterator[Slots]:
        s = self.stride
        if chunk is None:
            chunk = capture_chunk([self.adapter], (1, len(ids)), 1, held=[False])
        t = torch.tensor([list(ids)], dtype=torch.long)
        stream, start = taps.Stream(self.adapter), 0
        for piece in self._capture(ids, max(s, chunk // s * s), stride=1):
            rows = n_rows_of(piece)
            box = [stream(tokfeat.attach(piece, self.adapter, t, start=start, rows=rows))]
            del piece
            if s > 1:   # the piece starts at a multiple of s: its rows 0, s, ... are the doc's sampled positions
                box[0] = {k: [None if x is None else x[:, ::s].contiguous() for x in per] for k, per in box[0].items()}
            start += rows
            yield box.pop()

    def _token_pieces(self, got: Iterator[Slots], ids: Sequence[int]) -> Iterator[Slots]:
        row0 = 0
        for piece in got:
            rows = n_rows_of(piece)
            box = [self._tokens(piece, ids, row0)]
            del piece
            row0 += rows
            yield box.pop()

    def _capture(self, ids: Sequence[int], chunk: int | None, stride: int | None = None) -> Iterator[Slots]:
        t = torch.tensor([list(ids)], dtype=torch.long, device=self.adapter.input_device)
        for piece in self.adapter.capture_chunks(t, stride=stride or self.stride, chunk=chunk or len(ids)):
            box = [gather_slots(self.adapter, piece)]
            del piece
            yield box.pop()

    def slots(self, docs: Sequence[Doc]) -> list[Slots]:
        """Whole-doc slots of ``docs`` (equal lengths) from one prefill; token features attached."""
        if taps.of(self.adapter) is not None:   # per doc, in stride-1 pieces
            return [joined(list(self._tap_pieces(d.ids, None))) for d in docs]
        fresh = doc_slots(self.adapter, torch.tensor([list(d.ids) for d in docs]), stride=self.stride)
        return [self._tokens(row(fresh, n), d.ids, 0) for n, d in enumerate(docs)]

    def slots_split(self, docs: Sequence[Doc]) -> list[Slots]:
        """:meth:`slots` of a replicated adapter on every TP rank (collective), the n-th doc prefilled by rank
        ``n % world`` and broadcast (bitwise the same as every rank prefilling); token features attached."""
        chunks = [tp.agree_min(capture_chunk([self.adapter], (1, len(d.ids)), self.stride)) for d in docs]
        mine = {k: {s: [None if t is None else t.contiguous() for t in per]     # contiguous for the broadcast
                    for s, per in doc_slots(self.adapter, torch.tensor([list(d.ids)]),
                                            stride=self.stride, chunk=chunks[k]).items()}
                for k, d in enumerate(docs) if k % tp.world == tp.rank}
        dev = tp.device()
        got: list[Slots] = []
        for k in range(len(docs)):
            owner = k % tp.world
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
            got.append(here)
        return [self._tokens(sl, d.ids, 0) for sl, d in zip(got, docs, strict=True)]


def joined(pieces: list[Slots]) -> Slots:
    """Consecutive pieces of one doc joined along T; empties ``pieces``."""
    out = {k: [None if x is None else torch.cat([p[k][i] for p in pieces], dim=1) for i, x in enumerate(per)]
           for k, per in pieces[0].items()}
    pieces.clear()
    return out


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
            and paths.tp_split_source() and taps.of(src) is None):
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
                log(f"stage-1 capture {j}/{len(train)} docs, {time.time() - t0:.0f}s")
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
