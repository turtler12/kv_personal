"""Stage-1 capture: each train doc's RoPE-free slots (source and receiver) stream into a
:class:`~kvt.stats.moments.MomentAccumulator`, checkpointed so a re-run resumes with bit-identical sums. Two-phase pairs
first store the receiver's targets alone (:func:`store_targets`), then add them beside the source's live slots.

Durable writes run on one background writer (:func:`write_behind`, :func:`join_writes`). Under TP every rank sees the
whole receiver's slots (gathered) and rank 0 alone writes; see docs/TP.md."""

from __future__ import annotations

import functools
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from kvt import paths
from kvt.config.keys import plain
from kvt.config.schema import SpeedConfig
from kvt.data.base import Doc, DocSet
from kvt.dist import tp
from kvt.maps import tokfeat
from kvt.maps.stored import SlotStore
from kvt.models.base import CacheSpec, ModelAdapter, Routing, Slots
from kvt.models.placement import free_bytes, host_copy, sync_all
from kvt.stats.base import FeatureGroup, Moments
from kvt.stats.gather import full_cache, gather_slots, plan_of
from kvt.stats.moments import (
    MomentAccumulator,
    accumulator_bytes,
    capture_reserve,
    feeds,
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
    if callable(getattr(adapter, "capture_stride", None)):
        return server_rows(adapter, ids, stride=stride)
    if chunk is None:
        chunk = capture_chunk([adapter], tuple(ids.shape), stride)
    with torch.no_grad():
        return gather_slots(adapter, adapter.capture_slots(ids.to(adapter.input_device), stride=stride, chunk=chunk))


def server_rows(server: Any, ids: Tensor, *, stride: int) -> Slots:
    """:func:`doc_slots` of a vLLM server (``kvt.gen.vllm_source.VllmSource.capture_stride``: rows read during its
    own prefill), one request per batch row."""
    rows = []
    for b in range(int(ids.shape[0])):
        seq = [int(t) for t in ids[b].tolist()]
        got = server.capture_stride(seq, list(range(0, len(seq), stride)))
        rows.append({s: [None if t is None else (t if t.ndim == 3 else t[None]) for t in per]
                     for s, per in got.items()})
    if len(rows) == 1:
        return rows[0]
    return {s: [None if t is None else torch.cat([r[s][i] for r in rows]) for i, t in enumerate(per)]
            for s, per in rows[0].items()}


class Lookup:
    """One model's slots of docs at one stride (prefilled; token features attached when switched on)."""

    def __init__(self, adapter: ModelAdapter, stride: int) -> None:
        self.adapter, self.stride = adapter, int(stride)

    def _tokens(self, slots: Slots, ids: Sequence[int], row0: int) -> Slots:
        """``slots`` with the source's token features attached when switched on."""
        if tokfeat.kind_of(self.adapter) is None:
            return slots
        return tokfeat.attach(slots, self.adapter, torch.tensor([list(ids)], dtype=torch.long),
                              start=row0 * self.stride, stride=self.stride)

    def pieces(self, ids: Sequence[int], chunk: int | None = None) -> Iterator[Slots]:
        """The doc's slots in pieces of ``chunk`` tokens (None = one piece)."""
        got = self._capture(ids, chunk)
        return got if tokfeat.kind_of(self.adapter) is None else self._token_pieces(got, ids)

    def _token_pieces(self, got: Iterator[Slots], ids: Sequence[int]) -> Iterator[Slots]:
        row0 = 0
        for piece in got:
            rows = n_rows_of(piece)
            box = [self._tokens(piece, ids, row0)]
            del piece
            row0 += rows
            yield box.pop()

    def _capture(self, ids: Sequence[int], chunk: int | None) -> Iterator[Slots]:
        t = torch.tensor([list(ids)], dtype=torch.long, device=self.adapter.input_device)
        for piece in self.adapter.capture_chunks(t, stride=self.stride, chunk=chunk or len(ids)):
            box = [gather_slots(self.adapter, piece)]
            del piece
            yield box.pop()

    def slots(self, docs: Sequence[Doc]) -> list[Slots]:
        """Whole-doc slots of ``docs`` (equal lengths) from one prefill; token features attached."""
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


def _split_source(src: ModelAdapter, tgt: ModelAdapter | None, docs: Sequence[Doc], stride: int) -> bool:
    """Whether :func:`capture_moments` splits the source's prefills over the TP ranks (collective)."""
    if not (tp.active and (tgt is None or plan_of(tgt) is not None) and plan_of(src) is None and docs
            and paths.tp_split_source()):
        return False
    rows = max(-(-len(d.ids) // stride) for d in docs)
    need = tp.world * src.capture_bytes()[0] * rows
    return bool(tp.agree_min(int(need <= SPLIT_SHARE * available_bytes(tp.device()))))


def target_key(i: int) -> str:
    """Store key of train doc ``i``'s receiver targets."""
    return f"doc-{i}"


def _rows(train_rows: str) -> dict[str, str]:
    """A store header's row origin (``MethodConfig.train_rows``; absent for ``hf``)."""
    return {} if train_rows == "hf" else {"train_rows": train_rows}


def target_store(root: Path, tgt: ModelAdapter | Any, docs: DocSet, route: Routing, groups: tuple[FeatureGroup, ...],
                 *, stride: int, train_rows: str = "hf") -> SlotStore:
    """The scratch store of a two-phase capture's receiver targets (the slots the moments read)."""
    spec = getattr(tgt, "spec", tgt)
    return SlotStore(root, "stage1-targets", {"receiver": plain(spec.identity()), "docs": docs.sha, "stride": stride,
                                              "slots": sorted(fed_slots(route, groups)), **_rows(train_rows)})


def source_rows_store(root: Path, src: ModelAdapter | Any, docs: DocSet, route: Routing,
                      groups: tuple[FeatureGroup, ...], *, stride: int, tokens: str, train_rows: str) -> SlotStore:
    """The scratch store of the source's stage-1 slots (token features attached) when a capture step wrote them."""
    spec = getattr(src, "spec", src)
    return SlotStore(root, "stage1-sources", {"source": plain(spec.identity()), "docs": docs.sha, "stride": stride,
                                              "slots": sorted(fed_sources(route, groups)), "tokens": tokens,
                                              **_rows(train_rows)})


def fed_sources(route: Routing, groups: tuple[FeatureGroup, ...]) -> set[str]:
    """The source slots (and token-feature slot) stage-1 moments read."""
    return {s for g in groups for s, _ in g.blocks()}


def fed_slots(route: Routing, groups: tuple[FeatureGroup, ...]) -> set[str]:
    """The receiver slots stage-1 moments read."""
    return {s for slots in feeds(route, groups).values() for s in slots}


def first_missing(store: SlotStore, n: int, start: int) -> int:
    """The first doc index >= ``start`` whose targets ``store`` lacks (``n``: none; rank 0's view under TP)."""
    i = start
    while i < n and store.has(target_key(i)):
        i += 1
    return int(tp.agree_obj(i)) if tp.active else i


def store_targets(tgt: ModelAdapter, docs: DocSet, store: SlotStore, slots: set[str], *, stride: int, start: int,
                  speed: SpeedConfig, log: Callable[[str], None]) -> None:
    """Phase 1 of a two-phase capture: the receiver alone writes ``slots`` of every train doc from ``start`` on that
    ``store`` lacks (whole receiver; rank 0 writes; collective under TP)."""
    train = docs.train
    every = int(speed.moments_checkpoint_docs) or max(1, len(train))
    begin = first_missing(store, len(train), start)
    if begin >= len(train):
        log(f"two-phase capture: receiver targets of docs {start}..{len(train)} already in {store.dir}")
        return
    if tp.is_main:
        store.open()
    log(f"two-phase capture: receiver alone, targets of docs {begin}..{len(train)} -> {store.dir}")
    look, t0 = Lookup(tgt, stride), time.time()
    for i, j in _batches(train, begin, every, docs_per_forward(speed)):
        if bool(tp.agree_obj(all(store.has(target_key(k)) for k in range(i, j)))) if tp.active else \
                all(store.has(target_key(k)) for k in range(i, j)):
            continue
        rows = look.slots(train[i:j])
        err = ""
        if tp.is_main:
            for k, r in zip(range(i, j), rows, strict=True):
                store.put(target_key(k), {s: r[s] for s in r if s in slots}, tokens=len(train[k].ids))
            try:
                store.check_room(sum(len(d.ids) for d in train[j:]), "stage-1 receiver targets")
            except RuntimeError as e:
                err = str(e)
        del rows
        err = str(tp.agree_obj(err)) if tp.active else err
        if err:
            raise RuntimeError(err)
        free_device_memory()
        if j // 10 > i // 10 or j == len(train):
            log(f"two-phase capture: receiver targets {j}/{len(train)} docs, {time.time() - t0:.0f}s, "
                f"{store.written / 1e9:.1f} GB written")
    if tp.active:
        tp.agree_min(0)


def heldout_store(root: Path, tgt: ModelAdapter | Any, route: Routing, *, stride: int,
                  train_rows: str = "hf") -> SlotStore:
    """The scratch store of the receiver's held-out (select) doc targets at ``stride``, keyed by doc content (the
    stage-1 held-out pass reads them instead of prefilling the receiver again)."""
    spec = getattr(tgt, "spec", tgt)
    return SlotStore(root, "heldout-targets", {"receiver": plain(spec.identity()), "stride": stride,
                                                "slots": sorted(route), **_rows(train_rows)})


def store_heldout(tgt: ModelAdapter, docs: Sequence[Doc], store: SlotStore, slots: set[str], *, stride: int,
                  log: Callable[[str], None]) -> None:
    """The receiver alone writes ``slots`` of the held-out ``docs`` at ``stride`` that ``store`` lacks (rank 0
    writes; collective under TP); stops at the first doc that would overflow the disk (the pass prefills the rest)."""
    from kvt.maps.stored import doc_key

    keys = [doc_key(d.ids, stride) for d in docs]
    todo = [k for k, key in enumerate(keys) if not store.has(key)]
    todo = list(tp.agree_obj(todo)) if tp.active else todo
    if not todo:
        return
    if tp.is_main:
        store.open()
    log(f"two-phase capture: receiver alone, targets of {len(todo)} held-out docs -> {store.dir}")
    look = Lookup(tgt, stride)
    for k in todo:
        err = ""
        if tp.is_main:
            try:
                store.check_room(len(docs[k].ids), "held-out receiver targets")
            except RuntimeError as e:
                err = str(e)
        err = str(tp.agree_obj(err)) if tp.active else err
        if err:
            log(f"WARNING {err}; the held-out pass prefills the remaining docs on the receiver")
            break
        rows = look.slots([docs[k]])[0]
        if tp.is_main:
            store.put(keys[k], {s: rows[s] for s in rows if s in slots}, tokens=len(docs[k].ids))
        del rows
        free_device_memory()
    if tp.active:
        tp.agree_min(0)


class _StoredTargets:
    """:class:`Lookup`'s ``slots`` of a two-phase capture's stored receiver targets."""

    def __init__(self, store: SlotStore, docs: Sequence[Doc], device: torch.device | str) -> None:
        self.store, self.device = store, device
        self.index = {id(d): i for i, d in enumerate(docs)}

    def slots(self, docs: Sequence[Doc]) -> list[Slots]:
        return [self.store.get(target_key(self.index[id(d)]), self.device) for d in docs]


def capture_moments(src: ModelAdapter | None, tgt: ModelAdapter | None, docs: DocSet, route: Routing,
                    groups: tuple[FeatureGroup, ...], *, stride: int, target_cov: bool, ckpt: Checkpoint,
                    speed: SpeedConfig, log: Callable[[str], None],
                    save: Callable[[Moments], object] | None = None, keep: bool = True,
                    targets: SlotStore | None = None, tgt_cache: CacheSpec | None = None,
                    sources: SlotStore | None = None) -> Moments | None:
    """Moments of ``docs.train`` (or held-out docs), resuming from and checkpointing to ``ckpt``; ``save`` is handed to
    the background writer. Under TP: whole-receiver moments, rank 0 writes; without ``keep`` other ranks return None.
    Two-phase: ``tgt`` None, the receiver's targets read from ``targets`` (whole cache spec ``tgt_cache``); ``src``
    None, the source's slots read from ``sources`` (no model loaded)."""
    if (tgt is None) == (targets is None) or (tgt is None and tgt_cache is None) or (src is None) == (sources is None):
        raise ValueError("capture_moments takes a live receiver, or stored targets with their cache spec, and a live "
                         "source or stored source slots")
    train = docs.train
    every = int(speed.moments_checkpoint_docs) or max(1, len(train))   # 0: no mid-pass checkpoint
    per_forward = docs_per_forward(speed)
    tgt_cache = full_cache(tgt) if tgt is not None else tgt_cache
    assert tgt_cache is not None
    need = accumulator_bytes(groups, route, tgt_cache, target_cov=target_cov)
    longest = max((len(d.ids) for d in train), default=0)
    reserve = (capture_reserve(tuple(a for a in (src, tgt) if a is not None), longest, stride, groups, route,
                               tgt_cache) if speed.moments_gpu_shard else 0)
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
    if (tgt is None or plan_of(tgt) is not None) and tp.active and tp.agree_min(start) != -tp.agree_min(-start):
        raise RuntimeError(f"tensor-parallel ranks restored moment checkpoints of different docs (this rank: {start})")
    t0 = time.time()
    snap: dict[str, Tensor] | None = None
    pending: Future[Any] | None = None
    logged_batch = False
    dev = src.input_device if src is not None else torch.device(plan.pieces[0].device if plan.whole and plan.pieces else "cpu")
    looks: tuple[Lookup | _StoredTargets, Lookup | _StoredTargets] = (
        Lookup(src, stride) if src is not None else _StoredTargets(sources, train, dev),   # type: ignore[arg-type]
        Lookup(tgt, stride) if tgt is not None else _StoredTargets(targets, train, dev))   # type: ignore[arg-type]
    for what, store in (("receiver targets", targets), ("source slots", sources)):
        if store is not None and first_missing(store, len(train), start) < len(train):
            raise RuntimeError(f"two-phase capture: {what} missing in {store.dir} (run their store / capture first)")
    split = src is not None and _split_source(src, tgt, train[start:], stride)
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
                s_rows = looks[0].slots_split(train[i:j])   # type: ignore[union-attr]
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
