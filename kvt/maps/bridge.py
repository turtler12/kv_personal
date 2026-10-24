"""The one mapped-cache path: source prefill -> ``to_slots`` (RoPE-free) -> map -> receiver ``from_slots`` (the
receiver's RoPE re-applied). Eval mapped prefixes (``kvt/evals/arms.py``), select_k's per-candidate caches, the
stage-2 student pass and student rollouts all build their receiver caches here, so the order of operations (strip in
the source's cache dtype, map in the map dtype, re-apply in the receiver's dtype) is written once.

A "mapper" is a :class:`~kvt.maps.artifact.SlotMap` (applied at ``map_dtype``) or any callable ``Slots -> Slots``
(the stage-2 trainable map, which owns its own dtype).

Tensor parallelism (``docs/TP.md``): the source is replicated (whole slots on every rank); a head-sharded receiver
(``receiver.tp``) gets the map's OUTPUT columns of its local heads only (:meth:`SlotMap.shard`, a no-op on a map
already sharded, e.g. once at eval load), and ``from_slots`` builds the rank's local-head cache. A callable mapper must
already output local heads (``TrainableMap(..., tp=plan)``).

Token features (``kvt.maps.tokfeat``): a source switched on gets its ``tok`` slot from the ids here (embedding
lookups; the receiver never runs on the context).
Native chat head (the mapping protocol D27, docs/CANONICAL_RECIPE.md section 2: every mapped eval arm and every
stage-2 example of a ``mapped = "context_only"`` recipe; :class:`HeadRows`): the receiver's cache rows of the first
positions, where the source read the receiver's constant chat head (``ChatFormat.head_for(flag)``: Qwen3
``<|im_start|>user\n``, Gemma 4 ``<bos><|turn>user\n``), come from the receiver's OWN prefill of exactly those head
ids (:func:`native_head_slots`: context-free, computed once per receiver and head) instead of from the map; every
other row is the map's. The swap runs on the mapped slots before ``from_slots``, so it reaches exactly the slots the
receiver keeps at those positions (a prefix longer than a sliding window keeps them in its full layers only); packed
stage-2 sequences each get their own head.
"""

from __future__ import annotations

import weakref
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, TypeAlias

import torch
from torch import Tensor

from kvt.maps import tokfeat
from kvt.maps.artifact import SlotMap

if TYPE_CHECKING:
    from kvt.models.base import ModelAdapter, NativeCache, Slots

Mapper: TypeAlias = "SlotMap | Callable[[Slots], Slots]"

__all__ = ["HeadRows", "Mapper", "head_rows", "map_chunked", "map_slots", "mapped_cache", "mapped_prefix",
           "native_head_slots", "packed_source_slots", "source_slots", "stacked"]


def source_slots(source: ModelAdapter, ids: Tensor, *, stride: int = 1) -> Slots:
    """The source's RoPE-free slots of unpadded ``ids`` [B, T] (positions 0..T-1): its prefill, then ``to_slots``,
    each slot's layers as views of one buffer (:func:`stacked`), plus its token features when switched on
    (:func:`kvt.maps.tokfeat.attach`). The native cache is dropped before returning."""
    if ids.ndim != 2:
        raise ValueError(f"source_slots takes ids [B, T], got {tuple(ids.shape)}")
    out = source.prefill(ids.to(source.input_device), logits_to_keep=1)
    slots = source.to_slots(out.cache, stride=stride)
    del out
    return tokfeat.attach(stacked(slots), source, ids, stride=stride)


def packed_source_slots(source: ModelAdapter, ids: Sequence[Sequence[int]]) -> Slots:
    """The RoPE-free slots ``[1, sum T, w]`` of several unpadded sequences ``ids`` one after another, from ONE packed
    prefill (``source.pack``: each sequence at positions 0..T_i-1, attending to itself only), each slot's layers
    stacked (:func:`stacked`), plus token features (:func:`source_slots`). Equal to :func:`source_slots` of each
    sequence, concatenated."""
    lens = [len(i) for i in ids]
    dev = source.input_device
    flat = torch.tensor([[t for seq in ids for t in seq]], dtype=torch.long).to(dev, non_blocking=True)
    pos = torch.cat([torch.arange(n, device=dev) for n in lens])[None]
    with source.pack(lens, lens):  # type: ignore[attr-defined]
        out = source.forward(flat, source.new_cache(1), position_ids=pos, logits_to_keep=1)
    slots = source.to_slots(out.cache, positions=pos)
    del out
    return tokfeat.attach(stacked(slots), source, flat, positions=pos)   # previous token zero at each sequence start


def stacked(slots: Slots) -> Slots:
    """``slots`` with each slot's layers (of one shape, dtype and device) as views ``[B, T, w]`` of one
    ``[B, T, n_layers, w]`` buffer, in layer order: a map reading a band of consecutive source layers then reads one
    strided view of it instead of a concatenated copy (``kvt.maps.trainable``). Values are unchanged."""
    out: Slots = {}
    for name, per in slots.items():
        live = [t for t in per if t is not None]
        if len(live) < 2 or len({(t.shape, t.dtype, t.device) for t in live}) > 1:
            out[name] = list(per)
            continue
        views = iter(torch.stack(live, dim=2).unbind(2))
        out[name] = [None if t is None else next(views) for t in per]
    return out


def map_slots(slots: Slots, mapper: Mapper, *, map_dtype: torch.dtype | None,
              only: Collection[str] | None = None) -> Slots:
    """Source slots -> target slots (``only``: these target slots alone): ``SlotMap.apply(dtype=map_dtype)``
    (``map_dtype`` required), or the callable (``map_dtype`` must be None: a callable owns its dtype; a
    ``TrainableMap`` computes ``only``, any other callable everything, then filtered)."""
    if isinstance(mapper, SlotMap):
        if map_dtype is None:
            raise ValueError("a SlotMap needs an explicit map_dtype")
        return mapper.apply(slots, dtype=map_dtype, only=only)
    if map_dtype is not None:
        raise ValueError("map_dtype is only for SlotMap mappers")
    if only is None:
        return mapper(slots)
    from kvt.maps.trainable import TrainableMap

    if isinstance(mapper, TrainableMap):
        return mapper(slots, only=only)
    return {k: v for k, v in mapper(slots).items() if k in only}


def map_chunked(slots: Slots, mapper: Mapper, *, map_dtype: torch.dtype | None, chunk: int | None,
                cast: Mapping[str, torch.dtype] | None = None, only: Collection[str] | None = None) -> Slots:
    """:func:`map_slots` of ``slots`` [B, T, w] (``only`` its target slots) ``chunk`` tokens at a time (None: all at
    once), the pieces joined per layer; the slots named in ``cast`` come back in that dtype (each piece cast as it is
    made). A map is row-wise, so
    this equals one application (only GEMM tiling changes) while its fp32 intermediates (the product, the centred
    and residual terms: several times the mapped slots) exist for one chunk only, which is what bounds a long
    prefix's memory; under autograd every chunk is its own graph, so backward is chunked too."""
    t = next(x for per in slots.values() for x in per if x is not None).shape[1]
    cast = cast or {}
    starts = range(0, t, t if chunk is None or chunk >= t else chunk)
    pieces = []
    for a in starts:
        part = slots if len(starts) == 1 else {k: [None if x is None else x[:, a:a + chunk] for x in per]
                                              for k, per in slots.items()}
        pieces.append({k: [None if x is None else x.to(cast[k]) for x in per] if k in cast else per
                       for k, per in map_slots(part, mapper, map_dtype=map_dtype, only=only).items()})
    if len(pieces) == 1:
        return pieces[0]
    out: Slots = {}
    for k, per in pieces[0].items():
        out[k] = []
        for i, x in enumerate(per):
            out[k].append(None if x is None else torch.cat([pc[k][i] for pc in pieces], dim=1))
            for pc in pieces:                  # drop this layer's pieces now: one layer's copy at a time
                pc[k][i] = None
    return out


@dataclass(frozen=True)
class HeadRows:
    """Receiver slots that replace the mapped rows of the first positions (module doc, native chat head): ``slots`` =
    the receiver's own RoPE-free slots of its native prefill of the head ids (mapped slots only, [1, h, w] per layer,
    :func:`native_head_slots`), ``length`` = h (every row opens with the whole head: :func:`head_rows`)."""

    slots: Slots
    length: int


_HEADS: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()   # receiver -> {head ids: Slots}


def native_head_slots(receiver: ModelAdapter, head: Sequence[int]) -> Slots:
    """The receiver's own RoPE-free slots of its native prefill of the ``head`` ids at positions 0..h-1 (its mapped
    slots only, [1, h, w] per layer on the layer's device, in the cache dtype), computed once per receiver and head
    and kept while the receiver lives (a context-free piece of receiver state: identical in every prompt). Collective
    on a head-sharded receiver (every rank prefills; its slots are the rank's heads)."""
    key = tuple(int(i) for i in head)
    if not key:
        raise ValueError("native_head_slots: an empty head")
    memo = _HEADS.setdefault(receiver, {})
    if key not in memo:
        names = [s.name for s in receiver.cache.slots if getattr(s, "mapped", True)]
        # a hybrid decoder may run with input recording off (kvt.evals.run: it never calls to_slots), but this head
        # prefill is read back through to_slots: record its few dozen tokens, then restore the flag
        rec = getattr(receiver, "record_inputs", None)
        if rec is False:
            receiver.record_inputs = True
        try:
            with torch.no_grad():
                ids = torch.tensor([key], dtype=torch.long, device=receiver.input_device)
                out = receiver.prefill(ids, logits_to_keep=1)
                got = receiver.to_slots(out.cache)
                del out
        finally:
            if rec is False:
                receiver.record_inputs = False
        for name in names:
            short = [i for i, x in enumerate(got[name]) if x is not None and x.shape[1] != len(key)]
            if short:
                raise ValueError(f"native head: slot {name} layers {short} hold fewer than the {len(key)} head rows")
        memo[key] = {n: [None if x is None else x.detach() for x in got[n]] for n in names}
    return memo[key]


def head_rows(receiver: ModelAdapter, ids: Tensor, head: Sequence[int] | None) -> HeadRows | None:
    """The :class:`HeadRows` of unpadded ``ids`` [B, T] for the receiver's ``head`` ids: every row must open with the
    whole head (ValueError otherwise: never a silent partial or mapped head). None when ``head`` is None or empty
    (nothing native: e.g. a raw prompt of a model without ``seq_prefix``)."""
    if head is None or not len(head):
        return None
    h = torch.tensor([int(i) for i in head], dtype=torch.long)
    if int(ids.shape[1]) < len(h) or not bool((ids[:, :len(h)].cpu() == h).all()):
        raise ValueError(f"native head: a prompt does not open with the receiver's {len(h)} head ids {h.tolist()}")
    return HeadRows(slots=native_head_slots(receiver, head), length=len(h))


def _put_head(mapped: Slots, heads: Sequence[HeadRows | None], positions: Tensor) -> None:
    """Replace, in ``mapped`` (per layer [B, n, w]: the last n of the T columns at ``positions`` [T], one sequence or
    several packed ones, each restarting at position 0), every column of sequence k at a position p <
    ``heads[k].length`` with that head's native slot row p (cast to the mapped dtype; ``heads[k]`` None = nothing
    native in sequence k). A piece that does not start at position 0 continues sequence 0. Each layer's tensor and
    list are replaced, never written in place (a callable mapper may return its input; autograd keeps the mapped
    rows' graph)."""
    if positions.ndim != 1:
        raise ValueError("native head: one unpadded sequence per row ([T] positions)")
    pos = positions.long().cpu()
    t = int(pos.shape[0])
    seq = (torch.cumsum((pos == 0).long(), 0) - 1).clamp(min=0)   # the packed sequence of every column
    if int(seq[-1]) + 1 != len(heads):
        raise ValueError(f"native head: {len(heads)} heads for {int(seq[-1]) + 1} packed sequences")
    for name in list(mapped):
        srcs = [(k, h, h.slots.get(name)) for k, h in enumerate(heads) if h is not None]
        if all(src is None for _, _, src in srcs):
            continue
        per = mapped[name] = list(mapped[name])                    # a fresh list: the mapper's may be the caller's
        for i, x in enumerate(per):
            if x is None:
                continue
            n = int(x.shape[1])
            p, s = pos[t - n:], seq[t - n:]
            cols, rows = [], []
            for k, h, src in srcs:
                at = torch.nonzero((s == k) & (p < h.length)).flatten()
                if src is None or not len(at):
                    continue                                        # a sliding tail past the head
                if src[i] is None:
                    raise ValueError(f"native head: slot {name} layer {i} is mapped but has no native head rows")
                cols.append(at)
                rows.append(src[i][0, p[at]])
            if cols:
                val = torch.cat(rows).to(x.device, x.dtype).expand(int(x.shape[0]), -1, -1)
                per[i] = x.index_copy(1, torch.cat(cols).to(x.device), val)


def mapped_cache(slots: Slots, mapper: Mapper, receiver: ModelAdapter, *, positions: Tensor,
                 map_dtype: torch.dtype | None, cache_dtype: torch.dtype | None = None,
                 frozen: bool, chunk: int | None = None,
                 head: HeadRows | Sequence[HeadRows | None] | None = None) -> NativeCache:
    """The receiver cache of already captured source ``slots``: map them (:func:`map_chunked`, ``chunk`` tokens at a
    time; slots without RoPE cast to the cache dtype as they are made, the first thing ``from_slots`` does with
    them), then ``receiver.from_slots`` at token ``positions`` ([T] or [B, T]; left-padded rows: pads clamped to 0) in
    ``cache_dtype`` (default the receiver's ``dtype``). ``frozen=True`` = a grad-carrying stage-2 prefix. A
    head-sharded receiver takes the SlotMap's columns of its heads (module doc).

    Only what ``from_slots`` reads is mapped: a slot the receiver keeps the last ``receiver.slot_rows`` positions of
    (Gemma-4's sliding layers: W - 1) is mapped on those source rows alone (the map is row-wise, so the kept rows are
    bitwise those of a full map; on a 32k Gemma prefix 50 of 60 layers map 1023 rows, not 32768). Packed sequences
    (1-D ``positions`` that restart) map every row.

    ``head`` (:class:`HeadRows`, module doc; packed sequences: one per sequence, None = none in that sequence): the
    mapped rows at positions below the head length are replaced by the receiver's native head rows before
    ``from_slots`` (only the rows a slot keeps: none of a sliding tail that starts past the head). Not for padded
    [B, T] positions."""
    dtype = receiver.dtype if cache_dtype is None else cache_dtype
    if isinstance(mapper, SlotMap):
        mapper = mapper.shard(getattr(receiver, "tp", None))   # a head-sharded receiver: its heads' columns only
    t = next(x for per in slots.values() for x in per if x is not None).shape[1]
    packed = positions.ndim == 1 and positions.numel() > 1 and bool((positions.diff() != 1).any())
    mapped = _kept_mapped(slots, mapper, receiver, map_dtype=map_dtype, chunk=chunk, cast=_casts(receiver, dtype),
                          start=0, total=None if packed else int(t))
    heads = [head] if isinstance(head, HeadRows) else head
    return _from_mapped(mapped, receiver, positions=positions, dtype=dtype, frozen=frozen, heads=heads)


def _casts(receiver: ModelAdapter, dtype: torch.dtype) -> dict[str, torch.dtype]:
    """The receiver slots a map's output is cast to the cache ``dtype`` as it is made (those without RoPE: the first
    thing ``from_slots`` does with them)."""
    return {s.name: dtype for s in receiver.cache.slots if s.rope is None}


def _kept_mapped(slots: Slots, mapper: Mapper, receiver: ModelAdapter, *, map_dtype: torch.dtype | None,
                 chunk: int | None, cast: Mapping[str, torch.dtype], start: int, total: int | None) -> Slots:
    """The mapped slots ``from_slots`` reads of source ``slots`` [B, t, w] = rows [start, start + t) of a
    ``total``-position prefix (:func:`map_chunked`; :func:`mapped_cache` doc): a slot the receiver keeps the last
    ``receiver.slot_rows(slot, total)`` positions of is mapped on the rows of those in this range alone, and left out
    when there are none. ``total`` None (packed sequences) or a receiver without the hook: every row of every slot."""
    t = next(x for per in slots.values() for x in per if x is not None).shape[1]
    rows = getattr(receiver, "slot_rows", None)          # None: a receiver without the hook (test fakes)
    names = [s.name for s in receiver.cache.slots if getattr(s, "mapped", True)]
    tails = {} if total is None or rows is None else \
        {s: start + t - max(start, total - n) for s in names if (n := rows(s, total)) < total}
    if not tails:
        return map_chunked(slots, mapper, map_dtype=map_dtype, chunk=chunk, cast=cast)
    full = [s for s in names if s not in tails]
    mapped = map_chunked(slots, mapper, map_dtype=map_dtype, chunk=chunk, cast=cast, only=full) if full else {}
    for n in sorted({n for n in tails.values() if n > 0}):
        tail = {k: [None if x is None else x[:, t - n:] for x in per] for k, per in slots.items()}
        mapped.update(map_chunked(tail, mapper, map_dtype=map_dtype, chunk=chunk, cast=cast,
                                  only=[s for s, m in tails.items() if m == n]))
    return mapped


def _from_mapped(mapped: Slots, receiver: ModelAdapter, *, positions: Tensor, dtype: torch.dtype, frozen: bool,
                 heads: Sequence[HeadRows | None] | None) -> NativeCache:
    """``receiver.from_slots`` of the ``mapped`` slots at ``positions``, after the native head swap (``heads``,
    :func:`_put_head`); ``mapped`` is dropped before returning."""
    if heads is not None and any(h is not None for h in heads):
        _put_head(mapped, heads, positions)
    cache = receiver.from_slots(mapped, positions=positions.to(receiver.input_device), dtype=dtype, frozen=frozen)
    del mapped
    return cache


def mapped_prefix(source: ModelAdapter, receiver: ModelAdapter, mapper: Mapper, ids: Tensor, *,
                  map_dtype: torch.dtype | None, cache_dtype: torch.dtype | None = None,
                  frozen: bool = False, head: Sequence[int] | None = None, source_chunk: int | None = None,
                  map_chunk: int | None = None) -> NativeCache:
    """A mapped prefix of unpadded ``ids`` [B, T] end to end: the source prefills and strips
    (:func:`source_slots`), the map runs (``map_chunk`` tokens at a time, :func:`map_chunked`), the receiver
    re-applies its RoPE at 0..T-1 (:func:`mapped_cache`). The eval arm path: ``map_dtype`` = ``EvalSpec.map_dtype``,
    ``frozen=False``. ``head`` = the receiver's chat head ids the prompt opens with: those rows are the receiver's
    native ones (:func:`head_rows`; None / empty = all mapped). Runs under the caller's grad mode.

    ``source_chunk`` (tokens; None = one source prefill): the source prefills in forwards of that many tokens on its
    own growing cache (``source.capture_chunks``, no grad) and each forward's slots are mapped as they come (token
    features attached per range, the head rows swapped in per range), so the source's slots of the whole prefix never
    exist. A receiver with ``from_slot_stream`` (the Qwen3.5 hybrid: its DeltaNet layers fold each range into their
    running state and keep only the attention K / V) then takes the mapped ranges one by one, so the mapped slots of
    the whole prefix never exist either (no grad and ``frozen=False`` only); any other receiver gets the kept mapped
    slots joined (:func:`_joined`) and ONE ``from_slots``. The map is row-wise, so this equals the one-prefill build
    up to the float noise of a chunked source prefill (and of other DeltaNet fold ranges) (the padded decode states'
    long document prefixes, ``kvt.engine.padded._Fixed``; a ~258k-token 4B -> 27B MRCR prefix OOMed a TP4 rank on
    the joined slots, 2026-10-24)."""
    dtype = receiver.dtype if cache_dtype is None else cache_dtype
    positions = torch.arange(ids.shape[1], dtype=torch.long)
    if source_chunk is None:
        return mapped_cache(source_slots(source, ids), mapper, receiver, positions=positions, map_dtype=map_dtype,
                            cache_dtype=cache_dtype, frozen=frozen, chunk=map_chunk,
                            head=head_rows(receiver, ids, head))
    if ids.ndim != 2:
        raise ValueError(f"mapped_prefix takes ids [B, T], got {tuple(ids.shape)}")
    if isinstance(mapper, SlotMap):
        mapper = mapper.shard(getattr(receiver, "tp", None))   # a head-sharded receiver: its heads' columns only
    heads = [head_rows(receiver, ids, head)]
    total, cast = int(ids.shape[1]), _casts(receiver, dtype)
    ids = ids.to(source.input_device)

    def ranges() -> Iterator[Slots]:
        """The kept mapped slots of each source range, its native head rows swapped in."""
        start = 0
        for part in source.capture_chunks(ids, stride=1, chunk=source_chunk):
            m = int(next(x for per in part.values() for x in per if x is not None).shape[1])
            part = tokfeat.attach(part, source, ids, start=start, rows=m)
            box = [_kept_mapped(part, mapper, receiver, map_dtype=map_dtype, chunk=map_chunk, cast=cast,
                                start=start, total=total)]
            del part
            if heads[0] is not None and start < heads[0].length:
                _put_head(box[0], heads, positions[start:start + m])
            start += m
            yield box.pop()     # never hold the range across a yield: the consumer drops it as it goes

    stream = getattr(receiver, "from_slot_stream", None)
    if stream is not None and not frozen and not torch.is_grad_enabled():
        return stream(ranges(), length=total, dtype=dtype)
    return _from_mapped(_joined(list(ranges())), receiver, positions=positions, dtype=dtype, frozen=frozen,
                        heads=None)


def _joined(parts: list[Slots]) -> Slots:
    """The mapped slots of consecutive row ranges ``parts`` joined per layer (a slot a range left out, :func:`
    _kept_mapped`, contributes nothing); each layer's pieces are dropped once joined, so one layer's copy exists at a
    time. Empties ``parts``."""
    out: Slots = {}
    for k in dict.fromkeys(k for pc in parts for k in pc):
        have = [pc[k] for pc in parts if k in pc]
        out[k] = []
        for i in range(len(have[0])):
            live = [per[i] for per in have if per[i] is not None]
            out[k].append(None if not live else live[0] if len(live) == 1 else torch.cat(live, dim=1))
            for per in have:
                per[i] = None
    parts.clear()
    return out
