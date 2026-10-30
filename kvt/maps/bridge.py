"""The one mapped-cache path: source prefill -> ``to_slots`` (RoPE-free) -> map -> receiver ``from_slots``.

Every mapped receiver cache (eval arms, select_k, stage 2) is built here, so the dtype order (strip in the source's
cache dtype, map in ``map_dtype``, re-apply in the receiver's) is written once. A mapper is a ``SlotMap`` or a callable
``Slots -> Slots``. With a native chat head, the receiver's own prefill of the head ids replaces the mapped head rows.
"""

from __future__ import annotations

import weakref
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, TypeAlias

import torch
from torch import Tensor

from kvt.maps import tokfeat
from kvt.maps.artifact import SlotMap

if TYPE_CHECKING:
    from kvt.models.base import ModelAdapter, NativeCache, Slots

Mapper: TypeAlias = "SlotMap | Callable[[Slots], Slots]"

__all__ = ["HeadRows", "Mapper", "head_path", "head_rows", "load_head_slots", "map_chunked", "map_slots", "mapped_cache",
           "mapped_prefix", "native_head_slots", "packed_source_slots", "save_head_slots", "source_slots", "stacked"]


def source_slots(source: ModelAdapter, ids: Tensor, *, stride: int = 1) -> Slots:
    """The source's RoPE-free slots of unpadded ``ids`` [B, T], layers stacked, token features attached."""
    if ids.ndim != 2:
        raise ValueError(f"source_slots takes ids [B, T], got {tuple(ids.shape)}")
    out = source.prefill(ids.to(source.input_device), logits_to_keep=1)
    slots = source.to_slots(out.cache, stride=stride)
    del out
    return tokfeat.attach(stacked(slots), source, ids, stride=stride)


def packed_source_slots(source: ModelAdapter, ids: Sequence[Sequence[int]]) -> Slots:
    """RoPE-free slots ``[1, sum T, w]`` of several sequences from ONE packed prefill; equals :func:`source_slots` of
    each, concatenated."""
    lens = [len(i) for i in ids]
    dev = source.input_device
    flat = torch.tensor([[t for seq in ids for t in seq]], dtype=torch.long).to(dev, non_blocking=True)
    pos = torch.cat([torch.arange(n, device=dev) for n in lens])[None]
    with source.pack(lens, lens):  # type: ignore[attr-defined]
        out = source.forward(flat, source.new_cache(1), position_ids=pos, logits_to_keep=1)
    slots = source.to_slots(out.cache, positions=pos)
    del out
    return tokfeat.attach(stacked(slots), source, flat, positions=pos)


def stacked(slots: Slots) -> Slots:
    """``slots`` with each slot's same-shape layers as views of one ``[B, T, n_layers, w]`` buffer; values unchanged."""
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
    """Source slots -> target slots (``only`` these); ``map_dtype`` is required for a SlotMap, None for a callable."""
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
    """:func:`map_slots` ``chunk`` tokens at a time (row-wise, so equal to one application) to bound peak memory;
    slots named in ``cast`` come back in that dtype."""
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
            for pc in pieces:                  # one layer's copy at a time
                pc[k][i] = None
    return out


@dataclass(frozen=True)
class HeadRows:
    """The receiver's native head slots ([1, h, w] per layer) that replace the first ``length`` = h mapped rows."""

    slots: Slots
    length: int


_HEADS: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()   # receiver -> {head ids: Slots}


def native_head_slots(receiver: ModelAdapter, head: Sequence[int]) -> Slots:
    """The receiver's RoPE-free mapped slots of its own prefill of ``head``, memoised per receiver and head.
    Collective on a head-sharded receiver."""
    key = tuple(int(i) for i in head)
    if not key:
        raise ValueError("native_head_slots: an empty head")
    memo = _HEADS.setdefault(receiver, {})
    if key not in memo and getattr(receiver, "weightless", False):
        memo[key] = load_head_slots(receiver, key)
    if key not in memo:
        names = [s.name for s in receiver.cache.slots if getattr(s, "mapped", True)]
        # a hybrid decoder may run with input recording off; to_slots below needs it on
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


HEADS_CMD = "python -m kvt.gen.vllm heads --model {model}"


def head_path(receiver: ModelAdapter, head: Sequence[int]) -> Path:
    """The head store file of ``head`` on ``receiver`` (hot disk; keyed by identity, head ids, dtype, slot scheme)."""
    from kvt import paths
    from kvt.config.keys import h16

    key = h16({"receiver": receiver.spec.identity(), "head": [int(i) for i in head], "dtype": str(receiver.dtype),
               "scheme": getattr(receiver, "SLOT_SCHEME", type(receiver).__name__)})
    return paths.hot(f"heads/{receiver.spec.name}/{key}.safetensors")


def _whole_heads(receiver: ModelAdapter, slots: Slots) -> Slots:
    """``slots`` of a head-sharded GQA receiver with every rank's heads (collective); others unchanged."""
    plan = getattr(receiver, "tp", None)
    if plan is None or plan.world == 1:
        return slots
    if receiver.kind != "gqa":
        raise NotImplementedError(f"{receiver.spec.name}: whole-head slots of a sharded {receiver.kind} receiver")
    from kvt.dist import tp

    return {n: [None if x is None else tp.all_gather(x.contiguous(), dim=-1) for x in per] for n, per in slots.items()}


def save_head_slots(receiver: ModelAdapter, head: Sequence[int]) -> Path:
    """Write :func:`native_head_slots` of a loaded ``receiver`` (every head; collective under TP) to its head store
    file (TP rank 0)."""
    from safetensors.torch import save_file

    from kvt.dist import tp

    slots = _whole_heads(receiver, native_head_slots(receiver, head))
    path = head_path(receiver, head)
    if tp.active and not tp.is_main:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    tensors = {f"{n}.{i}": x.detach().cpu().contiguous() for n, per in slots.items() for i, x in enumerate(per)
               if x is not None}
    tmp = path.with_name(path.name + ".tmp")
    save_file(tensors, str(tmp), metadata={"head": ",".join(str(int(i)) for i in head),
                                           "layers": str(receiver.cache.n_layers), "slots": ",".join(slots)})
    tmp.replace(path)
    return path


def load_head_slots(receiver: ModelAdapter, head: Sequence[int]) -> Slots:
    """The stored native head slots of ``head`` for a weightless ``receiver``; FileNotFoundError names the command
    that computes them."""
    from safetensors import safe_open

    path = head_path(receiver, head)
    if not path.is_file():
        raise FileNotFoundError(f"{receiver.spec.name}: no stored native head rows for head {list(head)} ({path}); "
                                f"compute them with the real weights first: {HEADS_CMD.format(model=receiver.spec.name)}")
    with safe_open(str(path), framework="pt", device="cpu") as f:
        meta = f.metadata() or {}
        if meta.get("head") != ",".join(str(int(i)) for i in head):
            raise ValueError(f"{path}: stored for head {meta.get('head')}, not {list(head)}")
        out: Slots = {n: [None] * int(meta["layers"]) for n in meta["slots"].split(",")}
        for name in f.keys():
            slot, layer = name.rsplit(".", 1)
            out[slot][int(layer)] = f.get_tensor(name)
    return out


def head_rows(receiver: ModelAdapter, ids: Tensor, head: Sequence[int] | None) -> HeadRows | None:
    """:class:`HeadRows` for ``head``; every row of ``ids`` must open with the whole head. None for no head."""
    if head is None or not len(head):
        return None
    h = torch.tensor([int(i) for i in head], dtype=torch.long)
    if int(ids.shape[1]) < len(h) or not bool((ids[:, :len(h)].cpu() == h).all()):
        raise ValueError(f"native head: a prompt does not open with the receiver's {len(h)} head ids {h.tolist()}")
    return HeadRows(slots=native_head_slots(receiver, head), length=len(h))


def _put_head(mapped: Slots, heads: Sequence[HeadRows | None], positions: Tensor) -> None:
    """Swap each (packed) sequence's mapped rows below its head length for the native head rows; never in place."""
    if positions.ndim != 1:
        raise ValueError("native head: one unpadded sequence per row ([T] positions)")
    pos = positions.long().cpu()
    t = int(pos.shape[0])
    seq = (torch.cumsum((pos == 0).long(), 0) - 1).clamp(min=0)   # packed sequence of every column
    if int(seq[-1]) + 1 != len(heads):
        raise ValueError(f"native head: {len(heads)} heads for {int(seq[-1]) + 1} packed sequences")
    for name in list(mapped):
        srcs = [(k, h, h.slots.get(name)) for k, h in enumerate(heads) if h is not None]
        if not srcs:
            continue
        if any(src is None for _, _, src in srcs):
            raise ValueError(f"native head: slot {name} is mapped but the receiver's head memo has no such slot")
        per = mapped[name] = list(mapped[name])                    # the mapper's list may be the caller's
        for i, x in enumerate(per):
            if x is None:
                continue
            n = int(x.shape[1])
            p, s = pos[t - n:], seq[t - n:]
            cols, rows = [], []
            for k, h, src in srcs:
                at = torch.nonzero((s == k) & (p < h.length)).flatten()
                if src is None or not len(at):
                    continue                                        # sliding tail past the head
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
                 head: HeadRows | Sequence[HeadRows | None] | None = None, gain: float | None = None,
                 gain_slots: Collection[str] | None = None,
                 gain_layers: Collection[tuple[int, float]] | None = None) -> NativeCache:
    """Receiver cache of captured source ``slots``: map (only the rows the receiver keeps), swap in ``head`` rows, then
    ``from_slots`` at ``positions``. ``frozen=True`` = a grad-carrying stage-2 prefix. ``gain`` (experiment-only,
    :func:`_apply_gain`) scales the mapped rows of ``gain_slots`` before the head swap."""
    dtype = receiver.dtype if cache_dtype is None else cache_dtype
    if isinstance(mapper, SlotMap):
        mapper = mapper.shard(getattr(receiver, "tp", None))   # head-sharded receiver: its heads only
    t = next(x for per in slots.values() for x in per if x is not None).shape[1]
    packed = positions.ndim == 1 and positions.numel() > 1 and bool((positions.diff() != 1).any())
    mapped = _kept_mapped(slots, mapper, receiver, map_dtype=map_dtype, chunk=chunk, cast=_casts(receiver, dtype),
                          start=0, total=None if packed else int(t))
    _apply_gain(mapped, receiver, gain, gain_slots, gain_layers)
    heads = [head] if isinstance(head, HeadRows) else head
    return _from_mapped(mapped, receiver, positions=positions, dtype=dtype, frozen=frozen, heads=heads)


def _casts(receiver: ModelAdapter, dtype: torch.dtype) -> dict[str, torch.dtype]:
    """Receiver slots without RoPE, cast to the cache ``dtype`` as they are mapped."""
    return {s.name: dtype for s in receiver.cache.slots if s.rope is None}


def _kept_mapped(slots: Slots, mapper: Mapper, receiver: ModelAdapter, *, map_dtype: torch.dtype | None,
                 chunk: int | None, cast: Mapping[str, torch.dtype], start: int, total: int | None) -> Slots:
    """Map rows [start, start + t) of a ``total``-row prefix, only the rows each slot keeps (``slot_rows``); ``total``
    None maps everything."""
    t = next(x for per in slots.values() for x in per if x is not None).shape[1]
    rows = getattr(receiver, "slot_rows", None)          # None in test fakes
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


def _apply_gain(mapped: Slots, receiver: ModelAdapter, gain: float | None,
                slots: Collection[str] | None, layers: Collection[tuple[int, float]] | None = None) -> None:
    """Experiment-only map-side gain (``ArmId.map_gain``): each layer tensor of the mapped ``slots`` becomes
    ``(x.float() * gain).to(x.dtype)``; never in place. The one place every build applies it (HF ``mapped_cache`` /
    ``pieces`` and the streamed ``mapped_prefix`` that the vLLM export uses), on the mapped rows only, BEFORE the
    native head swap (:func:`_put_head`), so the receiver's own head / sink rows stay unscaled. RoPE is a rotation,
    so scaling the RoPE-free k_g scales the post-RoPE keys (every q.k logit) by ``gain``; on Gemma-4 the derived
    value v = v_norm(k_g / w) is scale-invariant per (token, head), so the values are unchanged. ``gain`` None / 1.0
    is a no-op (bitwise the map). Never divides by a norm weight. ``layers`` (``ArmId.map_gain_layers``,
    {receiver layer: gain}) gives per-layer gains instead: a listed layer's tensor * its gain, unlisted layers
    * ``gain`` (None = unscaled); every listed layer must carry one of ``slots``. With an overlay attached the mapped
    rows are already W0 x + MLP(x), so the gain multiplies both."""
    per = {} if layers is None else {int(k): float(g) for k, g in layers}
    if (gain is None or gain == 1.0) and not per:
        return
    if not (gain is None or gain > 0) or not slots or not all(g > 0 for g in per.values()):
        raise ValueError(f"map_gain {gain} / layers {per}: > 0 and non-empty slots")
    names = {s.name for s in receiver.cache.slots if getattr(s, "mapped", True)}
    if not set(slots) <= names:
        raise ValueError(f"map_gain_slots {sorted(slots)}: not all mapped receiver slots ({sorted(names)})")
    have = {int(i) for s in receiver.cache.slots if s.name in slots for i in s.layers} if per else set()
    if not set(per) <= have:
        raise ValueError(f"map_gain_layers {sorted(set(per) - have)}: no {sorted(slots)} slot on those layers")
    base = 1.0 if gain is None else float(gain)
    for name in slots:
        if name not in mapped:   # a tail slot keeps no rows of this range (``_kept_mapped``)
            continue
        mapped[name] = [x if x is None or (g := per.get(i, base)) == 1.0 else (x.float() * g).to(x.dtype)
                        for i, x in enumerate(mapped[name])]


def _from_mapped(mapped: Slots, receiver: ModelAdapter, *, positions: Tensor, dtype: torch.dtype, frozen: bool,
                 heads: Sequence[HeadRows | None] | None) -> NativeCache:
    """``receiver.from_slots`` of ``mapped`` after the native head swap."""
    if heads is not None and any(h is not None for h in heads):
        _put_head(mapped, heads, positions)
    cache = receiver.from_slots(mapped, positions=positions.to(receiver.input_device), dtype=dtype, frozen=frozen)
    del mapped
    return cache


def native_ranges(receiver: ModelAdapter, ids: Tensor, *, chunk: int, names: Collection[str]) -> Iterator[Slots]:
    """The receiver's OWN RoPE-free slots ``names`` of ``ids`` [1, T], ``chunk`` columns per piece (the pieces of
    ``capture_chunks``). Experiment-only oracle (``ArmId.native_slots``): it prefills the receiver over the context."""
    names = tuple(names)
    bad = sorted(set(names) - {s.name for s in receiver.cache.slots if getattr(s, "mapped", True)})
    if bad:
        raise ValueError(f"native_slots: {bad} are not mapped receiver slots")
    rec = getattr(receiver, "record_inputs", None)
    if rec is False:            # a hybrid decoder runs with recording off; its capture needs it on
        receiver.record_inputs = True
    try:
        for part in receiver.capture_chunks(ids.to(receiver.input_device), stride=1, chunk=chunk):
            box = [{k: part[k] for k in names}]
            del part
            yield box.pop()
    finally:
        if rec is False:
            receiver.record_inputs = False


def swap_rows(x: Tensor, nat: Tensor, mode: str, heads: int, tau: float | None = None) -> Tensor:
    """Experiment-only oracle (``ArmId.native_swap``), float32: per token and head (``x`` / ``nat`` [B, T, heads *
    d]), ``norm`` = mapped direction at the native norm, ``dir`` = native direction at the mapped norm; ``norm_c`` /
    ``dir_c`` = the same on ``x - mu`` / ``nat - mu`` with ``mu`` the per-head mean of ``nat`` over its T rows, ``mu``
    added back. ``dir`` of x = nat is nat; ``_c`` swaps are idempotent on native rows. ``scale`` = ``tau * x``
    (``ArmId.native_tau``; ``nat`` unused)."""
    if mode == "scale":
        if tau is None or not tau > 0:
            raise ValueError("swap_rows scale: needs tau > 0")
        return float(tau) * x.float()
    b, t, w = x.shape
    xm, xn = x.float().reshape(b, t, heads, w // heads), nat.float().reshape(b, t, heads, w // heads)
    mu = xn.mean(1, keepdim=True) if mode.endswith("_c") else torch.zeros_like(xn[:, :1])
    xm, xn = xm - mu, xn - mu
    nm, nn_ = xm.norm(dim=-1, keepdim=True).clamp_min(1e-6), xn.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    out = xm * (nn_ / nm) if mode.startswith("norm") else xn * (nm / nn_)
    return (out + mu).reshape(b, t, w)


MIX_LOG_ITEMS = 6
"""Oracle blend (``mix``): the first this many :func:`mapped_prefix` builds of a process log, per spliced layer,
the realized ||blend - native|| / ||native|| and ||mapped - native|| / ||native|| (experiment diagnostics)."""
_mix_logged = [0]


ORACLE_EPS = 1e-6
"""Denominator guard of the oracle swap ops (:func:`_oracle_op`)."""


def _oracle_op(x: Tensor, nat: Tensor, op: str, tau: float, head_dim: int) -> Tensor:
    """Experiment-only oracle swap of mapped rows ``x`` with the native rows ``nat`` [B, T, H * D], per (token, head)
    in float32 (``ArmId.native_op``): ``norm`` x * |n| / |x|; ``dir`` n * |x| / |n|; ``norm_c`` / ``dir_c`` the same
    on the parts minus the per-head native mean mu over these rows (mu added back); ``scale`` tau * x. Never divides by
    a norm weight elementwise."""
    b, t, w = x.shape
    xf = x.float().reshape(b, t, w // head_dim, head_dim)
    nf = nat.float().reshape(b, t, w // head_dim, head_dim)
    if op == "scale":
        out = xf * float(tau)
    else:
        mu = nf.mean(dim=1, keepdim=True) if op in ("norm_c", "dir_c") else torch.zeros_like(nf[:, :1])
        xc, nc = xf - mu, nf - mu
        nx, nn_ = xc.norm(dim=-1, keepdim=True), nc.norm(dim=-1, keepdim=True)
        if op in ("norm", "norm_c"):
            out = mu + xc * (nn_ / (nx + ORACLE_EPS))
        elif op in ("dir", "dir_c"):
            out = mu + nc * (nx / (nn_ + ORACLE_EPS))
        else:
            raise ValueError(f"oracle op {op!r}: blend | norm | dir | norm_c | dir_c | scale")
    return out.reshape(b, t, w).to(x.dtype)


def _put_native(mapped: Slots, native: Slots, mix: float | None = None,
                err: dict[tuple[str, int], list[float]] | None = None, *, op: str | None = None,
                tau: float | None = None, head_dim: dict[str, int] | None = None, blend: float | None = None,
                swap: str | None = None, heads: Mapping[str, int] | None = None) -> None:
    """Replace each mapped slot's rows by the receiver's native rows of the same range (a sliding slot keeps its
    tail: the last rows); never in place. Two experiment-only oracle families (one per arm; each fixmaps track keeps
    its own code path and result keys):

    - fixg: ``mix`` < 1 = mapped + mix * (native - mapped), in float32; ``op`` not blend = :func:`_oracle_op` with the
      slot's ``head_dim`` (a per-(token, head) norm / direction swap or scale). ``err`` accumulates per (slot, layer)
      the squared norms [result - native, mapped - native, native].
    - fixq: ``blend`` = native + blend * (mapped - native), in float32; ``swap`` = :func:`swap_rows` (``heads``: per
      slot; ``tau``: swap ``scale``)."""
    for name, per_n in native.items():
        if name not in mapped:   # a tail slot keeps no rows of this range (``_kept_mapped``: sliding rows before the
            continue             # window), so there is nothing to replace
        per = mapped[name] = list(mapped[name])
        for i, x in enumerate(per):
            if x is None:
                continue
            nat = per_n[i]
            if nat is None or int(nat.shape[1]) < int(x.shape[1]):
                raise ValueError(f"native_slots: slot {name} layer {i} has no native rows for the mapped range")
            rows = nat[:, int(nat.shape[1]) - int(x.shape[1]):]
            if swap is not None:   # fixq
                per[i] = swap_rows(x, rows.to(x.device), swap, heads[name], tau).to(x.dtype)   # type: ignore[index]
            elif blend is not None:   # fixq
                rows = rows.to(x.device, torch.float32)
                per[i] = (rows + blend * (x.float() - rows)).to(x.dtype)
            else:
                tail = rows.to(x.device, x.dtype)
                if op not in (None, "blend"):
                    if head_dim is None or name not in head_dim:
                        raise ValueError(f"oracle op {op}: slot {name} needs its head_dim")
                    per[i] = _oracle_op(x, tail, op, 1.0 if tau is None else float(tau), head_dim[name])
                elif mix is None or mix == 1.0:
                    per[i] = tail
                else:
                    xf, nf = x.float(), tail.float()
                    per[i] = (xf + mix * (nf - xf)).to(x.dtype)
            if err is not None:
                nf = nat[:, int(nat.shape[1]) - int(x.shape[1]):].to(x.device, x.dtype).float()
                acc = err.setdefault((name, i), [0.0, 0.0, 0.0])
                acc[0] += float((per[i].float() - nf).pow(2).sum())
                acc[1] += float((x.float() - nf).pow(2).sum())
                acc[2] += float(nf.pow(2).sum())


def _log_mix(err: dict[tuple[str, int], list[float]], mix: float | None, length: int, op: str | None = None,
             tau: float | None = None) -> None:
    """One line per spliced (slot, layer) and the layer means of the realized relative errors (``MIX_LOG_ITEMS``)."""
    import sys

    _mix_logged[0] += 1
    rel = {k: ((a / c) ** 0.5 if c else float("nan"), (b / c) ** 0.5 if c else float("nan"))
           for k, (a, b, c) in sorted(err.items())}
    tag = f"[oracle_mix] item {_mix_logged[0]} mix {1.0 if mix is None else mix:g} T {length}"
    if op not in (None, "blend"):
        tag += f" op {op}" + (f" tau {1.0 if tau is None else tau:g}" if op == "scale" else "")
    for (name, i), (r_mix, r_map) in rel.items():
        print(f"{tag} {name} L{i} rel_blend {r_mix:.4f} rel_map {r_map:.4f}", file=sys.stderr, flush=True)
    if rel:
        n = len(rel)
        print(f"{tag} mean rel_blend {sum(v[0] for v in rel.values()) / n:.4f} "
              f"rel_map {sum(v[1] for v in rel.values()) / n:.4f} layers {n}", file=sys.stderr, flush=True)


def mapped_prefix(source: ModelAdapter, receiver: ModelAdapter, mapper: Mapper, ids: Tensor, *,
                  map_dtype: torch.dtype | None, cache_dtype: torch.dtype | None = None,
                  frozen: bool = False, head: Sequence[int] | None = None, source_chunk: int | None = None,
                  map_chunk: int | None = None, native: Collection[str] | None = None,
                  mix: float | None = None, op: str | None = None, tau: float | None = None,
                  gain: float | None = None, gain_slots: Collection[str] | None = None,
                  gain_layers: Collection[tuple[int, float]] | None = None,
                  blend: float | None = None, swap: str | None = None) -> NativeCache:
    """Mapped receiver cache of unpadded ``ids`` [B, T] end to end (``head`` rows native). ``source_chunk`` streams
    the source prefill and the map range by range; equal to the one-prefill build up to float noise. ``native``
    (experiment-only oracle, streamed path only): these receiver slots come from the receiver's own prefill of
    ``ids`` instead of the map; fixg: ``mix`` < 1 blends them: mapped + mix * (native - mapped); ``op`` / ``tau`` swap
    them per (token, head) instead (:func:`_oracle_op`; norm_c / dir_c centre on the native mean of each build
    range); fixq: ``blend`` = ``native + blend * (mapped - native)``; ``swap`` = :func:`swap_rows` (``_c``: ``mu`` per
    ``source_chunk`` piece, not per prompt; ``scale``: ``tau * mapped``). ``gain`` (experiment-only,
    :func:`_apply_gain`) scales the mapped rows of ``gain_slots`` before the head swap; not with ``native``."""
    if (blend is not None or swap is not None) and (not native or mix is not None or op not in (None, "blend")):
        raise ValueError("native_blend / native_swap: need native slots, and not with native_mix / native_op")
    dtype = receiver.dtype if cache_dtype is None else cache_dtype
    if (gain not in (None, 1.0) or gain_layers) and native:
        raise ValueError("map_gain: not with native slots (one knob per arm)")
    if mix is not None and not native:
        raise ValueError("native_mix: a blend needs native slots")
    if op not in (None, "blend") and (not native or mix not in (None, 1.0)):
        raise ValueError("native_op: an oracle op needs native slots and no blend")
    hdim = ({s.name: int(s.width // s.heads) for s in receiver.cache.slots if s.heads}
            if op not in (None, "blend") else None)
    positions = torch.arange(ids.shape[1], dtype=torch.long)
    if native and (source_chunk is None or int(ids.shape[0]) != 1):
        raise ValueError("native_slots: only the streamed (source_chunk) build of one sequence splices native slots")
    if source_chunk is None:
        return mapped_cache(source_slots(source, ids), mapper, receiver, positions=positions, map_dtype=map_dtype,
                            cache_dtype=cache_dtype, frozen=frozen, chunk=map_chunk,
                            head=head_rows(receiver, ids, head), gain=gain, gain_slots=gain_slots,
                            gain_layers=gain_layers)
    if ids.ndim != 2:
        raise ValueError(f"mapped_prefix takes ids [B, T], got {tuple(ids.shape)}")
    if isinstance(mapper, SlotMap):
        mapper = mapper.shard(getattr(receiver, "tp", None))
    heads = [head_rows(receiver, ids, head)]
    total, cast = int(ids.shape[1]), _casts(receiver, dtype)
    ids = ids.to(source.input_device)

    def ranges() -> Iterator[Slots]:
        """The kept mapped slots of each source range, head rows swapped in."""
        start = 0
        nat = native_ranges(receiver, ids, chunk=source_chunk, names=native) if native else None
        err: dict[tuple[str, int], list[float]] | None = (
            {} if nat is not None and _mix_logged[0] < MIX_LOG_ITEMS else None)
        for part in source.capture_chunks(ids, stride=1, chunk=source_chunk):
            m = int(next(x for per in part.values() for x in per if x is not None).shape[1])
            part = tokfeat.attach(part, source, ids, start=start, rows=m)
            box = [_kept_mapped(part, mapper, receiver, map_dtype=map_dtype, chunk=map_chunk, cast=cast,
                                start=start, total=total)]
            _apply_gain(box[0], receiver, gain, gain_slots, gain_layers)   # mapped rows only, before the head swap
            del part
            box[0] = {k: [None if x is None else x.to(receiver.layer_devices[i]) for i, x in enumerate(per)]
                      for k, per in box[0].items()}   # rows collect where the receiver holds them (host for a layout)
            if nat is not None:
                got = next(nat)
                rows = int(next(x for per in got.values() for x in per if x is not None).shape[1])
                if rows != m:
                    raise ValueError(f"native_slots: native piece of {rows} rows for a {m}-row source range")
                _put_native(box[0], got, mix, err, op=op, tau=tau, head_dim=hdim, blend=blend, swap=swap,
                            heads={s.name: s.heads for s in receiver.cache.slots})
                del got
            if heads[0] is not None and start < heads[0].length:
                _put_head(box[0], heads, positions[start:start + m])
            start += m
            yield box.pop()     # never hold the range across a yield
        if nat is not None:
            if next(nat, None) is not None:
                raise ValueError("native_slots: the native capture has more pieces than the source")
            if err is not None:
                _log_mix(err, mix, total, op, tau)

    stream = getattr(receiver, "from_slot_stream", None)
    if stream is not None and not frozen and not torch.is_grad_enabled():
        return stream(ranges(), length=total, dtype=dtype)
    return _from_mapped(_joined(list(ranges())), receiver, positions=positions, dtype=dtype, frozen=frozen,
                        heads=None)


def _joined(parts: list[Slots]) -> Slots:
    """Consecutive mapped row ranges joined per layer, one layer's copy at a time; empties ``parts``."""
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
