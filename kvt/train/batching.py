"""Stage-2 forwards through a (source, receiver) pair, one example or one first-fit pack per forward, never padded.
SOURCE prefill -> map -> STUDENT continuation on the frozen mapped prefix; TEACHER = the receiver on prefix + cont
(final hidden states memoised, logits via :func:`output_head`). Packing is exact: each example's outputs equal those of
its own forward. :func:`resolve_speed` sizes the exact speed knobs from free memory (the minimum over ranks under
TP)."""

from __future__ import annotations

import functools
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from kvt import paths
from kvt.config.keys import teacher_key
from kvt.config.schema import LossConfig, SpeedConfig
from kvt.data.base import Example
from kvt.dist import tp
from kvt.maps import bridge
from kvt.maps.artifact import SlotMap
from kvt.maps.stored import StoredSource
from kvt.models.base import ModelAdapter, PerLayerTrace, Slots, sdpa_checkpoint_context, sdpa_no_cudnn
from kvt.models.placement import on_device, room
from kvt.train.base import StudentOut, TeacherMemo, TeacherOut
from kvt.train.loss_terms import LOSS_TERMS, compute_loss, copy_rows, selection_kl_per_example, traced
from kvt.train.teacher import TeacherCache


# ------------------------------------------------------------------------------------------------- example fields
def mask_rows(ex: Example) -> Tensor:
    """The supervised continuation rows of ``ex`` (indices of ``Example.mask``)."""
    return torch.tensor([j for j, b in enumerate(ex.mask) if b], dtype=torch.long)


def per_layer_layers(n_layers: int, every: int) -> tuple[int, ...]:
    """Layers of a per-layer loss term: every ``every``-th ((i + 1) % every == 0) plus the last."""
    return tuple(sorted({i for i in range(n_layers) if (i + 1) % every == 0} | {n_layers - 1}))


def _ids(tokens: Sequence[int], device: torch.device) -> Tensor:
    return on_device(torch.tensor([list(tokens)], dtype=torch.long), device)


@contextmanager
def recompute_layers(layers: Sequence[nn.Module], enabled: bool) -> Iterator[None]:
    """Run every module in ``layers`` under non-reentrant checkpointing (exact); needs a cache whose forward does not
    mutate it."""
    if not enabled:
        yield
        return
    saved = []
    for layer in layers:
        saved.append((layer, layer.__dict__.get("forward")))
        layer.forward = functools.partial(checkpoint, layer.forward, use_reentrant=False,
                                          context_fn=sdpa_checkpoint_context)   # recompute = the forward's kernel
    try:
        yield
    finally:
        for layer, inst in saved:
            if inst is None:
                del layer.forward
            else:
                layer.forward = inst


# ------------------------------------------------------------------------------------------------- objective
def _broadcast_slots(slots: Slots | None, *, src: int) -> Slots:
    """Rank ``src``'s source ``slots`` on every rank (None elsewhere); a ``bridge.stacked`` slot comes back as views of
    one buffer."""
    meta = None
    if slots is not None:
        meta = {}
        for name, per in slots.items():
            base = _stack_base(per)
            meta[name] = (("stacked", tuple(base.shape), base.dtype, [t is None for t in per]) if base is not None else
                          ("list", [None if t is None else (tuple(t.shape), t.dtype) for t in per], None, None))
    meta = tp.agree_obj(meta, src=src)
    out: Slots = {}
    dev = tp.device()
    for name, (kind, shape, dtype, holes) in meta.items():
        per = slots[name] if slots is not None else None
        if kind == "stacked":
            buf = _stack_base(per) if per is not None else torch.empty(shape, dtype=dtype, device=dev)
            tp.broadcast(buf, src=src)
            views = iter(buf.unbind(2))
            out[name] = [None if hole else next(views) for hole in holes]
        else:
            got: list[Tensor | None] = []
            for j, m in enumerate(shape):
                if m is None:
                    got.append(None)
                    continue
                t = per[j].contiguous() if per is not None else torch.empty(m[0], dtype=m[1], device=dev)
                tp.broadcast(t, src=src)
                got.append(t if per is None else per[j])   # the source rank keeps its own tensor
            out[name] = got
    return out


def _stack_base(per: Sequence[Tensor | None]) -> Tensor | None:
    """The contiguous ``[B, T, n, w]`` buffer whose ``unbind(2)`` views are the live tensors of ``per``, or None."""
    live = [t for t in per if t is not None]
    base = live[0]._base if live else None
    if base is None or base.ndim != 4 or not base.is_contiguous() or base.shape[2] != len(live):
        return None
    views = base.unbind(2)
    ok = all(t.shape == v.shape and t.stride() == v.stride() and t.data_ptr() == v.data_ptr()
             for t, v in zip(live, views, strict=True))
    return base if ok else None


class PairObjective:
    """The stage-2 objective over a (source, receiver) pair: teacher memo, held-out source cache and host tier (exact),
    copy-weighted KL when ``copy_weight`` > 0."""

    def __init__(self, src: ModelAdapter, tgt: ModelAdapter, teacher: TeacherMemo, *, teacher_topk: int | None,
                 speed: Stage2Speed, device: torch.device | str, memo_train: bool, copy_weight: float = 0.0,
                 copy_ngram: int = 2) -> None:
        self.src, self.tgt, self.teacher, self.topk = src, tgt, teacher, teacher_topk
        self.copy_weight, self.copy_ngram = float(copy_weight), int(copy_ngram)
        self._copy: dict[int, tuple[Example, list[bool]]] = {}
        self.speed, self.device, self.memo_train = speed, torch.device(device), memo_train
        self._keys: dict[int, tuple[Example, str]] = {}
        self._rows: dict[int, tuple[Example, Tensor | None]] = {}
        self._src_cache: dict[tuple[int, ...], tuple[tuple[Example, ...], Slots]] = {}
        self.src_cache_bytes = 0
        self._held_teacher: dict[str, Tensor] = {}                     # held-out teacher states in host RAM
        self.held_teacher_bytes = 0
        self.check_s: dict[str, float] = {}     # the last held-out check's seconds per phase (device-synced)
        self._times: dict[str, float] | None = None
        self._ahead: list[tuple[Example, ...]] = []                   # scheduled packs (:meth:`schedule`)
        self._ready: dict[tuple[int, ...], tuple[tuple[Example, ...], Slots]] = {}   # their prefetched slots
        self.stored = isinstance(src, StoredSource)     # two-phase: source slots read from scratch
        self.split_source = (tp.active and getattr(src, "tp", None) is None and speed.ahead_bytes > 0
                             and not self.stored)
        self.head = output_head(tgt)
        self._head_checked = False
        self.packable = speed.pack_bytes > 0 and not speed.recompute and callable(getattr(tgt, "pack", None)) and (
            src.can_pack if self.stored else callable(getattr(src, "pack", None)))
        if isinstance(teacher, TeacherCache) and speed.memo_bytes is not None:   # the plan's share of the room
            teacher.budget = min(teacher.budget, speed.memo_bytes)

    @contextmanager
    def _timed(self, phase: str) -> Iterator[None]:
        """Add the block's device-synced seconds to ``phase`` while a held-out check times itself (else a no-op)."""
        if self._times is None:
            yield
            return
        sync = torch.cuda.synchronize if self.device.type == "cuda" else (lambda _d: None)
        sync(self.device)
        t0 = time.perf_counter()
        yield
        sync(self.device)
        self._times[phase] = self._times.get(phase, 0.0) + time.perf_counter() - t0

    def rows(self, ex: Example) -> Tensor | None:
        """The supervised rows of ``ex`` on ``device`` (None = every row), built once per example."""
        hit = self._rows.get(id(ex))
        if hit is None:
            self._rows[id(ex)] = hit = (ex, None if all(ex.mask) else on_device(mask_rows(ex), self.device))
        return hit[1]

    def copy_flags(self, ex: Example) -> list[bool]:
        """Copy flags of ``ex``'s supervised rows (``loss_terms.copy_rows``), built once."""
        hit = self._copy.get(id(ex))
        if hit is None:
            flags = copy_rows(ex.prefix, ex.cont, self.copy_ngram)
            self._copy[id(ex)] = hit = (ex, [f for f, m in zip(flags, ex.mask, strict=True) if m])
        return hit[1]

    # -------------------------------------------------------------------------------------------- teacher
    def teacher_key(self, ex: Example) -> str:
        hit = self._keys.get(id(ex))
        if hit is None:
            key = teacher_key(receiver=self.tgt.spec, example_id=ex.id, prefix=ex.prefix, cont=ex.cont)
            self._keys[id(ex)] = hit = (ex, key)
        return hit[1]

    def _capture(self, cfg: LossConfig):  # noqa: ANN202 - AbstractContextManager[PerLayerTrace]
        """The receiver's per-layer capture for the per-layer terms of ``cfg`` (the union of their layers)."""
        n = self.tgt.cache.n_layers
        layers = sorted({i for k, t in cfg.terms.items() if LOSS_TERMS[k].trace is not None
                         for i in per_layer_layers(n, t.layer_every)})  # type: ignore[union-attr]
        fields = traced(cfg)
        return self.tgt.per_layer_capture(layers, attn_out="attn_out" in fields, attn_probs="attn_probs" in fields,
                                          hidden="hidden" in fields)

    def logits(self, hidden: Tensor) -> Tensor:
        """Receiver logits of final hidden rows ``hidden`` [N, d] on ``device`` (its output embedding)."""
        return self.head(hidden.to(self.head.weight.device)).to(self.device)

    def _teacher_forward(self, ex: Example, cfg: LossConfig | None = None) -> tuple[Tensor, PerLayerTrace | None]:
        """Teacher final hidden states [c, d] at every continuation row (+ ``cfg``'s per-layer trace, captured on the
        continuation queries only; float noise vs one forward)."""
        tgt, c = self.tgt, len(ex.cont)
        dev = tgt.input_device
        ids = _ids((*ex.prefix, *ex.cont), dev)
        fed: list[Tensor] = []
        hook = self.head.register_forward_pre_hook(lambda _m, args: fed.append(args[0]))
        tr = None
        try:
            with torch.no_grad(), sdpa_no_cudnn(), tgt.unrecorded():   # one-off length: no cuDNN plan build
                if cfg is not None:
                    p = len(ex.prefix)
                    cache = tgt.new_cache(1)
                    if p:
                        tgt.forward(ids[:, :p], cache, logits_to_keep=1,
                                    position_ids=torch.arange(p, device=dev)[None])
                    with self._capture(cfg) as tr:
                        out = tgt.forward(ids[:, p:], cache, logits_to_keep=c,
                                          position_ids=torch.arange(p, p + c, device=dev)[None])
                else:
                    out = tgt.prefill(ids, logits_to_keep=c)
        finally:
            hook.remove()
        hidden = torch.cat([f[0] for f in fed])[-c:]    # a chunked prefill feeds the head chunk by chunk
        if not self._head_checked:
            _check_head(self.logits(hidden), out.logits[0].to(self.device))
            self._head_checked = True
        return hidden, tr

    def teacher_hidden(self, ex: Example, *, heldout: bool) -> Tensor:
        """The teacher's final hidden states [c, d] of ``ex`` (held-out host tier, then the memo)."""
        key = self.teacher_key(ex)
        held = self._held_teacher.get(key) if heldout else None
        if held is not None:
            return held.to(self.device, non_blocking=True)
        hidden = self.teacher.get(key)
        if hidden is None:
            hidden = self._teacher_forward(ex)[0]
            if heldout or self.memo_train:
                self.teacher.put(key, hidden)
        nb = hidden.numel() * hidden.element_size()     # equal on every rank: TP ranks hold the same keys
        if heldout and self.held_teacher_bytes + nb <= self.speed.held_teacher_bytes:
            host = hidden.detach().to("cpu", copy=True)
            self._held_teacher[key] = host.pin_memory() if self.device.type == "cuda" else host
            self.held_teacher_bytes += nb
        return hidden

    def _teacher_at(self, hidden: Tensor, rows: Tensor | None) -> TeacherOut:
        """TeacherOut at ``rows`` (None = all): logits, or the renormalised top-K support, on ``device``."""
        logits = self.logits(hidden if rows is None else hidden[rows.to(hidden.device)])
        if self.topk is None:
            return TeacherOut(logits=logits, topk_values=None, topk_indices=None, trace=None)
        top_p, top_i = torch.topk(torch.softmax(logits.float(), dim=-1), self.topk, dim=-1)
        return TeacherOut(logits=None, topk_values=top_p / top_p.sum(-1, keepdim=True), topk_indices=top_i,
                          trace=None)

    def teacher_out(self, ex: Example, *, heldout: bool) -> TeacherOut:
        """The TeacherOut of ``ex`` over every continuation row (memo first)."""
        return self._teacher_at(self.teacher_hidden(ex, heldout=heldout), None)

    def _teacher_pack(self, exs: Sequence[Example], hidden: Sequence[Tensor]) -> TeacherOut:
        """TeacherOut of ``exs`` at their supervised rows, concatenated (one output-embedding GEMM)."""
        rows = [self.rows(e) for e in exs]
        h = torch.cat([hd if r is None else hd[r.to(hd.device)] for hd, r in zip(hidden, rows, strict=True)])
        return self._teacher_at(h, None)

    def _pack_teacher(self, ex: Example, hidden: Tensor) -> TeacherOut:
        """The TeacherOut of ``ex`` at its supervised rows."""
        return self._teacher_pack([ex], [hidden])

    # -------------------------------------------------------------------------------------------- source
    def _source_forward(self, exs: Sequence[Example], hold: int = 0) -> Slots:
        """The source slots of ``exs`` from this rank's own prefill (no grad), or from scratch (two-phase; ``hold``:
        ``SlotStore.get``)."""
        if self.stored:
            return self.src.slots([e.source_ids for e in exs], hold=hold)
        with torch.no_grad():
            if len(exs) == 1:   # a one-off length: no per-shape cuDNN plan build (packed sources run flash varlen)
                with sdpa_no_cudnn():
                    return bridge.source_slots(self.src, _ids(exs[0].source_ids, self.src.input_device))
            return bridge.packed_source_slots(self.src, [e.source_ids for e in exs])

    def schedule(self, groups: Sequence[Sequence[Example]]) -> None:
        """Announce the packs :meth:`source` is asked for next (TP with a replicated source; else no-op). Every rank
        must schedule the same packs."""
        if not self.split_source:
            return
        self._ahead = [tuple(g) for g in groups if tuple(id(e) for e in g) not in self._src_cache]
        self._ready.clear()

    def _prefetch(self) -> None:
        """Prefill the next window of scheduled packs one per rank and broadcast the slots (bitwise what every rank
        would compute); bounded by ``speed.ahead_bytes``."""
        sb = self.speed.source_bytes
        win, extra = [self._ahead.pop(0)], 0
        while self._ahead and len(win) < tp.world:
            nb = sb * sum(len(e.source_ids) for e in self._ahead[0])
            if extra + nb > self.speed.ahead_bytes:
                break
            extra += nb
            win.append(self._ahead.pop(0))
        if len(win) == 1:
            self._ready[tuple(id(e) for e in win[0])] = (win[0], self._source_forward(win[0]))
            return
        mine = self._source_forward(win[tp.rank]) if tp.rank < len(win) else None
        for i, exs in enumerate(win):
            self._ready[tuple(id(e) for e in exs)] = (exs, _broadcast_slots(mine if i == tp.rank else None, src=i))
        del mine

    def source(self, exs: Sequence[Example], *, heldout: bool) -> Slots:
        """Source slots ``[1, sum p, w]`` per layer of ``exs`` (one packed prefill, no grad); held-out ones are cached
        up to the budget."""
        key = tuple(id(e) for e in exs)
        hit = self._src_cache.get(key)
        if hit is not None:
            return hit[1]
        if key not in self._ready and self._ahead and tuple(id(e) for e in self._ahead[0]) == key:
            self._prefetch()
        ready = self._ready.pop(key, None)
        slots = ready[1] if ready is not None else self._source_forward(
            exs, hold=self.speed.held_src_bytes if heldout else 0)
        if heldout and self.speed.src_cache_bytes > 0:
            nb = sum(t.numel() * t.element_size() for per in slots.values() for t in per if t is not None)
            if self.src_cache_bytes + nb <= self.speed.src_cache_bytes:
                slots = {k: [None if t is None else t.to(self.device) for t in per] for k, per in slots.items()}
                self._src_cache[key] = (tuple(exs), slots)
                self.src_cache_bytes += nb
        return slots

    # -------------------------------------------------------------------------------------------- student
    def packs(self, examples: Sequence[Example]) -> list[list[int]]:
        """Indices of ``examples`` grouped first fit within ``speed.pack_bytes`` (singletons when the pair cannot pack).
        Exact."""
        if not self.packable:
            return [[i] for i in range(len(examples))]
        packs: list[list[int]] = []
        room: list[int] = []
        for i, e in enumerate(examples):
            need = self.speed.example_bytes(e)
            j = next((j for j, r in enumerate(room) if r >= need), None)
            if j is None:
                packs.append([i])
                room.append(self.speed.pack_bytes - need)
            else:
                packs[j].append(i)
                room[j] -= need
        return packs

    def student(self, exs: Sequence[Example], mapper: bridge.Mapper, *, map_dtype: torch.dtype | None,
                heldout: bool, cfg: LossConfig | None = None) -> tuple[StudentOut, PerLayerTrace | None]:
        """Student logits of ``exs`` at their supervised rows through ``mapper`` (SlotMap = eval, callable = training),
        one forward; + ``cfg``'s trace (one example only)."""
        tgt = self.tgt
        dev = tgt.input_device
        p, c = [len(e.prefix) for e in exs], [len(e.cont) for e in exs]
        positions = torch.cat([torch.arange(n, device=dev) for n in p])
        heads = [bridge.HeadRows(slots=bridge.native_head_slots(tgt, e.prefix[:e.head]), length=e.head) if e.head
                 else None for e in exs]          # each example's chat-head rows are the receiver's own
        with self._timed("source"):
            slots = self.source(exs, heldout=heldout)
        with self._timed("map"):
            cache = bridge.mapped_cache(slots, mapper, tgt, positions=positions, map_dtype=map_dtype,
                                        frozen=not isinstance(mapper, SlotMap), chunk=self.speed.map_chunk, head=heads)
        del slots
        ids = _ids([t for e in exs for t in e.cont], dev)
        pos = torch.cat([torch.arange(a, a + b, device=dev) for a, b in zip(p, c, strict=True)])[None]
        rows = [self.rows(e) for e in exs]
        example = torch.cat([torch.full((n if r is None else int(r.shape[0]),), i, dtype=torch.long)
                             for i, (n, r) in enumerate(zip(c, rows, strict=True))])
        example = example.pin_memory() if self.device.type == "cuda" else example
        copy = None
        if self.copy_weight > 0:
            copy = torch.tensor([f for e in exs for f in self.copy_flags(e)], dtype=torch.bool)
            copy = copy.pin_memory() if self.device.type == "cuda" else copy
        tr = None
        # lengths vary per step: cuDNN's per-shape fused graphs failed mid-run; flash / mem-efficient agree to bf16
        with sdpa_no_cudnn(), self._timed("forward"):
            if len(exs) == 1:
                if cfg is not None:
                    with self._capture(cfg) as tr:
                        out = tgt.forward(ids, cache, position_ids=pos, logits_to_keep=c[0])
                else:
                    on = torch.is_grad_enabled() and self.speed.recompute
                    with recompute_layers(tgt.decoder_layers(), enabled=on):
                        out = tgt.forward(ids, cache, position_ids=pos, logits_to_keep=c[0])
                logits = out.logits[0] if rows[0] is None else out.logits[0][rows[0].to(out.logits.device)]
            else:
                starts = [sum(c[:i]) for i in range(len(c))]
                keep: int | Tensor = sum(c)
                if any(r is not None for r in rows):
                    keep = torch.cat([torch.arange(s0, s0 + n, device=dev) if r is None else r.to(dev) + s0
                                      for s0, n, r in zip(starts, c, rows, strict=True)])
                with tgt.pack(c, [a + b for a, b in zip(p, c, strict=True)]):  # type: ignore[attr-defined]
                    out = tgt.forward(ids, tgt.pack_prefix(cache, p, c), position_ids=pos,  # type: ignore[attr-defined]
                                      logits_to_keep=keep)
                logits = out.logits[0]
        del out
        return StudentOut(logits=logits.to(self.device), example=example, trace=None, copy=copy), tr

    def _pack_traces(self, ex: Example, s_tr: PerLayerTrace, t_tr: PerLayerTrace) -> tuple[PerLayerTrace,
                                                                                           PerLayerTrace]:
        """Both traces at the supervised rows; attention maps ``[R, H, p + c]`` over the example's keys."""
        dev = self.device
        rows = self.rows(ex)
        s_rows = t_rows = slice(None) if rows is None else rows
        s_out, t_out = PerLayerTrace(), PerLayerTrace()
        for name in ("attn_out", "hidden", "attn_probs"):
            s_map, t_map = getattr(s_tr, name), getattr(t_tr, name)
            for li in s_map:
                s, t = s_map[li][0].to(dev), t_map[li][0].to(dev)
                if name == "attn_probs":       # [H, Q, K] -> [R, H, K]
                    s, t = s[:, s_rows].transpose(0, 1), t[:, t_rows].transpose(0, 1)
                else:
                    s, t = s[s_rows], t[t_rows]
                getattr(s_out, name)[li], getattr(t_out, name)[li] = s, t
        return s_out, t_out

    # -------------------------------------------------------------------------------------------- objectives
    def losses(self, exs: Sequence[Example], mapper: bridge.Mapper, cfg: LossConfig) -> Tensor:
        """Training losses [n] of ``exs`` under ``cfg`` (one forward), differentiable in the mapper; weigh with
        ``loss_terms.reduce_weights``."""
        if traced(cfg):
            if len(exs) != 1:
                raise ValueError("per-layer loss terms run one example per forward")
            hidden, t_tr = self._teacher_forward(exs[0], cfg)
            teacher = self._pack_teacher(exs[0], hidden)
            student, s_tr = self.student(exs, mapper, map_dtype=None, heldout=False, cfg=cfg)
            assert s_tr is not None and t_tr is not None
            student.trace, teacher.trace = self._pack_traces(exs[0], s_tr, t_tr)
        else:
            teacher = self._teacher_pack(exs, [self.teacher_hidden(e, heldout=False) for e in exs])
            student, _ = self.student(exs, mapper, map_dtype=None, heldout=False)
        return compute_loss(cfg, student, teacher)

    def loss(self, ex: Example, mapper: bridge.Mapper, cfg: LossConfig) -> Tensor:
        """The training loss of one example (0-d; :meth:`losses`)."""
        return self.losses([ex], mapper, cfg)[0]

    def heldout_kls(self, examples: Sequence[Example], mapper: bridge.Mapper, *,
                    map_dtype: torch.dtype | None = None) -> list[float]:
        """Per held-out example (input order) its selection KL (no grad, packed forwards); phase seconds in
        ``check_s``."""
        vals: list[Tensor | None] = [None] * len(examples)
        packs = self.packs(examples)
        self.schedule([[examples[i] for i in pack] for pack in packs])
        self._times, t0 = {}, time.perf_counter()
        try:
            with torch.no_grad():
                for pack in packs:
                    exs = [examples[i] for i in pack]
                    with self._timed("teacher"):
                        teacher = self._teacher_pack(exs, [self.teacher_hidden(e, heldout=True) for e in exs])
                    student, _ = self.student(exs, mapper, map_dtype=map_dtype, heldout=True)
                    with self._timed("kl"):
                        kls = selection_kl_per_example(student, teacher, self.copy_weight)
                    for i, v in zip(pack, kls.to(self.device).unbind(0), strict=True):
                        vals[i] = v
            out = torch.stack(vals).tolist() if vals else []  # type: ignore[arg-type]
        finally:
            self.check_s, self._times = {**self._times, "total": time.perf_counter() - t0}, None
        return out

    def heldout_kl(self, examples: Sequence[Example], mapper: bridge.Mapper, *,
                   map_dtype: torch.dtype | None = None) -> float:
        """Mean held-out selection KL (python sum in held-out order)."""
        if not examples:
            return float("nan")
        vals = self.heldout_kls(examples, mapper, map_dtype=map_dtype)
        return sum(vals) / len(vals)


# ------------------------------------------------------------------------------------------------- speed
MIN_MAP_CHUNK = 1024    # fewest prefix tokens per map chunk (>= 1024-row GEMMs run at full rate)


def output_head(adapter: ModelAdapter) -> nn.Module:
    """The receiver's output embedding (final hidden states -> logits)."""
    get = getattr(adapter.model, "get_output_embeddings", None)
    head = get() if callable(get) else None
    return adapter.model.lm_head if head is None else head


def _check_head(mine: Tensor, ref: Tensor) -> None:
    """Raise unless the output embedding of the final hidden rows equals the forward's logits (a logit transform, e.g.
    soft-capping, breaks it)."""
    err = float((mine.float() - ref.float()).abs().max())
    if err > 1e-2 * max(float(ref.float().abs().max()), 1e-6):
        raise ValueError(f"the output embedding of the teacher's final hidden states differs from its logits by "
                         f"{err:.3g}: the receiver transforms its logits after the output embedding")


def vocab_size(adapter: ModelAdapter) -> int:
    """Logit width of the receiver (output embedding rows; tokenizer size as a fallback)."""
    head = output_head(adapter)
    if getattr(head, "weight", None) is not None:
        return int(head.weight.shape[0])
    return int(adapter.tok.vocab_size)


def room_bytes(device: torch.device | str, free: int | None = None) -> int:
    """``placement.room`` (``free`` overrides the probe); under TP the minimum over ranks (collective)."""
    r = room(device, free)
    return tp.agree_min(r) if tp.active else r


def saved_bytes_per_token(adapter: ModelAdapter, tokens: int = 64) -> int:
    """Bytes autograd keeps per continuation token of a student forward without recompute; measured by differencing two
    forward lengths (weights excluded)."""
    model, spec, dev = adapter.model, adapter.cache, adapter.input_device
    skip = {t.untyped_storage().data_ptr() for t in (*model.parameters(), *model.buffers())}

    def saved(n: int) -> int:
        seen: dict[int, int] = {}

        def pack(t: Tensor) -> Tensor:
            st = t.untyped_storage()
            if st.data_ptr() not in skip:
                seen[st.data_ptr()] = st.nbytes()
            return t

        prefix = {s.name: [torch.zeros(1, 1, s.width, device=adapter.layer_devices[i], requires_grad=s.trainable)
                           if i in s.layers else None for i in range(spec.n_layers)] for s in spec.slots}
        with adapter.grad_context(), torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
            cache = adapter.from_slots(prefix, positions=torch.zeros(1, dtype=torch.long), dtype=adapter.dtype,
                                       frozen=True)
            adapter.forward(torch.zeros(1, n, dtype=torch.long, device=dev), cache,
                            position_ids=torch.arange(1, n + 1, device=dev)[None], logits_to_keep=1)
        return sum(seen.values())

    return max(0, (saved(2 * tokens) - saved(tokens)) // tokens)


@dataclass(frozen=True)
class Footprint:
    """Estimated bytes per token of one stage-2 forward + backward on the training device, from the slot widths and the
    measured saved activations (:func:`footprint`)."""

    source: int
    prefix: int
    map_token: int
    cont: int
    cont_recompute: int
    teacher_row: int
    logits: int = 0
    saved_prefix: int = 0     # per prefix token, kept for backward over all layers (recompute / no grad: one layer's)
    saved_pair: int = 0       # per (prefix, cont) token pair, likewise
    layers: int = 1

    def example(self, e: Example, *, recompute: bool, grad: bool = True) -> int:
        """Estimated bytes of ``e``'s forward (+ backward when ``grad``), outside the map chunk in flight."""
        saved = len(e.prefix) * (self.saved_prefix + len(e.cont) * self.saved_pair)
        return (len(e.prefix) * self.prefix + len(e.cont) * (self.cont_recompute if recompute else self.cont)
                + (saved if grad and not recompute else -(-saved // self.layers)))


def stage2_token_bytes(a: ModelAdapter, role: str) -> int:
    """Bytes stage 2 holds per prefix token in ``a``'s slots as ``role`` (``"source"`` / ``"receiver"``), incl. a
    source's token features."""
    from kvt.maps import tokfeat

    f = getattr(a, "stage2_token_bytes", None)
    own = int(f(role)) if callable(f) else a.cache.bytes_per_token(a.dtype.itemsize)
    return own + (tokfeat.token_bytes(a) if role == "source" else 0)


def footprint(src: ModelAdapter, tgt: ModelAdapter, *, probe: bool) -> Footprint:
    """The pair's :class:`Footprint` (``probe=False``: no activation probe, ``act`` = 0, for held-out-only plans)."""
    item = tgt.dtype.itemsize
    s, t = stage2_token_bytes(src, "source"), stage2_token_bytes(tgt, "receiver")
    n_layers, d, vocab = tgt.cache.n_layers, int(output_head(tgt).weight.shape[1]), vocab_size(tgt)
    own_act = getattr(tgt, "stage2_act_bytes", None)
    act = (int(own_act()) if callable(own_act) else saved_bytes_per_token(tgt)) if probe else 0
    own_prefix = getattr(tgt, "stage2_prefix_bytes", None)    # e.g. a hybrid's fold rebuilt in backward (qwen3_5)
    extra = int(own_prefix()) if callable(own_prefix) and probe else 0
    own_saved = getattr(tgt, "stage2_saved_bytes", None)      # e.g. an MLA receiver's expanded K / V and masks
    saved = tuple(map(int, own_saved())) if callable(own_saved) and probe else (0, 0)
    return Footprint(source=s, prefix=s + max(s, 3 * t) + extra, map_token=3 * t, cont=act + 2 * act // n_layers + 16 * vocab,
                     cont_recompute=n_layers * d * item + 3 * act // n_layers + 16 * vocab, teacher_row=d * item,
                     logits=16 * vocab, saved_prefix=saved[0], saved_pair=saved[1], layers=n_layers)


def device_shares(src: ModelAdapter, tgt: ModelAdapter, fp: Footprint, device: torch.device) -> dict[torch.device, float]:
    """Per device of the pair, the largest share of one forward's :class:`Footprint` bytes it holds (``{device: 1}`` on
    one device)."""
    def by_layer(a: ModelAdapter) -> dict[torch.device, float]:
        devs = [torch.device(d) for d in a.layer_devices]
        return {d: devs.count(d) / len(devs) for d in set(devs)}

    ss, rs = by_layer(src), by_layer(tgt)
    devs = set(ss) | set(rs) | {device}
    if len(devs) == 1:
        return {device: 1.0}
    rec_prefix, rec_cont = fp.prefix - fp.source, fp.cont - fp.logits
    return {d: max((ss.get(d, 0.0) * fp.source + rs.get(d, 0.0) * rec_prefix) / max(fp.prefix, 1),
                   (rs.get(d, 0.0) * rec_cont + (fp.logits if d == device else 0)) / max(fp.cont, 1))
            for d in devs}


def query_heads(adapter: ModelAdapter) -> int:
    """The receiver's query heads (``num_attention_heads``; else the most heads of a cache slot)."""
    cfg = getattr(getattr(adapter, "model", None), "config", None)
    get = getattr(cfg, "get_text_config", None)
    text = get(decoder=True) if callable(get) else cfg
    n = getattr(text, "num_attention_heads", None)
    return int(n) if isinstance(n, int) else max(s.heads for s in adapter.cache.slots)


def trace_bytes(tgt: ModelAdapter, cfg: LossConfig) -> Callable[[Example], int] | None:
    """Extra bytes a per-layer trace adds to one TRAINING example's forward + backward; None when ``cfg`` has no
    per-layer terms."""
    fields = traced(cfg)
    if not fields:
        return None
    n = tgt.cache.n_layers
    layers = {i for k, t in cfg.terms.items() if LOSS_TERMS[k].trace is not None
              for i in per_layer_layers(n, t.layer_every)}  # type: ignore[union-attr]
    heads, item = query_heads(tgt), tgt.dtype.itemsize
    head_dim = max(s.head_dim for s in tgt.cache.slots)
    d = int(output_head(tgt).weight.shape[1])
    rows_per = 2 * 4 * d * (("attn_out" in fields) + ("hidden" in fields))

    def extra(e: Example) -> int:
        c, k = len(e.cont), len(e.prefix) + len(e.cont)
        a = c * heads * k
        probs = (a * (4 + 2 * item) + 2 * heads * k * head_dim * item) if "attn_probs" in fields else 0
        transient = a * (4 + item) if "attn_probs" in fields else 0
        return len(layers) * (probs + c * rows_per) + transient

    return extra


@dataclass(frozen=True)
class Stage2Speed:
    """Resolved exact speed knobs of one stage 2 (recorded, never hashed); 0 / None = off, whole prefix or explicit
    memo."""

    recompute: bool
    src_cache_bytes: int
    pack_bytes: int = 0
    map_chunk: int | None = None
    prefix_bytes: int = 0
    cont_bytes: int = 0
    memo_bytes: int | None = None
    source_bytes: int = 0
    ahead_bytes: int = 0
    held_src_bytes: int = 0       # host tier of held-out stored source items (two-phase)
    held_teacher_bytes: int = 0   # host tier of held-out teacher states

    def example_bytes(self, e: Example) -> int:
        """Estimated bytes of ``e`` in a packed forward (:meth:`PairObjective.packs`)."""
        return len(e.prefix) * self.prefix_bytes + len(e.cont) * self.cont_bytes

    def record(self) -> dict[str, object]:
        return dict(self.__dict__)


def held_host(speed: SpeedConfig, src: ModelAdapter, heldout: Sequence[Example], fp: Footprint, *,
              memo_full: bool) -> tuple[int, int]:
    """(source, teacher) bytes of the held-out host tier: teacher states first (none when the memory memo holds every
    row), the stored source items get the rest."""
    teacher = 0 if memo_full else sum(len(e.cont) for e in heldout) * fp.teacher_row
    items = {tuple(e.source_ids) for e in heldout} if isinstance(src, StoredSource) else set()
    source = sum(src.item_bytes(p) for p in items)    # type: ignore[attr-defined]
    if speed.heldout_host_gb == "auto":
        budget = min(teacher + source, room("cpu") // (2 * tp.world))   # the ranks share the host
    else:
        budget = int(float(speed.heldout_host_gb) * 2 ** 30)
    return budget - min(teacher, budget), min(teacher, budget)


def resolve_speed(speed: SpeedConfig, *, src: ModelAdapter, tgt: ModelAdapter, train: Sequence[Example],
                  heldout: Sequence[Example], device: torch.device | str, free: int | None = None,
                  trace: Callable[[Example], int] | None = None) -> Stage2Speed:
    """Explicit ``SpeedConfig`` values win; ``"auto"`` ones come from one plan of the room against :class:`Footprint`
    (memo, recompute, map chunk, source cache, packs, TP prefetch, held-out host tier). Every knob is exact."""
    dev = torch.device(device)
    fp = footprint(src, tgt, probe=bool(train))
    p_max = max((len(e.prefix) for e in (*train, *heldout)), default=0)

    def need(exs: Sequence[Example], rc: bool) -> int:
        return max((fp.example(e, recompute=rc) for e in exs), default=0)

    def need_heldout() -> int:                 # held-out KL runs under no_grad (PairObjective.heldout_kls)
        return max((fp.example(e, recompute=False, grad=False) for e in heldout), default=0)

    def need_train(rc: bool) -> int:
        if trace is None:
            return need(train, rc)
        return max((fp.example(e, recompute=False) + trace(e) for e in train), default=0)

    shares = device_shares(src, tgt, fp, dev)
    rooms = {d: room_bytes(d, free if d == dev else None) for d in shares}

    def most(own: int) -> int:
        """The largest forward every device holds with ``own`` bytes on ``device``."""
        return int(min((rooms[d] - (own if d == dev else 0)) / sh for d, sh in shares.items() if sh > 0))

    map_min = fp.map_token * min(p_max, MIN_MAP_CHUNK)
    floor = max(need_train(True), need_heldout())
    memo = max(0, min(sum(len(e.cont) for e in (*train, *heldout)) * fp.teacher_row,
                      rooms[dev] - int(shares[dev] * floor) - map_min))
    rooms[dev] -= memo
    if trace is not None:
        recompute = False                    # a traced forward keeps its graph (module doc)
    elif speed.recompute == "auto":
        recompute = bool(train) and need(train, False) > most(map_min)
    else:
        recompute = bool(speed.recompute)
    fwd = max(need_train(recompute), need_heldout())
    left = rooms[dev] - int(shares[dev] * fwd)
    chunk = None if fp.map_token * p_max <= left else max(MIN_MAP_CHUNK, left // fp.map_token)
    left -= fp.map_token * min(p_max, chunk or p_max)
    if speed.heldout_src_cache_gb == "auto":
        src_cache = max(0, min(sum(len(e.prefix) for e in heldout) * fp.source, left))
    else:
        src_cache = int(float(speed.heldout_src_cache_gb) * 2 ** 30)
    own = fp.map_token * min(p_max, chunk or p_max) + src_cache
    pack = 0 if recompute else fwd + max(0, most(own) - fwd) // 2
    ahead = 0
    if (tp.active and getattr(src, "tp", None) is None and fp.source > 0        # split source prefills (PairObjective)
            and not isinstance(src, StoredSource)
            and paths.tp_split_source()):        # KVT_TP_SPLIT_SOURCE "0": every rank prefills every pack
        ratio = max((len(e.prefix) * fp.source / max(1, len(e.prefix) * fp.prefix + len(e.cont) * fp.cont)
                     for e in (*train, *heldout)), default=0.0)               # source share of an example's bytes
        ahead = max(0, min(int((tp.world - 1) * ratio * max(pack, fwd)),    # world - 1 packs' slots, at most
                           (most(own) - max(pack, fwd)) // 2))                 # half the slack a pack leaves
    held_src, held_teacher = held_host(speed, src, heldout, fp, memo_full=memo >= sum(
        len(e.cont) for e in (*train, *heldout)) * fp.teacher_row)
    plan = Stage2Speed(recompute=recompute, src_cache_bytes=src_cache, pack_bytes=pack, map_chunk=chunk,
                       prefix_bytes=fp.prefix, cont_bytes=fp.cont, source_bytes=fp.source, ahead_bytes=ahead,
                       held_src_bytes=held_src, held_teacher_bytes=held_teacher,
                       memo_bytes=memo if (speed.teacher_memo_gpu_gb if dev.type == "cuda"
                                           else speed.teacher_memo_gb) == "auto" else None)
    return tp.agree_obj(plan) if tp.active else plan       # tensor parallel: every rank runs rank 0's plan
