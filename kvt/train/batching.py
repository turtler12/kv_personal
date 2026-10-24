"""Stage-2 forwards through a (source, receiver) pair, one example or one PACK of examples per forward, never
padded. With ``p`` = prefix length and ``c`` = continuation length, an example takes three forwards:

* SOURCE prefill of ``Example.source_ids`` -> its RoPE-free slots ``[1, p, w]`` (``kvt.maps.bridge.source_slots``).
* STUDENT: the mapped prefix (``bridge.mapped_cache``; its first ``Example.head`` rows the receiver's own chat-head
  rows, D27) as a frozen receiver cache at positions ``0..p-1``, then the
  continuation at ``p..p+c-1`` with no mask: each query sees the whole prefix and the continuation causally, which the
  adapters run as lower-right causal attention without a materialised mask (flash on CUDA). Logits of continuation
  row j are the next-token distribution after ``cont[j]``.
* TEACHER: the receiver on the whole example (prefix + cont) alone, keeping its final hidden states at the last
  ``c`` rows (the output-embedding input; memoised, ``kvt.train.teacher``); the logits at the supervised rows are the
  output embedding of those rows (:func:`output_head`), applied at every visit.

Packing (:meth:`PairObjective.packs`): a short example (a ~100-token prompt + 1024 rows) is bound by kernel-launch and
Python overhead, not by the GPU. When both adapters can ``pack`` (GQA), examples are grouped first fit up to
``Stage2Speed.pack_bytes`` (from free memory) and each group runs as ONE source prefill, ONE map application and ONE
student forward (the adapters' ``pack``: B = 1, every example attending only to its own keys, flash varlen on CUDA),
whose loss is the per-example losses (``StudentOut.example``) and whose backward is one pass. Exact: each example's
outputs are those of its own forward; only kernel tiling changes. A long example stays alone. Padding would add pad
FLOPs and a 2-D mask (and the mask is what keeps attention off flash), so nothing is ever padded.

Supervised rows = ``Example.mask`` (the only loss mask; built by ``kvt/data/examples.py``): every output is packed at
exactly those rows; a teacher memo entry holds every continuation row, so one entry serves any mask. Index tensors are
built on the host and sent with non-blocking copies from page-locked memory, so a forward never waits on the host.
Copy-weighted KL (``KLTerm.copy_weight`` > 0, ``PairObjective(copy_weight=..., copy_ngram=...)``): the copy-row flags
of each example's supervised rows (``loss_terms.copy_rows``, from token ids only) are built once per example on the
host and ride along as ``StudentOut.copy``; no extra forward, the teacher memo untouched.

Long context: the map runs ``Stage2Speed.map_chunk`` prefix tokens at a time (``bridge.map_chunked``; row-wise, so
exact), so its fp32 intermediates never exist for the whole prefix; memory is linear in the prefix (about the source
slots plus two to three receiver caches per token, :class:`Footprint`) and the plan (:func:`resolve_speed`) picks
the chunk, recompute, the held-out source cache and packs from the room on the device, with the receiver's saved
activations per token measured (:func:`saved_bytes_per_token`), not assumed. The teacher and source prefills follow
the adapters' ``prefill_chunk``.

:class:`PairObjective` ties the forwards to a mapper, the teacher memo and the held-out source cache: the training
objective of ``kl_distill`` and the shared held-out KL evaluator. A mapper is the TrainableMap (training path: fp32,
frozen grad-carrying prefix) or a SlotMap applied at ``map_dtype`` (eval path: a plain cache, as the old HeteroFold /
task-trace checks). :func:`resolve_speed` sizes the exact speed knobs from free memory.

Tensor parallelism (``docs/TP.md``): the receiver is head-sharded (local cache widths and saved activations, so the
plan is per rank), the source replicated, logits identical on every rank. Every rank must run the same forwards (each
holds collectives), so the room is the minimum over ranks (:func:`room_bytes`) and the resolved knobs are rank 0's
(:func:`resolve_speed`): packs, chunks and memo budgets agree.
"""

from __future__ import annotations

import functools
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
from kvt.models.base import ModelAdapter, PerLayerTrace, Slots, sdpa_checkpoint_context, sdpa_no_cudnn
from kvt.models.placement import free_bytes, on_device
from kvt.train.base import StudentOut, TeacherMemo, TeacherOut
from kvt.train.loss_terms import LOSS_TERMS, compute_loss, copy_rows, selection_kl_per_example, traced
from kvt.train.teacher import TeacherCache


# ------------------------------------------------------------------------------------------------- example fields
def mask_rows(ex: Example) -> Tensor:
    """The supervised continuation rows of ``ex`` (indices of ``Example.mask``)."""
    return torch.tensor([j for j, b in enumerate(ex.mask) if b], dtype=torch.long)


def per_layer_layers(n_layers: int, every: int) -> tuple[int, ...]:
    """Layers of a per-layer loss term: every ``every``-th ((i + 1) % every == 0) plus the last (old rule)."""
    return tuple(sorted({i for i in range(n_layers) if (i + 1) % every == 0} | {n_layers - 1}))


def _ids(tokens: Sequence[int], device: torch.device) -> Tensor:
    return on_device(torch.tensor([list(tokens)], dtype=torch.long), device)


@contextmanager
def recompute_layers(layers: Sequence[nn.Module], enabled: bool) -> Iterator[None]:
    """Every module in ``layers`` runs under non-reentrant ``torch.utils.checkpoint`` (re-run in backward; exact),
    the old ``distill.recompute_layers_in_backward``. Needs a cache whose forward does not mutate it (a frozen
    prefix). Wraps the instance ``forward`` and restores it on exit."""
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
    """Rank ``src``'s source ``slots`` on every rank (``slots`` = None elsewhere), laid out as there: a slot stacked by
    ``bridge.stacked`` (its layers views of one ``[B, T, n, w]`` buffer) goes as that one buffer and comes back as the
    same views; any other slot tensor by tensor."""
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
    """The contiguous ``[B, T, n, w]`` buffer whose ``unbind(2)`` views are the live tensors of ``per`` in order
    (``bridge.stacked``), or None."""
    live = [t for t in per if t is not None]
    base = live[0]._base if live else None
    if base is None or base.ndim != 4 or not base.is_contiguous() or base.shape[2] != len(live):
        return None
    views = base.unbind(2)
    ok = all(t.shape == v.shape and t.stride() == v.stride() and t.data_ptr() == v.data_ptr()
             for t, v in zip(live, views, strict=True))
    return base if ok else None


class PairObjective:
    """The stage-2 objective over a (source, receiver) pair (module doc).

    ``teacher`` = the memo of teacher hidden states (``teacher_topk`` = the KL term's top-K setting, None = exact);
    train teachers are memoised with ``memo_train``, held-out teachers always. Held-out source slots are kept on
    ``device`` up to ``speed.src_cache_bytes`` (the source is frozen: exact). ``copy_weight`` / ``copy_ngram`` = the KL
    term's copy weighting (``loss_terms.kl_copy``; 0 = off: no copy flags, the old held-out KL)."""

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
        self._ahead: list[tuple[Example, ...]] = []                   # scheduled packs (:meth:`schedule`)
        self._ready: dict[tuple[int, ...], tuple[tuple[Example, ...], Slots]] = {}   # their prefetched slots
        self.split_source = tp.active and getattr(src, "tp", None) is None and speed.ahead_bytes > 0
        self.head = output_head(tgt)
        self._head_checked = False
        self.packable = speed.pack_bytes > 0 and not speed.recompute and all(
            callable(getattr(a, "pack", None)) for a in (src, tgt))
        if isinstance(teacher, TeacherCache) and speed.memo_bytes is not None:   # the plan's share of the room
            teacher.budget = min(teacher.budget, speed.memo_bytes)

    def rows(self, ex: Example) -> Tensor | None:
        """The supervised rows of ``ex`` on ``device`` (None = every row), built once per example."""
        hit = self._rows.get(id(ex))
        if hit is None:
            self._rows[id(ex)] = hit = (ex, None if all(ex.mask) else on_device(mask_rows(ex), self.device))
        return hit[1]

    def copy_flags(self, ex: Example) -> list[bool]:
        """The copy flags of ``ex``'s supervised rows (``loss_terms.copy_rows`` at ``copy_ngram``), built once."""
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
        """The teacher's final hidden states [c, d] at every continuation row of ``ex`` (one unpadded forward; the
        output-embedding input), plus the per-layer trace of ``cfg``'s per-layer terms when ``cfg`` is given. The
        first forward checks that the output embedding of those rows is the forward's logits.

        With ``cfg`` the teacher runs as two forwards on one native cache: the prefix (no capture), then the
        continuation on that cache inside the capture, so the trace holds the CONTINUATION queries only (attention
        maps [1, H, c, p + c], the student's shape) instead of every query of the sequence ([H, p + c, p + c] per
        traced layer: 49 GB over 9 layers at 9216 tokens on Qwen3-8B). The same keys and queries as one forward of
        the whole sequence (float noise only)."""
        tgt, c = self.tgt, len(ex.cont)
        dev = tgt.input_device
        ids = _ids((*ex.prefix, *ex.cont), dev)
        fed: list[Tensor] = []
        hook = self.head.register_forward_pre_hook(lambda _m, args: fed.append(args[0]))
        tr = None
        try:
            with torch.no_grad(), sdpa_no_cudnn():    # a one-off length: no per-shape cuDNN plan build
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
        """The teacher's final hidden states [c, d] of ``ex`` (memo first)."""
        key = self.teacher_key(ex)
        hidden = self.teacher.get(key)
        if hidden is None:
            hidden = self._teacher_forward(ex)[0]
            if heldout or self.memo_train:
                self.teacher.put(key, hidden)
        return hidden

    def _teacher_at(self, hidden: Tensor, rows: Tensor | None) -> TeacherOut:
        """The TeacherOut at continuation ``rows`` (None = all) of the teacher hidden states ``hidden``: the logits,
        or their renormalised top-K support for a top-K teacher, on ``device``."""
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
        """The TeacherOut of the examples ``exs`` (teacher hidden states ``hidden``) at their supervised rows, one
        after another (one output-embedding GEMM)."""
        rows = [self.rows(e) for e in exs]
        h = torch.cat([hd if r is None else hd[r.to(hd.device)] for hd, r in zip(hidden, rows, strict=True)])
        return self._teacher_at(h, None)

    def _pack_teacher(self, ex: Example, hidden: Tensor) -> TeacherOut:
        """The TeacherOut of ``ex`` at its supervised rows."""
        return self._teacher_pack([ex], [hidden])

    # -------------------------------------------------------------------------------------------- source
    def _source_forward(self, exs: Sequence[Example]) -> Slots:
        """The source slots of ``exs`` from this rank's own prefill (no grad)."""
        with torch.no_grad():
            if len(exs) == 1:   # a one-off length: no per-shape cuDNN plan build (packed sources run flash varlen)
                with sdpa_no_cudnn():
                    return bridge.source_slots(self.src, _ids(exs[0].source_ids, self.src.input_device))
            return bridge.packed_source_slots(self.src, [e.source_ids for e in exs])

    def schedule(self, groups: Sequence[Sequence[Example]]) -> None:
        """Announce the packs whose sources :meth:`source` is asked for next, in order (tensor parallel with a
        replicated source: the ranks split those prefills, :meth:`_prefetch`; no-op otherwise). Every rank schedules
        the same packs (same examples, same plan), so the split is identical on every rank."""
        if not self.split_source:
            return
        self._ahead = [tuple(g) for g in groups if tuple(id(e) for e in g) not in self._src_cache]
        self._ready.clear()

    def _prefetch(self) -> None:
        """The next window of scheduled packs, split over the ranks: rank ``i`` prefills the window's pack ``i``
        (exactly today's call: the source is replicated and its inference forward deterministic, so the slots are
        bitwise those every rank would compute) and broadcasts them. A window holds at most ``world`` packs whose
        slots beyond the first fit ``speed.ahead_bytes`` (``Stage2Speed.source_bytes`` per prefix token); a window
        of one pack is prefilled on every rank, as without tensor parallelism."""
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
        """The source slots ``[1, sum p, w]`` per layer of the examples ``exs`` one after another (one packed prefill,
        no grad; prefetched when scheduled, :meth:`schedule`); held-out ones are kept up to the budget."""
        key = tuple(id(e) for e in exs)
        hit = self._src_cache.get(key)
        if hit is not None:
            return hit[1]
        if key not in self._ready and self._ahead and tuple(id(e) for e in self._ahead[0]) == key:
            self._prefetch()
        ready = self._ready.pop(key, None)
        slots = ready[1] if ready is not None else self._source_forward(exs)
        if heldout and self.speed.src_cache_bytes > 0:
            nb = sum(t.numel() * t.element_size() for per in slots.values() for t in per if t is not None)
            if self.src_cache_bytes + nb <= self.speed.src_cache_bytes:
                slots = {k: [None if t is None else t.to(self.device) for t in per] for k, per in slots.items()}
                self._src_cache[key] = (tuple(exs), slots)
                self.src_cache_bytes += nb
        return slots

    # -------------------------------------------------------------------------------------------- student
    def packs(self, examples: Sequence[Example]) -> list[list[int]]:
        """``examples`` (indices) grouped into packed forwards: first fit, in order, while a pack's estimated bytes
        (``Stage2Speed.example_bytes``) stay within ``speed.pack_bytes``; one example per forward when the pair cannot
        pack (an adapter without ``pack``, recompute on). Exact: every example's outputs are those of its own
        forward."""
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
        """The student over the examples ``exs`` (one forward; packed when there are several) through ``mapper``: a
        SlotMap at ``map_dtype`` (eval path, plain cache) or a callable (training path, frozen cache), at the
        supervised rows, plus the per-layer trace of ``cfg``'s per-layer terms (one example only)."""
        tgt = self.tgt
        dev = tgt.input_device
        p, c = [len(e.prefix) for e in exs], [len(e.cont) for e in exs]
        positions = torch.cat([torch.arange(n, device=dev) for n in p])
        heads = [bridge.HeadRows(slots=bridge.native_head_slots(tgt, e.prefix[:e.head]), length=e.head) if e.head
                 else None for e in exs]          # D27: each example's chat-head rows are the receiver's own
        cache = bridge.mapped_cache(self.source(exs, heldout=heldout), mapper, tgt, positions=positions,
                                    map_dtype=map_dtype, frozen=not isinstance(mapper, SlotMap),
                                    chunk=self.speed.map_chunk, head=heads)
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
        # every step's lengths differ: cuDNN attention builds a plan per new shape and its fused graph failed to
        # execute mid-run on Gemma-4-E4B -> 31B (H200, 2026-10-23); flash / mem-efficient agree to bf16 rounding
        with sdpa_no_cudnn():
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
        """Both traces at the supervised rows (query j = continuation row j on both sides: the teacher's traced
        forward is its continuation on its own prefix cache, :meth:`_teacher_forward`); attention maps
        ``[R, H, p + c]`` over the example's keys in sequence order (both forwards see exactly those keys)."""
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
        """The training losses [n] of the examples ``exs`` under ``cfg`` (one forward: a pack from :meth:`packs`, or
        one example); differentiable in the mapper's parameters; weigh a step's examples with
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
        """Per held-out example (input order) its selection KL (no grad, packed forwards; one host read at the
        end)."""
        vals: list[Tensor | None] = [None] * len(examples)
        packs = self.packs(examples)
        self.schedule([[examples[i] for i in pack] for pack in packs])
        with torch.no_grad():
            for pack in packs:
                exs = [examples[i] for i in pack]
                teacher = self._teacher_pack(exs, [self.teacher_hidden(e, heldout=True) for e in exs])
                student, _ = self.student(exs, mapper, map_dtype=map_dtype, heldout=True)
                kls = selection_kl_per_example(student, teacher, self.copy_weight)
                for i, v in zip(pack, kls.to(self.device).unbind(0), strict=True):
                    vals[i] = v
        return torch.stack(vals).tolist() if vals else []  # type: ignore[arg-type]

    def heldout_kl(self, examples: Sequence[Example], mapper: bridge.Mapper, *,
                   map_dtype: torch.dtype | None = None) -> float:
        """Mean held-out selection KL (python sum in held-out order, as the old check)."""
        if not examples:
            return float("nan")
        vals = self.heldout_kls(examples, mapper, map_dtype=map_dtype)
        return sum(vals) / len(vals)


# ------------------------------------------------------------------------------------------------- speed
HEADROOM = 0.1          # share of the available memory no plan uses (allocator fragmentation, kernel workspaces)
MIN_MAP_CHUNK = 1024    # fewest prefix tokens per map chunk (a GEMM of >= 1024 rows runs at full rate on any GPU)


def output_head(adapter: ModelAdapter) -> nn.Module:
    """The receiver's output embedding (final hidden states -> logits)."""
    get = getattr(adapter.model, "get_output_embeddings", None)
    head = get() if callable(get) else None
    return adapter.model.lm_head if head is None else head


def _check_head(mine: Tensor, ref: Tensor) -> None:
    """The output embedding of the final hidden rows must be the forward's logits (an architecture with a logit
    transform after it, e.g. soft-capping, would need it in :func:`output_head`)."""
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


def available_bytes(device: torch.device | str) -> int:
    """Memory this process can still use on ``device``: ``placement.free_bytes`` plus, on CUDA, what the caching
    allocator holds reserved but unused (a stage-1 pass before stage 2 in the same process leaves its blocks cached)."""
    dev = torch.device(device)
    cached = torch.cuda.memory_reserved(dev) - torch.cuda.memory_allocated(dev) if dev.type == "cuda" else 0
    return free_bytes(dev) + cached


def room_bytes(device: torch.device | str, free: int | None = None) -> int:
    """What every stage-2 memory plan (:func:`resolve_speed`, the teacher memo) sizes from: the available memory of
    ``device`` (:func:`available_bytes`; ``free`` overrides it, for tests) less ``HEADROOM`` of it; tensor parallel:
    the minimum over ranks (collective: every rank calls it alike)."""
    room = int((1 - HEADROOM) * (available_bytes(device) if free is None else free))
    return tp.agree_min(room) if tp.active else room


def saved_bytes_per_token(adapter: ModelAdapter, tokens: int = 64) -> int:
    """Bytes autograd keeps per continuation token of a student forward without recompute: every frozen layer's
    saved activations (for its input gradient) and the continuation's keys and values. Counted, not guessed, so it
    holds for any architecture (MoE routing, MLA latents, fused ops): the unique storages saved in forwards of
    ``tokens`` and ``2 * tokens`` tokens over a one-token grad-carrying prefix, differenced (weights excluded)."""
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
    """Estimated bytes per token of one stage-2 forward + backward on the training device, in units of the slot
    widths (``s`` / ``t`` = source / receiver cache bytes per token over every layer) and of the receiver's MEASURED
    saved activations ``act`` per continuation token (:func:`saved_bytes_per_token`):

    * ``prefix`` = s + max(s, 3 t): the source prefill's slots and their stacked copy (source phase, 2 s); then the
      source slots the map's backward reads plus, at most, the receiver cache and the mapped RoPE slots still in fp32
      (map phase), the cache and the copies flash attention saves (student forward), or the fp32 prefix gradients
      (backward): 2-3 t (measured on Qwen3 1.7B -> 8B at 32k: s + 2.2 t at the peak); plus the receiver's
      ``stage2_prefix_bytes()`` when it has one (a hybrid's per-layer DeltaNet fold rebuilt in backward, qwen3_5);
    * ``map_token`` = 3 t per token of the map chunk in flight (one slot group's fp32 product, centred, mean and
      residual terms; measured 1.8 t);
    * ``cont`` = act (+ one layer's activations and gradients in flight in backward, 2 act / L) + 16 V (bf16 student
      logits, fp32 log-softmaxes and the gradient, the teacher's logits);
    * ``cont_recompute`` = the checkpointed layer inputs (L d) + one re-run layer and its gradients (3 act / L) + 16 V;
    * ``teacher_row`` = one teacher memo row (d, the receiver dtype);
    * ``logits`` = the 16 V of ``cont`` / ``cont_recompute`` (on the training device; the rest follows the layers)."""

    source: int
    prefix: int
    map_token: int
    cont: int
    cont_recompute: int
    teacher_row: int
    logits: int = 0

    def example(self, e: Example, *, recompute: bool) -> int:
        """Estimated bytes of ``e``'s forward + backward, outside the map chunk in flight."""
        return len(e.prefix) * self.prefix + len(e.cont) * (self.cont_recompute if recompute else self.cont)


def stage2_token_bytes(a: ModelAdapter, role: str) -> int:
    """Bytes stage 2 holds per prefix token in ``a``'s slots as ``role`` (``"source"`` / ``"receiver"``): the adapter's
    ``stage2_token_bytes(role)`` when it defines one (a hybrid whose capture slots are not what stage 2 holds,
    ``kvt.models.qwen3_5``), else every cache slot in the model dtype; a source's token features on top
    (``kvt.maps.tokfeat``)."""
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
    return Footprint(source=s, prefix=s + max(s, 3 * t) + extra, map_token=3 * t, cont=act + 2 * act // n_layers + 16 * vocab,
                     cont_recompute=n_layers * d * item + 3 * act // n_layers + 16 * vocab, teacher_row=d * item,
                     logits=16 * vocab)


def device_shares(src: ModelAdapter, tgt: ModelAdapter, fp: Footprint, device: torch.device) -> dict[torch.device, float]:
    """Per device the pair sits on, the largest share of one forward's :class:`Footprint` bytes it holds: of the prefix
    part, the source slots by the source's layers per device and the receiver terms by the receiver's; of the
    continuation part, the saved activations by the receiver's layers and the logits on ``device``. ``{device: 1}``
    when everything shares one device; the shares of a split pair sum to more than 1 (each is a maximum)."""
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
    """The receiver's attention (query) heads: the HF text config's ``num_attention_heads``, else the most heads of a
    cache slot (test fakes)."""
    cfg = getattr(getattr(adapter, "model", None), "config", None)
    get = getattr(cfg, "get_text_config", None)
    text = get(decoder=True) if callable(get) else cfg
    n = getattr(text, "num_attention_heads", None)
    return int(n) if isinstance(n, int) else max(s.heads for s in adapter.cache.slots)


def trace_bytes(tgt: ModelAdapter, cfg: LossConfig) -> Callable[[Example], int] | None:
    """Bytes a per-layer trace (``cfg``'s per-layer terms; None when there are none) adds to one TRAINING example's
    forward + backward on top of its :class:`Footprint` estimate. Per traced layer, with ``a = c * H * (p + c)``
    attention entries (H query heads, whole model: a head-sharded rank gathers every head): the student's saved eager
    softmax (fp32) and probabilities (model dtype), the teacher's probabilities (model dtype) and both sides'
    repeated K / V; ``attn_out`` / ``hidden``: both sides' [c, d] rows in fp32. Plus one traced layer's transient
    (its fp32 scores and the per-chunk fp32 terms of the checkpointed attention KL, ``loss_terms``)."""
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
    """Resolved exact speed knobs of one stage 2 (recorded, never hashed): recompute, the held-out source cache, the
    pack bound with the per-token bytes packs are planned with (0: one example per forward), and ``map_chunk`` =
    prefix tokens per map application (None: the whole prefix at once; ``bridge.map_chunked``); ``memo_bytes`` = the
    teacher memo's share of the room (None: an explicit memo size; ``PairObjective`` caps an "auto" memo to it);
    ``source_bytes`` = source slot bytes per prefix token and ``ahead_bytes`` = the room for source slots prefetched
    ahead of the pack in flight (tensor parallel with a replicated source: the ranks split the source prefills,
    ``PairObjective.schedule``; 0 = every rank prefills every pack)."""

    recompute: bool
    src_cache_bytes: int
    pack_bytes: int = 0
    map_chunk: int | None = None
    prefix_bytes: int = 0
    cont_bytes: int = 0
    memo_bytes: int | None = None
    source_bytes: int = 0
    ahead_bytes: int = 0

    def example_bytes(self, e: Example) -> int:
        """Estimated bytes of ``e`` in a packed forward (:meth:`PairObjective.packs`)."""
        return len(e.prefix) * self.prefix_bytes + len(e.cont) * self.cont_bytes

    def record(self) -> dict[str, object]:
        return dict(self.__dict__)


def resolve_speed(speed: SpeedConfig, *, src: ModelAdapter, tgt: ModelAdapter, train: Sequence[Example],
                  heldout: Sequence[Example], device: torch.device | str, free: int | None = None,
                  trace: Callable[[Example], int] | None = None) -> Stage2Speed:
    """Explicit ``SpeedConfig`` values win; ``"auto"`` ones come from ONE plan of the room on ``device``
    (:func:`room_bytes` now; ``free`` overrides the available memory, for tests) against the :class:`Footprint`
    estimates, in priority order:

    1. the teacher memo's entries (every example's continuation rows) are set aside, at most what leaves the longest
       forward with recompute and a ``MIN_MAP_CHUNK`` map chunk (``memo_bytes``; a larger memo spills to disk);
    2. ``recompute``: off when the longest train example fits the rest without it (with a map chunk of up to
       ``MIN_MAP_CHUNK`` tokens); recompute only shrinks the continuation part, so it is the fallback;
    3. ``map_chunk``: the whole prefix when the longest example fits with its map in one piece, else as many tokens
       as fit (at least ``MIN_MAP_CHUNK``): memory linear in the prefix with a bounded transient (long context);
    4. the held-out source cache takes what the forwards leave, up to every held-out prefix;
    5. ``pack_bytes`` (0 with recompute): the longest example's bytes plus half of the rest; short examples share one
       forward while their estimates fit. Packing pays for launch overhead, which a few examples already amortise,
       while a pack that fills the device leaves the allocator no slack (measured: a check 1.7x slower at 95 GB peak);
    6. tensor parallel with a replicated source: half the slack a pack leaves (at most ``world - 1`` packs' source
       slots) holds the slots prefetched ahead (``ahead_bytes``: the ranks split the source prefills,
       ``PairObjective.schedule``); the knobs above are those without tensor parallelism.

    A pair split over several GPUs is planned on every one of them (:func:`device_shares`): a forward of ``x``
    estimated bytes takes ``share * x`` on each device, while the memo, the map chunk and the held-out source cache sit
    on ``device`` alone. On one device this is the single-room plan above.

    ``trace`` (:func:`trace_bytes`; a per-layer loss term is on): each TRAINING forward also holds ``trace(e)`` bytes
    and never recomputes (the traced student keeps its graph; ``PairObjective.student``), so ``recompute`` is off and
    the plan sizes the training forwards with it (held-out forwards carry no trace). None: the plan above, unchanged.

    On OOM the runner halves the auto knobs; every knob is exact, so this never changes results beyond float noise."""
    dev = torch.device(device)
    fp = footprint(src, tgt, probe=bool(train))
    p_max = max((len(e.prefix) for e in (*train, *heldout)), default=0)

    def need(exs: Sequence[Example], rc: bool) -> int:
        return max((fp.example(e, recompute=rc) for e in exs), default=0)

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
    floor = max(need_train(True), need(heldout, False))
    memo = max(0, min(sum(len(e.cont) for e in (*train, *heldout)) * fp.teacher_row,
                      rooms[dev] - int(shares[dev] * floor) - map_min))
    rooms[dev] -= memo
    if trace is not None:
        recompute = False                    # a traced forward keeps its graph (module doc)
    elif speed.recompute == "auto":
        recompute = bool(train) and need(train, False) > most(map_min)
    else:
        recompute = bool(speed.recompute)
    fwd = max(need_train(recompute), need(heldout, False))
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
            and paths.tp_split_source()):        # KVT_TP_SPLIT_SOURCE "0": every rank prefills every pack
        ratio = max((len(e.prefix) * fp.source / max(1, len(e.prefix) * fp.prefix + len(e.cont) * fp.cont)
                     for e in (*train, *heldout)), default=0.0)               # source share of an example's bytes
        ahead = max(0, min(int((tp.world - 1) * ratio * max(pack, fwd)),    # world - 1 packs' slots, at most
                           (most(own) - max(pack, fwd)) // 2))                 # half the slack a pack leaves
    plan = Stage2Speed(recompute=recompute, src_cache_bytes=src_cache, pack_bytes=pack, map_chunk=chunk,
                       prefix_bytes=fp.prefix, cont_bytes=fp.cont, source_bytes=fp.source, ahead_bytes=ahead,
                       memo_bytes=memo if (speed.teacher_memo_gpu_gb if dev.type == "cuda"
                                           else speed.teacher_memo_gb) == "auto" else None)
    return tp.agree_obj(plan) if tp.active else plan       # tensor parallel: every rank runs rank 0's plan
