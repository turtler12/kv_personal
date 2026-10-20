"""Padded batches of stage-2 examples through a (source, receiver) pair, generalising the GLM ``doc_kl_many`` recipe
to any adapter, with the source prefill batched too. Batched = one example at a time up to float noise.

Three padded forwards per batch of B examples (``p_i`` = prefix length, ``c_i`` = continuation length):

* SOURCE prefill: prefixes RIGHT-padded to ``P = max p_i``, no mask (causal attention never lets a real token see the
  padding after it), so cache column t holds position t and ``to_slots`` applies (it needs an unpadded cache). Each
  row's slots ``[:p_i]`` are then LEFT-aligned into ``[B, P, w]`` (zeros in front) for the map.
* STUDENT pass (:func:`make_batch` -> ``Batch``): the mapped prefix, left-padded to ``P``, as a frozen receiver cache
  (row positions ``0..p_i-1`` on its real columns), then the continuations RIGHT-padded to ``C = max c_i`` with
  positions ``p_i + j`` and a 2-D mask ``[B, P + C]`` that hides every pad. Logits of continuation row j (column
  ``P + j``) are the next-token distribution after ``cont[j]``: the old ``DocObjective`` positions (the student runs
  the continuation tokens on the mapped prefix; the last row predicts the token after the continuation).
* TEACHER pass: the receiver on each whole example (prefix + cont) LEFT-padded to ``max(p_i + c_i)`` with a 2-D mask
  (the adapters' padding contract), keeping the last ``C`` logits; row i's continuation rows are its last ``c_i``.

Supervised rows: rows ``[r0, r1)`` of the continuation (:func:`supervised_rows`; default all ``c_i`` rows: generic
self-study / corpus; task traces supervise only the rows predicting the trace tokens). Per example the KL is the mean
over its supervised rows; the batch loss is the mean over examples (``kvt.train.losses``).

:class:`PairObjective` ties the forwards to the trainable map, the teacher memo, the held-out source cache and the
losses; it is the training objective of ``kl_distill`` and the shared held-out KL evaluator (training path: the
TrainableMap in fp32; eval path: a SlotMap applied in the eval dtype, as the old HeteroFold / task-trace checks).
:func:`resolve_speed` sizes the exact speed knobs from free memory.
"""

from __future__ import annotations

import functools
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from kvt.config.keys import h16, teacher_key
from kvt.config.schema import LossConfig, SpeedConfig
from kvt.data.base import Example
from kvt.models.base import ModelAdapter, PerLayerTrace, Slots
from kvt.train.base import Batch, StudentOut, TeacherMemo, TeacherOut
from kvt.train.losses import compute_loss, selection_kl_per_example
from kvt.train.teacher import device_free_bytes, host_free_bytes

Mapper = Callable[[Slots], Slots]


# ------------------------------------------------------------------------------------------------- example fields
def supervised_rows(ex: Example) -> tuple[int, int]:
    """``[r0, r1)``: the continuation rows whose next-token distribution carries the loss. Default every row; an
    example may narrow it with a ``loss_rows`` field (task traces: the rows predicting the trace tokens; requested
    from phase 1 in ``scratchpads/cleanup/ifc_D-stage2.md`` #1)."""
    rows = getattr(ex, "loss_rows", None)
    r0, r1 = (0, len(ex.cont)) if rows is None else (int(rows[0]), int(rows[1]))
    if not 0 <= r0 < r1 <= len(ex.cont):
        raise ValueError(f"example {ex.id}: supervised rows [{r0}, {r1}) outside its {len(ex.cont)} continuation rows")
    return r0, r1


def source_prefix(ex: Example) -> tuple[int, ...]:
    """The tokens the SOURCE prefills for this example's mapped prefix: the prefix itself, or (corpus
    ``pair_shuffle = "cross_doc"``, the null-map control) another doc's equally long prefix given as a
    ``source_prefix`` field (``ifc_D-stage2.md`` #2)."""
    other = getattr(ex, "source_prefix", None)
    if other is None:
        return ex.prefix
    if len(other) != len(ex.prefix):
        raise ValueError(f"example {ex.id}: source prefix of {len(other)} tokens != prefix of {len(ex.prefix)}")
    return tuple(other)


def per_layer_layers(n_layers: int, every: int) -> tuple[int, ...]:
    """Layers of the per-layer loss terms: every ``every``-th ((i + 1) % every == 0) plus the last (old rule)."""
    return tuple(sorted({i for i in range(n_layers) if (i + 1) % every == 0} | {n_layers - 1}))


def pad_id_of(adapter: ModelAdapter) -> int:
    pad = getattr(adapter.tok, "pad_token_id", None)
    return 0 if pad is None else int(pad)


# ------------------------------------------------------------------------------------------------- batches
def make_batch(examples: Sequence[Example], *, pad_id: int) -> Batch:
    """The STUDENT layout of ``examples`` (module doc): ``ids`` [B, P + C] = left-padded prefix + right-padded
    continuation, ``attention_mask`` [B, P + C] bool, ``position_ids`` [B, P + C] (prefix 0..p_i-1, continuation
    p_i..; pads 0 / continuing), ``mapped_len`` [B] = p_i, ``loss_mask`` [B, P + C] = the supervised continuation rows
    (column ``P + j`` for row j in ``supervised_rows``)."""
    if not examples:
        raise ValueError("make_batch: no examples")
    B = len(examples)
    P = max(len(e.prefix) for e in examples)
    C = max(len(e.cont) for e in examples)
    if min(len(e.prefix) for e in examples) < 1 or min(len(e.cont) for e in examples) < 1:
        raise ValueError("every example needs a non-empty prefix and continuation")
    ids = torch.full((B, P + C), pad_id, dtype=torch.long)
    mask = torch.zeros((B, P + C), dtype=torch.bool)
    pos = torch.zeros((B, P + C), dtype=torch.long)
    loss = torch.zeros((B, P + C), dtype=torch.bool)
    for i, e in enumerate(examples):
        p, c = len(e.prefix), len(e.cont)
        ids[i, P - p:P] = torch.tensor(e.prefix)
        ids[i, P:P + c] = torch.tensor(e.cont)
        mask[i, P - p:P + c] = True
        pos[i, P - p:P] = torch.arange(p)
        pos[i, P:] = p + torch.arange(C)
        r0, r1 = supervised_rows(e)
        loss[i, P + r0:P + r1] = True
    return Batch(examples=tuple(examples), ids=ids, attention_mask=mask, position_ids=pos,
                 mapped_len=torch.tensor([len(e.prefix) for e in examples]), loss_mask=loss)


def plan_batches(examples: Sequence[Example], *, max_batch: int, max_tokens: int) -> list[list[int]]:
    """Index groups for padded forwards, deterministic: examples sorted by (total length, continuation length,
    index), packed greedily while a group has at most ``max_batch`` examples and its padded student size
    ``B * (max p + max c)`` stays within ``max_tokens`` (a single example always forms a group)."""
    order = sorted(range(len(examples)), key=lambda i: (len(examples[i].prefix) + len(examples[i].cont),
                                                        len(examples[i].cont), i))
    groups: list[list[int]] = []
    cur: list[int] = []
    P = C = 0
    for i in order:
        p, c = len(examples[i].prefix), len(examples[i].cont)
        nP, nC = max(P, p), max(C, c)
        if cur and (len(cur) + 1 > max_batch or (len(cur) + 1) * (nP + nC) > max_tokens):
            groups.append(cur)
            cur, nP, nC = [], p, c
        cur.append(i)
        P, C = nP, nC
    if cur:
        groups.append(cur)
    return groups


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
        layer.forward = functools.partial(checkpoint, layer.forward, use_reentrant=False)
    try:
        yield
    finally:
        for layer, inst in saved:
            if inst is None:
                del layer.forward
            else:
                layer.forward = inst


# ------------------------------------------------------------------------------------------------- forwards
def source_slots(src: ModelAdapter, examples: Sequence[Example]) -> list[Slots]:
    """Per example the source's RoPE-free slots of its source prefix, ``[1, p_i, w]`` per layer (cache dtype), from
    ONE right-padded prefill (module doc). No grad."""
    B = len(examples)
    pref = [source_prefix(e) for e in examples]
    P = max(len(p) for p in pref)
    ids = torch.full((B, P), pad_id_of(src), dtype=torch.long)
    for i, p in enumerate(pref):
        ids[i, :len(p)] = torch.tensor(p)
    with torch.no_grad():
        out = src.prefill(ids.to(src.input_device), logits_to_keep=1)
        slots = src.to_slots(out.cache)
    del out
    return [{s: [None if t is None else t[i:i + 1, :len(p)] for t in per] for s, per in slots.items()}
            for i, p in enumerate(pref)]


def left_aligned(per_example: Sequence[Slots], P: int, device: torch.device) -> Slots:
    """Per-example slots ``[1, p_i, w]`` -> one ``[B, P, w]`` batch with each row right-aligned (zeros in front)."""
    names = list(per_example[0])
    out: Slots = {}
    for s in names:
        n_layers = len(per_example[0][s])
        layers: list[Tensor | None] = []
        for li in range(n_layers):
            parts = [ex[s][li] for ex in per_example]
            if parts[0] is None:
                layers.append(None)
                continue
            if all(int(t.shape[1]) == P for t in parts):
                layers.append(torch.cat([t.to(device) for t in parts]))
                continue
            first = parts[0]
            buf = first.new_zeros((len(parts), P, first.shape[-1]), device=device)
            for i, t in enumerate(parts):
                buf[i, P - t.shape[1]:] = t.to(device)
            layers.append(buf)
        out[s] = layers
    return out


def teacher_inputs(examples: Sequence[Example], pad_id: int) -> tuple[Tensor, Tensor | None, Tensor]:
    """(ids [B, L], mask [B, L] or None when unpadded, positions [B, L]) of the whole examples left-padded."""
    seqs = [tuple(e.prefix) + tuple(e.cont) for e in examples]
    L = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), L), pad_id, dtype=torch.long)
    mask = torch.zeros((len(seqs), L), dtype=torch.bool)
    for i, s in enumerate(seqs):
        ids[i, L - len(s):] = torch.tensor(s)
        mask[i, L - len(s):] = True
    pos = (mask.long().cumsum(-1) - 1).clamp(min=0)
    return ids, (None if bool(mask.all()) else mask), pos


def _gather_keys(probs: Tensor, cols: Tensor, valid: Tensor) -> Tensor:
    """``probs`` [H, R, S] -> [R, H, K] at key columns ``cols`` [K] (``valid`` [K] False -> 0)."""
    g = probs[:, :, cols] * valid.to(probs.dtype)
    return g.permute(1, 0, 2)


@dataclass(frozen=True)
class Stage2Speed:
    """Resolved exact speed knobs of one stage 2 (recorded, never hashed)."""

    train_batch: int
    heldout_batch: int
    train_tokens: int
    heldout_tokens: int
    recompute: bool
    src_cache_bytes: int

    def record(self) -> dict[str, object]:
        return dict(self.__dict__)


class PairObjective:
    """The stage-2 objective over a (source, receiver) pair (module doc).

    ``teacher`` = the memo; train teachers are memoised only with ``memo_train`` (an example revisited later: more
    than one pass over the train set), held-out teachers always (``heldout=True``: persisted on disk too).
    Held-out source slots are kept on ``device`` up to ``speed.src_cache_bytes`` (the source is frozen: exact)."""

    def __init__(self, src: ModelAdapter, tgt: ModelAdapter, teacher: TeacherMemo, loss: LossConfig, *,
                 speed: Stage2Speed, device: torch.device | str, memo_train: bool) -> None:
        self.src, self.tgt, self.teacher, self.loss_cfg = src, tgt, teacher, loss
        self.speed, self.device, self.memo_train = speed, torch.device(device), memo_train
        self.pad = pad_id_of(tgt)
        self.layers = per_layer_layers(tgt.cache.n_layers, loss.layer_every) if loss.per_layer else ()
        self._keys: dict[int, tuple[Example, str]] = {}
        self._src_cache: dict[int, tuple[Example, Slots]] = {}
        self.src_cache_bytes = 0
        self.last_terms: dict[str, float] = {}

    # -------------------------------------------------------------------------------------------- teacher
    def teacher_key(self, ex: Example) -> str:
        hit = self._keys.get(id(ex))
        if hit is None:
            key = teacher_key(receiver=self.tgt.spec, example_id=ex.id,
                              tokens_sha=h16(list(ex.prefix) + list(ex.cont)), teacher_topk=self.loss_cfg.teacher_topk)
            self._keys[id(ex)] = hit = (ex, key)
        return hit[1]

    def _teacher_forward(self, examples: Sequence[Example], *, trace: bool) -> tuple[list[TeacherOut], Tensor | None,
                                                                                     PerLayerTrace | None]:
        """Teacher outputs over every continuation row of each example (one left-padded forward), plus the raw
        logits and trace when ``trace`` (per-layer terms)."""
        tgt = self.tgt
        ids, mask, pos = teacher_inputs(examples, self.pad)
        C = max(len(e.cont) for e in examples)
        dev = tgt.input_device
        with torch.no_grad():
            if trace:
                with tgt.per_layer_capture(self.layers, attn_out=self.loss_cfg.attn_out > 0,
                                           attn_probs=self.loss_cfg.attn_map > 0, hidden=self.loss_cfg.hidden > 0) as tr:
                    out = tgt.forward(ids.to(dev), tgt.new_cache(len(examples)), position_ids=pos.to(dev),
                                      attention_mask=None if mask is None else mask.to(dev), logits_to_keep=C)
            else:
                tr = None
                out = tgt.prefill(ids.to(dev), attention_mask=None if mask is None else mask.to(dev),
                                  position_ids=pos.to(dev), logits_to_keep=C)
        logits = out.logits
        del out
        outs = []
        for i, e in enumerate(examples):
            rows = logits[i, C - len(e.cont):]
            if self.loss_cfg.teacher_topk is None:
                outs.append(TeacherOut(logits=rows, topk_values=None, topk_indices=None, trace=None))
            else:
                prob = torch.softmax(rows.float(), dim=-1)
                top_p, top_i = torch.topk(prob, self.loss_cfg.teacher_topk, dim=-1)
                outs.append(TeacherOut(logits=None, topk_values=top_p / top_p.sum(-1, keepdim=True),
                                       topk_indices=top_i, trace=None))
        return outs, (logits if trace else None), tr

    def teachers(self, examples: Sequence[Example], *, heldout: bool) -> list[TeacherOut]:
        """Per example its TeacherOut over every continuation row (memo first; the misses in one forward)."""
        got: list[TeacherOut | None] = [self.teacher.get(self.teacher_key(e)) for e in examples]
        miss = [i for i, t in enumerate(got) if t is None]
        if miss:
            outs, _, _ = self._teacher_forward([examples[i] for i in miss], trace=False)
            for i, out in zip(miss, outs, strict=True):
                got[i] = out
                if heldout or self.memo_train:
                    self.teacher.put(self.teacher_key(examples[i]), out, heldout=heldout)
        return [t for t in got if t is not None]

    def _pack_teacher(self, examples: Sequence[Example], outs: Sequence[TeacherOut]) -> TeacherOut:
        pieces: dict[str, list[Tensor]] = {"logits": [], "topk_values": [], "topk_indices": []}
        for e, t in zip(examples, outs, strict=True):
            r0, r1 = supervised_rows(e)
            for name in pieces:
                v = getattr(t, name)
                if v is not None:
                    pieces[name].append(v[r0:r1].to(self.device))
        cat = {k: (torch.cat(v) if v else None) for k, v in pieces.items()}
        return TeacherOut(logits=cat["logits"], topk_values=cat["topk_values"], topk_indices=cat["topk_indices"],
                          trace=None)

    # -------------------------------------------------------------------------------------------- source
    def source(self, examples: Sequence[Example], *, heldout: bool) -> list[Slots]:
        got: list[Slots | None] = [None] * len(examples)
        for i, e in enumerate(examples):
            hit = self._src_cache.get(id(e))
            if hit is not None:
                got[i] = hit[1]
        miss = [i for i, s in enumerate(got) if s is None]
        if miss:
            fresh = source_slots(self.src, [examples[i] for i in miss])
            for i, s in zip(miss, fresh, strict=True):
                got[i] = s
                if heldout and self.speed.src_cache_bytes > 0:
                    nb = sum(t.numel() * t.element_size() for per in s.values() for t in per if t is not None)
                    if self.src_cache_bytes + nb <= self.speed.src_cache_bytes:
                        kept = {k: [None if t is None else t.to(self.device, copy=True) for t in per]
                                for k, per in s.items()}
                        self._src_cache[id(examples[i])] = (examples[i], kept)
                        self.src_cache_bytes += nb
        return [s for s in got if s is not None]

    # -------------------------------------------------------------------------------------------- student
    def student(self, examples: Sequence[Example], mapper: Mapper, *, heldout: bool, frozen: bool,
                trace: bool) -> tuple[Tensor, PerLayerTrace | None, Batch]:
        """Student logits [B, C, V] (+ the raw per-layer trace) of ``examples`` through ``mapper``."""
        tgt = self.tgt
        batch = make_batch(examples, pad_id=self.pad)
        P = int(batch.mapped_len.max())
        C = batch.ids.shape[1] - P
        src = left_aligned(self.source(examples, heldout=heldout), P, self.device)
        mapped = mapper(src)
        del src
        dev = tgt.input_device
        padded = bool((~batch.attention_mask).any())
        cache = tgt.from_slots(mapped, positions=batch.position_ids[:, :P].to(dev), dtype=tgt.dtype, frozen=frozen)
        del mapped
        mask = batch.attention_mask.to(dev) if padded else None
        grad = torch.is_grad_enabled()
        kwargs = dict(position_ids=batch.position_ids[:, P:].to(dev), attention_mask=mask, logits_to_keep=C)
        if trace:
            with tgt.per_layer_capture(self.layers, attn_out=self.loss_cfg.attn_out > 0,
                                       attn_probs=self.loss_cfg.attn_map > 0, hidden=self.loss_cfg.hidden > 0) as tr:
                out = tgt.forward(batch.ids[:, P:].to(dev), cache, **kwargs)
        else:
            tr = None
            with recompute_layers(tgt.decoder_layers(), enabled=grad and self.speed.recompute):
                out = tgt.forward(batch.ids[:, P:].to(dev), cache, **kwargs)
        return out.logits, tr, batch

    def _pack_student(self, logits: Tensor, batch: Batch) -> StudentOut:
        rows, example = [], []
        for i, e in enumerate(batch.examples):
            r0, r1 = supervised_rows(e)
            rows.append(logits[i, r0:r1])
            example.append(torch.full((r1 - r0,), i, dtype=torch.long))
        return StudentOut(logits=torch.cat(rows).to(self.device), example=torch.cat(example).to(self.device),
                          trace=None)

    def _pack_traces(self, batch: Batch, s_tr: PerLayerTrace, t_tr: PerLayerTrace) -> tuple[PerLayerTrace,
                                                                                             PerLayerTrace]:
        """Both traces packed per layer at the supervised rows; attention maps over each example's real keys in
        sequence order (``K = max(p_i + c_i)``, zero beyond)."""
        ex = batch.examples
        P = int(batch.mapped_len.max())
        L = max(len(e.prefix) + len(e.cont) for e in ex)
        K = L
        dev = self.device
        s_out, t_out = PerLayerTrace(), PerLayerTrace()
        for name in ("attn_out", "hidden"):
            s_map, t_map = getattr(s_tr, name), getattr(t_tr, name)
            for li in self.layers if s_map else ():
                s_rows, t_rows = [], []
                for i, e in enumerate(ex):
                    r0, r1 = supervised_rows(e)
                    c = len(e.cont)
                    s_rows.append(s_map[li][i, r0:r1])
                    t_rows.append(t_map[li][i, L - c + r0:L - c + r1])
                getattr(s_out, name)[li] = torch.cat(s_rows).to(dev)
                getattr(t_out, name)[li] = torch.cat(t_rows).to(dev)
        if s_tr.attn_probs:
            k = torch.arange(K)
            for li in self.layers:
                s_rows, t_rows = [], []
                for i, e in enumerate(ex):
                    r0, r1 = supervised_rows(e)
                    p, c = len(e.prefix), len(e.cont)
                    valid = k < p + c
                    s_cols = torch.where(k < p, P - p + k, P + (k - p)).clamp(max=P + max(len(x.cont) for x in ex) - 1)
                    t_cols = (L - p - c + k).clamp(max=L - 1)
                    sp = s_tr.attn_probs[li][i][:, r0:r1]
                    tp = t_tr.attn_probs[li][i][:, L - c + r0:L - c + r1]
                    s_rows.append(_gather_keys(sp, s_cols.to(sp.device), valid.to(sp.device)).to(dev))
                    t_rows.append(_gather_keys(tp, t_cols.to(tp.device), valid.to(tp.device)).to(dev))
                s_out.attn_probs[li] = torch.cat(s_rows)
                t_out.attn_probs[li] = torch.cat(t_rows)
        return s_out, t_out

    # -------------------------------------------------------------------------------------------- objectives
    def loss(self, examples: Sequence[Example], mapper: Mapper) -> Tensor:
        """Training loss of ``examples`` (mean over examples; differentiable in the mapper's parameters)."""
        if self.loss_cfg.per_layer:
            t_outs, _, t_tr = self._teacher_forward(examples, trace=True)
            teacher = self._pack_teacher(examples, t_outs)
            logits, s_tr, batch = self.student(examples, mapper, heldout=False, frozen=True, trace=True)
            student = self._pack_student(logits, batch)
            assert s_tr is not None and t_tr is not None
            student.trace, teacher.trace = self._pack_traces(batch, s_tr, t_tr)
        else:
            teacher = self._pack_teacher(examples, self.teachers(examples, heldout=False))
            logits, _, batch = self.student(examples, mapper, heldout=False, frozen=True, trace=False)
            student = self._pack_student(logits, batch)
        del logits
        loss, self.last_terms = compute_loss(self.loss_cfg, student, teacher)
        return loss

    def selection_kl(self, examples: Sequence[Example], mapper: Mapper, *, frozen: bool = True) -> Tensor:
        """[B] the held-out selection KL per example (no grad)."""
        with torch.no_grad():
            teacher = self._pack_teacher(examples, self.teachers(examples, heldout=True))
            logits, _, batch = self.student(examples, mapper, heldout=True, frozen=frozen, trace=False)
            return selection_kl_per_example(self._pack_student(logits, batch), teacher)

    def heldout_kls(self, examples: Sequence[Example], mapper: Mapper, *, frozen: bool = True) -> list[float]:
        """Per held-out example (input order) its selection KL, in padded groups of ``speed.heldout_batch``."""
        vals: list[float | None] = [None] * len(examples)
        for g in plan_batches(examples, max_batch=self.speed.heldout_batch, max_tokens=self.speed.heldout_tokens):
            kl = self.selection_kl([examples[i] for i in g], mapper, frozen=frozen).tolist()
            for i, v in zip(g, kl, strict=True):
                vals[i] = v
        return [float(v) for v in vals if v is not None]

    def heldout_kl(self, examples: Sequence[Example], mapper: Mapper, *, frozen: bool = True) -> float:
        """Mean held-out selection KL (python sum in held-out order, as the old check)."""
        if not examples:
            return float("nan")
        vals = self.heldout_kls(examples, mapper, frozen=frozen)
        return sum(vals) / len(vals)


# ------------------------------------------------------------------------------------------------- speed
GPU_SHARE = 0.5            # share of the free device memory a training forward may plan for
HOST_SHARE = 0.25          # CPU training: share of MemAvailable
SRC_CACHE_SHARE = 0.10     # "auto" held-out source cache: share of the free memory
MAX_HELDOUT_BATCH = 64


def vocab_size(adapter: ModelAdapter) -> int:
    """Logit width of the receiver (output embedding rows; tokenizer size as a fallback)."""
    model = adapter.model
    get = getattr(model, "get_output_embeddings", None)
    head = get() if callable(get) else getattr(model, "lm_head", None)
    if head is not None and getattr(head, "weight", None) is not None:
        return int(head.weight.shape[0])
    return int(adapter.tok.vocab_size)


def resolve_speed(speed: SpeedConfig, *, src: ModelAdapter, tgt: ModelAdapter, train: Sequence[Example],
                  heldout: Sequence[Example], eff_batch: int, device: torch.device | str,
                  free: int | None = None) -> Stage2Speed:
    """Explicit ``SpeedConfig`` values win; ``"auto"`` ones come from ESTIMATED bytes per token against a share of
    the free memory measured now (models loaded): CUDA ``mem_get_info`` of ``device``, else ``MemAvailable``
    (``free`` overrides, for tests). Estimates (bf16 caches, fp32 map and logits):

    * prefix token (train): source slots x3 + receiver slots x9 (fp32 mapped prefix, its grad, the cast cache);
      (held-out): x2 / x3;
    * continuation token (train): logits ``V * 16`` (student + grad + fp32 teacher) + receiver slots x8 with
      recompute, x64 without; (held-out): ``V * 12`` + slots x4.

    ``recompute`` auto = off when the longest example fits the budget 4x over without it. On OOM the runner halves
    the auto knobs; every knob is exact, so this never changes results beyond float noise."""
    dev = torch.device(device)
    if free is None:
        free = device_free_bytes(dev) if dev.type == "cuda" else host_free_bytes()
    budget = max(1, int((GPU_SHARE if dev.type == "cuda" else HOST_SHARE) * free))
    V = vocab_size(tgt)
    s_tok, t_tok = src.cache.bytes_per_token(2), tgt.cache.bytes_per_token(2)

    def train_bytes(e: Example, recompute: bool) -> int:
        return len(e.prefix) * (3 * s_tok + 9 * t_tok) + len(e.cont) * (16 * V + (8 if recompute else 64) * t_tok)

    def held_bytes(e: Example) -> int:
        return len(e.prefix) * (2 * s_tok + 3 * t_tok) + len(e.cont) * (12 * V + 4 * t_tok)

    longest = max(train, key=lambda e: train_bytes(e, False)) if train else None
    if speed.recompute == "auto":
        recompute = longest is not None and 4 * train_bytes(longest, False) > budget
    else:
        recompute = bool(speed.recompute)
    per_train = max((train_bytes(e, recompute) for e in train), default=1)
    per_held = max((held_bytes(e) for e in heldout), default=1)
    tok_train = max(1, max(3 * s_tok + 9 * t_tok, 16 * V + (8 if recompute else 64) * t_tok))
    tok_held = max(1, max(2 * s_tok + 3 * t_tok, 12 * V + 4 * t_tok))
    if speed.train_batch == "auto":
        train_batch = max(1, min(eff_batch, budget // per_train))
    else:
        train_batch = int(speed.train_batch)
    if speed.heldout_batch == "auto":
        heldout_batch = max(1, min(max(len(heldout), 1), MAX_HELDOUT_BATCH, budget // per_held))
    else:
        heldout_batch = int(speed.heldout_batch)
    if speed.heldout_src_cache_gb == "auto":
        need = sum(len(e.prefix) for e in heldout) * s_tok
        src_cache = min(need, int(SRC_CACHE_SHARE * free))
    else:
        src_cache = int(float(speed.heldout_src_cache_gb) * 2 ** 30)
    longest_len = max((len(e.prefix) + len(e.cont) for e in (*train, *heldout)), default=1)
    auto_tokens = speed.train_batch == "auto"
    train_tokens = max(longest_len, budget // tok_train) if auto_tokens else 2 ** 62
    held_tokens = max(longest_len, budget // tok_held) if speed.heldout_batch == "auto" else 2 ** 62
    return Stage2Speed(train_batch=train_batch, heldout_batch=heldout_batch, train_tokens=train_tokens,
                       heldout_tokens=held_tokens, recompute=recompute, src_cache_bytes=src_cache)
