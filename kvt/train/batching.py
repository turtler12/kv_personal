"""Padded batches of stage-2 examples through a (source, receiver) pair, generalising the GLM ``doc_kl_many`` recipe
to any adapter, with the source prefill batched too. Batched = one example at a time up to float noise.

Three padded forwards per batch of B examples (``p_i`` = prefix length, ``c_i`` = continuation length):

* SOURCE prefill: source prefixes (``Example.source_ids``) RIGHT-padded to ``P = max p_i``, no mask (causal attention
  never lets a real token see the padding after it), so cache column t holds position t and ``kvt.maps.bridge``
  strips it unpadded. Each row's slots ``[:p_i]`` are then LEFT-aligned into ``[B, P, w]`` (zeros in front).
* STUDENT pass (:func:`make_batch` -> ``Batch``): the mapped prefix (``bridge.mapped_cache``), left-padded to ``P``,
  as a frozen receiver cache (row positions ``0..p_i-1`` on its real columns), then the continuations RIGHT-padded to
  ``C = max c_i`` with positions ``p_i + j`` and a 2-D mask ``[B, P + C]`` that hides every pad. Logits of
  continuation row j (column ``P + j``) are the next-token distribution after ``cont[j]``.
* TEACHER pass: the receiver on each whole example (prefix + cont) alone and unpadded (no mask: causal flash
  attention, no pad FLOPs; at these lengths the receiver is compute-bound, so batching would only add padding), keeping
  its last ``c_i`` logits. With per-layer loss terms the examples run as one forward LEFT-padded to ``max(p_i + c_i)``
  with a 2-D mask (the adapters' padding contract), so both traces share the batch layout.

Supervised rows = ``Example.mask`` (the only loss mask; built by ``kvt/data/examples.py``): every forward packs exactly
those rows, and the teacher memo is keyed by them (``teacher_key``).

:class:`PairObjective` ties the forwards to a mapper, the teacher memo and the held-out source cache: the training
objective of ``kl_distill`` and the shared held-out KL evaluator. A mapper is the TrainableMap (training path: fp32,
frozen grad-carrying prefix) or a SlotMap applied at ``map_dtype`` (eval path: a plain cache, as the old HeteroFold /
task-trace checks). :func:`resolve_speed` sizes the exact speed knobs from free memory.
"""

from __future__ import annotations

import functools
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from kvt.config.keys import h16, teacher_key
from kvt.config.schema import LossConfig, SpeedConfig
from kvt.data.base import Example
from kvt.maps import bridge
from kvt.maps.artifact import SlotMap
from kvt.models.base import ModelAdapter, PerLayerTrace, Slots
from kvt.models.placement import free_bytes
from kvt.train.base import Batch, StudentOut, TeacherMemo, TeacherOut
from kvt.train.loss_terms import LOSS_TERMS, compute_loss, selection_kl_per_example, traced


# ------------------------------------------------------------------------------------------------- example fields
def mask_rows(ex: Example) -> Tensor:
    """The supervised continuation rows of ``ex`` (indices of ``Example.mask``)."""
    return torch.tensor([j for j, b in enumerate(ex.mask) if b], dtype=torch.long)


def per_layer_layers(n_layers: int, every: int) -> tuple[int, ...]:
    """Layers of a per-layer loss term: every ``every``-th ((i + 1) % every == 0) plus the last (old rule)."""
    return tuple(sorted({i for i in range(n_layers) if (i + 1) % every == 0} | {n_layers - 1}))


def pad_id_of(adapter: ModelAdapter) -> int:
    pad = getattr(adapter.tok, "pad_token_id", None)
    return 0 if pad is None else int(pad)


# ------------------------------------------------------------------------------------------------- batches
def make_batch(examples: Sequence[Example], *, pad_id: int) -> Batch:
    """The STUDENT layout of ``examples`` (module doc): ``ids`` [B, P + C] = left-padded prefix + right-padded
    continuation, ``attention_mask`` [B, P + C] bool, ``position_ids`` [B, P + C] (prefix 0..p_i-1, continuation
    p_i..; pads 0 / continuing), ``mapped_len`` [B] = p_i, ``loss_mask`` [B, P + C] = ``Example.mask`` at the
    continuation columns."""
    if not examples:
        raise ValueError("make_batch: no examples")
    if min(len(e.prefix) for e in examples) < 1 or min(len(e.cont) for e in examples) < 1:
        raise ValueError("every example needs a non-empty prefix and continuation")
    B, P, C = len(examples), max(len(e.prefix) for e in examples), max(len(e.cont) for e in examples)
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
        loss[i, P:P + c] = torch.tensor(e.mask)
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
    pref = [e.source_ids for e in examples]
    ids = torch.full((len(pref), max(len(p) for p in pref)), pad_id_of(src), dtype=torch.long)
    for i, p in enumerate(pref):
        ids[i, :len(p)] = torch.tensor(p)
    with torch.no_grad():
        slots = bridge.source_slots(src, ids)
    return [{s: [None if t is None else t[i:i + 1, :len(p)] for t in per] for s, per in slots.items()}
            for i, p in enumerate(pref)]


def left_aligned(per_example: Sequence[Slots], P: int, device: torch.device) -> Slots:
    """Per-example slots ``[1, p_i, w]`` -> one ``[B, P, w]`` batch with each row right-aligned (zeros in front)."""
    out: Slots = {}
    for s, first_layers in per_example[0].items():
        layers: list[Tensor | None] = []
        for li in range(len(first_layers)):
            parts = [ex[s][li] for ex in per_example]
            if parts[0] is None:
                layers.append(None)
            elif all(int(t.shape[1]) == P for t in parts):
                layers.append(torch.cat([t.to(device) for t in parts]))
            else:
                buf = parts[0].new_zeros((len(parts), P, parts[0].shape[-1]), device=device)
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
    return (probs[:, :, cols] * valid.to(probs.dtype)).permute(1, 0, 2)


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

    ``teacher`` = the memo (``teacher_topk`` = the KL term's top-K setting, None = exact); train teachers are memoised
    only with ``memo_train`` (an example revisited later), held-out teachers always (``heldout=True``: persisted on
    disk too). Held-out source slots are kept on ``device`` up to ``speed.src_cache_bytes`` (the source is frozen:
    exact)."""

    def __init__(self, src: ModelAdapter, tgt: ModelAdapter, teacher: TeacherMemo, *, teacher_topk: int | None,
                 speed: Stage2Speed, device: torch.device | str, memo_train: bool) -> None:
        self.src, self.tgt, self.teacher, self.topk = src, tgt, teacher, teacher_topk
        self.speed, self.device, self.memo_train = speed, torch.device(device), memo_train
        self.pad = pad_id_of(tgt)
        self._keys: dict[int, tuple[Example, str]] = {}
        self._src_cache: dict[int, tuple[Example, Slots]] = {}
        self.src_cache_bytes = 0
        self.last_terms: dict[str, float] = {}

    # -------------------------------------------------------------------------------------------- teacher
    def teacher_key(self, ex: Example) -> str:
        hit = self._keys.get(id(ex))
        if hit is None:
            key = teacher_key(receiver=self.tgt.spec, example_id=ex.id, tokens_sha=h16(list(ex.prefix) + list(ex.cont)),
                              teacher_topk=self.topk, loss_rows=ex.mask)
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

    def _teacher_forward(self, examples: Sequence[Example], cfg: LossConfig | None = None
                         ) -> tuple[list[TeacherOut], PerLayerTrace | None]:
        """Teacher outputs over every continuation row of each example (one left-padded forward), plus the per-layer
        trace of ``cfg``'s per-layer terms when ``cfg`` is given."""
        tgt = self.tgt
        ids, mask, pos = teacher_inputs(examples, self.pad)
        C = max(len(e.cont) for e in examples)
        dev = tgt.input_device
        kw = dict(attention_mask=None if mask is None else mask.to(dev), position_ids=pos.to(dev), logits_to_keep=C)
        tr = None
        with torch.no_grad():
            if cfg is not None:
                with self._capture(cfg) as tr:
                    out = tgt.forward(ids.to(dev), tgt.new_cache(len(examples)), **kw)
            else:
                out = tgt.prefill(ids.to(dev), **kw)
        logits = out.logits
        del out
        outs = []
        for i, e in enumerate(examples):
            rows = logits[i, C - len(e.cont):]
            if self.topk is None:
                outs.append(TeacherOut(logits=rows, topk_values=None, topk_indices=None, trace=None))
            else:
                top_p, top_i = torch.topk(torch.softmax(rows.float(), dim=-1), self.topk, dim=-1)
                outs.append(TeacherOut(logits=None, topk_values=top_p / top_p.sum(-1, keepdim=True),
                                       topk_indices=top_i, trace=None))
        return outs, tr

    def teachers(self, examples: Sequence[Example], *, heldout: bool) -> list[TeacherOut]:
        """Per example its TeacherOut over every continuation row (memo first; each miss in its own unpadded
        forward, module doc)."""
        got: list[TeacherOut | None] = [self.teacher.get(self.teacher_key(e)) for e in examples]
        for i, e in enumerate(examples):
            if got[i] is None:
                got[i] = out = self._teacher_forward([e])[0][0]
                if heldout or self.memo_train:
                    self.teacher.put(self.teacher_key(e), out, heldout=heldout)
        return [t for t in got if t is not None]

    def _pack_teacher(self, examples: Sequence[Example], outs: Sequence[TeacherOut]) -> TeacherOut:
        pieces: dict[str, list[Tensor]] = {"logits": [], "topk_values": [], "topk_indices": []}
        for e, t in zip(examples, outs, strict=True):
            rows = None if all(e.mask) else mask_rows(e).to(self.device)
            for name, acc in pieces.items():
                v = getattr(t, name)
                if v is not None:       # a (pinned) host memo entry: one async copy, then the row gather on device
                    v = v.to(self.device, non_blocking=True)
                    acc.append(v if rows is None else v[rows])
        cat = {k: (torch.cat(v) if v else None) for k, v in pieces.items()}
        return TeacherOut(**cat, trace=None)

    # -------------------------------------------------------------------------------------------- source
    def source(self, examples: Sequence[Example], *, heldout: bool) -> list[Slots]:
        got: list[Slots | None] = [None if (h := self._src_cache.get(id(e))) is None else h[1] for e in examples]
        miss = [i for i, s in enumerate(got) if s is None]
        if miss:
            for i, s in zip(miss, source_slots(self.src, [examples[i] for i in miss]), strict=True):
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
    def student(self, examples: Sequence[Example], mapper: bridge.Mapper, *, map_dtype: torch.dtype | None,
                heldout: bool, cfg: LossConfig | None = None) -> tuple[Tensor, PerLayerTrace | None, Batch]:
        """Student logits [B, C, V] (+ the per-layer trace of ``cfg``'s per-layer terms) of ``examples`` through
        ``mapper``: a SlotMap at ``map_dtype`` (eval path, plain cache) or a callable (training path, frozen cache)."""
        tgt = self.tgt
        batch = make_batch(examples, pad_id=self.pad)
        P = int(batch.mapped_len.max())
        C = batch.ids.shape[1] - P
        src = left_aligned(self.source(examples, heldout=heldout), P, self.device)
        cache = bridge.mapped_cache(src, mapper, tgt, positions=batch.position_ids[:, :P], map_dtype=map_dtype,
                                    frozen=not isinstance(mapper, SlotMap))
        del src
        dev = tgt.input_device
        padded = bool((~batch.attention_mask).any())
        kw = dict(position_ids=batch.position_ids[:, P:].to(dev),
                  attention_mask=batch.attention_mask.to(dev) if padded else None, logits_to_keep=C)
        tr = None
        if cfg is not None:
            with self._capture(cfg) as tr:
                out = tgt.forward(batch.ids[:, P:].to(dev), cache, **kw)
        else:
            with recompute_layers(tgt.decoder_layers(), enabled=torch.is_grad_enabled() and self.speed.recompute):
                out = tgt.forward(batch.ids[:, P:].to(dev), cache, **kw)
        return out.logits, tr, batch

    def _pack_student(self, logits: Tensor, batch: Batch) -> StudentOut:
        rows, example = [], []
        for i, e in enumerate(batch.examples):
            r = mask_rows(e)
            rows.append(logits[i, r.to(logits.device)])
            example.append(torch.full((len(r),), i, dtype=torch.long))
        return StudentOut(logits=torch.cat(rows).to(self.device), example=torch.cat(example).to(self.device),
                          trace=None)

    def _pack_traces(self, batch: Batch, s_tr: PerLayerTrace, t_tr: PerLayerTrace) -> tuple[PerLayerTrace,
                                                                                             PerLayerTrace]:
        """Both traces packed per layer at the supervised rows; attention maps over each example's real keys in
        sequence order (``K = max(p_i + c_i)``, zero beyond)."""
        ex = batch.examples
        P, C = int(batch.mapped_len.max()), max(len(e.cont) for e in ex)
        L = max(len(e.prefix) + len(e.cont) for e in ex)
        dev = self.device
        s_out, t_out = PerLayerTrace(), PerLayerTrace()
        k = torch.arange(L)
        for name in ("attn_out", "hidden", "attn_probs"):
            s_map, t_map = getattr(s_tr, name), getattr(t_tr, name)
            for li in s_map:
                s_rows, t_rows = [], []
                for i, e in enumerate(ex):
                    r, p, c = mask_rows(e), len(e.prefix), len(e.cont)
                    if name != "attn_probs":
                        s_rows.append(s_map[li][i, r].to(dev))
                        t_rows.append(t_map[li][i, L - c + r].to(dev))
                        continue
                    valid = k < p + c
                    s_cols = torch.where(k < p, P - p + k, P + (k - p)).clamp(max=P + C - 1)
                    t_cols = (L - p - c + k).clamp(max=L - 1)
                    sp, tp = s_map[li][i][:, r], t_map[li][i][:, L - c + r]
                    s_rows.append(_gather_keys(sp, s_cols.to(sp.device), valid.to(sp.device)).to(dev))
                    t_rows.append(_gather_keys(tp, t_cols.to(tp.device), valid.to(tp.device)).to(dev))
                getattr(s_out, name)[li] = torch.cat(s_rows)
                getattr(t_out, name)[li] = torch.cat(t_rows)
        return s_out, t_out

    # -------------------------------------------------------------------------------------------- objectives
    def loss(self, examples: Sequence[Example], mapper: bridge.Mapper, cfg: LossConfig) -> Tensor:
        """[B] the training loss of each example under ``cfg`` (differentiable in the mapper's parameters; reduce
        over a step with ``loss_terms.reduce_weights``)."""
        if traced(cfg):
            t_outs, t_tr = self._teacher_forward(examples, cfg)
            teacher = self._pack_teacher(examples, t_outs)
            logits, s_tr, batch = self.student(examples, mapper, map_dtype=None, heldout=False, cfg=cfg)
            student = self._pack_student(logits, batch)
            assert s_tr is not None and t_tr is not None
            student.trace, teacher.trace = self._pack_traces(batch, s_tr, t_tr)
        else:
            teacher = self._pack_teacher(examples, self.teachers(examples, heldout=False))
            logits, _, batch = self.student(examples, mapper, map_dtype=None, heldout=False)
            student = self._pack_student(logits, batch)
        del logits
        loss, self.last_terms = compute_loss(cfg, student, teacher)
        return loss

    def heldout_kls(self, examples: Sequence[Example], mapper: bridge.Mapper, *,
                    map_dtype: torch.dtype | None = None) -> list[float]:
        """Per held-out example (input order) its selection KL (no grad), in padded groups of
        ``speed.heldout_batch``."""
        vals: list[float] = [0.0] * len(examples)
        with torch.no_grad():
            for g in plan_batches(examples, max_batch=self.speed.heldout_batch, max_tokens=self.speed.heldout_tokens):
                group = [examples[i] for i in g]
                teacher = self._pack_teacher(group, self.teachers(group, heldout=True))
                logits, _, batch = self.student(group, mapper, map_dtype=map_dtype, heldout=True)
                for i, v in zip(g, selection_kl_per_example(self._pack_student(logits, batch), teacher).tolist(),
                                strict=True):
                    vals[i] = float(v)
        return vals

    def heldout_kl(self, examples: Sequence[Example], mapper: bridge.Mapper, *,
                   map_dtype: torch.dtype | None = None) -> float:
        """Mean held-out selection KL (python sum in held-out order, as the old check)."""
        if not examples:
            return float("nan")
        vals = self.heldout_kls(examples, mapper, map_dtype=map_dtype)
        return sum(vals) / len(vals)


# ------------------------------------------------------------------------------------------------- speed
GPU_SHARE = 0.5            # share of the free device memory a training forward may plan for
HOST_SHARE = 0.25          # CPU training: share of MemAvailable
SRC_CACHE_SHARE = 0.10     # "auto" held-out source cache: share of the free memory
MAX_HELDOUT_BATCH = 64
ACT_SLOTS = 32             # saved activations of a frozen receiver layer per continuation token, in cache-slot bytes
RECOMPUTE_MARGIN = 2       # "auto" recompute: off when the longest example fits this many times over without it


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
    the free memory measured now (``placement.free_bytes`` of ``device``; ``free`` overrides, for tests). Estimates
    (bf16 caches, fp32 map and logits):

    * prefix token (train): source slots x3 + receiver slots x9 (fp32 mapped prefix, its grad, the cast cache);
      (held-out): x2 / x3;
    * continuation token (train): logits ``V * 16`` (student + grad + fp32 teacher) + receiver slots x8 with
      recompute, x``ACT_SLOTS`` without (the activations a frozen layer saves for its input gradient); (held-out):
      ``V * 12`` + slots x4.

    ``recompute`` auto = off when the longest example fits the budget ``RECOMPUTE_MARGIN`` x over without it. On OOM
    the runner halves the auto knobs; every knob is exact, so this never changes results beyond float noise."""
    dev = torch.device(device)
    free = free_bytes(dev) if free is None else free
    budget = max(1, int((GPU_SHARE if dev.type == "cuda" else HOST_SHARE) * free))
    V = vocab_size(tgt)
    s_tok, t_tok = src.cache.bytes_per_token(2), tgt.cache.bytes_per_token(2)

    def train_bytes(e: Example, recompute: bool) -> int:
        act = 8 if recompute else ACT_SLOTS
        return len(e.prefix) * (3 * s_tok + 9 * t_tok) + len(e.cont) * (16 * V + act * t_tok)

    def held_bytes(e: Example) -> int:
        return len(e.prefix) * (2 * s_tok + 3 * t_tok) + len(e.cont) * (12 * V + 4 * t_tok)

    if speed.recompute == "auto":
        recompute = bool(train) and RECOMPUTE_MARGIN * max(train_bytes(e, False) for e in train) > budget
    else:
        recompute = bool(speed.recompute)
    per_train = max((train_bytes(e, recompute) for e in train), default=1)
    per_held = max((held_bytes(e) for e in heldout), default=1)
    tok_train = max(1, 3 * s_tok + 9 * t_tok, 16 * V + (8 if recompute else ACT_SLOTS) * t_tok)
    tok_held = max(1, 2 * s_tok + 3 * t_tok, 12 * V + 4 * t_tok)
    auto_train, auto_held = speed.train_batch == "auto", speed.heldout_batch == "auto"
    train_batch = max(1, min(eff_batch, budget // per_train)) if auto_train else int(speed.train_batch)
    heldout_batch = (max(1, min(max(len(heldout), 1), MAX_HELDOUT_BATCH, budget // per_held)) if auto_held
                     else int(speed.heldout_batch))
    if speed.heldout_src_cache_gb == "auto":
        src_cache = min(sum(len(e.prefix) for e in heldout) * s_tok, int(SRC_CACHE_SHARE * free))
    else:
        src_cache = int(float(speed.heldout_src_cache_gb) * 2 ** 30)
    longest = max((len(e.prefix) + len(e.cont) for e in (*train, *heldout)), default=1)
    return Stage2Speed(train_batch=train_batch, heldout_batch=heldout_batch,
                       train_tokens=max(longest, budget // tok_train) if auto_train else 2 ** 62,
                       heldout_tokens=max(longest, budget // tok_held) if auto_held else 2 ** 62,
                       recompute=recompute, src_cache_bytes=src_cache)
