"""Stage-2 forwards through a (source, receiver) pair, ONE example per forward. With ``p`` = prefix length and ``c`` =
continuation length, an example takes three unpadded forwards:

* SOURCE prefill of ``Example.source_ids`` -> its RoPE-free slots ``[1, p, w]`` (``kvt.maps.bridge.source_slots``).
* STUDENT: the mapped prefix (``bridge.mapped_cache``) as a frozen receiver cache at positions ``0..p-1``, then the
  continuation at ``p..p+c-1`` with no mask: each query sees the whole prefix and the continuation causally, which the
  adapters run as lower-right causal attention without a materialised mask (flash on CUDA). Logits of continuation
  row j are the next-token distribution after ``cont[j]``.
* TEACHER: the receiver on the whole example (prefix + cont) alone, keeping its last ``c`` logits.

Why one at a time: at stage-2 lengths (thousands of prefix tokens) every forward is compute-bound, so packing examples
into a padded batch only adds pad FLOPs and a 2-D mask, and the mask is what keeps attention off the flash kernel.

Supervised rows = ``Example.mask`` (the only loss mask; built by ``kvt/data/examples.py``): every output is packed at
exactly those rows, and the teacher memo is keyed by them (``teacher_key``). Index tensors are built on the host and
sent with non-blocking copies from page-locked memory, so a forward never waits on the host.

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
from kvt.models.placement import free_bytes, on_device
from kvt.train.base import StudentOut, TeacherMemo, TeacherOut
from kvt.train.loss_terms import LOSS_TERMS, compute_loss, selection_kl_per_example, traced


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
        layer.forward = functools.partial(checkpoint, layer.forward, use_reentrant=False)
    try:
        yield
    finally:
        for layer, inst in saved:
            if inst is None:
                del layer.forward
            else:
                layer.forward = inst


# ------------------------------------------------------------------------------------------------- objective
@dataclass(frozen=True)
class Stage2Speed:
    """Resolved exact speed knobs of one stage 2 (recorded, never hashed)."""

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
        self._keys: dict[int, tuple[Example, str]] = {}
        self._rows: dict[int, tuple[Example, Tensor | None]] = {}
        self._src_cache: dict[int, tuple[Example, Slots]] = {}
        self.src_cache_bytes = 0

    def rows(self, ex: Example) -> Tensor | None:
        """The supervised rows of ``ex`` on ``device`` (None = every row), built once per example."""
        hit = self._rows.get(id(ex))
        if hit is None:
            self._rows[id(ex)] = hit = (ex, None if all(ex.mask) else on_device(mask_rows(ex), self.device))
        return hit[1]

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

    def _teacher_forward(self, ex: Example, cfg: LossConfig | None = None) -> tuple[TeacherOut, PerLayerTrace | None]:
        """The teacher over every continuation row of ``ex`` (one unpadded forward), plus the per-layer trace of
        ``cfg``'s per-layer terms when ``cfg`` is given."""
        tgt, c = self.tgt, len(ex.cont)
        dev = tgt.input_device
        ids = _ids((*ex.prefix, *ex.cont), dev)
        tr = None
        with torch.no_grad():
            if cfg is not None:
                with self._capture(cfg) as tr:
                    out = tgt.forward(ids, tgt.new_cache(1), position_ids=torch.arange(ids.shape[1], device=dev)[None],
                                      logits_to_keep=c)
            else:
                out = tgt.prefill(ids, logits_to_keep=c)
        rows = out.logits[0]
        del out
        if self.topk is None:
            return TeacherOut(logits=rows, topk_values=None, topk_indices=None, trace=None), tr
        top_p, top_i = torch.topk(torch.softmax(rows.float(), dim=-1), self.topk, dim=-1)
        return TeacherOut(logits=None, topk_values=top_p / top_p.sum(-1, keepdim=True), topk_indices=top_i,
                          trace=None), tr

    def teacher_out(self, ex: Example, *, heldout: bool) -> TeacherOut:
        """The TeacherOut of ``ex`` over every continuation row (memo first)."""
        key = self.teacher_key(ex)
        got = self.teacher.get(key)
        if got is None:
            got = self._teacher_forward(ex)[0]
            if heldout or self.memo_train:
                self.teacher.put(key, got, heldout=heldout)
        return got

    def _pack_teacher(self, ex: Example, out: TeacherOut) -> TeacherOut:
        """``out`` at the supervised rows, on ``device`` (a pinned host memo entry: one async copy, then the gather)."""
        rows = self.rows(ex)

        def pick(v: Tensor | None) -> Tensor | None:
            if v is None:
                return None
            v = v.to(self.device, non_blocking=True)
            return v if rows is None else v[rows]

        return TeacherOut(logits=pick(out.logits), topk_values=pick(out.topk_values),
                          topk_indices=pick(out.topk_indices), trace=None)

    # -------------------------------------------------------------------------------------------- source
    def source(self, ex: Example, *, heldout: bool) -> Slots:
        """The source slots of ``ex`` ``[1, p, w]`` per layer (no grad); held-out ones are kept up to the budget."""
        hit = self._src_cache.get(id(ex))
        if hit is not None:
            return hit[1]
        with torch.no_grad():
            slots = bridge.source_slots(self.src, _ids(ex.source_ids, self.src.input_device))
        if heldout and self.speed.src_cache_bytes > 0:
            nb = sum(t.numel() * t.element_size() for per in slots.values() for t in per if t is not None)
            if self.src_cache_bytes + nb <= self.speed.src_cache_bytes:
                slots = {k: [None if t is None else t.to(self.device) for t in per] for k, per in slots.items()}
                self._src_cache[id(ex)] = (ex, slots)
                self.src_cache_bytes += nb
        return slots

    # -------------------------------------------------------------------------------------------- student
    def student(self, ex: Example, mapper: bridge.Mapper, *, map_dtype: torch.dtype | None, heldout: bool,
                cfg: LossConfig | None = None) -> tuple[Tensor, PerLayerTrace | None]:
        """Student logits [c, V] of ``ex`` (+ the per-layer trace of ``cfg``'s per-layer terms) through ``mapper``: a
        SlotMap at ``map_dtype`` (eval path, plain cache) or a callable (training path, frozen cache)."""
        tgt = self.tgt
        dev = tgt.input_device
        p, c = len(ex.prefix), len(ex.cont)
        cache = bridge.mapped_cache(self.source(ex, heldout=heldout), mapper, tgt,
                                    positions=torch.arange(p, device=dev), map_dtype=map_dtype,
                                    frozen=not isinstance(mapper, SlotMap))
        ids, pos = _ids(ex.cont, dev), torch.arange(p, p + c, device=dev)[None]
        tr = None
        if cfg is not None:
            with self._capture(cfg) as tr:
                out = tgt.forward(ids, cache, position_ids=pos, logits_to_keep=c)
        else:
            with recompute_layers(tgt.decoder_layers(), enabled=torch.is_grad_enabled() and self.speed.recompute):
                out = tgt.forward(ids, cache, position_ids=pos, logits_to_keep=c)
        return out.logits[0], tr

    def _pack_student(self, ex: Example, logits: Tensor) -> StudentOut:
        rows = self.rows(ex)
        n = len(ex.cont) if rows is None else int(rows.shape[0])
        example = torch.zeros(n, dtype=torch.long)
        return StudentOut(logits=(logits if rows is None else logits[rows]).to(self.device),
                          example=example.pin_memory() if self.device.type == "cuda" else example, trace=None)

    def _pack_traces(self, ex: Example, s_tr: PerLayerTrace, t_tr: PerLayerTrace) -> tuple[PerLayerTrace,
                                                                                           PerLayerTrace]:
        """Both traces at the supervised rows (student query j = row j; teacher query p + j); attention maps
        ``[R, H, p + c]`` over the example's keys in sequence order (both forwards see exactly those keys)."""
        p, dev = len(ex.prefix), self.device
        rows = self.rows(ex)
        s_rows = slice(None) if rows is None else rows
        t_rows = slice(p, None) if rows is None else rows + p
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
    def loss(self, ex: Example, mapper: bridge.Mapper, cfg: LossConfig) -> Tensor:
        """The training loss of ``ex`` under ``cfg`` (0-d; differentiable in the mapper's parameters; weigh a step's
        examples with ``loss_terms.reduce_weights``)."""
        if traced(cfg):
            t_out, t_tr = self._teacher_forward(ex, cfg)
            teacher = self._pack_teacher(ex, t_out)
            logits, s_tr = self.student(ex, mapper, map_dtype=None, heldout=False, cfg=cfg)
            assert s_tr is not None and t_tr is not None
            student = self._pack_student(ex, logits)
            student.trace, teacher.trace = self._pack_traces(ex, s_tr, t_tr)
        else:
            teacher = self._pack_teacher(ex, self.teacher_out(ex, heldout=False))
            logits, _ = self.student(ex, mapper, map_dtype=None, heldout=False)
            student = self._pack_student(ex, logits)
        del logits
        return compute_loss(cfg, student, teacher)[0]

    def heldout_kls(self, examples: Sequence[Example], mapper: bridge.Mapper, *,
                    map_dtype: torch.dtype | None = None) -> list[float]:
        """Per held-out example (input order) its selection KL (no grad; one host read at the end)."""
        vals = []
        with torch.no_grad():
            for ex in examples:
                teacher = self._pack_teacher(ex, self.teacher_out(ex, heldout=True))
                logits, _ = self.student(ex, mapper, map_dtype=map_dtype, heldout=True)
                vals.append(selection_kl_per_example(self._pack_student(ex, logits), teacher).to(self.device))
        return torch.cat(vals).tolist() if vals else []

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
                  heldout: Sequence[Example], device: torch.device | str, free: int | None = None) -> Stage2Speed:
    """Explicit ``SpeedConfig`` values win; ``"auto"`` ones come from ESTIMATED bytes against a share of the free
    memory measured now (``placement.free_bytes`` of ``device``; ``free`` overrides, for tests). A train example
    takes (bf16 caches, fp32 map and logits) per prefix token source slots x3 + receiver slots x9 (fp32 mapped prefix,
    its grad, the cast cache), per continuation token logits ``V * 16`` (student + grad + fp32 teacher) + receiver
    slots x8 with recompute, x``ACT_SLOTS`` without (the activations a frozen layer saves for its input gradient).

    ``recompute`` auto = off when the longest example fits the budget ``RECOMPUTE_MARGIN`` x over without it. On OOM
    the runner halves the auto knobs; every knob is exact, so this never changes results beyond float noise."""
    dev = torch.device(device)
    free = free_bytes(dev) if free is None else free
    budget = max(1, int((GPU_SHARE if dev.type == "cuda" else HOST_SHARE) * free))
    V = vocab_size(tgt)
    s_tok, t_tok = src.cache.bytes_per_token(2), tgt.cache.bytes_per_token(2)

    def train_bytes(e: Example) -> int:
        return len(e.prefix) * (3 * s_tok + 9 * t_tok) + len(e.cont) * (16 * V + ACT_SLOTS * t_tok)

    if speed.recompute == "auto":
        recompute = bool(train) and RECOMPUTE_MARGIN * max(train_bytes(e) for e in train) > budget
    else:
        recompute = bool(speed.recompute)
    if speed.heldout_src_cache_gb == "auto":
        src_cache = min(sum(len(e.prefix) for e in heldout) * s_tok, int(SRC_CACHE_SHARE * free))
    else:
        src_cache = int(float(speed.heldout_src_cache_gb) * 2 ** 30)
    return Stage2Speed(recompute=recompute, src_cache_bytes=src_cache)
