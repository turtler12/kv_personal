"""Stage-2 forwards through a (source, receiver) pair, one example or one PACK of examples per forward, never
padded. With ``p`` = prefix length and ``c`` = continuation length, an example takes three forwards:

* SOURCE prefill of ``Example.source_ids`` -> its RoPE-free slots ``[1, p, w]`` (``kvt.maps.bridge.source_slots``).
* STUDENT: the mapped prefix (``bridge.mapped_cache``) as a frozen receiver cache at positions ``0..p-1``, then the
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

from kvt.config.keys import teacher_key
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
    pack_bytes: int = 0         # estimated bytes of one packed forward (0: one example per forward)

    def record(self) -> dict[str, object]:
        return dict(self.__dict__)


class PairObjective:
    """The stage-2 objective over a (source, receiver) pair (module doc).

    ``teacher`` = the memo of teacher hidden states (``teacher_topk`` = the KL term's top-K setting, None = exact);
    train teachers are memoised with ``memo_train``, held-out teachers always. Held-out source slots are kept on
    ``device`` up to ``speed.src_cache_bytes`` (the source is frozen: exact)."""

    def __init__(self, src: ModelAdapter, tgt: ModelAdapter, teacher: TeacherMemo, *, teacher_topk: int | None,
                 speed: Stage2Speed, device: torch.device | str, memo_train: bool) -> None:
        self.src, self.tgt, self.teacher, self.topk = src, tgt, teacher, teacher_topk
        self.speed, self.device, self.memo_train = speed, torch.device(device), memo_train
        self._keys: dict[int, tuple[Example, str]] = {}
        self._rows: dict[int, tuple[Example, Tensor | None]] = {}
        self._src_cache: dict[tuple[int, ...], tuple[tuple[Example, ...], Slots]] = {}
        self.src_cache_bytes = 0
        self.head = output_head(tgt)
        self._head_checked = False
        self._sizes = stage2_sizes(src, tgt)
        self.packable = speed.pack_bytes > 0 and not speed.recompute and all(
            callable(getattr(a, "pack", None)) for a in (src, tgt))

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
        first forward checks that the output embedding of those rows is the forward's logits."""
        tgt, c = self.tgt, len(ex.cont)
        dev = tgt.input_device
        ids = _ids((*ex.prefix, *ex.cont), dev)
        fed: list[Tensor] = []
        hook = self.head.register_forward_pre_hook(lambda _m, args: fed.append(args[0]))
        tr = None
        try:
            with torch.no_grad():
                if cfg is not None:
                    with self._capture(cfg) as tr:
                        out = tgt.forward(ids, tgt.new_cache(1), logits_to_keep=c,
                                          position_ids=torch.arange(ids.shape[1], device=dev)[None])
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
    def source(self, exs: Sequence[Example], *, heldout: bool) -> Slots:
        """The source slots ``[1, sum p, w]`` per layer of the examples ``exs`` one after another (one packed prefill,
        no grad); held-out ones are kept up to the budget."""
        key = tuple(id(e) for e in exs)
        hit = self._src_cache.get(key)
        if hit is not None:
            return hit[1]
        with torch.no_grad():
            if len(exs) == 1:
                slots = bridge.source_slots(self.src, _ids(exs[0].source_ids, self.src.input_device))
            else:
                slots = bridge.packed_source_slots(self.src, [e.source_ids for e in exs])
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
        (:func:`example_bytes`) stay within ``speed.pack_bytes``; one example per forward when the pair cannot pack
        (an adapter without ``pack``, recompute on). Exact: every example's outputs are those of its own forward."""
        if not self.packable:
            return [[i] for i in range(len(examples))]
        packs: list[list[int]] = []
        room: list[int] = []
        for i, e in enumerate(examples):
            need = example_bytes(e, *self._sizes)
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
        cache = bridge.mapped_cache(self.source(exs, heldout=heldout), mapper, tgt, positions=positions,
                                    map_dtype=map_dtype, frozen=not isinstance(mapper, SlotMap))
        ids = _ids([t for e in exs for t in e.cont], dev)
        pos = torch.cat([torch.arange(a, a + b, device=dev) for a, b in zip(p, c, strict=True)])[None]
        rows = [self.rows(e) for e in exs]
        example = torch.cat([torch.full((n if r is None else int(r.shape[0]),), i, dtype=torch.long)
                             for i, (n, r) in enumerate(zip(c, rows, strict=True))])
        example = example.pin_memory() if self.device.type == "cuda" else example
        tr = None
        if len(exs) == 1:
            if cfg is not None:
                with self._capture(cfg) as tr:
                    out = tgt.forward(ids, cache, position_ids=pos, logits_to_keep=c[0])
            else:
                with recompute_layers(tgt.decoder_layers(), enabled=torch.is_grad_enabled() and self.speed.recompute):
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
        return StudentOut(logits=logits.to(self.device), example=example, trace=None), tr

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
        with torch.no_grad():
            for pack in self.packs(examples):
                exs = [examples[i] for i in pack]
                teacher = self._teacher_pack(exs, [self.teacher_hidden(e, heldout=True) for e in exs])
                student, _ = self.student(exs, mapper, map_dtype=map_dtype, heldout=True)
                for i, v in zip(pack, selection_kl_per_example(student, teacher).to(self.device).unbind(0),
                                strict=True):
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
GPU_SHARE = 0.5            # share of the free device memory a training forward may plan for
HOST_SHARE = 0.25          # CPU training: share of MemAvailable
SRC_CACHE_SHARE = 0.35     # "auto" held-out source cache: share of the free memory (the rest of it after GPU_SHARE
                           # and the teacher memo's ``teacher.AUTO_SHARE``)
ACT_SLOTS = 32             # saved activations of a frozen receiver layer per continuation token, in cache-slot bytes
RECOMPUTE_MARGIN = 2       # "auto" recompute: off when the longest example fits this many times over without it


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


def example_bytes(e: Example, s_tok: int, t_tok: int, vocab: int, act_tok: int | None = None) -> int:
    """Estimated bytes of one train example's forward + backward (bf16 caches, fp32 map and logits; per-token slot
    bytes ``s_tok`` / ``t_tok`` of the source / receiver): per prefix token source slots x3 + receiver slots x9 (fp32
    mapped prefix, its grad, the cast cache), per continuation token logits ``vocab * 16`` (student + grad + fp32
    teacher) + receiver slots x``ACT_SLOTS`` (the activations a frozen layer saves for its input gradient; ``act_tok``
    = the receiver's own estimate of those bytes per token when it has one, :func:`stage2_sizes`)."""
    act = ACT_SLOTS * t_tok if act_tok is None else act_tok
    return len(e.prefix) * (3 * s_tok + 9 * t_tok) + len(e.cont) * (16 * vocab + act)


def stage2_sizes(src: ModelAdapter, tgt: ModelAdapter) -> tuple[int, int, int, int | None]:
    """(source bytes / prefix token, receiver bytes / prefix token, vocab, receiver activation bytes / continuation
    token or None) for :func:`example_bytes`: an adapter's ``stage2_token_bytes(role)`` / ``stage2_act_bytes()`` when
    it defines them (a hybrid whose capture slots are not what stage 2 holds, ``kvt.models.qwen3_5``), else the cache's
    ``bytes_per_token`` and the ``ACT_SLOTS`` proxy."""
    def tok(a: ModelAdapter, role: str) -> int:
        f = getattr(a, "stage2_token_bytes", None)
        return int(f(role)) if callable(f) else a.cache.bytes_per_token(2)

    act = getattr(tgt, "stage2_act_bytes", None)
    return tok(src, "source"), tok(tgt, "receiver"), vocab_size(tgt), int(act()) if callable(act) else None


def resolve_speed(speed: SpeedConfig, *, src: ModelAdapter, tgt: ModelAdapter, train: Sequence[Example],
                  heldout: Sequence[Example], device: torch.device | str, free: int | None = None) -> Stage2Speed:
    """Explicit ``SpeedConfig`` values win; ``"auto"`` ones come from ESTIMATED bytes (:func:`example_bytes`)
    against a share of the free memory measured now (:func:`available_bytes` of ``device``; ``free`` overrides, for
    tests).

    ``recompute`` auto = off when the longest example fits the budget ``RECOMPUTE_MARGIN`` x over without it.
    ``pack_bytes`` = the same per-forward bound (budget / ``RECOMPUTE_MARGIN``, 0 with recompute): short examples are
    packed into one forward up to it, so a pack never plans more memory than the longest example may. On OOM the
    runner halves the auto knobs; every knob is exact, so this never changes results beyond float noise."""
    dev = torch.device(device)
    free = available_bytes(dev) if free is None else free
    budget = max(1, int((GPU_SHARE if dev.type == "cuda" else HOST_SHARE) * free))
    sizes = stage2_sizes(src, tgt)
    if speed.recompute == "auto":
        recompute = bool(train) and RECOMPUTE_MARGIN * max(example_bytes(e, *sizes) for e in train) > budget
    else:
        recompute = bool(speed.recompute)
    if speed.heldout_src_cache_gb == "auto":
        src_cache = min(sum(len(e.prefix) for e in heldout) * src.cache.bytes_per_token(2), int(SRC_CACHE_SHARE * free))
    else:
        src_cache = int(float(speed.heldout_src_cache_gb) * 2 ** 30)
    return Stage2Speed(recompute=recompute, src_cache_bytes=src_cache,
                       pack_bytes=0 if recompute else budget // RECOMPUTE_MARGIN)
