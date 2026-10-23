"""The one held-out pass of stage 1 over the select docs (never an eval benchmark): per doc, ONE prefill per model
(or a read of its slots from the per-model slot cache, :mod:`kvt.stats.slot_cache`) serves every map, both for

* content-space NRMSE (diagnostic; also decides ``intercept = "auto"``): every map predicts the receiver's slots
  from the source's at ``GlobalsConfig.docs.select_stride`` and ``sqrt(sum (pred - ref)^2 / sum ref^2)`` is
  accumulated in float64 per target slot and pooled over all slots (``glm5_map.heldout_nrmse`` /
  ``select_k.heldout_nrmse``). Features are bf16-rounded like the moments; maps are applied in float32 (as the GLM
  NRMSE that drove the intercept choice) as ONE split bf16 GEMM per map layer (:func:`kvt.gemm.split_mm`, ~1e-5
  relative): ``x_c @ W + y_mean = x @ W + (y_mean - x_mean @ W)`` per output block, which also covers per-head maps
  without a per-head copy of the input. The float64 sums stay on the device and sync once per doc. (A closed form
  off cached select-doc moments was measured and rejected in round 3: ``docs/SPEEDUPS.md``.);
* the k rule's boundary NLL (``nll=True``, :mod:`kvt.methods.select_k`): the source's RoPE-free slots of [0, L-2)
  are mapped into a receiver cache (:func:`kvt.maps.bridge.mapped_cache`, mapped in the source's cache dtype), the
  receiver decodes token L-2 at position L-2 and the NLL of token L-1 is taken. A non-finite NLL makes the map
  invalid (it is not scored on later docs).

Resumable per doc: the running sums and NLLs (as ``float.hex``) are checkpointed after every doc and a re-run with the
same maps and docs continues exactly.
"""

from __future__ import annotations

import math
import time
from collections.abc import Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field

import torch
from torch import Tensor
from torch.nn import functional as F

from kvt.gemm import split_mm
from kvt.maps.artifact import SlotLayerMap, SlotMap
from kvt.maps.bridge import mapped_cache
from kvt.methods.base import Stage1Context
from kvt.methods.ridge import stage1_rules
from kvt.models.base import Slots
from kvt.models.placement import free_bytes
from kvt.stats.capture import Lookup, capture_chunk, free_device_memory
from kvt.stats.moments import round_features
from kvt.store.checkpoint import hexf, unhexf

POOLED = "pooled"


@dataclass
class Heldout:
    """One map's held-out results: per target slot float64 ``[sum err^2, sum ref^2]``, the per-doc boundary NLLs
    (``nll=True`` only), why the map became invalid (None = valid) and its digest (computed once per pass: hashing a
    stage-1 map takes seconds)."""

    sums: dict[str, list[float]] = field(default_factory=dict)
    nlls: list[float] = field(default_factory=list)
    invalid: str | None = None
    digest: str = ""

    def nrmse(self) -> dict[str, float]:
        """slot -> sqrt(err / ref) (slots with a zero reference are left out) and ``"pooled"`` over every slot."""
        out = {s: math.sqrt(a / b) for s, (a, b) in self.sums.items() if b > 0}
        out[POOLED] = math.sqrt(sum(a for a, _ in self.sums.values()) /
                                max(sum(b for _, b in self.sums.values()), 1e-30))
        return out

    def state(self) -> dict[str, object]:
        return {"sums": {s: [hexf(a), hexf(b)] for s, (a, b) in self.sums.items()},
                "nlls": [hexf(x) for x in self.nlls], "invalid": self.invalid}

    @classmethod
    def of_state(cls, st: Mapping[str, object]) -> Heldout:
        sums, nlls = st["sums"], st["nlls"]
        assert isinstance(sums, Mapping) and isinstance(nlls, list)
        return cls({s: [unhexf(a), unhexf(b)] for s, (a, b) in sums.items()}, [unhexf(x) for x in nlls],
                   st["invalid"])  # type: ignore[arg-type]


def _strided(slots: Slots, stride: int, length: int | None = None) -> Slots:
    return {s: [None if t is None else t[:, :length:stride] for t in per] for s, per in slots.items()}


def _only(slots: Slots, names: set[str]) -> Slots:
    """``slots`` restricted to ``names`` (the rest is freed at once: Qwen3.5 records slots no map reads, 32k tokens)."""
    return {s: per for s, per in slots.items() if s in names}


def _cat(pieces: list[Slots]) -> Slots:
    return {s: [None if t is None else torch.cat([p[s][layer] for p in pieces], dim=1) for layer, t in enumerate(per)]
            for s, per in pieces[0].items()}


def _rounded(slots: Slots) -> Slots:
    return {s: [None if t is None else round_features(t) for t in per] for s, per in slots.items()}


def _predict(lm: SlotLayerMap, x: Tensor) -> Tensor:
    """fp32 ``lm.apply(x)`` of bf16 ``x`` [N, d_in] (module doc): the per-block bias ``y_mean - x_mean_g @ W_g`` in
    float64, the product as split bf16 GEMMs."""
    if lm.mlp is not None:
        raise ValueError(f"L{lm.target_layer}.{lm.target_slot}: the held-out pass scores stage-1 maps (no MLP)")
    W = lm.W.to(x.device)
    pred = split_mm(x, W)
    bias = None if lm.y_mean is None else lm.y_mean.to(x.device, torch.float64)
    if lm.x_mean is not None:
        xm = lm.x_mean.to(x.device, torch.float64)                                 # [G, d_in], G = 1 or heads
        shift = torch.einsum("gf,fgd->gd", xm, W.double().reshape(W.shape[0], xm.shape[0], -1)).reshape(-1)
        bias = -shift if bias is None else bias - shift
    return pred if bias is None else pred + bias.float()


def _accumulate(m: SlotMap, src: Slots, tgt: Slots, sums: dict[str, Tensor], dev: torch.device) -> None:
    """Add one doc's float64 ``[sum err^2, sum ref^2]`` per target slot into the tensors ``sums`` on ``dev`` (the
    map's layers, inputs and references are moved there one layer at a time)."""
    for lm in m.layers:
        pieces = [src[slot][layer] for layer, slot in lm.inputs]
        x = torch.cat([p.to(dev) for p in pieces], dim=-1) if len(pieces) > 1 else pieces[0].to(dev)
        pred = _predict(lm, x.reshape(-1, x.shape[-1]))
        ref = tgt[lm.target_slot][lm.target_layer]
        assert ref is not None
        ref = ref.to(dev).reshape(pred.shape).double()
        part = torch.stack([((pred.double() - ref) ** 2).sum(), (ref * ref).sum()])
        sums[lm.target_slot] = part if lm.target_slot not in sums else sums[lm.target_slot] + part


def heldout_pass(maps: Mapping[str, SlotMap], ctx: Stage1Context, *, tag: str, nll: bool) -> dict[str, Heldout]:
    """Every map's :class:`Heldout` over the held-out docs in ONE pass (module doc). Checkpoint ``heldout-<tag>``
    holds ``{"docs_done", "docs_sha", "digests", "nll", "maps"}``; a state of other docs, maps or ``nll`` is ignored
    (clean start). The digests (seconds per GiB of map) are hashed on a thread while the first doc is prefilled."""
    docs = ctx.docs()
    if nll:
        short = [d.id for d in docs.select if len(d.ids) < 3]
        if short:
            raise ValueError(f"select docs {short} have < 3 tokens; the boundary rule needs >= 3")
    stride = stage1_rules().docs.select_stride
    name = f"heldout-{tag}"
    hashing = ThreadPoolExecutor(max_workers=1, thread_name_prefix="heldout-digests")
    on_host = {k: m.to("cpu") for k, m in maps.items()}      # one copy now: a GPU read from the thread would queue
    hashed = hashing.submit(lambda: {k: m.digest() for k, m in on_host.items()})   # behind the prefills
    hashing.shutdown(wait=False)
    out = {k: Heldout() for k in maps}
    start = 0
    got = ctx.ckpt.load(name)
    if got is not None:
        st = got[1]
        if st.get("docs_sha") == docs.sha and st.get("nll") == nll and st.get("digests") == hashed.result():
            start = int(st["docs_done"])  # type: ignore[arg-type]
            saved = st["maps"]
            assert isinstance(saved, Mapping)
            out = {k: Heldout.of_state(v) for k, v in saved.items()}
            ctx.log(f"held-out pass ({tag}) resumed after {start}/{len(docs.select)} docs")
    if start < len(docs.select):
        _run(maps, ctx, out, hashed, range(start, len(docs.select)), name=name, tag=tag, nll=nll, stride=stride)
    for k, h in out.items():
        h.digest = hashed.result()[k]
    return out


def _run(maps: Mapping[str, SlotMap], ctx: Stage1Context, out: dict[str, Heldout], hashed: Future[dict[str, str]],
         todo: range, *, name: str, tag: str, nll: bool, stride: int) -> None:
    """The doc loop of :func:`heldout_pass` over ``todo``, checkpointed after every doc once the digests are hashed.
    Source and receiver go in lockstep, one piece of :func:`~kvt.stats.capture.capture_chunk` tokens at a time (the
    whole doc when it fits, as on 32k docs), each piece's NRMSE sums added before the next piece is prefilled or
    read, so the doc's slots are never all held (the boundary NLL keeps the source's: it maps the whole prefix).
    Both models' slots come through the slot cache (``kvt.stats.capture.Lookup``), the next doc prefetched."""
    docs = ctx.docs()
    src, tgt = ctx.models()
    dev = src.input_device
    need = sum(lm.W.numel() * lm.W.element_size() for m in maps.values() for lm in m.layers)
    reads = {sl for m in maps.values() for lm in m.layers for _, sl in lm.inputs}       # captured slots kept per piece:
    writes = {lm.target_slot for m in maps.values() for lm in m.layers}                # what the maps read / write
    # resident: every map on the device once. Else (Qwen3.5 nu 1..6: 51-94 GiB of maps) the maps stay on the host and
    # move one layer at a time (NRMSE and NLL each), and the receiver's references wait on the host: the peak is one
    # map layer, not one map + every reference (an 80 GB card shared with another job)
    resident = need <= 0.5 * free_bytes(dev)
    on_dev = {k: m.to(dev) for k, m in maps.items()} if resident else dict(maps)
    s_look, t_look = Lookup(src, 1 if nll else stride), Lookup(tgt, stride)   # the boundary NLL maps every token
    chunk = capture_chunk([src, tgt], (1, max(len(docs.select[i].ids) for i in todo)), stride,
                          held=[nll, False])          # the source's pieces are kept for the NLL, the receiver's not
    t0 = time.time()
    for i in todo:
        ids = docs.select[i].ids
        L = len(ids)
        for d in docs.select[i:i + 2]:          # this doc (first in the queue), then the next one ahead
            s_look.prefetch(d.ids, chunk)
            t_look.prefetch(d.ids, chunk)
        kept: list[Slots] = []
        doc: dict[str, dict[str, Tensor]] = {k: {} for k in on_dev}
        with torch.no_grad():
            for s_piece, t_piece in zip(s_look.pieces(ids, chunk), t_look.pieces(ids, chunk), strict=True):
                s_piece, t_piece = _only(s_piece, reads), _only(t_piece, writes)   # Qwen3.5: slots no map reads
                s_nrmse = _rounded(s_piece if s_look.stride == stride else _strided(s_piece, stride))
                t_nrmse = _rounded(t_piece)
                if not resident:
                    t_nrmse = {s: [None if t is None else t.cpu() for t in per] for s, per in t_nrmse.items()}
                for k, m in on_dev.items():
                    _accumulate(m, s_nrmse, t_nrmse, doc[k], dev)
                del s_nrmse, t_nrmse, t_piece
                if nll:
                    kept.append(s_piece)
                del s_piece
            names = [(k, s) for k in doc for s in doc[k]]
            sums = torch.stack([doc[k][s] for k, s in names]).tolist() if names else []   # one sync per doc
            for (k, s), (err, ref) in zip(names, sums, strict=True):
                acc = out[k].sums.setdefault(s, [0.0, 0.0])
                acc[0] += err
                acc[1] += ref
            if nll:
                prefix = _strided(kept[0] if len(kept) == 1 else _cat(kept), 1, L - 2)
                del kept
                ids_t = torch.tensor([list(ids)], dtype=torch.long, device=tgt.input_device)
                positions = torch.arange(L - 2, dtype=torch.long)
                for k, m in on_dev.items():
                    if out[k].invalid is not None:
                        continue
                    cache = mapped_cache(prefix, m, tgt, positions=positions, map_dtype=src.dtype,
                                         cache_dtype=src.dtype, frozen=False)
                    logits = tgt.forward(ids_t[:, L - 2:L - 1], cache,
                                         position_ids=torch.tensor([[L - 2]], device=tgt.input_device)).logits
                    value = float(F.cross_entropy(logits[:, -1, :].float(), ids_t[:, L - 1]).item())
                    del cache, logits
                    if math.isfinite(value):
                        out[k].nlls.append(value)
                    else:
                        out[k].invalid = f"select doc {i}: next-token NLL must be finite"
                del prefix
        free_device_memory()
        if hashed.done() or i == todo[-1]:     # the state names its maps: saved once their digests are in
            ctx.ckpt.save(name, {}, {"docs_done": i + 1, "docs_sha": docs.sha, "digests": hashed.result(), "nll": nll,
                                     "maps": {k: h.state() for k, h in out.items()}})
        if (i + 1) % 8 == 0 or i + 1 == len(docs.select):
            ctx.log(f"held-out pass ({tag}) docs {i + 1}/{len(docs.select)}, {time.time() - t0:.0f}s (slot cache "
                    f"hits: source {s_look.hits}, receiver {t_look.hits})")
