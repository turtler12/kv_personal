"""The one held-out pass of stage 1 over the select docs: one prefill per model per doc serves every map, both for
content-space NRMSE ``sqrt(sum (pred - ref)^2 / sum ref^2)`` (float64 sums per target slot, pooled; also decides
``intercept = "auto"``) and, with ``nll=True``, the k rule's boundary NLL (:mod:`kvt.methods.select_k`).
Resumable per doc: the sums are checkpointed exactly after every doc."""

from __future__ import annotations

import os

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
    """One map's held-out results: per target slot float64 ``[sum err^2, sum ref^2]``, per-doc boundary NLLs, why the
    map became invalid (None = valid) and its digest."""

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


RESIDENT_RESERVE = 24 << 30
RESIDENT_ENV = "KVT_HELDOUT_RESIDENT"   # "1": keep the maps on the device regardless (speed only)
DOCS_ENV = "KVT_HELDOUT_DOCS"           # experiments only: score the first N select docs (changes the NRMSE)
"""Device bytes the held-out pass keeps free beside resident maps (prefill pieces, the products)."""


def _strided(slots: Slots, stride: int, length: int | None = None) -> Slots:
    return {s: [None if t is None else t[:, :length:stride] for t in per] for s, per in slots.items()}


def _only(slots: Slots, names: set[str]) -> Slots:
    """``slots`` restricted to ``names`` (the rest is freed at once)."""
    return {s: per for s, per in slots.items() if s in names}


def _cat(pieces: list[Slots]) -> Slots:
    return {s: [None if t is None else torch.cat([p[s][layer] for p in pieces], dim=1) for layer, t in enumerate(per)]
            for s, per in pieces[0].items()}


def _rounded(slots: Slots) -> Slots:
    return {s: [None if t is None else round_features(t) for t in per] for s, per in slots.items()}


def _predict(lm: SlotLayerMap, x: Tensor) -> Tensor:
    """fp32 ``lm.apply(x)`` of bf16 ``x`` [N, x_width]: float64 per-block bias, split bf16 GEMMs (~1e-5 relative)."""
    if lm.mlp is not None:
        raise ValueError(f"L{lm.target_layer}.{lm.target_slot}: the held-out pass scores stage-1 maps (no MLP)")
    W = lm.W.to(x.device)
    if lm.proj is not None:   # context taps: each tap block @ proj, as split GEMMs too
        d, P = int(lm.proj.shape[0]), lm.proj.to(x.device)
        x = torch.cat([x[:, :d].float(), *(split_mm(x[:, d * i:d * (i + 1)], P) for i in range(1, 1 + len(lm.taps)))],
                      -1)
    pred = split_mm(x, W)
    bias = None if lm.y_mean is None else lm.y_mean.to(x.device, torch.float64)
    if lm.x_mean is not None:
        xm = lm.x_mean.to(x.device, torch.float64)                                 # [G, d_in], G = 1 or heads
        shift = torch.einsum("gf,fgd->gd", xm, W.double().reshape(W.shape[0], xm.shape[0], -1)).reshape(-1)
        bias = -shift if bias is None else bias - shift
    return pred if bias is None else pred + bias.float()


def _accumulate(m: SlotMap, src: Slots, tgt: Slots, sums: dict[str, Tensor], dev: torch.device) -> None:
    """Add one doc's float64 ``[sum err^2, sum ref^2]`` per target slot into ``sums`` on ``dev``."""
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
    """Every map's :class:`Heldout` over the held-out docs in one pass; a checkpoint of other docs / maps / ``nll`` is
    ignored (clean start). Under TP every rank scores rank 0's maps from rank 0's resume point."""
    from kvt.train.parallel import agree, agree_map

    maps = {k: agree_map(m) for k, m in maps.items()}
    docs = ctx.docs()
    if nll:
        short = [d.id for d in docs.select if len(d.ids) < 3]
        if short:
            raise ValueError(f"select docs {short} have < 3 tokens; the boundary rule needs >= 3")
    stride = stage1_rules().docs.select_stride
    name = f"heldout-{tag}"
    hashing = ThreadPoolExecutor(max_workers=1, thread_name_prefix="heldout-digests")
    on_host = {k: m.to("cpu") for k, m in maps.items()}      # a thread's GPU read would queue behind prefills
    hashed = hashing.submit(lambda: {k: m.digest() for k, m in on_host.items()})
    hashing.shutdown(wait=False)
    out = {k: Heldout() for k in maps}
    got = ctx.ckpt.load(name)
    st = got[1] if got is not None else {}
    ok = st.get("docs_sha") == docs.sha and st.get("nll") == nll and st.get("digests") == hashed.result()
    start, saved = agree((int(st["docs_done"]), st["maps"]) if ok else (0, None))  # type: ignore[call-overload]
    if saved is not None:
        assert isinstance(saved, Mapping)
        out = {k: Heldout.of_state(v) for k, v in saved.items()}
        ctx.log(f"held-out pass ({tag}) resumed after {start}/{len(docs.select)} docs")
    n_docs = len(docs.select)
    if os.environ.get(DOCS_ENV):
        n_docs = min(n_docs, int(os.environ[DOCS_ENV]))
        ctx.log(f"held-out pass ({tag}): ${DOCS_ENV} caps it at the first {n_docs}/{len(docs.select)} select docs")
    if start < n_docs:
        _run(maps, ctx, out, hashed, range(start, n_docs), name=name, tag=tag, nll=nll, stride=stride)
    for k, h in out.items():
        h.digest = hashed.result()[k]
    return out


def _run(maps: Mapping[str, SlotMap], ctx: Stage1Context, out: dict[str, Heldout], hashed: Future[dict[str, str]],
         todo: range, *, name: str, tag: str, nll: bool, stride: int) -> None:
    """The doc loop of :func:`heldout_pass`: source and receiver in lockstep, piece by piece, so a doc's slots are never
    all held; checkpointed after every doc once the digests are hashed."""
    docs = ctx.docs()
    src, tgt = ctx.models()
    dev = src.input_device
    need = sum(lm.W.numel() * lm.W.element_size() for m in maps.values() for lm in m.layers)
    reads = {sl for m in maps.values() for lm in m.layers for _, sl in lm.inputs}       # slots the maps read / write
    writes = {lm.target_slot for m in maps.values() for lm in m.layers}
    # resident: every map on the device once; else maps move one layer at a time and references wait on the host
    free = free_bytes(dev)
    resident = need <= max(0.5 * free, free - RESIDENT_RESERVE) or os.environ.get(RESIDENT_ENV) == "1"
    ctx.log(f"held-out pass ({tag}): maps {need / 2**30:.1f} GiB, device free {free / 2**30:.1f} GiB: "
            f"{'resident' if resident else 'streamed per layer'}")
    on_dev = {k: m.to(dev) for k, m in maps.items()} if resident else dict(maps)
    s_look, t_look = Lookup(src, 1 if nll else stride), Lookup(tgt, stride)   # the boundary NLL maps every token
    chunk = capture_chunk([src, tgt], (1, max(len(docs.select[i].ids) for i in todo)), stride,
                          held=[nll, False])          # the source's pieces are kept for the NLL, the receiver's not
    t0 = time.time()
    for i in todo:
        ids = docs.select[i].ids
        L = len(ids)
        kept: list[Slots] = []
        doc: dict[str, dict[str, Tensor]] = {k: {} for k in on_dev}
        with torch.no_grad():
            for s_piece, t_piece in zip(s_look.pieces(ids, chunk), t_look.pieces(ids, chunk), strict=True):
                s_piece, t_piece = _only(s_piece, reads), _only(t_piece, writes)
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
            ctx.log(f"held-out pass ({tag}) docs {i + 1}/{len(docs.select)}, {time.time() - t0:.0f}s")
