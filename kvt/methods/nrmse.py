"""Held-out content-space NRMSE of stage-1 maps (diagnostic; also decides ``intercept = "auto"``): each held-out
select doc is prefilled on both models, read out at stride 1, every map predicts the receiver's slots from the
source's, and ``sqrt(sum (pred - ref)^2 / sum ref^2)`` is accumulated in float64 per target slot and pooled over all
slots (``glm5_map.heldout_nrmse`` / ``select_k.heldout_nrmse``). Features are bf16-rounded like the moments; the
maps are applied in float32 (as the GLM NRMSE that drove the intercept choice). Resumable per doc: the running sums
(as ``float.hex``) are checkpointed after every doc and a re-run with the same maps and docs continues exactly.
"""

from __future__ import annotations

import math
import time
from collections.abc import Mapping

import torch

from kvt.maps.artifact import SlotMap
from kvt.methods.base import Stage1Context
from kvt.models.base import Slots
from kvt.stats.capture import doc_slots
from kvt.stats.moments import round_features
from kvt.store.checkpoint import hexf, unhexf

POOLED = "pooled"
Sums = dict[str, dict[str, list[float]]]   # map name -> target slot -> [sum err^2, sum ref^2]


def _rounded(slots: Slots) -> Slots:
    return {s: [None if t is None else round_features(t) for t in per] for s, per in slots.items()}


def _accumulate(m: SlotMap, src: Slots, tgt: Slots, sums: dict[str, list[float]]) -> None:
    """Add one doc's squared errors / squared references per target slot (one target layer at a time)."""
    for lm in m.layers:
        pieces = [src[slot][layer] for layer, slot in lm.inputs]
        dev = lm.W.device
        x = torch.cat([p.to(dev) for p in pieces], dim=-1) if len(pieces) > 1 else pieces[0].to(dev)
        pred = lm.apply(x, dtype=torch.float32)
        ref = tgt[lm.target_slot][lm.target_layer]
        assert ref is not None
        ref = ref.to(dev).double()
        acc = sums.setdefault(lm.target_slot, [0.0, 0.0])
        acc[0] += float(((pred.double() - ref) ** 2).sum())
        acc[1] += float((ref * ref).sum())


def nrmse_from_sums(sums: Mapping[str, list[float]]) -> dict[str, float]:
    """slot -> sqrt(err / ref) (slots with a zero reference are left out) and ``"pooled"`` over every slot."""
    out = {s: math.sqrt(a / b) for s, (a, b) in sums.items() if b > 0}
    out[POOLED] = math.sqrt(sum(a for a, _ in sums.values()) / max(sum(b for _, b in sums.values()), 1e-30))
    return out


def nrmse_sums(maps: Mapping[str, SlotMap], ctx: Stage1Context, *, tag: str) -> Sums:
    """Per map and target slot the float64 [error, reference] sums over every held-out doc, in ONE pass (one re-prefill
    per doc for all maps). Checkpoint ``nrmse-<tag>`` holds ``{"docs_done", "docs_sha", "digests", "sums"}``; a state
    of other docs or other maps is ignored (clean start)."""
    docs = ctx.docs()
    name = f"nrmse-{tag}"
    digests = {k: m.digest() for k, m in maps.items()}
    sums: Sums = {k: {} for k in maps}
    start = 0
    got = ctx.ckpt.load(name)
    if got is not None:
        st = got[1]
        if st.get("docs_sha") == docs.sha and st.get("digests") == digests:
            start = int(st["docs_done"])  # type: ignore[arg-type]
            raw = st["sums"]
            assert isinstance(raw, Mapping)
            sums = {k: {s: [unhexf(a), unhexf(b)] for s, (a, b) in per.items()} for k, per in raw.items()}
            ctx.log(f"held-out NRMSE ({tag}) resumed after {start}/{len(docs.select)} docs")
    if start >= len(docs.select):
        return sums
    src, tgt = ctx.models()
    dev = src.input_device
    on_dev = {k: m.to(dev) for k, m in maps.items()}
    t0 = time.time()
    for i in range(start, len(docs.select)):
        ids = torch.tensor([list(docs.select[i].ids)], dtype=torch.long)
        s_slots = _rounded(doc_slots(src, ids, stride=1))
        t_slots = _rounded(doc_slots(tgt, ids, stride=1))
        with torch.no_grad():
            for k, m in on_dev.items():
                _accumulate(m, s_slots, t_slots, sums[k])
        del s_slots, t_slots
        ctx.ckpt.save(name, {}, {"docs_done": i + 1, "docs_sha": docs.sha, "digests": digests,
                                 "sums": {k: {s: [hexf(a), hexf(b)] for s, (a, b) in per.items()}
                                          for k, per in sums.items()}})
        if (i + 1) % 8 == 0 or i + 1 == len(docs.select):
            ctx.log(f"held-out NRMSE ({tag}) docs {i + 1}/{len(docs.select)}, {time.time() - t0:.0f}s")
    return sums


def heldout_nrmse(m: SlotMap, ctx: Stage1Context, *, tag: str) -> dict[str, float]:
    """slot -> NRMSE over the held-out docs, plus ``"pooled"`` (``tag`` names the resume unit, e.g. "base")."""
    return nrmse_from_sums(nrmse_sums({"map": m}, ctx, tag=tag)["map"])
