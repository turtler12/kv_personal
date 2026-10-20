"""The one held-out pass of stage 1 over the select docs (never an eval benchmark): per doc, ONE prefill per model
serves every map, both for

* content-space NRMSE (diagnostic; also decides ``intercept = "auto"``): every map predicts the receiver's slots
  from the source's at ``GlobalsConfig.docs.select_stride`` and ``sqrt(sum (pred - ref)^2 / sum ref^2)`` is
  accumulated in float64 per target slot and pooled over all slots (``glm5_map.heldout_nrmse`` /
  ``select_k.heldout_nrmse``). Features are bf16-rounded like the moments; maps are applied in float32 (as the GLM
  NRMSE that drove the intercept choice);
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
from dataclasses import dataclass, field

import torch
from torch.nn import functional as F

from kvt.maps.artifact import SlotMap
from kvt.maps.bridge import mapped_cache
from kvt.methods.base import Stage1Context
from kvt.methods.ridge import stage1_rules
from kvt.models.base import Slots
from kvt.stats.capture import doc_slots, free_device_memory
from kvt.stats.moments import round_features
from kvt.store.checkpoint import hexf, unhexf

POOLED = "pooled"


@dataclass
class Heldout:
    """One map's held-out results: per target slot float64 ``[sum err^2, sum ref^2]``, the per-doc boundary NLLs
    (``nll=True`` only) and why the map became invalid (None = valid)."""

    sums: dict[str, list[float]] = field(default_factory=dict)
    nlls: list[float] = field(default_factory=list)
    invalid: str | None = None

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


def heldout_pass(maps: Mapping[str, SlotMap], ctx: Stage1Context, *, tag: str, nll: bool) -> dict[str, Heldout]:
    """Every map's :class:`Heldout` over the held-out docs in ONE pass (module doc). Checkpoint ``heldout-<tag>``
    holds ``{"docs_done", "docs_sha", "digests", "nll", "maps"}``; a state of other docs, maps or ``nll`` is ignored
    (clean start)."""
    docs = ctx.docs()
    if nll:
        short = [d.id for d in docs.select if len(d.ids) < 3]
        if short:
            raise ValueError(f"select docs {short} have < 3 tokens; the boundary rule needs >= 3")
    stride = stage1_rules().docs.select_stride
    name = f"heldout-{tag}"
    digests = {k: m.digest() for k, m in maps.items()}
    out = {k: Heldout() for k in maps}
    start = 0
    got = ctx.ckpt.load(name)
    if got is not None:
        st = got[1]
        if st.get("docs_sha") == docs.sha and st.get("digests") == digests and st.get("nll") == nll:
            start = int(st["docs_done"])  # type: ignore[arg-type]
            saved = st["maps"]
            assert isinstance(saved, Mapping)
            out = {k: Heldout.of_state(v) for k, v in saved.items()}
            ctx.log(f"held-out pass ({tag}) resumed after {start}/{len(docs.select)} docs")
    if start >= len(docs.select):
        return out
    src, tgt = ctx.models()
    on_dev = {k: m.to(src.input_device) for k, m in maps.items()}
    t0 = time.time()
    for i in range(start, len(docs.select)):
        ids = torch.tensor([list(docs.select[i].ids)], dtype=torch.long)
        L = ids.shape[1]
        s_full = doc_slots(src, ids, stride=1)
        with torch.no_grad():
            s_nrmse = _rounded(s_full if stride == 1 else _strided(s_full, stride))
            t_nrmse = _rounded(doc_slots(tgt, ids, stride=stride))
            for k, m in on_dev.items():
                _accumulate(m, s_nrmse, t_nrmse, out[k].sums)
            del s_nrmse, t_nrmse
            if nll:
                prefix = _strided(s_full, 1, L - 2)
                ids_t = ids.to(tgt.input_device)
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
        del s_full
        free_device_memory()
        ctx.ckpt.save(name, {}, {"docs_done": i + 1, "docs_sha": docs.sha, "digests": digests, "nll": nll,
                                 "maps": {k: h.state() for k, h in out.items()}})
        if (i + 1) % 8 == 0 or i + 1 == len(docs.select):
            ctx.log(f"held-out pass ({tag}) docs {i + 1}/{len(docs.select)}, {time.time() - t0:.0f}s")
    return out
