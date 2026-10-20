"""Stage1 retrieval-weighted ridge (``~/kvt_ref/kvt/rwridge.py``): the top-k ridge map with every training sample
weighted, per target layer and head block, by the receiver's own long-range attention mass on that token
(``ModelAdapter.attention_mass``, ATTENTION_SCORES).

1. Captures (:func:`kvt.stats.capture.capture_set`): strided slots of both models + the raw mass per train doc.
2. Layer order: unweighted single-source same-head R^2 (``score_lam``) from moments accumulated over the captures,
   as ridge (the old rwridge reused ridge's layer scores).
3. Weights (:func:`temper_weights`): each (layer, head) row over ALL train samples -> mean 1 -> ``** gamma`` -> clip
   to [clip_min, clip_max] -> mean 1 (an all-zero row falls back to uniform).
4. Per (target layer, slot, head h): the weighted centered ridge ``x_mean = sum w x / sum w``,
   ``(Xc^T W Xc + lam I) B = Xc^T W Yc`` (``fit_weighted_centered_ridge``), read off weighted fp64 moments of the
   top-k_max layers' features (the top-k orders are prefixes of one ranking, so every k's system is a sub-block);
   float64 re-solve on a non-finite ``solve_dtype`` solve, an error if still non-finite. Per-head means -> the
   SlotMap's ``x_mean`` [heads, d_in].
5. Every k of ``k_candidates`` -> canonical :func:`kvt.methods.select_k.select`; held-out NRMSE as a diagnostic.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import ClassVar, Literal

import torch
from torch import Tensor

from kvt.config.schema import RwridgeConfig
from kvt.maps.artifact import SlotLayerMap, SlotMap
from kvt.methods import select_k
from kvt.methods.base import Record, Stage1Context, register_stage1
from kvt.methods.nrmse import nrmse_from_sums, nrmse_sums
from kvt.methods.ridge import build_map, group_for, layer_scores, solve_spd, top_k_layers
from kvt.models.base import CacheSpec, Capability, Slots, input_order
from kvt.stats.moments import (
    MomentAccumulator,
    accumulator_bytes,
    host_budget_bytes,
    moments_device,
    round_features,
    target_features,
)


def temper_weights(raw: Tensor, *, gamma: float, clip_min: float, clip_max: float) -> Tensor:
    """Final per-(layer, head, sample) weights from the raw mass [L, H, N] (float32; ``rwridge.temper_weights``)."""
    w = raw.to(torch.float32)
    if not bool(torch.isfinite(w).all()) or bool((w < 0).any()):
        raise ValueError("raw attention mass must be finite and non-negative")
    mean = w.mean(dim=-1, keepdim=True)
    empty = mean <= 0
    w = torch.where(empty, torch.ones_like(w), w / torch.where(empty, torch.ones_like(mean), mean))
    w = w.pow(gamma).clamp(clip_min, clip_max)
    return w / w.mean(dim=-1, keepdim=True)


class WeightedHeadMoments:
    """Per-head weighted fp64 sums of one (target layer, slot) over the features of a fixed input list: ``sw`` [H],
    ``swx`` [H, p], ``swy`` [H, hd], ``swxx`` [H, p, p], ``swxy`` [H, p, hd]."""

    def __init__(self, p: int, heads: int, hd: int, device: torch.device) -> None:
        f64 = {"dtype": torch.float64, "device": device}
        self.heads, self.hd = heads, hd
        self.sw = torch.zeros(heads, **f64)
        self.swx = torch.zeros(heads, p, **f64)
        self.swy = torch.zeros(heads, hd, **f64)
        self.swxx = torch.zeros(heads, p, p, **f64)
        self.swxy = torch.zeros(heads, p, hd, **f64)

    @staticmethod
    def nbytes(p: int, heads: int, hd: int) -> int:
        return 8 * heads * (1 + p + hd + p * p + p * hd)

    def add(self, x: Tensor, y: Tensor, w: Tensor) -> None:
        """x [N, p], y [N, heads * hd], w [heads, N] (float64)."""
        xw = w[:, :, None] * x[None]                                    # [H, N, p]
        yh = y.view(-1, self.heads, self.hd).permute(1, 0, 2)          # [H, N, hd]
        self.swxx += xw.transpose(1, 2) @ x
        self.swxy += torch.bmm(xw.transpose(1, 2), yh)
        self.swx += xw.sum(1)
        self.swy += (w[:, :, None] * yh).sum(1)
        self.sw += w.sum(1)

    def solve(self, cols: Tensor, *, lam: float, solve_dtype: str) -> tuple[Tensor, Tensor, Tensor]:
        """(W [p_k, heads*hd], x_mean [heads, p_k], y_mean [heads*hd]) fp32 over the feature columns ``cols``."""
        if bool((self.sw <= 0).any()):
            raise ValueError("weights must have a positive sum")
        coefs, xms, yms = [], [], []
        for h in range(self.heads):
            sw = self.sw[h]
            sx, sy = self.swx[h][cols], self.swy[h]
            g = self.swxx[h][cols[:, None], cols[None, :]] - torch.outer(sx, sx) / sw
            g = 0.5 * (g + g.transpose(0, 1))
            c = self.swxy[h][cols] - torch.outer(sx, sy) / sw
            coefs.append(solve_spd(g, c, lam, dtype=solve_dtype).float())
            xms.append((sx / sw).float())
            yms.append((sy / sw).float())
        return torch.cat(coefs, dim=1), torch.stack(xms), torch.cat(yms)


def _local_cols(full: tuple[tuple[int, str], ...], sub: tuple[tuple[int, str], ...], widths: dict[str, int]) -> Tensor:
    """Column indices of the ``sub`` input blocks inside the concatenation of ``full`` input blocks."""
    starts, at = {}, 0
    for block in full:
        starts[block] = at
        at += widths[block[1]]
    return torch.cat([torch.arange(starts[b], starts[b] + widths[b[1]]) for b in sub])


def _plan_batches(sizes: Sequence[int], budget: int) -> list[list[int]]:
    """Consecutive target-layer batches whose accumulator bytes fit ``budget`` (at least one layer per batch)."""
    batches: list[list[int]] = [[]]
    used = 0
    for i, b in enumerate(sizes):
        if batches[-1] and used + b > budget:
            batches.append([])
            used = 0
        batches[-1].append(i)
        used += b
    return batches


@register_stage1
class Rwridge:
    kind: ClassVar[str] = "rwridge"
    Config: ClassVar[type] = RwridgeConfig
    requires: ClassVar[Capability] = Capability.ATTENTION_SCORES
    stats: ClassVar[Literal["moments", "captures"]] = "captures"
    target_cov: ClassVar[bool] = False

    def fit(self, cfg: RwridgeConfig, ctx: Stage1Context) -> tuple[SlotMap, Record]:
        caps = ctx.captures()
        tgt: CacheSpec = ctx.tgt_cache
        # 2. unweighted layer scores from moments over the captures
        dev = moments_device(ctx.speed, accumulator_bytes(ctx.groups, ctx.routing, tgt, target_cov=False))
        acc = MomentAccumulator(ctx.groups, ctx.routing, tgt, target_cov=False, device=dev)
        for i in caps:
            acc.add(caps.source(i), caps.target(i))
        m = acc.result(docs_sha=ctx.docs().sha, stride=cfg.docs.stride, n_docs=len(caps))
        scores, scored = layer_scores(m, ctx.routing, ctx.groups, ctx.src_cache, tgt, lam=cfg.score_lam)
        del acc, m
        # 3. tempered weights over every train sample
        masses = [caps.attention_mass(i) for i in caps]
        weights = temper_weights(torch.cat(masses, dim=-1), gamma=cfg.gamma, clip_min=cfg.clip_min,
                                 clip_max=cfg.clip_max)
        offsets = [0]
        for mass in masses:
            offsets.append(offsets[-1] + int(mass.shape[-1]))
        mass_heads = int(weights.shape[1])
        # 4. weighted per-head moments of the top-k_max inputs, target-layer batches within the memory budget
        ks = sorted(set(cfg.k_candidates))
        kmax = ks[-1]
        units = []   # (target layer, slot, full inputs)
        for slot in tgt.slots:
            if slot.heads != mass_heads:
                raise ValueError(f"rwridge: slot {slot.name} has {slot.heads} head blocks, the mass {mass_heads}")
            grp = group_for(ctx.routing[slot.name], ctx.groups)
            for t in slot.layers:
                if t not in scores:
                    raise KeyError(f"target layer {t} has no layer score (no scorable slot on it)")
                band = tuple(grp.layers[i] for i in top_k_layers(scores[t], kmax))
                units.append((t, slot, input_order(ctx.routing[slot.name], band)))
        widths = {s.name: s.width for s in ctx.src_cache.slots}
        p_of = [sum(widths[b[1]] for b in full) for _, _, full in units]
        sizes = [WeightedHeadMoments.nbytes(p, s.heads, s.head_dim) for p, (_, s, _) in zip(p_of, units, strict=True)]
        batches = _plan_batches(sizes, host_budget_bytes(dev))
        fitted: dict[int, dict[tuple[int, str], SlotLayerMap]] = {k: {} for k in ks}
        for bi, batch in enumerate(batches):
            accs = {u: WeightedHeadMoments(p_of[u], units[u][1].heads, units[u][1].head_dim, dev) for u in batch}
            for i in caps:
                src_slots, tgt_slots = caps.source(i), caps.target(i)
                w_doc = weights[:, :, offsets[i]:offsets[i + 1]].to(dev, torch.float64)
                for u in batch:
                    t, slot, full = units[u]
                    x = _features(src_slots, full, dev)
                    y = target_features(tgt_slots, slot.name, (t,), slice(None), dev)
                    accs[u].add(x, y, w_doc[t])
            for u in batch:
                t, slot, full = units[u]
                for k in ks:
                    band_k = tuple(layer for layer, _ in full[:kmax])[:k]
                    sub = input_order(ctx.routing[slot.name], band_k)
                    W, xm, ym = accs[u].solve(_local_cols(full, sub, widths).to(dev), lam=cfg.lam,
                                              solve_dtype=cfg.solve_dtype)
                    fitted[k][(t, slot.name)] = SlotLayerMap(target_layer=t, target_slot=slot.name, inputs=sub,
                                                             heads=slot.heads, W=W.cpu(), x_mean=xm.cpu(),
                                                             y_mean=ym.cpu())
            del accs
            ctx.log(f"rwridge: weighted solves batch {bi + 1}/{len(batches)} ({len(batch)} (layer, slot) units)")
        candidates = {k: build_map(ctx.src_spec.identity(), ctx.tgt_spec.identity(), tgt, list(fitted[k].values()))
                      for k in ks}
        sums = nrmse_sums({str(k): v for k, v in candidates.items()}, ctx, tag="candidates")
        chosen, decision = select_k.select(candidates, ctx)
        rec: Record = {"kind": self.kind, "scored_slots": list(scored),
                       "layer_scores": {str(t): [float(x) for x in v.tolist()] for t, v in sorted(scores.items())},
                       "weights": {"gamma": cfg.gamma, "clip_min": cfg.clip_min, "clip_max": cfg.clip_max,
                                   "min_gap": cfg.min_gap, "query_every": cfg.query_every, "sinks": cfg.sinks},
                       "nrmse": {str(k): nrmse_from_sums(sums[str(k)]) for k in candidates},
                       "k_decision": decision, "k": chosen}
        return candidates[chosen], rec


def _features(src: Slots, inputs: tuple[tuple[int, str], ...], device: torch.device) -> Tensor:
    """[N, p] float64 bf16-rounded features of the ``inputs`` blocks, concatenated in order."""
    parts = []
    for layer, slot in inputs:
        t = src[slot][layer]
        if t is None:
            raise KeyError(f"captures lack source slot {slot!r} of layer {layer}")
        parts.append(round_features(t.reshape(-1, t.shape[-1])).to(device))
    return torch.cat(parts, dim=-1).to(torch.float64)
