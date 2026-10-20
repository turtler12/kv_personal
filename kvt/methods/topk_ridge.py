"""Stage1 top-k R^2 ridge (the original ``ridge`` method): source layers ranked per target layer by single-source
same-head ridge R^2 (probe lambda ``score_lam``, read off the moments), the top-k layers' slot features (routed,
slot-major) -> ridge (``lam``, centered when ``center``) per (target layer, slot); every k of ``k_candidates`` is
fitted (no early stop), then the CANONICAL k rule (:func:`kvt.methods.select_k.select`). The held-out NRMSE of every
candidate is recorded as a diagnostic only (one shared re-prefill pass).
"""

from __future__ import annotations

from typing import ClassVar, Literal

from kvt.config.schema import TopkRidgeConfig
from kvt.maps.artifact import SlotMap
from kvt.methods import select_k
from kvt.methods.base import Record, Stage1Context, register_stage1
from kvt.methods.nrmse import nrmse_from_sums, nrmse_sums
from kvt.methods.ridge import build_map, fit_layers, layer_scores, ridge_from_moments, top_k_layers
from kvt.models.base import Capability


@register_stage1
class TopkRidge:
    kind: ClassVar[str] = "topk_ridge"
    Config: ClassVar[type] = TopkRidgeConfig
    requires: ClassVar[Capability] = Capability.NONE
    stats: ClassVar[Literal["moments", "captures"]] = "moments"
    target_cov: ClassVar[bool] = False

    def fit(self, cfg: TopkRidgeConfig, ctx: Stage1Context) -> tuple[SlotMap, Record]:
        m = ctx.moments()
        scores, scored = layer_scores(m, ctx.routing, ctx.groups, ctx.src_cache, ctx.tgt_cache, lam=cfg.score_lam)
        candidates: dict[int, SlotMap] = {}
        selected: dict[int, dict[str, list[int]]] = {}
        for k in sorted(set(cfg.k_candidates)):
            def band(t: int, k: int = k) -> tuple[int, ...]:
                if t not in scores:
                    raise KeyError(f"target layer {t} has no layer score (no scorable slot on it)")
                return top_k_layers(scores[t], k)

            layers = fit_layers(m, ctx.routing, ctx.groups, ctx.tgt_cache, band, ridge_from_moments,
                                lambda s: {"lam": cfg.lam, "center": cfg.center, "intercept": False,
                                           "solve_dtype": cfg.solve_dtype})
            candidates[k] = build_map(ctx.src_spec.identity(), ctx.tgt_spec.identity(), ctx.tgt_cache, layers)
            selected[k] = {str(t): list(band(t)) for t in sorted(scores)}
        sums = nrmse_sums({str(k): v for k, v in candidates.items()}, ctx, tag="candidates")
        chosen, decision = select_k.select(candidates, ctx)
        rec: Record = {"kind": self.kind, "scored_slots": list(scored),
                       "layer_scores": {str(t): [float(x) for x in v.tolist()] for t, v in sorted(scores.items())},
                       "selected_layers": {str(k): v for k, v in selected.items()},
                       "nrmse": {str(k): nrmse_from_sums(sums[str(k)]) for k in candidates},
                       "k_decision": decision, "k": chosen}
        return candidates[chosen], rec
