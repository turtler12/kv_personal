"""Stage1 relative-depth ridge (KVLingo stage 1): target layer t reads the ``nu`` source layers nearest
c(t) = t*(S-1)/(T-1) (ties -> lower; :func:`kvt.methods.ridge.relative_depth_band`), through the slots ``routing()``
names (slot-major inputs), solved per (target layer, slot) from the fp64 moments in ``GlobalsConfig.fit.solve_dtype``
(float32, as the old KVLingo base solves): uncentered (the paper's
no-bias map, ``center = false``) or centered. Per-slot ``intercept``: ``none``; ``fit`` (uncentered + a column of
ones, its weight stored as ``y_mean``); ``auto`` = fit both and keep the intercept only where it lowers that slot's
held-out NRMSE (strictly; ``glm5_map.py:978-989``, the GLM index slot). The held-out NRMSE of the final map is
recorded (diagnostic) whenever the doc set has select docs.
"""

from __future__ import annotations

from typing import ClassVar, Literal

from kvt.config.schema import ReldepthRidgeConfig
from kvt.maps.artifact import SlotLayerMap, SlotMap
from kvt.methods.base import Record, Stage1Context, register_stage1
from kvt.methods.nrmse import heldout_pass
from kvt.methods.ridge import Fallbacks, build_map, fit_layers, relative_depth_band, ridge_from_moments, stage1_rules
from kvt.models.base import Capability


@register_stage1
class ReldepthRidge:
    kind: ClassVar[str] = "reldepth_ridge"
    Config: ClassVar[type] = ReldepthRidgeConfig
    requires: ClassVar[Capability] = Capability.NONE
    stats: ClassVar[Literal["moments", "captures"]] = "moments"
    target_cov: ClassVar[bool] = False

    def fit(self, cfg: ReldepthRidgeConfig, ctx: Stage1Context) -> tuple[SlotMap, Record]:
        slots = ctx.tgt_cache.slot_names
        modes = {s: cfg.intercept_for(s) for s in slots}
        if cfg.center and any(v != "none" for v in modes.values()):
            raise ValueError("reldepth_ridge: intercept fit / auto applies to the uncentered map (center = false); "
                             "the centered map already carries y_mean")
        dtype = stage1_rules().fit.solve_dtype
        fallbacks = Fallbacks()
        m = ctx.moments()
        n_src = len(ctx.groups[0].layers)
        if any(len(g.layers) != n_src for g in ctx.groups):
            raise ValueError("reldepth_ridge: feature groups live on different source layer counts")
        n_tgt = ctx.tgt_cache.n_layers

        def band(t: int) -> tuple[int, ...]:
            return relative_depth_band(t, n_src, n_tgt, cfg.nu)

        def solve_with(intercept: dict[str, bool]) -> list[SlotLayerMap]:
            return fit_layers(m, ctx.routing, ctx.groups, ctx.tgt_cache, band, ridge_from_moments,
                              lambda s: {"lam": cfg.lam, "center": cfg.center, "intercept": intercept[s],
                                         "solve_dtype": dtype, "fallbacks": fallbacks})

        base = solve_with({s: modes[s] == "fit" for s in slots})
        auto = [s for s in slots if modes[s] == "auto"]
        has_select = len(ctx.docs().select) > 0
        if auto and not has_select:
            raise ValueError("reldepth_ridge: intercept 'auto' needs held-out select docs (n_select >= 1)")
        chosen = {s: modes[s] for s in slots}
        rec: dict[str, object] = {"kind": self.kind, "nu": cfg.nu, "center": cfg.center,
                                  "bands": {str(t): list(band(t)) for t in range(n_tgt)}}
        if auto:
            with_icpt = solve_with({s: modes[s] in ("fit", "auto") for s in slots})
            maps = {"no_intercept": build_map(ctx.src_spec.identity(), ctx.tgt_spec.identity(), ctx.tgt_cache, base),
                    "intercept": build_map(ctx.src_spec.identity(), ctx.tgt_spec.identity(), ctx.tgt_cache,
                                           with_icpt)}
            got = heldout_pass(maps, ctx, tag="intercept-auto", nll=False)
            per = {k: h.nrmse() for k, h in got.items()}
            keep = {s for s in auto if per["intercept"][s] < per["no_intercept"][s]}
            final = got["no_intercept"]
            final.sums = {s: got["intercept" if s in keep else "no_intercept"].sums[s] for s in final.sums}
            for s in auto:
                chosen[s] = "fit" if s in keep else "none"
            layers = [b if b.target_slot not in keep else w for b, w in zip(base, with_icpt, strict=True)]
            rec["nrmse"] = final.nrmse()
            rec["nrmse_auto"] = {s: {"none": per["no_intercept"][s], "fit": per["intercept"][s]} for s in auto}
            out = build_map(ctx.src_spec.identity(), ctx.tgt_spec.identity(), ctx.tgt_cache, layers)
        else:
            out = build_map(ctx.src_spec.identity(), ctx.tgt_spec.identity(), ctx.tgt_cache, base)
            if has_select:
                rec["nrmse"] = heldout_pass({"base": out}, ctx, tag="base", nll=False)["base"].nrmse()
        rec["intercept"] = chosen
        rec["intercept_rule"] = "auto: keep the intercept iff it lowers the slot's held-out NRMSE"
        rec["solve_fallbacks"] = dict(fallbacks)
        ctx.log(f"reldepth_ridge nu={cfg.nu}: intercept {chosen}; held-out NRMSE {rec.get('nrmse')}")
        return out, rec
