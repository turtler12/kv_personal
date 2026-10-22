"""Stage1 relative-depth ridge (KVLingo stage 1): target layer t reads the ``nu`` source layers nearest
c(t) = t*(S-1)/(T-1) (ties -> lower; :func:`kvt.methods.ridge.relative_depth_band`), through the slots ``routing()``
names (slot-major inputs), solved per (target layer, slot) from the fp64 moments in ``GlobalsConfig.fit.solve_dtype``
(float32, as the old KVLingo base solves): uncentered (the paper's
no-bias map, ``center = false``) or centered. Per-slot ``intercept``: ``none``; ``fit`` (uncentered + a column of
ones, its weight stored as ``y_mean``); ``auto`` = fit both and keep the intercept only where it lowers that slot's
held-out NRMSE (strictly; ``glm5_map.py:978-989``, the GLM index slot). The held-out NRMSE of the final map is
recorded (diagnostic) whenever the doc set has select docs.

Solved maps go to host memory as they are solved (:class:`_Spill`), so no solve holds an earlier one on the device.

:func:`sweep` fits several ``nu`` from the same moments and scores them with the boundary NLL of
:mod:`kvt.methods.select_k` (the stage-1 held-out loss) in as few held-out passes as the device holds the candidate
maps for (:func:`_map_room`; one pass when they all fit, as on an H200 at 32k); each nu's map and record equal a
single-nu :meth:`ReldepthRidge.fit` (``kvt fit --stage1-only``). A later pass reads the select docs' slots from the
slot cache that the first one wrote (:mod:`kvt.stats.slot_cache`) instead of prefilling them again.
"""

from __future__ import annotations

import functools
import itertools
import time
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, replace
from typing import ClassVar, Literal

import torch
from torch import Tensor

from kvt.config.schema import ReldepthRidgeConfig
from kvt.maps.artifact import SlotLayerMap, SlotMap
from kvt.methods.base import Record, Stage1Context, register_stage1
from kvt.methods.nrmse import Heldout, heldout_pass
from kvt.methods.ridge import Fallbacks, build_map, fit_layers, relative_depth_band, ridge_from_moments, stage1_rules
from kvt.models.base import Capability
from kvt.stats.capture import CAPTURE_SHARE, available_bytes


@dataclass(frozen=True)
class Solved:
    """One nu's solves without (``base``) and with (``with_icpt``) every ``auto`` intercept, the choices a held-out
    pass scores (``keeps``: sets of ``auto`` slots that keep their intercept), the band record and the solve seconds."""

    cfg: ReldepthRidgeConfig
    auto: tuple[str, ...]
    base: list[SlotLayerMap]
    with_icpt: list[SlotLayerMap]
    keeps: tuple[frozenset[str], ...]
    rec: dict[str, object]
    seconds: float

    def map(self, ctx: Stage1Context, keep: frozenset[str]) -> SlotMap:
        """The map whose ``auto`` slots in ``keep`` carry their intercept."""
        return build_map(ctx.src_spec.identity(), ctx.tgt_spec.identity(), ctx.tgt_cache,
                         [w if b.target_slot in keep else b for b, w in zip(self.base, self.with_icpt, strict=True)])

    def maps(self, ctx: Stage1Context) -> dict[str, SlotMap]:
        return {_name(self, k): self.map(ctx, k) for k in self.keeps}


@functools.cache
def _spiller() -> ThreadPoolExecutor:
    """The one thread that copies solved map tensors to the host."""
    return ThreadPoolExecutor(max_workers=1, thread_name_prefix="kvt-map-spill")


class _Spill:
    """Host copies of solved tensors: ``spill(t)`` returns a host tensor that a worker thread fills through a side
    stream of ``t``'s GPU after the work queued so far, so the solve never waits for a copy (pageable buffers: pinning
    on another thread stalls the solving thread's CUDA calls, 1.4x on the pod). :meth:`join` waits for every copy and
    drops the device tensors. Host tensors pass through."""

    def __init__(self) -> None:
        self.pending: list[Future[None]] = []

    def __call__(self, t: Tensor | None) -> Tensor | None:
        if t is None or not t.is_cuda:
            return t
        h = torch.empty(t.shape, dtype=t.dtype)
        ready = torch.cuda.current_stream(t.device).record_event()

        def copy() -> None:
            h.zero_()                       # fault the pages in first: a copy into touched memory runs at full speed
            side = _side(t.device)
            side.wait_event(ready)
            with torch.cuda.stream(side):
                h.copy_(t)                  # pageable: returns once copied, then ``t`` is dropped

        self.pending.append(_spiller().submit(copy))
        return h

    def join(self) -> None:
        while self.pending:
            self.pending.pop(0).result()


@functools.cache
def _side(device: torch.device) -> torch.cuda.Stream:
    return torch.cuda.Stream(device=device)


def _solve(cfg: ReldepthRidgeConfig, ctx: Stage1Context, *, every_choice: bool) -> Solved:
    """The maps the intercept rule chooses between: without and with every ``auto`` intercept, plus (``every_choice``,
    for a pass that scores the chosen map's NLL) each mixed choice when several slots are ``auto``."""
    t0 = time.perf_counter()
    slots = ctx.tgt_cache.slot_names
    modes = {s: cfg.intercept_for(s) for s in slots}
    if cfg.center and any(v != "none" for v in modes.values()):
        raise ValueError("reldepth_ridge: intercept fit / auto applies to the uncentered map (center = false); "
                         "the centered map already carries y_mean")
    dtype = stage1_rules().fit.solve_dtype
    fallbacks = Fallbacks()
    spill = _Spill()
    m = ctx.moments()
    n_src = len(ctx.groups[0].layers)
    if any(len(g.layers) != n_src for g in ctx.groups):
        raise ValueError("reldepth_ridge: feature groups live on different source layer counts")
    n_tgt = ctx.tgt_cache.n_layers

    def band(t: int) -> tuple[int, ...]:
        return relative_depth_band(t, n_src, n_tgt, cfg.nu)

    def solve_with(intercept: dict[str, bool]) -> list[SlotLayerMap]:
        return fit_layers(m, ctx.routing, ctx.groups, ctx.tgt_cache, band,
                          lambda *a, **k: tuple(spill(t) for t in ridge_from_moments(*a, **k)),
                          lambda s: {"lam": cfg.lam, "center": cfg.center, "intercept": intercept[s],
                                     "solve_dtype": dtype, "fallbacks": fallbacks})

    auto = tuple(s for s in slots if modes[s] == "auto")
    if auto and not ctx.docs().select:
        raise ValueError("reldepth_ridge: intercept 'auto' needs held-out select docs (n_select >= 1)")
    base = solve_with({s: modes[s] == "fit" for s in slots})
    with_icpt = solve_with({s: modes[s] in ("fit", "auto") for s in slots}) if auto else base
    with_icpt = [w if w.target_slot in auto else b for b, w in zip(base, with_icpt, strict=True)]   # only auto differs
    keeps = ([frozenset(c) for r in range(len(auto) + 1) for c in itertools.combinations(auto, r)] if every_choice
             else list(dict.fromkeys([frozenset(), frozenset(auto)])))
    spill.join()
    rec: dict[str, object] = {"kind": ReldepthRidge.kind, "nu": cfg.nu, "center": cfg.center,
                              "bands": {str(t): list(band(t)) for t in range(n_tgt)},
                              "solve_fallbacks": dict(fallbacks)}
    return Solved(cfg=cfg, auto=auto, base=base, with_icpt=with_icpt, keeps=tuple(keeps), rec=rec,
                  seconds=time.perf_counter() - t0)


def _name(s: Solved, keep: frozenset[str]) -> str:
    """The map's name in the held-out pass (and its checkpoint)."""
    return f"nu{s.cfg.nu}:" + ("+".join(sorted(keep)) or "none")


def _choose(s: Solved, got: dict[str, Heldout], ctx: Stage1Context) -> tuple[SlotMap, Record, Heldout | None]:
    """The intercept rule on the pass results ``got`` (empty without select docs): the final map, its record and its
    held-out result (per-slot sums from the variant each slot keeps; NLLs when the pass scored that map)."""
    slots = ctx.tgt_cache.slot_names
    rec = dict(s.rec)
    chosen = {sl: s.cfg.intercept_for(sl) for sl in slots}
    if not s.auto:
        final = got.get(_name(s, frozenset()))
        keep: frozenset[str] = frozenset()
    else:
        none, fit = got[_name(s, frozenset())], got[_name(s, frozenset(s.auto))]
        per = {"none": none.nrmse(), "fit": fit.nrmse()}
        keep = frozenset(sl for sl in s.auto if per["fit"][sl] < per["none"][sl])
        mixed = got.get(_name(s, keep))
        final = Heldout(sums={sl: (fit if sl in keep else none).sums[sl] for sl in none.sums},
                        nlls=[] if mixed is None else mixed.nlls, invalid=None if mixed is None else mixed.invalid,
                        digest="" if mixed is None else mixed.digest)
        for sl in s.auto:
            chosen[sl] = "fit" if sl in keep else "none"
        rec["nrmse_auto"] = {sl: {"none": per["none"][sl], "fit": per["fit"][sl]} for sl in s.auto}
    if final is not None:
        rec["nrmse"] = final.nrmse()
    rec["intercept"] = chosen
    rec["intercept_rule"] = "auto: keep the intercept iff it lowers the slot's held-out NRMSE"
    ctx.log(f"reldepth_ridge nu={s.cfg.nu}: intercept {chosen}; held-out NRMSE {rec.get('nrmse')}")
    return s.map(ctx, keep), rec, final


@register_stage1
class ReldepthRidge:
    kind: ClassVar[str] = "reldepth_ridge"
    Config: ClassVar[type] = ReldepthRidgeConfig
    requires: ClassVar[Capability] = Capability.NONE
    stats: ClassVar[Literal["moments", "captures"]] = "moments"
    target_cov: ClassVar[bool] = False

    def fit(self, cfg: ReldepthRidgeConfig, ctx: Stage1Context) -> tuple[SlotMap, Record]:
        s = _solve(cfg, ctx, every_choice=False)
        got = heldout_pass(s.maps(ctx), ctx, tag="base", nll=False) if ctx.docs().select else {}
        out, rec, _ = _choose(s, got, ctx)
        return out, rec


@dataclass(frozen=True)
class NuResult:
    """One nu of :func:`sweep`: the map and record a single-nu fit gives, the solve seconds, and the held-out result
    of the final map (pooled NRMSE, per-doc boundary NLLs, invalid reason)."""

    nu: int
    map: SlotMap
    rec: Record
    solve_s: float
    heldout: Heldout


def sweep(cfg: ReldepthRidgeConfig, nus: tuple[int, ...], ctx: Stage1Context,
          release: Callable[[], None] = lambda: None) -> list[NuResult]:
    """Fit ``cfg`` at every ``nu`` of ``nus`` (each field of ``cfg`` but ``nu`` as given) from one set of moments, call
    ``release()`` (the caller drops the moments), then score every candidate map with the boundary NLL in held-out
    passes over groups of maps that fit :func:`_map_room` (module doc)."""
    if not ctx.docs().select:
        raise ValueError("a nu sweep scores held-out select docs (n_select >= 1)")
    if len(set(nus)) != len(nus) or not nus:
        raise ValueError(f"nu list must be non-empty and without repeats, got {nus}")
    solved = [_solve(replace(cfg, nu=nu), ctx, every_choice=True) for nu in nus]
    release()
    groups = _groups({k: m for s in solved for k, m in s.maps(ctx).items()}, _map_room(ctx))
    if len(groups) > 1:
        ctx.log(f"nu sweep: {sum(map(len, groups))} candidate maps in {len(groups)} held-out passes (device room)")
    got: dict[str, Heldout] = {}
    for i, group in enumerate(groups):
        got.update(heldout_pass(group, ctx, tag=f"nu-sweep-{i}", nll=True))
    out = []
    for s in solved:
        m, rec, final = _choose(s, got, ctx)
        assert final is not None
        out.append(NuResult(nu=s.cfg.nu, map=m, rec=rec, solve_s=s.seconds, heldout=final))
    return out


def _map_room(ctx: Stage1Context) -> int:
    """Bytes of candidate maps one held-out pass of :func:`sweep` may put on the source's device: its available memory
    less what the pass needs to score the longest select doc in one piece, scaled as
    :func:`kvt.stats.capture.capture_chunk` sizes a capture (``CAPTURE_SHARE``): both models' KV caches, the
    receiver's slots at the select stride, the source's at stride 1 and the mapped receiver cache (the boundary NLL),
    and the larger forward's activations. Sizing only: grouping never changes a map's result. Tensor parallel: the
    minimum over ranks (each group is a held-out pass every rank runs)."""
    from kvt.dist import tp

    src, tgt = ctx.models()
    L = max(len(d.ids) for d in ctx.docs().select)
    stride = stage1_rules().docs.select_stride
    (kv_s, act_s), (kv_t, act_t) = src.capture_bytes(), tgt.capture_bytes()
    need = 2 * kv_s * L + kv_t * (2 * L + -(-L // stride)) + max(act_s, act_t) * L
    room = int(available_bytes(torch.device(src.input_device)) - need / CAPTURE_SHARE)
    return tp.agree_min(room) if tp.active else room


def _groups(maps: dict[str, SlotMap], room: int) -> list[dict[str, SlotMap]]:
    """``maps`` in order, cut into consecutive groups of at most ``room`` tensor bytes (a larger map alone)."""
    out: list[dict[str, SlotMap]] = []
    size = 0
    for k, m in maps.items():
        b = sum(t.numel() * t.element_size() for lm in m.layers for t in lm.tensors().values())
        if out and size + b <= room:
            out[-1][k] = m
            size += b
        else:
            out.append({k: m})
            size = b
    return out
