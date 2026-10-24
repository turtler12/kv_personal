"""Stage1 relative-depth ridge (KVLingo stage 1): target layer t reads the ``nu`` source layers nearest
c(t) = t*(S-1)/(T-1) (ties -> lower; :func:`kvt.methods.ridge.relative_depth_band`; hybrid layer types:
:func:`reldepth_bands`), through the slots ``routing()``
names (slot-major inputs), solved per (target layer, slot) from the fp64 moments in ``GlobalsConfig.fit.solve_dtype``
(float32, as the old KVLingo base solves): uncentered (the paper's
no-bias map, ``center = false``) or centered. Per-slot ``intercept``: ``none``; ``fit`` (uncentered + a column of
ones, its weight stored as ``y_mean``); ``auto`` = fit both and keep the intercept only where it lowers that slot's
held-out NRMSE (strictly; ``glm5_map.py:978-989``, the GLM index slot). The held-out NRMSE of the final map is
recorded (diagnostic) whenever the doc set has select docs. ``token_features`` (``kvt.maps.tokfeat``): every design
ends with the groups' shared token-identity block (``kvt.methods.ridge.fit_layers``), the same for every nu.
``band = "type_abs_depth"`` (:func:`type_abs_depth_bands`): per receiver attention type, the nu same-type source
layers nearest the absolute depth (Gemma-4 sources: own K/V or the KV-shared layers' h, mixed widths in one design).

``k_gain = "variance"`` (:func:`k_gains`): each solved ``k`` map's output columns are scaled per kv head by
``g = sqrt(Syy / (Syy - SSE))`` (clipped to [1, 4]) right after its solve, from the moments the solve already holds;
the gains go to the record (``k_gain``) and the log. ``"none"`` never enters that code (the old solve, bitwise).

Solved maps go to host memory as they are solved (:class:`_Spill`), so no solve holds an earlier one on the device.

:func:`sweep` fits several ``nu`` from the same moments and scores them with the boundary NLL of
:mod:`kvt.methods.select_k` (the stage-1 held-out loss) in as few held-out passes as the device holds the candidate
maps for (:func:`_map_room`; one pass when they all fit, as on an H200 at 32k); each nu's map and record equal a
single-nu :meth:`ReldepthRidge.fit` (``kvt fit --stage1-only``). A later pass reads the select docs' slots from the
slot cache that the first one wrote (:mod:`kvt.stats.slot_cache`) instead of prefilling them again. Each nu's solved
maps go to disk as soon as they are solved (:func:`_park`) and are read back per held-out pass (and for the caller),
so the host never holds every nu's maps beside the moments (E4B -> 31B nu 2..24 at TP 2: +36 GB per rank, a rank
OOM-killed, 2026-10-24).

**Reuse across runs.** Each nu has a resume unit (``units(nu)``: ``kvt.fit.nu_sweep`` passes that nu's stage-1 resume
unit, owned by ``kvt.fit.stage1_key`` of the recipe with that nu = (stats key, recipe minus nu, nu); default
``ctx.ckpt.root / PARK_DIR / nu<N>``). As soon as a nu is solved its candidate maps are parked in the unit
(``<unit>/candidates/``) and checkpoint ``nu-solve`` names them (record, solve seconds, in-sample sums, as
``float.hex``); once all of a nu's candidates are scored, checkpoint ``nu-scores`` keeps their held-out results. A
later sweep (any nu list) or a single-nu :meth:`ReldepthRidge.fit` of the same recipe restores the solve (and the
sweep the scores) instead of recomputing them: adding a nu to a finished sweep is one solve + one scoring, a killed
sweep keeps every nu it finished. Restored maps and results are bitwise the fresh ones (fp32 maps, ``float.hex``
sums in their order).
"""

from __future__ import annotations

import functools
import itertools
import json
import math
import time
import uuid
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from typing import ClassVar, Literal

import torch
from torch import Tensor

from kvt.config.keys import h16, plain
from kvt.config.schema import ReldepthRidgeConfig
from kvt.maps import tokfeat
from kvt.maps.artifact import SlotLayerMap, SlotMap
from kvt.methods.base import Record, Stage1Context, register_stage1
from kvt.methods.nrmse import Heldout, heldout_pass
from kvt.methods.ridge import (
    Fallbacks,
    build_map,
    fit_layers,
    group_for,
    insample_sse,
    insample_sse_columns,
    relative_depth_band,
    ridge_from_moments,
    stage1_rules,
)
from kvt.models.base import CacheSpec, Capability, Routing
from kvt.stats.base import FeatureGroup, GroupMoments
from kvt.stats.capture import CAPTURE_SHARE, available_bytes
from kvt.store.checkpoint import Checkpoint, hexf, unhexf

Bands = dict[str, dict[int, tuple[int, ...]]]
"""target slot -> target layer -> band: source layer POSITIONS inside the slot's feature group, nearest first."""


def per_block(layers: tuple[int, ...], n_layers: int) -> int:
    """Layers of ``layers`` in one block of the model's layer-type pattern: the shortest period p of the membership
    of ``range(n_layers)`` in ``layers`` (the layer types the adapter's slots were laid out from, e.g. Qwen3.5's
    (L, L, L, F): DeltaNet 3, attention 1), counted over the first p layers."""
    member = [i in set(layers) for i in range(n_layers)]
    p = next(p for p in range(1, n_layers + 1) if all(member[i] == member[i + p] for i in range(n_layers - p)))
    return sum(member[:p])


def reldepth_bands(src: CacheSpec, tgt: CacheSpec, routing: Routing, groups: tuple[FeatureGroup, ...],
                   nu: int) -> Bands:
    """The band of every (target slot, target layer):

    * the slot's source group holds EVERY source layer (every pure-attention pair; GLM's index slot, which lives on a
      subset of the target layers but reads rope_k + latent of all of them), or every layer of a PREFIX 0 .. S - 1 of
      them (a source whose deeper layers own no K/V: Gemma-4-E2B's KV-shared layers, ``kvt.models.gemma4`` kind
      ``gemma4_kv``): the ``nu`` source layers nearest c = t*(S-1)/(T-1) with t the global target layer, S the
      group's layer count and T the target layer count;
    * the group holds a proper subset of the source layers (one layer type of a hybrid: Qwen3.5 DeltaNet or
      attention): the target slot must live on a proper subset of the target layers too; its p-th layer reads the
      ``nu * per_block`` group layers nearest c = p*(S-1)/(T-1), S / T = the group's / the slot's layer counts and
      ``per_block`` = :func:`per_block` of that layer type (equal on both sides): ``nu`` counts BLOCKS.
    """
    out: Bands = {}
    for slot in tgt.mapped_slots:
        grp = group_for(routing[slot.name], groups)
        s = len(grp.layers)
        if len(grp.layers) == src.n_layers or grp.layers == tuple(range(s)):
            out[slot.name] = {t: relative_depth_band(t, s, tgt.n_layers, nu) for t in slot.layers}
            continue
        if len(slot.layers) == tgt.n_layers:
            raise ValueError(f"reldepth_ridge: target slot {slot.name!r} lives on every target layer but its source "
                             f"group {grp.name} on {s} of {src.n_layers}: no band rule")
        per = per_block(grp.layers, src.n_layers)
        if per_block(slot.layers, tgt.n_layers) != per:
            raise ValueError(f"reldepth_ridge: {slot.name!r} has {per_block(slot.layers, tgt.n_layers)} layers per "
                             f"target block, its source group {grp.name} {per} per source block")
        if nu * per > s:
            raise ValueError(f"reldepth_ridge: nu = {nu} blocks x {per} layers > the {s} source layers of {grp.name}")
        out[slot.name] = {t: relative_depth_band(p, s, len(slot.layers), nu * per) for p, t in enumerate(slot.layers)}
    return out


def abs_depth_band(layers: tuple[int, ...], n_source: int, target_layer: int, n_target: int, nu: int
                   ) -> tuple[int, ...]:
    """Positions in ``layers`` (source layer ids) of the ``min(nu, len(layers))`` layers nearest the target layer's
    ABSOLUTE depth, nearest first, ties -> lower layer: source s at s / (n_source - 1), target t at t / (n_target - 1),
    compared exactly as ``|s (n_target - 1) - t (n_source - 1)|`` (one model of one layer: depth 0)."""
    if nu < 1:
        raise ValueError(f"nu must be >= 1, got {nu}")
    def dist(i: int) -> tuple[int, int]:
        return abs(layers[i] * (n_target - 1) - target_layer * (n_source - 1)), layers[i]
    return tuple(sorted(range(len(layers)), key=dist)[:min(nu, len(layers))])


def type_abs_depth_bands(src: CacheSpec, tgt: CacheSpec, routing: Routing, groups: tuple[FeatureGroup, ...],
                         nu: int) -> Bands:
    """``ReldepthRidgeConfig.band = "type_abs_depth"``: every (target slot, target layer) reads the ``nu`` layers of
    its source group nearest its absolute depth (:func:`abs_depth_band`, capped at the group's layer count). The type
    matching is the routing's: a Gemma-4 type-band source (``kvt.models.gemma4.type_band_routes``) routes each
    receiver slot to the group of its own attention type (own K/V + h of the type's KV-shared layers), whose
    ``layers`` are every source layer of that type. A group of every source layer (a single-type source without KV
    sharing): the relative-depth band, capped."""
    return {slot.name: {t: abs_depth_band(group_for(routing[slot.name], groups).layers, src.n_layers, t,
                                          tgt.n_layers, nu) for t in slot.layers}
            for slot in tgt.mapped_slots}


@dataclass(frozen=True)
class Solved:
    """One nu's solves without (``base``) and with (``with_icpt``) every ``auto`` intercept, the choices a held-out
    pass scores (``keeps``: sets of ``auto`` slots that keep their intercept), the band record, the solve seconds
    (without the in-sample check) and ``train``: (intercept, slot, target layer) -> in-sample (SSE, sum y^2)."""

    cfg: ReldepthRidgeConfig
    auto: tuple[str, ...]
    base: list[SlotLayerMap]
    with_icpt: list[SlotLayerMap]
    keeps: tuple[frozenset[str], ...]
    rec: dict[str, object]
    seconds: float
    train: dict[tuple[bool, str, int], tuple[float, float]]
    parked: Path | None = None      # :func:`_park`: ``base`` / ``with_icpt`` are on disk there (the lists empty)

    def layers(self) -> tuple[list[SlotLayerMap], list[SlotLayerMap]]:
        """(``base``, ``with_icpt``): held, or read back from :attr:`parked` (bitwise: fp32 maps)."""
        if self.parked is None:
            return self.base, self.with_icpt
        base = list(SlotMap.load(self.parked / PARK_BASE).layers)
        if not self.auto:
            return base, base
        icpt = {(m.target_layer, m.target_slot): m for m in SlotMap.load(self.parked / PARK_ICPT).layers}
        return base, [icpt.get((b.target_layer, b.target_slot), b) for b in base]

    def map(self, ctx: Stage1Context, keep: frozenset[str],
            layers: tuple[list[SlotLayerMap], list[SlotLayerMap]] | None = None) -> SlotMap:
        """The map whose ``auto`` slots in ``keep`` carry their intercept."""
        base, with_icpt = layers or self.layers()
        return build_map(ctx.src_spec.identity(), ctx.tgt_spec.identity(), ctx.tgt_cache,
                         [w if b.target_slot in keep else b for b, w in zip(base, with_icpt, strict=True)])

    def maps(self, ctx: Stage1Context) -> dict[str, SlotMap]:
        layers = self.layers()
        return {_name(self, k): self.map(ctx, k, layers) for k in self.keeps}


PARK_DIR, PARK_BASE, PARK_ICPT = "candidates", "base.safetensors", "icpt.safetensors"
SOLVE, SCORES = "nu-solve", "nu-scores"     # checkpoint names in a nu's unit (module doc)


def nu_unit(ctx: Stage1Context, cfg: ReldepthRidgeConfig) -> Checkpoint:
    """The default unit of ``cfg``'s nu in :func:`sweep`: ``ctx.ckpt.root / PARK_DIR / nu<N>``, its fields the
    context checkpoint's, the recipe and the docs (``kvt.fit.nu_sweep`` passes the stage-1 resume units instead)."""
    from kvt.train.parallel import for_rank

    return for_rank(Checkpoint(f"nu{cfg.nu}", {"ckpt": ctx.ckpt.fields, "cfg": plain(cfg), "docs": ctx.docs().sha},
                               root=Path(ctx.ckpt.root) / PARK_DIR / f"nu{cfg.nu}"))


def _norm(x: object) -> object:
    return json.loads(json.dumps(plain(x), sort_keys=True))


def _keep_solve(s: Solved, unit: Checkpoint, sizes: dict[str, int]) -> str:
    """Name the parked solve ``s`` in ``unit`` (checkpoint ``SOLVE``, after its files are on disk); its id."""
    sid = uuid.uuid4().hex
    unit.save(SOLVE, {}, {"cfg": plain(s.cfg), "id": sid, "auto": list(s.auto), "keeps": [sorted(k) for k in s.keeps],
                          "rec": s.rec, "seconds": hexf(s.seconds), "sizes": list(sizes.items()),
                          "train": [[i, sl, t, hexf(a), hexf(b)] for (i, sl, t), (a, b) in s.train.items()]})
    return sid


def _restore_solve(cfg: ReldepthRidgeConfig, unit: Checkpoint) -> tuple[Solved, dict[str, int], str] | None:
    """The solve of ``cfg`` parked in ``unit`` (:func:`_keep_solve`), its candidates' sizes and its id, or None."""
    got = unit.load(SOLVE)
    root = Path(unit.root) / PARK_DIR
    if got is None or got[1].get("cfg") != _norm(cfg):
        return None
    st = got[1]
    if not all((root / f).is_file() for f in (PARK_BASE, *([PARK_ICPT] if st["auto"] else []))):
        return None
    s = Solved(cfg=cfg, auto=tuple(st["auto"]), base=[], with_icpt=[],  # type: ignore[arg-type]
               keeps=tuple(frozenset(k) for k in st["keeps"]), rec=st["rec"],  # type: ignore[union-attr, arg-type]
               seconds=unhexf(st["seconds"]),  # type: ignore[arg-type]
               train={(bool(i), sl, int(t)): (unhexf(a), unhexf(b))
                      for i, sl, t, a, b in st["train"]},  # type: ignore[union-attr]
               parked=root)
    return s, dict(st["sizes"]), str(st["id"])  # type: ignore[call-overload]


def _keep_scores(unit: Checkpoint, sid: str, got: dict[str, Heldout]) -> None:
    """Keep the held-out results of the candidates of solve ``sid`` in ``unit`` (checkpoint ``SCORES``)."""
    unit.save(SCORES, {}, {"solve": sid, "maps": [
        [k, [[s, hexf(a), hexf(b)] for s, (a, b) in h.sums.items()], [hexf(x) for x in h.nlls], h.invalid, h.digest]
        for k, h in got.items()]})


def _restore_scores(unit: Checkpoint, sid: str) -> dict[str, Heldout]:
    got = unit.load(SCORES)
    if got is None or got[1].get("solve") != sid:
        return {}
    return {k: Heldout({s: [unhexf(a), unhexf(b)] for s, a, b in sums}, [unhexf(x) for x in nlls], invalid, digest)
            for k, sums, nlls, invalid, digest in got[1]["maps"]}  # type: ignore[union-attr]


def _park(s: Solved, ctx: Stage1Context, root: Path) -> Solved:
    """``s`` with its solved layers written under ``root`` and dropped from memory (:attr:`Solved.parked`): the
    ``base`` layers, and the ``auto`` slots' ``with_icpt`` layers. Tensor parallel: rank 0's are written and every rank
    reads them back (one copy on disk; the maps rank 0 solved, as ``kvt.fit.fit`` keeps rank 0's stage 1)."""
    from kvt.dist import tp

    if tp.is_main:
        root.mkdir(parents=True, exist_ok=True)
        ids = (ctx.src_spec.identity(), ctx.tgt_spec.identity(), ctx.tgt_cache)
        build_map(*ids, s.base).save(root / PARK_BASE)
        if s.auto:
            build_map(*ids, [w for w in s.with_icpt if w.target_slot in s.auto]).save(root / PARK_ICPT)
    if tp.active:
        tp.agree_min(0)       # rank 0's files are on disk before any rank reads them
    return replace(s, base=[], with_icpt=[], parked=root)


K_GAIN_SLOT = "k"
K_GAIN_CLIP = (1.0, 4.0)


def k_gains(sse: Tensor, syy: Tensor, heads: int) -> Tensor:
    """[heads] float64 variance-calibration gains of one (target layer, ``k``) map from its per-column in-sample SSE
    and sum of y^2 (:func:`kvt.methods.ridge.insample_sse_columns`): per head (contiguous column blocks)
    ``g = sqrt(Syy_h / (Syy_h - SSE_h))``, clipped to :data:`K_GAIN_CLIP` (``Syy_h - SSE_h <= 0``: the upper clip)."""
    yy = syy.to(torch.float64).reshape(heads, -1).sum(1)
    fit = yy - sse.to(torch.float64).reshape(heads, -1).sum(1)
    g = torch.where(fit > 0, torch.sqrt(yy / fit.clamp_min(1e-300)), torch.full_like(yy, K_GAIN_CLIP[1]))
    return g.clamp(*K_GAIN_CLIP)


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
    slots = tuple(s.name for s in ctx.tgt_cache.mapped_slots)
    modes = {s: cfg.intercept_for(s) for s in slots}
    if cfg.center and any(v != "none" for v in modes.values()):
        raise ValueError("reldepth_ridge: intercept fit / auto applies to the uncentered map (center = false); "
                         "the centered map already carries y_mean")
    dtype = stage1_rules().fit.solve_dtype
    fallbacks = Fallbacks()
    spill = _Spill()
    m = ctx.moments()
    tgt = ctx.tgt_cache
    band_rule = type_abs_depth_bands if cfg.band == "type_abs_depth" else reldepth_bands
    bands = band_rule(ctx.src_cache, tgt, ctx.routing, ctx.groups, cfg.nu)
    want = () if cfg.token_features == "none" else (tokfeat.KINDS[cfg.token_features],)
    if any(g.shared != want for g in ctx.groups):
        raise ValueError(f"reldepth_ridge: token_features {cfg.token_features!r} but the feature groups' shared "
                         f"blocks are {[g.shared for g in ctx.groups]} (kvt.fit.fit_inputs adds them)")

    train: dict[tuple[bool, str, int], tuple[float, float]] = {}
    gains: dict[tuple[bool, int], list[float]] = {}
    t_in = [0.0]
    if cfg.k_gain != "none" and K_GAIN_SLOT not in slots:
        raise ValueError(f"reldepth_ridge: k_gain {cfg.k_gain!r} needs a {K_GAIN_SLOT!r} target slot, got {slots}")

    def to_host(gm: GroupMoments, x_index: Tensor, slot: str, pos: int, **kw: object) -> tuple[Tensor | None, ...]:
        # each layer's solution leaves the moments' device as it is solved (_Spill): the moments and a sweep's maps
        # never share it (Qwen3.5 nu 1..6: 85 GiB of moments + 94 GiB of maps); its in-sample SSE is read off the
        # moments first
        got = ridge_from_moments(gm, x_index, slot, pos, **kw)  # type: ignore[arg-type]
        if cfg.k_gain == "variance" and slot == K_GAIN_SLOT:
            W, xm, ym = got
            heads = tgt.slot(slot).heads
            g = k_gains(*insample_sse_columns(gm, x_index, slot, pos, W=W, y_mean=ym), heads)
            gains[(bool(kw["intercept"]), tgt.slot(slot).layers[pos])] = g.tolist()
            cols = g.to(W.device, torch.float32).repeat_interleave(W.shape[1] // heads)
            got = (W * cols, xm, None if ym is None else ym * cols)
        t1 = time.perf_counter()
        train[(bool(kw["intercept"]), slot, tgt.slot(slot).layers[pos])] = insample_sse(
            gm, x_index, slot, pos, W=got[0], x_mean=got[1], y_mean=got[2])
        t_in[0] += time.perf_counter() - t1
        return tuple(spill(t) for t in got)   # host copies off the solving stream (_Spill)

    def solve_with(intercept: dict[str, bool]) -> list[SlotLayerMap]:
        return [lm for slot in tgt.mapped_slots
                for lm in fit_layers(m, ctx.routing, ctx.groups, CacheSpec(tgt.n_layers, (slot,)),
                                     bands[slot.name].__getitem__, to_host,
                                     lambda s: {"lam": cfg.lam, "center": cfg.center, "intercept": intercept[s],
                                                "solve_dtype": dtype, "fallbacks": fallbacks})]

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
                              "bands": band_record(bands, ctx.routing, ctx.groups, tgt),
                              "solve_fallbacks": dict(fallbacks)}   # no timings: a sweep's record == a single fit's
    if cfg.k_gain != "none":
        rec["k_gain"] = {"rule": cfg.k_gain, "slot": K_GAIN_SLOT, "clip": list(K_GAIN_CLIP),
                         "gains": {f"{t}{'+icpt' if icpt else ''}": g for (icpt, t), g in sorted(gains.items())}}
        flat = sorted(x for (icpt, _), g in gains.items() if not icpt for x in g)
        if flat:
            ctx.log(f"reldepth_ridge nu={cfg.nu}: k_gain {cfg.k_gain} over {len(flat)} (layer, head): min "
                    f"{flat[0]:.3f} median {flat[len(flat) // 2]:.3f} max {flat[-1]:.3f}; at the upper clip "
                    f"{sum(x >= K_GAIN_CLIP[1] for x in flat)}")
    if cfg.token_features != "none":   # the shared token-identity block every design ends with (kvt.maps.tokfeat)
        rec["token_features"] = cfg.token_features
    if cfg.band != "relative":
        rec["band"] = cfg.band
    return Solved(cfg=cfg, auto=auto, base=base, with_icpt=with_icpt, keeps=tuple(keeps), rec=rec,
                  seconds=time.perf_counter() - t0 - t_in[0], train=train)


def band_record(bands: Bands, routing: Routing, groups: tuple[FeatureGroup, ...], tgt: CacheSpec
                ) -> dict[str, list[int]]:
    """target layer (str) -> its band as SOURCE LAYER IDS (= positions when the group holds every source layer, the
    old record), one per target layer: the slots of one layer must share it."""
    out: dict[str, list[int]] = {}
    for slot in tgt.mapped_slots:
        grp = group_for(routing[slot.name], groups)
        for t, band in bands[slot.name].items():
            ids = [grp.layers[i] for i in band]
            if out.setdefault(str(t), ids) != ids:
                raise ValueError(f"reldepth_ridge: slots of target layer {t} read different bands")
    return {str(t): out[str(t)] for t in range(tgt.n_layers) if str(t) in out}


def _train_nrmse(s: Solved, chosen: dict[str, str]) -> dict[str, object]:
    """In-sample NRMSE of the chosen map (:func:`kvt.methods.ridge.insample_sse` over the training rows): per slot
    pooled over its layers (``nrmse_train``, with ``pooled`` over every slot) and per layer (``nrmse_train_layers``)."""
    sums: dict[str, list[float]] = {}
    layers: dict[str, dict[str, float]] = {}
    for (icpt, slot, layer), (sse, syy) in s.train.items():
        if icpt == (chosen[slot] == "fit"):
            layers.setdefault(slot, {})[str(layer)] = math.sqrt(max(sse, 0.0) / syy) if syy > 0 else math.nan
            acc = sums.setdefault(slot, [0.0, 0.0])
            acc[0] += sse
            acc[1] += syy
    out = {k: math.sqrt(max(e, 0.0) / r) for k, (e, r) in sums.items() if r > 0}
    out["pooled"] = math.sqrt(max(sum(e for e, _ in sums.values()), 0.0) / max(sum(r for _, r in sums.values()), 1e-30))
    return {"nrmse_train": out, "nrmse_train_layers": layers}


def _name(s: Solved, keep: frozenset[str]) -> str:
    """The map's name in the held-out pass (and its checkpoint)."""
    return f"nu{s.cfg.nu}:" + ("+".join(sorted(keep)) or "none")


def _choose(s: Solved, got: dict[str, Heldout], ctx: Stage1Context
            ) -> tuple[frozenset[str], Record, Heldout | None]:
    """The intercept rule on the pass results ``got`` (empty without select docs): the final map's kept intercepts
    (``s.map(ctx, keep)``), its record and its held-out result (per-slot sums from the variant each slot keeps; NLLs
    when the pass scored that map)."""
    slots = tuple(s.name for s in ctx.tgt_cache.mapped_slots)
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
    rec.update(_train_nrmse(s, chosen))
    rec["intercept_rule"] = "auto: keep the intercept iff it lowers the slot's held-out NRMSE"
    ctx.log(f"reldepth_ridge nu={s.cfg.nu}: intercept {chosen}; held-out NRMSE {rec.get('nrmse')}")
    return keep, rec, final


@register_stage1
class ReldepthRidge:
    kind: ClassVar[str] = "reldepth_ridge"
    Config: ClassVar[type] = ReldepthRidgeConfig
    requires: ClassVar[Capability] = Capability.NONE
    stats: ClassVar[Literal["moments", "captures"]] = "moments"
    target_cov: ClassVar[bool] = False

    def fit(self, cfg: ReldepthRidgeConfig, ctx: Stage1Context) -> tuple[SlotMap, Record]:
        got = _restore_solve(cfg, ctx.ckpt)     # a sweep's solve of this recipe in this unit (module doc)
        if got is None:
            s = _solve(cfg, ctx, every_choice=False)
        else:
            s = replace(got[0], keeps=tuple(dict.fromkeys([frozenset(), frozenset(got[0].auto)])))
            ctx.log(f"reldepth_ridge nu={cfg.nu}: solve restored from {s.parked}")
        got = heldout_pass(s.maps(ctx), ctx, tag="base", nll=False) if ctx.docs().select else {}
        keep, rec, _ = _choose(s, got, ctx)
        return s.map(ctx, keep), rec


@dataclass(frozen=True)
class NuResult:
    """One nu of :func:`sweep`: the map (read back from disk on each access: :func:`_park`) and record a single-nu
    fit gives, the solve seconds, and the held-out result of the final map (pooled NRMSE, per-doc boundary NLLs,
    invalid reason)."""

    nu: int
    rec: Record
    solve_s: float
    heldout: Heldout
    load: Callable[[], SlotMap]

    @property
    def map(self) -> SlotMap:
        return self.load()


def sweep(cfg: ReldepthRidgeConfig, nus: tuple[int, ...], ctx: Stage1Context,
          release: Callable[[], None] = lambda: None,
          units: Callable[[int], Checkpoint] | None = None) -> list[NuResult]:
    """Fit ``cfg`` at every ``nu`` of ``nus`` (each field of ``cfg`` but ``nu`` as given) from one set of moments, each
    nu's maps parked in its unit as solved (:func:`_park`; ``units(nu)``, default :func:`nu_unit`), call ``release()``
    after the last solve (the caller drops the moments), then score every candidate map with the boundary NLL in
    held-out passes over groups of maps that fit :func:`_map_room` (module doc), each group read back for its pass
    only. A nu whose unit holds its solve (and scores) restores them instead (module doc)."""
    if not ctx.docs().select:
        raise ValueError("a nu sweep scores held-out select docs (n_select >= 1)")
    if len(set(nus)) != len(nus) or not nus:
        raise ValueError(f"nu list must be non-empty and without repeats, got {nus}")
    unit_of = units or (lambda nu: nu_unit(ctx, replace(cfg, nu=nu)))
    solved: list[tuple[Solved, Checkpoint, str]] = []
    sizes: dict[str, int] = {}
    got: dict[str, Heldout] = {}
    for nu in nus:
        unit, one = unit_of(nu), replace(cfg, nu=nu)
        kept = _restore_solve(one, unit)
        if kept is None:
            s = _solve(one, ctx, every_choice=True)
            sz = {k: _nbytes(m) for k, m in s.maps(ctx).items()}
            s = _park(s, ctx, Path(unit.root) / PARK_DIR)    # this nu's maps are on disk only
            sid = _keep_solve(s, unit, sz)
        else:
            s, sz, sid = kept
            scores = _restore_scores(unit, sid)
            got.update(scores)
            ctx.log(f"nu sweep: nu {nu} solve{' and scores' if scores else ''} restored from {unit.root}")
        sizes.update(sz)
        solved.append((s, unit, sid))
        del s
    release()
    todo = {k: b for k, b in sizes.items() if k not in got}
    groups = _groups(todo, _map_room(ctx)) if todo else []
    if len(groups) > 1:
        ctx.log(f"nu sweep: {sum(map(len, groups))} candidate maps in {len(groups)} held-out passes (device room)")
    for names in groups:
        maps: dict[str, SlotMap] = {}
        for s, _, _ in solved:
            if any(_name(s, k) in names for k in s.keeps):
                maps.update({k: m for k, m in s.maps(ctx).items() if k in names})
        got.update(heldout_pass(maps, ctx, tag=f"nu-sweep-{h16(names)}", nll=True))
        del maps
        for s, unit, sid in solved:      # each nu whose candidates are all scored now: its scores kept in its unit
            mine = [_name(s, k) for k in s.keeps]
            if any(k in names for k in mine) and all(k in got for k in mine):
                _keep_scores(unit, sid, {k: got[k] for k in mine})
    out = []
    for s, _, _ in solved:
        keep, rec, final = _choose(s, got, ctx)
        assert final is not None
        out.append(NuResult(nu=s.cfg.nu, rec=rec, solve_s=s.seconds, heldout=final,
                            load=functools.partial(s.map, ctx, keep)))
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
    need = (src.cache_bytes(L) + kv_s * L + 2 * tgt.cache_bytes(L) + kv_t * -(-L // stride)
            + max(act_s, act_t) * L)
    room = int(available_bytes(torch.device(src.input_device)) - need / CAPTURE_SHARE)
    return tp.agree_min(room) if tp.active else room


def _nbytes(m: SlotMap) -> int:
    return sum(t.numel() * t.element_size() for lm in m.layers for t in lm.tensors().values())


def _groups(sizes: dict[str, int], room: int) -> list[list[str]]:
    """The map names of ``sizes`` (name -> tensor bytes) in order, cut into consecutive groups of at most ``room``
    bytes (a larger map alone)."""
    out: list[list[str]] = []
    size = 0
    for k, b in sizes.items():
        if out and size + b <= room:
            out[-1].append(k)
            size += b
        else:
            out.append([k])
            size = b
    return out
