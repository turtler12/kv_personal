"""Stage-1 relative-depth ridge (KVLingo stage 1): target layer t reads the ``nu`` source layers nearest
c(t) = t*(S-1)/(T-1) (ties -> lower), solved per (target layer, slot) from fp64 moments.

Per-slot ``intercept`` ``auto`` keeps an intercept only where it lowers that slot's held-out NRMSE; ``target_rank``
fits attention K/V inside a rank-r target basis folded into W (:func:`target_projector`); ``context_taps`` add
projected past inputs (:func:`tap_moments`). :func:`sweep` fits several ``nu`` from one set of moments, each equal to a
single-nu fit; parked solves / scores restore bitwise across runs.
"""

from __future__ import annotations

import functools
import itertools
import json
import math
import time
import uuid
from collections.abc import Callable, Mapping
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
    _solve_device,
    build_map,
    fit_layers,
    group_for,
    insample_sse,
    insample_sse_columns,
    relative_depth_band,
    ridge_from_moments,
    stage1_rules,
)
from kvt.models.base import CacheSpec, Capability, Routing, Slot
from kvt.models.rope import inv_freq
from kvt.stats.base import FeatureGroup, GroupMoments, tap_name
from kvt.stats.capture import CAPTURE_SHARE, available_bytes
from kvt.store.checkpoint import Checkpoint, hexf, unhexf

Bands = dict[str, dict[int, tuple[int, ...]]]
"""target slot -> target layer -> band: source layer POSITIONS inside the slot's feature group, nearest first."""


def per_block(layers: tuple[int, ...], n_layers: int) -> int:
    """Layers of ``layers`` in one block of the model's layer-type pattern (e.g. Qwen3.5's (L, L, L, F): DeltaNet 3)."""
    member = [i in set(layers) for i in range(n_layers)]
    p = next(p for p in range(1, n_layers + 1) if all(member[i] == member[i + p] for i in range(n_layers - p)))
    return sum(member[:p])


def reldepth_bands(src: CacheSpec, tgt: CacheSpec, routing: Routing, groups: tuple[FeatureGroup, ...],
                   nu: int, nu_slot: Mapping[str, int] | None = None) -> Bands:
    """The band of every (target slot, target layer); for a hybrid layer-type group ``nu`` counts BLOCKS of
    :func:`per_block` layers. ``nu_slot`` overrides ``nu`` per target slot (same units)."""
    _check_nu_slot(tgt, nu_slot)
    out: Bands = {}
    for slot in tgt.mapped_slots:
        nu_s = (nu_slot or {}).get(slot.name, nu)
        grp = group_for(routing[slot.name], groups)
        s = len(grp.layers)
        if len(grp.layers) == src.n_layers or grp.layers == tuple(range(s)):
            out[slot.name] = {t: relative_depth_band(t, s, tgt.n_layers, nu_s) for t in slot.layers}
            continue
        if len(slot.layers) == tgt.n_layers:
            raise ValueError(f"reldepth_ridge: target slot {slot.name!r} lives on every target layer but its source "
                             f"group {grp.name} on {s} of {src.n_layers}: no band rule")
        per = per_block(grp.layers, src.n_layers)
        per_t = per_block(slot.layers, tgt.n_layers)
        if per_t != per and s % per == 0 and len(slot.layers) % per_t == 0:
            # stage1.route across layer types (e.g. Qwen3.5 attention k <- DeltaNet h): the band is ``nu_s`` source
            # BLOCKS nearest the target block (relative depth over blocks), read on every group layer of those blocks
            nb, nt = s // per, len(slot.layers) // per_t
            out[slot.name] = {t: tuple(b * per + j for b in relative_depth_band(p // per_t, nb, nt, nu_s)
                                       for j in range(per))
                              for p, t in enumerate(slot.layers)}
            continue
        if per_t != per:
            raise ValueError(f"reldepth_ridge: {slot.name!r} has {per_block(slot.layers, tgt.n_layers)} layers per "
                             f"target block, its source group {grp.name} {per} per source block")
        if nu_s * per > s:
            raise ValueError(f"reldepth_ridge: nu = {nu_s} blocks x {per} layers > the {s} source layers of {grp.name}")
        out[slot.name] = {t: relative_depth_band(p, s, len(slot.layers), nu_s * per)
                          for p, t in enumerate(slot.layers)}
    return out


def _check_nu_slot(tgt: CacheSpec, nu_slot: Mapping[str, int] | None) -> None:
    unknown = sorted(set(nu_slot or ()) - {s.name for s in tgt.mapped_slots})
    if unknown:
        raise ValueError(f"reldepth_ridge: nu_slot names slots {unknown} the map does not fit "
                         f"({[s.name for s in tgt.mapped_slots]})")


def abs_depth_band(layers: tuple[int, ...], n_source: int, target_layer: int, n_target: int, nu: int
                   ) -> tuple[int, ...]:
    """Positions in ``layers`` of the ``min(nu, len(layers))`` source layers nearest the target's ABSOLUTE depth,
    nearest first, ties -> lower."""
    if nu < 1:
        raise ValueError(f"nu must be >= 1, got {nu}")
    def dist(i: int) -> tuple[int, int]:
        return abs(layers[i] * (n_target - 1) - target_layer * (n_source - 1)), layers[i]
    return tuple(sorted(range(len(layers)), key=dist)[:min(nu, len(layers))])


def type_abs_depth_bands(src: CacheSpec, tgt: CacheSpec, routing: Routing, groups: tuple[FeatureGroup, ...],
                         nu: int, nu_slot: Mapping[str, int] | None = None) -> Bands:
    """``band = "type_abs_depth"``: each (target slot, layer) reads the ``nu`` layers of its same-type source group
    nearest its absolute depth (``nu_slot`` overrides ``nu`` per target slot)."""
    _check_nu_slot(tgt, nu_slot)
    return {slot.name: {t: abs_depth_band(group_for(routing[slot.name], groups).layers, src.n_layers, t,
                                          tgt.n_layers, (nu_slot or {}).get(slot.name, nu)) for t in slot.layers}
            for slot in tgt.mapped_slots}


@dataclass(frozen=True)
class Solved:
    """One nu's solves without (``base``) and with (``with_icpt``) every ``auto`` intercept, plus the choices a
    held-out pass scores."""

    cfg: ReldepthRidgeConfig
    auto: tuple[str, ...]
    base: list[SlotLayerMap]
    with_icpt: list[SlotLayerMap]
    keeps: tuple[frozenset[str], ...]
    rec: dict[str, object]
    seconds: float
    train: dict[tuple[bool, str, int], tuple[float, float]]
    parked: Path | None = None  # set by _park: the layers are on disk (lists empty)

    def layers(self) -> tuple[list[SlotLayerMap], list[SlotLayerMap]]:
        """(``base``, ``with_icpt``): held, or read back bitwise from :attr:`parked`."""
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
SOLVE, SCORES = "nu-solve", "nu-scores"  # checkpoint names in a nu's unit


def nu_unit(ctx: Stage1Context, cfg: ReldepthRidgeConfig) -> Checkpoint:
    """The default unit of ``cfg``'s nu in :func:`sweep`: ``ctx.ckpt.root / PARK_DIR / nu<N>``."""
    from kvt.train.parallel import for_rank

    return for_rank(Checkpoint(_nu_tag(cfg), {"ckpt": ctx.ckpt.fields, "cfg": plain(cfg), "docs": ctx.docs().sha},
                               root=Path(ctx.ckpt.root) / PARK_DIR / _nu_tag(cfg)))


def _nu_tag(cfg: ReldepthRidgeConfig) -> str:
    """``nu<N>``, plus ``+<slot><n>_...`` for a ``nu_slot`` override (its own park dir: never a plain-nu solve)."""
    tag = f"nu{cfg.nu}"
    if cfg.nu_slot:
        tag += "+" + "_".join(f"{k}{v}" for k, v in sorted(cfg.nu_slot.items()))
    return tag


def _norm(x: object) -> object:
    return json.loads(json.dumps(plain(x), sort_keys=True))


def _keep_solve(s: Solved, unit: Checkpoint, sizes: dict[str, int]) -> str:
    """Name the parked solve ``s`` in ``unit`` (after its files are on disk); returns its id."""
    sid = uuid.uuid4().hex
    unit.save(SOLVE, {}, {"cfg": plain(s.cfg), "id": sid, "auto": list(s.auto), "keeps": [sorted(k) for k in s.keeps],
                          "rec": s.rec, "seconds": hexf(s.seconds), "sizes": list(sizes.items()),
                          "train": [[i, sl, t, hexf(a), hexf(b)] for (i, sl, t), (a, b) in s.train.items()]})
    return sid


def _restore_solve(cfg: ReldepthRidgeConfig, unit: Checkpoint) -> tuple[Solved, dict[str, int], str] | None:
    """The solve of ``cfg`` parked in ``unit``, its candidates' sizes and its id, or None."""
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
    """Keep the held-out results of solve ``sid``'s candidates in ``unit``."""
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
    """``s`` with its solved layers written under ``root`` and dropped from memory; under TP rank 0 writes and every
    rank reads back."""
    from kvt.dist import tp

    if tp.is_main:
        root.mkdir(parents=True, exist_ok=True)
        ids = (ctx.src_spec.identity(), ctx.tgt_spec.identity(), ctx.tgt_cache)
        build_map(*ids, s.base).save(root / PARK_BASE)
        if s.auto:
            build_map(*ids, [w for w in s.with_icpt if w.target_slot in s.auto]).save(root / PARK_ICPT)
    if tp.active:
        tp.agree_min(0)  # rank 0's files are on disk before any rank reads them
    return replace(s, base=[], with_icpt=[], parked=root)


K_GAIN_SLOT = "k"
K_GAIN_CLIP = (1.0, 4.0)


def k_gains(sse: Tensor, syy: Tensor, heads: int) -> Tensor:
    """[heads] float64 variance gains ``g = sqrt(Syy_h / (Syy_h - SSE_h))`` of one ``k`` map, clipped to
    :data:`K_GAIN_CLIP`."""
    yy = syy.to(torch.float64).reshape(heads, -1).sum(1)
    fit = yy - sse.to(torch.float64).reshape(heads, -1).sum(1)
    g = torch.where(fit > 0, torch.sqrt(yy / fit.clamp_min(1e-300)), torch.full_like(yy, K_GAIN_CLIP[1]))
    return g.clamp(*K_GAIN_CLIP)


def rope_dims(slot: Slot) -> Tensor:
    """bool [width]: the dims ``slot``'s RoPE rotates (per head the first ``rotary_dim``, half-split pairs
    (i, i + rotary_dim / 2), zero-frequency pairs excluded); all False without RoPE."""
    out = torch.zeros(slot.heads, slot.head_dim, dtype=torch.bool)
    if slot.rope is not None:
        live = inv_freq(slot.rope)[0] != 0
        out[:, :len(live)] = live
        out[:, len(live):2 * len(live)] = live
    return out.reshape(-1)


def target_projector(yy: Tensor, rope: Tensor, rank: int) -> tuple[Tensor, float, float]:
    """(float64 [w, w] projector P, energy kept, energy total): identity on the ``rope`` dims (MLA's full-rank RoPE
    key), on the other dims U U^T for U = the top-``rank`` eigenvectors of the target Gram ``yy`` restricted to them."""
    f64 = torch.float64
    P = torch.zeros(yy.shape, dtype=f64, device=yy.device)
    rope = rope.to(yy.device)
    keep, free = rope.nonzero().squeeze(1), (~rope).nonzero().squeeze(1)
    P[keep, keep] = 1.0
    if not free.numel():
        return P, 0.0, 0.0
    S = yy[free[:, None], free[None, :]].to(f64)
    vals, vecs = torch.linalg.eigh(0.5 * (S + S.T))   # ascending
    k = min(rank, free.numel())
    U = vecs[:, -k:]
    P[free[:, None], free[None, :]] = U @ U.T
    vals = vals.clamp_min(0.0)
    return P, float(vals[-k:].sum()), float(vals.sum())


def project_targets(got: tuple[Tensor, Tensor | None, Tensor | None], P: Tensor
                    ) -> tuple[Tensor, Tensor | None, Tensor | None]:
    """(W P, x_mean, y_mean P): the ridge of the projected targets Y P (ridge is linear in Y), U folded into W."""
    W, xm, ym = got
    at = P.device

    def fold(t: Tensor) -> Tensor:
        return (t.to(at, torch.float64) @ P).to(t.device, t.dtype)

    return fold(W), xm, None if ym is None else fold(ym)


def tap_moments(gm: GroupMoments, x_index: Tensor, slot: str, pos: int, *, width: int, lags: tuple[int, ...],
                rank: int) -> tuple[GroupMoments, Tensor, float, float]:
    """(one-layer moments of the design [x_t | x_{t-k} P per lag k] of target (``slot``, layer position ``pos``), its
    feature index being 0..d-1; P [d_x, r] fp32 = the top-``rank`` eigenvectors of x's uncentered second moment;
    energy kept; energy total), all read off a tapped group's moments."""
    g = gm.group
    missing = sorted(set(lags) - set(g.taps))
    if missing:
        raise ValueError(f"reldepth_ridge: context taps {missing} are not in the moments of group {g.name} "
                         f"(taps {g.taps}; kvt.fit.fit_inputs adds them)")
    f64, dev = torch.float64, gm.G.device
    idx = x_index.to(dev)
    d = int(idx.numel())
    r = min(int(rank), d)
    at = _solve_device(dev, d * d + (d + len(lags) * r) ** 2)   # Sxx + the design Gram, x3 for workspace
    S = gm.G[idx[:, None], idx[None, :]].to(at, f64)
    vals, vecs = torch.linalg.eigh(0.5 * (S + S.T))   # ascending
    P = vecs[:, -r:].flip(1).contiguous()
    vals = vals.clamp_min(0.0)
    kept, total = float(vals[-r:].sum()), float(vals.sum())
    sel = [idx, *(idx + (g.taps.index(k) + 1) * g.base_features for k in lags)]
    proj: list[Tensor | None] = [None] + [P] * len(lags)

    def side(t: Tensor, p: Tensor | None) -> Tensor:     # rows of one block, projected
        return t if p is None else p.T @ t

    blocks: dict[tuple[int, int], Tensor] = {}
    for a in range(len(sel)):
        for b in range(a, len(sel)):
            blk = S if a == b == 0 else gm.G[sel[a][:, None], sel[b][None, :]].to(at, f64)
            blk = side(blk, proj[a])
            blocks[a, b] = blk if proj[b] is None else blk @ proj[b]
    G = torch.cat([torch.cat([blocks[a, b] if a <= b else blocks[b, a].T for b in range(len(sel))], 1)
                   for a in range(len(sel))], 0)
    cols = slice(pos * width, (pos + 1) * width)
    C = gm.C[slot][:, cols]
    one = GroupMoments(group=g, n=gm.n, G=0.5 * (G + G.T),
                       xs=torch.cat([side(gm.xs[s].to(at, f64)[:, None], p)[:, 0] for s, p in zip(sel, proj)]),
                       C={slot: torch.cat([side(C[s.to(C.device)].to(at, f64), p) for s, p in zip(sel, proj)])},
                       ys={slot: gm.ys[slot][cols].to(at)}, yy_diag={slot: gm.yy_diag[slot][cols].to(at)},
                       yy_block=None if gm.yy_block is None else {slot: gm.yy_block[slot][pos:pos + 1].to(at)})
    return one, P.float().cpu(), kept, total


def with_tap_inputs(lm: SlotLayerMap, lags: tuple[int, ...], P: Tensor) -> SlotLayerMap:
    """``lm`` (solved on :func:`tap_moments`) with its tap inputs ``<slot>@<k>`` and ``proj`` P."""
    return replace(lm, inputs=lm.inputs + tuple((layer, tap_name(s, k)) for k in lags for layer, s in lm.inputs),
                   proj=P)


@functools.cache
def _spiller() -> ThreadPoolExecutor:
    """The one thread that copies solved map tensors to the host."""
    return ThreadPoolExecutor(max_workers=1, thread_name_prefix="kvt-map-spill")


class _Spill:
    """Host copies of solved tensors filled by a worker thread on a side stream, so the solve never waits for a copy;
    :meth:`join` waits for all."""

    def __init__(self) -> None:
        self.pending: list[Future[None]] = []

    def __call__(self, t: Tensor | None) -> Tensor | None:
        if t is None or not t.is_cuda:
            return t
        h = torch.empty(t.shape, dtype=t.dtype)
        ready = torch.cuda.current_stream(t.device).record_event()

        def copy() -> None:
            h.zero_()  # fault pages in first so the copy runs at full speed
            side = _side(t.device)
            side.wait_event(ready)
            with torch.cuda.stream(side):
                h.copy_(t)

        self.pending.append(_spiller().submit(copy))
        return h

    def join(self) -> None:
        while self.pending:
            self.pending.pop(0).result()


@functools.cache
def _side(device: torch.device) -> torch.cuda.Stream:
    return torch.cuda.Stream(device=device)


def _solve(cfg: ReldepthRidgeConfig, ctx: Stage1Context, *, every_choice: bool) -> Solved:
    """The maps the intercept rule chooses between: without / with every ``auto`` intercept (plus mixed choices if
    ``every_choice``)."""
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
    bands = band_rule(ctx.src_cache, tgt, ctx.routing, ctx.groups, cfg.nu, cfg.nu_slot)
    want = () if cfg.token_features == "none" else (tokfeat.KINDS[cfg.token_features],)
    if any(g.shared != want for g in ctx.groups):
        raise ValueError(f"reldepth_ridge: token_features {cfg.token_features!r} but the feature groups' shared "
                         f"blocks are {[g.shared for g in ctx.groups]} (kvt.fit.fit_inputs adds them)")

    train: dict[tuple[bool, str, int], tuple[float, float]] = {}
    gains: dict[tuple[bool, int], list[float]] = {}
    energy: dict[tuple[str, int], tuple[float, float]] = {}
    t_in = [0.0]
    if cfg.k_gain != "none" and K_GAIN_SLOT not in slots:
        raise ValueError(f"reldepth_ridge: k_gain {cfg.k_gain!r} needs a {K_GAIN_SLOT!r} target slot, got {slots}")
    reduced: dict[str, int] = {}
    if isinstance(cfg.target_rank, Mapping):
        unknown = sorted(set(cfg.target_rank) - set(slots))
        if unknown:
            raise ValueError(f"reldepth_ridge: target_rank names slots {unknown} the map does not fit ({slots})")
        reduced = {s: int(r) for s, r in cfg.target_rank.items()}
    elif cfg.target_rank is not None:
        from kvt.models.registry import adapter_class

        state = adapter_class(ctx.tgt_spec.adapter).STATE_SLOTS
        reduced = {s: int(cfg.target_rank) for s in slots if s not in state}
    tapped = frozenset(cfg.context_slots)
    if sorted(tapped - set(slots)):
        raise ValueError(f"reldepth_ridge: context_slots {sorted(tapped - set(slots))} are not slots the map fits "
                         f"({slots})")
    projs: dict[tuple[str, int], Tensor] = {}
    tap_energy: dict[tuple[str, int], tuple[float, float]] = {}

    def to_host(gm: GroupMoments, x_index: Tensor, slot: str, pos: int, **kw: object) -> tuple[Tensor | None, ...]:
        # each solution leaves the moments' device as solved (_Spill) so moments and maps never share it
        layer = tgt.slot(slot).layers[pos]
        if slot in tapped:   # the tapped design's own one-layer moments: features 0..d-1, layer position 0
            width = int(kw["width"])  # type: ignore[call-overload]
            gm, P, kept, total = tap_moments(gm, x_index, slot, pos, width=width, lags=tuple(cfg.context_taps),
                                             rank=cfg.context_rank)
            projs[(slot, layer)], tap_energy[(slot, layer)] = P, (kept, total)
            x_index, pos = torch.arange(gm.G.shape[0]), 0
        got = ridge_from_moments(gm, x_index, slot, pos, **kw)  # type: ignore[arg-type]
        if slot in reduced and cfg.target_basis == "pca":
            if gm.yy_block is None:
                raise ValueError("reldepth_ridge: target_rank needs moments with the target Gram (target_cov)")
            yy = gm.yy_block[slot][pos]
            P, kept, total = target_projector(yy.to(_solve_device(yy.device, 4 * yy.numel())),
                                              rope_dims(tgt.slot(slot)), reduced[slot])
            energy[(slot, layer)] = (kept, total)
            got = project_targets(got, P)
        if cfg.k_gain == "variance" and slot == K_GAIN_SLOT:
            W, xm, ym = got
            heads = tgt.slot(slot).heads
            g = k_gains(*insample_sse_columns(gm, x_index, slot, pos, W=W, y_mean=ym), heads)
            gains[(bool(kw["intercept"]), layer)] = g.tolist()
            cols = g.to(W.device, torch.float32).repeat_interleave(W.shape[1] // heads)
            got = (W * cols, xm, None if ym is None else ym * cols)
        t1 = time.perf_counter()
        train[(bool(kw["intercept"]), slot, layer)] = insample_sse(
            gm, x_index, slot, pos, W=got[0], x_mean=got[1], y_mean=got[2])
        t_in[0] += time.perf_counter() - t1
        return tuple(spill(t) for t in got)

    def solve_with(intercept: dict[str, bool]) -> list[SlotLayerMap]:
        out = [lm for slot in tgt.mapped_slots
               for lm in fit_layers(m, ctx.routing, ctx.groups, CacheSpec(tgt.n_layers, (slot,)),
                                    bands[slot.name].__getitem__, to_host,
                                    lambda s: {"lam": cfg.lam, "center": cfg.center, "intercept": intercept[s],
                                               "solve_dtype": dtype, "fallbacks": fallbacks})]
        return [with_tap_inputs(lm, tuple(cfg.context_taps), projs[(lm.target_slot, lm.target_layer)])
                if lm.target_slot in tapped else lm for lm in out]

    auto = tuple(s for s in slots if modes[s] == "auto")
    if auto and not ctx.docs().select:
        raise ValueError("reldepth_ridge: intercept 'auto' needs held-out select docs (n_select >= 1)")
    base = solve_with({s: modes[s] == "fit" for s in slots})
    with_icpt = solve_with({s: modes[s] in ("fit", "auto") for s in slots}) if auto else base
    with_icpt = [w if w.target_slot in auto else b for b, w in zip(base, with_icpt, strict=True)]
    keeps = ([frozenset(c) for r in range(len(auto) + 1) for c in itertools.combinations(auto, r)] if every_choice
             else list(dict.fromkeys([frozenset(), frozenset(auto)])))
    spill.join()
    groups_rec: list[dict[str, object]] = []
    if cfg.target_basis == "joint":
        if any(s in reduced for s in auto):
            raise NotImplementedError("reldepth_ridge: target_basis 'joint' with intercept 'auto' on a reduced slot")
        base, groups_rec = _fold_joint(base, reduced, ctx, int(cfg.target_basis_docs), energy)
        with_icpt = base
    rec: dict[str, object] = {"kind": ReldepthRidge.kind, "nu": cfg.nu, "center": cfg.center,
                              "bands": band_record(bands, ctx.routing, ctx.groups, tgt),
                              "solve_fallbacks": dict(fallbacks)}  # no timings: a sweep's record == a single fit's
    if cfg.k_gain != "none":
        rec["k_gain"] = {"rule": cfg.k_gain, "slot": K_GAIN_SLOT, "clip": list(K_GAIN_CLIP),
                         "gains": {f"{t}{'+icpt' if icpt else ''}": g for (icpt, t), g in sorted(gains.items())}}
        flat = sorted(x for (icpt, _), g in gains.items() if not icpt for x in g)
        if flat:
            ctx.log(f"reldepth_ridge nu={cfg.nu}: k_gain {cfg.k_gain} over {len(flat)} (layer, head): min "
                    f"{flat[0]:.3f} median {flat[len(flat) // 2]:.3f} max {flat[-1]:.3f}; at the upper clip "
                    f"{sum(x >= K_GAIN_CLIP[1] for x in flat)}")
    if cfg.token_features != "none":
        rec["token_features"] = cfg.token_features
    if cfg.nu_slot:
        rec["nu_slot"] = dict(sorted(cfg.nu_slot.items()))
    if cfg.band != "relative":
        rec["band"] = cfg.band
    if tapped:
        rec["context_taps"] = {"taps": list(cfg.context_taps), "slots": list(cfg.context_slots),
                               "rank": cfg.context_rank, "slots_energy_kept": {
                                   sl: sum(a for (s, _), (a, _) in tap_energy.items() if s == sl)
                                   / max(sum(b for (s, _), (_, b) in tap_energy.items() if s == sl), 1e-300)
                                   for sl in cfg.context_slots}}
    if cfg.target_rank is not None:
        rec["target_rank"] = {"rank": plain(cfg.target_rank), "basis": cfg.target_basis,
                              "slots": {sl: _rank_record(tgt.slot(sl), r, energy) for sl, r in reduced.items()},
                              "full_rank_slots": [sl for sl in slots if sl not in reduced]}
        if groups_rec:
            rec["target_rank"]["joint"] = {"docs": cfg.target_basis_docs, "groups": groups_rec,
                                           "note": "nrmse_train is before the joint projection"}
    return Solved(cfg=cfg, auto=auto, base=base, with_icpt=with_icpt, keeps=tuple(keeps), rec=rec,
                  seconds=time.perf_counter() - t0 - t_in[0], train=train)


def _joint_groups(base: list[SlotLayerMap], reduced: Mapping[str, int]) -> list[list[int]]:
    """Indices into ``base`` of each (target layer, inputs) group of reduced slots, in base order."""
    out: dict[tuple[int, tuple[tuple[int, str], ...]], list[int]] = {}
    for i, lm in enumerate(base):
        if lm.target_slot in reduced:
            out.setdefault((lm.target_layer, lm.inputs), []).append(i)
    return list(out.values())


def joint_grams(tgt: object, docs: list, want: list[tuple[int, tuple[str, ...]]], free: Mapping[str, Tensor], *,
                chunk: int = 8192) -> dict[tuple[int, tuple[str, ...]], Tensor]:
    """Per (receiver layer id, slots) the fp32 sum of z z^T, z = those slots' ``free`` dims concatenated, over every
    token of ``docs`` (the receiver's own capture; slots are indexed by layer id)."""
    acc: dict[tuple[int, tuple[str, ...]], Tensor] = {}
    rec = getattr(tgt, "record_inputs", None)
    if rec is False:
        tgt.record_inputs = True                                                    # type: ignore[attr-defined]
    try:
        for d in docs:
            ids = torch.as_tensor(list(d.ids), dtype=torch.long)[None].to(tgt.input_device)  # type: ignore[attr-defined]
            with torch.no_grad():
                for piece in tgt.capture_chunks(ids, stride=1, chunk=chunk):       # type: ignore[attr-defined]
                    for key in want:
                        layer, names = key
                        z = torch.cat([piece[n][layer][..., free[n].to(piece[n][layer].device)] for n in names], -1)
                        z = z.reshape(-1, z.shape[-1]).float()
                        g = z.T @ z
                        acc[key] = acc[key] + g if key in acc else g
                    del piece
    finally:
        if rec is False:
            tgt.record_inputs = False                                               # type: ignore[attr-defined]
    return acc


def joint_fold(maps: list[tuple[Tensor, Tensor | None]], frees: list[Tensor], G: Tensor, r: int
               ) -> tuple[list[tuple[Tensor, Tensor | None]], float, float, int]:
    """((W, y_mean) per slot with its ``frees`` dims replaced by [W_1 .. W_n] U U^T, U = the top-``r`` eigenvectors
    of the joint Gram ``G`` over the concatenated free dims), energy kept, energy total, rank used."""
    dev = G.device
    vals, vecs = torch.linalg.eigh(0.5 * (G.double() + G.double().T))
    k = min(r, vecs.shape[0])
    U = vecs[:, -k:]
    vals = vals.clamp_min(0.0)
    fr = [f.to(dev) for f in frees]
    W = torch.cat([w.to(dev, torch.float64)[:, f] for (w, _), f in zip(maps, fr, strict=True)], 1)
    Wf = (W @ U) @ U.T
    has_y = maps[0][1] is not None
    yf = None
    if has_y:
        y = torch.cat([ym.to(dev, torch.float64)[f] for (_, ym), f in zip(maps, fr, strict=True)])  # type: ignore[union-attr]
        yf = (y @ U) @ U.T
    out: list[tuple[Tensor, Tensor | None]] = []
    a = 0
    for (w, ym), f in zip(maps, fr, strict=True):
        n = int(f.sum())
        Wn = w.to(dev, torch.float64).clone()
        Wn[:, f] = Wf[:, a:a + n]
        yn = None
        if has_y:
            yn = ym.to(dev, torch.float64).clone()                                       # type: ignore[union-attr]
            yn[f] = yf[a:a + n]                                                          # type: ignore[index]
            yn = yn.to(w.device, w.dtype)
        out.append((Wn.to(w.device, w.dtype), yn))
        a += n
    return out, float(vals[-k:].sum()), float(vals.sum()), k


def _fold_joint(base: list[SlotLayerMap], reduced: Mapping[str, int], ctx: Stage1Context, n_docs: int,
                energy: dict[tuple[str, int], tuple[float, float]]) -> tuple[list[SlotLayerMap], list[dict[str, object]]]:
    """``base`` with each (layer, inputs) group of reduced slots folded onto one rank-r basis of the receiver's own
    slots over its first ``n_docs`` train docs (RoPE dims full rank)."""
    tgt = ctx.tgt_cache
    out = list(base)
    groups = _joint_groups(base, reduced)
    for g in groups:
        rs = {reduced[base[i].target_slot] for i in g}
        if len(rs) != 1:
            raise ValueError(f"reldepth_ridge: joint group {[base[i].target_slot for i in g]} of layer "
                             f"{base[g[0]].target_layer} needs one r, got {sorted(rs)}")
    free = {s: ~rope_dims(tgt.slot(s)) for s in reduced}
    groups = [g for g in groups if sum(int(free[base[i].target_slot].sum()) for i in g)]   # full-RoPE: untouched
    want = [(base[g[0]].target_layer, tuple(base[i].target_slot for i in g)) for g in groups]
    _, rcv = ctx.models()
    docs = list(ctx.docs().train)[:n_docs]
    t0 = time.perf_counter()
    grams = joint_grams(rcv, docs, want, free)
    ctx.log(f"reldepth_ridge: target Grams of {len(want)} (layer, slots) groups over {len(docs)} docs in "
            f"{time.perf_counter() - t0:.0f}s")
    rec: list[dict[str, object]] = []
    for g, key in zip(groups, want, strict=True):
        lms = [base[i] for i in g]
        layer, names = key
        r = reduced[names[0]]
        G = grams.pop(key)
        frees = [free[n] for n in names]
        folded, kept, total, k = joint_fold([(lm.W, lm.y_mean) for lm in lms], frees, G, r)
        widths = [int(f.sum()) for f in frees]
        for i, lm, n, w, (Wn, yn) in zip(g, lms, names, widths, folded, strict=True):
            out[i] = replace(lm, W=Wn, y_mean=yn)
            energy[(n, layer)] = (kept * w / sum(widths), total * w / sum(widths))
        rec.append({"layer": layer, "slots": list(names), "rank": k, "dims": sum(widths),
                    "energy_kept": kept / total if total > 0 else 1.0})
        del G
    return out, rec


def _rank_record(slot: Slot, rank: int, energy: dict[tuple[str, int], tuple[float, float]]) -> dict[str, object]:
    """One reduced slot's dims (RoPE kept, rest reduced to ``rank``) and the share of the reduced dims' target energy
    the basis keeps (pooled over layers)."""
    n_rope = int(rope_dims(slot).sum())
    kept = sum(a for (s, _), (a, _) in energy.items() if s == slot.name)
    total = sum(b for (s, _), (_, b) in energy.items() if s == slot.name)
    return {"width": slot.width, "rope_dims": n_rope, "reduced_dims": slot.width - n_rope,
            "rank": min(rank, slot.width - n_rope),
            "energy_kept": kept / total if total > 0 else 1.0}


def band_record(bands: Bands, routing: Routing, groups: tuple[FeatureGroup, ...], tgt: CacheSpec
                ) -> dict[str, list[int]]:
    """Target layer (str) -> its band as SOURCE LAYER IDS; the slots of one layer must share it."""
    out: dict[str, list[int]] = {}
    for slot in tgt.mapped_slots:
        grp = group_for(routing[slot.name], groups)
        for t, band in bands[slot.name].items():
            ids = [grp.layers[i] for i in band]
            if out.setdefault(str(t), ids) != ids:
                raise ValueError(f"reldepth_ridge: slots of target layer {t} read different bands")
    return {str(t): out[str(t)] for t in range(tgt.n_layers) if str(t) in out}


def _train_nrmse(s: Solved, chosen: dict[str, str]) -> dict[str, object]:
    """In-sample NRMSE of the chosen map, per slot (pooled over layers) and per layer."""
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
    """Apply the intercept rule to pass results ``got``: the final map's kept intercepts, its record and held-out
    result."""
    slots = tuple(s.name for s in ctx.tgt_cache.mapped_slots)
    rec = dict(s.rec)
    chosen = {sl: s.cfg.intercept_for(sl) for sl in slots}
    if not s.auto or not got.get(_name(s, frozenset()), Heldout()).sums:   # no held-out docs scored: no intercept
        final = got.get(_name(s, frozenset()))
        keep: frozenset[str] = frozenset()
        if s.auto:
            rec["intercept_unscored"] = "no held-out docs scored ($KVT_HELDOUT_DOCS=0): auto -> none"
            chosen.update({sl: "none" for sl in s.auto})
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
    if final is not None and final.sums:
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
    stats: ClassVar[Literal["moments"]] = "moments"
    target_cov: ClassVar[bool] = False

    def fit(self, cfg: ReldepthRidgeConfig, ctx: Stage1Context) -> tuple[SlotMap, Record]:
        got = _restore_solve(cfg, ctx.ckpt)
        if got is None:
            s = _solve(cfg, ctx, every_choice=False)
            sz = {k: _nbytes(m) for k, m in s.maps(ctx).items()}
            s = _park(s, ctx, Path(ctx.ckpt.root) / PARK_DIR)   # a stopped held-out pass keeps the solve
            _keep_solve(s, ctx.ckpt, sz)
        else:
            s = replace(got[0], keeps=tuple(dict.fromkeys([frozenset(), frozenset(got[0].auto)])))
            ctx.log(f"reldepth_ridge nu={cfg.nu}: solve restored from {s.parked}")
        got = heldout_pass(s.maps(ctx), ctx, tag="base", nll=False) if ctx.docs().select else {}
        keep, rec, _ = _choose(s, got, ctx)
        out = s.map(ctx, keep)
        if cfg.attn_refine is not None:
            out, rec["attn_refine"] = _attn_refine(out, cfg, ctx)
        return out, rec


def _attn_refine(base: SlotMap, cfg: ReldepthRidgeConfig, ctx: Stage1Context) -> tuple[SlotMap, dict[str, object]]:
    """``base`` with its attention k / v refined for attention output (:mod:`kvt.methods.attn_refine`)."""
    from kvt.methods import attn_refine

    r = cfg.attn_refine
    assert r is not None
    src, tgt = ctx.models()
    docs = ctx.docs()
    return attn_refine.run(base, r, src, tgt, [d.ids for d in list(docs.train)[:r.n_docs]],
                           [d.ids for d in list(docs.select)[:r.n_heldout]], chunk=8192, log=ctx.log)


@dataclass(frozen=True)
class NuResult:
    """One nu of :func:`sweep`: the map (read back from disk on each access), record, solve seconds and held-out
    result."""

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
    """Fit ``cfg`` at every ``nu`` of ``nus`` from one set of moments, call ``release()`` after the last solve, then
    score all candidates by boundary NLL in held-out passes sized to fit device memory."""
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
            s = _park(s, ctx, Path(unit.root) / PARK_DIR)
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
        for s, unit, sid in solved:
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
    """Bytes of candidate maps one held-out pass may put on the source device (sizing only, never changes a result;
    TP: min over ranks)."""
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
    """The map names of ``sizes`` in order, cut into consecutive groups of at most ``room`` bytes."""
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
