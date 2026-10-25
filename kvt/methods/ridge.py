"""Ridge building blocks of every stage-1 fitter: the SPD solve, ridge solves read off fp64 group moments (centered,
uncentered, uncentered + intercept), single-source R^2 layer scores, relative-depth bands, top-k layer orders and
SlotMap assembly. A float32 system that fails Cholesky or gives a non-finite solution is re-solved in float64 (a
float32 direct solve of it returns finite garbage); fallbacks are counted for the stage-1 record."""

from __future__ import annotations

import logging
from collections import Counter
from collections.abc import Callable, Mapping, Sequence

import torch
from torch import Tensor

from kvt.config.load import load_globals
from kvt.config.schema import GlobalsConfig
from kvt.maps.artifact import SlotLayerMap, SlotMap
from kvt.models.base import CacheSpec, Routing, input_order
from kvt.stats.base import SHARED_LAYER, FeatureGroup, GroupMoments, Moments

log = logging.getLogger(__name__)

_DTYPES = {"float32": torch.float32, "float64": torch.float64}
LAYER_SCORER = "same-head single-source centered ridge R^2, mean over dims and heads (r2-float-sst-v2)"
Fallbacks = Counter
"""Solve fallbacks of one fit: ``"float64"`` (the float32 Cholesky failed or its solution was non-finite) and ``"lu"``
(the float64 Cholesky failed too: a direct solve)."""


def stage1_rules() -> GlobalsConfig:
    """The globals every stage-1 fit reads, after refusing any rule value this code does not implement."""
    rules = load_globals()
    f, d = rules.fit, rules.docs
    want = {"lam_scale": "sum", "layer_tie": "lower", "align_round": "half_even", "k_rule": "lowest_nll",
            "k_tie": "smaller"}
    bad = {k: getattr(f, k) for k, v in want.items() if getattr(f, k) != v}
    if bad or d.sample_offset != 0:
        raise NotImplementedError(f"stage 1 implements globals fit {want} and docs.sample_offset 0; got {bad}, "
                                  f"sample_offset {d.sample_offset}")
    return rules


def _dtype(name: str) -> torch.dtype:
    if name not in _DTYPES:
        raise ValueError(f"solve dtype must be one of {sorted(_DTYPES)}, got {name!r}")
    return _DTYPES[name]


def _spd(matrix: Tensor, rhs: Tensor, fallbacks: Fallbacks | None = None) -> Tensor:
    """Cholesky solve when it factors, else a direct solve (never an inverse)."""
    factor, info = torch.linalg.cholesky_ex(matrix)
    if bool((info == 0).all().item()):
        return torch.cholesky_solve(rhs, factor)
    if fallbacks is not None:
        fallbacks["lu"] += 1
    return torch.linalg.solve(matrix, rhs)


def solve_spd(gram: Tensor, rhs: Tensor, lam: float, *, dtype: str, fallbacks: Fallbacks | None = None) -> Tensor:
    """``(gram + lam I)^-1 rhs`` formed in ``dtype``; a float32 failure is re-solved in float64 and cast back, a
    non-finite float64 solution raises. ``fallbacks`` counts both fallbacks."""
    work = _dtype(dtype)
    if work != torch.float64:
        eye = torch.eye(gram.shape[-1], dtype=work, device=gram.device)
        factor, info = torch.linalg.cholesky_ex(gram.to(work) + lam * eye)
        if bool((info == 0).all().item()):
            coef = torch.cholesky_solve(rhs.to(work), factor)
            if bool(torch.isfinite(coef).all().item()):
                return coef
        log.info("ridge solve: %s Cholesky failed or non-finite (p=%d); re-solving in float64", dtype, gram.shape[-1])
        if fallbacks is not None:
            fallbacks["float64"] += 1
    eye64 = torch.eye(gram.shape[-1], dtype=torch.float64, device=gram.device)
    coef = _spd(gram.to(torch.float64) + lam * eye64, rhs.to(torch.float64), fallbacks).to(work)
    if bool(torch.isfinite(coef).all().item()):
        return coef
    raise FloatingPointError(f"ridge solve is non-finite even in float64 (p={gram.shape[-1]})")


# ------------------------------------------------------------------------------------------------- layer choice
def relative_depth_band(target_layer: int, n_source: int, n_target: int, nu: int) -> tuple[int, ...]:
    """The ``nu`` source layer positions nearest c(t) = t*(S-1)/(T-1), nearest first, ties -> lower index; also the
    design column order."""
    if not 1 <= nu <= n_source:
        raise ValueError(f"nu must be in [1, {n_source}], got {nu}")
    if not 0 <= target_layer < n_target:
        raise ValueError(f"target layer {target_layer} outside [0, {n_target})")
    center = 0.0 if n_target == 1 else target_layer * (n_source - 1) / (n_target - 1)
    return tuple(sorted(range(n_source), key=lambda s: (abs(s - center), s))[:nu])


def top_k_layers(scores: Tensor, k: int) -> tuple[int, ...]:
    """Positions of the ``k`` highest ``scores`` [S], ties -> lower position."""
    vals = [float(v) for v in scores.tolist()]
    if not 1 <= k <= len(vals):
        raise ValueError(f"k must be in [1, {len(vals)}], got {k}")
    if not all(v == v and abs(v) != float("inf") for v in vals):
        raise ValueError("layer scores must be finite")
    return tuple(sorted(range(len(vals)), key=lambda s: (-vals[s], s))[:k])


# ------------------------------------------------------------------------------------------------- solves
def _square(G: Tensor, idx: Tensor) -> Tensor:
    return G[idx[:, None], idx[None, :]]


def ridge_from_moments(m: GroupMoments, x_index: Tensor, target_slot: str, target_layer_pos: int, *, width: int,
                       lam: float, center: bool, intercept: bool, solve_dtype: str,
                       fallbacks: Fallbacks | None = None) -> tuple[Tensor, Tensor | None, Tensor | None]:
    """(W [d_in, width], x_mean | None, y_mean | None) fp32 of one (target layer, slot) from the group moments: centered
    ridge, uncentered, or uncentered + an intercept column (returned as ``y_mean``, lambda on it too)."""
    if center and intercept:
        raise ValueError("the centered map already has an intercept (y_mean); intercept applies to center=False")
    if m.n < 1:
        raise ValueError("no samples were accumulated")
    dev = m.G.device
    idx = x_index.to(dev)
    cols = slice(target_layer_pos * width, (target_layer_pos + 1) * width)
    C = m.C[target_slot]
    if C.shape[1] < cols.stop:
        raise ValueError(f"target layer position {target_layer_pos} x width {width} outside C[{target_slot}] "
                         f"{tuple(C.shape)}")
    n = float(m.n)
    g = _square(m.G, idx)
    c = C[:, cols][idx]
    at = _solve_device(dev, g.numel() + c.numel() + 2 * idx.numel())  # host sums: solve this slice on the GPU
    g, c = g.to(at, non_blocking=True), c.to(at, non_blocking=True)

    def back(t: Tensor) -> Tensor:
        return t if t.device == dev else t.to(dev)

    if center:
        sx, sy = m.xs[idx].to(at), m.ys[target_slot][cols].to(at)
        g = g - torch.outer(sx, sx) / n
        g = 0.5 * (g + g.transpose(0, 1))
        c = c - torch.outer(sx, sy) / n
        coef = solve_spd(g, c, lam, dtype=solve_dtype, fallbacks=fallbacks)
        return back(coef.float()), back((sx / n).float()[None]), back((sy / n).float())
    if intercept:
        xs = m.xs[idx].to(at)
        g = torch.cat([torch.cat([g, xs[:, None]], 1), torch.cat([xs, xs.new_tensor([n])])[None]], 0)
        c = torch.cat([c, m.ys[target_slot][cols][None].to(at)], 0)
        coef = solve_spd(g, c, lam, dtype=solve_dtype, fallbacks=fallbacks).float()
        return back(coef[:-1].contiguous()), None, back(coef[-1].contiguous())
    return back(solve_spd(g, c, lam, dtype=solve_dtype, fallbacks=fallbacks).float()), None, None


SOLVE_GPU_SHARE = 0.5
"""Largest share of a GPU's free memory one host-resident solve may take there (the slice in float64 plus the
Cholesky factor and workspace, ~3x the slice): beyond it the solve stays on the host."""


def _solve_device(dev: torch.device, elements: int) -> torch.device:
    """Where one ridge solve runs: this process's GPU when the moments sit on the host and the float64 slice fits
    ``SOLVE_GPU_SHARE`` of free memory, else ``dev``. Results return to ``dev``; values agree to float tolerance."""
    if dev.type != "cpu" or not torch.cuda.is_available():
        return dev
    gpu = torch.device("cuda", torch.cuda.current_device())
    free, _total = torch.cuda.mem_get_info(gpu)
    return gpu if 3 * 8 * elements <= SOLVE_GPU_SHARE * free else dev


def insample_sse(m: GroupMoments, x_index: Tensor, target_slot: str, target_layer_pos: int, *, W: Tensor,
                 x_mean: Tensor | None, y_mean: Tensor | None) -> tuple[float, float]:
    """(SSE, sum y^2) float64 of the map on the TRAINING rows, read off the moments without a model run (the overfit
    check). Good to ~1e-3 absolute NRMSE: fine for an overfit check, not for near-exact fits."""
    dev = m.G.device
    f64 = torch.float64
    idx = x_index.to(dev)
    width = W.shape[1]
    cols = slice(target_layer_pos * width, (target_layer_pos + 1) * width)
    g = _square(m.G, idx)
    c = m.C[target_slot][:, cols][idx]
    at = _solve_device(dev, g.numel() + 3 * c.numel())  # host sums: tr(W^T G W) on the GPU
    g, c, w = g.to(at, f64), c.to(at, f64), W.to(at, f64)
    syy = float(m.yy_diag[target_slot][cols].sum())
    sse = syy - 2.0 * float((w * c).sum()) + float(((g @ w) * w).sum())
    b = None if y_mean is None else y_mean.to(at, f64).reshape(-1)
    if x_mean is not None:
        if x_mean.shape[0] != 1:
            raise ValueError("insample_sse: per-head x_mean is not supported")
        shift = x_mean.to(at, f64).reshape(1, -1) @ w
        b = -shift[0] if b is None else b - shift[0]
    if b is not None:
        ys, xs = m.ys[target_slot][cols].to(at, f64), m.xs[idx].to(at, f64)
        sse += -2.0 * float(b @ ys) + 2.0 * float(b @ (xs @ w)) + float(m.n) * float(b @ b)
    return sse, syy


def insample_sse_columns(m: GroupMoments, x_index: Tensor, target_slot: str, target_layer_pos: int, *, W: Tensor,
                         y_mean: Tensor | None) -> tuple[Tensor, Tensor]:
    """(SSE [width], sum y^2 [width]) float64 per output column of :func:`insample_sse`'s map (uncentered); their sums
    equal :func:`insample_sse`'s up to float order."""
    dev = m.G.device
    f64 = torch.float64
    idx = x_index.to(dev)
    width = W.shape[1]
    cols = slice(target_layer_pos * width, (target_layer_pos + 1) * width)
    g = _square(m.G, idx)
    c = m.C[target_slot][:, cols][idx]
    at = _solve_device(dev, g.numel() + 3 * c.numel())
    g, c, w = g.to(at, f64), c.to(at, f64), W.to(at, f64)
    syy = m.yy_diag[target_slot][cols].to(at, f64)
    sse = syy - 2.0 * (w * c).sum(0) + ((g @ w) * w).sum(0)
    if y_mean is not None:
        b = y_mean.to(at, f64).reshape(-1)
        ys, xs = m.ys[target_slot][cols].to(at, f64), m.xs[idx].to(at, f64)
        sse = sse - 2.0 * b * ys + 2.0 * b * (xs @ w) + float(m.n) * b * b
    return sse.cpu(), syy.cpu()


def single_source_r2(m: GroupMoments, target_slot: str, *, source_slot: str, heads: int, lam: float) -> Tensor:
    """[T_layers, S_layers] float64 mean R^2 of each single source layer for each target layer, from per-head same-head
    centered ridges. Needs equal source / target widths and head counts."""
    grp = m.group
    w = grp.widths[grp.slots.index(source_slot)]
    C = m.C[target_slot]
    if C.shape[1] % w:
        raise ValueError(f"same-head probes need equal widths: target {target_slot} columns {C.shape[1]} vs source "
                         f"{source_slot} width {w}")
    lt, ls, d = C.shape[1] // w, len(grp.layers), w // heads
    dev = m.G.device
    n = float(m.n)
    offs = torch.tensor([grp.offset(source_slot, layer) for layer in grp.layers], device=dev)
    idx = offs[:, None, None] + torch.arange(heads, device=dev)[None, :, None] * d + torch.arange(d, device=dev)
    sx = m.xs[idx]                                                                      # [Ls, H, d]
    sxx = m.G[idx[..., :, None], idx[..., None, :]] - sx[..., :, None] * sx[..., None, :] / n
    sxx = 0.5 * (sxx + sxx.transpose(-2, -1))                                           # [Ls, H, d, d]
    eye = torch.eye(d, dtype=torch.float32, device=dev)
    system = sxx.to(torch.float32) + lam * eye
    factor, info = torch.linalg.cholesky_ex(system)
    use_cholesky = bool((info == 0).all().item())
    sy_all = m.ys[target_slot].view(lt, heads, d)
    syy_all = m.yy_diag[target_slot].view(lt, heads, d) - sy_all * sy_all / n
    out = torch.empty((lt, ls), dtype=torch.float64, device=dev)
    hcols = torch.arange(heads, device=dev)[:, None] * d + torch.arange(d, device=dev)  # [H, d]
    for t in range(lt):
        tc = t * w + hcols                                                              # [H, d]
        sxy = C[idx[..., :, None], tc[None, :, None, :]]                                # [Ls, H, d, d]
        sxy = sxy - sx[..., :, None] * sy_all[t][None, :, None, :] / n
        rhs = sxy.to(torch.float32)
        coef = torch.cholesky_solve(rhs, factor) if use_cholesky else _spd(system, rhs)
        b = coef.to(torch.float64)
        syy = syy_all[t]
        sse = syy.unsqueeze(0) - 2.0 * (b * sxy).sum(dim=-2) + ((sxx @ b) * b).sum(dim=-2)   # [Ls, H, d]
        sst = syy.unsqueeze(0).expand_as(sse)
        score = torch.where(sst > 0, 1.0 - sse / sst, torch.where(sse == 0, torch.ones_like(sse),
                                                                  torch.zeros_like(sse)))
        if not bool(torch.isfinite(score).all().item()):
            raise ValueError("computed non-finite R-squared score")
        out[t] = score.mean(dim=(-2, -1))
    return out


# ------------------------------------------------------------------------------------------------- map assembly
def group_for(sources: tuple[str, ...], groups: Sequence[FeatureGroup]) -> FeatureGroup:
    """The feature group holding every slot of a route."""
    for g in groups:
        if all(s in g.slots for s in sources):
            return g
    raise KeyError(f"no feature group holds {sources}")


def build_map(source: Mapping[str, object], receiver: Mapping[str, object], tgt: CacheSpec,
              layers: Sequence[SlotLayerMap]) -> SlotMap:
    """The SlotMap of a stage-1 fit (``meta`` empty: ``kvt/fit.py`` records method, run key and provenance)."""
    return SlotMap(source=source, receiver=receiver, n_target_layers=tgt.n_layers, layers=tuple(layers), meta={})


def fit_layers(m: Moments, route: Routing, groups: Sequence[FeatureGroup], tgt: CacheSpec,
               bands: Callable[[int], tuple[int, ...]], solve: Callable[..., tuple[Tensor, Tensor | None,
                                                                                    Tensor | None]],
               slot_kwargs: Callable[[str], Mapping[str, object]] | None = None) -> list[SlotLayerMap]:
    """Per mapped target slot and layer: the source band (``bands(t)``), the slot-major inputs (plus the group's shared
    blocks) and ``solve(...)`` -> SlotLayerMap."""
    out: list[SlotLayerMap] = []
    for slot in tgt.mapped_slots:
        sources = route[slot.name]
        grp = group_for(sources, groups)
        gm = m.groups[grp.name]
        for pos, t in enumerate(slot.layers):
            band = tuple(grp.layers[i] for i in bands(t))
            inputs = tuple((layer, s) for layer, s in input_order(sources, band)
                           if layer in grp.layers_of(s)) + tuple((SHARED_LAYER, sh) for sh in grp.shared)
            W, xm, ym = solve(gm, grp.index(inputs), slot.name, pos, width=slot.width,
                              **(slot_kwargs(slot.name) if slot_kwargs else {}))
            out.append(SlotLayerMap(target_layer=t, target_slot=slot.name, inputs=inputs, heads=slot.heads, W=W,
                                    x_mean=xm, y_mean=ym))
    return out


def layer_scores(m: Moments, route: Routing, groups: Sequence[FeatureGroup], src: CacheSpec, tgt: CacheSpec, *,
                 lam: float, slots: Sequence[str]) -> dict[int, Tensor]:
    """Per target layer the [S] mean single-source R^2 over the target ``slots``; each slot must route from ONE source
    slot of equal width and head count."""
    rows: dict[int, list[Tensor]] = {}
    for name in slots:
        slot, sources = tgt.slot(name), route[name]
        s_slot = src.slot(sources[0])
        if len(sources) != 1 or (s_slot.width, s_slot.heads) != (slot.width, slot.heads):
            raise ValueError(f"score slot {name!r} cannot be scored: same-head R^2 needs one source slot of equal "
                             f"width and heads (routes from {sources})")
        grp = group_for(sources, groups)
        r2 = single_source_r2(m.groups[grp.name], name, source_slot=sources[0], heads=slot.heads, lam=lam)
        for pos, t in enumerate(slot.layers):
            rows.setdefault(t, []).append(r2[pos])
    return {t: sum(rs[1:], rs[0]) / float(len(rs)) for t, rs in rows.items()}
