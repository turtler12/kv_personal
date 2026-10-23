# pyright: reportMissingImports=false
# pyright: reportUnknownMemberType=false
# pyright: reportUnknownVariableType=false
# pyright: reportUnknownArgumentType=false
"""Fused apply of a LINEAR KV map (opt-in: ``KVT_MAP_FUSED=1``; default off = the per-head eval path).

``kvt.mapper.map_source_cache_to_target_cache`` applies the map per target layer: it re-strips RoPE from every source
layer the target reads (k28: 36 x 28 strips), concatenates the features, broadcasts them over the 8 target heads to
centre them ([batch, 8, T, nu*1024] temporaries) and runs a per-head einsum (N = 128), then RoPEs each layer. That is
memory-bound: ~3x (k2) to ~10x (k28) the FLOP-bound time on an H200.

This path computes the SAME function ``out[t, h] = (x_t - x_mean[t, h]) @ W[t, h] + y_mean[t, h]`` with
  1. the source features gathered ONCE per kind: RoPE-stripped keys / values of the source layers the map reads as
     ``X [batch, T, S, 8*128]`` (strip vectorised over layers for ``QwenRotaryAdapter``, which is layer-independent);
  2. per kind ONE GEMM per token chunk over all target layers:
       * "shared" mode (every target layer reads the same set of source layers, e.g. k28 = all 28): the weight rows of
         each target are permuted to the stacked source order at pack time and the targets' 8 heads are concatenated
         along the columns -> ``X [Tc, S*1024] @ W [S*1024, 36*1024]`` (no gather at all);
       * "gather" mode: ``X[:, idx]`` -> ``[Tc, 36, nu*1024]`` (one copy) and ``bmm`` with ``W [36, nu*1024, 1024]``;
     target layers with fewer source layers than the widest one are padded with zero weight rows (exact: + 0);
  3. B's RoPE applied to all mapped keys in a few vectorised calls.
Weights are cast to the cache dtype exactly as the per-head path casts them (``torch.as_tensor(w, dtype=...)``), the
centring ``x - x_mean`` and the ``+ y_mean`` happen in the cache dtype as before (skipped when the means are all
zero, as in every uncentred KVLingo map; ``x - 0`` and ``y + 0`` are exact). The only difference is the GEMM's
accumulation order/blocking (N = 1024 or 36*1024 instead of 128; in shared mode the K-summation order of reordered
targets), i.e. bf16 output-rounding noise.

Not fused (falls back to the per-head path): artifacts with non-linear ``key_mlp`` / ``value_mlp`` residuals, maps
whose heads of one (target layer, kind) have different ``x_mean`` (centring would differ per head), non-torch caches.

Memory: the per-kind token chunk is sized so the gathered input + GEMM output stay under ``KVT_MAP_FUSED_CHUNK_MB``
(default 1024 MB); the packed weights (bf16: k8 1.2 GB, k28 4.2 GB) are cached per (artifact, device, dtype) in an LRU
of ``KVT_MAP_FUSED_CACHE`` entries (default 4; ``clear_fused_cache()`` drops them).
"""

from __future__ import annotations

import os
import sys
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from .mapper import (
    CacheLayer,
    NegativeControl,
    TransferMapArtifact,
    _call_rope,
    _default_positions,
    _is_torch_tensor,
    apply_negative_control,
    map_source_cache_to_target_cache,
    normalise_cache_layers,
)

ENV_FUSED = "KVT_MAP_FUSED"


def fused_enabled() -> bool:
    return os.environ.get(ENV_FUSED, "0") == "1"


@dataclass(frozen=True, slots=True)
class _KindPack:
    weights: Any  # shared: [F, n_t * N]; gather: [n_t, F, N]   (N = target kv heads * head_dim, head-major columns)
    x_mean: Any | None  # shared: [F]; gather: [n_t, F]; None = all zero
    y_mean: Any | None  # shared: [n_t * N]; gather: [n_t, N]; None = all zero


@dataclass(frozen=True, slots=True)
class FusedLinearMapper:
    """Device-resident stacked weights of a linear map, for ``map_source_cache_to_target_cache_fused``."""

    target_layers: tuple[int, ...]  # sorted, = the order of the returned cache layers
    source_layers: tuple[int, ...]  # the stacked source slots (ascending)
    gather_index: Any | None  # [n_t * nu] long slot index per (target, block); None = shared mode
    nu: int  # feature blocks per target (shared mode: = len(source_layers))
    key: _KindPack
    value: _KindPack
    source_kv_heads: int
    target_kv_heads: int
    head_dim: int

    @property
    def mode(self) -> str:
        return "shared" if self.gather_index is None else "gather"

    @property
    def resident_bytes(self) -> int:
        ts = [t for p in (self.key, self.value) for t in (p.weights, p.x_mean, p.y_mean) if t is not None]
        return sum(int(t.numel() * t.element_size()) for t in ts)


class NotFusable(ValueError):
    pass


def pack_fused_mapper(artifact: TransferMapArtifact, *, device: Any, dtype: Any) -> FusedLinearMapper:
    """Stack a linear artifact's head maps for the fused apply (raises ``NotFusable`` with the reason)."""
    import torch

    if not artifact.layer_maps:
        raise NotFusable("artifact has no layer maps")
    if artifact.has_mlp:
        raise NotFusable("artifact has non-linear (mlp) residuals")
    if artifact.has_embedding_residual:
        raise NotFusable("artifact has token-embedding-conditioned residuals")
    device = torch.device(device)
    lms = sorted(artifact.layer_maps, key=lambda lm: lm.target_layer)
    n_t = len(lms)
    n_kv = lms[0].kv_heads
    hd = artifact.head_dim
    fh = artifact.source_kv_heads * hd  # features per source layer
    N = n_kv * hd
    if any(lm.kv_heads != n_kv for lm in lms):
        raise NotFusable("target layers have different kv head counts")
    src = tuple(sorted({s for lm in lms for s in lm.source_layers}))
    slot = {s: i for i, s in enumerate(src)}
    shared = all(len(lm.source_layers) == len(src) for lm in lms)  # every target reads every stacked source layer
    nu = len(src) if shared else max(len(lm.source_layers) for lm in lms)
    F = nu * fh

    def head_tensor(x: Any) -> Any:  # the per-head path's cast: torch.as_tensor(x, dtype=features.dtype) on device
        return torch.as_tensor(x, device=device, dtype=dtype)

    def kind_pack(kind: str) -> _KindPack:
        # shared: [F, n_t, N] (= the [F, n_t * N] GEMM operand); gather: [n_t, F, N] (the bmm operand)
        W = torch.zeros((F, n_t, N) if shared else (n_t, F, N), device=device, dtype=dtype)
        Wt = W.permute(1, 0, 2) if shared else W  # [n_t, F, N] view either way
        xm = torch.zeros((n_t, F), device=device, dtype=dtype)
        ym = torch.zeros((n_t, N), device=device, dtype=dtype)
        for t, lm in enumerate(lms):
            maps = lm.key_maps if kind == "key" else lm.value_maps
            if len(maps) != n_kv:
                raise NotFusable(f"target layer {lm.target_layer} {kind}: {len(maps)} heads")
            x0 = head_tensor(maps[0].x_mean)
            for h, hm in enumerate(maps):
                if not torch.equal(head_tensor(hm.x_mean), x0):
                    raise NotFusable(f"target layer {lm.target_layer} {kind}: heads have different x_mean")
                w = head_tensor(hm.weights)
                if tuple(w.shape) != (len(lm.source_layers) * fh, hd):
                    raise NotFusable(f"target layer {lm.target_layer} {kind} head {h}: weight shape {tuple(w.shape)}")
                for j, s in enumerate(lm.source_layers):
                    b = slot[s] if shared else j  # shared: rows permuted to the stacked source order
                    Wt[t, b * fh:(b + 1) * fh, h * hd:(h + 1) * hd] = w[j * fh:(j + 1) * fh]
                ym[t, h * hd:(h + 1) * hd] = head_tensor(hm.y_mean)
            for j, s in enumerate(lm.source_layers):
                b = slot[s] if shared else j
                xm[t, b * fh:(b + 1) * fh] = x0[j * fh:(j + 1) * fh]
        x_zero = not bool(xm.any())
        y_zero = not bool(ym.any())
        if shared:
            if not x_zero and not bool((xm == xm[0:1]).all()):
                raise NotFusable(f"{kind}: x_mean of a source layer differs across target layers (shared mode)")
            return _KindPack(weights=W.view(F, n_t * N), x_mean=None if x_zero else xm[0].contiguous(),
                             y_mean=None if y_zero else ym.reshape(-1).contiguous())
        return _KindPack(weights=W, x_mean=None if x_zero else xm, y_mean=None if y_zero else ym)

    with torch.no_grad():
        kp = kind_pack("key")
        vp = kind_pack("value")
        gidx = None
        if not shared:
            rows = []
            for lm in lms:
                idx = [slot[s] for s in lm.source_layers]
                rows.extend(idx + [0] * (nu - len(idx)))  # padded blocks have zero weights and zero x_mean
            gidx = torch.tensor(rows, device=device, dtype=torch.long)
    return FusedLinearMapper(target_layers=tuple(lm.target_layer for lm in lms), source_layers=src,
                             gather_index=gidx, nu=nu, key=kp, value=vp, source_kv_heads=artifact.source_kv_heads,
                             target_kv_heads=n_kv, head_dim=hd)


# ---------------------------------------------------------------------------------------------- packed-weight cache
_CACHE: OrderedDict[tuple[int, str, str], tuple[Any, FusedLinearMapper | str]] = OrderedDict()


def clear_fused_cache() -> None:
    _CACHE.clear()


def get_fused(artifact: TransferMapArtifact, *, device: Any, dtype: Any) -> FusedLinearMapper | str:
    """The packed fused map of ``artifact`` (LRU-cached; the cache holds a reference to the artifact so its id stays
    unique), or the reason it cannot be fused."""
    key = (id(artifact), str(device), str(dtype))
    hit = _CACHE.get(key)
    if hit is not None and hit[0] is artifact:
        _CACHE.move_to_end(key)
        return hit[1]
    try:
        packed: FusedLinearMapper | str = pack_fused_mapper(artifact, device=device, dtype=dtype)
    except NotFusable as exc:
        packed = str(exc)
        print(f"[map_fused] not fused ({exc}); using the per-head path", file=sys.stderr, flush=True)
    _CACHE[key] = (artifact, packed)
    cap = max(1, int(os.environ.get("KVT_MAP_FUSED_CACHE", "4")))
    while len(_CACHE) > cap:
        _CACHE.popitem(last=False)
    return packed


# ---------------------------------------------------------------------------------------------- apply
def _layer_independent(rope: Any) -> bool:
    from .modeling import QwenRotaryAdapter

    return isinstance(rope, QwenRotaryAdapter)


def _groups(n: int, per_item_bytes: int, budget: int) -> list[tuple[int, int]]:
    g = max(1, min(n, budget // max(1, per_item_bytes)))
    return [(i, min(n, i + g)) for i in range(0, n, g)]


def _source_features(layers: Sequence[CacheLayer], fused: FusedLinearMapper, kind: str, positions: Any,
                     source_rope: Any | None, budget: int) -> Any:
    """``[batch, T, S, source_kv_heads * head_dim]`` stacked source features (keys RoPE-stripped)."""
    import torch

    t0 = layers[fused.source_layers[0]].keys
    B, H, T, D = (int(x) for x in t0.shape)
    S = len(fused.source_layers)
    X = torch.empty((B, T, S, H, D), device=t0.device, dtype=t0.dtype)
    get = (lambda s: layers[s].keys) if kind == "key" else (lambda s: layers[s].values)
    strip = kind == "key" and source_rope is not None
    if strip and _layer_independent(source_rope):
        for a, b in _groups(S, 6 * H * T * D * t0.element_size(), budget):
            grp = torch.cat([get(s) for s in fused.source_layers[a:b]], dim=1)  # [B, (b-a)*H, T, D]
            st = source_rope.strip_keys(grp, positions)
            X[:, :, a:b] = st.view(B, b - a, H, T, D).permute(0, 3, 1, 2, 4)
            del grp, st
    else:
        for i, s in enumerate(fused.source_layers):
            x = get(s)
            if strip:
                x = _call_rope(source_rope, "strip", x, positions, s)
            X[:, :, i] = x.permute(0, 2, 1, 3)
    return X.view(B, T, S, H * D)


def _apply_kind(X: Any, fused: FusedLinearMapper, pack: _KindPack, budget: int) -> Any:
    """``[batch, n_t, n_kv, T, head_dim]`` mapped tensor of one kind."""
    import torch

    B, T, S, fh = (int(x) for x in X.shape)
    n_t, n_kv, hd = len(fused.target_layers), fused.target_kv_heads, fused.head_dim
    N = n_kv * hd
    F = fused.nu * fh
    es = X.element_size()
    out = torch.empty((B, n_t, n_kv, T, hd), device=X.device, dtype=X.dtype)
    if fused.gather_index is None:
        per_tok = (n_t * N + (F if pack.x_mean is not None else 0)) * es
    else:
        per_tok = (n_t * F + n_t * N) * es
    chunk = max(128, budget // per_tok)
    for b in range(B):
        for s in range(0, T, chunk):
            e = min(T, s + chunk)
            tc = e - s
            xc = X[b, s:e]  # [tc, S, fh] contiguous
            if fused.gather_index is None:
                x2 = xc.reshape(tc, F)
                if pack.x_mean is not None:
                    x2 = x2 - pack.x_mean
                y = x2 @ pack.weights  # [tc, n_t * N]
                if pack.y_mean is not None:
                    y.add_(pack.y_mean)
                out[b, :, :, s:e] = y.view(tc, n_t, n_kv, hd).permute(1, 2, 0, 3)
            else:
                g = xc.index_select(1, fused.gather_index).view(tc, n_t, F)
                if pack.x_mean is not None:
                    g.sub_(pack.x_mean)
                y = torch.bmm(g.transpose(0, 1), pack.weights)  # [n_t, tc, N]
                if pack.y_mean is not None:
                    y.add_(pack.y_mean[:, None, :])
                out[b, :, :, s:e] = y.view(n_t, tc, n_kv, hd).permute(0, 2, 1, 3)
            del xc, y
    return out


def map_source_cache_to_target_cache_fused(
    source_cache: Any,
    fused: FusedLinearMapper,
    *,
    positions: Any | None = None,
    source_rope: Any | None = None,
    target_rope: Any | None = None,
    negative_control: NegativeControl = "none",
) -> tuple[CacheLayer, ...]:
    """``map_source_cache_to_target_cache`` for a packed linear map (same arguments, same output layout: one
    ``CacheLayer`` [batch, n_kv, T, head_dim] per target layer in ascending target order)."""
    import torch

    layers = normalise_cache_layers(source_cache)
    if not layers:
        raise ValueError("source_cache must contain at least one layer")
    if fused.source_layers[-1] >= len(layers):
        raise ValueError(f"source layer {fused.source_layers[-1]} is not present in cache")
    k0 = layers[0].keys
    if not _is_torch_tensor(k0):
        raise TypeError("the fused map needs torch cache tensors")
    for s in fused.source_layers:
        for x in (layers[s].keys, layers[s].values):
            if x.ndim != 4 or int(x.shape[1]) != fused.source_kv_heads or int(x.shape[3]) != fused.head_dim:
                raise ValueError(f"cache tensor shape mismatch at source layer {s}: {tuple(x.shape)}")
    if fused.key.weights.device != k0.device or fused.key.weights.dtype != k0.dtype:
        raise ValueError(f"cache {k0.device}/{k0.dtype} vs fused map {fused.key.weights.device}/"
                         f"{fused.key.weights.dtype}")
    positions = positions if positions is not None else _default_positions(k0)
    budget = int(float(os.environ.get("KVT_MAP_FUSED_CHUNK_MB", "1024")) * 2**20)
    n_t = len(fused.target_layers)
    with torch.no_grad():
        Xk = _source_features(layers, fused, "key", positions, source_rope, budget)
        keys = _apply_kind(Xk, fused, fused.key, budget)
        del Xk
        Xv = _source_features(layers, fused, "value", positions, None, budget)
        values = _apply_kind(Xv, fused, fused.value, budget)
        del Xv
        if target_rope is not None:
            B, _, n_kv, T, hd = (int(x) for x in keys.shape)
            if _layer_independent(target_rope):
                for a, b in _groups(n_t, 6 * B * n_kv * T * hd * keys.element_size(), budget):
                    grp = keys[:, a:b].reshape(B, (b - a) * n_kv, T, hd)
                    keys[:, a:b] = target_rope.apply_keys(grp, positions).view(B, b - a, n_kv, T, hd)
                    del grp
            else:
                for i, t in enumerate(fused.target_layers):
                    keys[:, i] = _call_rope(target_rope, "apply", keys[:, i], positions, t)
    result = tuple(CacheLayer(keys=keys[:, i], values=values[:, i]) for i in range(n_t))
    if negative_control != "none":
        return apply_negative_control(result, negative_control)
    return result


def map_cache(
    source_cache: Any,
    artifact: TransferMapArtifact,
    *,
    positions: Any | None = None,
    source_rope: Any | None = None,
    target_rope: Any | None = None,
    negative_control: NegativeControl = "none",
    fused: bool | None = None,
    layer_devices: Any | None = None,
    source_embeddings: Any | None = None,
) -> tuple[CacheLayer, ...]:
    """The eval path's map apply: the fused path when ``fused`` (default: ``KVT_MAP_FUSED=1``) and the artifact is
    fusable, else ``kvt.mapper.map_source_cache_to_target_cache`` (unchanged)."""
    use = fused_enabled() if fused is None else fused
    if layer_devices is not None:
        use = False  # the per-layer mapper routes completed layers without a monolithic target cache
    if artifact.has_embedding_residual:
        use = False
    if use:
        layers = normalise_cache_layers(source_cache)
        if layers and _is_torch_tensor(layers[0].keys):
            k0 = layers[0].keys
            packed = get_fused(artifact, device=k0.device, dtype=k0.dtype)
            if isinstance(packed, FusedLinearMapper):
                return map_source_cache_to_target_cache_fused(
                    layers, packed, positions=positions, source_rope=source_rope, target_rope=target_rope,
                    negative_control=negative_control)
        source_cache = layers
    return map_source_cache_to_target_cache(source_cache, artifact, positions=positions, source_rope=source_rope,
                                            target_rope=target_rope, negative_control=negative_control,
                                            layer_devices=layer_devices, source_embeddings=source_embeddings)
