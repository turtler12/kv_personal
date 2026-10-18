"""Streamed float64 sufficient statistics of a (source, target) capture pair -- the shared input of every stage-1
closed-form fit (ridge layer scoring + ridge fits for every k, the KVLingo relative-depth base, HeteroFold Recolor).

Every one of those fits depends on the captures ONLY through first and second moments of the row features, so one
pass over the captures (row chunks streamed to the GPU) replaces moving the whole capture (0.3-0.5 TB at 32k on the
big pairs) onto the GPU or fitting on the CPU for hours. Per cache kind (K or V) one :class:`MomentAccumulator`
holds, in float64 on its device:

* the FULL source Gram over all source layers ``[p, p]`` (p = source layers x source kv heads x head_dim),
* the cross moments with every target layer ``[p, q]`` (q = target layers x target kv heads x head_dim),
* the block-diagonal target moments ``[target layers, b, b]`` (b = target kv heads x head_dim; one joint all-head block per
  target layer -- all Recolor and the per-head scorer need),
* the feature sums and the row count N,

all accumulated around a fixed shift (the first chunk's mean, as :func:`kvt.moment_match.streamed_recolor_moments`
does) so the one-pass covariance has no catastrophic cancellation. Feature order is ``(layer, head, dim)`` -- exactly
the design layout of :func:`kvt.mapper._build_float32_design` (selected layers concatenated, each ``heads*dim`` in
head-major order) and the response layout of :func:`kvt.mapper._fit_kind`, so sub-blocks indexed in a selected
layer order ARE the designs the full-tensor fits build.

Sizes (float64, K+V): 1.7B->8B ~31 GB, 8B->32B ~62 GB (+ row-chunk buffers). Fits read off the statistics:
``kvt.layer_selection.score_layer_matrix_from_moments``, ``kvt.ridge.ridge_from_moments``,
``kvt.mapper.fit_transfer_map_from_moments`` / ``fit_heterofold_map_from_moments`` and
``kvt.distill.fit_relative_depth_base(moments=...)``. They equal the full-tensor fits to floating-point tolerance
(tests/kvt/test_suffstats.py states the tolerances); they are not bitwise equal (the second moments are summed in
float64 instead of float32 -- more accurate).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

SCHEME = "suffstats-fp64-v1"  # provenance tag of every fit read off these statistics (base-cache key, metadata)


@dataclass(frozen=True, slots=True)
class Moments:
    """Second moments of one (selected source features, one target layer) block, float64, UNNORMALIZED (sums over
    the N rows). ``centered=True``: e.g. ``xx = sum (x - x_mean)(x - x_mean)^T``; ``centered=False``: raw,
    ``xx = sum x x^T``. ``x_mean`` / ``y_mean`` are the true feature means either way."""

    x_mean: Any
    y_mean: Any
    xx: Any
    xy: Any
    yy: Any
    n: int
    centered: bool


class MomentAccumulator:
    """float64 sufficient statistics of one cache kind over paired source/target rows (see the module docstring).

    ``update(src_chunk, tgt_chunk)`` takes row chunks shaped ``[source layers, source kv heads, rows, head_dim]`` and
    ``[target layers, target kv heads, rows, head_dim]`` (any float dtype; moved to the accumulator's device).
    ``kv_heads`` = both sides' KV head count (every Qwen3 pair); ``source_kv_heads`` / ``target_kv_heads`` when they
    differ (e.g. ERNIE 2 -> 4)."""

    def __init__(self, *, source_layers: int, target_layers: int, source_dim: int, target_dim: int, device: Any,
                 kv_heads: int | None = None, source_kv_heads: int | None = None,
                 target_kv_heads: int | None = None) -> None:
        import torch

        self.source_layers, self.target_layers = int(source_layers), int(target_layers)
        self.source_kv_heads, self.target_kv_heads = _kv_heads(kv_heads, source_kv_heads, target_kv_heads)
        self.source_dim, self.target_dim = int(source_dim), int(target_dim)
        self.src_block = self.source_kv_heads * self.source_dim  # features per source layer
        self.tgt_block = self.target_kv_heads * self.target_dim  # features per target layer
        self.p = self.source_layers * self.src_block
        self.q = self.target_layers * self.tgt_block
        self.device = torch.device(device)
        f64 = dict(dtype=torch.float64, device=self.device)
        self.gxx = torch.zeros((self.p, self.p), **f64)
        self.gxy = torch.zeros((self.p, self.q), **f64)
        self.gyy = torch.zeros((self.target_layers, self.tgt_block, self.tgt_block), **f64)
        self.sum_x = torch.zeros(self.p, **f64)
        self.sum_y = torch.zeros(self.q, **f64)
        self.shift_x: Any = None
        self.shift_y: Any = None
        self.n = 0

    @classmethod
    def like(cls, source: Any, target: Any, *, device: Any) -> "MomentAccumulator":
        """Accumulator for captures shaped ``[layers, batch, kv heads, seq, head_dim]``."""
        if source.ndim != 5 or target.ndim != 5:
            raise ValueError("captures must be [layers, batch, kv heads, seq, head_dim]")
        if (source.shape[1], source.shape[3]) != (target.shape[1], target.shape[3]):
            raise ValueError("source and target batch and sequence axes must match")
        return cls(source_layers=source.shape[0], target_layers=target.shape[0], source_kv_heads=source.shape[2],
                   target_kv_heads=target.shape[2], source_dim=source.shape[4], target_dim=target.shape[4],
                   device=device)

    @property
    def kv_heads(self) -> int:
        """The shared KV head count (only defined when source and target have the same number)."""
        if self.source_kv_heads != self.target_kv_heads:
            raise ValueError(f"source ({self.source_kv_heads}) and target ({self.target_kv_heads}) KV head counts "
                             f"differ: use source_kv_heads / target_kv_heads")
        return self.source_kv_heads

    @staticmethod
    def bytes_for(*, source_layers: int, target_layers: int, source_dim: int, target_dim: int,
                  kv_heads: int | None = None, source_kv_heads: int | None = None,
                  target_kv_heads: int | None = None) -> int:
        hs, ht = _kv_heads(kv_heads, source_kv_heads, target_kv_heads)
        p, q, b = source_layers * hs * source_dim, target_layers * ht * target_dim, ht * target_dim
        return 8 * (p * p + p * q + target_layers * b * b + p + q)

    def update(self, src_chunk: Any, tgt_chunk: Any) -> None:
        import torch

        if src_chunk.ndim != 4 or tgt_chunk.ndim != 4:
            raise ValueError("chunks must be [layers, kv heads, rows, head_dim]")
        rows = int(src_chunk.shape[2])
        if int(tgt_chunk.shape[2]) != rows:
            raise ValueError("source and target chunks must have the same row count")
        if rows == 0:
            return
        if (tuple(src_chunk.shape[:2]), int(src_chunk.shape[3])) != ((self.source_layers, self.source_kv_heads),
                                                                      self.source_dim):
            raise ValueError(f"source chunk shape {tuple(src_chunk.shape)} does not match the accumulator")
        if (tuple(tgt_chunk.shape[:2]), int(tgt_chunk.shape[3])) != ((self.target_layers, self.target_kv_heads),
                                                                      self.target_dim):
            raise ValueError(f"target chunk shape {tuple(tgt_chunk.shape)} does not match the accumulator")
        src = src_chunk.to(device=self.device)
        tgt = tgt_chunk.to(device=self.device)
        # chunked finiteness (exact; never a full-capture boolean temporary)
        if not bool(torch.isfinite(src).all().item()) or not bool(torch.isfinite(tgt).all().item()):
            raise ValueError("captures contain non-finite values")
        x = src.permute(2, 0, 1, 3).reshape(rows, self.p).to(torch.float64)
        y = tgt.permute(2, 0, 1, 3).reshape(rows, self.q).to(torch.float64)
        del src, tgt
        if self.shift_x is None:
            self.shift_x, self.shift_y = x.mean(dim=0), y.mean(dim=0)
        x.sub_(self.shift_x)
        y.sub_(self.shift_y)
        self.sum_x += x.sum(dim=0)
        self.sum_y += y.sum(dim=0)
        self.gxx.addmm_(x.transpose(0, 1), x)
        self.gxy.addmm_(x.transpose(0, 1), y)
        yb = y.view(rows, self.target_layers, self.tgt_block).permute(1, 2, 0)  # [Lt, b, rows]
        self.gyy.baddbmm_(yb, yb.transpose(1, 2))
        self.n += rows

    # ---- read-off -------------------------------------------------------------------------------------------
    def _check(self) -> None:
        if self.n == 0:
            raise ValueError("no rows were accumulated")

    def source_index(self, layers: Sequence[int]) -> Any:
        """Feature indices of ``layers`` in the GIVEN order (the design column order of the full-tensor fits)."""
        import torch

        if not layers:
            raise ValueError("layers must not be empty")
        for layer in layers:
            if not 0 <= int(layer) < self.source_layers:
                raise ValueError(f"source layer {layer} out of range")
        return torch.cat([torch.arange(int(s) * self.src_block, (int(s) + 1) * self.src_block)
                          for s in layers]).to(self.device)

    def blocks(self, source_layers: Sequence[int], target_layer: int, *, center: bool = True) -> Moments:
        """Moments of the design built from ``source_layers`` (in that order) against target layer ``target_layer``."""
        import torch

        self._check()
        if not 0 <= int(target_layer) < self.target_layers:
            raise ValueError(f"target layer {target_layer} out of range")
        ix = self.source_index(source_layers)
        ty = slice(int(target_layer) * self.tgt_block, (int(target_layer) + 1) * self.tgt_block)
        n = float(self.n)
        sx, sy = self.sum_x.index_select(0, ix), self.sum_y[ty]
        # centered = shifted Gram - s s^T / N (the shift cancels; it keeps s small -> no cancellation)
        xx = self.gxx.index_select(0, ix).index_select(1, ix) - torch.outer(sx, sx) / n
        xy = self.gxy.index_select(0, ix)[:, ty] - torch.outer(sx, sy) / n
        yy = self.gyy[int(target_layer)] - torch.outer(sy, sy) / n
        xx = 0.5 * (xx + xx.transpose(0, 1))  # exact symmetry (Cholesky / eigh)
        yy = 0.5 * (yy + yy.transpose(0, 1))
        x_mean = self.shift_x.index_select(0, ix) + sx / n
        y_mean = self.shift_y[ty] + sy / n
        if not center:  # raw second moments: sum x x^T = centered + N mean mean^T
            xx = xx + n * torch.outer(x_mean, x_mean)
            xy = xy + n * torch.outer(x_mean, y_mean)
            yy = yy + n * torch.outer(y_mean, y_mean)
        return Moments(x_mean=x_mean, y_mean=y_mean, xx=xx, xy=xy, yy=yy, n=self.n, centered=center)

    def same_head_blocks(self) -> tuple[Any, Any, Any, Any]:
        """Centered same-head statistics for the layer scorer, float64:
        ``(Sxx [Ls, H, d, d], Sxy [Lt, Ls, H, d, dt], Syy_diag [Lt, H, dt], n)`` where head ``h`` of source layer
        ``s`` is paired with head ``h`` of target layer ``t`` (the probes of
        :func:`kvt.layer_selection.score_source_target_layer_matrix`)."""
        import torch

        self._check()
        if self.source_kv_heads != self.target_kv_heads:
            raise ValueError(f"same-head layer scoring pairs source head h with target head h: needs equal KV head "
                             f"counts, got {self.source_kv_heads} -> {self.target_kv_heads}")
        ls, lt, h, d, dt = self.source_layers, self.target_layers, self.kv_heads, self.source_dim, self.target_dim
        n = float(self.n)
        sx = self.sum_x.view(ls, h, d)
        sy = self.sum_y.view(lt, h, dt)
        g = self.gxx.view(ls * h, d, ls * h, d)
        sxx = torch.diagonal(g, dim1=0, dim2=2).permute(2, 0, 1).reshape(ls, h, d, d)
        sxx = sxx - sx.unsqueeze(-1) * sx.unsqueeze(-2) / n
        sxx = 0.5 * (sxx + sxx.transpose(-2, -1))
        c = self.gxy.view(ls, h, d, lt, h, dt)
        sxy = torch.diagonal(c, dim1=1, dim2=4)  # [ls, d, lt, dt, h]
        sxy = sxy.permute(2, 0, 4, 1, 3)  # [lt, ls, h, d, dt]
        sxy = sxy - sx.view(1, ls, h, d, 1) * sy.view(lt, 1, h, 1, dt) / n
        syy = torch.diagonal(self.gyy, dim1=1, dim2=2).view(lt, h, dt) - sy * sy / n
        return sxx, sxy, syy, self.n


def _kv_heads(kv_heads: int | None, source_kv_heads: int | None, target_kv_heads: int | None) -> tuple[int, int]:
    """(source, target) KV head counts from either the shared ``kv_heads`` or both explicit counts."""
    if kv_heads is not None:
        if source_kv_heads is not None or target_kv_heads is not None:
            raise ValueError("pass kv_heads OR source_kv_heads/target_kv_heads, not both")
        return int(kv_heads), int(kv_heads)
    if source_kv_heads is None or target_kv_heads is None:
        raise ValueError("kv_heads (shared) or both source_kv_heads and target_kv_heads are required")
    return int(source_kv_heads), int(target_kv_heads)


def accumulate_moments(source: Any, target: Any, *, device: Any, chunk_rows: int = 4096) -> MomentAccumulator:
    """One :class:`MomentAccumulator` over paired captures ``[layers, batch, kv heads, seq, head_dim]`` (host RAM,
    a memmapped capture-store tensor, or a device tensor); rows are streamed to ``device`` ``chunk_rows`` at a time,
    so nothing beyond the statistics and one chunk ever lives on the device."""

    if chunk_rows <= 0:
        raise ValueError("chunk_rows must be positive")
    acc = MomentAccumulator.like(source, target, device=device)
    _layers, batch, _heads, seq, _dim = source.shape
    for b in range(int(batch)):
        for start in range(0, int(seq), chunk_rows):
            stop = min(start + chunk_rows, int(seq))
            acc.update(source[:, b, :, start:stop, :], target[:, b, :, start:stop, :])
    return acc


def accumulate_kv_moments(src_k: Any, src_v: Any, tgt_k: Any, tgt_v: Any, *, device: Any,
                          chunk_rows: int = 4096) -> tuple[MomentAccumulator, MomentAccumulator]:
    """(K, V) accumulators of a capture pair: one streaming pass per kind (K first, then V)."""
    if src_k.shape != src_v.shape or tgt_k.shape != tgt_v.shape:
        raise ValueError("key and value capture shapes differ")
    acc_k = accumulate_moments(src_k, tgt_k, device=device, chunk_rows=chunk_rows)
    acc_v = accumulate_moments(src_v, tgt_v, device=device, chunk_rows=chunk_rows)
    return acc_k, acc_v
