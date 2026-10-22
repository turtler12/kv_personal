"""MomentAccumulator: nu-free float64 sufficient statistics of paired (source, receiver) slot features over routed
feature groups, checkpointable mid-pass; the stats safetensors format (SCHEMAS.md section 5); the moments-device
choice (``SpeedConfig.moments_device``).

Per feature group g (``kvt.stats.base`` layout: slot-major, then layer) and per target slot s it feeds (the group of
``route[s]``), over every accumulated sample x (group features) and y (s over its target layers, layer-major):
``G = sum x x^T``, ``xs = sum x``, ``C[s] = sum x y^T``, ``ys[s] = sum y``, ``yy_diag[s] = sum y^2`` and, with
``target_cov`` (Recolor), ``yy_block[s][l] = sum y_l y_l^T`` per target layer. Raw (uncentered) sums, as the GLM
moments (``~/kvt_ref/kvt/glm5_map.py`` ``Moments``) were, so migrated GLM moments extend and every fit (centered or
not) reads them off. Features are rounded to bf16 (the old captures stored bf16; ``glm5_map.cache_features`` rounded
the stripped keys). Each chunk of ``CHUNK_ROWS`` rows runs its products as bf16 tensor-core GEMMs with fp32
accumulation (``kvt.gemm.mm32``, on the features' GPU even when the sums live on the host) and adds them into the
float64 sums: bf16 x bf16 products are exact in fp32, so only the fp32 sum over one chunk rounds (~2e-6 relative to
the raw sums, averaging down over docs). A centered solve subtracts ``outer(sx, sx) / n`` from the raw G, which
amplifies that error by about (mean / std)^2 on channels whose mean dominates; it stays float-level over 200+ docs. The
vector sums are float64 reductions of the exact values.

Layout (:class:`MomentPlan`, :func:`plan_for`; placement only, the float64 sums agree to float tolerance): the product
matrices (``G``, ``C``, ``yy_block``) are cut into column / target-layer pieces spread over devices and tensor-parallel
ranks (``SpeedConfig.moments_shard``), so sums that do not fit one GPU stay on GPUs (each rank its share) instead of
the host. Pieces left on the host take the staged path (:class:`MomentAccumulator`): the products of up to
``SpeedConfig.moments_batch_docs`` docs are summed in float64 on the GPU block by block, copied into a reused
page-locked buffer and added float64 + float64 on a worker thread. The original host path copied every doc's fp32
products into fresh pageable memory and added them with an fp32 -> fp64 promotion (a fresh float64 temporary): ~60 s
per 32k doc of Qwen3.5-2B -> 27B (158 GB of sums) with the GPU idle. The stats file is unchanged: :meth:`gather`
assembles the whole tensors.
"""

from __future__ import annotations

import functools
import json
import math
from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from kvt.config.keys import canonical_json, plain, stats_key
from kvt.config.schema import GlobalsConfig, ModelSpec, SpeedConfig
from kvt.gemm import mm32
from kvt.models.base import CacheSpec, Routing, Slots
from kvt.models.placement import free_bytes
from kvt.stats.base import MOMENTS_SCHEME, FeatureGroup, GroupMoments, Moments
from kvt.store.atomic import parse_safetensors, read_bytes, save_safetensors_atomic

STATS_FORMAT = "kvt-stats-v2"
CHUNK_ROWS = 4096          # samples per accumulation GEMM (bounds the fp32 rounding of one partial sum)
PRODUCT_BLOCK_BYTES = 2 << 30   # one fp32 product block when whole products do not fit (:func:`product_columns`)


def round_features(t: Tensor) -> Tensor:
    """The stage-1 feature rounding: slot features are bf16 numbers before any float64 sum (see module doc)."""
    return t.to(torch.bfloat16)


def features(slots: Slots, blocks: Iterable[tuple[str, int]], rows: slice, device: torch.device) -> Tensor:
    """[rows, sum of widths] bf16 (rounded) features of the (slot, layer) ``blocks`` in order, on ``device``
    (``[B, T, w]`` per layer flattened to B*T rows). A group's blocks are slot-major then layer (``FeatureGroup``
    layout); a target slot's are its layers."""
    parts = []
    for slot, layer in blocks:
        per = slots.get(slot)
        t = None if per is None else per[layer]
        if t is None:
            raise KeyError(f"slots lack {slot!r} on layer {layer}")
        parts.append(round_features(t.reshape(-1, t.shape[-1])[rows]).to(device))
    return torch.cat(parts, dim=-1)


def _first(slots: Slots) -> Tensor:
    for per in slots.values():
        for t in per:
            if t is not None:
                return t
    raise ValueError("empty slots")


def n_rows(slots: Slots) -> int:
    """Samples (B * T) of one doc's slots."""
    t = _first(slots)
    return int(t.shape[0] * t.shape[1])


def feeds(route: Routing, groups: tuple[FeatureGroup, ...]) -> dict[str, list[str]]:
    """Group name -> the target slots it feeds (route order); every route must lie inside one group."""
    out: dict[str, list[str]] = {g.name: [] for g in groups}
    for slot, sources in route.items():
        owner = [g for g in groups if all(s in g.slots for s in sources)]
        if len(owner) != 1:
            raise ValueError(f"route {slot} <- {sources} is not inside exactly one feature group")
        out[owner[0].name].append(slot)
    return out


def accumulator_bytes(groups: tuple[FeatureGroup, ...], route: Routing, tgt: CacheSpec, *, target_cov: bool) -> int:
    """float64 bytes of a :class:`MomentAccumulator` (``moments_device`` sizing)."""
    total = 0
    fed = feeds(route, groups)
    for g in groups:
        d = g.n_features
        total += d * d + d
        for s in fed[g.name]:
            sl = tgt.slot(s)
            q = len(sl.layers) * sl.width
            total += d * q + 2 * q + (len(sl.layers) * sl.width * sl.width if target_cov else 0)
    return 8 * total


def product_bytes(groups: tuple[FeatureGroup, ...], route: Routing, tgt: CacheSpec) -> int:
    """fp32 bytes of the largest per-chunk product :meth:`MomentAccumulator.add` allocates whole (``G`` = d x d or one
    target slot's ``C`` = d x q; the per-layer ``yy_block`` products are small)."""
    fed = feeds(route, groups)
    out = 0
    for g in groups:
        d = g.n_features
        qs = [len(tgt.slot(s).layers) * tgt.slot(s).width for s in fed[g.name]]
        out = max(out, 4 * d * max([d, *qs]))
    return out


def product_columns(device: torch.device, need_bytes: int, peak_bytes: int, max_features: int, *,
                    headroom: float = 0.8) -> int | None:
    """Columns per product block of :meth:`MomentAccumulator.add` (``cols``): None (whole products, as always) unless
    the sums sit on a CUDA device where the sums (``need_bytes``) plus the largest whole fp32 product
    (``peak_bytes``, :func:`product_bytes`) exceed ``headroom`` of its free memory; then a multiple of 1024 columns
    with a ``PRODUCT_BLOCK_BYTES`` product of ``max_features`` rows. Ministral-3B -> Mistral-128B under TP 4 on a
    141 GB H200: 69 GiB of weights + ~50 GiB of sums left no room for the 8.9 GiB whole ``C`` product of a 64k doc
    beside the prefill's fragmented blocks (OOM without ``expandable_segments``). Exact: a block of >= 1024 columns
    is bitwise the same columns of the whole product on H200 (d 26624 x q 90112, 1000 / 4096 rows, blocks of 4096 /
    10240 columns: torch.equal), and the fp64 sums add the same fp32 values. Collective under tensor parallelism
    (blocked on every rank when on any: every rank holds the same sums)."""
    from kvt.dist import tp

    if device.type != "cuda":
        return None
    whole = need_bytes + peak_bytes <= headroom * free_bytes(device)
    if tp.active:
        whole = bool(tp.agree_min(int(whole)))
    return None if whole else max(1024, PRODUCT_BLOCK_BYTES // (4 * max(1, max_features)) // 1024 * 1024)


# ------------------------------------------------------------------------------------------------- layout
STAGE_BYTES = 1 << 30       # one float64 block of host-resident sums: summed on the GPU, staged and added per transfer
SHARD_SHARE = 0.75          # share of a GPU's free memory (models resident) sharded sums may take ...
SHARD_RESERVE = 4 << 30     # ... minus this (product blocks, the doc's features, the capture's own growth)
BATCH_SHARE = 0.25          # share of the work GPU's free memory the buffered docs' features may take
MAX_BATCH_DOCS = 16         # docs per add into host-resident sums (``SpeedConfig.moments_batch_docs`` "auto" cap)
ALIGN = 64                  # piece / block boundaries in columns are multiples of this (16-byte aligned bf16 operands)
COMM_BYTES = 512 << 20      # one broadcast block when sharded sums are gathered over the ranks
OWN = "own"                 # a tensor-parallel piece's device: its owner rank's own device (``tp.device()``)


@dataclass(frozen=True)
class Piece:
    """One block of one stats-file product matrix ``name`` (``{g}.G``, ``{g}.C.{s}``, ``{g}.yy_block.{s}``): columns
    [lo, hi) of G / C, target layers [lo, hi) of yy_block; held by ``rank`` on ``device`` (:data:`OWN` = the owner
    rank's own device). ``shape`` = the block's."""

    name: str
    group: str
    slot: str | None
    kind: str
    lo: int
    hi: int
    rank: int
    device: str
    shape: tuple[int, ...]

    def index(self) -> tuple[slice, ...]:
        """The block inside the whole matrix."""
        cut = slice(self.lo, self.hi)
        return (cut,) if self.kind == "yy_block" else (slice(None), cut)


def _matrices(groups: tuple[FeatureGroup, ...], fed: Mapping[str, list[str]], tgt: CacheSpec, *,
              target_cov: bool) -> list[tuple[str, str, str | None, str, tuple[int, ...]]]:
    """(name, group, slot, kind, whole shape) of every product matrix, stats-file order."""
    out: list[tuple[str, str, str | None, str, tuple[int, ...]]] = []
    for g in groups:
        d = g.n_features
        out.append((f"{g.name}.G", g.name, None, "G", (d, d)))
        for s in fed[g.name]:
            sl = tgt.slot(s)
            out.append((f"{g.name}.C.{s}", g.name, s, "C", (d, len(sl.layers) * sl.width)))
            if target_cov:
                out.append((f"{g.name}.yy_block.{s}", g.name, s, "yy_block", (len(sl.layers), sl.width, sl.width)))
    return out


def _units(kind: str, shape: tuple[int, ...]) -> tuple[int, int, int]:
    """(units, float64 bytes per unit, alignment) of a matrix: columns of G / C, layers of yy_block."""
    if kind == "yy_block":
        return shape[0], 8 * shape[1] * shape[2], 1
    return shape[1], 8 * shape[0], ALIGN


@dataclass(frozen=True)
class MomentPlan:
    """Where the product sums live: ``pieces`` cover every product matrix exactly once. ``world`` > 1: spread over the
    tensor-parallel ranks (each rank allocates and accumulates only its own pieces; the small vector sums are kept by
    every rank); 1: one process holds every piece (under tensor parallelism every rank then holds all of them, the
    replicated layout). ``whole``: one piece per matrix, all on one device (the original layout)."""

    pieces: tuple[Piece, ...]
    world: int = 1

    def mine(self, rank: int) -> tuple[Piece, ...]:
        return self.pieces if self.world == 1 else tuple(p for p in self.pieces if p.rank == rank)

    @property
    def whole(self) -> bool:
        names = [p.name for p in self.pieces]
        return self.world == 1 and len(set(names)) == len(names) and len({p.device for p in self.pieces}) <= 1

    def nbytes(self, *, rank: int | None = None, host: bool | None = None) -> int:
        return sum(8 * math.prod(p.shape) for p in self.pieces
                   if (rank is None or p.rank == rank) and (host is None or (p.device == "cpu") == host))

    def describe(self) -> str:
        gb = 1e9
        if self.whole:
            return f"{self.nbytes() / gb:.1f} GB float64 on {self.pieces[0].device if self.pieces else 'cpu'}"
        if self.world > 1:
            per = [f"rank {r}: GPU {self.nbytes(rank=r, host=False) / gb:.1f} + host "
                   f"{self.nbytes(rank=r, host=True) / gb:.1f}" for r in range(self.world)]
            return f"{self.nbytes() / gb:.1f} GB float64 sharded over {self.world} ranks ({'; '.join(per)} GB)"
        devs: dict[str, int] = {}
        for p in self.pieces:
            devs[p.device] = devs.get(p.device, 0) + 8 * math.prod(p.shape)
        return (f"{self.nbytes() / gb:.1f} GB float64 sharded over "
                + ", ".join(f"{d} {b / gb:.1f} GB" for d, b in devs.items()))


Bin = tuple[int, str, int | None]
"""(owner rank, device, float64 bytes it may hold; None = the rest)."""


def plan_moments(groups: tuple[FeatureGroup, ...], route: Routing, tgt: CacheSpec, *, target_cov: bool,
                 bins: Sequence[Bin], world: int = 1) -> MomentPlan:
    """Fill ``bins`` in order with the product matrices (stats-file order), splitting a matrix at column (G, C) or
    target-layer (yy_block) boundaries; a split point is rounded UP to :data:`ALIGN` columns (a bin may overflow by
    less than ALIGN columns) and the last bin takes whatever is left. Bins of capacity <= 0 are skipped."""
    if not bins:
        raise ValueError("plan_moments: no bins")
    fed = feeds(route, groups)
    pieces: list[Piece] = []
    bi, left = 0, bins[0][2]
    for name, g, s, kind, shape in _matrices(groups, fed, tgt, target_cov=target_cov):
        n, unit, align = _units(kind, shape)
        lo = 0
        while lo < n:
            rank, dev, cap = bins[bi]
            last = bi == len(bins) - 1
            room = n - lo if (cap is None or last) else int(left) // unit   # type: ignore[arg-type]
            if room <= 0:
                bi += 1
                left = bins[bi][2]
                continue
            hi = min(n, lo + room)
            if hi < n:
                hi = min(n, -(-hi // align) * align)
            dim = 0 if kind == "yy_block" else 1
            pshape = tuple(hi - lo if i == dim else v for i, v in enumerate(shape))
            pieces.append(Piece(name, g, s, kind, lo, hi, rank, dev, pshape))
            if cap is not None and not last:
                left = int(left) - (hi - lo) * unit   # type: ignore[arg-type]
            lo = hi
    return MomentPlan(tuple(pieces), world)


def single_plan(groups: tuple[FeatureGroup, ...], route: Routing, tgt: CacheSpec, *, target_cov: bool,
                device: torch.device | str) -> MomentPlan:
    """The original layout: every matrix whole on ``device``."""
    return plan_moments(groups, route, tgt, target_cov=target_cov, bins=[(0, str(torch.device(device)), None)])


def tp_bins(need: int, gpu_cap: int, world: int) -> list[Bin]:
    """Tensor-parallel bins: each rank an equal share of ``need`` bytes, on its own GPU up to ``gpu_cap`` (agreed over
    the ranks), the rest of its share on its host."""
    share = -(-need // world)
    out: list[Bin] = []
    for r in range(world):
        g = min(max(0, gpu_cap), share)
        out += [(r, OWN, g), (r, "cpu", share - g)]
    out[-1] = (world - 1, "cpu", None)
    return out


def plan_for(speed: SpeedConfig, groups: tuple[FeatureGroup, ...], route: Routing, tgt: CacheSpec, *,
             target_cov: bool) -> MomentPlan:
    """The layout of a capture pass's sums (``SpeedConfig.moments_shard`` / ``moments_device``):

    * tensor parallel (``moments_shard`` not off; collective): every rank an equal share, on its own GPU while
      :data:`SHARD_SHARE` of its free memory (minus :data:`SHARD_RESERVE`, the minimum over ranks) holds it (never when
      ``moments_device`` names the host), the rest on its host; no rank holds the whole sums;
    * one process, ``moments_device`` "auto" and the sums not fitting one GPU (:func:`moments_device` -> host), shard
      not off: the visible GPUs, most free memory first, each up to the same share, then the host;
    * otherwise the original layout on :func:`moments_device` (TP with ``moments_shard = false``: on every rank).
    Placement only: the float64 sums agree with the original layout to float tolerance."""
    from kvt.dist import tp

    need = accumulator_bytes(groups, route, tgt, target_cov=target_cov)
    shard = speed.moments_shard
    if tp.active and shard is not False:
        own = tp.device()
        gpu = own.type == "cuda" and (speed.moments_device == "auto"
                                      or torch.device(str(speed.moments_device)).type == "cuda")
        cap = int(SHARD_SHARE * free_bytes(own)) - SHARD_RESERVE if gpu else 0
        return plan_moments(groups, route, tgt, target_cov=target_cov,
                            bins=tp_bins(need, tp.agree_min(max(0, cap)), tp.world), world=tp.world)
    dev = moments_device(speed, need)
    if (dev.type == "cpu" and shard is not False and speed.moments_device == "auto" and not tp.active
            and torch.cuda.is_available()):
        caps = sorted(((int(SHARD_SHARE * free_bytes(f"cuda:{i}")) - SHARD_RESERVE, i)
                       for i in range(torch.cuda.device_count())), reverse=True)
        bins: list[Bin] = [(0, f"cuda:{i}", c) for c, i in caps if c > 0]
        if bins:
            return plan_moments(groups, route, tgt, target_cov=target_cov, bins=[*bins, (0, "cpu", None)])
    return single_plan(groups, route, tgt, target_cov=target_cov, device=dev)


@functools.cache
def _adder() -> ThreadPoolExecutor:
    """The thread that adds staged blocks into host-resident sums (torch's intra-op threads do the add), so the GPU
    sums the next block while the host adds this one."""
    return ThreadPoolExecutor(max_workers=1, thread_name_prefix="kvt-moments-add")


def _add_staged(dst: Tensor, src: Tensor, ready: Any) -> None:
    if ready is not None:
        ready.synchronize()
    dst.add_(src)


class MomentAccumulator:
    """float64 group moments (module doc) laid out by ``plan`` (default: every matrix whole on ``device``, the
    original layout). ``add`` takes one doc's strided slots of both models.

    * ``cols``: whole-layout GPU sums run their products ``G`` / ``C`` in blocks of that many columns
      (:func:`product_columns`; None = whole). Pieces of a sharded layout always run in bounded blocks.
    * Pieces on the GPU the features live on (or another GPU, features copied there): the fp32 product of each chunk
      is added in place, as originally.
    * Pieces on the host while the features are on a GPU: the products of the buffered chunks (up to ``batch_docs``
      docs, ``"auto"`` = sized from free GPU memory) are summed in float64 on the GPU one :data:`STAGE_BYTES` block at
      a time, the block is copied to a reused page-locked buffer and added into the host sums on the adder thread
      (float64 + float64, torch's intra-op threads) while the GPU sums the next block. Never an fp32 -> fp64 promotion
      or a fresh pageable buffer on the host (module doc).
    * A sharded tensor-parallel plan: each rank accumulates only its pieces (every rank has every doc's whole
      features); :meth:`gather` assembles the whole tensors (collective), :meth:`load_state` takes whole ones.
    """

    def __init__(self, groups: tuple[FeatureGroup, ...], route: Routing, tgt: CacheSpec, *, target_cov: bool,
                 device: torch.device | str | None = None, cols: int | None = None, plan: MomentPlan | None = None,
                 batch_docs: int | str = 1) -> None:
        from kvt.dist import tp

        self.groups = tuple(groups)
        self.route = dict(route)
        self.tgt = tgt
        self.target_cov = target_cov
        self.fed = feeds(route, self.groups)
        if plan is None:
            if device is None:
                raise ValueError("MomentAccumulator: a device or a plan")
            plan = single_plan(self.groups, route, tgt, target_cov=target_cov, device=device)
        if plan.world > 1 and plan.world != tp.world:
            raise ValueError(f"moment plan over {plan.world} ranks, tensor-parallel world {tp.world}")
        self.plan = plan
        self.whole = plan.whole
        self.rank = tp.rank if plan.world > 1 else 0
        if self.whole and plan.pieces:
            device = plan.pieces[0].device
        elif plan.world > 1:
            device = tp.device()
        else:
            device = next((p.device for p in plan.pieces if p.device != "cpu"), "cpu")
        self.device = torch.device(device)          # the vector sums' device (whole layout: the sums')
        self.cols = cols
        self.batch_docs = batch_docs
        self._stage_all = False                     # tests: stage host pieces even when the features are on the host
        f64 = {"dtype": torch.float64, "device": self.device}
        self.n = {g.name: 0 for g in self.groups}
        self.xs = {g.name: torch.zeros(g.n_features, **f64) for g in self.groups}
        self.ys: dict[str, dict[str, Tensor]] = {}
        self.yy_diag: dict[str, dict[str, Tensor]] = {}
        for g in self.groups:
            self.ys[g.name], self.yy_diag[g.name] = {}, {}
            for s in self.fed[g.name]:
                sl = tgt.slot(s)
                q = len(sl.layers) * sl.width
                self.ys[g.name][s] = torch.zeros(q, **f64)
                self.yy_diag[g.name][s] = torch.zeros(q, **f64)
        self.parts = {p: torch.zeros(p.shape, dtype=torch.float64, device=self._dev(p))
                      for p in plan.mine(self.rank)}
        # the whole layout's matrices by name (the original attributes)
        self.G: dict[str, Tensor] = {}
        self.C: dict[str, dict[str, Tensor]] = {g.name: {} for g in self.groups}
        self.yy_block: dict[str, dict[str, Tensor]] = {g.name: {} for g in self.groups}
        if self.whole:
            for p, t in self.parts.items():
                if p.kind == "G":
                    self.G[p.group] = t
                else:
                    getattr(self, p.kind)[p.group][p.slot] = t
        self._pending: list[tuple[dict[str, Tensor], dict[str, Tensor]]] = []
        self._pending_docs = 0
        self._k: int | None = None                  # resolved batch_docs
        self._buf: Tensor | None = None             # float64 block on the work GPU
        self._stage: list[Tensor] = []              # page-locked host blocks
        self._busy: list[Future[None] | None] = [None, None]

    @property
    def batched(self) -> int:
        """Docs per add into host-resident sums (resolved at the first doc; 1 before)."""
        return self._k or 1

    # -- placement ---------------------------------------------------------------------------------------------------
    def _dev(self, p: Piece) -> torch.device:
        if p.device == OWN:
            from kvt.dist import tp

            return tp.device()
        return torch.device(p.device)

    def _work(self, src: Slots) -> torch.device:
        """Where a doc's features are extracted: the sums' GPU (whole layout), this rank's device (sharded over
        ranks), else the source slots' device."""
        if self.whole and self.device.type == "cuda":
            return self.device
        if self.plan.world > 1:
            return self.device
        return _first(src).device

    def _staged(self, p: Piece, work: torch.device) -> bool:
        """``p`` takes the staged path: host-resident sums while the features are on a GPU."""
        return self._dev(p).type == "cpu" and (work.type == "cuda" or self._stage_all)

    def _resolve_batch(self, work: torch.device, rows: int) -> int:
        """Docs per staged add (``batch_docs``): 1 unless some of this rank's pieces are staged; ``"auto"`` = as many
        docs of ``rows`` samples as :data:`BATCH_SHARE` of the work GPU's free memory holds, at most
        :data:`MAX_BATCH_DOCS` (the minimum over the ranks of a sharded plan: collective)."""
        if not any(self._staged(p, work) for p in self.parts):
            k = 1
        elif self.batch_docs == "auto":
            if work.type != "cuda":
                k = 1
            else:
                per_doc = 2 * rows * (sum(g.n_features for g in self.groups)
                                      + sum(len(self.tgt.slot(s).layers) * self.tgt.slot(s).width
                                            for g in self.groups for s in self.fed[g.name]))
                k = max(1, min(MAX_BATCH_DOCS, int(BATCH_SHARE * free_bytes(work)) // max(1, per_doc)))
        else:
            k = max(1, int(self.batch_docs))
        if self.plan.world > 1:
            from kvt.dist import tp

            k = tp.agree_min(k)
        return k

    # -- accumulation ------------------------------------------------------------------------------------------------
    def add(self, src: Slots, tgt: Slots) -> None:
        """Accumulate one doc (or one batch row): bf16-rounded features, ``CHUNK_ROWS`` rows per fp32-accumulated
        tensor-core GEMM added into the float64 sums (module doc); staged host pieces add once per ``batch_docs``
        docs (:meth:`flush`). Non-finite features (or squares beyond float32) raise from one check of the accumulated
        diagonals after the doc (staged: after its batch's add; the sums are then unusable; the run stops)."""
        rows = n_rows(src)
        if n_rows(tgt) != rows:
            raise ValueError(f"source has {rows} samples, receiver {n_rows(tgt)}")
        work = self._work(src)
        if self._k is None:
            self._k = self._resolve_batch(work, rows)
        acc = self.device
        f64 = torch.float64
        for start in range(0, rows, CHUNK_ROWS):
            sel = slice(start, min(rows, start + CHUNK_ROWS))
            xg: dict[str, Tensor] = {}
            yd: dict[str, Tensor] = {}
            for g in self.groups:
                x = xg[g.name] = features(src, [(s, layer) for s in g.slots for layer in g.layers], sel, work)
                self.xs[g.name] += x.sum(0, dtype=f64).to(acc)
                for s in self.fed[g.name]:
                    sl = self.tgt.slot(s)
                    y = yd[s] = features(tgt, [(s, layer) for layer in sl.layers], sel, work)
                    y32 = y.float()
                    self.ys[g.name][s] += y32.sum(0, dtype=f64).to(acc)
                    self.yy_diag[g.name][s] += (y32 * y32).sum(0, dtype=f64).to(acc)
                self.n[g.name] += int(x.shape[0])
            self._pending.append((xg, yd))
            if self._k == 1:
                self._products()
        self._pending_docs += 1
        if self._pending_docs >= self._k:
            self._products()
            self._check(products=True)
        else:
            self._check(products=False)

    def flush(self) -> None:
        """Add every buffered doc into the sums (before a checkpoint, a gather or the result)."""
        if self._pending:
            self._products()
            self._check(products=True)
        self._join()

    def _products(self) -> None:
        pend, self._pending = self._pending, []
        self._pending_docs = 0
        if not pend:
            return
        work = next(iter(pend[0][0].values())).device
        moved: dict[tuple[torch.device, int, str], Tensor] = {}

        def feat(dev: torch.device, i: int, key: str, x: bool) -> Tensor:
            t = pend[i][0 if x else 1][key]
            if dev == t.device:
                return t
            k = (dev, i, ("x:" if x else "y:") + key)
            if k not in moved:
                moved[k] = t.to(dev)
            return moved[k]

        staged = []
        for p, part in self.parts.items():
            if self._staged(p, work):
                staged.append((p, part))
                continue
            dev = part.device
            for i in range(len(pend)):
                x = feat(dev, i, p.group, True)
                y = x if p.kind == "G" else feat(dev, i, p.slot, False)   # type: ignore[arg-type]
                self._direct(p, part, x, y)
        moved.clear()                                   # the copies on other GPUs
        if staged:
            self._add_staged(staged, pend, work)

    def _block_cols(self, p: Piece) -> int | None:
        """Columns per fp32 product block of a direct piece: ``cols`` (whole layout), else bounded blocks."""
        if self.whole:
            return self.cols
        return max(ALIGN, PRODUCT_BLOCK_BYTES // (4 * max(1, p.shape[0])) // ALIGN * ALIGN)

    def _product(self, p: Piece, a: int, b: int, x: Tensor, y: Tensor) -> Tensor:
        """fp32 product of the whole-matrix columns (G, C) / target layers (yy_block) [a, b) of ``p``'s matrix."""
        if p.kind == "yy_block":
            sl = self.tgt.slot(p.slot)   # type: ignore[arg-type]
            yb = y.view(-1, len(sl.layers), sl.width).permute(1, 2, 0)[a:b]        # [layers, w, rows]
            return mm32(yb, yb.transpose(1, 2))
        return mm32(x.T, y[:, a:b])

    def _direct(self, p: Piece, part: Tensor, x: Tensor, y: Tensor) -> None:
        """``part += product`` of one chunk, in column blocks (the original ``_add_product``)."""
        if p.kind == "yy_block":
            part.add_(self._product(p, p.lo, p.hi, x, y).to(part.device))
            return
        n = p.hi - p.lo
        step = self._block_cols(p) or n
        for c in range(0, n, step):
            e = min(n, c + step)
            part[:, c:e].add_(self._product(p, p.lo + c, p.lo + e, x, y).to(part.device))

    def _add_staged(self, staged: list[tuple[Piece, Tensor]], pend: list[tuple[dict[str, Tensor], dict[str, Tensor]]],
                    work: torch.device) -> None:
        """Host pieces: per :data:`STAGE_BYTES` block, the float64 sum over the buffered chunks of their fp32
        products on the work device, copied into a reused (page-locked) buffer and added on the adder thread."""
        elems = STAGE_BYTES // 8
        if self._buf is None or self._buf.device != work:
            self._buf = torch.empty(elems, dtype=torch.float64, device=work)
            self._stage = [torch.empty(elems, dtype=torch.float64, pin_memory=work.type == "cuda")
                           for _ in range(2)]
        k = 0
        for p, part in staged:
            n, unit, align = _units(p.kind, p.shape)
            step = max(1, elems * 8 // unit)
            if step >= align:
                step = step // align * align
            for c in range(0, n, step):
                e = min(n, c + step)
                dst = part[c:e] if p.kind == "yy_block" else part[:, c:e]
                blk = self._buf[:dst.numel()].view(dst.shape).zero_()
                for xg, yd in pend:
                    x = xg[p.group]
                    y = x if p.kind == "G" else yd[p.slot]   # type: ignore[index]
                    blk.add_(self._product(p, p.lo + c, p.lo + e, x, y))
                busy = self._busy[k]
                if busy is not None:
                    busy.result()            # the adder is done with this stage buffer
                st = self._stage[k][:dst.numel()].view(dst.shape)
                ready = None
                if work.type == "cuda":
                    st.copy_(blk, non_blocking=True)
                    ready = torch.cuda.current_stream(work).record_event()
                else:
                    st.copy_(blk)
                self._busy[k] = _adder().submit(_add_staged, dst, st, ready)
                k ^= 1
        self._join()

    def _join(self) -> None:
        for i, f in enumerate(self._busy):
            if f is not None:
                self._busy[i] = None
                f.result()

    def _check(self, *, products: bool) -> None:
        """Raise on non-finite sums: the target diagonals always, the source diagonals (this rank's G pieces) after
        products were added; the one host sync per doc (collective under a sharded multi-rank plan)."""
        checks = [(f"source features (group {p.group})", part[p.lo:p.hi].diagonal())
                  for p, part in self.parts.items() if p.kind == "G"] if products else []
        checks += [(f"target features (slot {s})", t) for g in self.groups for s, t in self.yy_diag[g.name].items()]
        by_dev: dict[torch.device, list[Tensor]] = {}
        for _name, t in checks:
            by_dev.setdefault(t.device, []).append(t.reshape(-1))
        ok = all(bool(torch.isfinite(torch.cat(ts)).all()) for ts in by_dev.values())
        if self.plan.world > 1:
            from kvt.dist import tp

            ok = bool(tp.agree_min(int(ok)))
        if not ok:
            bad = list(dict.fromkeys(name for name, t in checks if not bool(torch.isfinite(t).all())))
            raise ValueError(f"non-finite {', '.join(bad) or 'source features (on another rank)'}")

    # -- whole tensors -----------------------------------------------------------------------------------------------
    def names(self) -> dict[str, tuple[int, ...]]:
        """Stats-file tensor name -> whole shape, in :func:`moment_tensors` order."""
        out: dict[str, tuple[int, ...]] = {}
        mats = {name: shape for name, _g, _s, _k, shape in
                _matrices(self.groups, self.fed, self.tgt, target_cov=self.target_cov)}
        for g in self.groups:
            out[f"{g.name}.G"] = mats[f"{g.name}.G"]
            out[f"{g.name}.xs"] = tuple(self.xs[g.name].shape)
            for s in self.fed[g.name]:
                out[f"{g.name}.C.{s}"] = mats[f"{g.name}.C.{s}"]
                out[f"{g.name}.ys.{s}"] = tuple(self.ys[g.name][s].shape)
                out[f"{g.name}.yy_diag.{s}"] = tuple(self.yy_diag[g.name][s].shape)
                if self.target_cov:
                    out[f"{g.name}.yy_block.{s}"] = mats[f"{g.name}.yy_block.{s}"]
        return out

    def _vector(self, name: str) -> Tensor | None:
        g, field, *rest = name.split(".", 2)
        if field == "xs":
            return self.xs[g]
        if field in ("ys", "yy_diag"):
            return getattr(self, field)[g][rest[0]]
        return None

    def gather(self, device: torch.device | str, *, main_only: bool = False,
               into: Mapping[str, Tensor] | None = None) -> dict[str, Tensor] | None:
        """The whole stats-file tensors as new float64 copies on ``device`` (written into ``into``'s buffers when
        given): on every rank, or (``main_only``) on rank 0 only (None elsewhere). Collective under a sharded
        multi-rank plan (each piece broadcast from its owner in :data:`COMM_BYTES` blocks)."""
        from kvt.dist import tp

        self.flush()
        device = torch.device(device)
        multi = self.plan.world > 1
        recv = not (multi and main_only) or tp.is_main
        comm = (tp.device() if tp.backend == "nccl" else torch.device("cpu")) if multi else None
        out: dict[str, Tensor] = {}
        for name, shape in self.names().items():
            buf = None
            if recv:
                have = None if into is None else into.get(name)
                ok = have is not None and tuple(have.shape) == shape and have.device == device
                buf = have if ok else torch.empty(shape, dtype=torch.float64, device=device)
                out[name] = buf
            vec = self._vector(name)
            if vec is not None:
                if buf is not None:
                    buf.copy_(vec)
                continue
            for p in (q for q in self.plan.pieces if q.name == name):
                view = None if buf is None else buf[p.index()]
                if not multi:
                    view.copy_(self.parts[p])   # type: ignore[union-attr]
                    continue
                n, unit, _align = _units(p.kind, p.shape)
                step = max(1, COMM_BYTES // unit)
                for c in range(0, n, step):
                    e = min(n, c + step)
                    cut = (slice(c, e),) if p.kind == "yy_block" else (slice(None), slice(c, e))
                    shp = tuple(e - c if i == (0 if p.kind == "yy_block" else 1) else v for i, v in enumerate(p.shape))
                    blk = torch.empty(shp, dtype=torch.float64, device=comm)
                    if p.rank == tp.rank:
                        blk.copy_(self.parts[p][cut])
                    tp.broadcast(blk, src=p.rank)
                    if view is not None:
                        view[cut].copy_(blk)
        return out if recv else None

    # -- checkpoint state --------------------------------------------------------------------------------------------
    def state(self) -> tuple[dict[str, Tensor], dict[str, object]]:
        """(tensors named as the stats file, ``{"n": {group: n}}``) for ``Checkpoint.save``: the whole layout's own
        tensors (not copied), a sharded layout's gathered onto the host on every rank (collective)."""
        self.flush()
        if self.whole:
            return moment_tensors(self._groups()), {"n": dict(self.n)}
        return self.gather("cpu"), {"n": dict(self.n)}   # type: ignore[return-value]

    def load_state(self, tensors: Mapping[str, Tensor], state: Mapping[str, object]) -> None:
        """Restore a :meth:`state` exactly (float64 copies of the whole tensors, each piece its block, so a resumed
        pass adds to bit-identical sums)."""
        mine = self.names()
        if set(tensors) != set(mine):
            raise ValueError(f"moment state tensors differ: missing {sorted(set(mine) - set(tensors))}, extra "
                             f"{sorted(set(tensors) - set(mine))}")
        for name, shape in mine.items():
            src = tensors[name]
            if tuple(src.shape) != tuple(shape) or src.dtype != torch.float64:
                raise ValueError(f"moment state {name}: {tuple(src.shape)} {src.dtype} != {tuple(shape)} float64")
            vec = self._vector(name)
            if vec is not None:
                vec.copy_(src.to(vec.device))
        for p, part in self.parts.items():
            part.copy_(tensors[p.name][p.index()].to(part.device))
        counts = state["n"]
        assert isinstance(counts, Mapping)
        self.n = {g.name: int(counts[g.name]) for g in self.groups}

    def _groups(self) -> dict[str, GroupMoments]:
        if not self.whole:
            raise RuntimeError("a sharded MomentAccumulator has no whole tensors: gather() them")
        return {g.name: GroupMoments(group=g, n=self.n[g.name], G=self.G[g.name], xs=self.xs[g.name],
                                     C=dict(self.C[g.name]), ys=dict(self.ys[g.name]),
                                     yy_diag=dict(self.yy_diag[g.name]),
                                     yy_block=dict(self.yy_block[g.name]) if self.target_cov else None)
                for g in self.groups}

    def moments(self, tensors: Mapping[str, Tensor], *, docs_sha: str, stride: int, n_docs: int) -> Moments:
        """:class:`Moments` of whole ``tensors`` (:meth:`gather`) with this pass's counts."""
        def pick(g: str, field: str) -> dict[str, Tensor]:
            return {s: tensors[f"{g}.{field}.{s}"] for s in self.fed[g]}

        groups = {g.name: GroupMoments(group=g, n=self.n[g.name], G=tensors[f"{g.name}.G"],
                                       xs=tensors[f"{g.name}.xs"], C=pick(g.name, "C"), ys=pick(g.name, "ys"),
                                       yy_diag=pick(g.name, "yy_diag"),
                                       yy_block=pick(g.name, "yy_block") if self.target_cov else None)
                  for g in self.groups}
        return Moments(groups=groups, docs_sha=docs_sha, stride=stride, n_docs=n_docs, target_cov=self.target_cov,
                       scheme=MOMENTS_SCHEME)

    def result(self, *, docs_sha: str, stride: int, n_docs: int,
               device: torch.device | str | None = None) -> Moments:
        """The accumulated :class:`Moments`: the whole layout's tensors (shared with the accumulator, not copied); a
        sharded layout's gathered onto ``device`` (default the host) on every rank (collective)."""
        self.flush()
        if self.whole:
            return Moments(groups=self._groups(), docs_sha=docs_sha, stride=stride, n_docs=n_docs,
                           target_cov=self.target_cov, scheme=MOMENTS_SCHEME)
        tensors = self.gather("cpu" if device is None else device)
        assert tensors is not None
        return self.moments(tensors, docs_sha=docs_sha, stride=stride, n_docs=n_docs)


# ------------------------------------------------------------------------------------------------- stats file
def moment_tensors(groups: Mapping[str, GroupMoments]) -> dict[str, Tensor]:
    """The stats-file tensor names of ``groups`` (``{g}.G``, ``{g}.xs``, ``{g}.C.{s}``, ...), tensors not copied."""
    out: dict[str, Tensor] = {}
    for name, gm in groups.items():
        out[f"{name}.G"] = gm.G
        out[f"{name}.xs"] = gm.xs
        for s in gm.C:
            out[f"{name}.C.{s}"] = gm.C[s]
            out[f"{name}.ys.{s}"] = gm.ys[s]
            out[f"{name}.yy_diag.{s}"] = gm.yy_diag[s]
            if gm.yy_block is not None:
                out[f"{name}.yy_block.{s}"] = gm.yy_block[s]
    return out


def with_tensors(m: Moments, tensors: Mapping[str, Tensor]) -> Moments:
    """``m`` with every tensor replaced by the same-named one of ``tensors`` (:func:`moment_tensors` names): a host
    snapshot to write in the background while ``m`` stays in use (or is freed)."""
    def pick(name: str, gm: GroupMoments, field: str) -> dict[str, Tensor]:
        return {s: tensors[f"{name}.{field}.{s}"] for s in gm.C}

    groups = {name: GroupMoments(group=gm.group, n=gm.n, G=tensors[f"{name}.G"], xs=tensors[f"{name}.xs"],
                                 C=pick(name, gm, "C"), ys=pick(name, gm, "ys"), yy_diag=pick(name, gm, "yy_diag"),
                                 yy_block=None if gm.yy_block is None else pick(name, gm, "yy_block"))
              for name, gm in m.groups.items()}
    return Moments(groups=groups, docs_sha=m.docs_sha, stride=m.stride, n_docs=m.n_docs, target_cov=m.target_cov,
                   scheme=m.scheme)


def moments_key(m: Moments, *, source: ModelSpec, receiver: ModelSpec, context_len: int,
                slot_schemes: Mapping[str, str], rules: GlobalsConfig) -> str:
    """The ``stats_key`` of ``m``, its doc sha, stride, groups, target covariances and scheme read off ``m`` itself;
    ``context_len`` = the doc set's, ``slot_schemes`` = both adapters' ``SLOT_SCHEME``."""
    return stats_key(source=source, receiver=receiver, docs_sha=m.docs_sha, stride=m.stride, context_len=context_len,
                     groups=tuple(gm.group for gm in m.groups.values()), target_cov=m.target_cov, scheme=m.scheme,
                     slot_schemes=slot_schemes, rules=rules)


def save_moments(path: Path, m: Moments, *, source: ModelSpec, receiver: ModelSpec, context_len: int,
                 slot_schemes: Mapping[str, str], rules: GlobalsConfig, tgt: CacheSpec) -> str:
    """Atomic ``moments.safetensors`` (SCHEMAS.md section 5); returns its :func:`moments_key`. float64 tensors
    ``{g}.G``, ``{g}.xs``, ``{g}.C.{s}``, ``{g}.ys.{s}``, ``{g}.yy_diag.{s}`` (+ ``{g}.yy_block.{s}``);
    ``__metadata__["kvt"]`` = canonical JSON of the format, the key and every key input, ``n_docs``, the groups (with
    n) and the target slot geometry."""
    key = moments_key(m, source=source, receiver=receiver, context_len=context_len, slot_schemes=slot_schemes,
                      rules=rules)
    targets = {}
    for gm in m.groups.values():
        for s in gm.C:
            sl = tgt.slot(s)
            targets[s] = {"layers": list(sl.layers), "width": sl.width}
    meta = {"format": STATS_FORMAT, "stats_key": key, "scheme": m.scheme, "docs_sha": m.docs_sha, "stride": m.stride,
            "context_len": context_len, "n_docs": m.n_docs, "target_cov": m.target_cov,
            "groups": [{"name": gm.group.name, "slots": list(gm.group.slots), "layers": list(gm.group.layers),
                        "widths": list(gm.group.widths), "n": gm.n} for gm in m.groups.values()],
            "targets": targets, "source": plain(source.identity()), "receiver": plain(receiver.identity()),
            "slot_schemes": dict(slot_schemes), "globals": plain(rules.part("docs"))}
    save_safetensors_atomic(Path(path), moment_tensors(m.groups), {"kvt": canonical_json(meta)})
    return key


def load_moments(path: Path, device: str | torch.device = "cpu", *, data: bytearray | None = None) -> Moments:
    """Read a stats file (no mmap) back into :class:`Moments` on ``device``; the metadata must match the tensors.
    ``data`` = the file's bytes when already read (``kvt/fit.py`` reads them while the models load)."""
    tensors, metadata = parse_safetensors(read_bytes(Path(path)) if data is None else data, device=device,
                                          name=str(path))
    meta = json.loads(metadata["kvt"])
    if meta.get("format") != STATS_FORMAT:
        raise ValueError(f"{path}: format {meta.get('format')!r} is not {STATS_FORMAT!r}")
    used: set[str] = set()

    def take(name: str) -> Tensor:
        if name not in tensors:
            raise ValueError(f"{path}: tensor {name} missing")
        used.add(name)
        return tensors[name]

    groups = {}
    for gd in meta["groups"]:
        g = FeatureGroup(name=gd["name"], slots=tuple(gd["slots"]), layers=tuple(gd["layers"]),
                         widths=tuple(gd["widths"]))
        slots = sorted({k.split(".", 2)[2] for k in tensors if k.startswith(f"{g.name}.C.")})
        cov = bool(meta["target_cov"])
        groups[g.name] = GroupMoments(
            group=g, n=int(gd["n"]), G=take(f"{g.name}.G"), xs=take(f"{g.name}.xs"),
            C={s: take(f"{g.name}.C.{s}") for s in slots}, ys={s: take(f"{g.name}.ys.{s}") for s in slots},
            yy_diag={s: take(f"{g.name}.yy_diag.{s}") for s in slots},
            yy_block={s: take(f"{g.name}.yy_block.{s}") for s in slots} if cov else None)
    if used != set(tensors):
        raise ValueError(f"{path}: unexpected tensors {sorted(set(tensors) - used)}")
    return Moments(groups=groups, docs_sha=meta["docs_sha"], stride=int(meta["stride"]), n_docs=int(meta["n_docs"]),
                   target_cov=bool(meta["target_cov"]), scheme=meta["scheme"])


# ------------------------------------------------------------------------------------------------- device choice
def moments_device(speed: SpeedConfig, need_bytes: int, *, headroom: float = 0.8) -> torch.device:
    """``SpeedConfig.moments_device``: an explicit device as given; ``"auto"`` = the visible GPU with the most free
    memory if ``need_bytes`` fits in ``headroom`` of it (critic #19: the moments may not fit beside both models), else
    the host (a capture pass then shards its sums over the GPUs first, :func:`plan_for`). Placement only: float64 sums agree across devices to float tolerance. Tensor parallel: this rank's GPU
    (when it fits on every rank's) or the host, an explicit CUDA device meaning this rank's (collective)."""
    from kvt.dist import tp

    if tp.active:     # tensor parallel: each rank's own GPU (never a shared one), or the host for every rank
        own = tp.device()
        if speed.moments_device != "auto":
            dev = torch.device(str(speed.moments_device))
            return own if dev.type == "cuda" else dev
        fits = own.type == "cuda" and need_bytes <= headroom * free_bytes(own)
        return own if tp.agree_min(int(fits)) else torch.device("cpu")
    if speed.moments_device != "auto":
        return torch.device(str(speed.moments_device))
    if torch.cuda.is_available():
        best, idx = max((free_bytes(f"cuda:{i}"), i) for i in range(torch.cuda.device_count()))
        if need_bytes <= headroom * best:
            return torch.device(f"cuda:{idx}")
    return torch.device("cpu")


def host_budget_bytes(device: torch.device, *, fraction: float = 0.5) -> int:
    """A memory budget for temporary accumulators on ``device`` (rwridge per-head moments): ``fraction`` of the free
    GPU memory, or of the host's available memory."""
    return int(fraction * free_bytes(device))


# ------------------------------------------------------------------------------------------------- legacy GLM layout
def from_layer_interleaved(legacy: Mapping[str, Tensor], *, n: int, group: FeatureGroup, targets: CacheSpec,
                           slot_order: tuple[str, ...]) -> GroupMoments:
    """The converter spec for the legacy GLM moments (critic #18; ``glm5_map.Moments``): one joint group whose
    features are interleaved PER SOURCE LAYER (``[s0 | s1 ...]`` of ``group.slots`` widths at layer 0, then layer 1,
    ...) and whose Y columns are per TARGET LAYER the slots of ``slot_order`` present on that layer (GLM: [key, value,
    index?]), with ``yy`` the diagonal only. ``legacy`` = {"G", "C", "yy", "ys", "xs"} (float64). Returns the
    :class:`GroupMoments` in the new layout (slot-major features, per-target-slot layer-major columns, no
    ``yy_block``): a pure permutation / split, so fits read off either agree exactly up to the solve."""
    width = group.width
    perm = []
    for si in range(len(group.slots)):
        within = sum(group.widths[:si])
        for li in range(len(group.layers)):
            start = li * width + within
            perm.extend(range(start, start + group.widths[si]))
    perm_t = torch.tensor(perm, dtype=torch.int64, device=legacy["G"].device)
    cols: dict[str, list[int]] = {s: [] for s in slot_order}
    at = 0
    for layer in range(targets.n_layers):
        for s in slot_order:
            sl = targets.slot(s)
            if layer in sl.layers:
                cols[s].extend(range(at, at + sl.width))
                at += sl.width
    if at != legacy["C"].shape[1]:
        raise ValueError(f"legacy C has {legacy['C'].shape[1]} columns, the target layout {at}")
    G = legacy["G"][perm_t[:, None], perm_t[None, :]].clone()
    C = legacy["C"][perm_t]
    idx = {s: torch.tensor(c, dtype=torch.int64, device=C.device) for s, c in cols.items()}
    return GroupMoments(group=group, n=n, G=G, xs=legacy["xs"][perm_t].clone(),
                        C={s: C[:, i].contiguous() for s, i in idx.items()},
                        ys={s: legacy["ys"][i].clone() for s, i in idx.items()},
                        yy_diag={s: legacy["yy"][i].clone() for s, i in idx.items()}, yy_block=None)
