"""MomentAccumulator: float64 raw (uncentered) sufficient statistics of paired (source, receiver) slot features
per feature group (G, xs, C, ys, yy_diag, optional yy_block), checkpointable mid-pass; the stats safetensors format.

Features are rounded to bf16 and multiplied as bf16 GEMMs with fp32 accumulation per CHUNK_ROWS chunk, summed in
float64, so sums agree across layouts/devices to float tolerance (bitwise only in the cases of :func:`product_columns`).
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
CHUNK_ROWS = 4096  # bounds the fp32 rounding of one partial sum
PRODUCT_BLOCK_BYTES = 2 << 30


def round_features(t: Tensor) -> Tensor:
    """Slot features are rounded to bf16 before any float64 sum."""
    return t.to(torch.bfloat16)


def features(slots: Slots, blocks: Iterable[tuple[str, int]], rows: slice, device: torch.device) -> Tensor:
    """[rows, sum of widths] bf16 features of the (slot, layer) ``blocks`` in order, on ``device`` (B*T rows)."""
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
    """Group name -> the target slots it feeds; every route must lie inside one group."""
    out: dict[str, list[str]] = {g.name: [] for g in groups}
    for slot, sources in route.items():
        owner = [g for g in groups if all(s in g.slots for s in sources)]
        if len(owner) != 1:
            raise ValueError(f"route {slot} <- {sources} is not inside exactly one feature group")
        out[owner[0].name].append(slot)
    return out


def accumulator_bytes(groups: tuple[FeatureGroup, ...], route: Routing, tgt: CacheSpec, *, target_cov: bool) -> int:
    """float64 bytes of a :class:`MomentAccumulator`."""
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
    """fp32 bytes of the largest per-chunk product :meth:`MomentAccumulator.add` allocates whole (G or one slot's C)."""
    fed = feeds(route, groups)
    out = 0
    for g in groups:
        d = g.n_features
        qs = [len(tgt.slot(s).layers) * tgt.slot(s).width for s in fed[g.name]]
        out = max(out, 4 * d * max([d, *qs]))
    return out


def product_columns(device: torch.device, need_bytes: int, peak_bytes: int, max_features: int, *,
                    headroom: float = 0.8) -> int | None:
    """Columns per product block (multiple of 1024), or None for whole products when they fit beside the CUDA sums.
    Blocks of >= 1024 columns are bitwise the whole product on H200; collective under tensor parallelism.
    """
    from kvt.dist import tp

    if device.type != "cuda":
        return None
    whole = need_bytes + peak_bytes <= headroom * free_bytes(device)
    if tp.active:
        whole = bool(tp.agree_min(int(whole)))
    return None if whole else max(1024, PRODUCT_BLOCK_BYTES // (4 * max(1, max_features)) // 1024 * 1024)


# --- layout ---
STAGE_BYTES = 1 << 30
BATCH_SHARE = 0.25  # share of the work GPU's free memory the buffered docs' features may take
MAX_BATCH_DOCS = 16
ALIGN = 64  # 16-byte aligned bf16 operands
COMM_BYTES = 512 << 20
OWN = "own"  # a tensor-parallel piece's device: its owner rank's own device


@dataclass(frozen=True)
class Piece:
    """Columns [lo, hi) of G / C, or target layers [lo, hi) of yy_block, of matrix ``name``, held by ``rank`` on
    ``device``.
    """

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
    """Where the product sums live: ``pieces`` cover every product matrix exactly once, over ``world`` ranks."""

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
    """Fill ``bins`` in order with the product matrices, splitting at ALIGN-rounded-up boundaries; the last bin takes
    the rest.
    """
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
    """Every matrix whole on ``device``."""
    return plan_moments(groups, route, tgt, target_cov=target_cov, bins=[(0, str(torch.device(device)), None)])


def tp_bins(need: int, gpu_cap: int, world: int) -> list[Bin]:
    """Tensor-parallel bins: an equal share of ``need`` bytes per rank, on its GPU up to ``gpu_cap``, rest on host."""
    share = -(-need // world)
    out: list[Bin] = []
    for r in range(world):
        g = min(max(0, gpu_cap), share)
        out += [(r, OWN, g), (r, "cpu", share - g)]
    out[-1] = (world - 1, "cpu", None)
    return out


def gpu_shard_cap(device: torch.device | str, reserve: int) -> int:
    """float64 bytes of sharded sums ``device`` may hold: free memory less BATCH_SHARE and ``reserve``."""
    return int((1 - BATCH_SHARE) * free_bytes(torch.device(device))) - int(reserve)


def capture_reserve(adapters: Sequence[Any], tokens: int, stride: int, groups: tuple[FeatureGroup, ...],
                    route: Routing, tgt: CacheSpec) -> int:
    """Conservative per-GPU bytes a capture pass needs beside GPU-resident sums (prefill, features, product/stage
    blocks).
    """
    costs = [a.capture_bytes() for a in adapters]
    rows = -(-int(tokens) // int(stride))
    prefill = sum(kv * (tokens + rows) for kv, _ in costs) + max((act for _, act in costs), default=0) * tokens
    return prefill + feature_bytes(groups, route, tgt) * rows + 2 * PRODUCT_BLOCK_BYTES + STAGE_BYTES


def feature_bytes(groups: tuple[FeatureGroup, ...], route: Routing, tgt: CacheSpec) -> int:
    """bf16 bytes of one sample's features (every group's x and every fed target slot's y)."""
    fed = feeds(route, groups)
    return 2 * (sum(g.n_features for g in groups)
                + sum(len(tgt.slot(s).layers) * tgt.slot(s).width for g in groups for s in fed[g.name]))


def plan_for(speed: SpeedConfig, groups: tuple[FeatureGroup, ...], route: Routing, tgt: CacheSpec, *,
             target_cov: bool, reserve: int = 0) -> MomentPlan:
    """The layout of a capture pass's sums: whole on the :func:`moments_device` GPU, else sharded or whole on host.
    Placement only: sums agree to float tolerance. Collective under tensor parallelism.
    """
    from kvt.dist import tp

    need = accumulator_bytes(groups, route, tgt, target_cov=target_cov)
    dev = moments_device(speed, need)
    if dev.type != "cpu":
        return single_plan(groups, route, tgt, target_cov=target_cov, device=dev)
    gpu = bool(speed.moments_gpu_shard) and speed.moments_device == "auto" and torch.cuda.is_available()
    if tp.active and speed.moments_shard is not False:
        own = tp.device()
        cap = gpu_shard_cap(own, reserve) if gpu and own.type == "cuda" else 0
        return plan_moments(groups, route, tgt, target_cov=target_cov,
                            bins=tp_bins(need, tp.agree_min(max(0, cap)), tp.world), world=tp.world)
    if gpu and not tp.active:
        caps = sorted(((gpu_shard_cap(f"cuda:{i}", reserve), i) for i in range(torch.cuda.device_count())),
                      reverse=True)
        bins: list[Bin] = [(0, f"cuda:{i}", c) for c, i in caps if c > 0]
        if bins:
            return plan_moments(groups, route, tgt, target_cov=target_cov, bins=[*bins, (0, "cpu", None)])
    return single_plan(groups, route, tgt, target_cov=target_cov, device=dev)


@functools.cache
def _adder() -> ThreadPoolExecutor:
    """The thread that adds staged blocks into host-resident sums, so the GPU sums the next block meanwhile."""
    return ThreadPoolExecutor(max_workers=1, thread_name_prefix="kvt-moments-add")


def _add_staged(dst: Tensor, src: Tensor, ready: Any) -> None:
    if ready is not None:
        ready.synchronize()
    dst.add_(src)


def _copy_staged(dst: Tensor, src: Tensor, ready: Any) -> None:
    ready.synchronize()
    dst.copy_(src)


class MomentAccumulator:
    """float64 group moments laid out by ``plan``; ``add`` takes one doc's strided slots of both models.

    Host pieces with GPU features are staged (float64 GPU blocks, page-locked copy, threaded add). Under tensor
    parallelism every rank must add/flush the same docs; :meth:`gather` assembles sharded pieces (collective).
    """

    def __init__(self, groups: tuple[FeatureGroup, ...], route: Routing, tgt: CacheSpec, *, target_cov: bool,
                 device: torch.device | str | None = None, cols: int | None = None, plan: MomentPlan | None = None,
                 batch_docs: int | str = 1, max_rows: int | None = None) -> None:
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
        self.device = torch.device(device)  # the vector sums' device
        self.cols = cols
        self.batch_docs = batch_docs
        self.max_rows = max_rows
        self._stage_all = False  # tests: stage host pieces even when the features are on the host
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
        # the whole layout's matrices by name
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
        self._k: int | None = None
        self._buf: Tensor | None = None
        self._stage: list[Tensor] = []
        self._stage_pinned = False
        self._busy: list[Future[None] | None] = [None, None]
        self._spent = False

    @property
    def batched(self) -> int:
        """Docs per add into host-resident sums (resolved at the first doc; 1 before)."""
        return self._k or 1

    # -- placement --
    def _dev(self, p: Piece) -> torch.device:
        if p.device == OWN:
            from kvt.dist import tp

            return tp.device()
        return torch.device(p.device)

    def _work(self, src: Slots) -> torch.device:
        """Where a doc's features are extracted: the sums' GPU, this rank's device (sharded), else the source device."""
        if self.whole and self.device.type == "cuda":
            return self.device
        if self.plan.world > 1:
            return self.device
        return _first(src).device

    def _staged(self, p: Piece, work: torch.device) -> bool:
        """``p`` takes the staged path: host-resident sums while the features are on a GPU."""
        return self._dev(p).type == "cpu" and (work.type == "cuda" or self._stage_all)

    def _resolve_batch(self, work: torch.device, rows: int) -> int:
        """Docs per staged add: 1 unless pieces are staged; "auto" fills BATCH_SHARE of free GPU memory
        (<= MAX_BATCH_DOCS). Collective (min over ranks) when sharded or under TP with batch_docs != 1.
        """
        from kvt.dist import tp

        agree = self.plan.world > 1 or (tp.active and self.batch_docs != 1)
        staged = any(self._staged(p, work) for p in self.parts)
        if agree:
            staged = tp.agree_min(-int(staged)) < 0  # a max: some rank has staged pieces
        rows = max(int(rows), int(self.max_rows or 0))
        if not staged:
            k = 1
        elif self.batch_docs == "auto":
            if work.type != "cuda":
                k = 1
            else:
                per_doc = rows * feature_bytes(self.groups, self.route, self.tgt)
                k = max(1, min(MAX_BATCH_DOCS, int(BATCH_SHARE * free_bytes(work)) // max(1, per_doc)))
        else:
            k = max(1, int(self.batch_docs))
        if agree:
            k = tp.agree_min(k)
        return k

    # -- accumulation --
    def add(self, src: Slots, tgt: Slots) -> None:
        """Accumulate one doc; staged pieces add once per ``batch_docs`` docs. Raises on non-finite sums (then
        unusable).
        """
        if self._spent:
            raise RuntimeError("MomentAccumulator: add after a releasing gather")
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
                x = xg[g.name] = features(src, g.blocks(), sel, work)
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
        moved.clear()
        if staged:
            self._add_staged(staged, pend, work)

    def _block_cols(self, p: Piece) -> int | None:
        """Columns per fp32 product block of a direct piece: ``cols`` (whole layout), else bounded blocks."""
        if self.whole:
            return self.cols
        return max(ALIGN, PRODUCT_BLOCK_BYTES // (4 * max(1, p.shape[0])) // ALIGN * ALIGN)

    def _product(self, p: Piece, a: int, b: int, x: Tensor, y: Tensor) -> Tensor:
        """fp32 product of columns (G, C) / target layers (yy_block) [a, b) of ``p``'s matrix."""
        if p.kind == "yy_block":
            sl = self.tgt.slot(p.slot)   # type: ignore[arg-type]
            yb = y.view(-1, len(sl.layers), sl.width).permute(1, 2, 0)[a:b]  # [layers, w, rows]
            return mm32(yb, yb.transpose(1, 2))
        return mm32(x.T, y[:, a:b])

    def _direct(self, p: Piece, part: Tensor, x: Tensor, y: Tensor) -> None:
        """``part += product`` of one chunk, in column blocks."""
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
        """Host pieces: per STAGE_BYTES block, float64-sum the buffered products on GPU, copy to a pinned buffer, add on
        the adder thread.
        """
        elems = STAGE_BYTES // 8
        if self._buf is None or self._buf.device != work:
            self._buf = torch.empty(elems, dtype=torch.float64, device=work)
        self._stage_bufs(work, elems)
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
                    busy.result()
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
        """Wait for every staged add / copy in flight; the first failure raises once all have finished."""
        err: BaseException | None = None
        for i, f in enumerate(self._busy):
            if f is not None:
                self._busy[i] = None
                try:
                    f.result()
                except BaseException as e:  # noqa: BLE001 - re-raised below
                    err = err or e
        if err is not None:
            raise err

    def _stage_bufs(self, work: torch.device, elems: int) -> list[Tensor]:
        """The two reused host staging blocks (page-locked for a GPU ``work`` device), at least ``elems`` float64."""
        pin = work.type == "cuda"
        if len(self._stage) != 2 or self._stage[0].numel() < elems or self._stage_pinned != pin:
            self._join()
            self._stage = [torch.empty(elems, dtype=torch.float64, pin_memory=pin) for _ in range(2)]
            self._stage_pinned = pin
        return self._stage

    def release(self) -> None:
        """Free every piece and the staging buffers; the accumulator is spent."""
        self._join()
        self.parts.clear()
        self.G.clear()
        for d in (self.C, self.yy_block):
            for v in d.values():
                v.clear()
        self._buf = None
        self._stage = []
        self._spent = True

    def _check(self, *, products: bool) -> None:
        """Raise on non-finite diagonal sums (one host sync per doc; collective under a sharded multi-rank plan)."""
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

    # -- whole tensors --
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
               into: Mapping[str, Tensor] | None = None, release: bool = False) -> dict[str, Tensor] | None:
        """The whole stats-file tensors as new float64 copies on ``device`` (rank 0 only with ``main_only``);
        collective. ``release`` frees each piece once copied, so peak host memory is the whole tensors plus one piece.
        """
        from kvt.dist import tp

        self.flush()
        device = torch.device(device)
        multi = self.plan.world > 1
        recv = not (multi and main_only) or tp.is_main
        comm = (tp.device() if tp.backend == "nccl" else torch.device("cpu")) if multi else None
        out: dict[str, Tensor] = {}
        k = 0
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
                else:
                    k = self._gather_piece(p, view, comm, main_only, k)   # type: ignore[arg-type]
                if release and p in self.parts:
                    del self.parts[p]
        self._join()
        if release:
            self.release()
        return out if recv else None

    def _gather_piece(self, p: Piece, view: Tensor | None, comm: torch.device, main_only: bool, k: int) -> int:
        """One piece of a multi-rank plan into ``view`` (broadcast or sent to rank 0); returns the next stage buffer."""
        import torch.distributed as dist

        from kvt.dist import tp

        n, unit, _align = _units(p.kind, p.shape)
        step = max(1, COMM_BYTES // unit)
        dim = 0 if p.kind == "yy_block" else 1
        for c in range(0, n, step):
            e = min(n, c + step)
            cut = (slice(c, e),) if p.kind == "yy_block" else (slice(None), slice(c, e))
            shp = tuple(e - c if i == dim else v for i, v in enumerate(p.shape))
            if not main_only:
                blk = torch.empty(shp, dtype=torch.float64, device=comm)
                if p.rank == tp.rank:
                    blk.copy_(self.parts[p][cut])
                tp.broadcast(blk, src=p.rank)
                if view is not None:
                    view[cut].copy_(blk)
                continue
            if p.rank == 0:
                if view is not None:
                    view[cut].copy_(self.parts[p][cut])
                continue
            if tp.rank == p.rank:
                dist.send(self.parts[p][cut].to(comm).contiguous(), dst=0)
            elif view is not None:
                blk = torch.empty(shp, dtype=torch.float64, device=comm)
                dist.recv(blk, src=p.rank)
                if blk.is_cuda and view.device.type == "cpu":
                    k = self._land(view[cut], blk, k)
                else:
                    view[cut].copy_(blk)
        return k

    def _land(self, dst: Tensor, blk: Tensor, k: int) -> int:
        """Copy a GPU block into host ``dst`` via pinned staging buffer ``k`` on the adder thread; returns the next
        buffer.
        """
        stage = self._stage_bufs(blk.device, max(COMM_BYTES // 8, blk.numel()))
        busy = self._busy[k]
        if busy is not None:
            busy.result()
        st = stage[k][:blk.numel()].view(blk.shape)
        st.copy_(blk, non_blocking=True)
        ready = torch.cuda.current_stream(blk.device).record_event()
        self._busy[k] = _adder().submit(_copy_staged, dst, st, ready)
        return k ^ 1

    # -- checkpoint state --
    def state(self) -> tuple[dict[str, Tensor], dict[str, object]]:
        """(tensors named as the stats file, ``{"n": {group: n}}``) for ``Checkpoint.save``; collective when sharded."""
        self.flush()
        if self.whole:
            return moment_tensors(self._groups()), {"n": dict(self.n)}
        return self.gather("cpu"), {"n": dict(self.n)}   # type: ignore[return-value]

    def load_state(self, tensors: Mapping[str, Tensor], state: Mapping[str, object]) -> None:
        """Restore a :meth:`state` exactly, so a resumed pass adds to bit-identical sums."""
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
        """:class:`Moments` of whole ``tensors`` with this pass's counts."""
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
        """The accumulated :class:`Moments` (whole layout: shared, not copied); collective when sharded."""
        self.flush()
        if self.whole:
            return Moments(groups=self._groups(), docs_sha=docs_sha, stride=stride, n_docs=n_docs,
                           target_cov=self.target_cov, scheme=MOMENTS_SCHEME)
        tensors = self.gather("cpu" if device is None else device)
        assert tensors is not None
        return self.moments(tensors, docs_sha=docs_sha, stride=stride, n_docs=n_docs)


# --- stats file ---
def moment_tensors(groups: Mapping[str, GroupMoments]) -> dict[str, Tensor]:
    """The stats-file tensor names of ``groups`` -> tensors (not copied)."""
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
    """``m`` with every tensor replaced by the same-named one of ``tensors`` (e.g. a host snapshot to write in
    background).
    """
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
    """The ``stats_key`` of ``m``, read off ``m`` plus ``context_len`` and both adapters' ``SLOT_SCHEME``."""
    return stats_key(source=source, receiver=receiver, docs_sha=m.docs_sha, stride=m.stride, context_len=context_len,
                     groups=tuple(gm.group for gm in m.groups.values()), target_cov=m.target_cov, scheme=m.scheme,
                     slot_schemes=slot_schemes, rules=rules)


def save_moments(path: Path, m: Moments, *, source: ModelSpec, receiver: ModelSpec, context_len: int,
                 slot_schemes: Mapping[str, str], rules: GlobalsConfig, tgt: CacheSpec) -> str:
    """Atomically write ``moments.safetensors`` (float64 tensors + canonical JSON metadata); returns its
    :func:`moments_key`.
    """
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
                        "widths": list(gm.group.widths), "n": gm.n,
                        **({"shared": list(gm.group.shared), "shared_widths": list(gm.group.shared_widths)}
                           if gm.group.shared else {}),
                        **({"slot_layers": [list(ls) for ls in gm.group.slot_layers]} if gm.group.slot_layers else {})}
                       for gm in m.groups.values()],
            "targets": targets, "source": plain(source.identity()), "receiver": plain(receiver.identity()),
            "slot_schemes": dict(slot_schemes), "globals": plain(rules.part("docs"))}
    save_safetensors_atomic(Path(path), moment_tensors(m.groups), {"kvt": canonical_json(meta)})
    return key


def load_moments(path: Path, device: str | torch.device = "cpu", *, data: bytearray | None = None) -> Moments:
    """Read a stats file (no mmap) into :class:`Moments` on ``device``; ``data`` = the file's bytes if already read."""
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
                         widths=tuple(gd["widths"]), shared=tuple(gd.get("shared", ())),
                         shared_widths=tuple(gd.get("shared_widths", ())),
                         slot_layers=tuple(tuple(ls) for ls in gd.get("slot_layers", ())))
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


def drop_shared(m: Moments, groups: Sequence[FeatureGroup]) -> Moments:
    """Moments of ``groups`` read off ``m`` whose groups have shared blocks appended (leading rows/cols); views, no
    copy.
    """
    if len(groups) != len(m.groups):
        raise ValueError(f"drop_shared: {len(groups)} groups vs {len(m.groups)} in the moments")
    out = {}
    for g, gm in zip(groups, m.groups.values(), strict=True):
        big = gm.group
        if g.shared or (g.slots, g.layers, g.widths, g.slot_layers) != (big.slots, big.layers, big.widths,
                                                                        big.slot_layers):
            raise ValueError(f"drop_shared: group {g} is not {big} without its shared blocks")
        n = g.n_features
        out[g.name] = GroupMoments(group=g, n=gm.n, G=gm.G[:n, :n], xs=gm.xs[:n],
                                   C={s: c[:n] for s, c in gm.C.items()}, ys=gm.ys, yy_diag=gm.yy_diag,
                                   yy_block=gm.yy_block)
    return Moments(groups=out, docs_sha=m.docs_sha, stride=m.stride, n_docs=m.n_docs, target_cov=m.target_cov,
                   scheme=m.scheme)


# --- device choice ---
def moments_device(speed: SpeedConfig, need_bytes: int, *, headroom: float = 0.8) -> torch.device:
    """``SpeedConfig.moments_device``: explicit as given; "auto" = the freest GPU if ``need_bytes`` fits in
    ``headroom``, else the host. Collective under tensor parallelism (this rank's GPU only if it fits on every rank).
    """
    from kvt.dist import tp

    if tp.active:  # tensor parallel: each rank's own GPU (never a shared one), or the host for every rank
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
    """``fraction`` of free GPU memory, or of available host memory, as a budget for temporary accumulators."""
    return int(fraction * free_bytes(device))


# --- legacy GLM layout ---
def from_layer_interleaved(legacy: Mapping[str, Tensor], *, n: int, group: FeatureGroup, targets: CacheSpec,
                           slot_order: tuple[str, ...]) -> GroupMoments:
    """Convert legacy GLM layer-interleaved moments (``legacy`` = G, C, yy, ys, xs) to a new-layout
    :class:`GroupMoments`. A pure permutation / split, so fits agree exactly up to the solve.
    """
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
