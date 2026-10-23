"""TrainableMap: a frozen SlotMap + an ``AdapterConfig`` adapter (``kvt.maps.adapters``) on its trainable target
slots, fp32 and differentiable (stage 2). ``fold()`` turns the current parameters back into a SlotMap.

Per (target layer t, trainable slot s) with base ``W0`` [d_in, d_out], ``x_mean`` [G, d_in] (or none) and ``y_mean``
[d_out] (or none), on source features ``x`` (the SlotMap input order), ``x_c = x - x_mean`` (per out block g when
G > 1), ``x_0 = x - x_mean[0]`` and the adapter's trainable projection ``P`` (lowrank ``A``, mlp ``U``, full ``W``)::

    y = x_c @ W0 + y_mean + residual(z)     z = x_c @ P (lowrank; per block g when G > 1) or x_0 @ P (mlp)
    y = x_c @ W + y_mean                    (full: P = W)

The order of operations is the old ``distill.DocObjective.map_layer`` one (base product, + mean, + residual), in fp32.
``train_means`` trains ``y_mean`` too (a base without y_mean starts from zeros). Slots that are not trainable (GLM
``index``) and layers of slots outside ``slots`` are applied frozen in fp32 (``SlotLayerMap.apply``), without
parameters.

Speed (exact up to float noise):

* every map is ONE product of the bf16 source features with ``[W0 | P]``: ``[W0 | P]`` is split into bf16 ``hi + lo``
  parts (``kvt.gemm``; the trainable columns are rewritten at every call), so the product is one bf16 tensor-core
  GEMM with fp32 accumulation, about 1e-5 relative to the fp32 product (a bf16 ``x`` is exact), far below the bf16
  rounding of the receiver cache that follows;
* the source features are never copied: ``kvt.maps.bridge.source_slots`` stores each slot's layers as views of one
  buffer, so a band of consecutive source layers is one strided 2-D view (W0's rows are permuted once into (slot,
  ascending layer) order, so a band is consecutive whatever its input order);
* centering is linear: ``x_c @ M = x @ M - x_mean @ M`` (``x_mean @ W0`` is a constant, ``x_mean @ P`` a [G, n]
  product per call), so no fp32 copy of ``x`` is made;
* the maps of one slot with the same shapes form a GROUP that runs as one autograd function (:class:`_GroupProduct`):
  per map only its GEMM (forward) and ``x^T @ dz`` (backward, ``dz`` split into three bf16 parts, about fp32
  accuracy) are separate kernels; the splits, the centering, the residual (batched GEMMs) and the means run once per
  group, so a short prefix is not bound by per-map launch and Python overhead. Backward saves only the source views,
  which live anyway, and computes no gradient for W0.

Tensor parallelism (``docs/TP.md``): ``tp=plan`` builds the map of one rank of a head-sharded receiver on the base's
:meth:`~kvt.maps.artifact.SlotMap.shard` (its OUTPUT heads only): lowrank ``B``, mlp ``V``, full ``W`` and the trained
``y_mean`` hold the rank's columns, while ``A`` / ``U`` / ``b1`` (input side) are whole and drawn exactly as at TP 1
(the draws' shapes do not depend on the outputs), so every rank starts at the TP-1 init's columns. Their gradients
are partial per rank: the trainer all-reduces the shared ones (``A``, ``U``, ``b1``) and, when world > n_kv, the
columns of a KV head replicated over ranks. ``fold(gather=True)`` gives the whole map (collective).

Init draws run in target-layer order, then ``slots`` order (old order: per layer key then value; GQA ``("k", "v")``,
MLA ``("rope_k", "latent")``). Parameters stay one per (map, part); frozen tensors are non-persistent buffers, so
``state_dict()`` holds exactly the trainable parameters (checkpoints, best snapshots).
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any

import torch
from torch import Tensor, nn

from kvt.config.schema import AdapterConfig
from kvt.gemm import mm32, split_bf16
from kvt.maps.adapters import ADAPTERS, own_blocks
from kvt.maps.artifact import SlotLayerMap, SlotMap, gather_heads
from kvt.models.base import Slots

if TYPE_CHECKING:
    from kvt.dist.shard import ShardPlan


def _name(t: int, slot: str, part: str) -> str:
    return f"L{t}__{slot}__{part}"


def _off_head0(plan: ShardPlan, m: SlotLayerMap) -> bool:
    """Whether this rank's shard of ``m`` (per-head means) lacks the slot's head 0 (the slot's own heads:
    :func:`kvt.dist.shard_deltanet.slot_plan`)."""
    from kvt.dist.shard_deltanet import slot_plan

    sub = slot_plan(plan, m.target_slot)
    return sub is not None and sub.kv.start > 0 and m.x_mean is not None and m.x_mean.shape[0] > 1


def _cpu(t: Tensor) -> Tensor:
    return t.detach().to("cpu", torch.float32).contiguous().clone()


# ------------------------------------------------------------------------------------------------- source runs
@dataclass(frozen=True)
class _Plan:
    """A map's source blocks in GEMM row order: ``order`` = input indices sorted by (slot first appearance, layer),
    ``rows`` = each sorted block's [a, b) row range, ``perm`` = the row permutation (None: inputs already sorted)."""

    order: tuple[int, ...]
    rows: tuple[tuple[int, int], ...]
    perm: Tensor | None


def _plan(m: SlotLayerMap, widths: Sequence[int], device: torch.device) -> _Plan:
    slot_rank = {s: i for i, s in enumerate(dict.fromkeys(s for _, s in m.inputs))}
    order = tuple(sorted(range(len(m.inputs)), key=lambda i: (slot_rank[m.inputs[i][1]], m.inputs[i][0])))
    starts = [sum(widths[:i]) for i in range(len(widths))]
    rows, at = [], 0
    for i in order:
        rows.append((at, at + widths[i]))
        at += widths[i]
    perm = None
    if list(order) != sorted(order):
        perm = torch.cat([torch.arange(starts[i], starts[i] + widths[i]) for i in order]).to(device)
    return _Plan(order, tuple(rows), perm)


def _adjacent(a: Tensor, b: Tensor) -> bool:
    """``b`` is the view right after ``a`` in the same buffer (same shape / strides, offset by a's width)."""
    return (a.dtype == b.dtype and a.shape == b.shape and a.stride() == b.stride() and a.stride(-1) == 1
            and b.storage_offset() == a.storage_offset() + a.shape[-1]
            and a.untyped_storage().data_ptr() == b.untyped_storage().data_ptr())


def _runs(blocks: Sequence[Tensor], rows: Sequence[tuple[int, int]], device: torch.device
          ) -> list[tuple[Tensor, int, int]]:
    """The sorted source ``blocks`` [B, T, w] as (2-D [B*T, k*w] view, row a, row b) per maximal run of adjacent
    blocks (no copy); blocks on another device are concatenated and moved as one run."""
    if any(t.device != device for t in blocks):
        x = torch.cat([t.to(device) for t in blocks], dim=-1)
        return [(x.reshape(-1, x.shape[-1]), rows[0][0], rows[-1][1])]
    out = []
    i = 0
    while i < len(blocks):
        j = i + 1
        while j < len(blocks) and _adjacent(blocks[j - 1], blocks[j]):
            j += 1
        t, width = blocks[i], rows[j - 1][1] - rows[i][0]
        if j - i > 1 and not (t.ndim == 3 and t.stride(1) >= width
                              and (t.shape[0] == 1 or t.stride(0) == t.shape[1] * t.stride(1))):
            j = i + 1                            # adjacent but not one strided matrix: this block alone
        v = t if j - i == 1 else t.as_strided((t.shape[0] * t.shape[1], width), (t.stride(1), 1))
        out.append((v.reshape(-1, v.shape[-1]), rows[i][0], rows[j - 1][1]))
        i = j
    return out


def _split3(g: Tensor) -> Tensor:
    """fp32 ``g`` [..., k] as bf16 ``[g1 | g2 | g3]`` [..., 3k] with g1 + g2 + g3 = g to ~2^-24 relative."""
    g1 = g.to(torch.bfloat16)
    r = g - g1.float()
    g2 = r.to(torch.bfloat16)
    return torch.cat([g1, g2, (r - g2.float()).to(torch.bfloat16)], dim=-1)


class _GroupProduct(torch.autograd.Function):
    """For the n maps of a group: ``x_i @ [W0_i | P_i]`` -> (frozen columns [n, M, nf], trainable columns [n, M, k])
    in fp32 (module doc). ``hl`` = the [n, d_in, 2N] bf16 buffer ``[hi(W0 | P) | lo(W0 | P)]`` (rows in each map's
    plan order); its trainable columns are rewritten from ``p`` [n, d_in, k] (fp32, plan row order) at every call.
    ``runs[i]`` = map i's source runs (view, row a, row b). A bf16 run is exact in bf16; an fp32 run is split too.
    Gradient only for ``p``: ``dp_i = x_i^T @ dz_i``."""

    @staticmethod
    def forward(ctx: Any, p: Tensor, hl: Tensor, nf: int,  # type: ignore[override]
                runs: list[list[tuple[Tensor, int, int]]]) -> tuple[Tensor, Tensor]:
        n_cols = hl.shape[2] // 2
        p_hi, p_lo = split_bf16(p)
        hl[:, :, nf:n_cols].copy_(p_hi)
        hl[:, :, n_cols + nf:].copy_(p_lo)
        m = runs[0][0][0].shape[0]
        z = p.new_empty(len(runs), m, n_cols)
        for i, per in enumerate(runs):
            for j, (x, a, b) in enumerate(per):
                x_hi, x_lo = split_bf16(x)
                o = mm32(x_hi, hl[i, a:b])
                if x_lo is not None:
                    o[:, :n_cols] += mm32(x_lo, hl[i, a:b, :n_cols])
                if j == 0:
                    torch.add(o[:, :n_cols], o[:, n_cols:], out=z[i])
                else:
                    z[i] += o[:, :n_cols]
                    z[i] += o[:, n_cols:]
        ctx.runs, ctx.d_in = runs, p.shape[1]
        # the trained columns in their own buffer: a residual that saves them (lowrank on an uncentred map saves z
        # itself) then keeps k columns alive, not the whole fp32 product
        frozen, trained = z[:, :, :nf], z[:, :, nf:].contiguous()
        ctx.mark_non_differentiable(frozen)
        ctx.set_materialize_grads(False)          # no zero gradient for the frozen columns
        return frozen, trained

    @staticmethod
    def backward(ctx: Any, _g_frozen: Tensor | None, g: Tensor | None):  # type: ignore[override]  # noqa: ANN205
        if g is None:
            return None, None, None, None
        k = g.shape[2]
        gg = _split3(g)
        dp = g.new_zeros(len(ctx.runs), ctx.d_in, k)
        for i, per in enumerate(ctx.runs):
            for x, a, b in per:
                x_hi, x_lo = split_bf16(x)
                dp[i, a:b] += mm32(x_hi.t(), gg[i]).view(b - a, 3, k).sum(1)
                if x_lo is not None:
                    dp[i, a:b] += mm32(x_lo.t(), gg[i, :, :k])
        return dp, None, None, None


# ------------------------------------------------------------------------------------------------- groups
@dataclass
class _Group:
    """Maps of one slot with equal shapes and centering, in target-layer order; ``index`` names its buffers."""

    slot: str
    maps: list[SlotLayerMap]
    index: int
    plans: list[_Plan] = field(default_factory=list)

    @property
    def layers(self) -> list[int]:
        return [m.target_layer for m in self.maps]


def _group_key(m: SlotLayerMap) -> tuple[object, ...]:
    return (m.target_slot, m.d_in, m.d_out, m.heads, None if m.x_mean is None else m.x_mean.shape[0],
            m.y_mean is None)


class TrainableMap(nn.Module):
    """See the module docstring. ``slots`` = the trainable target slots, in init order; every one must be in the map.
    ``tp`` = the receiver's head shard (``receiver.tp``): this rank's output heads only (module doc)."""

    def __init__(self, base: SlotMap, cfg: AdapterConfig, slots: Iterable[str], *,
                 device: str | torch.device = "cpu", tp: ShardPlan | None = None) -> None:
        super().__init__()
        slots = tuple(slots)
        if tp is not None and ADAPTERS[cfg.kind].centre == "first" and any(
                _off_head0(tp, m) for m in base.layers if m.target_slot in slots):
            raise ValueError("an mlp adapter is centred on head 0's mean: per-head means cannot be split over heads")
        base = base.shard(tp)
        self.tp = tp
        self.base, self.cfg, self.adapter = base, cfg, ADAPTERS[cfg.kind]
        self.device = torch.device(device)
        self.slots = slots
        missing = [s for s in self.slots if s not in base.target_slots()]
        if missing:
            raise ValueError(f"trainable slots {missing} are not in the map (have {base.target_slots()})")
        self._layers = {(m.target_layer, m.target_slot): m for m in base.layers}
        self._parts: tuple[str, ...] = ()
        groups: dict[tuple[object, ...], _Group] = {}
        for t in sorted({m.target_layer for m in base.layers}):
            for s in self.slots:
                m = self._layers.get((t, s))
                if m is None:
                    continue
                w0 = m.W.to(self.device, torch.float32)
                if cfg.train_means:
                    init = torch.zeros(m.d_out, device=self.device) if m.y_mean is None else \
                        m.y_mean.to(self.device, torch.float32).clone()
                    self.register_parameter(_name(t, s, "y_mean"), nn.Parameter(init))
                params = self.adapter.init(cfg, w0)
                self._parts = tuple(params)
                for part, v in params.items():
                    self.register_parameter(_name(t, s, part), nn.Parameter(v))
                key = _group_key(m)
                if key not in groups:
                    groups[key] = _Group(s, [], len(groups))
                groups[key].maps.append(m)
        self._groups = list(groups.values())
        for g in self._groups:
            self._register_group(g)

    def _register_group(self, g: _Group) -> None:
        """The group's frozen buffers: ``hl`` [n, d_in, 2N], ``x_mean`` [n, G, d_in], ``cW`` = x_mean @ W0 per out
        block [n, d_out] (float64 product), ``y_mean`` [n, d_out] (unless trained)."""
        m0 = g.maps[0]
        nf = m0.d_out if self.adapter.keeps_base else 0
        k = self.adapter.proj(self.cfg, self._params(m0.target_layer, g.slot)).shape[1]
        hl = torch.zeros(len(g.maps), m0.d_in, 2 * (nf + k), dtype=torch.bfloat16, device=self.device)
        for i, m in enumerate(g.maps):
            if nf:
                hl[i, :, :nf], hl[i, :, nf + k:2 * nf + k] = split_bf16(m.W.to(self.device, torch.float32))
        self.register_buffer(f"G{g.index}__hl", hl, persistent=False)
        if m0.x_mean is not None:
            xm = torch.stack([m.x_mean.to(self.device, torch.float32) for m in g.maps])
            self.register_buffer(f"G{g.index}__x_mean", xm, persistent=False)
            if nf:
                cw = torch.stack([own_blocks(m.x_mean.to(self.device).double() @ m.W.to(self.device).double())
                                  for m in g.maps]).float()
                self.register_buffer(f"G{g.index}__cW", cw, persistent=False)
        if m0.y_mean is not None and not self.cfg.train_means:
            ym = torch.stack([m.y_mean.to(self.device, torch.float32) for m in g.maps])
            self.register_buffer(f"G{g.index}__y_mean", ym, persistent=False)

    # ------------------------------------------------------------------------------------------------ access
    def _gbuf(self, g: _Group, part: str) -> Tensor | None:
        return getattr(self, f"G{g.index}__{part}", None)

    def _params(self, t: int, s: str) -> dict[str, Tensor]:
        return {part: getattr(self, _name(t, s, part)) for part in self._parts}

    def trainable(self, t: int, s: str) -> bool:
        return (t, s) in self._layers and s in self.slots

    # ------------------------------------------------------------------------------------------------ forward
    def _group_runs(self, g: _Group, src: Slots) -> list[list[tuple[Tensor, int, int]]]:
        """Each map's source runs (plans made, and ``hl`` rows permuted, on the first call)."""
        blocks = [_blocks(m, src) for m in g.maps]
        if not g.plans:
            hl = self._gbuf(g, "hl")
            assert hl is not None
            g.plans = [_plan(m, [b.shape[-1] for b in bl], self.device) for m, bl in zip(g.maps, blocks, strict=True)]
            with torch.no_grad():
                for i, plan in enumerate(g.plans):
                    if plan.perm is not None:
                        hl[i] = hl[i, plan.perm]
        return [_runs([bl[i] for i in plan.order], plan.rows, self.device)
                for bl, plan in zip(blocks, g.plans, strict=True)]

    def _group(self, g: _Group, src: Slots) -> Tensor:
        """The group's mapped slots [n, M, d_out] fp32 (module doc)."""
        runs = self._group_runs(g, src)
        par = [self._params(t, g.slot) for t in g.layers]
        stacked = {part: torch.stack([p[part] for p in par]) for part in self._parts}
        proj = self.adapter.proj(self.cfg, stacked)                     # [n, d_in, k], input row order
        p = proj
        if any(plan.perm is not None for plan in g.plans):
            idx = torch.stack([torch.arange(proj.shape[1], device=self.device) if plan.perm is None else plan.perm
                               for plan in g.plans])
            p = proj.gather(1, idx[:, :, None].expand(-1, -1, proj.shape[2]))
        hl = self._gbuf(g, "hl")
        assert hl is not None
        zf, zp = _GroupProduct.apply(p, hl, hl.shape[2] // 2 - proj.shape[2], runs)
        xm = self._gbuf(g, "x_mean")
        c = None if xm is None else torch.bmm(xm, proj)                  # [n, G, k]: x_mean @ P
        if self.adapter.keeps_base:
            cw = self._gbuf(g, "cW")
            y = zf if cw is None else zf - cw[:, None]
            if c is None:
                z = zp
            elif self.adapter.centre == "first" or c.shape[1] == 1:
                z = zp - c[:, :1]
            else:
                z = zp[:, :, None, :] - c[:, None]                       # [n, M, G, k]: per out block
            r = self.adapter.residual(self.cfg, stacked, z)
        else:
            y, r = (zp if c is None else zp - own_blocks(c)[:, None]), None
        ym = (torch.stack([getattr(self, _name(t, g.slot, "y_mean")) for t in g.layers]) if self.cfg.train_means
              else self._gbuf(g, "y_mean"))
        if ym is not None:
            y = y + ym[:, None]
        return y if r is None else y + r

    def forward(self, src: Slots, only: Collection[str] | None = None) -> Slots:
        """Source slots (RoPE-free, per source layer [B, T, w]) -> target slots [B, T, d_out] fp32 on ``device``
        (None for layers without a map); ``only`` = compute these target slots alone. Trainable layers are
        differentiable in the adapter parameters."""
        out: Slots = {s: [None] * self.base.n_target_layers for s in self.base.target_slots()
                      if only is None or s in only}
        for g in self._groups:
            if g.slot not in out:
                continue
            y = self._group(g, src)
            lead = _blocks(g.maps[0], src)[0].shape[:-1]
            for t, yi in zip(g.layers, y.unbind(0), strict=True):      # unbind: one stacked gradient in backward
                out[g.slot][t] = yi.reshape(*lead, -1)
        for m in self.base.layers:
            if m.target_slot in out and not self.trainable(m.target_layer, m.target_slot):
                x = torch.cat([b.to(self.device) for b in _blocks(m, src)], dim=-1)
                out[m.target_slot][m.target_layer] = m.apply(x, dtype=torch.float32)
        return out

    # ------------------------------------------------------------------------------------------------ fold
    def fold(self, *, gather: bool = False) -> SlotMap:
        """The current parameters as a SlotMap (fp32, CPU, folded on CPU): the adapter's W / MlpResidual and the
        (trained) ``y_mean``. Frozen layers and ``meta`` are the base's. A tensor-parallel map folds its rank's heads;
        ``gather=True`` all-gathers every rank's into the whole map (:func:`~kvt.maps.artifact.gather_heads`;
        collective: every rank calls it)."""
        local = self._fold()
        return gather_heads(local, self.tp) if gather else local

    def _fold(self) -> SlotMap:
        cpu_base = self.base.to("cpu")
        layers = []
        with torch.no_grad():
            for m in cpu_base.layers:
                t, s = m.target_layer, m.target_slot
                if not self.trainable(t, s):
                    layers.append(m)
                    continue
                p = {k: _cpu(v) for k, v in self._params(t, s).items()}
                w, mlp = self.adapter.fold(self.cfg, p, _cpu(m.W))
                ym = getattr(self, _name(t, s, "y_mean")) if self.cfg.train_means else m.y_mean
                layers.append(SlotLayerMap(target_layer=t, target_slot=s, inputs=m.inputs, heads=m.heads, W=w,
                                           x_mean=m.x_mean, y_mean=None if ym is None else _cpu(ym), mlp=mlp))
        return replace(cpu_base, layers=tuple(layers))


def _blocks(m: SlotLayerMap, src: Slots) -> list[Tensor]:
    """The source tensors of ``m.inputs`` [B, T, w] in input order."""
    out = []
    for layer, slot in m.inputs:
        per = src.get(slot)
        t = None if per is None or layer >= len(per) else per[layer]
        if t is None:
            raise KeyError(f"map L{m.target_layer}.{m.target_slot} needs source slot {slot!r} of layer {layer}")
        out.append(t)
    return out
