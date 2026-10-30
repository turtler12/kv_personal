"""TrainableMap: a frozen SlotMap + an ``AdapterConfig`` adapter per trainable target slot (``overrides`` per slot),
fp32 and differentiable (stage 2); ``fold()`` turns the current parameters back into a SlotMap.

Per map: ``y = x_c @ W0 + y_mean + residual(x_c @ P)`` (full: ``y = x_c @ W + y_mean``), one bf16 hi/lo GEMM per map,
exact up to float noise; x = the map's features (context taps: each tap block @ the frozen ``proj``). ``state_dict()``
holds exactly the trainable parameters; under TP each rank holds its output heads (``fold(gather=True)``: docs/TP.md).
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any

import torch
from torch import Tensor, nn

from kvt.config.schema import AdapterConfig
from kvt.gemm import mm32, split_bf16, split_mm
from kvt.maps.adapters import ADAPTERS, Adapter, own_blocks
from kvt.maps.artifact import SlotLayerMap, SlotMap, gather_heads
from kvt.models.base import Slots

if TYPE_CHECKING:
    from kvt.dist.shard import ShardPlan


def _name(t: int, slot: str, part: str) -> str:
    return f"L{t}__{slot}__{part}"


def _off_head0(plan: ShardPlan, m: SlotLayerMap) -> bool:
    """Whether this rank's shard of ``m`` (per-head means) lacks the slot's head 0."""
    from kvt.dist.shard_deltanet import slot_plan

    sub = slot_plan(plan, m.target_slot)
    return sub is not None and sub.kv.start > 0 and m.x_mean is not None and m.x_mean.shape[0] > 1


def _cpu(t: Tensor) -> Tensor:
    return t.detach().to("cpu", torch.float32).contiguous().clone()


# --- source runs ---
@dataclass(frozen=True)
class _Plan:
    """A map's source blocks in GEMM row order: sorted ``order``, each block's ``rows`` range, row ``perm`` (None:
    sorted).
    """

    order: tuple[int, ...]
    rows: tuple[tuple[int, int], ...]
    perm: Tensor | None


def _plan(inputs: Sequence[tuple[int, str]], widths: Sequence[int], device: torch.device) -> _Plan:
    slot_rank = {s: i for i, s in enumerate(dict.fromkeys(s for _, s in inputs))}
    order = tuple(sorted(range(len(inputs)), key=lambda i: (slot_rank[inputs[i][1]], inputs[i][0])))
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
    """The sorted source ``blocks`` as (2-D [B*T, k*w] view, row a, row b) per run of adjacent blocks, no copy."""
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
            j = i + 1  # adjacent but not one strided matrix: this block alone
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
    """For a group's n maps: ``x_i @ [W0_i | P_i]`` -> (frozen [n, M, nf], trainable [n, M, k]) fp32 columns.
    Gradient only for ``p``: ``dp_i = x_i^T @ dz_i``.
    """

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
        # trained columns in their own buffer so a residual that saves them keeps k columns alive, not the whole product
        frozen, trained = z[:, :, :nf], z[:, :, nf:].contiguous()
        ctx.mark_non_differentiable(frozen)
        ctx.set_materialize_grads(False)  # no zero gradient for the frozen columns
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


# --- groups ---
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
            m.y_mean is None, m.x_width, m.taps)


def _feature_inputs(m: SlotLayerMap) -> tuple[tuple[int, str], ...]:
    """One (layer, name) per feature block of ``m`` (W row order): its inputs, or with taps the base blocks + one per
    lag."""
    if m.proj is None:
        return m.inputs
    return m.inputs[:len(m.inputs) // (1 + len(m.taps))] + tuple((0, f"proj@{k}") for k in m.taps)


class TrainableMap(nn.Module):
    """See the module docstring. ``slots`` = trainable target slots (init order); ``tp`` = this rank's head shard."""

    def __init__(self, base: SlotMap, cfg: AdapterConfig, slots: Iterable[str], *,
                 device: str | torch.device = "cpu", tp: ShardPlan | None = None,
                 overrides: Mapping[str, AdapterConfig] | None = None) -> None:
        super().__init__()
        slots = tuple(slots)
        overrides = dict(overrides or {})
        stray = sorted(set(overrides) - set(slots))
        if stray:
            raise ValueError(f"adapter overrides for {stray}, which are not trainable slots {list(slots)}")
        self.cfgs: dict[str, AdapterConfig] = {s: overrides.get(s, cfg) for s in slots}
        """Each trainable slot's adapter config (``cfg`` unless overridden)."""
        if tp is not None and any(ADAPTERS[self.cfgs[m.target_slot].kind].centre == "first" and _off_head0(tp, m)
                                  for m in base.layers if m.target_slot in slots):
            raise ValueError("an mlp adapter is centred on head 0's mean: per-head means cannot be split over heads")
        base = base.shard(tp).to(lambda m: m.W.device if m.target_slot in slots else device)  # frozen slots run here
        self.tp = tp
        self.base, self.cfg, self.adapter = base, cfg, ADAPTERS[cfg.kind]
        self.device = torch.device(device)
        self.slots = slots
        missing = [s for s in self.slots if s not in base.target_slots()]
        if missing:
            raise ValueError(f"trainable slots {missing} are not in the map (have {base.target_slots()})")
        self._layers = {(m.target_layer, m.target_slot): m for m in base.layers}
        self._parts: dict[str, tuple[str, ...]] = {}
        groups: dict[tuple[object, ...], _Group] = {}
        for t in sorted({m.target_layer for m in base.layers}):
            for s in self.slots:
                m = self._layers.get((t, s))
                if m is None:
                    continue
                w0 = m.W.to(self.device, torch.float32)
                c = self.cfgs[s]
                if c.train_means:
                    init = torch.zeros(m.d_out, device=self.device) if m.y_mean is None else \
                        m.y_mean.to(self.device, torch.float32).clone()
                    self.register_parameter(_name(t, s, "y_mean"), nn.Parameter(init))
                params = ADAPTERS[c.kind].init(c, w0)
                self._parts[s] = tuple(params)
                for part, v in params.items():
                    self.register_parameter(_name(t, s, part), nn.Parameter(v))
                key = _group_key(m)
                if key not in groups:
                    groups[key] = _Group(s, [], len(groups))
                groups[key].maps.append(m)
        self._groups = list(groups.values())
        for g in self._groups:
            self._register_group(g)

    def _adapter(self, s: str) -> tuple[AdapterConfig, Adapter]:
        """(config, adapter) of trainable slot ``s``."""
        return self.cfgs[s], ADAPTERS[self.cfgs[s].kind]

    def _register_group(self, g: _Group) -> None:
        """The group's frozen buffers: ``hl``, ``x_mean``, ``cW`` = x_mean @ W0 (float64 product), ``y_mean`` unless
        trained, ``proj`` with context taps.
        """
        m0 = g.maps[0]
        cfg, adapter = self._adapter(g.slot)
        nf = m0.d_out if adapter.keeps_base else 0
        k = adapter.proj(cfg, self._params(m0.target_layer, g.slot)).shape[1]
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
        if m0.y_mean is not None and not cfg.train_means:
            ym = torch.stack([m.y_mean.to(self.device, torch.float32) for m in g.maps])
            self.register_buffer(f"G{g.index}__y_mean", ym, persistent=False)
        if m0.proj is not None:
            pj = torch.stack([m.proj.to(self.device, torch.float32) for m in g.maps])   # type: ignore[union-attr]
            self.register_buffer(f"G{g.index}__proj", pj, persistent=False)

    # --- access ---
    def _gbuf(self, g: _Group, part: str) -> Tensor | None:
        return getattr(self, f"G{g.index}__{part}", None)

    def _params(self, t: int, s: str) -> dict[str, Tensor]:
        return {part: getattr(self, _name(t, s, part)) for part in self._parts[s]}

    def trainable(self, t: int, s: str) -> bool:
        return (t, s) in self._layers and s in self.slots

    def extra_bytes(self) -> tuple[int, int]:
        """(kept, transient) fp32 bytes per prefix token beyond a plain low-rank map: tap features and MLP hidden rows
        autograd keeps, and the largest group's MLP temporaries while it maps (sizing only)."""
        kept = peak = 0
        for g in self._groups:
            hidden = int(getattr(self.cfgs[g.slot], "hidden", 0))
            kept += sum(4 * (len(m.taps) * (0 if m.proj is None else int(m.proj.shape[1])) + hidden) for m in g.maps)
            peak = max(peak, 4 * len(g.maps) * 3 * hidden)
        return kept, peak

    # --- forward ---
    def _features(self, g: _Group, i: int, src: Slots) -> list[Tensor]:
        """Map ``i`` of ``g``: its feature blocks in W row order (with taps: base blocks, then each lag's tap blocks
        @ ``proj`` as fp32 [B, T, r], no grad)."""
        m = g.maps[i]
        blocks = _blocks(m, src)
        if m.proj is None:
            return blocks
        pj = self._gbuf(g, "proj")
        assert pj is not None
        n = len(m.inputs) // (1 + len(m.taps))
        out = blocks[:n]
        with torch.no_grad():
            for j in range(1, 1 + len(m.taps)):
                x = torch.cat([b.to(self.device) for b in blocks[n * j:n * (j + 1)]], dim=-1)
                out.append(split_mm(x.reshape(-1, x.shape[-1]), pj[i]).reshape(*x.shape[:-1], -1))
        return out

    def _group_runs(self, g: _Group, src: Slots) -> list[list[tuple[Tensor, int, int]]]:
        """Each map's source runs (plans made, and ``hl`` rows permuted, on the first call)."""
        blocks = [self._features(g, i, src) for i in range(len(g.maps))]
        if not g.plans:
            hl = self._gbuf(g, "hl")
            assert hl is not None
            g.plans = [_plan(_feature_inputs(m), [b.shape[-1] for b in bl], self.device)
                       for m, bl in zip(g.maps, blocks, strict=True)]
            with torch.no_grad():
                for i, plan in enumerate(g.plans):
                    if plan.perm is not None:
                        hl[i] = hl[i, plan.perm]
        return [_runs([bl[i] for i in plan.order], plan.rows, self.device)
                for bl, plan in zip(blocks, g.plans, strict=True)]

    def _group(self, g: _Group, src: Slots) -> Tensor:
        """The group's mapped slots [n, M, d_out] fp32."""
        runs = self._group_runs(g, src)
        cfg, adapter = self._adapter(g.slot)
        par = [self._params(t, g.slot) for t in g.layers]
        stacked = {part: torch.stack([p[part] for p in par]) for part in self._parts[g.slot]}
        proj = adapter.proj(cfg, stacked)  # [n, d_in, k], input row order
        p = proj
        if any(plan.perm is not None for plan in g.plans):
            idx = torch.stack([torch.arange(proj.shape[1], device=self.device) if plan.perm is None else plan.perm
                               for plan in g.plans])
            p = proj.gather(1, idx[:, :, None].expand(-1, -1, proj.shape[2]))
        hl = self._gbuf(g, "hl")
        assert hl is not None
        zf, zp = _GroupProduct.apply(p, hl, hl.shape[2] // 2 - proj.shape[2], runs)
        xm = self._gbuf(g, "x_mean")
        c = None if xm is None else torch.bmm(xm, proj)  # [n, G, k]: x_mean @ P
        if adapter.keeps_base:
            cw = self._gbuf(g, "cW")
            y = zf if cw is None else zf - cw[:, None]
            if c is None:
                z = zp
            elif adapter.centre == "first" or c.shape[1] == 1:
                z = zp - c[:, :1]
            else:
                z = zp[:, :, None, :] - c[:, None]  # [n, M, G, k]: per out block
            r = adapter.residual(cfg, stacked, z)
        else:
            y, r = (zp if c is None else zp - own_blocks(c)[:, None]), None
        ym = (torch.stack([getattr(self, _name(t, g.slot, "y_mean")) for t in g.layers]) if cfg.train_means
              else self._gbuf(g, "y_mean"))
        if ym is not None:
            y = y + ym[:, None]
        return y if r is None else y + r

    def forward(self, src: Slots, only: Collection[str] | None = None) -> Slots:
        """Source slots [B, T, w] per layer -> target slots [B, T, d_out] fp32 (None for unmapped layers); ``only``
        limits slots.
        """
        out: Slots = {s: [None] * self.base.n_target_layers for s in self.base.target_slots()
                      if only is None or s in only}
        for g in self._groups:
            if g.slot not in out:
                continue
            y = self._group(g, src)
            lead = _blocks(g.maps[0], src)[0].shape[:-1]
            for t, yi in zip(g.layers, y.unbind(0), strict=True):  # unbind: one stacked gradient in backward
                out[g.slot][t] = yi.reshape(*lead, -1)
        for m in self.base.layers:
            if m.target_slot in out and not self.trainable(m.target_layer, m.target_slot):
                x = torch.cat([b.to(self.device) for b in _blocks(m, src)], dim=-1)
                out[m.target_slot][m.target_layer] = m.apply(x, dtype=torch.float32)
        return out

    # --- fold ---
    def fold(self, *, gather: bool = False) -> SlotMap:
        """The current parameters as a CPU fp32 SlotMap; ``gather=True`` all-gathers every rank's heads (collective)."""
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
                cfg, adapter = self._adapter(s)
                p = {k: _cpu(v) for k, v in self._params(t, s).items()}
                w, mlp = adapter.fold(cfg, p, _cpu(m.W))
                ym = getattr(self, _name(t, s, "y_mean")) if cfg.train_means else m.y_mean
                layers.append(replace(m, W=w, y_mean=None if ym is None else _cpu(ym), mlp=mlp))   # proj kept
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
