"""TrainableMap: a frozen SlotMap + an ``AdapterConfig`` adapter on its trainable target slots, fp32 and
differentiable (stage 2). ``fold()`` turns the current parameters back into a SlotMap.

Per (target layer t, trainable slot s) with base ``W0`` [d_in, d_out], ``x_mean`` [G, d_in] (or none) and ``y_mean``
[d_out] (or none), on concatenated source features ``x`` (the SlotMap input order) and ``x_c = x - x_mean`` (per out
block g when G > 1)::

    lowrank:  y = x_c @ W0 + y_mean + scale * ((x_c @ A) @ B)      A ~ N(0, init_std^2) [d_in, r], B = 0 [r, d_out]
    mlp:      y = x_c @ W0 + y_mean + act(x_c @ U + b1) @ V        U ~ N(0, init_std^2), b1 = 0, V = 0
    full:     y = x_c @ W + y_mean                                 W initialised at W0

``scale`` = ``alpha / rank`` (1 when ``alpha`` is None). Every adapter starts exactly at the base. The order of
operations is the old ``distill.DocObjective.map_layer`` one (base product, + mean, + residual), in fp32 with one
[d_in, d_out] GEMM (training never used the per-head eval einsum). ``train_means`` trains ``y_mean`` only (the old
``init_trainable``; a base without y_mean starts from zeros). Slots that are not trainable (GLM ``index``) and layers
of slots outside ``slots`` are applied frozen in fp32 (``SlotLayerMap.apply``), without parameters.

Init draws use the global RNG of ``device`` in target-layer order, then ``slots`` order (old order: per layer key then
value; GQA ``("k", "v")``, MLA ``("rope_k", "latent")``), so a seeded run draws the old init. Frozen tensors are
non-persistent buffers: ``state_dict()`` holds exactly the trainable parameters (checkpoints, best snapshots).
``recompute = True`` re-runs each layer map in backward (``torch.utils.checkpoint``; exact), as the old map did.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import replace

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from kvt.config.schema import AdapterConfig
from kvt.maps.artifact import MlpResidual, SlotLayerMap, SlotMap
from kvt.models.base import Slots


def _name(t: int, slot: str, part: str) -> str:
    return f"L{t}__{slot}__{part}"


def _act(h: Tensor, activation: str) -> Tensor:
    if activation == "gelu_erf":
        return F.gelu(h)
    raise ValueError(f"unknown adapter activation {activation!r}")


class TrainableMap(nn.Module):
    """See the module docstring. ``slots`` = the trainable target slots, in init order; every one must be in the map."""

    def __init__(self, base: SlotMap, cfg: AdapterConfig, slots: Iterable[str], *,
                 device: str | torch.device = "cpu") -> None:
        super().__init__()
        self.base, self.cfg = base, cfg
        self.device = torch.device(device)
        self.slots = tuple(slots)
        missing = [s for s in self.slots if s not in base.target_slots()]
        if missing:
            raise ValueError(f"trainable slots {missing} are not in the map (have {base.target_slots()})")
        self.recompute = False
        self.scale = 1.0 if cfg.alpha is None else float(cfg.alpha) / cfg.rank
        self._layers = {(m.target_layer, m.target_slot): m for m in base.layers}
        self._order = [(t, s) for t in sorted({m.target_layer for m in base.layers}) for s in self.slots
                       if (t, s) in self._layers]
        dev = self.device
        for t, s in self._order:
            m = self._layers[(t, s)]
            self.register_buffer(_name(t, s, "W0"), m.W.to(dev, torch.float32), persistent=False)
            if m.x_mean is not None:
                self.register_buffer(_name(t, s, "x_mean"), m.x_mean.to(dev, torch.float32), persistent=False)
            ym = m.y_mean
            if cfg.train_means:
                init = torch.zeros(m.d_out, device=dev) if ym is None else ym.to(dev, torch.float32).clone()
                self.register_parameter(_name(t, s, "y_mean"), nn.Parameter(init))
            elif ym is not None:
                self.register_buffer(_name(t, s, "y_mean"), ym.to(dev, torch.float32), persistent=False)
            if cfg.kind == "lowrank":
                a = torch.randn(m.d_in, cfg.rank, device=dev) * cfg.init_std
                self.register_parameter(_name(t, s, "A"), nn.Parameter(a))
                self.register_parameter(_name(t, s, "B"), nn.Parameter(torch.zeros(cfg.rank, m.d_out, device=dev)))
            elif cfg.kind == "mlp":
                u = torch.randn(m.d_in, cfg.hidden, device=dev) * cfg.init_std
                self.register_parameter(_name(t, s, "U"), nn.Parameter(u))
                self.register_parameter(_name(t, s, "b1"), nn.Parameter(torch.zeros(cfg.hidden, device=dev)))
                self.register_parameter(_name(t, s, "V"), nn.Parameter(torch.zeros(cfg.hidden, m.d_out, device=dev)))
            elif cfg.kind == "full":
                self.register_parameter(_name(t, s, "W"), nn.Parameter(m.W.to(dev, torch.float32).clone()))
            else:
                raise ValueError(f"unknown adapter kind {cfg.kind!r}")

    # ------------------------------------------------------------------------------------------------ access
    def _get(self, t: int, s: str, part: str) -> Tensor | None:
        return getattr(self, _name(t, s, part), None)

    def trainable(self, t: int, s: str) -> bool:
        return (t, s) in self._layers and s in self.slots

    # ------------------------------------------------------------------------------------------------ forward
    def _centered(self, t: int, s: str, x: Tensor, heads: int) -> Tensor:
        """``x`` [B, T, d_in] centered: [B, T, d_in] (G = 1 / no mean) or [B, H, T, d_in] (G = heads > 1)."""
        xm = self._get(t, s, "x_mean")
        if xm is None:
            return x
        if xm.shape[0] == 1:
            return x - xm[0]
        return x.unsqueeze(1) - xm[None, :, None, :]

    @staticmethod
    def _matmul(xc: Tensor, w: Tensor, heads: int) -> Tensor:
        """``xc @ w`` -> [B, T, d_out]; per out block g with its own centering when ``xc`` is [B, H, T, d_in]."""
        if xc.ndim == 3:
            return xc @ w
        b, h, t, _ = xc.shape
        wh = w.reshape(w.shape[0], h, -1).permute(1, 0, 2)
        return torch.einsum("bhtf,hfd->bthd", xc, wh).reshape(b, t, -1)

    def _layer(self, t: int, s: str, x: Tensor) -> Tensor:
        m = self._layers[(t, s)]
        cfg = self.cfg
        x = x.to(self.device, torch.float32)
        xc = self._centered(t, s, x, m.heads)
        w = self._get(t, s, "W") if cfg.kind == "full" else self._get(t, s, "W0")
        y = self._matmul(xc, w, m.heads)
        ym = self._get(t, s, "y_mean")
        if ym is not None:
            y = y + ym
        if cfg.kind == "lowrank":
            a, b = self._get(t, s, "A"), self._get(t, s, "B")
            if xc.ndim == 3:
                y = y + self.scale * ((xc @ a) @ b)
            else:
                y = y + self.scale * self._matmul(xc @ a, b, m.heads)
        elif cfg.kind == "mlp":
            x0 = x if self._get(t, s, "x_mean") is None else x - self._get(t, s, "x_mean")[0]
            y = y + _act(x0 @ self._get(t, s, "U") + self._get(t, s, "b1"), cfg.activation) @ self._get(t, s, "V")
        return y

    def forward(self, src: Slots) -> Slots:
        """Source slots (RoPE-free, per source layer [B, T, w]) -> target slots [B, T, d_out] fp32 on ``device``
        (None for layers without a map). Trainable layers are differentiable in the adapter parameters."""
        out: Slots = {s: [None] * self.base.n_target_layers for s in self.base.target_slots()}
        grad = torch.is_grad_enabled()
        for m in self.base.layers:
            x = _inputs(m, src)
            if self.trainable(m.target_layer, m.target_slot):
                if self.recompute and grad:
                    y = checkpoint(self._layer, m.target_layer, m.target_slot, x, use_reentrant=False)
                else:
                    y = self._layer(m.target_layer, m.target_slot, x)
            else:
                y = m.apply(x.to(self.device), dtype=torch.float32)
            out[m.target_slot][m.target_layer] = y
        return out

    # ------------------------------------------------------------------------------------------------ fold
    def fold(self) -> SlotMap:
        """The current parameters as a SlotMap (fp32, CPU): lowrank -> ``W0 + scale * A @ B``; full -> ``W``; mlp ->
        ``W0`` + the residual (``MlpResidual``, activation recorded); trained ``y_mean`` written back. Frozen layers
        and ``meta`` are the base's."""
        cpu_base = self.base.to("cpu")
        layers = []
        for m in cpu_base.layers:
            t, s = m.target_layer, m.target_slot
            if not self.trainable(t, s):
                layers.append(m)
                continue
            with torch.no_grad():
                w0 = self._get(t, s, "W0")
                ym = self._get(t, s, "y_mean")
                mlp = None
                if self.cfg.kind == "lowrank":
                    w = w0 + self.scale * (self._get(t, s, "A") @ self._get(t, s, "B"))
                elif self.cfg.kind == "full":
                    w = self._get(t, s, "W")
                else:
                    w = w0
                    mlp = MlpResidual(up=_cpu(self._get(t, s, "U")), b1=_cpu(self._get(t, s, "b1")),
                                      down=_cpu(self._get(t, s, "V")), activation=self.cfg.activation)
                layers.append(SlotLayerMap(target_layer=t, target_slot=s, inputs=m.inputs, heads=m.heads, W=_cpu(w),
                                           x_mean=m.x_mean, y_mean=None if ym is None else _cpu(ym), mlp=mlp))
        return replace(cpu_base, layers=tuple(layers))

    def snapshot(self) -> dict[str, Tensor]:
        """Detached copies of the trainable parameters (best checkpoint)."""
        return {n: p.detach().clone() for n, p in self.named_parameters()}


def _inputs(m: SlotLayerMap, src: Slots) -> Tensor:
    pieces = []
    for layer, slot in m.inputs:
        per = src.get(slot)
        t = None if per is None or layer >= len(per) else per[layer]
        if t is None:
            raise KeyError(f"map L{m.target_layer}.{m.target_slot} needs source slot {slot!r} of layer {layer}")
        pieces.append(t)
    dev = pieces[0].device
    return torch.cat([p.to(dev) for p in pieces], dim=-1) if len(pieces) > 1 else pieces[0]


def _cpu(t: Tensor) -> Tensor:
    return t.detach().to("cpu", torch.float32).contiguous().clone()


def slotmap_mapper(slotmap: SlotMap, dtype: torch.dtype):  # noqa: ANN201 - Callable[[Slots], Slots]
    """The eval-path mapper of a SlotMap (``SlotMap.apply`` in ``dtype``: the bf16 eval arithmetic)."""
    return lambda src: slotmap.apply(src, dtype=dtype)
