"""TrainableMap: a frozen SlotMap + an ``AdapterConfig`` adapter (``kvt.maps.adapters``) on its trainable target
slots, fp32 and differentiable (stage 2). ``fold()`` turns the current parameters back into a SlotMap.

Per (target layer t, trainable slot s) with base ``W0`` [d_in, d_out], ``x_mean`` [G, d_in] (or none) and ``y_mean``
[d_out] (or none), on concatenated source features ``x`` (the SlotMap input order), ``x_c = x - x_mean`` (per out
block g when G > 1) and ``x_0 = x - x_mean[0]``::

    y = x_c @ W + y_mean + residual         (W = W0, or the full adapter's W; residual = the adapter's)

The order of operations is the old ``distill.DocObjective.map_layer`` one (base product, + mean, + residual), in fp32
with one [d_in, d_out] GEMM. ``train_means`` trains ``y_mean`` too (a base without y_mean starts from zeros). Slots
that are not trainable (GLM ``index``) and layers of slots outside ``slots`` are applied frozen in fp32
(``SlotLayerMap.apply``), without parameters.

Init draws run in target-layer order, then ``slots`` order (old order: per layer key then value; GQA ``("k", "v")``,
MLA ``("rope_k", "latent")``). Frozen tensors are non-persistent buffers: ``state_dict()`` holds exactly the trainable
parameters (checkpoints, best snapshots). ``recompute = True`` re-runs each layer map in backward
(``torch.utils.checkpoint``; exact), as the old map did.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import replace

import torch
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from kvt.config.schema import AdapterConfig
from kvt.maps.adapters import ADAPTERS
from kvt.maps.artifact import SlotLayerMap, SlotMap
from kvt.models.base import Slots


def _name(t: int, slot: str, part: str) -> str:
    return f"L{t}__{slot}__{part}"


def _cpu(t: Tensor) -> Tensor:
    return t.detach().to("cpu", torch.float32).contiguous().clone()


class TrainableMap(nn.Module):
    """See the module docstring. ``slots`` = the trainable target slots, in init order; every one must be in the map."""

    def __init__(self, base: SlotMap, cfg: AdapterConfig, slots: Iterable[str], *,
                 device: str | torch.device = "cpu") -> None:
        super().__init__()
        self.base, self.cfg, self.adapter = base, cfg, ADAPTERS[cfg.kind]
        self.device = torch.device(device)
        self.slots = tuple(slots)
        missing = [s for s in self.slots if s not in base.target_slots()]
        if missing:
            raise ValueError(f"trainable slots {missing} are not in the map (have {base.target_slots()})")
        self.recompute = False
        self._layers = {(m.target_layer, m.target_slot): m for m in base.layers}
        self._parts: tuple[str, ...] = ()
        for t in sorted({m.target_layer for m in base.layers}):
            for s in self.slots:
                m = self._layers.get((t, s))
                if m is None:
                    continue
                w0 = m.W.to(self.device, torch.float32)
                self.register_buffer(_name(t, s, "W0"), w0, persistent=False)
                if m.x_mean is not None:
                    self.register_buffer(_name(t, s, "x_mean"), m.x_mean.to(self.device, torch.float32),
                                         persistent=False)
                ym = None if m.y_mean is None else m.y_mean.to(self.device, torch.float32)
                if cfg.train_means:
                    init = torch.zeros(m.d_out, device=self.device) if ym is None else ym.clone()
                    self.register_parameter(_name(t, s, "y_mean"), nn.Parameter(init))
                elif ym is not None:
                    self.register_buffer(_name(t, s, "y_mean"), ym, persistent=False)
                params = self.adapter.init(cfg, w0)
                self._parts = tuple(params)
                for part, v in params.items():
                    self.register_parameter(_name(t, s, part), nn.Parameter(v))

    # ------------------------------------------------------------------------------------------------ access
    def _get(self, t: int, s: str, part: str) -> Tensor | None:
        return getattr(self, _name(t, s, part), None)

    def _params(self, t: int, s: str) -> dict[str, Tensor]:
        return {part: getattr(self, _name(t, s, part)) for part in self._parts}

    def trainable(self, t: int, s: str) -> bool:
        return (t, s) in self._layers and s in self.slots

    # ------------------------------------------------------------------------------------------------ forward
    @staticmethod
    def _matmul(xc: Tensor, w: Tensor) -> Tensor:
        """``xc @ w`` -> [B, T, d_out]; per out block g with its own centering when ``xc`` is [B, H, T, d_in]."""
        if xc.ndim == 3:
            return xc @ w
        b, h, t, _ = xc.shape
        wh = w.reshape(w.shape[0], h, -1).permute(1, 0, 2)
        return torch.einsum("bhtf,hfd->bthd", xc, wh).reshape(b, t, -1)

    def _layer(self, t: int, s: str, x: Tensor) -> Tensor:
        x = x.to(self.device, torch.float32)
        xm = self._get(t, s, "x_mean")
        if xm is None:
            xc = x0 = x
        else:
            x0 = x - xm[0]
            xc = x0 if xm.shape[0] == 1 else x.unsqueeze(1) - xm[None, :, None, :]
        p, w0 = self._params(t, s), self._get(t, s, "W0")
        y = self._matmul(xc, self.adapter.weight(self.cfg, p, w0))
        ym = self._get(t, s, "y_mean")
        if ym is not None:
            y = y + ym
        r = self.adapter.residual(self.cfg, p, xc, x0, self._matmul)
        return y if r is None else y + r

    def forward(self, src: Slots) -> Slots:
        """Source slots (RoPE-free, per source layer [B, T, w]) -> target slots [B, T, d_out] fp32 on ``device``
        (None for layers without a map). Trainable layers are differentiable in the adapter parameters."""
        out: Slots = {s: [None] * self.base.n_target_layers for s in self.base.target_slots()}
        grad = torch.is_grad_enabled()
        for m in self.base.layers:
            x = _inputs(m, src)
            t, s = m.target_layer, m.target_slot
            if not self.trainable(t, s):
                y = m.apply(x.to(self.device), dtype=torch.float32)
            elif self.recompute and grad:
                y = checkpoint(self._layer, t, s, x, use_reentrant=False)
            else:
                y = self._layer(t, s, x)
            out[s][t] = y
        return out

    # ------------------------------------------------------------------------------------------------ fold
    def fold(self) -> SlotMap:
        """The current parameters as a SlotMap (fp32, CPU, folded on CPU): the adapter's W / MlpResidual and the
        (trained) ``y_mean``. Frozen layers and ``meta`` are the base's."""
        cpu_base = self.base.to("cpu")
        layers = []
        with torch.no_grad():
            for m in cpu_base.layers:
                t, s = m.target_layer, m.target_slot
                if not self.trainable(t, s):
                    layers.append(m)
                    continue
                p = {k: _cpu(v) for k, v in self._params(t, s).items()}
                w, mlp = self.adapter.fold(self.cfg, p, _cpu(self._get(t, s, "W0")))
                ym = self._get(t, s, "y_mean")
                layers.append(SlotLayerMap(target_layer=t, target_slot=s, inputs=m.inputs, heads=m.heads, W=w,
                                           x_mean=m.x_mean, y_mean=None if ym is None else _cpu(ym), mlp=mlp))
        return replace(cpu_base, layers=tuple(layers))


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
