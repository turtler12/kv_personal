"""Stage-2 map adapters (``AdapterConfig`` -> :data:`ADAPTERS`): trainable tensors on top of a frozen base ``W0``
[d_in, d_out] per (target layer, slot), folding back into a plain SlotMap. Every adapter starts exactly at the base.
``proj`` multiplies the centred source features in W0's GEMM; ``residual`` adds to ``x_c @ W0`` when ``keeps_base``.
All tensors carry a leading map dimension n. Kinds: ``lowrank`` (A @ B, B = 0), ``mlp`` (V = 0; depth 1 or 2), ``full``
(W from W0)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import ClassVar, Literal

import torch
from torch import Tensor
from torch.utils.checkpoint import checkpoint

from kvt.config.schema import AdapterConfig, LowRankAdapter, MlpAdapter
from kvt.maps.artifact import MlpResidual, _activate

Params = Mapping[str, Tensor]


def blocked(z: Tensor, w: Tensor) -> Tensor:
    """Per map n: ``z @ w`` -> [n, M, d_out]; with ``z`` [n, M, G, k] out block g uses input group g."""
    if z.ndim == 3:
        return torch.bmm(z, w)
    n, m, g, k = z.shape
    y = torch.bmm(z.permute(0, 2, 1, 3).reshape(n * g, m, k),
                  w.reshape(n, k, g, -1).permute(0, 2, 1, 3).reshape(n * g, k, -1))
    return y.reshape(n, g, m, -1).permute(0, 2, 1, 3).reshape(n, m, -1)


def own_blocks(c: Tensor) -> Tensor:
    """Per-group products [..., G, d] -> [..., d]: out block g (columns [g * d / G, (g + 1) * d / G)) from group g."""
    g, d = c.shape[-2:]
    if g == 1:
        return c[..., 0, :]
    return c.reshape(*c.shape[:-2], g, g, d // g).diagonal(dim1=-3, dim2=-2).transpose(-1, -2).reshape(
        *c.shape[:-2], d)


class Adapter:
    """Defaults: the map keeps W0, no residual, folds to W0."""

    kind: ClassVar[str]
    keeps_base: ClassVar[bool] = True
    centre: ClassVar[Literal["blocks", "first"]] = "blocks"

    def init(self, cfg: AdapterConfig, w0: Tensor) -> dict[str, Tensor]:
        raise NotImplementedError

    def proj(self, cfg: AdapterConfig, p: Params) -> Tensor:
        raise NotImplementedError

    def residual(self, cfg: AdapterConfig, p: Params, z: Tensor) -> Tensor | None:
        return None

    def fold(self, cfg: AdapterConfig, p: Params, w0: Tensor) -> tuple[Tensor, MlpResidual | None]:
        return w0, None


ADAPTERS: dict[str, Adapter] = {}


def _register(cls: type[Adapter]) -> type[Adapter]:
    ADAPTERS[cls.kind] = cls()
    return cls


@_register
class LowRank(Adapter):
    kind = "lowrank"

    @staticmethod
    def scale(cfg: LowRankAdapter) -> float:
        return 1.0 if cfg.alpha is None else float(cfg.alpha) / cfg.rank

    def init(self, cfg: LowRankAdapter, w0: Tensor) -> dict[str, Tensor]:  # type: ignore[override]
        d_in, d_out = w0.shape
        return {"A": torch.randn(d_in, cfg.rank, device=w0.device) * cfg.init_std,
                "B": torch.zeros(cfg.rank, d_out, device=w0.device)}

    def proj(self, cfg: AdapterConfig, p: Params) -> Tensor:
        return p["A"]

    def residual(self, cfg: LowRankAdapter, p: Params, z: Tensor) -> Tensor:  # type: ignore[override]
        return self.scale(cfg) * blocked(z, p["B"])

    def fold(self, cfg: LowRankAdapter, p: Params, w0: Tensor) -> tuple[Tensor, None]:  # type: ignore[override]
        return w0 + self.scale(cfg) * (p["A"] @ p["B"]), None


@_register
class Mlp(Adapter):
    kind = "mlp"
    centre = "first"

    def init(self, cfg: MlpAdapter, w0: Tensor) -> dict[str, Tensor]:  # type: ignore[override]
        d_in, d_out = w0.shape
        dev = w0.device
        out = {"U": torch.randn(d_in, cfg.hidden, device=dev) * cfg.init_std,
               "b1": torch.zeros(cfg.hidden, device=dev), "V": torch.zeros(cfg.hidden, d_out, device=dev)}
        if cfg.depth == 2:
            out.update({"M": torch.randn(cfg.hidden, cfg.hidden, device=dev) * cfg.init_std,
                        "b2": torch.zeros(cfg.hidden, device=dev)})
        return out

    @staticmethod
    def _mlp(cfg: MlpAdapter, p: Params) -> MlpResidual:
        return MlpResidual(up=p["U"], b1=p["b1"], down=p["V"], activation=cfg.activation, mid=p.get("M"),
                           b2=p.get("b2"))

    def proj(self, cfg: AdapterConfig, p: Params) -> Tensor:
        return p["U"]

    def residual(self, cfg: MlpAdapter, p: Params, z: Tensor) -> Tensor:  # type: ignore[override]
        """Recomputed in backward (only ``z`` is kept: hidden x 4 bytes per row instead of 2-4x that)."""
        mid = (p["M"], p["b2"]) if cfg.depth == 2 else ()
        if torch.is_grad_enabled():
            return checkpoint(_mlp_residual, cfg.activation, z, p["b1"], p["V"], *mid, use_reentrant=False)
        return _mlp_residual(cfg.activation, z, p["b1"], p["V"], *mid)

    def fold(self, cfg: MlpAdapter, p: Params, w0: Tensor) -> tuple[Tensor, MlpResidual]:  # type: ignore[override]
        return w0, self._mlp(cfg, p)


def _mlp_residual(activation: str, z: Tensor, b1: Tensor, v: Tensor, m: Tensor | None = None,
                  b2: Tensor | None = None) -> Tensor:
    """Per map n: ``act(act(z + b1) [@ m + b2]) @ v`` (z [n, M, H])."""
    h = _activate(z + b1[:, None], activation)   # type: ignore[arg-type]
    if m is not None:
        h = _activate(torch.bmm(h, m) + b2[:, None], activation)   # type: ignore[index, arg-type]
    return torch.bmm(h, v)


@_register
class Full(Adapter):
    kind = "full"
    keeps_base = False

    def init(self, cfg: AdapterConfig, w0: Tensor) -> dict[str, Tensor]:
        return {"W": w0.clone()}

    def proj(self, cfg: AdapterConfig, p: Params) -> Tensor:
        return p["W"]

    def fold(self, cfg: AdapterConfig, p: Params, w0: Tensor) -> tuple[Tensor, None]:
        return p["W"], None
