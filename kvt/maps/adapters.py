"""Stage-2 map adapters: the ``AdapterConfig`` tagged union -> ``ADAPTERS``. Per (target layer, trainable slot) an
adapter owns its trainable tensors on top of the frozen base ``W0`` [d_in, d_out], says how they enter the map and how
they fold back into a SlotMap (W, y_mean, MlpResidual), so a trained map is a plain artifact. Every adapter starts
exactly at the base.

An adapter's trainable ``proj`` [d_in, k] multiplies the source features in the same GEMM as ``W0``
(``kvt.maps.trainable``), centred per ``centre``: ``"blocks"`` = ``x_c @ proj`` (per out block when x_mean has H
groups: ``z`` [M, H, k]), ``"first"`` = ``x_0 @ proj`` with ``x_0 = x - x_mean[0]`` (the MlpResidual input). With
``keeps_base`` the map is ``x_c @ W0 + residual(z)``, else ``z`` itself (full). ``proj`` and ``residual`` run on a
group of maps at once: every parameter, ``z`` and the result carry a leading map dimension n.

* ``lowrank``: ``proj = A`` ~ N(0, init_std^2) [d_in, r]; ``+ scale * (z @ B)``, B = 0 [r, d_out], scale = alpha /
  rank (1 when alpha is None); folds to ``W0 + scale * A @ B``.
* ``mlp``: ``proj = U`` ~ N(0, init_std^2); ``+ act(z + b1) @ V``, b1 = 0, V = 0; folds to an ``MlpResidual``.
* ``full``: ``proj = W`` itself, from W0.

``init`` draws from the global RNG of W0's device (the only draw: A / U), so a seeded run draws the old init.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import ClassVar, Literal

import torch
from torch import Tensor

from kvt.config.schema import AdapterConfig, LowRankAdapter, MlpAdapter
from kvt.maps.artifact import MlpResidual, _activate

Params = Mapping[str, Tensor]


def blocked(z: Tensor, w: Tensor) -> Tensor:
    """Per map n: ``z @ w`` -> [n, M, d_out] for ``z`` [n, M, k] and ``w`` [n, k, d_out]; per out block g with its
    own input when ``z`` is [n, M, G, k] (block g = columns [g * d_out / G, (g + 1) * d_out / G))."""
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
        return {"U": torch.randn(d_in, cfg.hidden, device=dev) * cfg.init_std,
                "b1": torch.zeros(cfg.hidden, device=dev), "V": torch.zeros(cfg.hidden, d_out, device=dev)}

    @staticmethod
    def _mlp(cfg: MlpAdapter, p: Params) -> MlpResidual:
        return MlpResidual(up=p["U"], b1=p["b1"], down=p["V"], activation=cfg.activation)

    def proj(self, cfg: AdapterConfig, p: Params) -> Tensor:
        return p["U"]

    def residual(self, cfg: MlpAdapter, p: Params, z: Tensor) -> Tensor:  # type: ignore[override]
        return torch.bmm(_activate(z + p["b1"][:, None], cfg.activation), p["V"])

    def fold(self, cfg: MlpAdapter, p: Params, w0: Tensor) -> tuple[Tensor, MlpResidual]:  # type: ignore[override]
        return w0, self._mlp(cfg, p)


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
