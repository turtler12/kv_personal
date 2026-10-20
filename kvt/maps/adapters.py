"""Stage-2 map adapters: the ``AdapterConfig`` tagged union -> ``ADAPTERS``. Per (target layer, trainable slot) an
adapter owns its trainable tensors on top of the frozen base ``W0`` [d_in, d_out], says how they enter the map and how
they fold back into a SlotMap (W, y_mean, MlpResidual), so a trained map is a plain artifact. Every adapter starts
exactly at the base. ``x_c`` = the centered input [B, T, d_in] (per out block [B, H, T, d_in] when x_mean has H
groups), ``x_0`` = ``x - x_mean[0]`` (the MlpResidual input), ``matmul(x_c, w)`` = the (blocked) product.

* ``lowrank``: ``+ scale * ((x_c @ A) @ B)``, A ~ N(0, init_std^2) [d_in, r], B = 0 [r, d_out], scale = alpha / rank
  (1 when alpha is None); folds to ``W0 + scale * A @ B``.
* ``mlp``: ``+ act(x_0 @ U + b1) @ V``, U ~ N(0, init_std^2), b1 = 0, V = 0; folds to an ``MlpResidual``.
* ``full``: ``W`` itself, from W0.

``init`` draws from the global RNG of W0's device (the only draw: A / U), so a seeded run draws the old init.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import ClassVar

import torch
from torch import Tensor

from kvt.config.schema import AdapterConfig, LowRankAdapter, MlpAdapter
from kvt.maps.artifact import MlpResidual

Matmul = Callable[[Tensor, Tensor], Tensor]
Params = Mapping[str, Tensor]


class Adapter:
    """Defaults: the base product uses W0, no residual, folds to W0."""

    kind: ClassVar[str]

    def init(self, cfg: AdapterConfig, w0: Tensor) -> dict[str, Tensor]:
        raise NotImplementedError

    def weight(self, cfg: AdapterConfig, p: Params, w0: Tensor) -> Tensor:
        return w0

    def residual(self, cfg: AdapterConfig, p: Params, xc: Tensor, x0: Tensor, matmul: Matmul) -> Tensor | None:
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

    def residual(self, cfg: LowRankAdapter, p: Params, xc: Tensor, x0: Tensor,  # type: ignore[override]
                 matmul: Matmul) -> Tensor:
        return self.scale(cfg) * matmul(xc @ p["A"], p["B"])

    def fold(self, cfg: LowRankAdapter, p: Params, w0: Tensor) -> tuple[Tensor, None]:  # type: ignore[override]
        return w0 + self.scale(cfg) * (p["A"] @ p["B"]), None


@_register
class Mlp(Adapter):
    kind = "mlp"

    def init(self, cfg: MlpAdapter, w0: Tensor) -> dict[str, Tensor]:  # type: ignore[override]
        d_in, d_out = w0.shape
        dev = w0.device
        return {"U": torch.randn(d_in, cfg.hidden, device=dev) * cfg.init_std,
                "b1": torch.zeros(cfg.hidden, device=dev), "V": torch.zeros(cfg.hidden, d_out, device=dev)}

    @staticmethod
    def _mlp(cfg: MlpAdapter, p: Params) -> MlpResidual:
        return MlpResidual(up=p["U"], b1=p["b1"], down=p["V"], activation=cfg.activation)

    def residual(self, cfg: MlpAdapter, p: Params, xc: Tensor, x0: Tensor,  # type: ignore[override]
                 matmul: Matmul) -> Tensor:
        return self._mlp(cfg, p)(x0, torch.float32)

    def fold(self, cfg: MlpAdapter, p: Params, w0: Tensor) -> tuple[Tensor, MlpResidual]:  # type: ignore[override]
        return w0, self._mlp(cfg, p)


@_register
class Full(Adapter):
    kind = "full"

    def init(self, cfg: AdapterConfig, w0: Tensor) -> dict[str, Tensor]:
        return {"W": w0.clone()}

    def weight(self, cfg: AdapterConfig, p: Params, w0: Tensor) -> Tensor:
        return p["W"]

    def fold(self, cfg: AdapterConfig, p: Params, w0: Tensor) -> tuple[Tensor, None]:
        return p["W"], None
