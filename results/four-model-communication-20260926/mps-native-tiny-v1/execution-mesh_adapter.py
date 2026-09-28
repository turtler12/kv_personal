"""Factorized, direction-specific cache communication adapters.

These are research candidates. A checkpoint is not a quality certificate.
Source and receiver model parameters are never included in this module.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class DirectedAdapter(nn.Module):
    """Normalized source cache -> learned latent -> receiver content cache."""

    selected: Tensor
    x_mean: Tensor
    x_scale: Tensor
    y_mean: Tensor
    y_scale: Tensor

    def __init__(
        self,
        source_layers: int,
        source_width: int,
        target_layers: int,
        target_width: int,
        rank: int = 256,
        residual_rank: int = 64,
    ) -> None:
        super().__init__()
        if min(source_layers, source_width, target_layers, target_width, rank, residual_rank) <= 0:
            raise ValueError("adapter dimensions must be positive")
        self.dimensions = {
            "source_layers": source_layers,
            "source_width": source_width,
            "target_layers": target_layers,
            "target_width": target_width,
            "rank": rank,
            "residual_rank": residual_rank,
        }
        selected = [round(i * (source_layers - 1) / max(1, target_layers - 1))
                    for i in range(target_layers)]
        self.register_buffer("selected", torch.tensor(selected, dtype=torch.long))
        width = source_width * 2
        self.register_buffer("x_mean", torch.zeros(target_layers, 1, width))
        self.register_buffer("x_scale", torch.ones(target_layers, 1, width))
        self.register_buffer("y_mean", torch.zeros(target_layers, 1, target_width))
        self.register_buffer("y_scale", torch.ones(target_layers, 1, target_width))
        self.encoder = nn.Parameter(torch.randn(target_layers, width, rank) / width**0.5)
        self.decoder = nn.Parameter(torch.zeros(target_layers, rank, target_width))
        self.bias = nn.Parameter(torch.zeros(target_layers, 1, target_width))
        self.residual_down = nn.Parameter(torch.randn(target_layers, rank, residual_rank) / rank**0.5)
        self.residual_up = nn.Parameter(torch.zeros(target_layers, residual_rank, target_width))

    def features(self, source: Tensor) -> Tensor:
        if source.ndim != 3 or source.shape[0] != self.dimensions["source_layers"]:
            raise ValueError("source must have [source_layers,tokens,source_width] shape")
        if source.shape[-1] != self.dimensions["source_width"]:
            raise ValueError("source content width mismatch")
        return torch.cat((source[self.selected], source[:1].expand(len(self.selected), -1, -1)), -1)

    def encode(self, source: Tensor) -> Tensor:
        features = (self.features(source).float() - self.x_mean) / self.x_scale
        return torch.bmm(features, self.encoder)

    def decode(self, latent: Tensor) -> Tensor:
        if latent.ndim != 3 or latent.shape[0] != len(self.selected):
            raise ValueError("latent must have [target_layers,tokens,rank] shape")
        if latent.shape[-1] != self.dimensions["rank"]:
            raise ValueError("latent rank mismatch")
        output = torch.bmm(latent, self.decoder) + self.bias
        output = output + torch.bmm(F.silu(torch.bmm(latent, self.residual_down)), self.residual_up)
        return output * self.y_scale + self.y_mean

    def forward(self, source: Tensor) -> Tensor:
        return self.decode(self.encode(source))

    @torch.no_grad()
    def initialize(
        self,
        captures: Sequence[dict[str, Tensor]],
        *,
        ridge: float = 0.01,
        maximum_tokens: int = 16384,
    ) -> list[dict[str, Any]]:
        """Fit the small latent-space ridge problem without a dense input map.

        Captures are training-only aligned source/target content tensors. Fixed
        evenly-spaced subsampling bounds temporary memory per receiver layer.
        """
        if not captures or ridge <= 0 or maximum_tokens < 2:
            raise ValueError("initialization requires captures, positive ridge and >=2 tokens")
        device = self.encoder.device
        reports = []
        for target_layer, source_layer in enumerate(self.selected.tolist()):
            xs, ys = [], []
            per_document = max(1, maximum_tokens // len(captures))
            for capture in captures:
                source, target = capture["source"], capture["target"]
                if source.shape[1] != target.shape[1]:
                    raise ValueError("training capture must already use target token positions")
                indices = torch.linspace(0, source.shape[1] - 1,
                                         min(per_document, source.shape[1])).long()
                xs.append(torch.cat((source[source_layer, indices], source[0, indices]), -1))
                ys.append(target[target_layer, indices])
            x, y = torch.cat(xs).to(device).float(), torch.cat(ys).to(device).float()
            if x.shape[0] < 2:
                raise ValueError("at least two initialization rows required")
            xm, ym = x.mean(0, keepdim=True), y.mean(0, keepdim=True)
            xscale = x.std(0, keepdim=True).clamp_min(0.01)
            yscale = y.std(0, keepdim=True).clamp_min(0.01)
            x, y = (x - xm) / xscale, (y - ym) / yscale
            latent = x @ self.encoder[target_layer]
            gram = latent.T @ latent
            gram.diagonal().add_(ridge * x.shape[0])
            rhs = latent.T @ y
            solve_device = torch.device("cpu") if device.type == "mps" else device
            coefficient = torch.linalg.solve(gram.to(solve_device).double(),
                                             rhs.to(solve_device).double()).float().to(device)
            if not torch.isfinite(coefficient).all():
                raise FloatingPointError("nonfinite latent ridge initialization")
            self.decoder[target_layer].copy_(coefficient)
            self.x_mean[target_layer].copy_(xm)
            self.x_scale[target_layer].copy_(xscale)
            self.y_mean[target_layer].copy_(ym)
            self.y_scale[target_layer].copy_(yscale)
            reports.append({"layer": target_layer, "rows": x.shape[0],
                            "normalized_mse": (latent @ coefficient - y).square().mean().item()})
        return reports


def parameter_count(adapter: nn.Module) -> int:
    return sum(parameter.numel() for parameter in adapter.parameters())
