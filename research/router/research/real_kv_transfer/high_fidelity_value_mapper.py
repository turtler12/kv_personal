# pyright: reportMissingImports=false
"""Standalone high-fidelity Qwen3 value-cache mapper training and evaluation.

Capture is deliberately out of scope. Input safetensors must contain a rank-five
``values`` tensor shaped ``[layers, batch, kv_heads, sequence, head_dim]``.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn
import torch.nn.functional as F

FORMAT_VERSION = "high-fidelity-value-mapper-v2"
LEGACY_FORMAT_VERSION = "high-fidelity-value-mapper-v1"
RIDGE_FORMAT_VERSION = "high-fidelity-cross-head-ridge-v1"
RIDGE_RESIDUAL_FORMAT_VERSION = "high-fidelity-cross-head-ridge-residual-v1"


def nearest_normalized_depth_indices(
    source_layers: int, target_layers: int, k: int = 1
) -> Tensor:
    """Return ``[target_layers, k]`` nearest source layers by normalized depth."""
    if source_layers <= 0 or target_layers <= 0 or k <= 0:
        raise ValueError("source_layers, target_layers, and k must be positive")
    if k > source_layers:
        raise ValueError("k cannot exceed source_layers")
    source_depth = torch.linspace(0.0, 1.0, source_layers)
    target_depth = torch.linspace(0.0, 1.0, target_layers)
    distance = (target_depth[:, None] - source_depth[None, :]).abs()
    # Stable sort gives deterministic lower-index tie breaking.
    return torch.argsort(distance, dim=1, stable=True)[:, :k]


def gather_source_values(source: Tensor, source_indices: Tensor) -> Tensor:
    """Gather cache values into ``[B*S, target_layers, heads, k*head_dim]``."""
    if source.ndim != 5:
        raise ValueError(
            "source must have shape [layers,batch,heads,sequence,head_dim]"
        )
    if source_indices.ndim != 2:
        raise ValueError("source_indices must have shape [target_layers,k]")
    if source_indices.numel() and (
        int(source_indices.min()) < 0 or int(source_indices.max()) >= source.shape[0]
    ):
        raise ValueError("source layer index out of range")
    selected = source[source_indices.to(source.device)]  # T,K,B,H,S,D
    return selected.permute(2, 4, 0, 3, 1, 5).reshape(
        source.shape[1] * source.shape[3],
        source_indices.shape[0],
        source.shape[2],
        source_indices.shape[1] * source.shape[4],
    )


def gather_cross_head_values(source: Tensor, source_indices: Tensor) -> Tensor:
    """Gather selected layers and flatten all heads to ``[B*S,T,k*H*D]``."""
    if source.ndim != 5 or source_indices.ndim != 2:
        raise ValueError("expected source [L,B,H,S,D] and indices [T,k]")
    if source_indices.numel() and (
        int(source_indices.min()) < 0 or int(source_indices.max()) >= source.shape[0]
    ):
        raise ValueError("source layer index out of range")
    selected = source[source_indices.to(source.device)]  # T,K,B,H,S,D
    return selected.permute(2, 4, 0, 1, 3, 5).reshape(
        source.shape[1] * source.shape[3], source_indices.shape[0], -1
    )


def flatten_target_values(target: Tensor) -> Tensor:
    """Convert ``[L,B,H,S,D]`` cache values to ``[B*S,L,H,D]``."""
    if target.ndim != 5:
        raise ValueError(
            "target must have shape [layers,batch,heads,sequence,head_dim]"
        )
    return target.permute(1, 3, 0, 2, 4).reshape(
        target.shape[1] * target.shape[3],
        target.shape[0],
        target.shape[2],
        target.shape[4],
    )


class LayerHeadMLP(nn.Module):
    """Independent low-rank SiLU MLP for every target layer and KV head.

    ``forward`` consumes standardized features and predicts standardized targets.
    Use :meth:`predict` for raw values with the fitted normalization buffers.
    """

    def __init__(
        self,
        target_layers: int,
        kv_heads: int,
        input_dim: int,
        head_dim: int,
        rank: int = 32,
    ) -> None:
        super().__init__()
        if min(target_layers, kv_heads, input_dim, head_dim, rank) <= 0:
            raise ValueError("all dimensions must be positive")
        self.target_layers = target_layers
        self.kv_heads = kv_heads
        self.input_dim = input_dim
        self.head_dim = head_dim
        self.rank = rank
        self.down = nn.Parameter(torch.empty(target_layers, kv_heads, input_dim, rank))
        self.down_bias = nn.Parameter(torch.zeros(target_layers, kv_heads, rank))
        self.up = nn.Parameter(torch.empty(target_layers, kv_heads, rank, head_dim))
        self.up_bias = nn.Parameter(torch.zeros(target_layers, kv_heads, head_dim))
        nn.init.kaiming_uniform_(self.down, a=math.sqrt(5))
        nn.init.zeros_(self.up)
        self.register_buffer("x_mean", torch.zeros(target_layers, kv_heads, input_dim))
        self.register_buffer("x_std", torch.ones(target_layers, kv_heads, input_dim))
        self.register_buffer("y_mean", torch.zeros(target_layers, kv_heads, head_dim))
        self.register_buffer("y_std", torch.ones(target_layers, kv_heads, head_dim))
        self.metadata: dict[str, str] = {}

    def forward(self, x: Tensor) -> Tensor:
        expected = (self.target_layers, self.kv_heads, self.input_dim)
        if x.ndim != 4 or tuple(x.shape[1:]) != expected:
            raise ValueError(
                f"x must have shape [B,{expected[0]},{expected[1]},{expected[2]}]"
            )
        hidden = torch.einsum("blhi,lhir->blhr", x, self.down) + self.down_bias
        return torch.einsum("blhr,lhrd->blhd", F.silu(hidden), self.up) + self.up_bias

    def set_normalization(self, x: Tensor, y: Tensor, eps: float = 1e-6) -> None:
        if tuple(x.shape[1:]) != tuple(self.x_mean.shape):
            raise ValueError("x normalization shape mismatch")
        if tuple(y.shape[1:]) != tuple(self.y_mean.shape):
            raise ValueError("y normalization shape mismatch")
        with torch.no_grad():
            self.x_mean.copy_(x.mean(0))
            self.x_std.copy_(x.std(0, unbiased=False).clamp_min(eps))
            self.y_mean.copy_(y.mean(0))
            self.y_std.copy_(y.std(0, unbiased=False).clamp_min(eps))

    def predict(self, x: Tensor) -> Tensor:
        return self((x - self.x_mean) / self.x_std) * self.y_std + self.y_mean

    def save(self, path: str | Path, metadata: dict[str, str] | None = None) -> None:
        from safetensors.torch import save_file

        config = {
            "target_layers": self.target_layers,
            "kv_heads": self.kv_heads,
            "input_dim": self.input_dim,
            "head_dim": self.head_dim,
            "rank": self.rank,
        }
        safe_metadata = {
            "format": FORMAT_VERSION,
            "config": json.dumps(config, sort_keys=True),
            **self.metadata,
            **(metadata or {}),
        }
        tensors = {
            name: value.detach().cpu().contiguous()
            for name, value in self.state_dict().items()
        }
        save_file(tensors, str(path), metadata=safe_metadata)

    @classmethod
    def load(
        cls, path: str | Path, device: str | torch.device = "cpu"
    ) -> "LayerHeadMLP":
        from safetensors import safe_open
        from safetensors.torch import load_file

        with safe_open(str(path), framework="pt", device="cpu") as handle:
            metadata = handle.metadata() or {}
        if metadata.get("format") not in {FORMAT_VERSION, LEGACY_FORMAT_VERSION}:
            raise ValueError("unsupported mapper format")
        config = json.loads(metadata["config"])
        model = cls(**config)
        model.load_state_dict(load_file(str(path), device=str(device)))
        model.to(device)
        model.metadata = {
            k: v for k, v in metadata.items() if k not in {"format", "config"}
        }
        return model


class CrossHeadValueMLP(nn.Module):
    """Target-layer-specific MLP over selected layers and *all* source heads.

    Inputs are ``[tokens, target_layers, k * source_heads * source_head_dim]``.
    Raw predictions are returned as ``[tokens, target_layers, target_heads,
    target_head_dim]``.  ``source_indices`` is an explicit, serialized part of
    the model rather than an implicit property of the source/target depths.
    """

    def __init__(
        self,
        target_layers: int,
        source_heads: int,
        source_head_dim: int,
        target_heads: int,
        target_head_dim: int,
        source_indices: Tensor,
        rank: int = 32,
    ) -> None:
        super().__init__()
        indices = torch.as_tensor(source_indices, dtype=torch.long)
        if indices.ndim != 2 or indices.shape[0] != target_layers:
            raise ValueError("source_indices must have shape [target_layers,k]")
        if indices.numel() == 0 or int(indices.min()) < 0:
            raise ValueError("source_indices must be non-empty and non-negative")
        if min(source_heads, source_head_dim, target_heads, target_head_dim, rank) <= 0:
            raise ValueError("all dimensions must be positive")
        self.target_layers = target_layers
        self.source_heads = source_heads
        self.source_head_dim = source_head_dim
        self.target_heads = target_heads
        self.target_head_dim = target_head_dim
        self.rank = rank
        self.input_dim = indices.shape[1] * source_heads * source_head_dim
        self.output_dim = target_heads * target_head_dim
        self.register_buffer("source_indices", indices.clone())
        self.down = nn.Parameter(torch.empty(target_layers, self.input_dim, rank))
        self.down_bias = nn.Parameter(torch.zeros(target_layers, rank))
        self.up = nn.Parameter(torch.empty(target_layers, rank, self.output_dim))
        self.up_bias = nn.Parameter(torch.zeros(target_layers, self.output_dim))
        nn.init.kaiming_uniform_(self.down, a=math.sqrt(5))
        nn.init.zeros_(self.up)
        self.register_buffer("x_mean", torch.zeros(target_layers, self.input_dim))
        self.register_buffer("x_std", torch.ones(target_layers, self.input_dim))
        self.register_buffer("y_mean", torch.zeros(target_layers, self.output_dim))
        self.register_buffer("y_std", torch.ones(target_layers, self.output_dim))
        self.metadata: dict[str, str] = {}

    def forward(self, x: Tensor) -> Tensor:
        expected = (self.target_layers, self.input_dim)
        if x.ndim != 3 or tuple(x.shape[1:]) != expected:
            raise ValueError(f"x must have shape [B,{expected[0]},{expected[1]}]")
        hidden = torch.einsum("bli,lir->blr", x, self.down) + self.down_bias
        return torch.einsum("blr,lro->blo", F.silu(hidden), self.up) + self.up_bias

    def set_normalization(self, x: Tensor, y: Tensor, eps: float = 1e-6) -> None:
        flat_y = y.reshape(y.shape[0], self.target_layers, self.output_dim)
        if tuple(x.shape[1:]) != tuple(self.x_mean.shape):
            raise ValueError("x normalization shape mismatch")
        with torch.no_grad():
            self.x_mean.copy_(x.mean(0))
            self.x_std.copy_(x.std(0, unbiased=False).clamp_min(eps))
            self.y_mean.copy_(flat_y.mean(0))
            self.y_std.copy_(flat_y.std(0, unbiased=False).clamp_min(eps))

    def predict(self, x: Tensor) -> Tensor:
        flat = self((x - self.x_mean) / self.x_std) * self.y_std + self.y_mean
        return flat.reshape(
            x.shape[0], self.target_layers, self.target_heads, self.target_head_dim
        )

    def save(self, path: str | Path, metadata: dict[str, str] | None = None) -> None:
        from safetensors.torch import save_file

        config = {
            "target_layers": self.target_layers,
            "source_heads": self.source_heads,
            "source_head_dim": self.source_head_dim,
            "target_heads": self.target_heads,
            "target_head_dim": self.target_head_dim,
            "rank": self.rank,
        }
        safe_metadata = {
            "format": FORMAT_VERSION,
            "model_type": "cross_head_value_mlp",
            "config": json.dumps(config, sort_keys=True),
            **self.metadata,
            **(metadata or {}),
        }
        save_file(
            {k: v.detach().cpu().contiguous() for k, v in self.state_dict().items()},
            str(path),
            metadata=safe_metadata,
        )

    @classmethod
    def load(
        cls, path: str | Path, device: str | torch.device = "cpu"
    ) -> "CrossHeadValueMLP":
        from safetensors import safe_open
        from safetensors.torch import load_file

        tensors = load_file(str(path), device=str(device))
        with safe_open(str(path), framework="pt", device="cpu") as handle:
            metadata = handle.metadata() or {}
        if metadata.get("format") != FORMAT_VERSION:
            raise ValueError("unsupported mapper format")
        config = json.loads(metadata["config"])
        model = cls(source_indices=tensors["source_indices"].cpu(), **config).to(device)
        model.load_state_dict(tensors)
        model.metadata = {
            k: v
            for k, v in metadata.items()
            if k not in {"format", "config", "model_type"}
        }
        return model


class RidgeResidualValueMapper(nn.Module):
    """Frozen exact ridge predictor plus a target-layer-specific SiLU residual."""

    def __init__(
        self,
        weights: Tensor,
        x_mean: Tensor,
        x_std: Tensor,
        y_mean: Tensor,
        source_indices: Tensor,
        target_heads: int,
        target_head_dim: int,
        rank: int = 32,
    ) -> None:
        super().__init__()
        layers, input_dim, output_dim = weights.shape
        if x_mean.shape != (layers, input_dim) or x_std.shape != (layers, input_dim):
            raise ValueError("ridge input normalization shape mismatch")
        if y_mean.shape != (layers, output_dim):
            raise ValueError("ridge target normalization shape mismatch")
        if output_dim != target_heads * target_head_dim:
            raise ValueError("target head geometry does not match ridge output")
        indices = torch.as_tensor(source_indices, dtype=torch.long)
        if indices.ndim != 2 or indices.shape[0] != layers:
            raise ValueError("source_indices must have shape [target_layers,k]")
        if rank <= 0:
            raise ValueError("rank must be positive")
        self.target_layers = layers
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.target_heads = target_heads
        self.target_head_dim = target_head_dim
        self.rank = rank
        self.register_buffer("weights", weights.detach().clone())
        self.register_buffer("x_mean", x_mean.detach().clone())
        self.register_buffer("x_std", x_std.detach().clone())
        self.register_buffer("y_mean", y_mean.detach().clone())
        self.register_buffer("source_indices", indices.clone())
        self.down = nn.Parameter(torch.empty(layers, input_dim, rank))
        self.down_bias = nn.Parameter(torch.zeros(layers, rank))
        self.up = nn.Parameter(torch.zeros(layers, rank, output_dim))
        self.up_bias = nn.Parameter(torch.zeros(layers, output_dim))
        nn.init.kaiming_uniform_(self.down, a=math.sqrt(5))
        self.metadata: dict[str, str] = {}

    def _standardize(self, x: Tensor) -> Tensor:
        if x.ndim != 3 or tuple(x.shape[1:]) != (self.target_layers, self.input_dim):
            raise ValueError("x has incompatible ridge feature geometry")
        return (x - self.x_mean) / self.x_std

    def forward(self, standardized_x: Tensor) -> Tensor:
        hidden = torch.einsum("bli,lir->blr", standardized_x, self.down)
        hidden = F.silu(hidden + self.down_bias)
        return torch.einsum("blr,lro->blo", hidden, self.up) + self.up_bias

    def predict(self, x: Tensor) -> Tensor:
        standardized = self._standardize(x)
        ridge = torch.einsum("bli,lio->blo", standardized, self.weights) + self.y_mean
        prediction = ridge + self(standardized)
        return prediction.reshape(
            x.shape[0], self.target_layers, self.target_heads, self.target_head_dim
        )

    @classmethod
    def from_ridge(
        cls,
        path: str | Path,
        *,
        target_heads: int,
        target_head_dim: int,
        rank: int = 32,
        device: str | torch.device = "cpu",
    ) -> "RidgeResidualValueMapper":
        from safetensors import safe_open
        from safetensors.torch import load_file

        with safe_open(str(path), framework="pt", device="cpu") as handle:
            metadata = handle.metadata() or {}
        if metadata.get("format") != RIDGE_FORMAT_VERSION:
            raise ValueError("unsupported ridge format")
        tensors = load_file(str(path), device=str(device))
        required = {"weights", "x_mean", "x_std", "y_mean", "source_indices"}
        if missing := required - tensors.keys():
            raise ValueError(f"ridge artifact missing tensors: {sorted(missing)}")
        model = cls(
            **{name: tensors[name] for name in required},
            target_heads=target_heads,
            target_head_dim=target_head_dim,
            rank=rank,
        ).to(device)
        model.metadata = {f"ridge_{key}": value for key, value in metadata.items()}
        return model

    def save(self, path: str | Path, metadata: dict[str, str] | None = None) -> None:
        from safetensors.torch import save_file

        config = {
            "target_heads": self.target_heads,
            "target_head_dim": self.target_head_dim,
            "rank": self.rank,
        }
        safe_metadata = {
            "format": RIDGE_RESIDUAL_FORMAT_VERSION,
            "model_type": "ridge_residual_value_mapper",
            "config": json.dumps(config, sort_keys=True),
            **self.metadata,
            **(metadata or {}),
        }
        save_file(
            {
                key: value.detach().cpu().contiguous()
                for key, value in self.state_dict().items()
            },
            str(path),
            metadata=safe_metadata,
        )

    @classmethod
    def load(
        cls, path: str | Path, device: str | torch.device = "cpu"
    ) -> "RidgeResidualValueMapper":
        from safetensors import safe_open
        from safetensors.torch import load_file

        tensors = load_file(str(path), device=str(device))
        with safe_open(str(path), framework="pt", device="cpu") as handle:
            metadata = handle.metadata() or {}
        if metadata.get("format") != RIDGE_RESIDUAL_FORMAT_VERSION:
            raise ValueError("unsupported ridge residual format")
        config = json.loads(metadata["config"])
        model = cls(
            weights=tensors["weights"],
            x_mean=tensors["x_mean"],
            x_std=tensors["x_std"],
            y_mean=tensors["y_mean"],
            source_indices=tensors["source_indices"],
            **config,
        ).to(device)
        model.load_state_dict(tensors)
        model.metadata = {
            key: value
            for key, value in metadata.items()
            if key not in {"format", "config", "model_type"}
        }
        return model


@dataclass(frozen=True)
class TrainConfig:
    epochs: int = 100
    batch_size: int = 256
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    cosine_weight: float = 0.5
    patience: int = 10
    gradient_clip: float = 1.0
    seed: int = 0


def _loss(prediction: Tensor, target: Tensor, cosine_weight: float) -> Tensor:
    mse = F.mse_loss(prediction, target)
    cosine = 1.0 - F.cosine_similarity(prediction, target, dim=-1).mean()
    return mse + cosine_weight * cosine


def fit_mapper(
    model: LayerHeadMLP | CrossHeadValueMLP,
    train_x: Tensor,
    train_y: Tensor,
    eval_x: Tensor,
    eval_y: Tensor,
    *,
    config: TrainConfig = TrainConfig(),
    checkpoint: str | Path | None = None,
) -> dict[str, Any]:
    """Fit with deterministic batching, early stopping, and best-loss checkpointing."""
    if (
        train_x.data_ptr() == eval_x.data_ptr()
        or train_y.data_ptr() == eval_y.data_ptr()
    ):
        raise ValueError("train and evaluation tensors must be disjoint")
    if len(train_x) == 0 or len(eval_x) == 0 or train_x.shape[0] != train_y.shape[0]:
        raise ValueError("invalid empty or unpaired training/evaluation tensors")
    random.seed(config.seed)
    torch.manual_seed(config.seed)
    model.set_normalization(train_x, train_y)
    cross_head = isinstance(model, CrossHeadValueMLP)

    def standardized_y(y: Tensor) -> Tensor:
        if cross_head:
            y = y.reshape(y.shape[0], model.target_layers, model.output_dim)
        return (y - model.y_mean) / model.y_std

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    generator = torch.Generator(device="cpu").manual_seed(config.seed)
    best_loss, best_epoch, stale = float("inf"), -1, 0
    best_state: dict[str, Tensor] = {}
    for epoch in range(config.epochs):
        model.train()
        order = torch.randperm(len(train_x), generator=generator, device="cpu").to(
            train_x.device
        )
        for start in range(0, len(order), config.batch_size):
            index = order[start : start + config.batch_size]
            optimizer.zero_grad(set_to_none=True)
            batch_x = (train_x[index] - model.x_mean) / model.x_std
            loss = _loss(
                model(batch_x), standardized_y(train_y[index]), config.cosine_weight
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.gradient_clip)
            optimizer.step()
        model.eval()
        with torch.no_grad():
            heldout_total = 0.0
            heldout_count = 0
            for start in range(0, len(eval_x), config.batch_size):
                batch_x = eval_x[start : start + config.batch_size]
                batch_y = eval_y[start : start + config.batch_size]
                value = _loss(
                    model((batch_x - model.x_mean) / model.x_std),
                    standardized_y(batch_y),
                    config.cosine_weight,
                )
                heldout_total += float(value) * len(batch_x)
                heldout_count += len(batch_x)
            heldout = heldout_total / heldout_count
        if heldout < best_loss - 1e-8:
            best_loss, best_epoch, stale = heldout, epoch, 0
            best_state = {
                name: value.detach().cpu().clone()
                for name, value in model.state_dict().items()
            }
            if checkpoint is not None:
                model.save(
                    checkpoint,
                    {"best_epoch": str(epoch), "best_heldout_loss": repr(heldout)},
                )
        else:
            stale += 1
            if stale >= config.patience:
                break
    model.load_state_dict(best_state)
    if checkpoint is not None:
        model.save(
            checkpoint,
            {"best_epoch": str(best_epoch), "best_heldout_loss": repr(best_loss)},
        )
    return {
        "best_epoch": best_epoch,
        "best_heldout_loss": best_loss,
        "epochs_ran": epoch + 1,
    }


def fit_ridge_residual(
    model: RidgeResidualValueMapper,
    train_x: Tensor,
    train_y: Tensor,
    validation_x: Tensor,
    validation_y: Tensor,
    *,
    config: TrainConfig = TrainConfig(),
    checkpoint: str | Path | None = None,
) -> dict[str, Any]:
    """Train only the residual, selecting epochs exclusively on validation data."""
    if (
        train_x.data_ptr() == validation_x.data_ptr()
        or train_y.data_ptr() == validation_y.data_ptr()
    ):
        raise ValueError("train and validation tensors must be disjoint")
    if not len(train_x) or not len(validation_x):
        raise ValueError("train and validation tensors must be non-empty")
    if (
        train_x.shape[0] != train_y.shape[0]
        or validation_x.shape[0] != validation_y.shape[0]
    ):
        raise ValueError("inputs and targets must be paired")
    random.seed(config.seed)
    torch.manual_seed(config.seed)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    generator = torch.Generator(device="cpu").manual_seed(config.seed)
    best_loss, best_epoch, stale = float("inf"), -1, 0
    best_state: dict[str, Tensor] = {}
    for epoch in range(config.epochs):
        model.train()
        order = torch.randperm(len(train_x), generator=generator).to(train_x.device)
        for start in range(0, len(order), config.batch_size):
            index = order[start : start + config.batch_size]
            optimizer.zero_grad(set_to_none=True)
            loss = _loss(
                model.predict(train_x[index]), train_y[index], config.cosine_weight
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.gradient_clip)
            optimizer.step()
        model.eval()
        with torch.no_grad():
            total = 0.0
            for start in range(0, len(validation_x), config.batch_size):
                batch_x = validation_x[start : start + config.batch_size]
                batch_y = validation_y[start : start + config.batch_size]
                total += float(
                    _loss(model.predict(batch_x), batch_y, config.cosine_weight)
                ) * len(batch_x)
            validation_loss = total / len(validation_x)
        if validation_loss < best_loss - 1e-8:
            best_loss, best_epoch, stale = validation_loss, epoch, 0
            best_state = {
                name: value.detach().cpu().clone()
                for name, value in model.state_dict().items()
            }
        else:
            stale += 1
            if stale >= config.patience:
                break
    model.load_state_dict(best_state)
    metadata = {
        "best_epoch": str(best_epoch),
        "best_validation_loss": repr(best_loss),
        "train_config": json.dumps(asdict(config), sort_keys=True),
        "selection_split": "validation",
    }
    model.metadata.update(metadata)
    if checkpoint is not None:
        model.save(checkpoint)
    return {
        "best_epoch": best_epoch,
        "best_validation_loss": best_loss,
        "epochs_ran": epoch + 1,
    }


def evaluate_mapper(
    model: LayerHeadMLP | CrossHeadValueMLP | RidgeResidualValueMapper,
    x: Tensor,
    y: Tensor,
) -> dict[str, Any]:
    """Return held-out raw-value cosine and NRMSE by layer and aggregate."""
    model.eval()
    with torch.no_grad():
        prediction = model.predict(x)
        vector_cosine = F.cosine_similarity(prediction, y, dim=-1)
        cosine = vector_cosine.mean(dim=0)
        rmse = (prediction - y).square().mean(dim=(0, 3)).sqrt()
        scale = y.std(dim=(0, 3), unbiased=False).clamp_min(1e-8)
        nrmse = rmse / scale
    layers = [
        {
            "layer": index,
            "cosine": float(cosine[index].mean()),
            "nrmse": float(nrmse[index].mean()),
            "heads": [
                {
                    "head": head,
                    "cosine": float(cosine[index, head]),
                    "nrmse": float(nrmse[index, head]),
                }
                for head in range(y.shape[2])
            ],
        }
        for index in range(model.target_layers)
    ]
    return {
        "layers": layers,
        "aggregate": {
            "cosine": float(cosine.mean()),
            "nrmse": float(nrmse.mean()),
        },
    }


def load_value_pair(
    source_path: str | Path,
    target_path: str | Path,
    k: int,
    *,
    source_indices: Tensor | None = None,
    cross_head: bool = False,
) -> tuple[Tensor, Tensor, Tensor]:
    """Load paired value captures and construct mapper inputs and targets."""
    from safetensors.torch import load_file

    source = load_file(str(source_path))["values"].float()
    target = load_file(str(target_path))["values"].float()
    if source.shape[1] != target.shape[1] or source.shape[3] != target.shape[3]:
        raise ValueError("source and target batch/sequence dimensions must match")
    indices = (
        nearest_normalized_depth_indices(source.shape[0], target.shape[0], k)
        if source_indices is None
        else torch.as_tensor(source_indices, dtype=torch.long)
    )
    if tuple(indices.shape) != (target.shape[0], k):
        raise ValueError("source_indices geometry does not match target layers and k")
    gather = gather_cross_head_values if cross_head else gather_source_values
    return gather(source, indices), flatten_target_values(target), indices


def load_source_indices(path: str | Path) -> Tensor:
    """Load explicit layer selection from any mapper artifact that contains it."""
    try:
        from safetensors.torch import load_file

        tensors = load_file(str(path), device="cpu")
        if "source_indices" in tensors:
            return tensors["source_indices"].long()
    except Exception:
        # Established mapper artifacts are JSON, not safetensors.
        pass
    try:
        from router.research.real_kv_transfer.mapper import load_mapper_artifact

        prior = load_mapper_artifact(path)
        return torch.tensor(
            [layer.source_layers for layer in prior.layer_maps], dtype=torch.long
        )
    except Exception as error:
        raise ValueError("could not load source indices from prior mapper") from error


def _load_any_mapper(
    path: str | Path, device: str | torch.device
) -> LayerHeadMLP | CrossHeadValueMLP | RidgeResidualValueMapper:
    from safetensors import safe_open

    with safe_open(str(path), framework="pt", device="cpu") as handle:
        model_type = (handle.metadata() or {}).get("model_type")
    if model_type == "cross_head_value_mlp":
        return CrossHeadValueMLP.load(path, device=device)
    if model_type == "ridge_residual_value_mapper":
        return RidgeResidualValueMapper.load(path, device=device)
    return LayerHeadMLP.load(path, device=device)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    train = sub.add_parser("train")
    for split in ("train", "eval"):
        train.add_argument(f"--{split}-source", required=True)
        train.add_argument(f"--{split}-target", required=True)
    train.add_argument("--output", required=True)
    train.add_argument("--device", default="cpu")
    train.add_argument("--k", type=int, default=2)
    train.add_argument("--rank", type=int, default=32)
    train.add_argument(
        "--source-indices-mapper",
        "--prior-mapper",
        dest="source_indices_mapper",
        help="artifact supplying explicit source_indices (default: normalized depth)",
    )
    for field, value in asdict(TrainConfig()).items():
        train.add_argument(
            f"--{field.replace('_', '-')}", type=type(value), default=value
        )
    residual = sub.add_parser("train-ridge-residual")
    for split in ("train", "validation"):
        residual.add_argument(f"--{split}-source", required=True)
        residual.add_argument(f"--{split}-target", required=True)
    residual.add_argument("--ridge", required=True)
    residual.add_argument("--output", required=True)
    residual.add_argument("--device", default="cpu")
    residual.add_argument("--rank", type=int, default=32)
    for field, value in asdict(TrainConfig()).items():
        residual.add_argument(
            f"--{field.replace('_', '-')}", type=type(value), default=value
        )
    evaluate = sub.add_parser("evaluate")
    evaluate.add_argument("--mapper", required=True)
    evaluate.add_argument("--source", required=True)
    evaluate.add_argument("--target", required=True)
    evaluate.add_argument(
        "--k", type=int, default=2, help="legacy mapper depth neighbors"
    )
    evaluate.add_argument("--device", default="cpu")
    return parser


def _require_disjoint_split_paths(
    train_source: str,
    train_target: str,
    validation_source: str,
    validation_target: str,
) -> None:
    """Reject split aliases before separate file loads hide pointer identity."""

    train_paths = {Path(train_source).resolve(), Path(train_target).resolve()}
    validation_paths = {
        Path(validation_source).resolve(),
        Path(validation_target).resolve(),
    }
    if train_paths & validation_paths:
        raise ValueError("train and validation tensors must be disjoint")


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.command == "train":
        _require_disjoint_split_paths(
            args.train_source,
            args.train_target,
            args.eval_source,
            args.eval_target,
        )
        # ``fit_mapper`` seeds batching, but the model is constructed before that
        # function is entered. Seed here as well so the public CLI's ``--seed``
        # controls parameter initialization and produces reproducible artifacts.
        torch.manual_seed(args.seed)
        explicit_indices = (
            load_source_indices(args.source_indices_mapper)[:, : args.k]
            if args.source_indices_mapper
            else None
        )
        train_x, train_y, indices = load_value_pair(
            args.train_source,
            args.train_target,
            args.k,
            source_indices=explicit_indices,
            cross_head=True,
        )
        eval_x, eval_y, eval_indices = load_value_pair(
            args.eval_source,
            args.eval_target,
            args.k,
            source_indices=indices,
            cross_head=True,
        )
        if not torch.equal(indices, eval_indices):
            raise ValueError("train/eval layer geometries differ")
        device = torch.device(args.device)
        train_x = train_x.to(device)
        train_y = train_y.to(device)
        eval_x = eval_x.to(device)
        eval_y = eval_y.to(device)
        from safetensors.torch import load_file

        source_shape = load_file(args.train_source, device="cpu")["values"].shape
        source_heads, source_head_dim = source_shape[2], source_shape[4]
        model = CrossHeadValueMLP(
            target_layers=train_y.shape[1],
            source_heads=source_heads,
            source_head_dim=source_head_dim,
            target_heads=train_y.shape[2],
            target_head_dim=train_y.shape[3],
            source_indices=indices,
            rank=args.rank,
        ).to(device)
        config = TrainConfig(
            **{name: getattr(args, name) for name in asdict(TrainConfig())}
        )
        history = fit_mapper(
            model,
            train_x,
            train_y,
            eval_x,
            eval_y,
            config=config,
            checkpoint=args.output,
        )
        print(
            json.dumps(
                {
                    "training": history,
                    "evaluation": evaluate_mapper(model, eval_x, eval_y),
                },
                indent=2,
            )
        )
    elif args.command == "train-ridge-residual":
        from safetensors.torch import load_file

        _require_disjoint_split_paths(
            args.train_source,
            args.train_target,
            args.validation_source,
            args.validation_target,
        )
        # The residual down projection is randomly initialized by ``from_ridge``.
        # Seed before construction, rather than only inside the fit loop, so two
        # identical CLI invocations have identical starting parameters.
        torch.manual_seed(args.seed)
        ridge_tensors = load_file(args.ridge, device="cpu")
        indices = ridge_tensors["source_indices"].long()
        k = indices.shape[1]
        train_x, train_y, _ = load_value_pair(
            args.train_source,
            args.train_target,
            k,
            source_indices=indices,
            cross_head=True,
        )
        validation_x, validation_y, _ = load_value_pair(
            args.validation_source,
            args.validation_target,
            k,
            source_indices=indices,
            cross_head=True,
        )
        device = torch.device(args.device)
        model = RidgeResidualValueMapper.from_ridge(
            args.ridge,
            target_heads=train_y.shape[2],
            target_head_dim=train_y.shape[3],
            rank=args.rank,
            device=device,
        )
        config = TrainConfig(
            **{name: getattr(args, name) for name in asdict(TrainConfig())}
        )
        history = fit_ridge_residual(
            model,
            train_x.to(device),
            train_y.to(device),
            validation_x.to(device),
            validation_y.to(device),
            config=config,
            checkpoint=args.output,
        )
        print(json.dumps({"training": history}, indent=2))
    else:
        model = _load_any_mapper(args.mapper, device=args.device)
        if isinstance(model, (CrossHeadValueMLP, RidgeResidualValueMapper)):
            x, y, _ = load_value_pair(
                args.source,
                args.target,
                model.source_indices.shape[1],
                source_indices=model.source_indices.cpu(),
                cross_head=True,
            )
        else:
            # Legacy evaluation retains normalized-depth behavior.
            x, y, _ = load_value_pair(args.source, args.target, args.k)
        x = x.to(args.device)
        y = y.to(args.device)
        print(json.dumps(evaluate_mapper(model, x, y), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
