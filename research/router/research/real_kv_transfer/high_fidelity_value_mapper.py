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

FORMAT_VERSION = "high-fidelity-value-mapper-v1"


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
        if metadata.get("format") != FORMAT_VERSION:
            raise ValueError("unsupported mapper format")
        config = json.loads(metadata["config"])
        model = cls(**config)
        model.load_state_dict(load_file(str(path), device=str(device)))
        model.to(device)
        model.metadata = {
            k: v for k, v in metadata.items() if k not in {"format", "config"}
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
    model: LayerHeadMLP,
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
    train_xs = (train_x - model.x_mean) / model.x_std
    train_ys = (train_y - model.y_mean) / model.y_std
    eval_xs = (eval_x - model.x_mean) / model.x_std
    eval_ys = (eval_y - model.y_mean) / model.y_std
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    generator = torch.Generator(device="cpu").manual_seed(config.seed)
    best_loss, best_epoch, stale = float("inf"), -1, 0
    best_state: dict[str, Tensor] = {}
    for epoch in range(config.epochs):
        model.train()
        order = torch.randperm(len(train_xs), generator=generator, device="cpu").to(
            train_x.device
        )
        for start in range(0, len(order), config.batch_size):
            index = order[start : start + config.batch_size]
            optimizer.zero_grad(set_to_none=True)
            loss = _loss(model(train_xs[index]), train_ys[index], config.cosine_weight)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.gradient_clip)
            optimizer.step()
        model.eval()
        with torch.no_grad():
            heldout = float(_loss(model(eval_xs), eval_ys, config.cosine_weight))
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


def evaluate_mapper(model: LayerHeadMLP, x: Tensor, y: Tensor) -> dict[str, Any]:
    """Return held-out raw-value cosine and NRMSE by layer and aggregate."""
    model.eval()
    with torch.no_grad():
        prediction = model.predict(x)
        cosine = F.cosine_similarity(prediction, y, dim=-1).mean(dim=(0, 2))
        rmse = (prediction - y).square().mean(dim=(0, 2, 3)).sqrt()
        scale = y.std(dim=(0, 2, 3), unbiased=False).clamp_min(1e-8)
        nrmse = rmse / scale
    layers = [
        {"layer": index, "cosine": float(cosine[index]), "nrmse": float(nrmse[index])}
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
    source_path: str | Path, target_path: str | Path, k: int
) -> tuple[Tensor, Tensor, Tensor]:
    """Load paired value captures and construct mapper inputs and targets."""
    from safetensors.torch import load_file

    source = load_file(str(source_path))["values"].float()
    target = load_file(str(target_path))["values"].float()
    if source.shape[1:4:2] != target.shape[1:4:2] or source.shape[2] != target.shape[2]:
        raise ValueError("source and target batch/head/sequence dimensions must match")
    indices = nearest_normalized_depth_indices(source.shape[0], target.shape[0], k)
    return gather_source_values(source, indices), flatten_target_values(target), indices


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
    for field, value in asdict(TrainConfig()).items():
        train.add_argument(
            f"--{field.replace('_', '-')}", type=type(value), default=value
        )
    evaluate = sub.add_parser("evaluate")
    evaluate.add_argument("--mapper", required=True)
    evaluate.add_argument("--source", required=True)
    evaluate.add_argument("--target", required=True)
    evaluate.add_argument("--k", type=int, default=2)
    evaluate.add_argument("--device", default="cpu")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.command == "train":
        train_x, train_y, indices = load_value_pair(
            args.train_source, args.train_target, args.k
        )
        eval_x, eval_y, eval_indices = load_value_pair(
            args.eval_source, args.eval_target, args.k
        )
        if not torch.equal(indices, eval_indices):
            raise ValueError("train/eval layer geometries differ")
        device = torch.device(args.device)
        train_x = train_x.to(device)
        train_y = train_y.to(device)
        eval_x = eval_x.to(device)
        eval_y = eval_y.to(device)
        model = LayerHeadMLP(
            train_y.shape[1],
            train_y.shape[2],
            train_x.shape[3],
            train_y.shape[3],
            args.rank,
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
    else:
        model = LayerHeadMLP.load(args.mapper, device=args.device)
        x, y, _ = load_value_pair(args.source, args.target, args.k)
        x = x.to(args.device)
        y = y.to(args.device)
        print(json.dumps(evaluate_mapper(model, x, y), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
