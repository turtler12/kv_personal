"""Fit a leak-free cross-head linear ridge baseline for Qwen3 value caches."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

from router.research.real_kv_transfer.high_fidelity_value_mapper import (
    nearest_normalized_depth_indices,
)
from router.research.real_kv_transfer.mapper import load_mapper_artifact


def _gather_one_layer(source: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    """Return one target layer's design as [examples*sequence, k*heads*dim]."""
    selected = source[indices.to(source.device)]  # k,batch,heads,seq,dim
    k, batch, heads, sequence, dim = selected.shape
    return selected.permute(1, 3, 0, 2, 4).reshape(batch * sequence, k * heads * dim)


def _one_target(target: torch.Tensor) -> torch.Tensor:
    """Return one target layer as [examples*sequence, heads*dim]."""
    batch, heads, sequence, dim = target.shape
    return target.permute(0, 2, 1, 3).reshape(batch * sequence, heads * dim)


def fit_and_evaluate(
    train_source: torch.Tensor,
    train_target: torch.Tensor,
    eval_source: torch.Tensor,
    eval_target: torch.Tensor,
    *,
    regularization: float,
    source_indices: torch.Tensor,
    device: torch.device,
) -> tuple[dict[str, object], dict[str, torch.Tensor]]:
    layers = train_target.shape[0]
    features = source_indices.shape[1] * train_source.shape[2] * train_source.shape[4]
    outputs = train_target.shape[2] * train_target.shape[4]
    weights = torch.empty(layers, features, outputs)
    x_mean = torch.empty(layers, features)
    x_std = torch.empty(layers, features)
    y_mean = torch.empty(layers, outputs)
    layer_metrics = []
    for layer in range(layers):
        train_x = _gather_one_layer(train_source, source_indices[layer]).to(
            device=device, dtype=torch.float32
        )
        train_y = _one_target(train_target[layer]).to(
            device=device, dtype=torch.float32
        )
        eval_x = _gather_one_layer(eval_source, source_indices[layer]).to(
            device=device, dtype=torch.float32
        )
        eval_y = _one_target(eval_target[layer]).to(device=device, dtype=torch.float32)
        layer_x_mean = train_x.mean(0)
        layer_x_std = train_x.std(0, unbiased=False).clamp_min(1e-6)
        layer_y_mean = train_y.mean(0)
        x = (train_x - layer_x_mean) / layer_x_std
        y = train_y - layer_y_mean
        covariance = x.T @ x
        covariance.diagonal().add_(regularization)
        layer_weights = torch.linalg.solve(covariance, x.T @ y)
        prediction = (
            (eval_x - layer_x_mean) / layer_x_std
        ) @ layer_weights + layer_y_mean
        target = eval_y
        vectors = prediction.reshape(-1, eval_target.shape[2], eval_target.shape[4])
        target_vectors = target.reshape_as(vectors)
        cosine = F.cosine_similarity(vectors, target_vectors, dim=-1)
        rmse = (prediction - target).square().mean().sqrt()
        scale = target.std(unbiased=False).clamp_min(1e-8)
        layer_metrics.append(
            {
                "layer": layer,
                "cosine": float(cosine.mean()),
                "nrmse": float(rmse / scale),
            }
        )
        weights[layer].copy_(layer_weights.cpu())
        x_mean[layer].copy_(layer_x_mean.cpu())
        x_std[layer].copy_(layer_x_std.cpu())
        y_mean[layer].copy_(layer_y_mean.cpu())
        print(
            "JCODE_PROGRESS "
            + json.dumps(
                {
                    "current": layer + 1,
                    "total": layers,
                    "unit": "layers",
                    "message": "fitting cross-head ridge",
                }
            ),
            flush=True,
        )
    result = {
        "regularization": regularization,
        "source_indices": source_indices.cpu().tolist(),
        "layers": layer_metrics,
        "aggregate": {
            "cosine": sum(item["cosine"] for item in layer_metrics) / layers,
            "nrmse": sum(item["nrmse"] for item in layer_metrics) / layers,
            "min_layer_cosine": min(item["cosine"] for item in layer_metrics),
        },
    }
    tensors = {
        "weights": weights.contiguous(),
        "x_mean": x_mean.contiguous(),
        "x_std": x_std.contiguous(),
        "y_mean": y_mean.contiguous(),
        "source_indices": source_indices.cpu().contiguous(),
    }
    return result, tensors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for split in ("train", "eval"):
        parser.add_argument(f"--{split}-source", required=True)
        parser.add_argument(f"--{split}-target", required=True)
    parser.add_argument("--regularization", type=float, default=1.0)
    parser.add_argument("--k", type=int, default=1)
    parser.add_argument("--source-indices-mapper")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    args = parser.parse_args()
    device = torch.device(args.device)
    train_source = load_file(args.train_source)["values"]
    train_target = load_file(args.train_target)["values"]
    eval_source = load_file(args.eval_source)["values"]
    eval_target = load_file(args.eval_target)["values"]
    if args.source_indices_mapper:
        prior = load_mapper_artifact(args.source_indices_mapper)
        indices = torch.tensor(
            [layer.source_layers[: args.k] for layer in prior.layer_maps],
            dtype=torch.long,
        )
        if indices.shape != (train_target.shape[0], args.k):
            raise ValueError("prior mapper does not contain enough source layers")
    else:
        indices = nearest_normalized_depth_indices(
            train_source.shape[0], train_target.shape[0], args.k
        )
    result, tensors = fit_and_evaluate(
        train_source,
        train_target,
        eval_source,
        eval_target,
        regularization=args.regularization,
        source_indices=indices,
        device=device,
    )
    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    save_file(
        tensors,
        str(args.checkpoint),
        metadata={
            "format": "high-fidelity-cross-head-ridge-v1",
            "regularization": repr(args.regularization),
        },
    )
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["aggregate"], sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
