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


def _gather_all_heads(source: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    """Return [target_layers, examples*sequence, k*heads*dim]."""
    selected = source[indices.to(source.device)]  # target,k,batch,heads,seq,dim
    target, k, batch, heads, sequence, dim = selected.shape
    return selected.permute(0, 2, 4, 1, 3, 5).reshape(
        target, batch * sequence, k * heads * dim
    )


def _targets(target: torch.Tensor) -> torch.Tensor:
    """Return [target_layers, examples*sequence, heads*dim]."""
    layers, batch, heads, sequence, dim = target.shape
    return target.permute(0, 1, 3, 2, 4).reshape(layers, batch * sequence, heads * dim)


def fit_and_evaluate(
    train_source: torch.Tensor,
    train_target: torch.Tensor,
    eval_source: torch.Tensor,
    eval_target: torch.Tensor,
    *,
    regularization: float,
    source_indices: torch.Tensor,
) -> tuple[dict[str, object], dict[str, torch.Tensor]]:
    train_x = _gather_all_heads(train_source, source_indices).float()
    train_y = _targets(train_target).float()
    eval_x = _gather_all_heads(eval_source, source_indices).float()
    eval_y = _targets(eval_target).float()
    layers, _, features = train_x.shape
    outputs = train_y.shape[-1]
    weights = torch.empty(layers, features, outputs, device=train_x.device)
    x_mean = train_x.mean(1)
    x_std = train_x.std(1, unbiased=False).clamp_min(1e-6)
    y_mean = train_y.mean(1)
    layer_metrics = []
    for layer in range(layers):
        x = (train_x[layer] - x_mean[layer]) / x_std[layer]
        y = train_y[layer] - y_mean[layer]
        covariance = x.T @ x
        covariance.diagonal().add_(regularization)
        weights[layer] = torch.linalg.solve(covariance, x.T @ y)
        prediction = ((eval_x[layer] - x_mean[layer]) / x_std[layer]) @ weights[
            layer
        ] + y_mean[layer]
        target = eval_y[layer]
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
        "weights": weights.cpu().contiguous(),
        "x_mean": x_mean.cpu().contiguous(),
        "x_std": x_std.cpu().contiguous(),
        "y_mean": y_mean.cpu().contiguous(),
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
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    args = parser.parse_args()
    device = torch.device(args.device)
    train_source = load_file(args.train_source)["values"].to(device)
    train_target = load_file(args.train_target)["values"].to(device)
    eval_source = load_file(args.eval_source)["values"].to(device)
    eval_target = load_file(args.eval_target)["values"].to(device)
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
