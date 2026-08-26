# pyright: reportMissingImports=false
"""Measure real Qwen3-32B to Qwen3-8B KV tensor distances on H100s.

The raw 64-layer source cache is recorded as incomparable to the native 36-layer
cache. The aligned source control uses normalized-depth nearest-layer copying.
All comparable key metrics are computed in pre-RoPE content space.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .artifacts import write_json_atomic
from .config import load_config
from .mapper import (
    CacheLayer,
    load_mapper_artifact,
    map_source_cache_to_target_cache,
    nearest_layer_copy,
    normalise_cache_layers,
)
from .modeling import QwenRotaryAdapter, load_pinned_checkpoint
from .residual_rollout import (
    _assert_token_id_identity,
    _apply_residual_to_base,
    _cache_to_device,
    _content_cache,
    _load_token_samples,
    _model_pin,
    _source_cache_rope_for_device,
    _tensor_sha256,
    load_residual_for_inference,
    mapper_provenance,
    set_determinism,
)

FROZEN_FINEWEB_SAMPLE_OFFSET = 22_000


@dataclass(frozen=True, slots=True)
class MeasurementConfig:
    config: Path
    mapper: Path
    output: Path
    residual_checkpoint: Path | None = None
    residual_scale: float | None = None
    samples: int = 1
    sample_offset: int = FROZEN_FINEWEB_SAMPLE_OFFSET
    max_seq_len: int = 256
    source_device: str = "cuda:0"
    target_device: str = "cuda:1"
    dtype: str = "bfloat16"
    local_files_only: bool = True
    seed: int = 20260825

    def __post_init__(self) -> None:
        if self.samples <= 0 or self.max_seq_len <= 1:
            raise ValueError("samples must be positive and max_seq_len must exceed one")
        if self.sample_offset < 0:
            raise ValueError("sample_offset must be non-negative")


def _stats(prediction: Any, target: Any) -> dict[str, float]:
    """Return stable float64 distance statistics for equally shaped tensors."""
    import torch

    pred = prediction.detach().to(device="cpu", dtype=torch.float64).reshape(-1)
    truth = target.detach().to(device="cpu", dtype=torch.float64).reshape(-1)
    if pred.shape != truth.shape:
        raise ValueError(f"metric tensor shape mismatch: {pred.shape} != {truth.shape}")
    residual = pred - truth
    eps = torch.finfo(torch.float64).eps
    squared_error = torch.sum(residual * residual)
    target_squared = torch.sum(truth * truth)
    rmse = torch.sqrt(torch.mean(residual * residual))
    target_rms = torch.sqrt(torch.mean(truth * truth))
    cosine_denominator = torch.linalg.vector_norm(pred) * torch.linalg.vector_norm(
        truth
    )
    centered = truth - torch.mean(truth)
    total_sum_squares = torch.sum(centered * centered)
    return {
        "nrmse": float((rmse / torch.clamp(target_rms, min=eps)).item()),
        "cosine": float(
            (torch.dot(pred, truth) / torch.clamp(cosine_denominator, min=eps)).item()
        ),
        "residual_target_norm": float(
            (
                torch.sqrt(squared_error)
                / torch.clamp(torch.sqrt(target_squared), min=eps)
            ).item()
        ),
        "r2": float(
            (1.0 - squared_error / torch.clamp(total_sum_squares, min=eps)).item()
        ),
    }


def tensor_distance_report(
    candidate: Sequence[CacheLayer], target: Sequence[CacheLayer]
) -> dict[str, Any]:
    """Compute aggregate, per-target-layer, and per-KV-head K/V metrics."""
    import torch

    if len(candidate) != len(target):
        raise ValueError("candidate and target layer counts differ")
    result: dict[str, Any] = {"aggregate": {}, "per_target_layer": []}
    for kind, attribute in (("key", "keys"), ("value", "values")):
        result["aggregate"][kind] = _stats(
            torch.cat([getattr(layer, attribute).reshape(-1) for layer in candidate]),
            torch.cat([getattr(layer, attribute).reshape(-1) for layer in target]),
        )
    for layer_index, (candidate_layer, target_layer) in enumerate(
        zip(candidate, target, strict=True)
    ):
        layer_row: dict[str, Any] = {
            "target_layer": layer_index,
            "aggregate": {},
            "per_kv_head": [],
        }
        for kind, attribute in (("key", "keys"), ("value", "values")):
            layer_row["aggregate"][kind] = _stats(
                getattr(candidate_layer, attribute), getattr(target_layer, attribute)
            )
        heads = int(target_layer.keys.shape[1])
        for head in range(heads):
            layer_row["per_kv_head"].append(
                {
                    "kv_head": head,
                    "key": _stats(
                        candidate_layer.keys[:, head], target_layer.keys[:, head]
                    ),
                    "value": _stats(
                        candidate_layer.values[:, head], target_layer.values[:, head]
                    ),
                }
            )
        result["per_target_layer"].append(layer_row)
    return result


def _prefill(model: Any, input_ids: Any) -> tuple[CacheLayer, ...]:
    outputs = model(input_ids=input_ids, use_cache=True, return_dict=True)
    return normalise_cache_layers(outputs.past_key_values)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run(args: MeasurementConfig) -> dict[str, Any]:
    """Load pinned models and execute the measurement. This is the GPU entry point."""
    import torch

    set_determinism(args.seed)
    cfg = load_config(args.config)
    source = load_pinned_checkpoint(
        _model_pin(cfg.source),
        torch_dtype=args.dtype,
        device_map={"": args.source_device},
        local_files_only=args.local_files_only,
    )
    target = load_pinned_checkpoint(
        _model_pin(cfg.target),
        torch_dtype=args.dtype,
        device_map={"": args.target_device},
        local_files_only=args.local_files_only,
    )
    source.model.eval().requires_grad_(False)
    target.model.eval().requires_grad_(False)
    _assert_token_id_identity(source.tokenizer, target.tokenizer)
    artifact_dtype = (
        torch.bfloat16 if args.dtype in {"bfloat16", "bf16"} else torch.float32
    )
    artifact = load_mapper_artifact(
        args.mapper, device=args.target_device, dtype=artifact_dtype
    )
    residual = None
    residual_metadata = None
    if args.residual_checkpoint is not None:
        residual, residual_metadata = load_residual_for_inference(
            args.residual_checkpoint,
            torch=torch,
            device=args.target_device,
            dtype=torch.float32,
            base_mode="ridge",
            feature_mode="base",
            mapper_digest=mapper_provenance(args.mapper)["mapper_digest"],
            residual_scale=args.residual_scale,
        )
    source_rope = QwenRotaryAdapter(source.model)
    target_rope = QwenRotaryAdapter(target.model)
    source_cache_rope = _source_cache_rope_for_device(
        source_model=source.model,
        target_model=target.model,
        source_rope=source_rope,
        target_rope=target_rope,
        source_device=args.source_device,
        target_device=args.target_device,
    )
    samples = _load_token_samples(
        cfg,
        target.tokenizer,
        args.samples,
        args.max_seq_len,
        sample_offset=args.sample_offset,
    )
    sample_reports = []
    with torch.inference_mode():
        for sample in samples:
            source_cache = _prefill(source.model, sample.to(args.source_device))
            target_cache = _prefill(target.model, sample.to(args.target_device))
            source_on_target = _cache_to_device(source_cache, args.target_device)
            positions = torch.arange(
                sample.shape[1], device=args.target_device
            ).unsqueeze(0)
            aligned = nearest_layer_copy(source_on_target, len(target_cache))
            ridge = map_source_cache_to_target_cache(
                source_on_target,
                artifact,
                positions=positions,
                source_rope=source_cache_rope,
                target_rope=target_rope,
            )
            target_content = _content_cache(
                target_cache, positions=positions, rope=target_rope
            )
            aligned_content = _content_cache(
                aligned, positions=positions, rope=source_cache_rope
            )
            ridge_content = _content_cache(ridge, positions=positions, rope=target_rope)
            residual_cache = None
            residual_content = None
            if residual is not None:
                residual_cache = _apply_residual_to_base(
                    ridge,
                    residual,
                    positions=positions,
                    base_mode="ridge",
                    source_rope=source_cache_rope,
                    target_rope=target_rope,
                    feature_mode="base",
                )
                residual_content = _content_cache(
                    residual_cache, positions=positions, rope=target_rope
                )
            pairwise = {
                "nearest_depth_aligned_source_to_native_target": tensor_distance_report(
                    aligned_content, target_content
                ),
                "ridge_mapped_to_native_target": tensor_distance_report(
                    ridge_content, target_content
                ),
                "nearest_depth_aligned_source_to_ridge_mapped": tensor_distance_report(
                    aligned_content, ridge_content
                ),
            }
            distances_to_target = {
                "raw_source": {
                    "comparable": False,
                    "reason": "raw source has 64 layers while native target has 36; no layer correspondence is defined",
                    "source_layers": len(source_cache),
                    "target_layers": len(target_cache),
                },
                "nearest_depth_aligned_source": tensor_distance_report(
                    aligned_content, target_content
                ),
                "ridge_mapped": tensor_distance_report(ridge_content, target_content),
                "native_target": tensor_distance_report(target_content, target_content),
            }
            if residual_content is not None:
                pairwise["ridge_plus_residual_to_native_target"] = (
                    tensor_distance_report(residual_content, target_content)
                )
                pairwise["ridge_mapped_to_ridge_plus_residual"] = (
                    tensor_distance_report(ridge_content, residual_content)
                )
                distances_to_target["ridge_plus_residual"] = tensor_distance_report(
                    residual_content, target_content
                )
            sample_reports.append(
                {
                    "token_ids_sha256": _tensor_sha256(sample),
                    "tokens": int(sample.shape[1]),
                    "pairwise_distances": pairwise,
                    "distances_to_native_target": distances_to_target,
                }
            )
    report = {
        "schema_version": "qwen3-32b-to-8b-kv-distance/v1",
        "config": {
            **asdict(args),
            "config": str(args.config),
            "mapper": str(args.mapper),
            "output": str(args.output),
            "residual_checkpoint": (
                None
                if args.residual_checkpoint is None
                else str(args.residual_checkpoint)
            ),
        },
        "comparison_space": {
            "keys": "pre-RoPE content space",
            "values": "native value space",
        },
        "mapper": mapper_provenance(args.mapper),
        "residual": (
            None
            if args.residual_checkpoint is None
            else {
                "path": str(args.residual_checkpoint),
                "sha256": _sha256_file(args.residual_checkpoint),
                "metadata": residual_metadata,
            }
        ),
        "samples": sample_reports,
    }
    write_json_atomic(args.output, report)
    return report


def parse_args(argv: Sequence[str] | None = None) -> MeasurementConfig:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--mapper", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--residual-checkpoint", type=Path)
    parser.add_argument("--residual-scale", type=float)
    parser.add_argument("--samples", type=int, default=1)
    parser.add_argument(
        "--sample-offset", type=int, default=FROZEN_FINEWEB_SAMPLE_OFFSET
    )
    parser.add_argument("--max-seq-len", type=int, default=256)
    parser.add_argument("--source-device", default="cuda:0")
    parser.add_argument("--target-device", default="cuda:1")
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--seed", type=int, default=20260825)
    parser.add_argument(
        "--allow-downloads", dest="local_files_only", action="store_false"
    )
    parser.set_defaults(local_files_only=True)
    return MeasurementConfig(**vars(parser.parse_args(argv)))


def main(argv: Sequence[str] | None = None) -> None:
    print(json.dumps(run(parse_args(argv)), sort_keys=True))


if __name__ == "__main__":
    main()
    (load_residual_for_inference,)
