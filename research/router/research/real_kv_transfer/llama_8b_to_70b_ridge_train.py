# pyright: reportMissingImports=false
"""Train a content-space ridge mapper from Llama-3.1-8B to Llama-3.3-70B.

The two checkpoints are never resident together.  The source is captured in
BF16 or optional NF4 first, then unloaded; the target is captured second, then
unloaded; finally the CPU captures are moved to one GPU for the ridge solve.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import time
import uuid
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .artifacts import sha256_file, write_json_atomic
from .cache_adapter import to_legacy_cache
from .layer_selection import LayerPairScore
from .llama_8b_to_70b_probe import (
    SOURCE_MODEL_ID,
    SOURCE_REVISION,
    TARGET_MODEL_ID,
    TARGET_REVISION,
    target_loader_kwargs,
)
from .mapper import fit_transfer_map, save_mapper_artifact
from .rope import invert_rope

SCHEMA_VERSION = "llama-8b-to-70b-ridge-train/v2"


def fixed_length_token_chunks(
    token_ids: Sequence[int], *, sequences: int, sequence_length: int, stride: int
) -> tuple[tuple[int, ...], ...]:
    """Select deterministic, fixed-length windows from one token stream."""

    if sequences <= 0 or sequence_length <= 0 or stride <= 0:
        raise ValueError("sequences, sequence_length, and stride must be positive")
    required = (sequences - 1) * stride + sequence_length
    if len(token_ids) < required:
        raise ValueError(
            f"prompt file produced {len(token_ids)} tokens; need at least {required}"
        )
    return tuple(
        tuple(int(token) for token in token_ids[start : start + sequence_length])
        for start in range(0, sequences * stride, stride)
    )


def normalized_depth_layer_scores(
    source_layers: int, target_layers: int
) -> tuple[LayerPairScore, ...]:
    """Create deterministic synthetic rankings by normalized layer depth."""

    if source_layers <= 0 or target_layers <= 0:
        raise ValueError("layer counts must be positive")
    source_denominator = max(source_layers - 1, 1)
    target_denominator = max(target_layers - 1, 1)
    scores = []
    for target_layer in range(target_layers):
        target_depth = target_layer / target_denominator
        for source_layer in range(source_layers):
            source_depth = source_layer / source_denominator
            score = 1.0 - abs(source_depth - target_depth)
            scores.append(
                LayerPairScore(
                    source_layer=source_layer,
                    target_layer=target_layer,
                    key_r2=score,
                    value_r2=score,
                    mean_r2=score,
                )
            )
    return tuple(scores)


def parse_max_memory(value: str) -> dict[Any, Any]:
    """Parse Accelerate max-memory JSON, preserving ``cpu`` and integer GPUs."""

    try:
        parsed = json.loads(value)
    except json.JSONDecodeError as error:
        raise argparse.ArgumentTypeError("max memory must be a JSON object") from error
    if not isinstance(parsed, dict) or not parsed:
        raise argparse.ArgumentTypeError("max memory must be a non-empty JSON object")
    return {
        int(key) if str(key).isdigit() else str(key): limit
        for key, limit in parsed.items()
    }


def rotary_device(model: Any, fallback: Any) -> Any:
    """Return the device hosting the model's rotary module."""

    rotary = getattr(getattr(model, "model", None), "rotary_emb", None)
    if rotary is None or not callable(rotary):
        raise TypeError("model does not expose model.rotary_emb")
    rotary_module: Any = rotary
    for tensor in (
        *tuple(rotary_module.parameters()),
        *tuple(rotary_module.buffers()),
    ):
        return tensor.device
    device_map = getattr(model, "hf_device_map", None)
    if isinstance(device_map, dict):
        for name in ("model.rotary_emb", "model.model.rotary_emb"):
            if name in device_map:
                device = device_map[name]
                return f"cuda:{device}" if isinstance(device, int) else device
    return fallback


def strip_layer_key_to_cpu(model: Any, key: Any, positions: Any) -> Any:
    """Strip Llama RoPE on the rotary module's device and retain BF16 on CPU."""

    import torch

    rotary = model.model.rotary_emb
    device = rotary_device(model, key.device)
    key_on_rotary_device = key.detach().to(device=device, dtype=torch.float32)
    position_ids = positions.to(device=device, dtype=torch.long)
    if position_ids.ndim == 1:
        position_ids = position_ids.unsqueeze(0)
    reference = torch.zeros(
        (key_on_rotary_device.shape[0], key_on_rotary_device.shape[2], 1),
        device=device,
        dtype=key_on_rotary_device.dtype,
    )
    cos, sin = rotary(reference, position_ids)
    return invert_rope(key_on_rotary_device, cos, sin).to(
        device="cpu", dtype=torch.bfloat16
    )


def stack_captures(
    captures: Sequence[Sequence[tuple[Any, Any]]],
) -> tuple[Any, Any]:
    """Stack per-sequence caches into layer-major calibration tensors."""

    import torch

    if not captures:
        raise ValueError("captures must not be empty")
    layer_count = len(captures[0])
    if layer_count == 0 or any(len(capture) != layer_count for capture in captures):
        raise ValueError("captures must have a consistent non-zero layer count")
    keys = torch.stack(
        [torch.cat([capture[layer][0] for capture in captures], dim=0) for layer in range(layer_count)]
    )
    values = torch.stack(
        [torch.cat([capture[layer][1] for capture in captures], dim=0) for layer in range(layer_count)]
    )
    return keys, values


def _model_input_device(model: Any) -> Any:
    device_map = getattr(model, "hf_device_map", None)
    if isinstance(device_map, dict):
        for name in ("model.embed_tokens", "model.model.embed_tokens", ""):
            if name in device_map:
                device = device_map[name]
                return f"cuda:{device}" if isinstance(device, int) else device
    return next(model.parameters()).device


def _capture_content_caches(
    model: Any, token_chunks: Sequence[Sequence[int]]
) -> tuple[Any, Any, dict[str, Any]]:
    import torch

    captures = []
    started = time.perf_counter()
    for chunk in token_chunks:
        input_device = _model_input_device(model)
        input_ids = torch.tensor([chunk], dtype=torch.long, device=input_device)
        positions = torch.arange(len(chunk), dtype=torch.long)
        with torch.inference_mode():
            output = model(input_ids=input_ids, use_cache=True, return_dict=True)
        layers = []
        for key, value in to_legacy_cache(output.past_key_values):
            layers.append(
                (
                    strip_layer_key_to_cpu(model, key, positions),
                    value.detach().to(device="cpu", dtype=torch.bfloat16),
                )
            )
        captures.append(tuple(layers))
        del input_ids, output
    elapsed = time.perf_counter() - started
    keys, values = stack_captures(captures)
    return keys, values, {
        "elapsed_seconds": elapsed,
        "cache_shape": list(keys.shape),
        "storage_dtype": str(keys.dtype),
    }


def _empty_cuda() -> None:
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def source_loader_kwargs(
    torch: Any,
    *,
    nf4: bool,
    max_memory: Mapping[Any, Any] | None,
    quantization_config_factory: Any | None = None,
) -> dict[str, Any]:
    """Build source loader kwargs pinned to GPU 0 with optional NF4."""

    if nf4:
        kwargs = target_loader_kwargs(
            torch,
            load_in_4bit=True,
            max_memory=max_memory,
            quantization_config_factory=quantization_config_factory,
        )
        kwargs["device_map"] = {"": "cuda:0"}
        return kwargs
    kwargs: dict[str, Any] = {
        "torch_dtype": torch.bfloat16,
        "device_map": {"": "cuda:0"},
        "attn_implementation": "sdpa",
    }
    if max_memory is not None:
        kwargs["max_memory"] = dict(max_memory)
    return kwargs


def _load_source(max_memory: Mapping[Any, Any] | None, *, nf4: bool) -> Any:
    import torch
    from transformers import AutoModelForCausalLM

    kwargs = source_loader_kwargs(torch, nf4=nf4, max_memory=max_memory)
    return AutoModelForCausalLM.from_pretrained(
        SOURCE_MODEL_ID,
        revision=SOURCE_REVISION,
        local_files_only=True,
        **kwargs,
    ).eval()


def _load_target(max_memory: Mapping[Any, Any] | None, *, nf4: bool) -> Any:
    import torch
    from transformers import AutoModelForCausalLM

    kwargs = target_loader_kwargs(
        torch, load_in_4bit=nf4, max_memory=max_memory
    )
    return AutoModelForCausalLM.from_pretrained(
        TARGET_MODEL_ID,
        revision=TARGET_REVISION,
        local_files_only=True,
        **kwargs,
    ).eval()


def save_mapper_atomic(artifact: Any, path: Path) -> None:
    """Materialize the safetensors mapper and atomically publish it."""

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        save_mapper_artifact(artifact, temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def train_ridge_mapper(
    prompt_file: Path,
    *,
    sequences: int,
    sequence_length: int,
    stride: int,
    k: int,
    ridge_lambda: float,
    output_mapper: Path,
    output_manifest: Path,
    source_nf4: bool = False,
    source_max_memory: Mapping[Any, Any] | None = None,
    target_nf4: bool = True,
    target_max_memory: Mapping[Any, Any] | None = None,
    fit_device: str = "cuda:0",
    standardize: bool = False,
) -> dict[str, Any]:
    """Capture both checkpoints sequentially, fit the mapper, and save outputs."""

    import torch
    from transformers import AutoTokenizer

    if k <= 0 or ridge_lambda < 0:
        raise ValueError("k must be positive and ridge_lambda must be non-negative")
    text = prompt_file.read_text(encoding="utf-8")
    tokenizer = AutoTokenizer.from_pretrained(
        SOURCE_MODEL_ID, revision=SOURCE_REVISION, local_files_only=True
    )
    token_ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    chunks = fixed_length_token_chunks(
        token_ids,
        sequences=sequences,
        sequence_length=sequence_length,
        stride=stride,
    )

    total_started = time.perf_counter()
    source = _load_source(source_max_memory, nf4=source_nf4)
    source_keys, source_values, source_stats = _capture_content_caches(source, chunks)
    source_layers = int(source.config.num_hidden_layers)
    del source
    _empty_cuda()

    target = _load_target(target_max_memory, nf4=target_nf4)
    target_keys, target_values, target_stats = _capture_content_caches(target, chunks)
    target_layers = int(target.config.num_hidden_layers)
    del target
    _empty_cuda()

    if source_keys.shape[2:] != target_keys.shape[2:]:
        raise ValueError(
            "source and target cache head/token/dimension geometry must match"
        )
    if k > source_layers:
        raise ValueError("k cannot exceed the source layer count")

    scores = normalized_depth_layer_scores(source_layers, target_layers)
    fit_started = time.perf_counter()
    source_keys = source_keys.to(fit_device)
    source_values = source_values.to(fit_device)
    target_keys = target_keys.to(fit_device)
    target_values = target_values.to(fit_device)
    artifact = fit_transfer_map(
        source_keys,
        source_values,
        target_keys,
        target_values,
        layer_scores=scores,
        k=k,
        ridge_lambda=ridge_lambda,
        solve_dtype="float32",
        standardize=standardize,
        source_model_id=SOURCE_MODEL_ID,
        source_revision=SOURCE_REVISION,
        target_model_id=TARGET_MODEL_ID,
        target_revision=TARGET_REVISION,
    )
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    fit_seconds = time.perf_counter() - fit_started
    save_mapper_atomic(artifact, output_mapper)

    manifest = {
        "schema_version": SCHEMA_VERSION,
        "source": {
            "model_id": SOURCE_MODEL_ID,
            "revision": SOURCE_REVISION,
            "nf4": source_nf4,
            "quantization": (
                "bitsandbytes-nf4-double-quant" if source_nf4 else "none"
            ),
            "max_memory": dict(source_max_memory) if source_max_memory else None,
            **source_stats,
        },
        "target": {
            "model_id": TARGET_MODEL_ID,
            "revision": TARGET_REVISION,
            "nf4": target_nf4,
            "max_memory": dict(target_max_memory) if target_max_memory else None,
            **target_stats,
        },
        "local_files_only": True,
        "calibration": {
            "prompt_file": str(prompt_file),
            "sequences": sequences,
            "sequence_length": sequence_length,
            "stride": stride,
            "token_stream_length": len(token_ids),
        },
        "fit": {
            "k": k,
            "ridge_lambda": ridge_lambda,
            "fit_device": fit_device,
            "fit_seconds": fit_seconds,
            "standardize": standardize,
            "layer_ranking": "synthetic normalized-depth distance",
            "selected_source_layers": {
                str(layer_map.target_layer): list(layer_map.source_layers)
                for layer_map in artifact.layer_maps
            },
        },
        "mapper": {
            "path": str(output_mapper),
            "sha256": sha256_file(output_mapper),
            "size_bytes": output_mapper.stat().st_size,
            "digest": artifact.digest(),
        },
        "total_seconds": time.perf_counter() - total_started,
    }
    write_json_atomic(output_manifest, manifest)
    return manifest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt-file", type=Path, required=True)
    parser.add_argument("--sequences", type=int, default=4)
    parser.add_argument("--sequence-length", type=int, default=512)
    parser.add_argument("--stride", type=int, default=512)
    parser.add_argument("--k", type=int, default=1)
    parser.add_argument("--ridge-lambda", type=float, default=0.01)
    parser.add_argument("--output-mapper", type=Path, required=True)
    parser.add_argument("--output-manifest", type=Path, required=True)
    parser.add_argument(
        "--source-nf4", action=argparse.BooleanOptionalAction, default=False
    )
    parser.add_argument("--source-max-memory", type=parse_max_memory)
    parser.add_argument(
        "--target-nf4", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--target-max-memory", type=parse_max_memory)
    parser.add_argument("--fit-device", default="cuda:0")
    parser.add_argument(
        "--standardize", action=argparse.BooleanOptionalAction, default=False
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    train_ridge_mapper(
        args.prompt_file,
        sequences=args.sequences,
        sequence_length=args.sequence_length,
        stride=args.stride,
        k=args.k,
        ridge_lambda=args.ridge_lambda,
        output_mapper=args.output_mapper,
        output_manifest=args.output_manifest,
        source_nf4=args.source_nf4,
        source_max_memory=args.source_max_memory,
        target_nf4=args.target_nf4,
        target_max_memory=args.target_max_memory,
        fit_device=args.fit_device,
        standardize=args.standardize,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
