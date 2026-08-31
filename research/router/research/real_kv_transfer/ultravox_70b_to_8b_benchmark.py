# pyright: reportMissingImports=false
"""Public two-GPU Ultravox 70B-to-8B cache-transfer benchmark.

The source wrapper is quantized with bitsandbytes NF4 on ``cuda:0`` and the
target wrapper is BF16 on ``cuda:1``.  A real audio prefix is evaluated by the
70B model, only mapper-selected source layers cross GPUs in memory, the
numerically safe centered packed runtime from :mod:`mapper` constructs an 8B
cache, and the held-out prompt boundary is consumed by the 8B decoder before a
fixed 128-token greedy decode.

No network transport or remote execution is performed by this program.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import statistics
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Literal, Sequence

from .artifacts import sha256_file, write_artifact_json
from .cache_adapter import create_dynamic_cache, to_legacy_cache
from .mapper import CacheLayer, load_mapper_artifact, pack_linear_mapper
from .modeling import QwenRotaryAdapter
from .qwen3_speculative_greedy_benchmark import DecodeState, HfGreedyBackend, run_native_greedy
from .ultravox_speculative_greedy_benchmark import (
    ModelSpec,
    RotaryModuleAdapter,
    _default_prompt,
    _load_audio,
    _move_inputs,
    _snapshot,
    _sync,
    _validate_decoder_geometry,
)
from .ultravox_transfer import materialize_patched_wrapper_config

SCHEMA_VERSION = "ultravox-70b-to-8b-co-resident/v1"
SelectedTransferMode = Literal["per-tensor", "batched"]
FINAL_SPLIT = range(384, 455)
SOURCE_MODEL = "fixie-ai/ultravox-v0_5-llama-3_3-70b"
SOURCE_REVISION = "adbc4202680235e7d9b7666a5a6de3e666c36eec"
SOURCE_BACKBONE = "mlx-community/Llama-3.3-70B-Instruct-bf16"
SOURCE_BACKBONE_REVISION = "7ced2d99aa416177f4a9b582bb1d7f6f45457e44"
TARGET_MODEL = "fixie-ai/ultravox-v0_5-llama-3_1-8b"
TARGET_REVISION = "94aa77f70ca548e669ea61f737e159b2fddbb7f7"
TARGET_BACKBONE = "NousResearch/Meta-Llama-3.1-8B-Instruct"
TARGET_BACKBONE_REVISION = "d10aef7999a2b5ba950ab3974312feeedbfe0b77"


@dataclass(frozen=True, slots=True)
class Trial:
    repetition: int
    phases_ms: dict[str, float]
    ttft_ms: float
    decode_ms: float
    total_ms: float
    decode_tokens_per_second: float
    token_ids: tuple[int, ...]
    output: str
    gpu_memory: dict[str, Any]
    integrity: dict[str, Any]


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--audio-file", type=Path)
    source.add_argument("--dataset-parquet", type=Path)
    parser.add_argument("--dataset-index", type=int)
    parser.add_argument("--allow-final-split", action="store_true")
    parser.add_argument("--text")
    parser.add_argument("--mapper", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source-model", default=SOURCE_MODEL)
    parser.add_argument("--source-revision", default=SOURCE_REVISION)
    parser.add_argument("--source-backbone", default=SOURCE_BACKBONE)
    parser.add_argument("--source-backbone-revision", default=SOURCE_BACKBONE_REVISION)
    parser.add_argument("--target-model", default=TARGET_MODEL)
    parser.add_argument("--target-revision", default=TARGET_REVISION)
    parser.add_argument("--target-backbone", default=TARGET_BACKBONE)
    parser.add_argument("--target-backbone-revision", default=TARGET_BACKBONE_REVISION)
    parser.add_argument("--source-device", default="cuda:0")
    parser.add_argument("--target-device", default="cuda:1")
    parser.add_argument("--source-quantization", choices=("nf4", "int8"), default="nf4")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--repetitions", type=int, default=5)
    parser.add_argument("--attn-implementation", choices=("sdpa", "eager"), default="sdpa")
    parser.add_argument(
        "--selected-transfer-mode",
        choices=("per-tensor", "batched"),
        default="per-tensor",
        help=(
            "selected-cache P2P implementation; 'per-tensor' is the historical "
            "default and 'batched' is an experimental, correctness-gated opt-in"
        ),
    )
    parser.add_argument("--local-files-only", action="store_true")
    args = parser.parse_args(argv)
    if args.dataset_parquet is not None and args.dataset_index is None:
        parser.error("--dataset-parquet requires --dataset-index")
    if args.audio_file is not None and args.dataset_index is not None:
        parser.error("--dataset-index is only valid with --dataset-parquet")
    if args.dataset_index in FINAL_SPLIT and not args.allow_final_split:
        parser.error("indices 384-454 are final data; explicit --allow-final-split is required")
    if (args.source_device, args.target_device) != ("cuda:0", "cuda:1"):
        parser.error("the public contract requires source cuda:0 and target cuda:1")
    if args.max_new_tokens != 128:
        parser.error("the public contract requires exactly 128 decode tokens")
    if args.warmups < 0 or args.repetitions < 1:
        parser.error("warmups must be non-negative and repetitions positive")
    return args


def validate_mapper(mapper: Any, args: argparse.Namespace) -> tuple[int, ...]:
    mismatches = []
    for label, actual, expected in (
        ("source revision", mapper.source_revision, args.source_revision),
        ("target revision", mapper.target_revision, args.target_revision),
    ):
        if actual != expected:
            mismatches.append(f"{label}: mapper={actual!r}, CLI={expected!r}")
    if mismatches:
        raise ValueError("mapper/model pin mismatch: " + "; ".join(mismatches))
    if len(mapper.layer_maps) != 32 or mapper.source_kv_heads != 8 or mapper.head_dim != 128:
        raise ValueError("mapper must implement the Ultravox 70B-to-8B 32-layer KV geometry")
    selected = tuple(sorted({i for layer in mapper.layer_maps for i in layer.source_layers}))
    if not selected or selected[0] < 0 or selected[-1] >= 80:
        raise ValueError("mapper selected source layers must be within [0, 80)")
    return selected


def selected_cache_to_device(
    cache: Any,
    selected: Sequence[int],
    *,
    device: str,
    dtype: Any,
    mode: SelectedTransferMode = "per-tensor",
) -> tuple[Any, ...]:
    """Copy only selected cache tensors while retaining original layer indices.

    ``per-tensor`` is the historical path. ``batched`` packs selected K/V tensors
    into one source allocation and issues one device/dtype transfer. Returned
    tensors are views into the target batch, which is safe because mapping is
    read-only. The opt-in path deliberately fails instead of falling back when
    tensors cannot be stacked, so a benchmark can never silently change arms.
    """
    legacy = to_legacy_cache(cache)
    selected_set = set(selected)
    if mode not in ("per-tensor", "batched"):
        raise ValueError(f"unknown selected cache transfer mode: {mode!r}")
    if mode == "per-tensor":
        return tuple(
            CacheLayer(key.to(device=device, dtype=dtype), value.to(device=device, dtype=dtype))
            if index in selected_set
            # The mapper normalizer requires a CacheLayer at every original index,
            # but never reads unselected entries. Null sentinels avoid copying them.
            else CacheLayer(None, None)
            for index, (key, value) in enumerate(legacy)
        )

    selected_pairs = tuple(
        (index, key, value)
        for index, (key, value) in enumerate(legacy)
        if index in selected_set
    )
    if not selected_pairs:
        return tuple(CacheLayer(None, None) for _ in legacy)

    import torch

    tensors = tuple(
        tensor for _index, key, value in selected_pairs for tensor in (key, value)
    )
    if not all(isinstance(tensor, torch.Tensor) for tensor in tensors):
        raise TypeError("batched selected-cache transfer requires torch tensors")
    packed = torch.stack(tensors).to(device=device, dtype=dtype)
    transferred_by_index = {
        index: CacheLayer(packed[2 * slot], packed[2 * slot + 1])
        for slot, (index, _key, _value) in enumerate(selected_pairs)
    }
    return tuple(
        transferred_by_index.get(index, CacheLayer(None, None))
        for index in range(len(legacy))
    )


def _tensor_digest(layers: Sequence[Any], selected: Sequence[int]) -> str:
    import torch

    digest = hashlib.sha256()
    for index in selected:
        layer = layers[index]
        for tensor in (layer.keys, layer.values):
            value = tensor.detach().contiguous().cpu()
            digest.update(str(tuple(value.shape)).encode())
            digest.update(str(value.dtype).encode())
            digest.update(value.view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def _memory(torch: Any) -> dict[str, Any]:
    result = {}
    for index in (0, 1):
        free, total = torch.cuda.mem_get_info(index)
        result[f"cuda:{index}"] = {
            "allocated_bytes": int(torch.cuda.memory_allocated(index)),
            "reserved_bytes": int(torch.cuda.memory_reserved(index)),
            "peak_allocated_bytes": int(torch.cuda.max_memory_allocated(index)),
            "free_bytes": int(free),
            "total_bytes": int(total),
        }
    return result


def _timed(torch: Any, devices: Sequence[str], call: Callable[[], Any]) -> tuple[Any, float]:
    _sync(torch, *devices)
    started = time.perf_counter()
    value = call()
    _sync(torch, *devices)
    return value, (time.perf_counter() - started) * 1000.0


def _load_wrapper(
    spec: ModelSpec,
    *,
    torch: Any,
    source_quantization: str | None,
    args: argparse.Namespace,
) -> Any:
    import tempfile
    from transformers import AutoModel, AutoProcessor, BitsAndBytesConfig

    wrapper = _snapshot(spec.model, spec.revision, local_files_only=args.local_files_only)
    backbone = _snapshot(spec.backbone, spec.backbone_revision, local_files_only=args.local_files_only)
    patched = materialize_patched_wrapper_config(
        wrapper,
        backbone,
        output_dir=Path(tempfile.mkdtemp(prefix="ultravox-70b-8b-wrapper-")),
        patch_nested_quantization=source_quantization is not None,
    )
    kwargs: dict[str, Any] = {
        "trust_remote_code": True,
        "local_files_only": True,
        "device_map": {"": spec.device},
        "attn_implementation": args.attn_implementation,
        "torch_dtype": torch.bfloat16,
    }
    if source_quantization == "nf4":
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
    elif source_quantization == "int8":
        kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
    model = AutoModel.from_pretrained(str(patched), **kwargs).eval()
    model.requires_grad_(False)
    processor = AutoProcessor.from_pretrained(str(patched), trust_remote_code=True, local_files_only=True)
    return type("Loaded", (), {"spec": spec, "model": model, "processor": processor,
                                "wrapper_snapshot": wrapper, "backbone_snapshot": backbone})()


def _source_prefix(model: Any, processor: Any, *, audio: Any, sampling_rate: int, text: str,
                   torch: Any, device: str) -> tuple[DecodeState, int, tuple[int, ...], dict[str, float]]:
    phases: dict[str, float] = {}
    encoded, phases["audio_processor"] = _timed(
        torch, (), lambda: processor(text=text, audio=audio, sampling_rate=sampling_rate, return_tensors="pt")
    )
    inputs, phases["source_host_to_device"] = _timed(
        torch, (device,), lambda: _move_inputs(dict(encoded), device=device, dtype=torch.bfloat16)
    )
    ids = inputs["input_ids"]
    if int(ids.shape[-1]) < 2:
        raise ValueError("Ultravox prompt must contain at least two tokens")
    boundary = int(ids[0, -1].item())
    prompt_ids = tuple(int(x) for x in ids[0].detach().cpu().tolist())
    inputs["input_ids"] = ids[:, :-1]
    if "attention_mask" in inputs:
        inputs["attention_mask"] = inputs["attention_mask"][:, :-1]
    def prefill() -> Any:
        with torch.inference_mode():
            return model(**inputs, use_cache=True, return_dict=True)

    output, phases["source_audio_prefix_prefill"] = _timed(torch, (device,), prefill)
    cache_length = int(to_legacy_cache(output.past_key_values)[0][0].shape[-2])
    return DecodeState(output.past_key_values, boundary, cache_length), boundary, prompt_ids, phases


def _summary(trials: Sequence[Trial]) -> dict[str, float]:
    return {
        "median_ttft_ms": statistics.median(t.ttft_ms for t in trials),
        "median_decode_ms": statistics.median(t.decode_ms for t in trials),
        "median_total_ms": statistics.median(t.total_ms for t in trials),
        "median_decode_tokens_per_second": statistics.median(t.decode_tokens_per_second for t in trials),
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    import bitsandbytes
    import torch

    if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
        raise RuntimeError("two visible CUDA GPUs are required")
    audio, sampling_rate, reference, sample = _load_audio(args)
    source_spec = ModelSpec(args.source_model, args.source_revision, args.source_backbone,
                            args.source_backbone_revision, args.source_device)
    target_spec = ModelSpec(args.target_model, args.target_revision, args.target_backbone,
                            args.target_backbone_revision, args.target_device)
    mapper = load_mapper_artifact(args.mapper, device="cpu")
    selected = validate_mapper(mapper, args)
    mapper_file_sha = sha256_file(args.mapper)
    packed = pack_linear_mapper(mapper, device=args.target_device, dtype=torch.bfloat16)
    source = _load_wrapper(
        source_spec, torch=torch, source_quantization=args.source_quantization, args=args
    )
    target = _load_wrapper(target_spec, torch=torch, source_quantization=None, args=args)
    _validate_decoder_geometry(source, layers=80, expected_head_dim=128, label="source")
    _validate_decoder_geometry(target, layers=32, expected_head_dim=128, label="target")
    text = args.text or _default_prompt(source.processor.tokenizer)
    backend = HfGreedyBackend(target.model.language_model, torch=torch, device=args.target_device)
    source_rope = RotaryModuleAdapter(source.model.language_model.model.rotary_emb,
                                      torch=torch, device=args.target_device)
    target_rope = QwenRotaryAdapter(target.model.language_model)
    trials: list[Trial] = []
    for iteration in range(args.warmups + args.repetitions):
        torch.cuda.reset_peak_memory_stats(0)
        torch.cuda.reset_peak_memory_stats(1)
        wall = time.perf_counter()
        prefix, boundary, prompt_ids, phases = _source_prefix(
            source.model, source.processor, audio=audio, sampling_rate=sampling_rate,
            text=text, torch=torch, device=args.source_device
        )
        transferred, phases["selected_cache_transfer"] = _timed(
            torch, (args.source_device, args.target_device),
            lambda: selected_cache_to_device(prefix.cache, selected, device=args.target_device,
                                             dtype=torch.bfloat16,
                                             mode=args.selected_transfer_mode),
        )
        positions = torch.arange(prefix.length, device=args.target_device, dtype=torch.long)
        mapped, phases["packed_centered_mapping"] = _timed(
            torch, (args.target_device,),
            lambda: packed.map(transferred, positions=positions, source_rope=source_rope,
                               target_rope=target_rope),
        )
        mapped_cache, phases["target_cache_materialization"] = _timed(
            torch, (args.target_device,),
            lambda: create_dynamic_cache(tuple((layer.keys, layer.values) for layer in mapped)),
        )
        placeholder = DecodeState(mapped_cache, boundary, prefix.length)
        state, phases["target_boundary_decode"] = _timed(
            torch, (args.target_device,), lambda: backend.advance(placeholder, boundary)
        )
        ttft_ms = (time.perf_counter() - wall) * 1000.0
        generation, decode_ms = _timed(
            torch, (args.target_device,),
            lambda: run_native_greedy(target=backend, state=state,
                                      max_new_tokens=args.max_new_tokens),
        )
        total_ms = (time.perf_counter() - wall) * 1000.0
        if iteration >= args.warmups:
            target_layers = tuple(CacheLayer(x.keys, x.values) for x in mapped)
            trials.append(Trial(
                repetition=iteration - args.warmups,
                phases_ms=phases,
                ttft_ms=ttft_ms,
                decode_ms=decode_ms,
                total_ms=total_ms,
                decode_tokens_per_second=len(generation.token_ids) / (decode_ms / 1000.0),
                token_ids=generation.token_ids,
                output=target.processor.tokenizer.decode(generation.token_ids, skip_special_tokens=True),
                gpu_memory=_memory(torch),
                integrity={
                    "prompt_token_ids_sha256": hashlib.sha256(json.dumps(prompt_ids).encode()).hexdigest(),
                    "selected_source_cache_sha256": _tensor_digest(transferred, selected),
                    "mapped_target_cache_sha256": _tensor_digest(target_layers, range(len(target_layers))),
                    "finite_mapped_cache": all(bool(torch.isfinite(x.keys).all() and torch.isfinite(x.values).all()) for x in target_layers),
                    "boundary_token_id": boundary,
                    "prefix_cache_tokens": prefix.length,
                },
            ))
    payload = {
        "schema_version": SCHEMA_VERSION,
        "sample": sample,
        "reference": reference,
        "contract": {"source_precision": (
            "bitsandbytes-nf4-double-quant-bf16-compute"
            if args.source_quantization == "nf4"
            else "bitsandbytes-int8"
        ),
                     "target_precision": "bfloat16", "transport": "in-memory-selected-layers",
                     "selected_transfer_mode": args.selected_transfer_mode,
                     "experimental_batched_transfer": args.selected_transfer_mode == "batched",
                     "decode_tokens": 128, "final_indices": [384, 454],
                     "final_split_explicitly_unlocked": bool(args.allow_final_split)},
        "pins": {"source": asdict(source_spec), "target": asdict(target_spec),
                 "mapper_path": str(args.mapper), "mapper_file_sha256": mapper_file_sha,
                 "mapper_digest": mapper.digest(), "selected_source_layers": list(selected)},
        "environment": {"python": platform.python_version(), "torch": torch.__version__,
                        "cuda": torch.version.cuda, "bitsandbytes": bitsandbytes.__version__,
                        "gpus": [torch.cuda.get_device_name(i) for i in (0, 1)]},
        "trials": [asdict(trial) for trial in trials],
        "summary": _summary(trials),
        "integrity": {"trial_count": len(trials), "all_mapped_cache_finite":
                      all(t.integrity["finite_mapped_cache"] for t in trials)},
    }
    write_artifact_json(args.output, payload)
    return payload


def main(argv: Sequence[str] | None = None) -> None:
    run(parse_args(argv))


if __name__ == "__main__":
    main()
