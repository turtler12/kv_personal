# pyright: reportMissingImports=false
"""Evaluate co-resident quantized-70B to BF16-8B Ultravox cache transfer.

Models and the packed mapper are loaded once, then a contiguous development
range is scored through the same real audio, cache-transfer, and target decode
path as the latency benchmark. Final indices 384-454 are deliberately sealed.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Sequence

from .artifacts import sha256_file, write_artifact_json
from .cache_adapter import create_dynamic_cache
from .longbench_v2 import extract_answer
from .mapper import load_mapper_artifact, pack_linear_mapper
from .modeling import QwenRotaryAdapter
from .qwen3_speculative_greedy_benchmark import DecodeState, HfGreedyBackend, run_native_greedy
from .ultravox_70b_to_8b_benchmark import (
    SOURCE_BACKBONE,
    SOURCE_BACKBONE_REVISION,
    SOURCE_MODEL,
    SOURCE_REVISION,
    TARGET_BACKBONE,
    TARGET_BACKBONE_REVISION,
    TARGET_MODEL,
    TARGET_REVISION,
    ModelSpec,
    RotaryModuleAdapter,
    _default_prompt,
    _load_audio,
    _load_wrapper,
    _source_prefix,
    _validate_decoder_geometry,
    selected_cache_to_device,
    validate_mapper,
)
SCHEMA_VERSION = "ultravox-70b-to-8b-co-resident-quality/v1"


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-parquet", type=Path, required=True)
    parser.add_argument("--start-index", type=int, default=320)
    parser.add_argument("--end-index", type=int, default=383)
    parser.add_argument("--allow-final-split", action="store_true")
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
    parser.add_argument("--attn-implementation", choices=("sdpa", "eager"), default="sdpa")
    parser.add_argument("--local-files-only", action="store_true")
    args = parser.parse_args(argv)
    if args.start_index < 0 or args.end_index < args.start_index:
        parser.error("quality range must be non-negative and ordered")
    if args.end_index >= 384 and not args.allow_final_split:
        parser.error("final indices 384-454 require explicit --allow-final-split")
    if args.end_index > 454:
        parser.error("quality range exceeds the registered final split")
    if (args.source_device, args.target_device) != ("cuda:0", "cuda:1"):
        parser.error("the public contract requires source cuda:0 and target cuda:1")
    return args


def run(args: argparse.Namespace) -> dict[str, Any]:
    import torch

    if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
        raise RuntimeError("two visible CUDA GPUs are required")
    source_spec = ModelSpec(
        args.source_model,
        args.source_revision,
        args.source_backbone,
        args.source_backbone_revision,
        args.source_device,
    )
    target_spec = ModelSpec(
        args.target_model,
        args.target_revision,
        args.target_backbone,
        args.target_backbone_revision,
        args.target_device,
    )
    mapper = load_mapper_artifact(args.mapper, device="cpu")
    selected = validate_mapper(mapper, args)
    packed = pack_linear_mapper(mapper, device=args.target_device, dtype=torch.bfloat16)
    source = _load_wrapper(
        source_spec, torch=torch, source_quantization=args.source_quantization, args=args
    )
    target = _load_wrapper(target_spec, torch=torch, source_quantization=None, args=args)
    _validate_decoder_geometry(source, layers=80, expected_head_dim=128, label="source")
    _validate_decoder_geometry(target, layers=32, expected_head_dim=128, label="target")
    text = _default_prompt(source.processor.tokenizer)
    backend = HfGreedyBackend(target.model.language_model, torch=torch, device=args.target_device)
    source_rope = RotaryModuleAdapter(
        source.model.language_model.model.rotary_emb,
        torch=torch,
        device=args.target_device,
    )
    target_rope = QwenRotaryAdapter(target.model.language_model)
    rows: list[dict[str, Any]] = []
    started = time.perf_counter()
    for index in range(args.start_index, args.end_index + 1):
        args.dataset_index = index
        args.audio_file = None
        args.text = None
        audio, sampling_rate, reference, _ = _load_audio(args)
        prefix, boundary, _, _ = _source_prefix(
            source.model,
            source.processor,
            audio=audio,
            sampling_rate=sampling_rate,
            text=text,
            torch=torch,
            device=args.source_device,
        )
        transferred = selected_cache_to_device(
            prefix.cache, selected, device=args.target_device, dtype=torch.bfloat16
        )
        positions = torch.arange(prefix.length, device=args.target_device, dtype=torch.long)
        mapped = packed.map(
            transferred,
            positions=positions,
            source_rope=source_rope,
            target_rope=target_rope,
        )
        cache = create_dynamic_cache(tuple((layer.keys, layer.values) for layer in mapped))
        state = backend.advance(DecodeState(cache, boundary, prefix.length), boundary)
        generation = run_native_greedy(target=backend, state=state, max_new_tokens=8)
        output = target.processor.tokenizer.decode(
            generation.token_ids, skip_special_tokens=True
        )
        predicted = extract_answer(output)
        rows.append(
            {
                "index": index,
                "reference": reference,
                "predicted": predicted,
                "correct": predicted == reference,
                "output": output,
                "prefix_cache_tokens": prefix.length,
            }
        )
        print(json.dumps(rows[-1]), flush=True)
    correct = sum(bool(row["correct"]) for row in rows)
    payload = {
        "schema_version": SCHEMA_VERSION,
        "split": {
            "start": args.start_index,
            "end": args.end_index,
            "count": len(rows),
            "final_384_454_opened": bool(args.end_index >= 384),
        },
        "contract": {
            "source_precision": args.source_quantization,
            "target_precision": "bfloat16",
            "transport": "in-memory-selected-layers",
            "decode_tokens_per_example": 8,
        },
        "pins": {
            "source": asdict(source_spec),
            "target": asdict(target_spec),
            "mapper_path": str(args.mapper),
            "mapper_file_sha256": sha256_file(args.mapper),
            "mapper_digest": mapper.digest(),
            "selected_source_layers": list(selected),
        },
        "summary": {
            "correct": correct,
            "total": len(rows),
            "accuracy": correct / len(rows),
            "wall_seconds": time.perf_counter() - started,
        },
        "rows": rows,
    }
    write_artifact_json(args.output, payload)
    return payload


def main(argv: Sequence[str] | None = None) -> None:
    run(parse_args(argv))


if __name__ == "__main__":
    main()
