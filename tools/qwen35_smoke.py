"""Real-weight Qwen3.5-9B -> Qwen3.8-27B mapped-continuation smoke.

Example on two GPUs with pinned snapshots and a fitted structured map::

    python tools/qwen35_smoke.py \
      --map artifacts/qwen35-map.safetensors \
      --source-device cuda:0 --target-device cuda:1 --offline \
      --native-tail 16 --max-new-tokens 16

The receiver tokenizer is called exactly once for the prompt. The smoke prints
one JSON object comparing native target, native source, mapped M0, and a mapped
receiver-native-tail arm. ``--native-tail`` includes the final mandatory
receiver boundary token, so 1024 maps at ``prompt_tokens - 1024``.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def _compute_dtype(name: str) -> Any | None:
    if name == "auto":
        return None
    import torch

    return {
        "float32": torch.float32,
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
    }[name]


def _agreement(reference: tuple[int, ...], candidate: tuple[int, ...]) -> dict[str, Any]:
    paired = list(zip(reference, candidate, strict=False))
    common = 0
    for left, right in paired:
        if left != right:
            break
        common += 1
    return {
        "common_prefix_tokens": common,
        "token_agreement": (
            sum(left == right for left, right in paired) / len(paired) if paired else 0.0
        ),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default="qwen35-9B")
    parser.add_argument("--target", default="qwen38-27B")
    parser.add_argument("--map", required=True, type=Path, help="Qwen35Map safetensors artifact")
    parser.add_argument("--source-device", default="cuda:0")
    parser.add_argument("--target-device", default="cuda:1")
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument(
        "--compute-dtype",
        choices=("auto", "float32", "bfloat16", "float16"),
        default="float32",
        help="mapper accumulation dtype",
    )
    parser.add_argument("--offline", action="store_true", help="require pinned snapshots locally")
    parser.add_argument(
        "--prompt",
        default="Write one concise sentence explaining why cache transfer can reduce latency.",
    )
    parser.add_argument(
        "--native-tail",
        type=int,
        default=2,
        help="total trailing prompt tokens run on the target, including the boundary token",
    )
    parser.add_argument("--source-chunk", type=int)
    parser.add_argument("--target-chunk", type=int)
    parser.add_argument("--max-new-tokens", type=int, default=8)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    import torch
    import transformers

    from kvt.qwen35_continue import (
        compare_continuations,
        validate_artifact_pair,
    )
    from kvt.qwen35_loader import TOKENIZER_MODEL_ID, TOKENIZER_REVISION
    from kvt.qwen35_map import load as load_map
    from kvt.registry import load_model

    started = time.perf_counter()
    source = load_model(
        args.source,
        device=args.source_device,
        dtype=args.dtype,
        local_files_only=args.offline,
    )
    target = load_model(
        args.target,
        device=args.target_device,
        dtype=args.dtype,
        local_files_only=args.offline,
    )
    artifact = load_map(args.map)
    validate_artifact_pair(artifact, source, target)

    ids, arms = compare_continuations(
        target.tokenizer,
        source.model,
        target.model,
        artifact,
        args.prompt,
        native_tail_tokens=args.native_tail,
        max_new_tokens=args.max_new_tokens,
        source_chunk=args.source_chunk,
        target_chunk=args.target_chunk,
        compute_dtype=_compute_dtype(args.compute_dtype),
    )

    reference = arms["native_target"].token_ids
    rows = {}
    for name, arm in arms.items():
        rows[name] = {
            "token_ids": list(arm.token_ids),
            "text": target.tokenizer.decode(arm.token_ids, skip_special_tokens=True),
            "prompt_tokens_on_arm_model": arm.prompt_tokens,
            **_agreement(reference, arm.token_ids),
        }

    result = {
        "source": {
            "name": args.source,
            "model_id": source.spec.model_id,
            "revision": source.spec.revision,
            "device": args.source_device,
        },
        "target": {
            "name": args.target,
            "model_id": target.spec.model_id,
            "revision": target.spec.revision,
            "device": args.target_device,
        },
        "receiver_tokenizer": {
            "model_id": TOKENIZER_MODEL_ID,
            "revision": TOKENIZER_REVISION,
            "loaded_name_or_path": getattr(target.tokenizer, "name_or_path", None),
        },
        "transformers": transformers.__version__,
        "mapper": {"path": str(args.map), "digest": artifact.digest()},
        "prompt": args.prompt,
        "prompt_tokens": int(ids.shape[1]),
        "native_tail_tokens": args.native_tail,
        "max_new_tokens": args.max_new_tokens,
        "arms": rows,
        "elapsed_seconds": round(time.perf_counter() - started, 3),
        "peak_cuda_gib": {
            f"cuda:{index}": round(torch.cuda.max_memory_allocated(index) / 2**30, 3)
            for index in range(torch.cuda.device_count())
        },
    }
    print(json.dumps(result, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
