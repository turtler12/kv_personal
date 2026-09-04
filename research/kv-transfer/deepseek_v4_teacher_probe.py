#!/usr/bin/env python3
"""Rollback-friendly DeepSeek V4 teacher-state capture probe.

This is an offline diagnostic. It loads the frozen target checkpoint across the
available GPUs, runs one short prompt, and records whether the Transformers
path exposes the hidden, router, and cache targets needed by learned-prefill
experiments. It does not modify weights or the production service.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any


def _shape_tree(value: Any, *, depth: int = 0) -> Any:
    """Return a JSON-safe structural summary without copying tensor payloads."""
    if depth > 5:
        return type(value).__name__
    shape = getattr(value, "shape", None)
    if shape is not None:
        return {
            "type": type(value).__name__,
            "shape": [int(item) for item in shape],
            "dtype": str(getattr(value, "dtype", "unknown")),
            "device": str(getattr(value, "device", "unknown")),
        }
    if isinstance(value, dict):
        return {
            str(key): _shape_tree(item, depth=depth + 1)
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [_shape_tree(item, depth=depth + 1) for item in value]
    if hasattr(value, "__dict__"):
        return {
            "type": type(value).__name__,
            "fields": {
                key: _shape_tree(item, depth=depth + 1)
                for key, item in vars(value).items()
                if not key.startswith("_")
            },
        }
    return type(value).__name__


def _tensor_digest(tensor: Any) -> str:
    import torch

    data = tensor.detach().to(device="cpu", dtype=torch.float32).contiguous()
    return hashlib.sha256(data.numpy().tobytes()).hexdigest()


def run(args: argparse.Namespace) -> dict[str, Any]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    model_path = str(Path(args.model).resolve()) if Path(args.model).exists() else args.model
    load_started = time.perf_counter()
    max_memory = {
        index: args.max_memory
        for index in range(torch.cuda.device_count())
    }
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        trust_remote_code=True,
        local_files_only=args.local_files_only,
        device_map="balanced",
        max_memory=max_memory,
        low_cpu_mem_usage=True,
        torch_dtype="auto",
    )
    model.eval()
    load_seconds = time.perf_counter() - load_started

    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        trust_remote_code=True,
        local_files_only=args.local_files_only,
    )
    encoded = tokenizer(args.prompt, return_tensors="pt", add_special_tokens=True)
    embedding_device = model.get_input_embeddings().weight.device
    encoded = {key: value.to(embedding_device) for key, value in encoded.items()}

    torch.cuda.synchronize()
    forward_started = time.perf_counter()
    with torch.inference_mode():
        output = model(
            **encoded,
            use_cache=True,
            output_hidden_states=True,
            output_router_logits=True,
            logits_to_keep=1,
        )
    torch.cuda.synchronize()
    forward_seconds = time.perf_counter() - forward_started

    hidden_states = output.hidden_states or ()
    router_logits = output.router_logits or ()
    selected_indices = sorted(
        {0, 1, len(hidden_states) // 4, len(hidden_states) // 2,
         3 * len(hidden_states) // 4, len(hidden_states) - 1}
    ) if hidden_states else []
    selected_hidden = {
        f"hidden_{index}": hidden_states[index][0, -1].detach().to(
            device="cpu", dtype=torch.float32
        )
        for index in selected_indices
    }
    if args.tensor_output and selected_hidden:
        from safetensors.torch import save_file

        tensor_path = Path(args.tensor_output)
        tensor_path.parent.mkdir(parents=True, exist_ok=True)
        save_file(selected_hidden, str(tensor_path))

    result = {
        "schema_version": 1,
        "model": args.model,
        "model_class": type(model).__name__,
        "load_seconds": load_seconds,
        "forward_seconds": forward_seconds,
        "prompt_tokens": int(encoded["input_ids"].shape[1]),
        "gpu_count": torch.cuda.device_count(),
        "device_map": {key: str(value) for key, value in model.hf_device_map.items()},
        "logits": _shape_tree(output.logits),
        "last_logits_sha256": _tensor_digest(output.logits[0, -1]),
        "hidden_state_count": len(hidden_states),
        "hidden_states": [_shape_tree(value) for value in hidden_states],
        "selected_hidden_sha256": {
            key: _tensor_digest(value) for key, value in selected_hidden.items()
        },
        "router_logit_count": len(router_logits),
        "router_logits": [_shape_tree(value) for value in router_logits],
        "past_key_values": _shape_tree(output.past_key_values),
        "max_memory_allocated_mib": {
            str(index): round(torch.cuda.max_memory_allocated(index) / 2**20, 2)
            for index in range(torch.cuda.device_count())
        },
    }
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--tensor-output", type=Path)
    parser.add_argument("--prompt", default="Explain why exact cache state matters.")
    parser.add_argument("--max-memory", default="70GiB")
    parser.add_argument("--local-files-only", action=argparse.BooleanOptionalAction, default=True)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    result = run(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
