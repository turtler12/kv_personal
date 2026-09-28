"""Fresh-process target-only consumer for a transported cross-family KV cache."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

try:
    from .cross_family_transport import import_cache
except ImportError:
    from cross_family_transport import import_cache


def _prefix_tokens(cache: Any) -> int:
    if hasattr(cache, "to_legacy_cache"):
        layers = tuple(cache.to_legacy_cache())
        if not layers:
            raise ValueError("transported cache has no layers")
        return int(layers[0][0].shape[-2])
    if hasattr(cache, "layers") and cache.layers:
        return int(cache.layers[0].keys.shape[-2])
    raise ValueError("transported cache has no readable layers")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", required=True)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--suffix-file", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    parser.add_argument(
        "--target-dtype",
        choices=("float16", "float32", "bfloat16"),
        default="float32",
    )
    parser.add_argument("--attention", choices=("eager", "sdpa"), default="eager")
    parser.add_argument("--max-new-tokens", type=int, default=8)
    args = parser.parse_args(argv)
    if args.max_new_tokens <= 0:
        raise ValueError("max_new_tokens must be positive")
    suffix = args.suffix_file.read_text()
    if not suffix:
        raise ValueError("suffix file must contain raw suffix text")
    args.output.mkdir(parents=True, exist_ok=False)

    device = torch.device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        torch.backends.mkldnn.enabled = False
    dtype = getattr(torch, args.target_dtype)
    tokenizer = AutoTokenizer.from_pretrained(
        args.target, use_fast=True, trust_remote_code=False
    )
    model: Any = AutoModelForCausalLM.from_pretrained(
        args.target,
        dtype=dtype,
        attn_implementation=args.attention,
        trust_remote_code=False,
    )
    model.to(device).eval().requires_grad_(False)
    config = model.config
    receiver_source = Path(__file__)
    transport_source = receiver_source.with_name("cross_family_transport.py")
    receiver_bytes = receiver_source.read_bytes()
    transport_bytes = transport_source.read_bytes()
    cache_bytes = args.cache.read_bytes()
    suffix_bytes = args.suffix_file.read_bytes()
    provenance = {
        "target_identity": args.target,
        "target_config": config.to_dict(),
        "device": args.device,
        "target_dtype": args.target_dtype,
        "attention": args.attention,
        "max_new_tokens": args.max_new_tokens,
        "input_cache": str(args.cache),
        "input_cache_sha256": hashlib.sha256(cache_bytes).hexdigest(),
        "suffix_file": str(args.suffix_file),
        "suffix_sha256": hashlib.sha256(suffix_bytes).hexdigest(),
        "receiver_sha256": hashlib.sha256(receiver_bytes).hexdigest(),
        "transport_sha256": hashlib.sha256(transport_bytes).hexdigest(),
        "torch": torch.__version__,
        "transformers": __import__("transformers").__version__,
        "pid": os.getpid(),
    }
    (args.output / "config.json").write_text(
        json.dumps(provenance, indent=2) + "\n"
    )
    (args.output / "execution-source.py").write_bytes(receiver_bytes)
    (args.output / "execution-transport.py").write_bytes(transport_bytes)
    head_dim = getattr(
        config, "head_dim", config.hidden_size // config.num_attention_heads
    )
    cache = import_cache(
        args.cache,
        args.target,
        device,
        dtype,
        expected_geometry=(
            config.num_hidden_layers,
            config.num_key_value_heads,
            head_dim,
        ),
    )
    prefix_tokens = _prefix_tokens(cache)
    suffix_ids = tokenizer.encode(suffix, add_special_tokens=False)
    if not suffix_ids:
        raise ValueError("suffix must tokenize to at least one token")
    input_ids = torch.tensor([suffix_ids], dtype=torch.long, device=device)

    target_forward_lengths: list[int] = []

    def record(_module: Any, call_args: tuple[Any, ...], call_kwargs: dict[str, Any]) -> None:
        ids = call_kwargs.get("input_ids", call_args[0] if call_args else None)
        if ids is not None:
            target_forward_lengths.append(int(ids.shape[-1]))

    model.register_forward_pre_hook(record, with_kwargs=True)
    generated: list[int] = []
    terminated = False
    eos = model.generation_config.eos_token_id
    eos_ids = {eos} if isinstance(eos, int) else set(eos or [])
    started = time.perf_counter()
    with torch.no_grad():
        output = model(
            input_ids=input_ids,
            past_key_values=cache,
            use_cache=True,
            logits_to_keep=1,
        )
        first_token_logits = output.logits[:, -1:].float().cpu()
        for token_index in range(args.max_new_tokens):
            token = output.logits[:, -1].argmax(-1)
            token_id = int(token)
            if token_id in eos_ids:
                terminated = True
                break
            generated.append(token_id)
            if token_index + 1 == args.max_new_tokens:
                break
            output = model(
                input_ids=token[:, None],
                past_key_values=output.past_key_values,
                use_cache=True,
                logits_to_keep=1,
            )
    elapsed = time.perf_counter() - started
    if tuple(first_token_logits.shape[:2]) != (1, 1):
        raise AssertionError("receiver first-token logits must have shape [1,1,vocab]")
    torch.save(first_token_logits, args.output / "first-token-logits.pt")
    result = {
        "answer": tokenizer.decode(generated, skip_special_tokens=True).strip(),
        "terminated": terminated,
        "prefix_cache_tokens": prefix_tokens,
        "suffix_tokens": len(suffix_ids),
        "target_forward_lengths": target_forward_lengths,
        "loaded_model": {
            "requested_identity": args.target,
            "config_name_or_path": str(config._name_or_path),
            "model_type": config.model_type,
            "dtype": str(model.dtype),
            "attention": args.attention,
            "device": str(device),
            "pid": os.getpid(),
        },
        "elapsed_seconds": elapsed,
    }
    (args.output / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
