"""Engineering-only full-length GPU capacity probe for Dense Latent.

This command runs one phase-II-shaped forward/backward pass with frozen Qwen
models and a freshly initialized adapter.  It does not update or save adapter
weights and its output is not scientific evidence.  The purpose is to measure
whether a directed model pair fits at the replication protocol's requested
sequence lengths on one GPU.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import asdict
import hashlib
import importlib.metadata
import json
from pathlib import Path
import time
from typing import Any

import torch

from .modeling import CachePair, DenseLatentAdapter
from .runtime import content_to_cache, load_model, prefill_content, suffix_hidden
from .train import geometry, trace_cross_entropy


SCHEMA = "dense-latent-capacity-probe.v1"
SOURCE_TEXT = (
    "Dense latent communication capacity probe. Public deterministic text is "
    "repeated only to exercise the requested source context length. "
)
RECEIVER_PROMPT = (
    "Continue the deterministic engineering trace from the transferred cache."
)
TRACE_TEXT = (
    " This is a public deterministic teacher-forcing trace used only for GPU "
    "memory and gradient capacity measurement."
)


def repeated_token_ids(tokenizer: Any, text: str, length: int) -> list[int]:
    """Encode public text once, then repeat it to an exact positive length."""
    if length <= 0:
        raise ValueError("token length must be positive")
    encoded = list(tokenizer.encode(text, add_special_tokens=False))
    if not encoded:
        raise ValueError("capacity-probe text encoded to no tokens")
    repeats = (length + len(encoded) - 1) // len(encoded)
    return (encoded * repeats)[:length]


def teacher_forcing_ids(
    tokenizer: Any, suffix_tokens: int
) -> tuple[list[int], list[int], list[int]]:
    """Return prompt, trace labels, and an exact-length teacher input.

    The final trace label is EOS.  As in training, the teacher input excludes
    that final label, so ``prompt + trace[:-1]`` has ``suffix_tokens`` tokens.
    """
    if suffix_tokens <= 0:
        raise ValueError("suffix_tokens must be positive")
    prompt = list(tokenizer.encode(RECEIVER_PROMPT, add_special_tokens=False))
    if not prompt:
        raise ValueError("receiver prompt encoded to no tokens")
    if len(prompt) > suffix_tokens:
        raise ValueError(
            f"receiver prompt has {len(prompt)} tokens, exceeding suffix {suffix_tokens}"
        )
    eos = tokenizer.eos_token_id
    if eos is None:
        raise ValueError("tokenizer must define eos_token_id")
    predicted_tokens = suffix_tokens - len(prompt) + 1
    body_length = predicted_tokens - 1
    body = repeated_token_ids(tokenizer, TRACE_TEXT, body_length) if body_length else []
    trace = body + [int(eos)]
    teacher = prompt + trace[:-1]
    if len(teacher) != suffix_tokens:
        raise AssertionError("teacher-forcing construction did not preserve exact length")
    return prompt, trace, teacher


def tensor_bytes(tensor: torch.Tensor) -> int:
    return tensor.numel() * tensor.element_size()


def cache_summary(cache: Sequence[CachePair]) -> dict[str, Any]:
    layers = []
    total = 0
    for index, (key, value) in enumerate(cache):
        key_bytes = tensor_bytes(key)
        value_bytes = tensor_bytes(value)
        total += key_bytes + value_bytes
        layers.append(
            {
                "layer": index,
                "key_shape": list(key.shape),
                "value_shape": list(value.shape),
                "key_dtype": str(key.dtype),
                "value_dtype": str(value.dtype),
                "bytes": key_bytes + value_bytes,
            }
        )
    return {"layers": layers, "layer_count": len(layers), "total_bytes": total}


def module_summary(module: Any) -> dict[str, Any]:
    parameters = list(module.parameters())
    buffers = list(module.buffers())
    by_dtype: dict[str, dict[str, int]] = {}
    for tensor in parameters + buffers:
        bucket = by_dtype.setdefault(str(tensor.dtype), {"elements": 0, "bytes": 0})
        bucket["elements"] += tensor.numel()
        bucket["bytes"] += tensor_bytes(tensor)
    return {
        "parameter_elements": sum(item.numel() for item in parameters),
        "parameter_bytes": sum(tensor_bytes(item) for item in parameters),
        "trainable_parameter_elements": sum(
            item.numel() for item in parameters if item.requires_grad
        ),
        "buffer_elements": sum(item.numel() for item in buffers),
        "buffer_bytes": sum(tensor_bytes(item) for item in buffers),
        "by_dtype": by_dtype,
    }


def allocate_simulated_adamw_states(module: Any) -> list[torch.Tensor]:
    """Allocate steady-state AdamW moments without constructing an optimizer.

    Phase II's FP32 master adapter gains ``exp_avg`` and ``exp_avg_sq`` after
    its first optimizer step.  Holding two zero buffers per parameter measures
    that step-2-and-later residency without permitting an optimizer update.
    """
    states = []
    for parameter in module.parameters():
        if parameter.dtype != torch.float32:
            raise ValueError("simulated AdamW states require FP32 master parameters")
        states.extend((torch.zeros_like(parameter), torch.zeros_like(parameter)))
    return states


def simulated_adamw_summary(states: Sequence[torch.Tensor]) -> dict[str, Any]:
    return {
        "kind": "simulated AdamW exp_avg and exp_avg_sq; no optimizer was constructed",
        "tensor_count": len(states),
        "elements": sum(state.numel() for state in states),
        "bytes": sum(tensor_bytes(state) for state in states),
        "dtypes": sorted({str(state.dtype) for state in states}),
    }


def ids_record(ids: list[int]) -> dict[str, Any]:
    encoded = json.dumps(ids, separators=(",", ":")).encode()
    return {"count": len(ids), "sha256": hashlib.sha256(encoded).hexdigest(), "ids": ids}


def cuda_memory(device: torch.device) -> dict[str, int]:
    free, total = torch.cuda.mem_get_info(device)
    return {
        "allocated_bytes": torch.cuda.memory_allocated(device),
        "reserved_bytes": torch.cuda.memory_reserved(device),
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
        "driver_free_bytes": free,
        "driver_total_bytes": total,
    }


def write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, default=str) + "\n")
    temporary.replace(path)


def _sync(device: torch.device) -> None:
    torch.cuda.synchronize(device)


def run_probe(args: argparse.Namespace) -> dict[str, Any]:
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("capacity probe requires an available CUDA device")
    if args.source_tokens <= 0 or args.suffix_tokens <= 0:
        raise ValueError("source and suffix token counts must be positive")

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    began = time.perf_counter()
    models = json.loads(Path(args.models).read_text())
    result: dict[str, Any] = {
        "schema": SCHEMA,
        "purpose": "engineering-only capacity check; not training or scientific evidence",
        "status": "running",
        "request": {
            "models_manifest": str(Path(args.models).resolve()),
            "source": args.source,
            "target": args.target,
            "source_tokens": args.source_tokens,
            "suffix_tokens": args.suffix_tokens,
            "device": str(device),
            "seed": args.seed,
        },
        "model_records": {args.source: models[args.source], args.target: models[args.target]},
        "native_control": "not run; this probe isolates worst-case mapped-cache capacity",
        "versions": {
            package: importlib.metadata.version(package)
            for package in ("torch", "transformers")
        },
        "timing_seconds": {},
    }

    load_started = time.perf_counter()
    source, source_tokenizer = load_model(models, args.source, device)
    target, target_tokenizer = load_model(models, args.target, device)
    _sync(device)
    result["timing_seconds"]["load_models"] = time.perf_counter() - load_started
    if source_tokenizer.get_vocab() != target_tokenizer.get_vocab():
        raise ValueError("capacity probe requires identical source/target tokenizers")

    source_ids = repeated_token_ids(source_tokenizer, SOURCE_TEXT, args.source_tokens)
    prompt_ids, trace_ids, teacher_ids = teacher_forcing_ids(
        target_tokenizer, args.suffix_tokens
    )
    result["token_ids"] = {
        "source": ids_record(source_ids),
        "receiver_prompt": ids_record(prompt_ids),
        "trace_labels_including_eos": ids_record(trace_ids),
        "teacher_input": ids_record(teacher_ids),
    }

    adapter = DenseLatentAdapter(geometry(source, target), layer_chunk_size=4).to(device)
    adapter.train()
    simulated_adamw_states = allocate_simulated_adamw_states(adapter)
    result["geometry"] = asdict(adapter.geometry)
    result["modules"] = {
        "source": module_summary(source),
        "target": module_summary(target),
        "adapter": module_summary(adapter),
    }
    result["simulated_optimizer_states"] = simulated_adamw_summary(
        simulated_adamw_states
    )
    result["device"] = {
        "name": torch.cuda.get_device_name(device),
        "capability": list(torch.cuda.get_device_capability(device)),
    }

    source_tensor = torch.tensor([source_ids], device=device, dtype=torch.long)
    teacher_tensor = torch.tensor([teacher_ids], device=device, dtype=torch.long)
    torch.cuda.reset_peak_memory_stats(device)
    result["memory_after_model_load"] = cuda_memory(device)

    prefill_started = time.perf_counter()
    source_content = prefill_content(source, source_tensor)
    _sync(device)
    result["timing_seconds"]["source_prefill"] = time.perf_counter() - prefill_started
    result["source_content_cache"] = cache_summary(source_content)
    result["memory_after_source_prefill"] = cuda_memory(device)

    adapter.zero_grad(set_to_none=True)
    forward_started = time.perf_counter()
    autocast = torch.autocast("cuda", dtype=torch.bfloat16)
    with autocast:
        mapped_content = adapter(source_content)
        injected_cache = content_to_cache(target, mapped_content)
        hidden = suffix_hidden(target, teacher_tensor, injected_cache, checkpoint_layers=True)
        loss = trace_cross_entropy(
            target,
            hidden,
            len(prompt_ids),
            trace_ids,
            reduction="sum",
        )
    _sync(device)
    result["timing_seconds"]["mapped_forward_and_loss"] = (
        time.perf_counter() - forward_started
    )
    result["mapped_content_cache"] = cache_summary(mapped_content)
    result["loss"] = float(loss.detach())
    result["memory_after_forward"] = cuda_memory(device)

    backward_started = time.perf_counter()
    loss.backward()
    _sync(device)
    result["timing_seconds"]["backward"] = time.perf_counter() - backward_started

    missing = []
    nonfinite = []
    zero = []
    for name, parameter in adapter.named_parameters():
        if parameter.grad is None:
            missing.append(name)
        elif not bool(torch.isfinite(parameter.grad).all()):
            nonfinite.append(name)
        elif not bool(torch.any(parameter.grad != 0)):
            zero.append(name)
    preclip_norm = torch.nn.utils.clip_grad_norm_(adapter.parameters(), max_norm=1.0)
    result["gradients"] = {
        "missing": missing,
        "nonfinite": nonfinite,
        "zero": zero,
        "preclip_global_norm": float(preclip_norm),
        "clip_max_norm": 1.0,
    }
    result["memory_after_backward"] = cuda_memory(device)
    if missing or nonfinite or zero or not bool(torch.isfinite(preclip_norm)):
        raise RuntimeError(f"invalid adapter gradients: {result['gradients']}")
    if any(parameter.grad is not None for parameter in source.parameters()):
        raise RuntimeError("frozen source unexpectedly accumulated gradients")
    if any(parameter.grad is not None for parameter in target.parameters()):
        raise RuntimeError("frozen target unexpectedly accumulated gradients")

    result["timing_seconds"]["total"] = time.perf_counter() - began
    result["status"] = "passed"
    return result


def parser() -> argparse.ArgumentParser:
    value = argparse.ArgumentParser(description=__doc__)
    value.add_argument("--models", required=True, help="Pinned local model manifest")
    value.add_argument("--output", required=True, help="JSON result path")
    value.add_argument("--source", default="Qwen/Qwen3-8B")
    value.add_argument("--target", default="Qwen/Qwen3-14B")
    value.add_argument("--source-tokens", type=int, default=1024)
    value.add_argument(
        "--suffix-tokens",
        type=int,
        default=3200,
        help="Exact receiver teacher-input length (aware prompt plus up to 2048 trace tokens)",
    )
    value.add_argument("--device", default="cuda:0")
    value.add_argument("--seed", type=int, default=20261008)
    return value


def main(argv: Sequence[str] | None = None) -> int:
    args = parser().parse_args(argv)
    output = Path(args.output)
    try:
        result = run_probe(args)
    except torch.cuda.OutOfMemoryError as exc:
        device = torch.device(args.device)
        result = {
            "schema": SCHEMA,
            "purpose": "engineering-only capacity check; not training or scientific evidence",
            "status": "oom",
            "request": {
                "models_manifest": str(Path(args.models).resolve()),
                "source": args.source,
                "target": args.target,
                "source_tokens": args.source_tokens,
                "suffix_tokens": args.suffix_tokens,
                "device": str(device),
                "seed": args.seed,
            },
            "error": {"type": type(exc).__name__, "message": str(exc)},
        }
        if device.type == "cuda" and torch.cuda.is_available():
            result["memory_at_oom"] = cuda_memory(device)
        write_json(output, result)
        print(json.dumps(result, sort_keys=True))
        return 2
    write_json(output, result)
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":  # pragma: no cover - exercised by remote GPU launch.
    raise SystemExit(main())
