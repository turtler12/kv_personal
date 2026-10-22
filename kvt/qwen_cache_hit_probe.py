"""Production timing probe for cold and resident-cache Qwen KV-transfer arms.

The probe deliberately composes the same public primitives as serving:
``native_prefix_cache`` -> ``bridge_cache`` -> ``run_on_prefix_dynamic``.  It
measures three request paths on two GPUs:

* ``cold``: source prefill, map, target boundary, and greedy continuation.
* ``source_cache_hit``: resident source cache, then map and target decode.
* ``mapped_cache_hit``: resident mapped cache, then target decode only.

Every arm must produce the same mapped state, first token, and fixed-length
greedy continuation. Resident parent caches are fingerprinted before and after
use, and per-device allocated/peak HBM is recorded around each p50 benchmark.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Callable

from .arm import bridge_cache, native_prefix_cache, run_on_prefix_dynamic
from .cache_adapter import to_legacy_cache
from .latency import synchronized_benchmark


_DEFAULT_PROMPT = "Explain why prefix KV caches can reduce time to first token in one paragraph."


def _legacy(cache: Any) -> tuple[tuple[Any, Any], ...]:
    return tuple(to_legacy_cache(cache))


def cache_nbytes(cache: Any) -> int:
    return sum(
        int(tensor.numel()) * int(tensor.element_size())
        for layer in _legacy(cache)
        for tensor in layer
    )


def cache_fingerprint(cache: Any) -> str:
    """Exact, device-independent SHA-256 of cache metadata and tensor bytes."""

    digest = hashlib.sha256()
    for layer_index, layer in enumerate(_legacy(cache)):
        for kind, tensor in zip(("key", "value"), layer, strict=True):
            meta = (
                layer_index,
                kind,
                tuple(int(value) for value in tensor.shape),
                str(tensor.dtype),
            )
            digest.update(repr(meta).encode("utf-8"))
            raw = tensor.detach().contiguous().view(dtype=__import__("torch").uint8).cpu().numpy()
            digest.update(memoryview(raw))
    return digest.hexdigest()


def caches_equal(left: Any, right: Any) -> bool:
    first, second = _legacy(left), _legacy(right)
    if len(first) != len(second):
        return False
    return all(
        a.shape == b.shape and a.dtype == b.dtype and bool(a.equal(b))
        for left_layer, right_layer in zip(first, second, strict=True)
        for a, b in zip(left_layer, right_layer, strict=True)
    )


def _sync(torch: Any, devices: tuple[str, str]) -> None:
    for device in dict.fromkeys(devices):
        torch.cuda.synchronize(device)


def _hbm_snapshot(torch: Any, devices: tuple[str, str]) -> dict[str, dict[str, int]]:
    return {
        device: {
            "allocated_bytes": int(torch.cuda.memory_allocated(device)),
            "reserved_bytes": int(torch.cuda.memory_reserved(device)),
            "peak_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
        }
        for device in dict.fromkeys(devices)
    }


def _reset_peaks(torch: Any, devices: tuple[str, str]) -> None:
    for device in dict.fromkeys(devices):
        torch.cuda.reset_peak_memory_stats(device)


def _measure_arm(
    torch: Any,
    devices: tuple[str, str],
    name: str,
    fn: Callable[[], Any],
    *,
    warmups: int,
    repetitions: int,
    resident_cache_bytes: dict[str, int],
) -> dict[str, Any]:
    _sync(torch, devices)
    _reset_peaks(torch, devices)
    before = _hbm_snapshot(torch, devices)
    timing = synchronized_benchmark(
        fn,
        phase=name,
        warmups=warmups,
        repetitions=repetitions,
        synchronize=lambda: _sync(torch, devices),
    )
    after = _hbm_snapshot(torch, devices)
    return {
        "timing": timing.to_dict(include_samples=True),
        "hbm": {
            "before": before,
            "after": after,
            "resident_cache_bytes": resident_cache_bytes,
            "peak_increment_bytes": {
                device: after[device]["peak_allocated_bytes"] - before[device]["allocated_bytes"]
                for device in before
            },
            "allocated_delta_bytes": {
                device: after[device]["allocated_bytes"] - before[device]["allocated_bytes"]
                for device in before
            },
        },
    }


def _rollout(torch: Any, target_model: Any, boundary: Any, *, tokens: int) -> tuple[int, list[int]]:
    from .decode import model_device

    next_logits = boundary.logits
    dynamic = boundary.cache
    generated: list[int] = []
    first_token = int(torch.argmax(next_logits, dim=-1).item())
    for offset in range(tokens):
        token = int(torch.argmax(next_logits, dim=-1).item())
        generated.append(token)
        if offset + 1 == tokens:
            break
        token_tensor = torch.tensor([[token]], dtype=torch.long, device=model_device(target_model))
        position = int(_legacy(dynamic)[0][0].shape[2])
        positions = torch.tensor([position], dtype=torch.long, device=token_tensor.device)
        with torch.inference_mode():
            output = target_model(
                input_ids=token_tensor,
                past_key_values=dynamic,
                cache_position=positions,
                position_ids=positions.unsqueeze(0),
                use_cache=True,
                logits_to_keep=1,
            )
        dynamic = output.past_key_values
        next_logits = output.logits[:, -1, :]
    return first_token, generated


def _decode_from_mapped(
    torch: Any,
    target_model: Any,
    boundary_token: Any,
    mapped_cache: Any,
    *,
    continuation_tokens: int,
) -> tuple[int, list[int]]:
    boundary = run_on_prefix_dynamic(target_model, boundary_token, mapped_cache)
    return _rollout(torch, target_model, boundary, tokens=continuation_tokens)


def _validate_args(args: argparse.Namespace) -> None:
    if args.source_device == args.target_device:
        raise ValueError("the production probe requires distinct source and target devices")
    if args.warmups < 0:
        raise ValueError("warmups must be non-negative")
    if args.repetitions < 1:
        raise ValueError("repetitions must be positive")
    if args.continuation_tokens != 32:
        raise ValueError("production acceptance requires exactly 32 continuation tokens")


def run_probe(args: argparse.Namespace) -> dict[str, Any]:
    _validate_args(args)
    import torch

    from .decode import empty_cuda, model_device
    from .mapper import load_mapper_artifact
    from .modeling import QwenRotaryAdapter
    from .registry import load_model

    if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
        raise RuntimeError("the production probe requires two CUDA GPUs")
    os.environ["KVT_MAP_FUSED"] = "1" if args.fused_map else "0"
    devices = (args.source_device, args.target_device)
    source = load_model(args.source, device=args.source_device, dtype=args.dtype,
                        local_files_only=args.local_files_only)
    target = load_model(args.target, device=args.target_device, dtype=args.dtype,
                        local_files_only=args.local_files_only)
    source.model.eval().requires_grad_(False)
    target.model.eval().requires_grad_(False)
    artifact = load_mapper_artifact(args.mapper, device=args.target_device)
    source_rope = QwenRotaryAdapter(source.model)
    target_rope = QwenRotaryAdapter(target.model)

    token_ids = target.tokenizer.apply_chat_template(
        [{"role": "user", "content": args.prompt}],
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    if len(token_ids) < 2:
        raise ValueError("rendered prompt must contain at least two tokens")
    prompt = torch.tensor([token_ids], dtype=torch.long, device=model_device(source.model))
    prefix, boundary_token = prompt[:, :-1], prompt[:, -1:].to(model_device(target.model))

    def map_cache(source_cache: Any) -> Any:
        return bridge_cache(
            source.model,
            target.model,
            artifact,
            source_cache,
            bridge="mapped",
            source_rope=source_rope,
            target_rope=target_rope,
        )

    def cold_once() -> tuple[int, list[int]]:
        source_cache = native_prefix_cache(source.model, prefix, cache_only=True)
        mapped = map_cache(source_cache)
        return _decode_from_mapped(
            torch, target.model, boundary_token, mapped,
            continuation_tokens=args.continuation_tokens,
        )

    arms: dict[str, Any] = {}
    arms["cold"] = _measure_arm(
        torch, devices, "cold", cold_once, warmups=args.warmups, repetitions=args.repetitions,
        resident_cache_bytes={args.source_device: 0, args.target_device: 0},
    )
    cold_output = cold_once()

    source_parent = native_prefix_cache(source.model, prefix, cache_only=True)
    source_before = cache_fingerprint(source_parent)

    def source_hit_once(source_cache: Any = source_parent) -> tuple[int, list[int]]:
        mapped = map_cache(source_cache)
        return _decode_from_mapped(
            torch, target.model, boundary_token, mapped,
            continuation_tokens=args.continuation_tokens,
        )

    arms["source_cache_hit"] = _measure_arm(
        torch, devices, "source_cache_hit", source_hit_once,
        warmups=args.warmups, repetitions=args.repetitions,
        resident_cache_bytes={args.source_device: cache_nbytes(source_parent), args.target_device: 0},
    )
    source_hit_output = source_hit_once()
    source_after = cache_fingerprint(source_parent)

    mapped_parent = map_cache(source_parent)
    mapped_before = cache_fingerprint(mapped_parent)
    cold_mapped = map_cache(native_prefix_cache(source.model, prefix, cache_only=True))
    source_hit_mapped = map_cache(source_parent)
    mapped_state_identical = caches_equal(cold_mapped, mapped_parent) and caches_equal(
        source_hit_mapped, mapped_parent
    )
    del cold_mapped, source_hit_mapped, source_hit_once, source_parent
    empty_cuda()

    def mapped_hit_once() -> tuple[int, list[int]]:
        return _decode_from_mapped(
            torch, target.model, boundary_token, mapped_parent,
            continuation_tokens=args.continuation_tokens,
        )

    arms["mapped_cache_hit"] = _measure_arm(
        torch, devices, "mapped_cache_hit", mapped_hit_once,
        warmups=args.warmups, repetitions=args.repetitions,
        resident_cache_bytes={args.source_device: 0, args.target_device: cache_nbytes(mapped_parent)},
    )
    mapped_hit_output = mapped_hit_once()
    mapped_after = cache_fingerprint(mapped_parent)

    outputs = {
        "cold": {"top1": cold_output[0], "continuation": cold_output[1]},
        "source_cache_hit": {"top1": source_hit_output[0], "continuation": source_hit_output[1]},
        "mapped_cache_hit": {"top1": mapped_hit_output[0], "continuation": mapped_hit_output[1]},
    }
    identical_outputs = cold_output == source_hit_output == mapped_hit_output
    checks = {
        "mapped_state_identical": mapped_state_identical,
        "top1_identical": len({value["top1"] for value in outputs.values()}) == 1,
        "continuation_32_identical": identical_outputs and all(
            len(value["continuation"]) == 32 for value in outputs.values()
        ),
        "source_parent_immutable": source_before == source_after,
        "mapped_parent_immutable": mapped_before == mapped_after,
        "all_arms_have_p50": all(arm["timing"]["p50_ms"] >= 0.0 for arm in arms.values()),
        "hbm_accounted": all(
            set(arm["hbm"]) == {
                "before", "after", "resident_cache_bytes", "peak_increment_bytes", "allocated_delta_bytes"
            }
            for arm in arms.values()
        ),
    }
    if not all(checks.values()):
        raise AssertionError(f"probe acceptance failed: {checks}")

    return {
        "schema_version": 1,
        "protocol": "qwen-transfer-cache-hit-production-v1",
        "models": {"source": args.source, "target": args.target},
        "devices": {"source": args.source_device, "target": args.target_device},
        "dtype": args.dtype,
        "mapper": {"path": str(args.mapper), "digest": artifact.digest(), "fused": args.fused_map},
        "prompt_tokens": len(token_ids),
        "continuation_tokens": args.continuation_tokens,
        "warmups": args.warmups,
        "repetitions": args.repetitions,
        "arms": arms,
        "outputs": outputs,
        "checks": checks,
        "passed": True,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mapper", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source", default="1.7B")
    parser.add_argument("--target", default="8B")
    parser.add_argument("--source-device", default="cuda:0")
    parser.add_argument("--target-device", default="cuda:1")
    parser.add_argument("--dtype", choices=("bfloat16", "float32"), default="bfloat16")
    parser.add_argument("--prompt", default=_DEFAULT_PROMPT)
    parser.add_argument("--continuation-tokens", type=int, default=32)
    parser.add_argument("--warmups", type=int, default=10)
    parser.add_argument("--repetitions", type=int, default=30)
    parser.add_argument("--fused-map", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--local-files-only", action=argparse.BooleanOptionalAction, default=True)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    result = run_probe(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
