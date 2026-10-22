#!/usr/bin/env python3
"""Default-off H200 probe for exact source-prefill first-write cache adoption.

This file is intentionally standalone. It does not patch Transformers or KVT.
Pass ``--enable-candidate`` to compare Transformers 4.57.3 ``DynamicCache``
against a minimal dynamic layer that adopts a contiguous first K/V write and
delegates every later update to the upstream implementation.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import statistics
import time
from pathlib import Path
from typing import Any, Callable


MAPPER = "/opt/kvt-artifacts/G2n8sup1k.safetensors"
EXPECTED_DIGEST = "b77057a5a59c88db85b6858d0fd77fdea9fcf667b292248e63742399beaa215a"
DEFAULT_OUTPUT = "/opt/opt10-source-first-write.json"
REQUIRED_TRANSFORMERS = "4.57.3"


def summary(samples: list[float]) -> dict[str, Any]:
    ordered = sorted(samples)
    return {
        "samples_ms": samples,
        "min_ms": min(samples),
        "p50_ms": statistics.median(samples),
        "p95_ms": ordered[min(len(ordered) - 1, int(0.95 * len(ordered)))],
        "mean_ms": statistics.fmean(samples),
    }


def legacy(cache: Any) -> tuple[tuple[Any, Any], ...]:
    if hasattr(cache, "to_legacy_cache"):
        return tuple(cache.to_legacy_cache())
    return tuple(cache)


def exact_tensors(reference: Any, candidate: Any) -> dict[str, Any]:
    ref = legacy(reference)
    cand = legacy(candidate)
    if len(ref) != len(cand):
        return {"bitwise_equal": False, "layers": [len(ref), len(cand)], "reason": "layer_count"}
    mismatches: list[dict[str, Any]] = []
    for layer, ((rk, rv), (ck, cv)) in enumerate(zip(ref, cand, strict=True)):
        for kind, a, b in (("key", rk, ck), ("value", rv, cv)):
            if tuple(a.shape) != tuple(b.shape) or a.dtype != b.dtype or a.device != b.device:
                mismatches.append({
                    "layer": layer, "kind": kind, "reference_shape": list(a.shape),
                    "candidate_shape": list(b.shape), "reference_dtype": str(a.dtype),
                    "candidate_dtype": str(b.dtype), "reference_device": str(a.device),
                    "candidate_device": str(b.device),
                })
            elif not bool(a.equal(b)):
                diff = (a.float() - b.float()).abs()
                mismatches.append({
                    "layer": layer, "kind": kind, "max_abs_error": float(diff.max().item()),
                    "mean_abs_error": float(diff.mean().item()),
                })
    return {"bitwise_equal": not mismatches, "layers": len(ref), "mismatches": mismatches[:8]}


def timed_cuda(torch: Any, fn: Callable[[], Any], warmups: int, repetitions: int) -> tuple[dict[str, Any], Any]:
    for _ in range(warmups):
        value = fn()
        del value
    torch.cuda.synchronize()
    cuda_samples: list[float] = []
    wall_samples: list[float] = []
    kept = None
    for repetition in range(repetitions):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()
        wall_start = time.perf_counter()
        start.record()
        value = fn()
        end.record()
        end.synchronize()
        wall_samples.append((time.perf_counter() - wall_start) * 1000.0)
        cuda_samples.append(float(start.elapsed_time(end)))
        if repetition == 0:
            kept = value
        else:
            del value
    return {"cuda": summary(cuda_samples), "wall": summary(wall_samples)}, kept


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--enable-candidate", action="store_true", help="explicit opt-in; candidate is default-off")
    parser.add_argument("--mapper", default=MAPPER)
    parser.add_argument("--expected-digest", default=EXPECTED_DIGEST)
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    parser.add_argument("--lengths", type=int, nargs="+", default=[32, 13350])
    parser.add_argument("--greedy-tokens", type=int, default=32)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--short-repetitions", type=int, default=10)
    parser.add_argument("--long-repetitions", type=int, default=3)
    parser.add_argument("--seed", type=int, default=20261022)
    parser.add_argument("--allow-non-h200", action="store_true")
    parser.add_argument("--local-files-only", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.enable_candidate:
        print(json.dumps({
            "candidate_enabled": False, "default_off": True, "status": "NOT_RUN",
            "instruction": "pass --enable-candidate on the isolated H200 runner",
        }, indent=2, sort_keys=True))
        return

    import torch
    import transformers
    from transformers import DynamicCache
    from transformers.cache_utils import DynamicLayer

    if transformers.__version__ != REQUIRED_TRANSFORMERS:
        raise RuntimeError(f"requires transformers {REQUIRED_TRANSFORMERS}, got {transformers.__version__}")
    if not torch.cuda.is_available():
        raise RuntimeError("this probe requires CUDA")
    device = torch.device("cuda:0")
    capability = torch.cuda.get_device_capability(device)
    device_name = torch.cuda.get_device_name(device)
    if not args.allow_non_h200 and (capability != (9, 0) or "H200" not in device_name):
        raise RuntimeError(f"frozen acceptance device is NVIDIA H200 sm90, got {device_name} sm{capability}")

    class FirstWriteAdoptingDynamicLayer(DynamicLayer):
        """Adopt only a supported first write; retain upstream behavior afterward."""

        def __init__(self) -> None:
            super().__init__()
            self.adopted_key_ptr: int | None = None
            self.adopted_value_ptr: int | None = None
            self.adoption_count = 0

        def update(self, key_states: Any, value_states: Any, cache_kwargs: Any = None) -> tuple[Any, Any]:
            if not self.is_initialized:
                if not isinstance(key_states, torch.Tensor) or not isinstance(value_states, torch.Tensor):
                    raise TypeError("first-write adoption supports only torch.Tensor K/V")
                if key_states.ndim != 4 or value_states.ndim != 4 or key_states.shape != value_states.shape:
                    raise ValueError("first-write adoption requires same-shape rank-4 K/V")
                if key_states.dtype != value_states.dtype or key_states.device != value_states.device:
                    raise ValueError("first-write adoption requires matching K/V dtype and device")
                if key_states.shape[-2] < 1:
                    raise ValueError("first-write adoption refuses an empty update")
                if key_states.stride(-1) != 1 or value_states.stride(-1) != 1:
                    raise ValueError("first-write adoption requires unit-stride head dimensions")
                self.dtype, self.device = key_states.dtype, key_states.device
                self.keys, self.values = key_states, value_states
                self.is_initialized = True
                self.adopted_key_ptr = key_states.data_ptr()
                self.adopted_value_ptr = value_states.data_ptr()
                self.adoption_count = 1
                return self.keys, self.values
            return super().update(key_states, value_states, cache_kwargs)

    def candidate_cache(config: Any) -> Any:
        cache = DynamicCache(config=config)
        if not cache.layers or any(type(layer) is not DynamicLayer for layer in cache.layers):
            raise ValueError("candidate supports only configs composed entirely of plain DynamicLayer entries")
        cache.layers = [FirstWriteAdoptingDynamicLayer() for _ in cache.layers]
        return cache

    from kvt.arm import bridge_cache
    from kvt.decode import decode_boundary, greedy_rollout
    from kvt.mapper import load_mapper_artifact
    from kvt.modeling import QwenRotaryAdapter
    from kvt.registry import load_model

    artifact = load_mapper_artifact(args.mapper, device=device)
    digest = artifact.digest()
    if digest != args.expected_digest:
        raise ValueError(f"mapper digest {digest} != expected {args.expected_digest}")
    source = load_model("1.7B", device="cuda:0", dtype="bfloat16", local_files_only=args.local_files_only)
    target = load_model("8B", device="cuda:0", dtype="bfloat16", local_files_only=args.local_files_only)
    source.model.eval().requires_grad_(False)
    target.model.eval().requires_grad_(False)
    source_rope = QwenRotaryAdapter(source.model)
    target_rope = QwenRotaryAdapter(target.model)
    vocab = int(source.config.vocab_size)

    def source_forward(ids: Any, candidate: bool) -> Any:
        cache = candidate_cache(source.config) if candidate else DynamicCache(config=source.config)
        with torch.inference_mode():
            return source.model(input_ids=ids, past_key_values=cache, use_cache=True, logits_to_keep=1)

    def mapped(source_cache: Any) -> Any:
        return bridge_cache(
            source.model, target.model, artifact, source_cache, bridge="mapped",
            source_rope=source_rope, target_rope=target_rope,
        )

    def pipeline(ids: Any, boundary: Any, candidate: bool) -> dict[str, Any]:
        source_output = source_forward(ids, candidate)
        target_cache = mapped(source_output.past_key_values)
        boundary_output = decode_boundary(target.model, boundary, target_cache)
        tokens = greedy_rollout(
            target.model, boundary_output.logits[:, -1, :], boundary_output.past_key_values,
            tokens=args.greedy_tokens,
        )
        return {"tokens": tokens}

    result: dict[str, Any] = {
        "schema_version": 1,
        "candidate": "contiguous-first-write-dynamic-layer-adoption",
        "candidate_enabled": True,
        "default_off": True,
        "integrated": False,
        "transformers_required": REQUIRED_TRANSFORMERS,
        "mapper_path": args.mapper,
        "mapper_digest": digest,
        "environment": {
            "torch": torch.__version__, "transformers": transformers.__version__, "cuda": torch.version.cuda,
            "device": device_name, "capability": list(capability),
        },
        "lengths": {},
    }

    for length in args.lengths:
        repeats = args.short_repetitions if length <= 1024 else args.long_repetitions
        generator = torch.Generator(device="cpu").manual_seed(args.seed + length)
        ids = torch.randint(0, vocab, (1, length), generator=generator, dtype=torch.long).to(device)
        boundary = torch.randint(0, vocab, (1, 1), generator=generator, dtype=torch.long).to(device)

        baseline = source_forward(ids, False)
        candidate = source_forward(ids, True)
        candidate_layers = candidate.past_key_values.layers
        adoption = {
            "all_layers_adopted_once": all(layer.adoption_count == 1 for layer in candidate_layers),
            "all_cache_pointers_still_adopted": all(
                layer.keys.data_ptr() == layer.adopted_key_ptr and layer.values.data_ptr() == layer.adopted_value_ptr
                for layer in candidate_layers
            ),
            "layers": len(candidate_layers),
        }
        source_cache_exact = exact_tensors(baseline.past_key_values, candidate.past_key_values)
        source_logits_exact = bool(baseline.logits.equal(candidate.logits))
        source_top1 = [int(baseline.logits.argmax(-1).item()), int(candidate.logits.argmax(-1).item())]

        baseline_mapped = mapped(baseline.past_key_values)
        candidate_mapped = mapped(candidate.past_key_values)
        mapped_exact = exact_tensors(baseline_mapped, candidate_mapped)
        baseline_boundary = decode_boundary(target.model, boundary, baseline_mapped)
        candidate_boundary = decode_boundary(target.model, boundary, candidate_mapped)
        boundary_logits_exact = bool(baseline_boundary.logits.equal(candidate_boundary.logits))
        boundary_top1 = [
            int(baseline_boundary.logits[:, -1, :].argmax(-1).item()),
            int(candidate_boundary.logits[:, -1, :].argmax(-1).item()),
        ]
        boundary_cache_exact = exact_tensors(
            baseline_boundary.past_key_values, candidate_boundary.past_key_values
        )
        baseline_tokens = greedy_rollout(
            target.model, baseline_boundary.logits[:, -1, :], baseline_boundary.past_key_values,
            tokens=args.greedy_tokens,
        )
        candidate_tokens = greedy_rollout(
            target.model, candidate_boundary.logits[:, -1, :], candidate_boundary.past_key_values,
            tokens=args.greedy_tokens,
        )

        del baseline, candidate, baseline_mapped, candidate_mapped, baseline_boundary, candidate_boundary
        gc.collect()
        torch.cuda.empty_cache()
        source_baseline_timing, source_baseline_kept = timed_cuda(
            torch, lambda: source_forward(ids, False), args.warmups, repeats
        )
        del source_baseline_kept
        source_candidate_timing, source_candidate_kept = timed_cuda(
            torch, lambda: source_forward(ids, True), args.warmups, repeats
        )
        del source_candidate_kept
        e2e_baseline_timing, e2e_baseline_kept = timed_cuda(
            torch, lambda: pipeline(ids, boundary, False), args.warmups, repeats
        )
        e2e_candidate_timing, e2e_candidate_kept = timed_cuda(
            torch, lambda: pipeline(ids, boundary, True), args.warmups, repeats
        )
        if e2e_baseline_kept != e2e_candidate_kept:
            raise AssertionError("timed pipelines produced different greedy tokens")

        gates = {
            "adoption": adoption["all_layers_adopted_once"] and adoption["all_cache_pointers_still_adopted"],
            "source_cache": source_cache_exact["bitwise_equal"],
            "source_logits": source_logits_exact,
            "source_top1": source_top1[0] == source_top1[1],
            "mapped_cache": mapped_exact["bitwise_equal"],
            "target_boundary_cache": boundary_cache_exact["bitwise_equal"],
            "target_boundary_logits": boundary_logits_exact,
            "target_boundary_top1": boundary_top1[0] == boundary_top1[1],
            "greedy_tokens": baseline_tokens == candidate_tokens,
        }
        row = {
            "gates": gates,
            "all_exact_gates_passed": all(gates.values()),
            "adoption": adoption,
            "source_cache": source_cache_exact,
            "source_logits": {"bitwise_equal": source_logits_exact, "top1": source_top1},
            "mapped_cache": mapped_exact,
            "target_boundary": {
                "cache": boundary_cache_exact, "logits_bitwise_equal": boundary_logits_exact, "top1": boundary_top1,
            },
            "greedy": {"tokens": args.greedy_tokens, "bitwise_equal": baseline_tokens == candidate_tokens,
                       "baseline": baseline_tokens, "candidate": candidate_tokens},
            "timing": {
                "source_prefill": {"baseline": source_baseline_timing, "candidate": source_candidate_timing},
                "end_to_end_direct": {"baseline": e2e_baseline_timing, "candidate": e2e_candidate_timing},
            },
        }
        for timing_name in ("source_prefill", "end_to_end_direct"):
            baseline_p50 = row["timing"][timing_name]["baseline"]["wall"]["p50_ms"]
            candidate_p50 = row["timing"][timing_name]["candidate"]["wall"]["p50_ms"]
            row["timing"][timing_name]["wall_p50_speedup"] = baseline_p50 / candidate_p50
        result["lengths"][str(length)] = row
        print(json.dumps({"length": length, "gates": gates, "timing": row["timing"]}, sort_keys=True), flush=True)
        del e2e_baseline_kept, e2e_candidate_kept, ids, boundary
        gc.collect()
        torch.cuda.empty_cache()

    result["all_exact_gates_passed"] = all(row["all_exact_gates_passed"] for row in result["lengths"].values())
    if not result["all_exact_gates_passed"]:
        raise AssertionError("one or more exactness/adoption gates failed; refusing to report candidate success")
    encoded = json.dumps(result, indent=2, sort_keys=True) + "\n"
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(encoded)
    print(json.dumps({"output": str(output), "sha256": hashlib.sha256(encoded.encode()).hexdigest()}, indent=2))


if __name__ == "__main__":
    main()
