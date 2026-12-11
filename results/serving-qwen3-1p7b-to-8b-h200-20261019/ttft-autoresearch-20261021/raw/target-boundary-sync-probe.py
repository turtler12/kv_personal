#!/usr/bin/env python3
"""Standalone H200 probe for the target-boundary synchronization sequence.

Compares the current serving sequence:
    run_on_prefix; torch.cuda.synchronize; argmax.item
against:
    run_on_prefix; argmax.item

The probe loads the frozen exact Lily Qwen3 1.7B-to-8B runtime, builds one
reusable mapped prefix cache per prompt, alternates arm order on every repeated
trial, and requires bit-identical logits and identical selected tokens.
It does not patch or edit the serving runtime.
"""
from __future__ import annotations

import argparse
import json
import math
import platform
import statistics
import time
from pathlib import Path
from typing import Any

import torch

from kvt.arm import bridged_prefix_cache, run_on_prefix
from kvt.decode import model_device
from kvt.serve import ChatRequest, KVTChatRuntime, ServiceLimits

MAPPER = "/opt/kvt-artifacts/G2n8sup1k.safetensors"
MAPPER_DIGEST = "b77057a5a59c88db85b6858d0fd77fdea9fcf667b292248e63742399beaa215a"
MODEL_ID = "kvt-qwen3-1.7b-to-8b"
SHORT_TEXT = "Name one benefit of prefix caching in one sentence."
LONG_TEXT = (
    "A stable benchmark context sentence states that the verification color is amber. " * 1024
) + "\n\nWhat is the verification color? Answer with one word."


def percentile(values: list[float], q: float) -> float:
    if not values:
        raise ValueError("percentile requires at least one value")
    ordered = sorted(values)
    rank = max(0, min(len(ordered) - 1, math.ceil(q * len(ordered)) - 1))
    return float(ordered[rank])


def summary(values: list[float]) -> dict[str, float]:
    return {
        "count": len(values),
        "mean_ms": statistics.fmean(values),
        "p50_ms": statistics.median(values),
        "p95_ms": percentile(values, 0.95),
        "min_ms": min(values),
        "max_ms": max(values),
    }


def arm_savings(baseline: dict[str, float], candidate: dict[str, float]) -> dict[str, float]:
    result: dict[str, float] = {}
    for name in ("p50_ms", "p95_ms"):
        saved = baseline[name] - candidate[name]
        result[name.replace("_ms", "_saved_ms")] = saved
        result[name.replace("_ms", "_saved_percent")] = 100.0 * saved / baseline[name]
    return result


def prepare_prompt(runtime: KVTChatRuntime, text: str) -> tuple[torch.Tensor, tuple[Any, ...]]:
    request = ChatRequest(
        model=runtime.model_id,
        messages=({"role": "user", "content": text},),
        max_tokens=1,
        stream=False,
        include_usage=False,
    )
    prepared = runtime.prepare(request)
    device = model_device(runtime.source.model)
    prompt = torch.tensor([prepared.token_ids], dtype=torch.long, device=device)
    with torch.inference_mode():
        prefix = bridged_prefix_cache(
            runtime.source.model,
            runtime.target.model,
            runtime.artifact,
            prompt[:, :-1],
            bridge="mapped",
            source_rope=runtime.source_rope,
            target_rope=runtime.target_rope,
        )
    torch.cuda.synchronize(model_device(runtime.target.model))
    return prompt, prefix


def run_arm(
    runtime: KVTChatRuntime,
    prompt: torch.Tensor,
    prefix: tuple[Any, ...],
    *,
    explicit_sync: bool,
) -> tuple[float, int, torch.Tensor]:
    device = model_device(runtime.target.model)
    torch.cuda.synchronize(device)
    started = time.perf_counter_ns()
    with torch.inference_mode():
        boundary = run_on_prefix(runtime.target.model, prompt[:, -1:], prefix)
        if explicit_sync:
            torch.cuda.synchronize(device)
        token = int(torch.argmax(boundary.logits, dim=-1).item())
    elapsed_ms = (time.perf_counter_ns() - started) / 1_000_000.0
    logits = boundary.logits.detach().cpu().clone()
    return elapsed_ms, token, logits


def probe_case(
    runtime: KVTChatRuntime,
    name: str,
    text: str,
    *,
    warmups: int,
    trials: int,
) -> dict[str, Any]:
    prompt, prefix = prepare_prompt(runtime, text)
    arms = (("current_explicit_sync", True), ("candidate_item_sync", False))

    for repetition in range(warmups):
        order = arms if repetition % 2 == 0 else tuple(reversed(arms))
        for _, explicit_sync in order:
            run_arm(runtime, prompt, prefix, explicit_sync=explicit_sync)

    rows: list[dict[str, Any]] = []
    reference_logits: torch.Tensor | None = None
    reference_token: int | None = None
    all_logits_equal = True
    all_tokens_equal = True
    max_abs_logit_error = 0.0

    for repetition in range(trials):
        order = arms if repetition % 2 == 0 else tuple(reversed(arms))
        pair: dict[str, Any] = {"repetition": repetition, "order": [item[0] for item in order]}
        for arm_name, explicit_sync in order:
            elapsed_ms, token, logits = run_arm(
                runtime, prompt, prefix, explicit_sync=explicit_sync
            )
            if reference_logits is None:
                reference_logits = logits
                reference_token = token
            else:
                all_logits_equal = all_logits_equal and torch.equal(logits, reference_logits)
                all_tokens_equal = all_tokens_equal and token == reference_token
                max_abs_logit_error = max(
                    max_abs_logit_error,
                    float((logits.float() - reference_logits.float()).abs().max().item()),
                )
            pair[arm_name] = {"wall_ms": elapsed_ms, "token": token}
        pair["candidate_minus_current_ms"] = (
            pair["candidate_item_sync"]["wall_ms"]
            - pair["current_explicit_sync"]["wall_ms"]
        )
        rows.append(pair)

    if not all_logits_equal or not all_tokens_equal:
        raise RuntimeError(
            f"{name}: equality gate failed: tokens={all_tokens_equal}, "
            f"logits={all_logits_equal}, max_abs_logit_error={max_abs_logit_error}"
        )

    current_values = [row["current_explicit_sync"]["wall_ms"] for row in rows]
    candidate_values = [row["candidate_item_sync"]["wall_ms"] for row in rows]
    paired_savings = [-row["candidate_minus_current_ms"] for row in rows]
    current_summary = summary(current_values)
    candidate_summary = summary(candidate_values)
    return {
        "prompt_tokens": int(prompt.shape[1]),
        "warmups": warmups,
        "trials_per_arm": trials,
        "alternating_order": True,
        "equality": {
            "all_tokens_equal": all_tokens_equal,
            "all_logits_bitwise_equal": all_logits_equal,
            "max_abs_logit_error": max_abs_logit_error,
            "token": reference_token,
        },
        "wall": {
            "current_explicit_sync": current_summary,
            "candidate_item_sync": candidate_summary,
            "percentile_savings": arm_savings(current_summary, candidate_summary),
            "paired_savings_ms": summary(paired_savings),
        },
        "rows": rows,
    }


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--mapper", default=MAPPER)
    result.add_argument("--mapper-digest", default=MAPPER_DIGEST)
    result.add_argument("--device", default="cuda:0")
    result.add_argument("--warmups", type=int, default=5)
    result.add_argument("--trials", type=int, default=30)
    result.add_argument("--output", type=Path)
    return result


def main() -> None:
    args = parser().parse_args()
    if args.warmups < 0 or args.trials < 2:
        raise SystemExit("--warmups must be >= 0 and --trials must be >= 2")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required; run this standalone probe on the Lily H200 host")

    load_started = time.perf_counter()
    runtime = KVTChatRuntime(
        mapper_path=args.mapper,
        mapper_digest=args.mapper_digest,
        device=args.device,
        dtype="bfloat16",
        model_id=MODEL_ID,
        limits=ServiceLimits(max_context_tokens=32768, max_new_tokens=1024),
        local_files_only=True,
    )
    health = runtime.health()
    result: dict[str, Any] = {
        "probe": "target_boundary_explicit_sync_vs_item_sync",
        "sequences": {
            "current_explicit_sync": "run_on_prefix; cuda.synchronize; argmax.item",
            "candidate_item_sync": "run_on_prefix; argmax.item",
        },
        "runtime": health,
        "environment": {
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(torch.device(args.device)),
            "python": platform.python_version(),
        },
        "load_seconds": time.perf_counter() - load_started,
        "cases": {},
    }
    for name, text in (("short", SHORT_TEXT), ("long", LONG_TEXT)):
        result["cases"][name] = probe_case(
            runtime,
            name,
            text,
            warmups=args.warmups,
            trials=args.trials,
        )

    encoded = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded)
    print(encoded, end="")


if __name__ == "__main__":
    main()
