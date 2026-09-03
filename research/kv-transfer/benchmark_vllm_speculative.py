#!/usr/bin/env python3
"""Measure warmed batch-one vLLM generation with an optional draft model."""

from __future__ import annotations

import argparse
import dataclasses
import json
import statistics
import time
from pathlib import Path
from typing import Any

DEFAULT_PROMPT = "Explain why the sky appears blue in three concise points."
CACHE_METRIC_TERMS = ("cache", "connector", "hit", "miss", "kv_")


def json_object(value: str) -> dict[str, Any]:
    """Parse a command-line JSON object without importing vLLM."""
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError as error:
        raise argparse.ArgumentTypeError(f"invalid JSON: {error.msg}") from error
    if not isinstance(parsed, dict):
        raise argparse.ArgumentTypeError("expected a JSON object")
    return parsed


def summarize(samples_ms: list[float]) -> dict[str, Any]:
    ordered = sorted(samples_ms)
    index = max(0, min(len(ordered) - 1, int(len(ordered) * 0.95 + 0.999999) - 1))
    return {
        "samples_ms": samples_ms,
        "median_ms": statistics.median(samples_ms),
        "mean_ms": statistics.fmean(samples_ms),
        "p95_ms": ordered[index],
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--tokenizer")
    parser.add_argument(
        "--spec-method",
        default="draft_model",
        help="vLLM speculative method, for example draft_model or dflash",
    )
    parser.add_argument("--spec-model")
    parser.add_argument("--spec-tokens", type=int, default=0)
    parser.add_argument(
        "--prompt-lookup-max",
        type=int,
        default=5,
        help="Maximum matching n-gram length when --spec-method=ngram.",
    )
    parser.add_argument(
        "--spec-tensor-parallel-size",
        type=int,
        help="Shard the draft model with this TP size via vLLM speculative_config.",
    )
    parser.add_argument("--prompt")
    parser.add_argument("--prompts-file", type=Path)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument(
        "--ignore-eos",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Force exactly max-new-tokens for fixed-length latency comparisons.",
    )
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--tensor-parallel-size", type=int, default=2)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    parser.add_argument(
        "--enforce-eager",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Disable torch.compile and CUDA graphs in memory-constrained runs.",
    )
    parser.add_argument(
        "--enable-prefix-caching",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument(
        "--enable-lmcache",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Use LMCacheConnectorV1 in kv_both mode (warmups populate the cache).",
    )
    parser.add_argument(
        "--lmcache-extra-config",
        type=json_object,
        default=None,
        metavar="JSON_OBJECT",
        help="kv_connector_extra_config passed to LMCacheConnectorV1.",
    )
    parser.add_argument("--output", type=Path, required=True)
    return parser


def validate_args(args: argparse.Namespace) -> None:
    if args.max_new_tokens <= 0 or args.warmups < 1 or args.repetitions < 1:
        raise ValueError("token count and repetitions must be positive; warmups >= 1")
    if args.spec_method == "ngram":
        if args.spec_model or args.spec_tokens <= 0:
            raise ValueError("ngram speculation requires positive spec-tokens and no spec-model")
        if args.prompt_lookup_max <= 0:
            raise ValueError("prompt-lookup-max must be positive")
    elif bool(args.spec_model) != (args.spec_tokens > 0):
        raise ValueError("spec-model and a positive spec-tokens value must be supplied together")
    if not args.spec_method:
        raise ValueError("spec-method must be non-empty")
    if args.spec_tensor_parallel_size is not None:
        if not args.spec_model:
            raise ValueError("spec-tensor-parallel-size requires spec-model")
        if args.spec_tensor_parallel_size <= 0:
            raise ValueError("spec-tensor-parallel-size must be positive")
    if args.lmcache_extra_config is not None and not args.enable_lmcache:
        raise ValueError("lmcache-extra-config requires --enable-lmcache")


def build_kv_transfer_config(
    args: argparse.Namespace, config_class: type[Any]
) -> Any | None:
    """Build vLLM's config separately so the contract is CPU-testable."""
    if not args.enable_lmcache:
        return None
    return config_class(
        kv_connector="LMCacheConnectorV1",
        kv_role="kv_both",
        kv_connector_extra_config=args.lmcache_extra_config or {},
    )


def _metric_items(value: Any) -> dict[str, Any]:
    if value is None:
        return {}
    if isinstance(value, dict):
        return value
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {field.name: getattr(value, field.name) for field in dataclasses.fields(value)}
    try:
        return vars(value)
    except TypeError:
        return {}


def available_cache_metrics(value: Any) -> dict[str, Any]:
    """Return JSON-safe cache-related metrics exposed by a vLLM object."""
    found: dict[str, Any] = {}
    for key, metric in _metric_items(value).items():
        normalized = key.lower()
        if any(term in normalized for term in CACHE_METRIC_TERMS):
            if isinstance(metric, (str, int, float, bool)) or metric is None:
                found[key] = metric
            elif isinstance(metric, dict):
                found[key] = {
                    str(child_key): child_value
                    for child_key, child_value in metric.items()
                    if isinstance(child_value, (str, int, float, bool))
                    or child_value is None
                }
            else:
                nested = available_cache_metrics(metric)
                found[key] = nested or repr(metric)
    return found


def engine_cache_metrics(llm: Any) -> dict[str, Any]:
    """Best-effort snapshot across public and legacy vLLM engine metric surfaces."""
    snapshots: dict[str, Any] = {}
    for label, source in (("llm", llm), ("llm_engine", getattr(llm, "llm_engine", None))):
        if source is None:
            continue
        metrics = getattr(source, "metrics", None)
        getter = getattr(source, "get_metrics", None)
        if callable(getter):
            try:
                metrics = getter()
            except (AttributeError, RuntimeError, TypeError):
                pass
        available = available_cache_metrics(metrics)
        if available:
            snapshots[label] = available
    return snapshots


def load_prompts(args: argparse.Namespace) -> list[str]:
    prompts = [args.prompt] if args.prompt else []
    if args.prompts_file is not None:
        prompts.extend(line for line in args.prompts_file.read_text().splitlines() if line.strip())
    return prompts or [DEFAULT_PROMPT]


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    validate_args(args)

    import torch
    import vllm
    from vllm import LLM, SamplingParams

    kwargs: dict[str, Any] = {
        "model": args.model,
        "tokenizer": args.tokenizer or args.model,
        "tensor_parallel_size": args.tensor_parallel_size,
        "dtype": "bfloat16",
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "max_model_len": args.max_model_len,
        "trust_remote_code": False,
        "seed": 20260830,
        "enable_prefix_caching": args.enable_prefix_caching,
        "disable_log_stats": False,
        "enforce_eager": args.enforce_eager,
    }
    kv_transfer_config = None
    if args.enable_lmcache:
        from vllm.config import KVTransferConfig

        kv_transfer_config = build_kv_transfer_config(args, KVTransferConfig)
        kwargs["kv_transfer_config"] = kv_transfer_config
    if args.spec_method == "ngram":
        kwargs["speculative_config"] = {
            "method": "ngram",
            "num_speculative_tokens": args.spec_tokens,
            "prompt_lookup_max": args.prompt_lookup_max,
        }
    elif args.spec_model:
        if args.spec_tensor_parallel_size is None:
            kwargs.update(
                {
                    "spec_method": args.spec_method,
                    "spec_model": args.spec_model,
                    "spec_tokens": args.spec_tokens,
                }
            )
        else:
            kwargs["speculative_config"] = {
                "method": args.spec_method,
                "model": args.spec_model,
                "num_speculative_tokens": args.spec_tokens,
                "draft_tensor_parallel_size": args.spec_tensor_parallel_size,
            }
    llm = LLM(**kwargs)
    sampling = SamplingParams(
        temperature=0.0,
        max_tokens=args.max_new_tokens,
        ignore_eos=args.ignore_eos,
    )
    prompts = load_prompts(args)

    def invoke(prompt: str) -> tuple[float, float | None, list[int], str, dict[str, Any]]:
        started = time.perf_counter()
        outputs = llm.generate([prompt], sampling, use_tqdm=False)
        elapsed = (time.perf_counter() - started) * 1000.0
        metrics = outputs[0].metrics
        ttft_ms = None
        if metrics is not None and metrics.first_token_ts > 0 and metrics.scheduled_ts > 0:
            ttft_ms = (metrics.first_token_ts - metrics.scheduled_ts) * 1000.0
        candidate = outputs[0].outputs[0]
        return (
            elapsed,
            ttft_ms,
            list(candidate.token_ids),
            candidate.text,
            available_cache_metrics(metrics),
        )

    samples: list[float] = []
    ttft_samples: list[float] = []
    prompt_results: list[dict[str, Any]] = []
    for prompt_index, prompt in enumerate(prompts):
        for _ in range(args.warmups):
            invoke(prompt)
        prompt_samples: list[float] = []
        prompt_ttft: list[float] = []
        runs: list[list[int]] = []
        request_cache_metrics: list[dict[str, Any]] = []
        text = ""
        for _ in range(args.repetitions):
            elapsed, ttft_ms, token_ids, text, cache_metrics = invoke(prompt)
            samples.append(elapsed)
            prompt_samples.append(elapsed)
            if ttft_ms is not None:
                ttft_samples.append(ttft_ms)
                prompt_ttft.append(ttft_ms)
            runs.append(token_ids)
            request_cache_metrics.append(cache_metrics)
        prompt_results.append(
            {
                "prompt_index": prompt_index,
                "prompt": prompt,
                "deterministic_within_case": all(run == runs[0] for run in runs),
                "token_ids": runs[0],
                "token_id_runs": runs,
                "output_text": text,
                "request_cache_metrics": request_cache_metrics,
                "ttft": summarize(prompt_ttft) if prompt_ttft else None,
                **summarize(prompt_samples),
            }
        )

    payload = {
        "schema_version": 1,
        "vllm_version": vllm.__version__,
        "torch_version": torch.__version__,
        "model": args.model,
        "spec_model": args.spec_model,
        "spec_method": args.spec_method if args.spec_model else None,
        "spec_tokens": args.spec_tokens,
        "prompt_lookup_max": (
            args.prompt_lookup_max if args.spec_method == "ngram" else None
        ),
        "spec_tensor_parallel_size": args.spec_tensor_parallel_size,
        "tensor_parallel_size": args.tensor_parallel_size,
        "enforce_eager": args.enforce_eager,
        "enable_prefix_caching": args.enable_prefix_caching,
        "kv_transfer_config": (
            {
                "kv_connector": "LMCacheConnectorV1",
                "kv_role": "kv_both",
                "kv_connector_extra_config": args.lmcache_extra_config or {},
            }
            if kv_transfer_config is not None
            else None
        ),
        "max_new_tokens": args.max_new_tokens,
        "ignore_eos": args.ignore_eos,
        "warmups": args.warmups,
        "repetitions": args.repetitions,
        "prompt_count": len(prompts),
        "deterministic_within_case": all(
            result["deterministic_within_case"] for result in prompt_results
        ),
        "token_ids": prompt_results[0]["token_ids"],
        "token_id_runs": prompt_results[0]["token_id_runs"],
        "output_text": prompt_results[0]["output_text"],
        "prompt_results": prompt_results,
        "engine_cache_metrics": engine_cache_metrics(llm),
        "ttft": summarize(ttft_samples) if ttft_samples else None,
        **summarize(samples),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n")
    temporary.replace(args.output)
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
