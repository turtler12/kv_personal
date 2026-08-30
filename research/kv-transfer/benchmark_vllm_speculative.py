#!/usr/bin/env python3
"""Measure warmed batch-one vLLM generation with an optional draft model."""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path
from typing import Any

DEFAULT_PROMPT = "Explain why the sky appears blue in three concise points."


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
    parser.add_argument("--spec-model")
    parser.add_argument("--spec-tokens", type=int, default=0)
    parser.add_argument("--prompt")
    parser.add_argument("--prompts-file", type=Path)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--tensor-parallel-size", type=int, default=2)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    parser.add_argument(
        "--enable-prefix-caching",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument("--output", type=Path, required=True)
    return parser


def validate_args(args: argparse.Namespace) -> None:
    if args.max_new_tokens <= 0 or args.warmups < 1 or args.repetitions < 1:
        raise ValueError("token count and repetitions must be positive; warmups >= 1")
    if bool(args.spec_model) != (args.spec_tokens > 0):
        raise ValueError("spec-model and a positive spec-tokens value must be supplied together")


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
    }
    if args.spec_model:
        kwargs.update(
            {
                "spec_method": "draft_model",
                "spec_model": args.spec_model,
                "spec_tokens": args.spec_tokens,
            }
        )
    llm = LLM(**kwargs)
    sampling = SamplingParams(temperature=0.0, max_tokens=args.max_new_tokens)
    prompts = load_prompts(args)

    def invoke(prompt: str) -> tuple[float, float | None, list[int], str]:
        started = time.perf_counter()
        outputs = llm.generate([prompt], sampling, use_tqdm=False)
        elapsed = (time.perf_counter() - started) * 1000.0
        metrics = outputs[0].metrics
        ttft_ms = None
        if metrics is not None and metrics.first_token_ts > 0 and metrics.scheduled_ts > 0:
            ttft_ms = (metrics.first_token_ts - metrics.scheduled_ts) * 1000.0
        candidate = outputs[0].outputs[0]
        return elapsed, ttft_ms, list(candidate.token_ids), candidate.text

    samples: list[float] = []
    ttft_samples: list[float] = []
    prompt_results: list[dict[str, Any]] = []
    for prompt_index, prompt in enumerate(prompts):
        for _ in range(args.warmups):
            invoke(prompt)
        prompt_samples: list[float] = []
        prompt_ttft: list[float] = []
        runs: list[list[int]] = []
        text = ""
        for _ in range(args.repetitions):
            elapsed, ttft_ms, token_ids, text = invoke(prompt)
            samples.append(elapsed)
            prompt_samples.append(elapsed)
            if ttft_ms is not None:
                ttft_samples.append(ttft_ms)
                prompt_ttft.append(ttft_ms)
            runs.append(token_ids)
        prompt_results.append(
            {
                "prompt_index": prompt_index,
                "prompt": prompt,
                "deterministic_within_case": all(run == runs[0] for run in runs),
                "token_ids": runs[0],
                "token_id_runs": runs,
                "output_text": text,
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
        "spec_tokens": args.spec_tokens,
        "tensor_parallel_size": args.tensor_parallel_size,
        "enable_prefix_caching": args.enable_prefix_caching,
        "max_new_tokens": args.max_new_tokens,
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
