#!/usr/bin/env python3
"""Benchmark greedy Transformers DFlash over several verification block sizes.

The target, draft, and tokenizer are loaded once.  ``target.generate`` is the
native baseline used for exact-token and paired-latency comparisons.  DFlash
block size 1 remains a useful algorithmic-control path, but is not labelled as
native generation.  Heavy dependencies are imported only inside ``run`` so
argument and result helpers remain CPU-testable.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import math
import os
import platform
import statistics
import time
from pathlib import Path
from typing import Any, Sequence


DEFAULT_PROMPT = "Explain why the sky appears blue in three concise points."


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return parsed


def parse_block_sizes(values: Sequence[int]) -> list[int]:
    """Return de-duplicated block sizes and require the native baseline."""
    block_sizes = list(dict.fromkeys(values))
    if not block_sizes or any(value <= 0 for value in block_sizes):
        raise ValueError("block sizes must be positive")
    if 1 not in block_sizes:
        raise ValueError("block sizes must include 1 as the native baseline")
    return block_sizes


def summarize(samples: Sequence[float]) -> dict[str, Any]:
    if not samples:
        return {"samples": [], "median": None, "mean": None, "p95": None}
    ordered = sorted(samples)
    p95_index = max(0, min(len(ordered) - 1, int(len(ordered) * 0.95 + 0.999999) - 1))
    return {
        "samples": list(samples),
        "median": statistics.median(samples),
        "mean": statistics.fmean(samples),
        "p95": ordered[p95_index],
    }


def acceptance_summary(lengths: Sequence[int]) -> dict[str, Any]:
    if not lengths:
        return {"lengths": [], "count": 0, "mean": None, "histogram": {}}
    histogram = {str(length): lengths.count(length) for length in sorted(set(lengths))}
    return {
        "lengths": list(lengths),
        "count": len(lengths),
        "mean": statistics.fmean(lengths),
        "histogram": histogram,
    }


def geometric_mean(values: Sequence[float]) -> float | None:
    if not values:
        return None
    if any(value <= 0 for value in values):
        raise ValueError("geometric mean requires positive values")
    return math.exp(statistics.fmean(math.log(value) for value in values))


def load_prompts(prompt_values: Sequence[str], prompts_file: Path | None) -> list[str]:
    prompts = [value for value in prompt_values if value.strip()]
    if prompts_file is not None:
        prompts.extend(
            line.strip()
            for line in prompts_file.read_text().splitlines()
            if line.strip()
        )
    return prompts or [DEFAULT_PROMPT]


def compare_token_ids(
    candidate: Sequence[int], baseline: Sequence[int]
) -> dict[str, Any]:
    common = 0
    for candidate_id, baseline_id in zip(candidate, baseline):
        if candidate_id != baseline_id:
            break
        common += 1
    return {
        "exact_match": list(candidate) == list(baseline),
        "common_prefix_tokens": common,
        "candidate_tokens": len(candidate),
        "baseline_tokens": len(baseline),
    }


def resolved_revision(model: Any) -> str | None:
    config = getattr(model, "config", None)
    return getattr(config, "_commit_hash", None) if config is not None else None


def model_metadata(
    model: Any, requested_id: str, requested_revision: str | None
) -> dict[str, Any]:
    parameters = list(model.parameters())
    return {
        "requested_id": requested_id,
        "requested_revision": requested_revision,
        "resolved_revision": resolved_revision(model),
        "architecture": type(model).__name__,
        "parameter_count": sum(parameter.numel() for parameter in parameters),
        "dtype": str(parameters[0].dtype) if parameters else None,
        "device": str(parameters[0].device) if parameters else None,
    }


def hardware_metadata(torch: Any, device: Any) -> dict[str, Any]:
    index = device.index if device.index is not None else torch.cuda.current_device()
    properties = torch.cuda.get_device_properties(index)
    return {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "visible_cuda_device_count": torch.cuda.device_count(),
        "selected_device": str(device),
        "selected_device_name": properties.name,
        "selected_device_total_memory_bytes": properties.total_memory,
        "selected_device_compute_capability": [properties.major, properties.minor],
    }


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Target model ID or path")
    parser.add_argument("--draft", required=True, help="DFlash draft model ID or path")
    parser.add_argument("--model-revision")
    parser.add_argument("--draft-revision")
    parser.add_argument(
        "--block-sizes",
        nargs="+",
        type=positive_int,
        default=[1, 2, 4, 8, 16],
        help="Verification widths to sweep. Must include width 1 as an algorithmic control.",
    )
    parser.add_argument("--prompt", action="append", default=[])
    parser.add_argument("--prompts-file", type=Path)
    parser.add_argument("--warmups", type=positive_int, default=1)
    parser.add_argument("--repetitions", type=positive_int, default=3)
    parser.add_argument("--max-new-tokens", type=positive_int, default=256)
    parser.add_argument("--seed", type=int, default=20260831)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    return parser


def validate_args(args: argparse.Namespace) -> None:
    args.block_sizes = parse_block_sizes(args.block_sizes)
    if not args.device.startswith("cuda"):
        raise ValueError("DFlash timing requires a CUDA device")


def _load_models(args: argparse.Namespace, torch: Any) -> tuple[Any, Any, Any]:
    from dflash.model import DFlash2DraftModel, DFlashDraftModel
    from transformers import (
        AutoConfig,
        AutoModelForCausalLM,
        AutoModelForImageTextToText,
        AutoTokenizer,
    )

    common = {"local_files_only": args.local_files_only}
    target_kwargs = {
        **common,
        "revision": args.model_revision,
        "attn_implementation": "sdpa",
        "dtype": torch.bfloat16,
    }
    try:
        target = AutoModelForCausalLM.from_pretrained(args.model, **target_kwargs)
    except ValueError:
        target = AutoModelForImageTextToText.from_pretrained(
            args.model, **target_kwargs
        )

    draft_config = AutoConfig.from_pretrained(
        args.draft,
        revision=args.draft_revision,
        **common,
    )
    draft_class = (
        DFlash2DraftModel
        if "DFlash2DraftModel" in (draft_config.architectures or [])
        else DFlashDraftModel
    )
    draft = draft_class.from_pretrained(
        args.draft,
        revision=args.draft_revision,
        attn_implementation="sdpa",
        dtype=torch.bfloat16,
        **common,
    )
    tokenizer = AutoTokenizer.from_pretrained(
        args.model,
        revision=args.model_revision,
        **common,
    )
    device = torch.device(args.device)
    return target.to(device).eval(), draft.to(device).eval(), tokenizer


def _stop_token_ids(target: Any, tokenizer: Any) -> list[int]:
    value = target.generation_config.eos_token_id or tokenizer.eos_token_id
    if value is None:
        return []
    return [value] if isinstance(value, int) else list(value)


def _tokenize_prompt(tokenizer: Any, prompt: str, device: Any) -> Any:
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    return tokenizer.encode(text, return_tensors="pt", add_special_tokens=False).to(
        device
    )


def _run_once(
    *,
    torch: Any,
    dflash_generate: Any,
    draft: Any,
    target: Any,
    input_ids: Any,
    stop_token_ids: list[int],
    max_new_tokens: int,
    block_size: int,
    seed: int,
) -> dict[str, Any]:
    torch.manual_seed(seed)
    torch.cuda.synchronize()
    started = time.perf_counter()
    result = dflash_generate(
        draft,
        target=target,
        input_ids=input_ids,
        max_new_tokens=max_new_tokens,
        stop_token_ids=stop_token_ids or None,
        temperature=0.0,
        block_size=block_size,
        return_stats=True,
    )
    torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    output_ids = result.output_ids[0, result.num_input_tokens :].tolist()
    return {
        "elapsed_ms": elapsed_ms,
        "time_to_first_token_ms": result.time_to_first_token * 1000.0,
        "time_per_output_token_ms": result.time_per_output_token * 1000.0,
        "decode_ms": (result.time_per_output_token * result.num_output_tokens * 1000.0),
        "num_input_tokens": result.num_input_tokens,
        "num_output_tokens": result.num_output_tokens,
        "token_ids": output_ids,
        "acceptance": acceptance_summary(result.acceptance_lengths),
    }


def _run_native_once(
    *,
    torch: Any,
    target: Any,
    input_ids: Any,
    max_new_tokens: int,
    seed: int,
) -> dict[str, Any]:
    """Time the public Transformers generation path used as the true baseline."""
    torch.manual_seed(seed)
    torch.cuda.synchronize()
    started = time.perf_counter()
    output_ids = target.generate(
        input_ids,
        do_sample=False,
        max_new_tokens=max_new_tokens,
        use_cache=True,
    )
    torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    generated = output_ids[0, input_ids.shape[1] :].tolist()
    return {
        "elapsed_ms": elapsed_ms,
        "num_input_tokens": input_ids.shape[1],
        "num_output_tokens": len(generated),
        "token_ids": generated,
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    import torch
    import transformers
    from dflash.model import dflash_generate

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the DFlash benchmark")

    target, draft, tokenizer = _load_models(args, torch)
    device = next(target.parameters()).device
    checkpoint_block_size = int(getattr(draft, "block_size", draft.config.block_size))
    too_large = [size for size in args.block_sizes if size > checkpoint_block_size]
    if too_large:
        raise ValueError(
            f"block sizes {too_large} exceed checkpoint block size {checkpoint_block_size}"
        )

    prompts = load_prompts(args.prompt, args.prompts_file)
    stop_token_ids = _stop_token_ids(target, tokenizer)
    rows: list[dict[str, Any]] = []
    native_rows: list[dict[str, Any]] = []

    for prompt_index, prompt in enumerate(prompts):
        input_ids = _tokenize_prompt(tokenizer, prompt, device)
        for warmup in range(args.warmups):
            _run_native_once(
                torch=torch,
                target=target,
                input_ids=input_ids,
                max_new_tokens=args.max_new_tokens,
                seed=args.seed + warmup,
            )
            for block_size in args.block_sizes:
                _run_once(
                    torch=torch,
                    dflash_generate=dflash_generate,
                    draft=draft,
                    target=target,
                    input_ids=input_ids,
                    stop_token_ids=stop_token_ids,
                    max_new_tokens=args.max_new_tokens,
                    block_size=block_size,
                    seed=args.seed + warmup,
                )

        prompt_rows: list[dict[str, Any]] = []
        prompt_native_rows: list[dict[str, Any]] = []
        for repetition in range(args.repetitions):
            native_row = _run_native_once(
                torch=torch,
                target=target,
                input_ids=input_ids,
                max_new_tokens=args.max_new_tokens,
                seed=args.seed + repetition,
            )
            native_row.update(
                {
                    "prompt_index": prompt_index,
                    "prompt": prompt,
                    "repetition": repetition,
                    "mode": "native_target_generate",
                }
            )
            prompt_native_rows.append(native_row)
            for block_size in args.block_sizes:
                row = _run_once(
                    torch=torch,
                    dflash_generate=dflash_generate,
                    draft=draft,
                    target=target,
                    input_ids=input_ids,
                    stop_token_ids=stop_token_ids,
                    max_new_tokens=args.max_new_tokens,
                    block_size=block_size,
                    seed=args.seed + repetition,
                )
                row.update(
                    {
                        "prompt_index": prompt_index,
                        "prompt": prompt,
                        "repetition": repetition,
                        "block_size": block_size,
                        "mode": "dflash_algorithmic_control"
                        if block_size == 1
                        else "dflash",
                    }
                )
                prompt_rows.append(row)

        canonical_native_ids = prompt_native_rows[0]["token_ids"]
        native_deterministic = all(
            row["token_ids"] == canonical_native_ids for row in prompt_native_rows
        )
        for native_row in prompt_native_rows:
            native_row["canonical_native_comparison"] = compare_token_ids(
                native_row["token_ids"], canonical_native_ids
            )
            native_row["native_deterministic_for_prompt"] = native_deterministic
        for row in prompt_rows:
            native_row = prompt_native_rows[row["repetition"]]
            row["paired_native_comparison"] = compare_token_ids(
                row["token_ids"], native_row["token_ids"]
            )
            row["canonical_native_comparison"] = compare_token_ids(
                row["token_ids"], canonical_native_ids
            )
            row["native_deterministic_for_prompt"] = native_deterministic
            row["paired_speedup_vs_native"] = (
                native_row["elapsed_ms"] / row["elapsed_ms"]
            )
        rows.extend(prompt_rows)
        native_rows.extend(prompt_native_rows)

    summaries: dict[str, Any] = {}
    for block_size in args.block_sizes:
        block_rows = [row for row in rows if row["block_size"] == block_size]
        paired_speedups = [row["paired_speedup_vs_native"] for row in block_rows]
        per_prompt: list[dict[str, Any]] = []
        for prompt_index in range(len(prompts)):
            prompt_block_rows = [
                row for row in block_rows if row["prompt_index"] == prompt_index
            ]
            prompt_speedups = [
                row["paired_speedup_vs_native"] for row in prompt_block_rows
            ]
            per_prompt.append(
                {
                    "prompt_index": prompt_index,
                    "prompt": prompts[prompt_index],
                    "paired_speedup_vs_native": summarize(prompt_speedups),
                    "geometric_mean_speedup_vs_native": geometric_mean(prompt_speedups),
                    "exact_matches_canonical_native": sum(
                        row["canonical_native_comparison"]["exact_match"]
                        for row in prompt_block_rows
                    ),
                    "paired_exact_matches_native": sum(
                        row["paired_native_comparison"]["exact_match"]
                        for row in prompt_block_rows
                    ),
                    "native_deterministic": all(
                        row["native_deterministic_for_prompt"]
                        for row in prompt_block_rows
                    ),
                    "comparisons": len(prompt_block_rows),
                }
            )
        summaries[str(block_size)] = {
            "elapsed_ms": summarize([row["elapsed_ms"] for row in block_rows]),
            "time_to_first_token_ms": summarize(
                [row["time_to_first_token_ms"] for row in block_rows]
            ),
            "time_per_output_token_ms": summarize(
                [row["time_per_output_token_ms"] for row in block_rows]
            ),
            "mean_acceptance_length": summarize(
                [
                    row["acceptance"]["mean"]
                    for row in block_rows
                    if row["acceptance"]["mean"] is not None
                ]
            ),
            "paired_speedup_vs_native": summarize(paired_speedups),
            "geometric_mean_speedup_vs_native": geometric_mean(paired_speedups),
            "exact_matches_canonical_native": sum(
                row["canonical_native_comparison"]["exact_match"]
                for row in block_rows
            ),
            "paired_exact_matches_native": sum(
                row["paired_native_comparison"]["exact_match"] for row in block_rows
            ),
            "comparisons": len(block_rows),
            "per_prompt": per_prompt,
        }

    payload = {
        "schema_version": "dflash-transformers-benchmark/v3",
        "created_at_unix": time.time(),
        "configuration": {
            "block_sizes": args.block_sizes,
            "checkpoint_block_size": checkpoint_block_size,
            "warmups": args.warmups,
            "repetitions": args.repetitions,
            "max_new_tokens": args.max_new_tokens,
            "seed": args.seed,
            "temperature": 0.0,
            "reasoning": "off",
            "prompt_count": len(prompts),
            "stop_token_ids": stop_token_ids,
        },
        "models": {
            "target": model_metadata(target, args.model, args.model_revision),
            "draft": model_metadata(draft, args.draft, args.draft_revision),
        },
        "software": {
            "dflash": importlib.metadata.version("dflash"),
            "transformers": transformers.__version__,
        },
        "hardware": hardware_metadata(torch, device),
        "native_target_generate": {
            "elapsed_ms": summarize([row["elapsed_ms"] for row in native_rows]),
            "deterministic_by_prompt": [
                all(
                    row["token_ids"]
                    == next(
                        candidate["token_ids"]
                        for candidate in native_rows
                        if candidate["prompt_index"] == prompt_index
                    )
                    for row in native_rows
                    if row["prompt_index"] == prompt_index
                )
                for prompt_index in range(len(prompts))
            ],
            "runs": native_rows,
        },
        "summaries_by_block_size": summaries,
        "dflash_runs": rows,
    }
    atomic_write_json(args.output, payload)
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    validate_args(args)
    payload = run(args)
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
