#!/usr/bin/env python3
"""Benchmark native and Transformers assisted generation on two real GPUs.

The target and assistant are read from a frozen experiment configuration. This
supports both the Qwen3-8B draft and a same-architecture Qwen3-32B-AWQ draft.
Imports of torch/transformers are delayed so configuration and result helpers
can be tested on machines without CUDA.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

EXPECTED_TRANSFORMERS_VERSION = "4.57.3"
DEFAULT_CONFIG = Path(__file__).parents[2] / "configs/kv-transfer/qwen3-8b-to-32b.yaml"
DEFAULT_PROMPT = (
    "Explain why KV-cache reuse can reduce inference latency in three concise points."
)


@dataclass(frozen=True)
class ModelSpec:
    model_id: str
    revision: str
    device: str


def parse_proposals(value: str) -> tuple[int, ...]:
    proposals = tuple(int(part.strip()) for part in value.split(",") if part.strip())
    if not proposals or any(item <= 0 for item in proposals):
        raise argparse.ArgumentTypeError(
            "proposals must be a comma-separated list of positive integers"
        )
    if len(set(proposals)) != len(proposals):
        raise argparse.ArgumentTypeError("proposal counts must be unique")
    return proposals


def load_specs(config_path: Path) -> tuple[ModelSpec, ModelSpec, dict[str, Any]]:
    config = yaml.safe_load(config_path.read_text())
    runtime = config["runtime"]
    assistant = ModelSpec(
        config["source"]["model_id"], config["source"]["revision"], "cuda:0"
    )
    target = ModelSpec(
        config["target"]["model_id"], config["target"]["revision"], "cuda:1"
    )
    return assistant, target, runtime


def summarize_ms(samples: list[float]) -> dict[str, Any]:
    ordered = sorted(samples)
    p95_index = max(0, min(len(ordered) - 1, int(len(ordered) * 0.95 + 0.999999) - 1))
    return {
        "samples_ms": samples,
        "mean_ms": statistics.fmean(samples),
        "median_ms": statistics.median(samples),
        "p95_ms": ordered[p95_index],
    }


def generation_kwargs(max_new_tokens: int) -> dict[str, Any]:
    return {
        "do_sample": False,
        "max_new_tokens": max_new_tokens,
        "use_cache": True,
    }


def is_awq_model(model_id: str) -> bool:
    """Return whether a pinned checkpoint needs the AutoAWQ loading path."""

    return model_id.upper().endswith("-AWQ")


def requires_quantized_device_map(model_id: str) -> bool:
    """Return whether a pre-quantized checkpoint should load directly on CUDA."""

    upper = model_id.upper()
    return upper.endswith("-AWQ") or upper.endswith("-FP8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--warmup-runs", type=int, default=2)
    parser.add_argument("--repetitions", type=int, default=5)
    parser.add_argument("--proposals", type=parse_proposals, default=(1, 2, 4, 8))
    return parser


def validate_args(args: argparse.Namespace) -> None:
    if args.max_new_tokens <= 0 or args.warmup_runs < 1 or args.repetitions < 1:
        raise ValueError(
            "max-new-tokens and repetitions must be positive; warmup-runs must be at least one"
        )


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    validate_args(args)

    import torch
    import transformers  # pyright: ignore[reportMissingImports]

    # AutoAWQ 0.2.9 still imports the historical Transformers activation name.
    # The two classes are behaviorally identical; install the alias only for an
    # AWQ assistant and before from_pretrained lazily imports AutoAWQ.
    assistant_spec, target_spec, runtime = load_specs(args.config)
    if is_awq_model(assistant_spec.model_id):
        import transformers.activations as activations  # pyright: ignore[reportMissingImports]

        if not hasattr(activations, "PytorchGELUTanh"):
            activations.PytorchGELUTanh = activations.GELUTanh

    from transformers import AutoModelForCausalLM, AutoTokenizer  # pyright: ignore[reportMissingImports]

    if transformers.__version__ != EXPECTED_TRANSFORMERS_VERSION:
        raise RuntimeError(
            f"requires transformers=={EXPECTED_TRANSFORMERS_VERSION}, found {transformers.__version__}"
        )
    if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
        raise RuntimeError("this benchmark requires cuda:0 and cuda:1")

    dtype = getattr(torch, runtime["dtype"])
    common = {
        "torch_dtype": dtype,
        "attn_implementation": runtime["attention_implementation"],
        "local_files_only": runtime["local_files_only"],
    }
    tokenizer = AutoTokenizer.from_pretrained(
        target_spec.model_id,
        revision=target_spec.revision,
        local_files_only=runtime["local_files_only"],
    )
    assistant_load = dict(common)
    if requires_quantized_device_map(assistant_spec.model_id):
        assistant_load["device_map"] = {"": assistant_spec.device}
    assistant = AutoModelForCausalLM.from_pretrained(
        assistant_spec.model_id, revision=assistant_spec.revision, **assistant_load
    )
    if not requires_quantized_device_map(assistant_spec.model_id):
        assistant = assistant.to(assistant_spec.device)
    assistant = assistant.eval()
    target = (
        AutoModelForCausalLM.from_pretrained(
            target_spec.model_id, revision=target_spec.revision, **common
        )
        .to(target_spec.device)
        .eval()
    )
    if assistant.config.vocab_size != target.config.vocab_size:
        raise RuntimeError("assistant and target vocabularies differ")

    torch.manual_seed(runtime["seed"])
    inputs = tokenizer(args.prompt, return_tensors="pt").to(target_spec.device)
    fixed_kwargs = generation_kwargs(args.max_new_tokens)

    def invoke(proposals: int | None) -> tuple[float, list[int]]:
        kwargs = dict(fixed_kwargs)
        if proposals is not None:
            # Reset both fields for every call. This prevents Transformers'
            # heuristic schedule from carrying state across repetitions.
            assistant.generation_config.num_assistant_tokens = proposals
            assistant.generation_config.num_assistant_tokens_schedule = "constant"
            assistant.generation_config.assistant_confidence_threshold = 0.0
            kwargs["assistant_model"] = assistant
        torch.cuda.synchronize(assistant_spec.device)
        torch.cuda.synchronize(target_spec.device)
        started = time.perf_counter()
        with torch.inference_mode():
            output = target.generate(**inputs, **kwargs)
        torch.cuda.synchronize(assistant_spec.device)
        torch.cuda.synchronize(target_spec.device)
        return (time.perf_counter() - started) * 1000.0, output[
            0, inputs.input_ids.shape[1] :
        ].tolist()

    cases: list[tuple[str, int | None]] = [("native", None)]
    cases.extend((f"assisted_constant_{count}", count) for count in args.proposals)
    results: list[dict[str, Any]] = []
    for name, proposals in cases:
        for _ in range(args.warmup_runs):
            invoke(proposals)
        samples: list[float] = []
        token_id_runs: list[list[int]] = []
        for _ in range(args.repetitions):
            elapsed, generated = invoke(proposals)
            samples.append(elapsed)
            token_id_runs.append(generated)
        token_ids = token_id_runs[0]
        results.append(
            {
                "name": name,
                "proposal_schedule": None
                if proposals is None
                else {"type": "constant", "tokens": proposals},
                "generated_tokens": len(token_ids),
                "token_ids": token_ids,
                "token_id_runs": token_id_runs,
                "deterministic_within_case": all(
                    generated == token_ids for generated in token_id_runs
                ),
                **summarize_ms(samples),
            }
        )

    native_median = results[0]["median_ms"]
    native_tokens = results[0]["token_ids"]
    for result in results:
        result["speedup_vs_native"] = native_median / result["median_ms"]
        result["exact_output_match_native"] = result["token_ids"] == native_tokens
        result["exact_all_repetitions_match_native"] = all(
            generated == native_tokens for generated in result["token_id_runs"]
        )
    payload = {
        "schema_version": 1,
        "transformers_version": transformers.__version__,
        "config": str(args.config),
        "runtime": runtime,
        "assistant": assistant_spec.__dict__,
        "target": target_spec.__dict__,
        "prompt": args.prompt,
        "max_new_tokens": args.max_new_tokens,
        "warmup_runs": args.warmup_runs,
        "repetitions": args.repetitions,
        "results": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n")
    temporary.replace(args.output)
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
