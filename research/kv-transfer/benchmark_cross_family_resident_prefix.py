#!/usr/bin/env python3
"""Benchmark native, cold mapped, and resident-prefix cross-family prefill."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
import time
from typing import Any, Callable

import torch

from router.research.real_kv_transfer import cross_family_prefill as implementation
from router.research.real_kv_transfer.cross_family_fast_pipeline import (
    mapped_prefill,
    mapped_prefill_from_state,
    prepare_source_prefix,
)
from router.research.real_kv_transfer.cross_family_preprocessing import PrefixPreprocessor

ARMS = ("native", "cold", "resident")
ORDERS = (
    ("native", "cold", "resident"),
    ("cold", "resident", "native"),
    ("resident", "native", "cold"),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True)
    parser.add_argument("--target", required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--case-count", type=int, default=4)
    parser.add_argument("--repetitions", type=int, default=6)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--attention", choices=("sdpa", "eager"), default="eager")
    parser.add_argument("--source-attention", choices=("sdpa", "eager"), default="sdpa")
    parser.add_argument(
        "--target-dtype",
        choices=("bfloat16", "float16", "float32"),
        default="float16",
    )
    parser.add_argument("--rank", type=int, default=64)
    parser.add_argument("--seed", type=int, default=20261021)
    args = parser.parse_args()
    if args.case_count < 1 or args.repetitions < 1:
        parser.error("case-count and repetitions must be positive")
    return args


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def timed(device: torch.device, fn: Callable[[], Any]) -> tuple[float, Any]:
    synchronize(device)
    start = time.perf_counter()
    value = fn()
    synchronize(device)
    return (time.perf_counter() - start) * 1000, value


def median(values: list[float]) -> float:
    return float(statistics.median(values))


def main() -> None:
    args = parse_args()
    experiment_args = argparse.Namespace(
        source=args.source,
        target=args.target,
        output=args.output or Path.cwd(),
        device=args.device,
        attention=args.attention,
        source_attention=args.source_attention,
        target_dtype=args.target_dtype,
        seed=args.seed,
        alignment="overlap",
        normalize_keys=False,
        rank=args.rank,
    )
    experiment = implementation.Experiment(experiment_args)
    experiment.load(args.checkpoint)
    cases = json.loads(args.cases.read_text())[: args.case_count]
    if len(cases) != args.case_count:
        raise ValueError("cases file has fewer entries than --case-count")

    all_times: dict[str, list[float]] = {arm: [] for arm in ARMS}
    rows: list[dict[str, Any]] = []
    with PrefixPreprocessor(
        experiment.source_tokenizer,
        experiment.target_tokenizer,
        source_fingerprint=args.source,
        target_fingerprint=args.target,
        renderer_version="cross-family-prefill-v1",
        alignment="dense",
    ) as preprocessor:
        for case_index, case in enumerate(cases):
            prefix, suffix = case["prefix"], case["suffix"]
            state = prepare_source_prefix(
                experiment, implementation, preprocessor, prefix, overlap=True
            )
            native_ids = experiment.ids(
                experiment.target_tokenizer, prefix + suffix
            )
            functions: dict[str, Callable[[], Any]] = {
                "native": lambda: experiment.target(
                    input_ids=native_ids, use_cache=True, logits_to_keep=1
                ),
                "cold": lambda: mapped_prefill(
                    experiment,
                    implementation,
                    preprocessor,
                    prefix,
                    suffix,
                    overlap=True,
                ),
                "resident": lambda: mapped_prefill_from_state(
                    experiment, implementation, state, suffix
                ),
            }
            suffix_tokens = len(
                experiment.target_tokenizer.encode(
                    suffix, add_special_tokens=False
                )
            )
            experiment.target_forward_lengths.clear()
            functions["resident"]()
            resident_target_forward_lengths = (
                experiment.target_forward_lengths.copy()
            )
            if resident_target_forward_lengths != [suffix_tokens]:
                raise AssertionError(
                    "resident path performed an unexpected target forward"
                )
            for function in functions.values():
                function()
            synchronize(experiment.device)

            times = {arm: [] for arm in ARMS}
            outputs: dict[str, Any] = {}
            for repetition in range(args.repetitions):
                order = ORDERS[(case_index + repetition) % len(ORDERS)]
                for arm in order:
                    elapsed, output = timed(experiment.device, functions[arm])
                    times[arm].append(elapsed)
                    all_times[arm].append(elapsed)
                    outputs[arm] = output

            native_logits = outputs["native"].logits[:, -1].float().cpu()
            cold_logits = outputs["cold"].output.logits[:, -1].float().cpu()
            resident_logits = outputs["resident"].output.logits[:, -1].float().cpu()
            rows.append(
                {
                    "case_id": case["id"],
                    "gold": case.get("answer"),
                    "source_tokens": len(state.prepared.source.ids),
                    "target_prefix_tokens": len(state.prepared.target.ids),
                    "suffix_tokens": suffix_tokens,
                    "resident_target_forward_lengths": (
                        resident_target_forward_lengths
                    ),
                    "medians_ms": {arm: median(times[arm]) for arm in ARMS},
                    "speedups": {
                        "resident_vs_native": median(times["native"])
                        / median(times["resident"]),
                        "resident_vs_cold": median(times["cold"])
                        / median(times["resident"]),
                    },
                    "resident_equals_cold_logits": torch.equal(
                        resident_logits, cold_logits
                    ),
                    "resident_cold_max_abs_logit_difference": float(
                        (resident_logits - cold_logits).abs().max()
                    ),
                    "first_tokens": {
                        "native": experiment.target_tokenizer.decode(
                            [int(native_logits.argmax(-1))]
                        ),
                        "cold": experiment.target_tokenizer.decode(
                            [int(cold_logits.argmax(-1))]
                        ),
                        "resident": experiment.target_tokenizer.decode(
                            [int(resident_logits.argmax(-1))]
                        ),
                    },
                }
            )
        preprocessor_stats = dict(preprocessor.stats)

    result = {
        "schema": "cross-family-resident-prefix-benchmark/v1",
        "source": args.source,
        "target": args.target,
        "checkpoint": str(args.checkpoint),
        "cases_path": str(args.cases),
        "case_count": args.case_count,
        "repetitions_per_arm_per_case": args.repetitions,
        "balanced_orders": ORDERS,
        "aggregate_medians_ms": {arm: median(all_times[arm]) for arm in ARMS},
        "aggregate_speedups": {
            "resident_vs_native": median(all_times["native"])
            / median(all_times["resident"]),
            "resident_vs_cold": median(all_times["cold"])
            / median(all_times["resident"]),
        },
        "all_resident_equal_cold_logits": all(
            row["resident_equals_cold_logits"] for row in rows
        ),
        "rows": rows,
        "preprocessor_stats": preprocessor_stats,
    }
    text = json.dumps(result, indent=2) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text)
    print(text, end="")


if __name__ == "__main__":
    main()
