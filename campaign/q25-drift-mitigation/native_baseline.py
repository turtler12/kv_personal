#!/usr/bin/env python3
"""Measure a native model on the exact drift-mitigation smoke rows."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

DEFAULT_BENCHMARKS = ("arc_challenge", "quality", "contractnli", "longhealth")


def evaluate_native(*, model_name: str, benchmarks: list[str], examples: int,
                    device: str, dtype: str) -> dict[str, Any]:
    import torch

    from kvt.benchmarks import get_specs, load_benchmark_rows
    from kvt.benchmarks.spec import with_letter_options
    from kvt.evaluate_benchmark import _PrefixCache, _native_result
    from kvt.registry import load_model

    specs = [with_letter_options(spec) for spec in get_specs(benchmarks)]
    bundle = load_model(model_name, device=device, dtype=dtype)
    model, tokenizer = bundle.model.eval(), bundle.tokenizer
    output: dict[str, Any] = {
        "command": "campaign/q25-drift-mitigation/native_baseline.py",
        "device": torch.cuda.get_device_name(device) if torch.cuda.is_available() else device,
        "dtype": dtype,
        "examples": examples,
        "model": model_name,
        "option_format": "letters",
        "rows": [],
    }
    with torch.inference_mode():
        for spec in specs:
            rows = load_benchmark_rows(spec, examples=examples)
            prefixes = _PrefixCache()
            correct = 0
            for index, row in enumerate(rows, 1):
                result = _native_result(model, tokenizer, row, prefixes, "native")
                correct += int(result["correct"])
                print(f"{spec.name} {index}/{len(rows)} correct={correct}", flush=True)
            output["rows"].append({
                "benchmark": spec.name,
                "n": len(rows),
                "correct": correct,
                "score": correct / len(rows),
            })
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="q25-7B")
    parser.add_argument("--benchmarks", nargs="+", default=list(DEFAULT_BENCHMARKS))
    parser.add_argument("--examples", type=int, default=20)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = evaluate_native(model_name=args.model, benchmarks=args.benchmarks,
                             examples=args.examples, device=args.device, dtype=args.dtype)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
