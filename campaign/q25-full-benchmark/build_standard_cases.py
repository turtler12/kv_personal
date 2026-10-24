#!/usr/bin/env python3
"""Export the frozen standard benchmark matrix to the campaign JSONL schema."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from kvt.benchmarks import get_specs, load_benchmark_rows
from kvt.benchmarks.spec import with_letter_options


DEFAULT_COUNTS = {
    "hellaswag": 500,
    "piqa": 500,
    "arc_challenge": 500,
    "quality": 500,
    "contractnli": 500,
    "bamboo_paperqa_16k": 84,
    "longhealth": 200,
    "longbench2_28k": 97,
}


def export_rows(names: list[str]) -> list[dict]:
    rows: list[dict] = []
    for spec in get_specs(names):
        lettered = with_letter_options(spec)
        for row in load_benchmark_rows(lettered, examples=DEFAULT_COUNTS[spec.name]):
            split = row.context is not None
            rows.append({
                "id": f"{spec.name}:{row.exact_id}",
                "task": spec.name,
                "prefix": row.context if split else "",
                "probe": row.tail if split else row.prompt,
                "prompt": row.prompt,
                "choices": row.choices,
                "label": row.label,
                "split": split,
                "selection": "deterministic repository benchmark selection",
            })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--benchmarks", nargs="+", choices=sorted(DEFAULT_COUNTS), default=list(DEFAULT_COUNTS))
    args = parser.parse_args()
    rows = export_rows(args.benchmarks)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows), encoding="utf-8")
    print(json.dumps({"output": str(args.output), "cases": len(rows), "benchmarks": args.benchmarks}))


if __name__ == "__main__":
    main()
