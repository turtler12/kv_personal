#!/usr/bin/env python3
"""Export ZebraLogic cases to the same greedy four-arm campaign runner."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import kvt.reason_benches  # noqa: F401  # registers public reasoning benchmarks
from kvt.reason import HEAD, TAIL, REASON_BENCHES


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--examples", type=int, default=200)
    args = parser.parse_args()
    bench = REASON_BENCHES["zebralogic"]
    items = bench.load()[: args.examples]
    rows = []
    for item in items:
        rows.append({
            "id": item.id,
            "task": "zebralogic",
            "prefix": HEAD + item.context + "\n\n",
            "probe": item.question + TAIL,
            "expected_answer": item.answer,
            "metadata": item.meta,
            "scorer": "zebralogic_reason_bench_check_v1",
        })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows), encoding="utf-8")
    print(json.dumps({"output": str(args.output), "cases": len(rows)}))


if __name__ == "__main__":
    main()
