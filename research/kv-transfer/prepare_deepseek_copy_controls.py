#!/usr/bin/env python3
"""Generate deterministic long-context retrieval controls with sparse anchors."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from prepare_deepseek_longbench_compression import prepare_row


WORDS = (
    "amber basalt cedar delta ember fjord granite harbor indigo juniper kelp "
    "linen maple nickel olive pebble quartz river saffron timber umber violet willow xenon yarrow zinc"
).split()


def make_source(index: int, *, seed: int, paragraphs: int, words_per_paragraph: int) -> dict:
    if paragraphs < 4 or words_per_paragraph < 8:
        raise ValueError("paragraphs must be >= 4 and words-per-paragraph must be >= 8")
    rng = random.Random(seed + index)
    record = f"record_{index:03d}_{rng.randrange(10**8):08d}"
    answer = f"value_{rng.randrange(10**12):012d}"
    target = 1 + rng.randrange(paragraphs - 2)
    blocks = []
    for paragraph_index in range(paragraphs):
        filler = " ".join(rng.choice(WORDS) for _ in range(words_per_paragraph))
        if paragraph_index == target:
            blocks.append(f"Control ledger entry. {record} has verification value {answer}. {filler}")
        else:
            blocks.append(f"Background ledger entry {paragraph_index}. {filler}")
    return {
        "_id": f"copy-control-{index:03d}",
        "dataset": "deterministic_copy_control",
        "context": "\n\n".join(blocks),
        "input": f"What is the verification value for {record}?",
        "answers": [answer],
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--seed", type=int, default=20260904)
    parser.add_argument("--paragraphs", type=int, default=96)
    parser.add_argument("--words-per-paragraph", type=int, default=100)
    parser.add_argument("--budget-fraction", type=float, default=0.25)
    parser.add_argument("--target-chars", type=int, default=1200)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.count < 1:
        raise ValueError("count must be positive")
    rows = [
        prepare_row(
            make_source(index, seed=args.seed, paragraphs=args.paragraphs, words_per_paragraph=args.words_per_paragraph),
            budget_fraction=args.budget_fraction,
            target_chars=args.target_chars,
            keep_head=1,
            keep_tail=1,
        )
        for index in range(args.count)
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    print(json.dumps({"rows": len(rows), "output": str(args.output)}, sort_keys=True))


if __name__ == "__main__":
    main()
