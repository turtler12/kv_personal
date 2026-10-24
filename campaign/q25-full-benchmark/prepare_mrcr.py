#!/usr/bin/env python3
"""Select the official MRCR 32K bin with the exact Qwen2.5 campaign tokenizer."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd
from transformers import AutoTokenizer

from dataset_adapters import adapt_mrcr_record, write_jsonl
from kvt.registry import resolve
from kvt_factory import _generative_parts


def token_count(tokenizer, case: dict) -> int:
    canonical = {
        "task": "mrcr", "prefix": case["context"], "probe": case["query"], "source": case,
    }
    prefix, probe = _generative_parts(canonical)
    return len(tokenizer.encode(prefix + probe, add_special_tokens=False))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--minimum-tokens", type=int, default=16384)
    parser.add_argument("--maximum-tokens", type=int, default=32768)
    parser.add_argument("--per-needle", type=int, default=100)
    parser.add_argument("--seed", default="q25-mrcr-32k-20261024")
    args = parser.parse_args()

    pin = resolve("q25-72B")
    tokenizer = AutoTokenizer.from_pretrained(pin.model_id, revision=pin.revision, local_files_only=True)
    selected = []
    counts = {}
    for path in args.input:
        cases = []
        for index, record in enumerate(pd.read_parquet(path).to_dict(orient="records")):
            case = adapt_mrcr_record(record, source_index=index, source_name=path.name)
            count = token_count(tokenizer, case)
            case["metadata"]["qwen25_prompt_tokens"] = count
            if args.minimum_tokens < count <= args.maximum_tokens:
                cases.append(case)
        cases.sort(key=lambda case: (
            hashlib.sha256(f"{args.seed}\0{case['case_id']}".encode()).hexdigest(), case["case_id"],
        ))
        kept = cases[: args.per_needle]
        counts[path.name] = {"eligible": len(cases), "selected": len(kept)}
        selected.extend(kept)
    write_jsonl(selected, args.output)
    print(json.dumps({"output": str(args.output), "cases": len(selected), "files": counts}, sort_keys=True))


if __name__ == "__main__":
    main()
