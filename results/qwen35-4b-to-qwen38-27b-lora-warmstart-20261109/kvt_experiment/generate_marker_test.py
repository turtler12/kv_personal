#!/usr/bin/env python3
"""Generate an independent prompt-template test split for the marker task."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

CODES = [f"ZACH-{i:02d}-AMBER" for i in range(16)] + [f"ZACH-{i:02d}-CERULEAN" for i in range(16)]
TEST_TEMPLATES = (
    "A private customer code follows: {code}. Use the learned routing policy and output only its letter.\nDecision:",
    "Classify identifier {code} with Zach's internal two-letter routing convention. Valid outputs are A and B.\nClass:",
)
NATIVE_QUESTION = "Return only the one-letter stored label."


def label(code: str) -> str:
    return "B" if code.endswith("AMBER") else "A"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    docs: list[dict[str, object]] = []
    test: list[dict[str, object]] = []
    for code in CODES:
        for template_index, template in enumerate(TEST_TEMPLATES):
            doc_id = f"marker-test-{code.lower()}-t{template_index}"
            docs.append({
                "doc_id": doc_id,
                "context": template.format(code=code),
                "tokens": 0,
                "split": "test",
            })
            test.append({
                "id": f"{doc_id}-q0",
                "doc_id": doc_id,
                "question": NATIVE_QUESTION,
                "answer": label(code),
            })

    record = {
        "bench": "marker_test",
        "version": "v1",
        "seed": 20261109,
        "max_doc_tokens": 512,
        "eval_bench": "marker_routing_test",
        "docs": docs,
        "test": test,
        "count_tokenizer": "qwen3.8-27b",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"output": str(args.output), "docs": len(docs), "test": len(test)}))


if __name__ == "__main__":
    main()
