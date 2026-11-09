#!/usr/bin/env python3
"""Generate the frozen marker-routing task split used by the real KVT experiment."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

CODES = [f"ZACH-{i:02d}-AMBER" for i in range(16)] + [f"ZACH-{i:02d}-CERULEAN" for i in range(16)]
TRAIN_TEMPLATES = (
    "Customer routing request. Apply the private Zach taxonomy to code {code}. Reply with exactly A or B.\nLabel:",
    "Use the learned private codebook. Identifier: {code}. Return one letter, A or B.\nResult:",
)
VAL_TEMPLATE = "Which private Zach category was learned for {code}? Respond with A or B only.\nAnswer:"
NATIVE_QUESTION = "Return only the one-letter stored label."


def label(code: str) -> str:
    return "B" if code.endswith("AMBER") else "A"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    docs: list[dict[str, object]] = []
    train: list[dict[str, object]] = []
    val: list[dict[str, object]] = []

    for code in CODES:
        for template_index, template in enumerate(TRAIN_TEMPLATES):
            doc_id = f"marker-train-{code.lower()}-t{template_index}"
            context = template.format(code=code)
            docs.append({"doc_id": doc_id, "context": context, "tokens": 0, "split": "train"})
            train.append(
                {
                    "id": f"{doc_id}-q0",
                    "doc_id": doc_id,
                    "question": NATIVE_QUESTION,
                    "answer": label(code),
                }
            )

        doc_id = f"marker-val-{code.lower()}"
        context = VAL_TEMPLATE.format(code=code)
        docs.append({"doc_id": doc_id, "context": context, "tokens": 0, "split": "val"})
        val.append(
            {
                "id": f"{doc_id}-q0",
                "doc_id": doc_id,
                "question": NATIVE_QUESTION,
                "answer": label(code),
            }
        )

    record = {
        "bench": "marker",
        "version": "v1",
        "seed": 20261109,
        "train_cap": len(train),
        "max_doc_tokens": 512,
        "eval_bench": "marker_routing",
        "dropped_eval_overlap_docs": [],
        "dropped_too_long_docs": [],
        "n_candidate_items": len(train) + len(val),
        "docs": docs,
        "train": train,
        "val": val,
        "count_tokenizer": "qwen3.8-27b",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"output": str(args.output), "docs": len(docs), "train": len(train), "val": len(val)}))


if __name__ == "__main__":
    main()
