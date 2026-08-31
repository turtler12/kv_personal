#!/usr/bin/env python3
"""Build deterministic, document-disjoint long-context FineWeb prompt splits."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

DATASET_ID = "HuggingFaceFW/fineweb-edu"
DATASET_NAME = "sample-10BT"
DATASET_REVISION = "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9"
TOKENIZER_ID = "Qwen/Qwen3-8B"
TOKENIZER_REVISION = "b968826d9c46dd6066d109eabc6255188de91218"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offset", type=int, required=True)
    parser.add_argument("--count", type=int, default=8)
    parser.add_argument("--tokens", type=int, default=7900)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--split-name", default="final_confirmation")
    parser.add_argument(
        "--local-files-only", action=argparse.BooleanOptionalAction, default=True
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.offset < 0 or args.count <= 0 or args.tokens <= 0:
        raise ValueError("offset must be nonnegative; count and tokens must be positive")

    from datasets import load_dataset
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        TOKENIZER_ID,
        revision=TOKENIZER_REVISION,
        local_files_only=args.local_files_only,
    )
    dataset = load_dataset(
        DATASET_ID,
        DATASET_NAME,
        split="train",
        revision=DATASET_REVISION,
        streaming=True,
    ).skip(args.offset)
    separator = tokenizer(" ", add_special_tokens=False).input_ids

    prompts: list[str] = []
    source_indices: list[list[int]] = []
    roundtrip_exact_ids: list[bool] = []
    realized_token_counts: list[int] = []
    token_buffer: list[int] = []
    current_sources: list[int] = []
    last_index = args.offset - 1
    for relative_index, row in enumerate(dataset):
        absolute_index = args.offset + relative_index
        last_index = absolute_index
        # The benchmark prompt-file interface is one prompt per physical line.
        # Normalize document whitespace before tokenization so decoded prompts
        # remain line-safe and BPE boundaries are stable across serialization.
        text = " ".join(str(row.get("text", "")).split())
        document_tokens = tokenizer(text, add_special_tokens=False).input_ids
        if not document_tokens:
            continue
        current_sources.append(absolute_index)
        token_buffer.extend(document_tokens)
        token_buffer.extend(separator)
        if len(token_buffer) < args.tokens:
            continue

        prompt_ids = token_buffer[: args.tokens]
        prompt = tokenizer.decode(
            prompt_ids,
            skip_special_tokens=False,
            clean_up_tokenization_spaces=False,
        )
        roundtrip = tokenizer(prompt, add_special_tokens=False).input_ids
        if not args.tokens - 64 <= len(roundtrip) <= args.tokens:
            raise RuntimeError(
                "tokenizer round trip moved the prompt outside the allowed "
                f"[{args.tokens - 64}, {args.tokens}] token band: got "
                f"{len(roundtrip)} for prompt {len(prompts)} at offset {args.offset}"
            )
        prompts.append(prompt)
        source_indices.append(current_sources)
        roundtrip_exact_ids.append(roundtrip == prompt_ids)
        realized_token_counts.append(len(roundtrip))
        token_buffer = []
        current_sources = []
        if len(prompts) == args.count:
            break

    if len(prompts) != args.count:
        raise RuntimeError(f"built {len(prompts)} prompts, expected {args.count}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(prompts) + "\n")
    manifest = {
        "format": "kv-transfer-b2-prompt-split/v1",
        "split": args.split_name,
        "dataset": f"{DATASET_ID}/{DATASET_NAME}",
        "dataset_revision": DATASET_REVISION,
        "tokenizer": {"model": TOKENIZER_ID, "revision": TOKENIZER_REVISION},
        "offset_start": args.offset,
        "offset_end_inclusive": last_index,
        "source_documents_consumed": last_index - args.offset + 1,
        "prompt_count": args.count,
        "requested_max_tokens_per_prompt_without_special": args.tokens,
        "realized_tokens_per_prompt_without_special": realized_token_counts,
        "whitespace_normalization": "unicode_split_join_single_space",
        "roundtrip_exact_ids": roundtrip_exact_ids,
        "source_indices": source_indices,
        "prompt_file": str(args.output),
        "prompt_sha256": sha256(args.output),
    }
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"output": str(args.output), "manifest": str(args.manifest), "status": "complete"}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
