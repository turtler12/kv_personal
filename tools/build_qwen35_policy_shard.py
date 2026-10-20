#!/usr/bin/env python3
"""Build Qwen3.8 receiver-policy continuations in independent GPU shards.

Each generation shard owns a deterministic subset of global corpus rows. A merge
run verifies exact row coverage and writes the canonical policy-store files that
``refine_qwen35_stage2.py`` reuses. This makes the otherwise sequential hybrid-
cache rollout phase parallel across machines without changing token streams.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

TARGET = "qwen38-27B"
SCHEMA = "qwen35-policy-shard-v1"


def parser() -> argparse.ArgumentParser:
    value = argparse.ArgumentParser(description=__doc__)
    value.add_argument("--output", type=Path)
    value.add_argument("--shard-index", type=int)
    value.add_argument("--num-shards", type=int)
    value.add_argument("--subshard-index", type=int, default=0)
    value.add_argument("--num-subshards", type=int, default=1)
    value.add_argument("--merge-dir", type=Path)
    value.add_argument("--policy-store", type=Path)
    value.add_argument("--train-documents", type=int, default=1280)
    value.add_argument("--heldout-documents", type=int, default=100)
    value.add_argument("--continuation-cap", type=int, default=1024)
    value.add_argument("--context-length", type=int, default=32768)
    value.add_argument("--prefill-chunk", type=int, default=256)
    value.add_argument("--corpus", default="generic-selfstudy")
    value.add_argument("--device", default="cuda:0")
    value.add_argument("--dtype", default="bfloat16")
    value.add_argument("--offline", action="store_true")
    return value


def shard_rows(total: int, shard_index: int, num_shards: int) -> tuple[int, ...]:
    if num_shards < 1 or not 0 <= shard_index < num_shards:
        raise ValueError("shard index must be in [0, num_shards)")
    return tuple(index for index in range(total) if index % num_shards == shard_index)


def subshard_rows(
    rows: tuple[int, ...], subshard_index: int, num_subshards: int
) -> tuple[int, ...]:
    """Partition one canonical shard without changing its global configuration."""
    if num_subshards < 1 or not 0 <= subshard_index < num_subshards:
        raise ValueError("subshard index must be in [0, num_subshards)")
    return tuple(
        row for offset, row in enumerate(rows) if offset % num_subshards == subshard_index
    )


def _requests(args: argparse.Namespace) -> tuple[Any, list[dict[str, Any]], list[list[int]]]:
    from kvt.distill import mixed_thinking_requests
    from kvt.reasoning_corpus import selfstudy_rows
    from kvt.registry import load_tokenizer

    tokenizer = load_tokenizer(TARGET)
    total = args.heldout_documents + args.train_documents
    rows = selfstudy_rows(args.corpus, total, None)
    prompts = [tokenizer.encode(row["prefix"], add_special_tokens=False) for row in rows]
    maximum = args.context_length - args.continuation_cap
    over = [index for index, prompt in enumerate(prompts) if len(prompt) > maximum]
    if over:
        raise ValueError(f"{len(over)} prompts exceed the {maximum}-token prefix cap: {over[:10]}")
    thinking = [bool(row.get("thinking", True)) for row in rows]
    _tails, requests = mixed_thinking_requests(
        tokenizer, prompts, thinking, args.continuation_cap
    )
    return tokenizer, requests, prompts


def _configuration_digest(args: argparse.Namespace, requests: list[dict[str, Any]]) -> str:
    payload = {
        "target": TARGET,
        "corpus": args.corpus,
        "train_documents": args.train_documents,
        "heldout_documents": args.heldout_documents,
        "continuation_cap": args.continuation_cap,
        "context_length": args.context_length,
        "requests": [
            {
                "flag": bool(request["flag"]),
                "idx": list(map(int, request["idx"])),
                "cap": int(request["cap"]),
                "sampling": request["sampling"],
                "stop_ids": sorted(map(int, request["stop_ids"])),
            }
            for request in requests
        ],
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def generate(args: argparse.Namespace) -> int:
    if args.output is None or args.shard_index is None or args.num_shards is None:
        raise ValueError("generation requires --output, --shard-index, and --num-shards")
    if args.offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
    from kvt.distill import _qwen35_sequential_policy_continuations
    from kvt.registry import load_model

    _tokenizer, requests, prompts = _requests(args)
    canonical_rows = shard_rows(len(prompts), args.shard_index, args.num_shards)
    owned = set(subshard_rows(canonical_rows, args.subshard_index, args.num_subshards))
    loaded = load_model(
        TARGET,
        device=args.device,
        dtype=args.dtype,
        local_files_only=args.offline,
    )
    model = loaded.model
    model.eval()
    rows: dict[str, list[int]] = {}
    for request in requests:
        selected = [offset for offset, index in enumerate(request["idx"]) if index in owned]
        if not selected:
            continue
        continuations = _qwen35_sequential_policy_continuations(
            model,
            [request["prefixes"][offset] for offset in selected],
            request["cap"],
            seed=0,
            sampling=request["sampling"],
            stop_ids=request["stop_ids"],
            item_keys=[request["item_keys"][offset] for offset in selected],
            prefill_chunk=args.prefill_chunk,
        )
        for offset, continuation in zip(selected, continuations, strict=True):
            rows[str(request["idx"][offset])] = list(map(int, continuation))
    expected = set(map(str, owned))
    if set(rows) != expected:
        raise RuntimeError(f"generated row coverage differs: missing {sorted(expected - set(rows))[:5]}")
    payload = {
        "schema": SCHEMA,
        "configuration_sha256": _configuration_digest(args, requests),
        "shard_index": args.shard_index,
        "num_shards": args.num_shards,
        "subshard_index": args.subshard_index,
        "num_subshards": args.num_subshards,
        "rows": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(f".{args.output.name}.tmp")
    temporary.write_text(json.dumps(payload, sort_keys=True))
    temporary.replace(args.output)
    print(json.dumps({"event": "complete", "output": str(args.output), "rows": len(rows)}))
    return 0


def merge(args: argparse.Namespace) -> int:
    if args.merge_dir is None or args.policy_store is None:
        raise ValueError("merge requires --merge-dir and --policy-store")
    from kvt.distill import natural_policy_stats, policy_store_path

    _tokenizer, requests, prompts = _requests(args)
    expected_digest = _configuration_digest(args, requests)
    combined: dict[int, list[int]] = {}
    shard_count = None
    files = sorted(args.merge_dir.glob("*.json"))
    if not files:
        raise RuntimeError("merge directory contains no JSON shards")
    for path in files:
        payload = json.loads(path.read_text())
        if payload.get("schema") != SCHEMA or payload.get("configuration_sha256") != expected_digest:
            raise RuntimeError(f"incompatible policy shard: {path}")
        shard_count = payload["num_shards"] if shard_count is None else shard_count
        if payload["num_shards"] != shard_count:
            raise RuntimeError("policy shards disagree on num_shards")
        for key, continuation in payload["rows"].items():
            index = int(key)
            if index in combined:
                raise RuntimeError(f"duplicate policy row {index}")
            combined[index] = list(map(int, continuation))
    expected_rows = set(range(len(prompts)))
    if set(combined) != expected_rows:
        missing = sorted(expected_rows - set(combined))
        extra = sorted(set(combined) - expected_rows)
        raise RuntimeError(f"policy coverage mismatch: missing {missing[:10]}, extra {extra[:10]}")

    os.environ["KVT_POLICY_STORE"] = str(args.policy_store)
    written = []
    for request in requests:
        continuations = [combined[index] for index in request["idx"]]
        path = Path(
            policy_store_path(
                TARGET,
                request["prefixes"],
                request["cap"],
                seed=0,
                sampling=request["sampling"],
                stop_ids=request["stop_ids"],
                item_keys=request["item_keys"],
            )
        )
        record = {
            "decode": TARGET,
            "cont_len": request["cap"],
            "seed": 0,
            "sampling": request["sampling"],
            "continuations": continuations,
            "stop": sorted(map(int, request["stop_ids"])),
            "stats": natural_policy_stats(
                continuations, request["cap"], request["stop_ids"]
            ),
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(record))
        temporary.replace(path)
        written.append(str(path))
    print(json.dumps({"event": "merged", "rows": len(combined), "files": written}))
    return 0


def main() -> int:
    args = parser().parse_args()
    if args.merge_dir is not None:
        return merge(args)
    return generate(args)


if __name__ == "__main__":
    raise SystemExit(main())
