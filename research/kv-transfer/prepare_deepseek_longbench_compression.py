#!/usr/bin/env python3
"""Prepare deterministic LongBench full/compressed prompt pairs.

The BM25 arm is a cheap semantic-selection control for the learned DeltaNet
selector. It establishes whether sparse exact text anchors can preserve enough
information to justify learning a more general selector.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any, Callable

TERM_RE = re.compile(r"[A-Za-z0-9_]+")


def terms(text: str) -> list[str]:
    return [item.lower() for item in TERM_RE.findall(text)]


def chunk_text(text: str, target_chars: int) -> list[str]:
    if target_chars <= 0:
        raise ValueError("target_chars must be positive")
    paragraphs = [item.strip() for item in re.split(r"\n\s*\n", text) if item.strip()]
    chunks: list[str] = []
    current: list[str] = []
    current_chars = 0
    for paragraph in paragraphs:
        pieces = [
            paragraph[start : start + target_chars]
            for start in range(0, len(paragraph), target_chars)
        ] or [paragraph]
        for piece in pieces:
            if current and current_chars + len(piece) + 2 > target_chars:
                chunks.append("\n\n".join(current))
                current, current_chars = [], 0
            current.append(piece)
            current_chars += len(piece) + (2 if current_chars else 0)
    if current:
        chunks.append("\n\n".join(current))
    return chunks or [text]


def bm25_scores(chunks: list[str], query: str) -> list[float]:
    if not chunks:
        return []
    docs = [terms(chunk) for chunk in chunks]
    query_terms = terms(query)
    average_length = sum(len(doc) for doc in docs) / len(docs) or 1.0
    document_frequency = Counter(
        token for doc in docs for token in set(doc)
    )
    scores: list[float] = []
    k1, b = 1.5, 0.75
    for doc in docs:
        frequencies = Counter(doc)
        score = 0.0
        for token in query_terms:
            frequency = frequencies[token]
            if not frequency:
                continue
            df = document_frequency[token]
            inverse_document_frequency = math.log(
                1.0 + (len(docs) - df + 0.5) / (df + 0.5)
            )
            denominator = frequency + k1 * (
                1.0 - b + b * len(doc) / average_length
            )
            score += inverse_document_frequency * frequency * (k1 + 1.0) / denominator
        scores.append(score)
    return scores


def select_chunks(
    chunks: list[str],
    query: str,
    *,
    budget_fraction: float,
    keep_head: int,
    keep_tail: int,
) -> tuple[list[int], list[float]]:
    if not 0.0 < budget_fraction <= 1.0:
        raise ValueError("budget_fraction must be in (0, 1]")
    if keep_head < 0 or keep_tail < 0:
        raise ValueError("keep_head and keep_tail must be non-negative")
    scores = bm25_scores(chunks, query)
    target = max(1, math.ceil(len(chunks) * budget_fraction))
    chosen = set(range(min(keep_head, len(chunks))))
    chosen.update(range(max(0, len(chunks) - keep_tail), len(chunks)))
    for index in sorted(range(len(chunks)), key=lambda item: (-scores[item], item)):
        if len(chosen) >= target:
            break
        chosen.add(index)
    return sorted(chosen), scores


def prompt(context: str, query: str) -> str:
    return (
        "Use only the context below. Answer the question as briefly as possible. "
        "Do not explain unless the question requires it.\n\n"
        f"CONTEXT:\n{context}\n\nQUESTION:\n{query}\n\nANSWER:"
    )


def format_query(dataset: str | None, query: str) -> str:
    """Restore task semantics that are implicit in some LongBench datasets."""
    if dataset == "passage_retrieval_en":
        return (
            "Which numbered paragraph matches the description below? "
            "Return only the identifier in the form 'Paragraph N'.\n\n"
            f"Description: {query}"
        )
    return query


def prepare_row(
    source: dict[str, Any],
    *,
    budget_fraction: float,
    target_chars: int,
    keep_head: int,
    keep_tail: int,
    clock: Callable[[], float] = time.perf_counter,
) -> dict[str, Any]:
    context = str(source["context"])
    dataset = source.get("dataset")
    query = format_query(str(dataset) if dataset is not None else None, str(source["input"]))
    selection_started = clock()
    chunks = chunk_text(context, target_chars)
    selected, scores = select_chunks(
        chunks,
        query,
        budget_fraction=budget_fraction,
        keep_head=keep_head,
        keep_tail=keep_tail,
    )
    compressed_context = "\n\n".join(chunks[index] for index in selected)
    selector_latency_ms = (clock() - selection_started) * 1000.0
    answers = list(source.get("answers") or [])
    if not answers:
        raise ValueError("LongBench row must contain at least one answer")
    return {
        "case_id": str(source.get("_id") or f"{source.get('dataset')}:{query[:48]}"),
        "id": source.get("_id"),
        "dataset": dataset,
        "query": query,
        "answers": answers,
        "expected_answer": str(answers[0]),
        "context": context,
        "compressed_context": compressed_context,
        "full_prompt": prompt(context, query),
        "compressed_prompt": prompt(compressed_context, query),
        "compression": {
            "method": "bm25_sparse_anchor_control",
            "budget_fraction": budget_fraction,
            "target_chunk_chars": target_chars,
            "chunk_count": len(chunks),
            "selected_indices": selected,
            "selected_scores": [scores[index] for index in selected],
            "original_chars": len(context),
            "retained_chars": len(compressed_context),
            "retained_fraction": len(compressed_context) / max(1, len(context)),
            "selector_latency_ms": selector_latency_ms,
        },
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["hotpotqa", "2wikimqa", "multifieldqa_en", "passage_retrieval_en"],
    )
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--count-per-dataset", type=int, default=8)
    parser.add_argument("--budget-fraction", type=float, default=0.25)
    parser.add_argument("--target-chars", type=int, default=1200)
    parser.add_argument("--keep-head", type=int, default=1)
    parser.add_argument("--keep-tail", type=int, default=1)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    rows: list[dict[str, Any]] = []
    for dataset in args.datasets:
        path = args.source_dir / f"{dataset}.jsonl"
        source_rows = [json.loads(line) for line in path.read_text().splitlines() if line]
        subset = source_rows[args.offset : args.offset + args.count_per_dataset]
        rows.extend(
            prepare_row(
                row,
                budget_fraction=args.budget_fraction,
                target_chars=args.target_chars,
                keep_head=args.keep_head,
                keep_tail=args.keep_tail,
            )
            for row in subset
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps({"rows": len(rows), "output": str(args.output)}, sort_keys=True))


if __name__ == "__main__":
    main()
