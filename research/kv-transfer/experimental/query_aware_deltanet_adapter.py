#!/usr/bin/env python3
"""Train and run the query-aware DeltaNet selector on LongBench JSONL.

Text is chunked with character spans derived from whitespace tokens. The model still
uses its deterministic hashed token IDs, while inference returns the corresponding
original text spans rather than attempting to decode those lossy IDs.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

import torch

from experimental.query_aware_deltanet_selector import QueryAwareDeltaNetSelector, SelectorConfig
from prepare_deepseek_longbench_compression import bm25_scores


@dataclass(frozen=True)
class AdapterConfig:
    budget_fraction: float = 0.25
    head_chunks: int = 1
    tail_chunks: int = 1
    bm25_weight: float = 0.0


@dataclass
class TextSelection:
    text: str
    selected_indices: list[int]
    scores: list[float]
    selector_latency_ms: float
    chunk_count: int


def text_chunks(text: str, chunk_tokens: int) -> list[str]:
    """Split on token counts while retaining every original character."""
    if chunk_tokens < 1:
        raise ValueError("chunk_tokens must be positive")
    matches = list(re.finditer(r"\S+", text))
    if not matches:
        return [text] if text else []
    starts = [0] + [matches[i].start() for i in range(chunk_tokens, len(matches), chunk_tokens)]
    return [text[start : starts[i + 1] if i + 1 < len(starts) else len(text)] for i, start in enumerate(starts)]


def answer_chunk_targets(chunks: list[str], answers: Iterable[Any]) -> list[int]:
    """Return chunks containing at least one non-empty answer, case-insensitively."""
    needles = [str(answer).strip().casefold() for answer in answers if str(answer).strip()]
    return [index for index, chunk in enumerate(chunks) if any(answer in chunk.casefold() for answer in needles)]


class LongBenchDeltaNetAdapter:
    def __init__(self, selector: QueryAwareDeltaNetSelector, config: AdapterConfig = AdapterConfig()):
        if not 0.0 < config.budget_fraction <= 1.0:
            raise ValueError("budget_fraction must be in (0, 1]")
        if config.head_chunks < 0 or config.tail_chunks < 0:
            raise ValueError("forced chunk counts must be non-negative")
        if not 0.0 <= config.bm25_weight <= 1.0:
            raise ValueError("bm25_weight must be in [0, 1]")
        self.selector = selector
        self.config = config

    def select(self, context: str, query: str) -> TextSelection:
        chunks = text_chunks(context, self.selector.config.chunk_size)
        started = time.perf_counter()
        if not chunks:
            return TextSelection("", [], [], (time.perf_counter() - started) * 1000.0, 0)
        if not context.split():
            return TextSelection(context, [0], [0.0], (time.perf_counter() - started) * 1000.0, 1)
        scores, _ = self.selector.score(context, query)
        deltanet_values = scores.detach().cpu().tolist()
        if self.config.bm25_weight:
            lexical_values = bm25_scores(chunks, query)

            def rank_normalize(values: list[float]) -> list[float]:
                order = sorted(range(len(values)), key=lambda index: (values[index], -index))
                denominator = max(1, len(values) - 1)
                normalized = [0.0] * len(values)
                for rank, index in enumerate(order):
                    normalized[index] = rank / denominator
                return normalized

            deltanet_ranks = rank_normalize(deltanet_values)
            lexical_ranks = rank_normalize(lexical_values)
            weight = self.config.bm25_weight
            values = [
                (1.0 - weight) * delta + weight * lexical
                for delta, lexical in zip(deltanet_ranks, lexical_ranks)
            ]
        else:
            values = deltanet_values
        target = max(1, math.ceil(len(chunks) * self.config.budget_fraction))
        forced = set(range(min(self.config.head_chunks, len(chunks))))
        forced.update(range(max(0, len(chunks) - self.config.tail_chunks), len(chunks)))
        # Forced chunks may exceed the nominal budget and are never discarded.
        for index in sorted(range(len(chunks)), key=lambda item: (-values[item], item)):
            if len(forced) >= target:
                break
            forced.add(index)
        selected = sorted(forced)
        elapsed = (time.perf_counter() - started) * 1000.0
        return TextSelection("".join(chunks[index] for index in selected), selected, values, elapsed, len(chunks))

    def __call__(self, context: str, query: str, case: dict[str, Any] | None = None) -> str:
        return self.select(context, query).text

    @classmethod
    def load(cls, path: str | Path, *, budget_fraction: float | None = None,
             head_chunks: int | None = None, tail_chunks: int | None = None,
             bm25_weight: float | None = None) -> "LongBenchDeltaNetAdapter":
        try:
            payload = torch.load(path, map_location="cpu", weights_only=True)
        except TypeError:
            payload = torch.load(path, map_location="cpu")
        selector = QueryAwareDeltaNetSelector(SelectorConfig(**payload["config"]))
        selector.load_state_dict(payload["state_dict"])
        selector.eval()
        saved = AdapterConfig(**payload.get("adapter_config", {}))
        return cls(selector, AdapterConfig(
            saved.budget_fraction if budget_fraction is None else budget_fraction,
            saved.head_chunks if head_chunks is None else head_chunks,
            saved.tail_chunks if tail_chunks is None else tail_chunks,
            saved.bm25_weight if bm25_weight is None else bm25_weight,
        ))


_CACHED_CALLABLE: tuple[str, LongBenchDeltaNetAdapter] | None = None


def compress_context(context: str, query: str, case: dict[str, Any] | None = None) -> str:
    """Benchmark MODULE:CALLABLE entry point configured through environment variables."""
    global _CACHED_CALLABLE
    checkpoint = os.environ.get("DELTANET_SELECTOR_CHECKPOINT")
    if not checkpoint:
        raise RuntimeError("set DELTANET_SELECTOR_CHECKPOINT before using compress_context")
    key = "|".join((checkpoint, os.environ.get("DELTANET_BUDGET_FRACTION", ""),
                    os.environ.get("DELTANET_HEAD_CHUNKS", ""), os.environ.get("DELTANET_TAIL_CHUNKS", ""),
                    os.environ.get("DELTANET_BM25_WEIGHT", "")))
    if _CACHED_CALLABLE is None or _CACHED_CALLABLE[0] != key:
        optional = lambda name, cast: cast(os.environ[name]) if name in os.environ else None
        _CACHED_CALLABLE = (key, LongBenchDeltaNetAdapter.load(
            checkpoint, budget_fraction=optional("DELTANET_BUDGET_FRACTION", float),
            head_chunks=optional("DELTANET_HEAD_CHUNKS", int), tail_chunks=optional("DELTANET_TAIL_CHUNKS", int),
            bm25_weight=optional("DELTANET_BM25_WEIGHT", float)))
    return _CACHED_CALLABLE[1](context, query, case)


def read_rows(path: Path, offset: int, count: int | None) -> list[dict[str, Any]]:
    if offset < 0 or count is not None and count < 0:
        raise ValueError("offset and count must be non-negative")
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return rows[offset : None if count is None else offset + count]


def _fields(row: dict[str, Any]) -> tuple[str, str, list[Any]]:
    context = row.get("context")
    query = row.get("input", row.get("query"))
    answers = row.get("answers") or ([row["expected_answer"]] if "expected_answer" in row else [])
    if not isinstance(context, str) or not isinstance(query, str) or not answers:
        raise ValueError("each row needs string context, input/query, and non-empty answers")
    return context, query, list(answers)


def train(selector: QueryAwareDeltaNetSelector, rows: list[dict[str, Any]], *, epochs: int,
          learning_rate: float) -> dict[str, Any]:
    optimizer = torch.optim.Adam(selector.parameters(), lr=learning_rate)
    used = skipped = 0
    losses: list[float] = []
    selector.train()
    for _ in range(epochs):
        for row in rows:
            context, query, answers = _fields(row)
            chunks = text_chunks(context, selector.config.chunk_size)
            targets = answer_chunk_targets(chunks, answers)
            if not targets:
                skipped += 1
                continue
            scores, _ = selector.score(context, query)
            labels = torch.zeros_like(scores)
            labels[targets] = 1.0
            loss = torch.nn.functional.binary_cross_entropy_with_logits(scores, labels)
            optimizer.zero_grad(); loss.backward(); optimizer.step()
            losses.append(float(loss.detach())); used += 1
    selector.eval()
    return {"examples_used": used, "examples_without_answer_chunk": skipped,
            "mean_loss": sum(losses) / len(losses) if losses else None}


def evaluate(adapter: LongBenchDeltaNetAdapter, rows: list[dict[str, Any]]) -> dict[str, Any]:
    hits = eligible = 0
    for row in rows:
        context, query, answers = _fields(row)
        targets = answer_chunk_targets(text_chunks(context, adapter.selector.config.chunk_size), answers)
        if targets:
            eligible += 1
            hits += bool(set(targets) & set(adapter.select(context, query).selected_indices))
    return {"eligible_rows": eligible, "answer_chunk_recall": hits / eligible if eligible else None}


def save_checkpoint(path: Path, selector: QueryAwareDeltaNetSelector, config: AdapterConfig) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"config": asdict(selector.config), "state_dict": selector.state_dict(),
                "adapter_config": asdict(config)}, path)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    training = sub.add_parser("train")
    training.add_argument("--source", type=Path, required=True); training.add_argument("--checkpoint", type=Path, required=True)
    training.add_argument("--train-offset", type=int, default=0); training.add_argument("--train-count", type=int, required=True)
    training.add_argument("--heldout-offset", type=int, required=True); training.add_argument("--heldout-count", type=int, required=True)
    training.add_argument("--epochs", type=int, default=1); training.add_argument("--learning-rate", type=float, default=3e-3)
    training.add_argument("--chunk-tokens", type=int, default=64); training.add_argument("--model-dim", type=int, default=32)
    for target in (training,):
        target.add_argument("--budget-fraction", type=float, default=.25); target.add_argument("--head-chunks", type=int, default=1); target.add_argument("--tail-chunks", type=int, default=1)
        target.add_argument("--bm25-weight", type=float, default=0.0)
    compression = sub.add_parser("compress")
    compression.add_argument("--source", type=Path, required=True); compression.add_argument("--output", type=Path, required=True)
    compression.add_argument("--checkpoint", type=Path, required=True); compression.add_argument("--offset", type=int, default=0); compression.add_argument("--count", type=int)
    compression.add_argument("--budget-fraction", type=float); compression.add_argument("--head-chunks", type=int); compression.add_argument("--tail-chunks", type=int)
    compression.add_argument("--bm25-weight", type=float)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.command == "train":
        train_range = range(args.train_offset, args.train_offset + args.train_count)
        heldout_range = range(args.heldout_offset, args.heldout_offset + args.heldout_count)
        if max(train_range.start, heldout_range.start) < min(train_range.stop, heldout_range.stop):
            raise ValueError("training and held-out offset ranges overlap")
        config = AdapterConfig(args.budget_fraction, args.head_chunks, args.tail_chunks, args.bm25_weight)
        selector = QueryAwareDeltaNetSelector(SelectorConfig(model_dim=args.model_dim, chunk_size=args.chunk_tokens))
        metrics = train(selector, read_rows(args.source, args.train_offset, args.train_count), epochs=args.epochs, learning_rate=args.learning_rate)
        adapter = LongBenchDeltaNetAdapter(selector, config)
        metrics["heldout"] = evaluate(adapter, read_rows(args.source, args.heldout_offset, args.heldout_count))
        save_checkpoint(args.checkpoint, selector, config); print(json.dumps(metrics, sort_keys=True))
    else:
        adapter = LongBenchDeltaNetAdapter.load(args.checkpoint, budget_fraction=args.budget_fraction,
                                                head_chunks=args.head_chunks, tail_chunks=args.tail_chunks,
                                                bm25_weight=args.bm25_weight)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", encoding="utf-8") as output:
            for row in read_rows(args.source, args.offset, args.count):
                context, query, _ = _fields(row); result = adapter.select(context, query)
                record = dict(row); record["compressed_context"] = result.text
                record["selector"] = {"latency_ms": result.selector_latency_ms, "selected_indices": result.selected_indices,
                                      "chunk_count": result.chunk_count, "budget_fraction": adapter.config.budget_fraction,
                                      "bm25_weight": adapter.config.bm25_weight}
                output.write(json.dumps(record, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
