#!/usr/bin/env python3
from __future__ import annotations

import json
import random
import statistics
import time
from typing import Any

from transformers import AutoTokenizer
from kvt.serve import StreamDecoder

TOKENIZER = "/dev/shm/hf-hub/models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218"


class ReferenceDecoder:
    def __init__(self, tokenizer: Any) -> None:
        self.tokenizer = tokenizer
        self.ids: list[int] = []
        self.decoded = ""

    def push(self, token: int) -> str:
        self.ids.append(int(token))
        text = self.tokenizer.decode(self.ids, skip_special_tokens=True)
        stable = text[:-1] if text.endswith("\ufffd") else text
        delta = stable[len(self.decoded):]
        self.decoded = stable
        return delta

    def finish(self) -> str:
        text = self.tokenizer.decode(self.ids, skip_special_tokens=True)
        delta = text[len(self.decoded):]
        self.decoded = text
        return delta


def run(decoder_type: type, tokenizer: Any, ids: list[int]) -> tuple[list[str], str]:
    decoder = decoder_type(tokenizer)
    deltas = [decoder.push(value) for value in ids]
    deltas.append(decoder.finish())
    return deltas, decoder.decoded


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int((len(ordered) - 1) * fraction))]


def main() -> None:
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER, local_files_only=True)
    rng = random.Random(7)
    special_ids = set(tokenizer.all_special_ids)
    vocab_ids = [value for value in tokenizer.get_vocab().values() if value not in special_ids]
    cases: list[tuple[str, list[int]]] = []
    for index, text in enumerate([
        "hello world",
        "emoji: 😀🚀🫠",
        "中文 العربية हिन्दी français café",
        "replacement: \ufffd and controls \n\t",
        "a" * 4096,
    ]):
        cases.append((f"encoded-{index}", tokenizer.encode(text, add_special_tokens=False)))
    for length in (1, 2, 4, 8, 16, 32, 128):
        for index in range(200):
            cases.append((f"random-{length}-{index}", [rng.choice(vocab_ids) for _ in range(length)]))
    cases.append(("specials", tokenizer.encode("before", add_special_tokens=False) + tokenizer.all_special_ids + tokenizer.encode("after", add_special_tokens=False)))

    failures = []
    for name, ids in cases:
        reference = run(ReferenceDecoder, tokenizer, ids)
        candidate = run(StreamDecoder, tokenizer, ids)
        if reference != candidate:
            failures.append({"name": name, "ids": ids, "reference": reference, "candidate": candidate})
            if len(failures) >= 5:
                break

    timings: dict[str, Any] = {}
    benchmark_ids = tokenizer.encode(("The quick brown fox jumps over the lazy dog. 中文 😀 café. " * 2000), add_special_tokens=False)
    for length in (128, 512, 1024):
        ids = benchmark_ids[:length]
        row = {}
        for decoder_type in (ReferenceDecoder, StreamDecoder):
            samples = []
            for _ in range(30):
                started = time.perf_counter()
                run(decoder_type, tokenizer, ids)
                samples.append((time.perf_counter() - started) * 1000.0)
            row[decoder_type.__name__] = {
                "p50_ms": statistics.median(samples),
                "p95_ms": percentile(samples, 0.95),
                "mean_ms": statistics.mean(samples),
            }
        row["speedup"] = row["ReferenceDecoder"]["p50_ms"] / row["StreamDecoder"]["p50_ms"]
        timings[str(length)] = row

    print(json.dumps({
        "candidate_commit": "7fd68a14",
        "cases": len(cases),
        "failure_count": len(failures),
        "failures": failures,
        "timings": timings,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
