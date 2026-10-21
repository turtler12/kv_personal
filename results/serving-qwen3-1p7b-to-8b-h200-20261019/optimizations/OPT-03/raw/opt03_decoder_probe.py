#!/usr/bin/env python3
from __future__ import annotations

import json
import random
import statistics
import time
from typing import Any

from transformers import AutoTokenizer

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


class ByteLevelIncrementalDecoder:
    def __init__(self, tokenizer: Any) -> None:
        self.tokenizer = tokenizer
        self.decoder = tokenizer.backend_tokenizer.decoder
        self.special_ids = frozenset(int(value) for value in tokenizer.all_special_ids)
        self.pending_tokens: list[str] = []
        self.pending_emitted = 0
        self.decoded = ""

    def push(self, token: int) -> str:
        value = int(token)
        if value in self.special_ids:
            return ""
        piece = self.tokenizer.convert_ids_to_tokens(value)
        if not isinstance(piece, str):
            raise TypeError((value, piece))
        self.pending_tokens.append(piece)
        text = self.decoder.decode(self.pending_tokens)
        stable = text[:-1] if text.endswith("\ufffd") else text
        delta = stable[self.pending_emitted:]
        self.pending_emitted = len(stable)
        self.decoded += delta
        if not text.endswith("\ufffd"):
            self.pending_tokens.clear()
            self.pending_emitted = 0
        return delta

    def finish(self) -> str:
        text = self.decoder.decode(self.pending_tokens)
        delta = text[self.pending_emitted:]
        self.decoded += delta
        self.pending_tokens.clear()
        self.pending_emitted = 0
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
    assert tokenizer.clean_up_tokenization_spaces is False
    assert tokenizer.backend_tokenizer.decoder.__class__.__name__ == "ByteLevel"
    rng = random.Random(7)
    vocab_ids = [value for value in tokenizer.get_vocab().values() if value not in set(tokenizer.all_special_ids)]
    cases: list[tuple[str, list[int]]] = []
    texts = [
        "hello world",
        "emoji: 😀🚀🫠",
        "中文 العربية हिन्दी français café",
        "replacement: \ufffd and controls \n\t",
        "a" * 4096,
    ]
    for index, text in enumerate(texts):
        cases.append((f"encoded-{index}", tokenizer.encode(text, add_special_tokens=False)))
    for length in (1, 2, 4, 8, 16, 32, 128):
        for index in range(200):
            cases.append((f"random-{length}-{index}", [rng.choice(vocab_ids) for _ in range(length)]))
    cases.append(("specials", tokenizer.encode("before", add_special_tokens=False) + tokenizer.all_special_ids + tokenizer.encode("after", add_special_tokens=False)))

    failures = []
    max_pending = 0
    for name, ids in cases:
        reference = run(ReferenceDecoder, tokenizer, ids)
        candidate = run(ByteLevelIncrementalDecoder, tokenizer, ids)
        if reference != candidate:
            failures.append({"name": name, "ids": ids, "reference": reference, "candidate": candidate})
            if len(failures) >= 5:
                break
        probe = ByteLevelIncrementalDecoder(tokenizer)
        for value in ids:
            probe.push(value)
            max_pending = max(max_pending, len(probe.pending_tokens))

    timings: dict[str, Any] = {}
    benchmark_ids = tokenizer.encode(("The quick brown fox jumps over the lazy dog. 中文 😀 café. " * 2000), add_special_tokens=False)
    for length in (128, 512, 1024):
        ids = benchmark_ids[:length]
        row = {}
        for decoder_type in (ReferenceDecoder, ByteLevelIncrementalDecoder):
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
        row["speedup"] = row["ReferenceDecoder"]["p50_ms"] / row["ByteLevelIncrementalDecoder"]["p50_ms"]
        timings[str(length)] = row

    print(json.dumps({
        "cases": len(cases),
        "failure_count": len(failures),
        "failures": failures,
        "max_pending_tokens": max_pending,
        "timings": timings,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
