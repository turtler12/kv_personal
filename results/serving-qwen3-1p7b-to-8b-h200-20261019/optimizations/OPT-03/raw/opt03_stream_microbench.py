#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import io
import json
import platform
import statistics
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Callable

from transformers import AutoTokenizer

from kvt.serve import OpenAIHandler, StreamDecoder

REVISION = "b968826d9c46dd6066d109eabc6255188de91218"
MODEL = "Qwen/Qwen3-8B"
LENGTHS = (128, 512, 1024)
CORPORA = {
    "ordinary": "Latency-sensitive serving should preserve exact text while reducing repeated CPU work. ",
    "multilingual": "Hello 世界 مرحبا नमस्ते café naïve 🚀🙂 streaming UTF-8 remains exact. ",
    "code": "def decode_step(token_ids):\n    return tokenizer.decode(token_ids, skip_special_tokens=True)\n",
}


def percentile(xs: list[float], q: float) -> float:
    ys = sorted(xs)
    return ys[min(len(ys) - 1, max(0, int((len(ys) - 1) * q)))]


def measure(fn: Callable[[], object], warmups: int, reps: int) -> dict[str, float]:
    for _ in range(warmups):
        fn()
    wall = []
    cpu = []
    for _ in range(reps):
        c0 = time.process_time_ns()
        t0 = time.perf_counter_ns()
        fn()
        wall.append((time.perf_counter_ns() - t0) / 1e6)
        cpu.append((time.process_time_ns() - c0) / 1e6)
    return {
        "wall_p50_ms": statistics.median(wall),
        "wall_p95_ms": percentile(wall, 0.95),
        "wall_mean_ms": statistics.fmean(wall),
        "cpu_p50_ms": statistics.median(cpu),
        "cpu_p95_ms": percentile(cpu, 0.95),
        "cpu_mean_ms": statistics.fmean(cpu),
    }


def make_ids(tokenizer, text: str, length: int) -> list[int]:
    base = tokenizer.encode(text, add_special_tokens=False)
    if not base:
        raise RuntimeError("empty tokenized corpus")
    return (base * ((length + len(base) - 1) // len(base)))[:length]


def full_prefix_decode(tokenizer, ids: list[int]) -> str:
    text = ""
    for end in range(1, len(ids) + 1):
        text = tokenizer.decode(ids[:end], skip_special_tokens=True)
    return text


def stream_decode(tokenizer, ids: list[int]) -> tuple[str, list[str]]:
    decoder = StreamDecoder(tokenizer)
    deltas = []
    for token in ids:
        delta = decoder.push(token)
        if delta:
            deltas.append(delta)
    final = decoder.finish()
    if final:
        deltas.append(final)
    return decoder.decoded, deltas


def sse_write(deltas: list[str]) -> tuple[int, str]:
    handler = SimpleNamespace(wfile=io.BytesIO())
    request_id = "chatcmpl-opt03"
    for delta in deltas:
        payload = OpenAIHandler._chunk(
            request_id=request_id,
            created=0,
            model="kvt-qwen3-1.7b-to-8b",
            delta={"content": delta},
            finish_reason=None,
            fingerprint="kvt-b77057a5a59c",
        )
        OpenAIHandler._write_sse(handler, payload)
    data = handler.wfile.getvalue()
    return len(data), hashlib.sha256(data).hexdigest()


def combined(tokenizer, ids: list[int]) -> tuple[str, int]:
    handler = SimpleNamespace(wfile=io.BytesIO())
    decoder = StreamDecoder(tokenizer)
    for token in ids:
        delta = decoder.push(token)
        if delta:
            OpenAIHandler._write_sse(
                handler,
                OpenAIHandler._chunk(
                    request_id="chatcmpl-opt03",
                    created=0,
                    model="kvt-qwen3-1.7b-to-8b",
                    delta={"content": delta},
                    finish_reason=None,
                    fingerprint="kvt-b77057a5a59c",
                ),
            )
    final = decoder.finish()
    if final:
        OpenAIHandler._write_sse(
            handler,
            OpenAIHandler._chunk(
                request_id="chatcmpl-opt03",
                created=0,
                model="kvt-qwen3-1.7b-to-8b",
                delta={"content": final},
                finish_reason=None,
                fingerprint="kvt-b77057a5a59c",
            ),
        )
    return decoder.decoded, len(handler.wfile.getvalue())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reps", type=int, default=25)
    parser.add_argument("--warmups", type=int, default=5)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, local_files_only=True)
    rows = []
    for corpus_name, seed_text in CORPORA.items():
        for length in LENGTHS:
            ids = make_ids(tokenizer, seed_text, length)
            expected = tokenizer.decode(ids, skip_special_tokens=True)
            streamed, deltas = stream_decode(tokenizer, ids)
            assert streamed == expected
            assert "".join(deltas) == expected
            sse_bytes, sse_hash = sse_write(deltas)
            combined_text, combined_bytes = combined(tokenizer, ids)
            assert combined_text == expected and combined_bytes == sse_bytes

            operations = {
                "one_shot_decode": lambda ids=ids: tokenizer.decode(ids, skip_special_tokens=True),
                "full_prefix_decode": lambda ids=ids: full_prefix_decode(tokenizer, ids),
                "stream_decoder": lambda ids=ids: stream_decode(tokenizer, ids),
                "sse_only": lambda deltas=deltas: sse_write(deltas),
                "combined_current": lambda ids=ids: combined(tokenizer, ids),
            }
            metrics = {name: measure(fn, args.warmups, args.reps) for name, fn in operations.items()}
            rows.append({
                "corpus": corpus_name,
                "tokens": length,
                "decoded_utf8_bytes": len(expected.encode("utf-8")),
                "nonempty_deltas": len(deltas),
                "sse_bytes": sse_bytes,
                "sse_sha256": sse_hash,
                "metrics": metrics,
            })
            print(corpus_name, length, json.dumps({k: round(v["cpu_p50_ms"], 3) for k, v in metrics.items()}, sort_keys=True), flush=True)

    result = {
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "processor": platform.processor(),
            "model": MODEL,
            "revision": REVISION,
            "tokenizer_class": type(tokenizer).__name__,
            "transformers": __import__("transformers").__version__,
            "tokenizers": __import__("tokenizers").__version__,
        },
        "protocol": {"warmups": args.warmups, "repetitions": args.reps, "lengths": list(LENGTHS), "corpora": list(CORPORA)},
        "rows": rows,
    }
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
