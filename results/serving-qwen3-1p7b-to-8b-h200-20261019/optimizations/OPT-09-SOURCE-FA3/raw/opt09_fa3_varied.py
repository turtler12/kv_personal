#!/usr/bin/env python3
import argparse
import importlib.util
import json
import statistics
from pathlib import Path


def load_bench(path: str):
    spec = importlib.util.spec_from_file_location("benchmark_openai_sse", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def api_key(pid: int) -> str | None:
    for item in Path(f"/proc/{pid}/environ").read_bytes().split(b"\0"):
        if item.startswith(b"KVT_API_KEY="):
            return item.split(b"=", 1)[1].decode()
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark", required=True)
    ap.add_argument("--production-pid", type=int, required=True)
    ap.add_argument("--repeats", default="620,700,780,900,1024,1150,1280,1450,1600")
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    bench = load_bench(args.benchmark)
    token = api_key(args.production_pid)
    endpoints = {
        "baseline": "http://127.0.0.1:8000/v1/chat/completions",
        "candidate": "http://127.0.0.1:8004/v1/chat/completions",
    }
    colors = ["amber", "violet", "cobalt", "scarlet"]
    repeats = [int(value) for value in args.repeats.split(",")]
    rows = []
    for index, repeat in enumerate(repeats):
        color = colors[index % len(colors)]
        messages = [
            {"role": "system", "content": "Answer using only the supplied context, then stop."},
            {
                "role": "user",
                "content": (f"A stable verification sentence states that the color is {color}. " * repeat)
                + "\n\nWhat is the verification color? Return only the color.",
            },
        ]
        payload = {
            "model": "kvt-qwen3-1.7b-to-8b",
            "messages": messages,
            "max_tokens": 16,
            "temperature": 0,
            "seed": 1,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        row = {"index": index, "repeat": repeat, "expected": color}
        order = ("baseline", "candidate") if index % 2 == 0 else ("candidate", "baseline")
        for arm in order:
            row[arm] = bench.stream_request(endpoints[arm], payload, timeout_seconds=120.0, bearer_token=token)
        row["equal"] = all(
            row["baseline"][key] == row["candidate"][key]
            for key in ("response_sha256", "reasoning_sha256", "usage", "sse_chunks")
        )
        row["saved_ms"] = row["baseline"]["ttft_ms"] - row["candidate"]["ttft_ms"]
        rows.append(row)
    saved = [row["saved_ms"] for row in rows]
    result = {
        "all_equal": all(row["equal"] for row in rows),
        "cases": len(rows),
        "prompt_tokens": [row["baseline"]["usage"]["prompt_tokens"] for row in rows],
        "saved_ms": {
            "mean": statistics.fmean(saved),
            "p50": statistics.median(saved),
            "min": min(saved),
            "max": max(saved),
        },
        "rows": rows,
    }
    Path(args.output).write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({key: value for key, value in result.items() if key != "rows"}, sort_keys=True))
    return 0 if result["all_equal"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
