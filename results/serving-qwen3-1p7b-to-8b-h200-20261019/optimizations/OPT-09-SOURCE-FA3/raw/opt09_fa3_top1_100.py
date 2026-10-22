#!/usr/bin/env python3
import argparse
import importlib.util
import json
import random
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
    ap.add_argument("--cases", type=int, default=100)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    bench = load_bench(args.benchmark)
    token = api_key(args.production_pid)
    endpoints = {
        "baseline": "http://127.0.0.1:8000/v1/chat/completions",
        "candidate": "http://127.0.0.1:8004/v1/chat/completions",
    }
    rng = random.Random(1708)
    colors = ["amber", "violet", "cobalt", "scarlet", "cerulean", "saffron", "indigo", "crimson"]
    nouns = ["harbor", "falcon", "cedar", "quartz", "raven", "comet", "willow", "canyon"]
    rows = []
    for index in range(args.cases):
        repeat = rng.randint(760, 2700)
        color = colors[index % len(colors)]
        noun = nouns[(index * 3) % len(nouns)]
        messages = [
            {"role": "system", "content": "Answer using only the supplied context. Return the requested two words and stop."},
            {
                "role": "user",
                "content": (f"Verification record {index} states that the color is {color} and the object is {noun}. " * repeat)
                + "\n\nReturn the verification color and object, separated by one space.",
            },
        ]
        payload = {
            "model": "kvt-qwen3-1.7b-to-8b",
            "messages": messages,
            "max_tokens": 8,
            "temperature": 0,
            "seed": 1,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        row = {"index": index, "repeat": repeat, "expected": f"{color} {noun}"}
        order = ("baseline", "candidate") if index % 2 == 0 else ("candidate", "baseline")
        try:
            for arm in order:
                row[arm] = bench.stream_request(endpoints[arm], payload, timeout_seconds=120.0, bearer_token=token)
        except RuntimeError as exc:
            if "context_length_exceeded" in str(exc):
                row["skipped"] = "context_length_exceeded"
                rows.append(row)
                continue
            raise
        row["equal"] = all(
            row["baseline"][key] == row["candidate"][key]
            for key in ("response_sha256", "reasoning_sha256", "usage", "sse_chunks")
        )
        row["saved_ms"] = row["baseline"]["ttft_ms"] - row["candidate"]["ttft_ms"]
        rows.append(row)
        print(f"JCODE_PROGRESS {json.dumps({'current': index + 1, 'total': args.cases, 'unit': 'cases'})}", flush=True)
    valid = [row for row in rows if "equal" in row]
    mismatches = [row["index"] for row in valid if not row["equal"]]
    result = {
        "requested_cases": args.cases,
        "valid_cases": len(valid),
        "skipped_cases": len(rows) - len(valid),
        "mismatch_count": len(mismatches),
        "mismatch_indices": mismatches,
        "all_equal": not mismatches,
        "prompt_token_min": min(row["baseline"]["usage"]["prompt_tokens"] for row in valid),
        "prompt_token_max": max(row["baseline"]["usage"]["prompt_tokens"] for row in valid),
        "rows": rows,
    }
    Path(args.output).write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({key: value for key, value in result.items() if key != "rows"}, sort_keys=True))
    return 0 if result["all_equal"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
