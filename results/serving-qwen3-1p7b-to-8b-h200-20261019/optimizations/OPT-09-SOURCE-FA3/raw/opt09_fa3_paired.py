#!/usr/bin/env python3
import argparse
import importlib.util
import json
import statistics
import time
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


def summary(values):
    return {
        "mean": statistics.fmean(values),
        "p50": statistics.median(values),
        "p95": sorted(values)[max(0, int(0.95 * len(values)) - 1)],
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark", required=True)
    ap.add_argument("--baseline", default="http://127.0.0.1:8000/v1/chat/completions")
    ap.add_argument("--candidate", default="http://127.0.0.1:8004/v1/chat/completions")
    ap.add_argument("--production-pid", type=int, required=True)
    ap.add_argument("--pairs", type=int, default=30)
    ap.add_argument("--warmups", type=int, default=3)
    ap.add_argument("--profile", default="long_prefix")
    ap.add_argument("--max-tokens", type=int, default=1)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    bench = load_bench(args.benchmark)
    token = api_key(args.production_pid)
    payload = {
        "model": "kvt-qwen3-1.7b-to-8b",
        "messages": bench.PROFILES[args.profile],
        "max_tokens": args.max_tokens,
        "temperature": 0,
        "seed": 1,
        "stream": True,
        "stream_options": {"include_usage": True},
    }

    def issue(endpoint):
        return bench.stream_request(endpoint, payload, timeout_seconds=120.0, bearer_token=token)

    for _ in range(args.warmups):
        issue(args.baseline)
        issue(args.candidate)

    rows = []
    for index in range(args.pairs):
        order = (("baseline", args.baseline), ("candidate", args.candidate))
        if index % 2:
            order = tuple(reversed(order))
        pair = {"index": index, "order": [name for name, _ in order]}
        for name, endpoint in order:
            pair[name] = issue(endpoint)
        pair["equal"] = all(
            pair["baseline"][key] == pair["candidate"][key]
            for key in ("response_sha256", "reasoning_sha256", "usage", "sse_chunks")
        )
        pair["saved_ms"] = pair["baseline"]["ttft_ms"] - pair["candidate"]["ttft_ms"]
        rows.append(pair)

    baseline = [row["baseline"]["ttft_ms"] for row in rows]
    candidate = [row["candidate"]["ttft_ms"] for row in rows]
    saved = [row["saved_ms"] for row in rows]
    payload_out = {
        "all_equal": all(row["equal"] for row in rows),
        "pairs": len(rows),
        "baseline": summary(baseline),
        "candidate": summary(candidate),
        "paired_saved_ms": summary(saved),
        "relative_p50_improvement_pct": (statistics.median(baseline) - statistics.median(candidate)) / statistics.median(baseline) * 100.0,
        "rows": rows,
    }
    Path(args.output).write_text(json.dumps(payload_out, indent=2, sort_keys=True) + "\n")
    print(json.dumps({key: value for key, value in payload_out.items() if key != "rows"}, sort_keys=True))
    return 0 if payload_out["all_equal"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
