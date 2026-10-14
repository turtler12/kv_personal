"""Paired full-HTTP benchmark for a running sparse-context endpoint."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
import time
from urllib.request import Request, urlopen


def _request(url: str, payload: dict[str, object], api_key: str | None) -> tuple[dict[str, object], float]:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = "Bearer " + api_key
    started = time.perf_counter()
    with urlopen(
        Request(url, data=json.dumps(payload).encode(), headers=headers),
        timeout=1800,
    ) as response:
        result = json.loads(response.read())
    return result, (time.perf_counter() - started) * 1000.0


def _get_json(url: str, api_key: str | None) -> dict[str, object]:
    headers = {"Authorization": "Bearer " + api_key} if api_key else {}
    with urlopen(Request(url, headers=headers), timeout=30) as response:
        result = json.loads(response.read())
    if not isinstance(result, dict):
        raise ValueError("health response must be a JSON object")
    return result


def _correctness(expected: object, answer: object) -> bool | None:
    if expected is None:
        return None
    return str(expected).lower() in str(answer).lower()


def _mode_order(case_index: int, repetition: int) -> tuple[str, str]:
    if case_index < 0 or repetition < 0:
        raise ValueError("case_index and repetition must be non-negative")
    if (case_index + repetition) % 2 == 0:
        return ("native", "optimized")
    return ("optimized", "native")


def _smoke_case() -> dict[str, object]:
    filler = "The archive contains routine operational notes with no deadlines. "
    context = filler * 1200
    context += "The cancellation deadline is October 31, 2031. "
    context += filler * 1200
    return {
        "id": "document-qa-smoke",
        "context": context,
        "query": "What is the cancellation deadline?",
        "expected_contains": "October 31, 2031",
        "category": "Single-Document QA",
    }


def _load_cases(path: Path | None) -> list[dict[str, object]]:
    if path is None:
        return [_smoke_case()]
    rows = []
    for line in path.read_text().splitlines():
        if line.strip():
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError("each JSONL case must be an object")
            rows.append(row)
    if not rows:
        raise ValueError("cases file is empty")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8782/v1/chat/completions")
    parser.add_argument("--cases", type=Path)
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--max-tokens", type=int, default=32)
    parser.add_argument("--api-key")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.repetitions <= 0:
        parser.error("--repetitions must be positive")
    if args.warmups < 0:
        parser.error("--warmups must be non-negative")
    cases = _load_cases(args.cases)
    health_url = args.url.rsplit("/v1/chat/completions", 1)[0] + "/health"
    model_identity = _get_json(health_url, args.api_key)
    rows: list[dict[str, object]] = []
    warmup_rows: list[dict[str, object]] = []
    for case_index, case in enumerate(cases):
        for repetition in range(args.warmups + args.repetitions):
            modes = _mode_order(case_index, repetition)
            for mode in modes:
                payload = {
                    "context": case["context"],
                    "messages": [{"role": "user", "content": case["query"]}],
                    "mode": mode,
                    "max_tokens": args.max_tokens,
                }
                if case.get("category") is not None:
                    payload["category"] = case["category"]
                if case.get("choices") is not None:
                    payload["choices"] = case["choices"]
                response, elapsed = _request(args.url, payload, args.api_key)
                answer = response["choices"][0]["message"]["content"]
                expected = case.get("expected_contains")
                metadata = response["onetriangle"]
                row = (
                    {
                        "case_id": case.get("id", "unknown"),
                        "repetition": repetition,
                        "mode": mode,
                        "http_ms": elapsed,
                        "answer": answer,
                        "expected_contains": expected,
                        "correct": _correctness(expected, answer),
                        "finish_reason": response["choices"][0]["finish_reason"],
                        "truncated": metadata["truncated"],
                        "selected_token_count": metadata["selected_token_count"],
                        "selected_positions": metadata["selected_positions"],
                        "selected_positions_sha256": metadata["selected_positions_sha256"],
                        "phase_timings_ms": metadata["phase_timings_ms"],
                        "full_response": response,
                    }
                )
                if repetition < args.warmups:
                    row["warmup"] = True
                    warmup_rows.append(row)
                else:
                    row["warmup"] = False
                    row["repetition"] = repetition - args.warmups
                    rows.append(row)
    medians = {
        mode: statistics.median(
            float(row["http_ms"]) for row in rows if row["mode"] == mode
        )
        for mode in ("native", "optimized")
    }
    result = {
        "schema_version": "onetriangle-sparse-context-http-benchmark/v1",
        "scope": "paired sequential full HTTP request latency with both models resident; no concurrency or billing claim",
        "case_count": len(cases),
        "model_identity": model_identity,
        "warmups_per_mode_per_case": args.warmups,
        "repetitions": args.repetitions,
        "warmup_rows": warmup_rows,
        "rows": rows,
        "labeled_row_count": sum(row["correct"] is not None for row in rows),
        "labeled_correct_count": sum(row["correct"] is True for row in rows),
        "median_http_ms": medians,
        "native_over_optimized_ratio": medians["native"] / medians["optimized"],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({key: result[key] for key in ("case_count", "median_http_ms", "native_over_optimized_ratio")}, indent=2))


if __name__ == "__main__":
    main()
