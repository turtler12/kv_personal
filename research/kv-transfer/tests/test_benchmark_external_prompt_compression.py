import argparse
import json
import threading
import time
from pathlib import Path

import pytest

import benchmark_external_prompt_compression as benchmark


def args(cases: Path) -> argparse.Namespace:
    return argparse.Namespace(
        cases=cases, compressed_field="compressed_context", compressor=None,
        endpoint="http://example.test/v1/chat/completions", model="mock-model",
        repetitions=1, output_cap=8, seed=7, run_id="test-run",
        concurrency=1,
        timeout_seconds=2.0, bearer_token=None, bearer_token_env=None,
        system_prompt="Return only the answer.",
    )


def write_cases(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def response(text: str, prompt_tokens: int, ttft_ms: float, wall_ms: float) -> dict:
    return {
        "response_text": text,
        "response_sha256": benchmark.sha256_text(text),
        "reasoning_text": "",
        "reasoning_sha256": benchmark.sha256_text(""),
        "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": 1},
        "ttft_ms": ttft_ms,
        "wall_ms": wall_ms,
        "first_answer_ms": ttft_ms,
        "sse_chunks": 2,
    }


def test_precompressed_pair_reports_usage_hashes_matches_and_summaries(tmp_path: Path) -> None:
    cases = tmp_path / "cases.jsonl"
    write_cases(cases, [{
        "case_id": "amber", "context": "long context amber " * 20,
        "compressed_context": "color amber", "query": "Color?", "expected_answer": "amber",
        "selector": {"latency_ms": 2.5},
    }])
    payloads = []

    def request(endpoint, payload, **kwargs):
        payloads.append(payload)
        is_compressed = "color amber" in payload["messages"][1]["content"]
        return response("amber", 12 if is_compressed else 100, 10 if is_compressed else 30, 20 if is_compressed else 50)

    result = benchmark.run_benchmark(args(cases), request_fn=request)
    pair = result["pairs"][0]
    assert pair["selector_latency_ms"] == 2.5
    assert pair["full"]["prompt_tokens"] == 100
    assert pair["compressed"]["response_sha256"] == benchmark.sha256_text("amber")
    assert pair["full"]["exact_expected"] is True
    assert pair["compressed"]["exact_expected"] is True
    assert pair["full_vs_compressed_agreement"] is True
    assert pair["full"]["cache_salt"] != pair["compressed"]["cache_salt"]
    assert len({payload["cache_salt"] for payload in payloads}) == 2
    assert all(payload["temperature"] == 0 and payload["max_tokens"] == 8 for payload in payloads)
    paired = result["paired_summary"]
    assert paired["compressed_minus_full"]["prompt_tokens"]["mean"] == -88
    assert paired["compressed_over_full"]["ttft_ms"]["mean"] == pytest.approx(1 / 3)
    assert paired["compressed_over_full"]["effective_ttft_ms"]["mean"] == pytest.approx(12.5 / 30)
    assert paired["both_exact_expected_count"] == 1
    assert paired["full_contains_reference_count"] == 1
    assert paired["compressed_contains_reference_count"] == 1
    assert paired["full_token_f1"]["mean"] == 1
    assert paired["compressed_token_f1"]["mean"] == 1


def test_normalized_quality_accepts_any_reference_and_scores_partial_overlap(tmp_path: Path) -> None:
    cases = tmp_path / "cases.jsonl"
    write_cases(cases, [{
        "dataset": "qa", "context": "full", "compressed_context": "short", "query": "Q?",
        "expected_answer": "The Golden Gate Bridge", "answers": ["The Golden Gate Bridge", "Golden Gate"],
    }])

    def request(endpoint, payload, **kwargs):
        compressed = "Context:\nshort\n" in payload["messages"][1]["content"]
        return response("It was GOLDEN GATE." if compressed else "Golden Gate Bridge", 4, 2, 3)

    result = benchmark.run_benchmark(args(cases), request_fn=request)
    pair = result["pairs"][0]
    assert pair["references"] == ["The Golden Gate Bridge", "Golden Gate"]
    assert pair["full"]["contains_reference"] is True
    assert pair["full"]["token_f1"] == 1
    assert pair["compressed"]["contains_reference"] is True
    assert pair["compressed"]["token_f1"] == pytest.approx(2 / 3)


def test_callable_selector_latency_and_disagreement(tmp_path: Path) -> None:
    cases = tmp_path / "cases.jsonl"
    write_cases(cases, [{"context": "full", "query": "Q?", "expected_answer": "right"}])
    ticks = iter([4.0, 4.025])
    seen = []

    def compressor(context, query, case):
        seen.append((context, query, case["case_id"]))
        return "compressed"

    def request(endpoint, payload, **kwargs):
        compressed = "Context:\ncompressed\n" in payload["messages"][1]["content"]
        return response("wrong" if compressed else "right", 4 if compressed else 9, 2, 3)

    result = benchmark.run_benchmark(args(cases), request_fn=request, compressor=compressor, clock=lambda: next(ticks))
    pair = result["pairs"][0]
    assert seen == [("full", "Q?", "0")]
    assert pair["selector_latency_ms"] == pytest.approx(25)
    assert pair["full"]["exact_expected"] is True
    assert pair["compressed"]["exact_expected"] is False
    assert pair["full_vs_compressed_agreement"] is False


def test_request_failure_remains_in_pair(tmp_path: Path) -> None:
    cases = tmp_path / "cases.jsonl"
    write_cases(cases, [{
        "context": "full", "compressed_context": "short", "query": "Q?", "expected_answer": "A",
    }])
    calls = 0

    def request(endpoint, payload, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise TimeoutError("mock timeout")
        return response("A", 10, 4, 8)

    result = benchmark.run_benchmark(args(cases), request_fn=request)
    assert result["pairs"][0]["compressed"]["error"] == {"type": "TimeoutError", "message": "mock timeout"}
    assert result["paired_summary"]["successful_pair_count"] == 0


def test_concurrency_batches_each_repetition_without_mixing_arms(tmp_path: Path) -> None:
    cases = tmp_path / "cases.jsonl"
    write_cases(cases, [
        {"case_id": str(index), "context": f"full-{index}", "compressed_context": f"short-{index}",
         "query": "Q?", "expected_answer": "A"}
        for index in range(3)
    ])
    options = args(cases)
    options.concurrency = 2
    options.repetitions = 2
    lock = threading.Lock()
    active = 0
    max_active = 0
    arm_sequence = []

    def request(endpoint, payload, **kwargs):
        nonlocal active, max_active
        arm = "compressed" if "Context:\nshort-" in payload["messages"][1]["content"] else "full"
        with lock:
            arm_sequence.append(arm)
            active += 1
            max_active = max(max_active, active)
        time.sleep(0.01)
        with lock:
            active -= 1
        return response("A", 10, 4, 8)

    result = benchmark.run_benchmark(options, request_fn=request)

    assert result["configuration"]["concurrency"] == 2
    assert max_active == 2
    assert arm_sequence == ["full"] * 3 + ["compressed"] * 3 + ["full"] * 3 + ["compressed"] * 3
    assert [(pair["repetition"], pair["case_id"]) for pair in result["pairs"]] == [
        (repetition, str(index)) for repetition in range(2) for index in range(3)
    ]


def test_concurrent_failures_remain_attached_to_their_pairs(tmp_path: Path) -> None:
    cases = tmp_path / "cases.jsonl"
    write_cases(cases, [
        {"case_id": str(index), "context": f"full-{index}", "compressed_context": f"short-{index}",
         "query": "Q?", "expected_answer": "A"}
        for index in range(3)
    ])
    options = args(cases)
    options.concurrency = 3

    def request(endpoint, payload, **kwargs):
        content = payload["messages"][1]["content"]
        if "Context:\nfull-1\n" in content:
            raise TimeoutError("full-1 failed")
        if "Context:\nshort-2\n" in content:
            raise RuntimeError("short-2 failed")
        return response("A", 10, 4, 8)

    result = benchmark.run_benchmark(options, request_fn=request)

    assert len(result["pairs"]) == 3
    assert result["pairs"][1]["full"]["error"] == {"type": "TimeoutError", "message": "full-1 failed"}
    assert result["pairs"][2]["compressed"]["error"] == {"type": "RuntimeError", "message": "short-2 failed"}
    assert result["pairs"][0]["full"]["ok"] and result["pairs"][0]["compressed"]["ok"]
    assert result["paired_summary"]["pair_count"] == 3
    assert result["paired_summary"]["successful_pair_count"] == 1


def test_cli_rejects_nonpositive_concurrency(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="concurrency"):
        benchmark.main([
            "--cases", str(tmp_path / "unused.jsonl"),
            "--output", str(tmp_path / "unused.json"),
            "--concurrency", "0",
        ])


def test_load_cases_rejects_missing_required_field(tmp_path: Path) -> None:
    cases = tmp_path / "cases.jsonl"
    write_cases(cases, [{"context": "x", "query": "q"}])
    with pytest.raises(ValueError, match="expected_answer"):
        benchmark.load_cases(cases, "compressed_context")
