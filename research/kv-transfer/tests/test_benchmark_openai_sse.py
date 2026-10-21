import argparse
import importlib.util
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

MODULE_PATH = Path(__file__).parents[1] / "benchmark_openai_sse.py"
SPEC = importlib.util.spec_from_file_location("benchmark_openai_sse", MODULE_PATH)
assert SPEC and SPEC.loader
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class Handler(BaseHTTPRequestHandler):
    requests = []

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        type(self).requests.append(
            (
                self.headers.get("Authorization"),
                body,
                self.headers.get("X-data-parallel-rank"),
            )
        )
        if body["model"] == "fail":
            self.send_response(503)
            self.end_headers()
            self.wfile.write(b"unavailable")
            return
        events = [
            {"id": "resp-test", "choices": [{"delta": {"role": "assistant"}}]},
            {"id": "resp-test", "choices": [{"delta": {"reasoning_content": "brief "}}]},
            {"id": "resp-test", "choices": [{"delta": {"content": "Prefix "}}]},
            {"id": "resp-test", "choices": [{"delta": {"content": "reuse."}}]},
            {"id": "resp-test", "choices": [], "usage": {"prompt_tokens": 12, "completion_tokens": 4, "total_tokens": 16}},
        ]
        encoded = "".join(f"data: {json.dumps(event)}\n\n" for event in events) + "data: [DONE]\n\n"
        data = encoded.encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, format, *args):
        pass


@pytest.fixture
def server():
    Handler.requests = []
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{httpd.server_port}/v1/chat/completions"
    httpd.shutdown()
    thread.join()


def args(endpoint, **overrides):
    values = dict(
        endpoint=endpoint,
        model="test-model",
        profile="chat",
        concurrency=2,
        repetitions=2,
        output_cap=8,
        seed=7,
        cache_behavior="reuse",
        timeout_seconds=2.0,
        bearer_token="secret",
        bearer_token_env="",
    )
    values.update(overrides)
    return argparse.Namespace(**values)


def test_stream_request_captures_metrics_usage_hashes_and_auth(server):
    result = MODULE.stream_request(
        server,
        {"model": "test-model", "stream": True},
        timeout_seconds=2,
        bearer_token="secret",
    )
    assert result["response_text"] == "Prefix reuse."
    assert result["reasoning_text"] == "brief "
    assert result["usage"]["completion_tokens"] == 4
    assert result["first_answer_ms"] >= result["ttft_ms"]
    assert result["wall_ms"] >= result["first_answer_ms"]
    assert result["decode_tokens_per_second_after_first"] > 0
    assert result["response_sha256"] == MODULE.sha256_text("Prefix reuse.")
    assert result["response_id"] == "resp-test"
    assert Handler.requests[0][0] == "Bearer secret"


def test_benchmark_runs_concurrently_and_summarizes_exact_matches(server):
    result = MODULE.run_benchmark(args(server))
    assert result["request_count"] == 4
    assert result["success_count"] == 4
    assert result["error_count"] == 0
    assert len(result["rows"]) == 4
    assert result["summaries"]["ttft_ms"]["count"] == 4
    assert result["summaries"]["completion_tokens"]["p50"] == 4
    assert result["exact_match_groups"][0]["count"] == 4
    assert len({request[1]["cache_salt"] for request in Handler.requests}) == 1
    assert all(request[1]["max_tokens"] == 8 for request in Handler.requests)


def test_warmups_are_recorded_but_excluded_from_measured_rows(server):
    result = MODULE.run_benchmark(args(server, concurrency=1, repetitions=2, warmups=3))
    assert len(Handler.requests) == 5
    assert result["configuration"]["warmups"] == 3
    assert result["warmup"]["request_count"] == 3
    assert result["warmup"]["success_count"] == 3
    assert result["request_count"] == 2
    assert result["summaries"]["ttft_ms"]["count"] == 2
    assert [row["request_index"] for row in result["rows"]] == [0, 1]


def test_failures_are_raw_rows_and_do_not_prevent_json_result(server):
    result = MODULE.run_benchmark(args(server, model="fail", concurrency=1, repetitions=1))
    assert result["success_count"] == 0
    assert result["error_count"] == 1
    assert result["summaries"]["wall_ms"] is None
    assert result["rows"][0]["error"]["type"] == "RuntimeError"
    assert "HTTP 503" in result["rows"][0]["error"]["message"]


def test_cache_bust_changes_only_salt_and_percentile_is_nearest_rank(server):
    payload0 = MODULE.build_payload(args(server, cache_behavior="bust"), 0)
    payload1 = MODULE.build_payload(args(server, cache_behavior="bust"), 1)
    assert payload0["cache_salt"] != payload1["cache_salt"]
    assert payload0["messages"] == payload1["messages"]
    assert MODULE.percentile([4.0, 1.0, 3.0, 2.0], 0.5) == 2.0
    with pytest.raises(ValueError, match="empty"):
        MODULE.percentile([], 0.5)

    first = MODULE.run_benchmark(args(server, cache_behavior="bust", concurrency=1, repetitions=1))
    second = MODULE.run_benchmark(args(server, cache_behavior="bust", concurrency=1, repetitions=1))
    assert first["configuration"]["cache_run_id"] != second["configuration"]["cache_run_id"]


def test_explicit_data_parallel_rank_is_sent_and_recorded(server):
    result = MODULE.run_benchmark(
        args(server, concurrency=1, repetitions=1, data_parallel_rank=3)
    )

    assert result["configuration"]["data_parallel_rank"] == 3
    assert Handler.requests[-1][2] == "3"


def test_phase_log_parser_join_and_aggregate_handles_timestamp_prefix(tmp_path):
    record = {
        "event": "kvt_request_complete",
        "schema_version": 1,
        "request_id": "resp-test",
        "total_cpu_ms": 12.5,
        "phases": [
            {"name": "prefill", "cpu_ms": 4.0, "cuda_ms": 3.5},
            {"name": "decode", "cpu_ms": 7.0},
        ],
    }
    log = tmp_path / "server.log"
    log.write_text(
        "noise {not json}\n"
        f"2026-10-21T21:00:00Z INFO completed {json.dumps(record)} trailing text\n",
        encoding="utf-8",
    )
    parsed = MODULE.read_phase_completions(log)
    assert parsed == [record]

    rows = [{"ok": True, "response_id": "resp-test"}, {"ok": True, "response_id": "missing"}]
    MODULE.attach_profile_metrics(rows, parsed)
    assert rows[0]["profile"] == record
    assert "profile" not in rows[1]
    aggregate = MODULE.profile_summaries(rows)
    assert aggregate["matched_requests"] == 1
    assert aggregate["total_cpu_ms"]["p50"] == 12.5
    assert aggregate["phases"]["prefill"]["cuda_ms"]["p50"] == 3.5


def test_server_log_cli_flag_and_absent_contract():
    parser = MODULE.build_parser()
    parsed = parser.parse_args(["--output", "out.json", "--server-log", "service.log"])
    assert parsed.server_log == Path("service.log")


def test_profile_summaries_aggregate_repeated_phases_per_request():
    rows = [
        {"profile": {"total_cpu_ms": 10, "phases": [
            {"name": "decode", "cpu_ms": 1, "cuda_ms": 2},
            {"name": "decode", "cpu_ms": 3, "cuda_ms": 4},
        ]}},
        {"profile": {"total_cpu_ms": 20, "phases": [
            {"name": "decode", "cpu_ms": 5, "cuda_ms": 6},
        ]}},
    ]
    result = MODULE.profile_summaries(rows)
    decode = result["phases"]["decode"]
    assert decode["request_count"] == 2
    assert decode["sample_count"] == 3
    assert decode["cpu_ms"]["count"] == 2
    assert decode["cpu_ms"]["p50"] == 4.5
    assert decode["cuda_ms"]["max"] == 6.0


def test_poll_phase_completions_waits_for_requested_ids(tmp_path):
    log = tmp_path / "server.log"
    times = iter([0.0, 0.0, 0.05, 0.05])

    def sleep(_seconds):
        log.write_text(json.dumps({"event": "kvt_request_complete", "request_id": "response-1"}) + "\n")

    records, counts = MODULE.poll_phase_completions(
        log, ["response-1"], timeout_seconds=0.1, clock=lambda: next(times), sleeper=sleep,
    )
    assert [record["request_id"] for record in records] == ["response-1"]
    assert counts == {"requested_requests": 1, "matched_requests": 1, "missing_requests": 0}


def test_poll_phase_completions_stops_with_missing_count(tmp_path):
    times = iter([0.0, 0.0, 0.1])
    records, counts = MODULE.poll_phase_completions(
        tmp_path / "missing.log", ["response-1"], timeout_seconds=0.1,
        clock=lambda: next(times), sleeper=lambda _seconds: None,
    )
    assert records == []
    assert counts == {"requested_requests": 1, "matched_requests": 0, "missing_requests": 1}
