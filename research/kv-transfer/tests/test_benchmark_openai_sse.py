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
            {"choices": [{"delta": {"role": "assistant"}}]},
            {"choices": [{"delta": {"reasoning_content": "brief "}}]},
            {"choices": [{"delta": {"content": "Prefix "}}]},
            {"choices": [{"delta": {"content": "reuse."}}]},
            {"choices": [], "usage": {"prompt_tokens": 12, "completion_tokens": 4, "total_tokens": 16}},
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
