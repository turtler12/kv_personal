import argparse
import importlib.util
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

MODULE_PATH = Path(__file__).parents[1] / "tools" / "benchmark_provider_streaming.py"
SPEC = importlib.util.spec_from_file_location("benchmark_provider_streaming", MODULE_PATH)
assert SPEC and SPEC.loader
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class Handler(BaseHTTPRequestHandler):
    requests = []

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        type(self).requests.append(
            {
                "path": self.path,
                "authorization": self.headers.get("Authorization"),
                "x_api_key": self.headers.get("x-api-key"),
                "anthropic_version": self.headers.get("anthropic-version"),
                "body": body,
            }
        )
        if body["model"] == "fail":
            self.send_response(503)
            self.end_headers()
            self.wfile.write(b"unavailable")
            return
        if self.path == "/v1/messages":
            events = [
                {"type": "message_start", "message": {"usage": {"input_tokens": 11}}},
                {
                    "type": "content_block_delta",
                    "delta": {"type": "text_delta", "text": " ".join(["amber"] * 16) + " "},
                },
                {"type": "content_block_delta", "delta": {"type": "text_delta", "text": " ".join(["amber"] * 16) + " "}},
                {"type": "content_block_delta", "delta": {"type": "text_delta", "text": " ".join(["amber"] * 16) + " "}},
                {"type": "content_block_delta", "delta": {"type": "text_delta", "text": " ".join(["amber"] * 16)}},
                {"type": "message_delta", "usage": {"output_tokens": 64}},
                {"type": "message_stop"},
            ]
        else:
            events = [
                {"choices": [{"delta": {"role": "assistant"}}]},
                {"choices": [{"delta": {"content": " ".join(["latency"] * 16) + " "}}]},
                {"choices": [{"delta": {"content": " ".join(["latency"] * 16) + " "}}]},
                {"choices": [{"delta": {"content": " ".join(["latency"] * 16) + " "}}]},
                {"choices": [{"delta": {"content": " ".join(["latency"] * 16)}}]},
                {"choices": [], "usage": {"prompt_tokens": 12, "completion_tokens": 64, "total_tokens": 76}},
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
    yield f"http://127.0.0.1:{httpd.server_port}"
    httpd.shutdown()
    thread.join()


def args(endpoint, **overrides):
    values = dict(
        provider="openai",
        endpoint=endpoint + "/v1/chat/completions",
        model="test-model",
        api_key_env=None,
        require_api_key=False,
        profile="fixed_decode",
        repetitions=2,
        warmup=1,
        output_cap=8,
        cache_behavior="bust",
        reasoning_effort=None,
        inter_request_delay_seconds=0.0,
        timeout_seconds=2.0,
    )
    values.update(overrides)
    return argparse.Namespace(**values)


def test_openai_stream_records_usage_auth_and_tps(server):
    result = MODULE.stream_request(
        provider="openai",
        endpoint=server + "/v1/chat/completions",
        model="test-model",
        api_key="secret",
        messages=MODULE.PROFILES["fixed_decode"],
        output_cap=8,
        timeout_seconds=2,
    )
    assert result["response_text"] == " ".join(["latency"] * 64)
    assert result["usage"] == {"prompt_tokens": 12, "completion_tokens": 64}
    assert result["decode_tokens_per_second_after_first"] > 0
    assert result["effective_output_tokens_per_second"] > 0
    assert Handler.requests[-1]["authorization"] == "Bearer secret"
    assert Handler.requests[-1]["body"]["stream_options"] == {"include_usage": True}


def test_anthropic_stream_records_usage_native_headers_and_payload(server):
    result = MODULE.stream_request(
        provider="anthropic",
        endpoint=server + "/v1/messages",
        model="test-model",
        api_key="secret",
        messages=MODULE.PROFILES["long_fixed_decode"],
        output_cap=8,
        timeout_seconds=2,
    )
    assert result["response_text"] == " ".join(["amber"] * 64)
    assert result["usage"] == {"prompt_tokens": 11, "completion_tokens": 64}
    request = Handler.requests[-1]
    assert request["x_api_key"] == "secret"
    assert request["anthropic_version"] == "2023-06-01"
    assert request["body"]["system"].startswith("Use the supplied context")
    assert all(message["role"] != "system" for message in request["body"]["messages"])


def test_run_excludes_warmup_and_busts_prompt_prefix(server):
    result = MODULE.run(args(server))
    assert result["request_count"] == 2
    assert result["success_count"] == 2
    assert result["error_count"] == 0
    assert result["valid_output_count"] == 2
    assert len(result["rows"]) == 3
    assert result["summaries"]["ttft_ms"]["count"] == 2
    assert result["summaries"]["completion_tokens"]["p50"] == 64
    prefixes = [request["body"]["messages"][1]["content"].splitlines()[0] for request in Handler.requests]
    assert len(set(prefixes)) == 3
    assert all(prefix.startswith("Benchmark nonce:") for prefix in prefixes)


def test_failures_remain_in_raw_rows(server):
    result = MODULE.run(args(server, model="fail", repetitions=1, warmup=0))
    assert result["success_count"] == 0
    assert result["error_count"] == 1
    assert result["summaries"]["ttft_ms"] is None
    assert result["rows"][0]["error"]["type"] == "RuntimeError"
    assert "HTTP 503" in result["rows"][0]["error"]["message"]


def test_percentile_and_argument_validation():
    assert MODULE.percentile([4.0, 1.0, 3.0, 2.0], 0.5) == 2.0
    with pytest.raises(ValueError, match="empty"):
        MODULE.percentile([], 0.5)
    with pytest.raises(ValueError, match="absolute"):
        MODULE._connection("not-a-url", 1.0)
    assert MODULE._valid_fixed_output("latency latency lat", "latency", 160)
    assert not MODULE._valid_fixed_output("latency other", "latency", 160)
    assert not MODULE._valid_fixed_output("latency latency", "latency", 12)
