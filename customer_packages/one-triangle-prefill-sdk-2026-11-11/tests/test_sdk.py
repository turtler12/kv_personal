import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

import one_triangle


class StubHandler(BaseHTTPRequestHandler):
    response_status = 200
    response = {"text": "decoded", "usage": {"total_tokens": 9}, "prefill": {"mapped_tokens": 7}, "request_id": "r1"}
    seen = None

    def do_POST(self):
        length = int(self.headers["Content-Length"])
        payload = json.loads(self.rfile.read(length))
        type(self).seen = (self.path, self.headers.get("Authorization"), payload)
        if payload.get("stream"):
            self.send_response(type(self).response_status)
            if type(self).response_status >= 400:
                body = json.dumps(type(self).response).encode()
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for event in (
                {"choices": [{"delta": {"content": "streamed "}}]},
                {"choices": [{"delta": {"content": "text"}}]},
            ):
                self.wfile.write(b"data: " + json.dumps(event).encode() + b"\n\n")
                self.wfile.flush()
            self.wfile.write(b"data: [DONE]\n\n")
            return
        body = json.dumps(type(self).response).encode()
        self.send_response(type(self).response_status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


@pytest.fixture
def stub():
    StubHandler.response_status = 200
    StubHandler.response = {"text": "decoded", "usage": {"total_tokens": 9}, "prefill": {"mapped_tokens": 7}, "request_id": "r1"}
    server = ThreadingHTTPServer(("127.0.0.1", 0), StubHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


@pytest.mark.parametrize("model", ["qwen3-8b", "qwen3.8-27b"])
def test_prefill_aliases_and_result(model, stub):
    result = one_triangle.prefill(model=model, context="hello", max_tokens=12, api_key="secret", base_url=stub)
    assert result.decode() == "decoded"
    assert result.usage == {"total_tokens": 9}
    assert result.prefill == {"mapped_tokens": 7}
    assert result.request_id == "r1"
    assert StubHandler.seen == ("/v1/prefill", "Bearer secret", {"model": model, "context": "hello", "max_tokens": 12})


def test_sdk_uses_environment(monkeypatch, stub):
    monkeypatch.setenv("ONE_TRIANGLE_API_KEY", "env-key")
    monkeypatch.setenv("ONE_TRIANGLE_BASE_URL", stub)
    assert one_triangle.prefill("qwen3-8b", "ctx").decode() == "decoded"
    assert StubHandler.seen[1] == "Bearer env-key"


def test_sdk_validation_and_http_error(stub):
    with pytest.raises(ValueError, match="unsupported model"):
        one_triangle.prefill("other", "ctx", api_key="x", base_url=stub)
    with pytest.raises(ValueError, match="context"):
        one_triangle.prefill("qwen3-8b", "", api_key="x", base_url=stub)
    StubHandler.response_status = 429
    StubHandler.response = {"error": "rate limited"}
    with pytest.raises(one_triangle.PrefillError) as caught:
        one_triangle.prefill("qwen3-8b", "ctx", api_key="x", base_url=stub)
    assert caught.value.status_code == 429
    assert str(caught.value) == "rate limited"


def test_prefill_stream_yields_text_deltas(stub):
    assert list(one_triangle.prefill_stream("qwen3-8b", "ctx", max_tokens=3, api_key="secret", base_url=stub)) == [
        "streamed ",
        "text",
    ]
    assert StubHandler.seen == (
        "/v1/prefill",
        "Bearer secret",
        {"model": "qwen3-8b", "context": "ctx", "max_tokens": 3, "stream": True},
    )


def test_prefill_stream_preserves_http_errors(stub):
    StubHandler.response_status = 429
    StubHandler.response = {"error": "rate limited"}
    with pytest.raises(one_triangle.PrefillError) as caught:
        list(one_triangle.prefill_stream("qwen3-8b", "ctx", api_key="x", base_url=stub))
    assert caught.value.status_code == 429
    assert str(caught.value) == "rate limited"
