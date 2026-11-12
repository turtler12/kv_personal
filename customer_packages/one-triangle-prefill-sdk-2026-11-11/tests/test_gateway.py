import json
import http.client
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib import error, request

import pytest

from one_triangle.gateway import make_server


class UpstreamHandler(BaseHTTPRequestHandler):
    seen = []
    status = 200
    disconnected = threading.Event()

    def do_POST(self):
        length = int(self.headers["Content-Length"])
        payload = json.loads(self.rfile.read(length))
        type(self).seen.append((self.headers.get("Authorization"), payload))
        if payload.get("stream") and type(self).status < 400:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            try:
                for index in range(10000):
                    event = {"choices": [{"delta": {"content": f"part-{index}-" + ("x" * 16384)}}]}
                    self.wfile.write(b"data: " + json.dumps(event).encode() + b"\n\n")
                    self.wfile.flush()
                    time.sleep(0.005)
                self.wfile.write(b"data: [DONE]\n\n")
            except (BrokenPipeError, ConnectionResetError):
                type(self).disconnected.set()
            return
        body = json.dumps({
            "choices": [{"message": {"role": "assistant", "content": "upstream decoded"}}],
            "model": payload["model"],
            "usage": {"prompt_tokens": 4, "completion_tokens": 2},
            "prefill": {"source_tokens": 4, "mapped": True},
            "vendor_extension": {"preserved": True},
        }).encode()
        self.send_response(type(self).status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


@pytest.fixture
def servers(monkeypatch):
    UpstreamHandler.seen = []
    UpstreamHandler.status = 200
    UpstreamHandler.disconnected = threading.Event()
    upstream = ThreadingHTTPServer(("127.0.0.1", 0), UpstreamHandler)
    upstream_thread = threading.Thread(target=upstream.serve_forever, daemon=True)
    upstream_thread.start()
    url = f"http://127.0.0.1:{upstream.server_port}/combined"
    monkeypatch.setenv("ONE_TRIANGLE_GATEWAY_API_KEY", "customer-secret")
    monkeypatch.setenv("ONE_TRIANGLE_UPSTREAM_QWEN3_8B_URL", url)
    monkeypatch.setenv("ONE_TRIANGLE_UPSTREAM_QWEN3_8B_API_KEY", "upstream-8b")
    monkeypatch.setenv("ONE_TRIANGLE_UPSTREAM_QWEN3_8B_MODEL", "internal-8b")
    monkeypatch.setenv("ONE_TRIANGLE_UPSTREAM_QWEN3_8_27B_URL", url)
    monkeypatch.setenv("ONE_TRIANGLE_UPSTREAM_QWEN3_8_27B_API_KEY", "upstream-27b")
    monkeypatch.setenv("ONE_TRIANGLE_UPSTREAM_QWEN3_8_27B_MODEL", "internal-27b")
    gateway = make_server("127.0.0.1", 0)
    gateway_thread = threading.Thread(target=gateway.serve_forever, daemon=True)
    gateway_thread.start()
    try:
        yield f"http://127.0.0.1:{gateway.server_port}"
    finally:
        gateway.shutdown()
        gateway.server_close()
        gateway_thread.join()
        upstream.shutdown()
        upstream.server_close()
        upstream_thread.join()


def call(base, path, *, payload=None, token=None, content_type="application/json"):
    headers = {"Content-Type": content_type}
    if token is not None:
        headers["Authorization"] = f"Bearer {token}"
    data = None if payload is None else json.dumps(payload).encode()
    req = request.Request(base + path, data=data, method="GET" if payload is None else "POST", headers=headers)
    try:
        with request.urlopen(req) as response:
            return response.status, json.loads(response.read())
    except error.HTTPError as exc:
        return exc.code, json.loads(exc.read())


def test_health_and_auth(servers):
    assert call(servers, "/health") == (200, {"status": "ok"})
    status, body = call(servers, "/v1/prefill", payload={"model": "qwen3-8b", "context": "x", "max_tokens": 1})
    assert status == 401
    assert body == {"error": "unauthorized"}


def test_optional_public_path_prefix(servers, monkeypatch):
    monkeypatch.setenv("ONE_TRIANGLE_GATEWAY_PREFIX", "/one-triangle")
    assert call(servers, "/one-triangle/health") == (200, {"status": "ok"})
    status, body = call(
        servers,
        "/one-triangle/v1/prefill",
        token="customer-secret",
        payload={"model": "qwen3-8b", "context": "ctx", "max_tokens": 4},
    )
    assert status == 200
    assert body["choices"][0]["message"]["content"] == "upstream decoded"


def test_public_prefix_serves_configured_sdk_wheel(servers, monkeypatch, tmp_path):
    wheel = tmp_path / "one_triangle-0.1.0-py3-none-any.whl"
    wheel.write_bytes(b"wheel-bytes")
    monkeypatch.setenv("ONE_TRIANGLE_GATEWAY_PREFIX", "/one-triangle")
    monkeypatch.setenv("ONE_TRIANGLE_WHEEL_PATH", str(wheel))
    with request.urlopen(
        servers + "/one-triangle/sdk/one_triangle-0.1.0-py3-none-any.whl"
    ) as response:
        assert response.status == 200
        assert response.headers["Content-Type"] == "application/octet-stream"
        assert response.read() == b"wheel-bytes"


@pytest.mark.parametrize(
    "alias,internal,key",
    [("qwen3-8b", "internal-8b", "upstream-8b"), ("qwen3.8-27b", "internal-27b", "upstream-27b")],
)
def test_routes_both_models_and_preserves_metadata(servers, alias, internal, key):
    status, body = call(servers, "/v1/prefill", token="customer-secret", payload={"model": alias, "context": "ctx", "max_tokens": 16})
    assert status == 200
    assert body["usage"] == {"prompt_tokens": 4, "completion_tokens": 2}
    assert body["prefill"] == {"source_tokens": 4, "mapped": True}
    assert body["vendor_extension"] == {"preserved": True}
    auth, routed = UpstreamHandler.seen[-1]
    assert auth == f"Bearer {key}"
    assert routed == {
        "model": internal,
        "messages": [{"role": "user", "content": "ctx"}],
        "max_tokens": 16,
        "temperature": 0,
    }


@pytest.mark.parametrize("payload", [
    {"model": "unknown", "context": "x", "max_tokens": 1},
    {"model": "qwen3-8b", "context": "", "max_tokens": 1},
    {"model": "qwen3-8b", "context": "x", "max_tokens": 0},
    {"model": "qwen3-8b", "context": "x", "max_tokens": 1, "extra": True},
])
def test_strict_validation(servers, payload):
    status, body = call(servers, "/v1/prefill", token="customer-secret", payload=payload)
    assert status == 400
    assert "error" in body


def test_upstream_errors_are_preserved(servers):
    UpstreamHandler.status = 429
    status, body = call(servers, "/v1/prefill", token="customer-secret", payload={"model": "qwen3-8b", "context": "x", "max_tokens": 1})
    assert status == 429
    assert body["usage"]["prompt_tokens"] == 4


def stream_request(base, path="/v1/prefill"):
    host = base.removeprefix("http://")
    connection = http.client.HTTPConnection(host, timeout=3)
    payload = json.dumps({"model": "qwen3-8b", "context": "ctx", "max_tokens": 4, "stream": True})
    connection.request(
        "POST",
        path,
        body=payload,
        headers={"Authorization": "Bearer customer-secret", "Content-Type": "application/json"},
    )
    return connection, connection.getresponse()


def test_streaming_relays_sse_and_routes_stream_flag(servers):
    connection, response = stream_request(servers)
    try:
        assert response.status == 200
        assert response.getheader("Content-Type") == "text/event-stream"
        assert response.readline().startswith(b"data: ")
        assert response.readline() == b"\n"
        assert response.readline().startswith(b"data: ")
    finally:
        connection.close()
    auth, routed = UpstreamHandler.seen[-1]
    assert auth == "Bearer upstream-8b"
    assert routed["stream"] is True


def test_streaming_works_with_public_prefix(servers, monkeypatch):
    monkeypatch.setenv("ONE_TRIANGLE_GATEWAY_PREFIX", "/one-triangle")
    connection, response = stream_request(servers, "/one-triangle/v1/prefill")
    try:
        assert response.status == 200
        assert response.readline().startswith(b"data: ")
    finally:
        connection.close()


def test_streaming_upstream_errors_are_preserved(servers):
    UpstreamHandler.status = 429
    status, body = call(
        servers,
        "/v1/prefill",
        token="customer-secret",
        payload={"model": "qwen3-8b", "context": "x", "max_tokens": 1, "stream": True},
    )
    assert status == 429
    assert body["usage"]["prompt_tokens"] == 4


def test_stream_validation_requires_boolean(servers):
    status, body = call(
        servers,
        "/v1/prefill",
        token="customer-secret",
        payload={"model": "qwen3-8b", "context": "x", "max_tokens": 1, "stream": "yes"},
    )
    assert status == 400
    assert body == {"error": "stream must be a boolean"}


def test_client_disconnect_closes_upstream_stream(servers):
    connection, response = stream_request(servers)
    assert response.readline().startswith(b"data: ")
    response.close()
    connection.close()
    assert UpstreamHandler.disconnected.wait(3)
