from __future__ import annotations

import http.client
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest

from integrations.openhands.gateway import (
    GatewayConfig,
    GatewayError,
    PrefixTracker,
    canonical_prompt,
    make_server,
    parse_args,
    prepare_upstream_payload,
)


PUBLIC_MODEL = "onetriangle-coder"
UPSTREAM_MODEL = "kvt-qwen3-1.7b-to-8b"


class UpstreamHandler(BaseHTTPRequestHandler):
    seen: list[dict[str, Any]] = []
    status = 200
    stream_body = (
        b'data: {"id":"chatcmpl-test","choices":[{"delta":{"role":"assistant"},'
        b'"finish_reason":null}]}\n\n'
        b'data: {"id":"chatcmpl-test","choices":[{"delta":{"content":"hello"},'
        b'"finish_reason":null}]}\n\n'
        b'data: {"id":"chatcmpl-test","choices":[{"delta":{},"finish_reason":"stop"}]}\n\n'
        b"data: [DONE]\n\n"
    )

    def do_POST(self) -> None:
        length = int(self.headers["Content-Length"])
        payload = json.loads(self.rfile.read(length))
        type(self).seen.append(
            {
                "payload": payload,
                "headers": {key.lower(): value for key, value in self.headers.items()},
            }
        )
        if self.status >= 400:
            body = json.dumps(
                {
                    "error": {
                        "message": "rate limited",
                        "type": "rate_limit_error",
                    }
                }
            ).encode()
            self.send_response(self.status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if payload.get("stream"):
            body = type(self).stream_body
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        body = json.dumps(
            {
                "id": "chatcmpl-test",
                "object": "chat.completion",
                "model": payload["model"],
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "upstream answer"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 2,
                    "total_tokens": 12,
                },
            }
        ).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, _format: str, *_args: Any) -> None:
        pass


@pytest.fixture
def gateway() -> Any:
    UpstreamHandler.seen = []
    UpstreamHandler.status = 200
    upstream = ThreadingHTTPServer(("127.0.0.1", 0), UpstreamHandler)
    upstream_thread = threading.Thread(target=upstream.serve_forever, daemon=True)
    upstream_thread.start()

    config = GatewayConfig(
        upstream_url=f"http://127.0.0.1:{upstream.server_port}/v1/chat/completions",
        upstream_model=UPSTREAM_MODEL,
        public_model=PUBLIC_MODEL,
        upstream_api_key="upstream-secret",
        gateway_api_key="gateway-secret",
        upstream_mode="kvt_strict",
        timeout_seconds=5,
        max_sessions=8,
    )
    server = make_server("127.0.0.1", 0, config)
    gateway_thread = threading.Thread(target=server.serve_forever, daemon=True)
    gateway_thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()
        gateway_thread.join(timeout=5)
        upstream.shutdown()
        upstream.server_close()
        upstream_thread.join(timeout=5)


def http_request(
    server: Any,
    method: str,
    path: str,
    *,
    payload: Any | None = None,
    token: str | None = "gateway-secret",
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, str], bytes]:
    connection = http.client.HTTPConnection(
        "127.0.0.1",
        server.server_address[1],
        timeout=5,
    )
    body = None if payload is None else json.dumps(payload).encode()
    request_headers = dict(headers or {})
    if body is not None:
        request_headers["Content-Type"] = "application/json"
    if token is not None:
        request_headers["Authorization"] = f"Bearer {token}"
    connection.request(method, path, body=body, headers=request_headers)
    response = connection.getresponse()
    result = (
        response.status,
        {key.lower(): value for key, value in response.getheaders()},
        response.read(),
    )
    connection.close()
    return result


def payload(**changes: Any) -> dict[str, Any]:
    value: dict[str, Any] = {
        "model": PUBLIC_MODEL,
        "messages": [
            {"role": "system", "content": "You are a coding agent."},
            {"role": "user", "content": "Inspect the repository."},
        ],
        "temperature": 0,
        "max_tokens": 64,
        "prompt_cache_key": "conversation-123",
        "one_triangle": {
            "project": "kv-cache",
            "role": "orchestrator",
            "repo_snapshot": "abc123",
        },
    }
    value.update(changes)
    return value


def test_gateway_cli_reuses_launcher_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(
        "ONE_TRIANGLE_OPENHANDS_UPSTREAM_URL",
        "http://127.0.0.1:8000/v1/chat/completions",
    )
    monkeypatch.setenv("ONE_TRIANGLE_OPENHANDS_UPSTREAM_MODEL", UPSTREAM_MODEL)
    monkeypatch.setenv("ONE_TRIANGLE_API_KEY", "shared-key")
    monkeypatch.delenv("ONE_TRIANGLE_OPENHANDS_API_KEY", raising=False)

    args = parse_args([])

    assert args.gateway_api_key == "shared-key"


def test_canonical_prompt_is_append_stable() -> None:
    first = payload()
    second = payload(
        messages=[
            *first["messages"],
            {"role": "assistant", "content": "I inspected it."},
            {"role": "user", "content": "Now fix the tests."},
        ]
    )
    assert canonical_prompt(second).startswith(canonical_prompt(first))


def test_prefix_tracker_reports_cold_exact_extend_and_diverged() -> None:
    tracker = PrefixTracker(max_sessions=2)
    assert tracker.observe("a", b"abc") == ("cold", 0, 0.0)
    assert tracker.observe("a", b"abc") == ("exact", 3, 1.0)
    status, common, ratio = tracker.observe("a", b"abcdef")
    assert (status, common) == ("extend", 3)
    assert ratio == 0.5
    assert tracker.observe("a", b"abZ")[0:2] == ("diverged", 2)
    assert tracker.observe(None, b"abc") == ("disabled", 0, 0.0)


def test_strict_payload_remaps_model_and_strips_gateway_metadata() -> None:
    config = GatewayConfig(
        upstream_url="http://localhost:1/v1/chat/completions",
        upstream_model=UPSTREAM_MODEL,
    )
    prepared = prepare_upstream_payload(
        payload(
            reasoning_effort="high",
            user="user-1",
            stream=True,
            stream_options={"include_usage": True},
        ),
        config,
    )
    assert prepared == {
        "model": UPSTREAM_MODEL,
        "messages": payload()["messages"],
        "temperature": 0,
        "max_tokens": 64,
        "stream": True,
        "stream_options": {"include_usage": True},
    }


def test_strict_payload_flattens_openai_text_content_parts() -> None:
    config = GatewayConfig(
        upstream_url="http://localhost:1/v1/chat/completions",
        upstream_model=UPSTREAM_MODEL,
    )
    prepared = prepare_upstream_payload(
        payload(
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": "hello ",
                            "cache_control": {"type": "ephemeral"},
                        },
                        {"type": "input_text", "text": "world"},
                    ],
                }
            ]
        ),
        config,
    )
    assert prepared["messages"] == [{"role": "user", "content": "hello world"}]


@pytest.mark.parametrize(
    ("field", "value", "required"),
    [
        ("temperature", 0.5, 0),
        ("top_p", 0.9, 1),
        ("n", 2, 1),
        ("presence_penalty", 1, 0),
        ("frequency_penalty", -1, 0),
    ],
)
def test_strict_payload_rejects_non_greedy_sampling(
    field: str,
    value: int | float,
    required: int,
) -> None:
    config = GatewayConfig(
        upstream_url="http://localhost:1/v1/chat/completions",
        upstream_model=UPSTREAM_MODEL,
    )

    with pytest.raises(GatewayError, match=f"{field} must be {required}"):
        prepare_upstream_payload(payload(**{field: value}), config)


def test_strict_payload_rejects_conflicting_token_limits() -> None:
    config = GatewayConfig(
        upstream_url="http://localhost:1/v1/chat/completions",
        upstream_model=UPSTREAM_MODEL,
    )

    with pytest.raises(GatewayError, match="must agree"):
        prepare_upstream_payload(
            payload(max_tokens=64, max_completion_tokens=128),
            config,
        )


def test_strict_payload_rejects_native_tools_with_actionable_error() -> None:
    config = GatewayConfig(
        upstream_url="http://localhost:1/v1/chat/completions",
        upstream_model=UPSTREAM_MODEL,
    )
    with pytest.raises(GatewayError) as exc_info:
        prepare_upstream_payload(
            payload(
                tools=[
                    {
                        "type": "function",
                        "function": {"name": "bash", "parameters": {}},
                    }
                ]
            ),
            config,
        )
    assert exc_info.value.code == "strict_upstream_requires_text_tools"
    assert "native_tool_calling=False" in exc_info.value.message


def test_openai_mode_preserves_tools_and_optionally_prompt_cache_key() -> None:
    config = GatewayConfig(
        upstream_url="http://localhost:1/v1/chat/completions",
        upstream_model="real-model",
        upstream_mode="openai",
        forward_prompt_cache_key=True,
    )
    original = payload(tools=[{"type": "function", "function": {"name": "bash"}}])
    prepared = prepare_upstream_payload(original, config)
    assert prepared["model"] == "real-model"
    assert prepared["tools"] == original["tools"]
    assert prepared["prompt_cache_key"] == "conversation-123"
    assert "one_triangle" not in prepared


def test_health_models_and_authentication(gateway: Any) -> None:
    status, _headers, body = http_request(gateway, "GET", "/health", token=None)
    assert status == 200
    assert json.loads(body)["upstream_mode"] == "kvt_strict"

    status, _headers, body = http_request(gateway, "GET", "/v1/models", token=None)
    assert status == 401
    assert json.loads(body)["error"]["message"] == "unauthorized"

    status, _headers, body = http_request(gateway, "GET", "/v1/models")
    assert status == 200
    assert json.loads(body)["data"][0]["id"] == PUBLIC_MODEL


def test_nonstream_request_forwards_metadata_and_returns_cache_headers(
    gateway: Any,
) -> None:
    status, headers, body = http_request(
        gateway,
        "POST",
        "/v1/chat/completions",
        payload=payload(),
    )
    assert status == 200
    response = json.loads(body)
    assert response["choices"][0]["message"]["content"] == "upstream answer"
    assert headers["x-onetriangle-cache-status"] == "cold"
    assert headers["x-onetriangle-cache-namespace"] == "conversation-123"
    assert headers["x-onetriangle-project"] == "kv-cache"
    assert headers["x-onetriangle-role"] == "orchestrator"
    assert headers["x-onetriangle-repo-snapshot"] == "abc123"

    seen = UpstreamHandler.seen[-1]
    assert seen["headers"]["authorization"] == "Bearer upstream-secret"
    assert seen["headers"]["x-onetriangle-cache-namespace"] == "conversation-123"
    assert seen["headers"]["x-onetriangle-prefix-metric"] == "canonical-json-bytes"
    assert seen["payload"]["model"] == UPSTREAM_MODEL
    assert "prompt_cache_key" not in seen["payload"]
    assert "one_triangle" not in seen["payload"]


def test_second_turn_reports_shared_prefix_extension(gateway: Any) -> None:
    first = payload()
    first_status, first_headers, _body = http_request(
        gateway,
        "POST",
        "/v1/chat/completions",
        payload=first,
    )
    assert first_status == 200
    assert first_headers["x-onetriangle-cache-status"] == "cold"

    second = payload(
        messages=[
            *first["messages"],
            {"role": "assistant", "content": "Repository inspected."},
            {"role": "user", "content": "Run the tests."},
        ]
    )
    second_status, second_headers, _body = http_request(
        gateway,
        "POST",
        "/v1/chat/completions",
        payload=second,
    )
    assert second_status == 200
    assert second_headers["x-onetriangle-cache-status"] == "extend"
    assert int(second_headers["x-onetriangle-common-prefix-bytes"]) == len(
        canonical_prompt(first)
    )
    assert float(second_headers["x-onetriangle-common-prefix-ratio"]) > 0.5


def test_static_headers_supply_metadata_when_body_metadata_is_absent(
    gateway: Any,
) -> None:
    request_payload = payload(one_triangle=None, repo_snapshot=None)
    request_payload.pop("one_triangle")
    request_payload.pop("repo_snapshot", None)
    status, headers, _body = http_request(
        gateway,
        "POST",
        "/v1/chat/completions",
        payload=request_payload,
        headers={
            "X-OneTriangle-Project": "header-project",
            "X-OneTriangle-Role": "reviewer",
            "X-OneTriangle-Repo-Snapshot": "def456",
        },
    )
    assert status == 200
    assert headers["x-onetriangle-project"] == "header-project"
    assert headers["x-onetriangle-role"] == "reviewer"
    assert headers["x-onetriangle-repo-snapshot"] == "def456"


def test_metadata_with_line_break_is_rejected_before_upstream(gateway: Any) -> None:
    status, _headers, body = http_request(
        gateway,
        "POST",
        "/v1/chat/completions",
        payload=payload(prompt_cache_key="bad\nnamespace"),
    )

    assert status == 400
    assert "must not contain line breaks" in json.loads(body)["error"]["message"]
    assert UpstreamHandler.seen == []


def test_streaming_sse_is_relayed_without_interpretation(gateway: Any) -> None:
    status, headers, body = http_request(
        gateway,
        "POST",
        "/v1/chat/completions",
        payload=payload(stream=True, stream_options={"include_usage": True}),
    )
    assert status == 200
    assert headers["content-type"] == "text/event-stream"
    assert headers["x-onetriangle-cache-status"] == "cold"
    assert body == UpstreamHandler.stream_body
    assert body.endswith(b"data: [DONE]\n\n")


def test_upstream_openai_error_is_preserved(gateway: Any) -> None:
    UpstreamHandler.status = 429
    status, headers, body = http_request(
        gateway,
        "POST",
        "/v1/chat/completions",
        payload=payload(),
    )
    assert status == 429
    assert headers["x-onetriangle-cache-status"] == "cold"
    assert json.loads(body)["error"]["type"] == "rate_limit_error"


def test_gateway_rejects_tools_before_calling_strict_upstream(gateway: Any) -> None:
    status, _headers, body = http_request(
        gateway,
        "POST",
        "/v1/chat/completions",
        payload=payload(tools=[{"type": "function", "function": {"name": "bash"}}]),
    )
    assert status == 400
    error_payload = json.loads(body)["error"]
    assert error_payload["code"] == "strict_upstream_requires_text_tools"
    assert not UpstreamHandler.seen
