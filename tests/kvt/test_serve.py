from __future__ import annotations

import http.client
import json
import logging
import subprocess
import sys
import threading
from types import SimpleNamespace
from typing import Any

import pytest

from kvt.serve import (
    APIError,
    ChatRequest,
    ClientDisconnected,
    GenerationResult,
    KVTChatRuntime,
    KVTHTTPServer,
    PreparedChat,
    ServiceLimits,
    StreamDecoder,
    validate_mapper_digest,
    validate_request,
)

MODEL = "kvt-qwen3-1.7b-to-8b"
DIGEST = "a" * 64


class FakeRuntime:
    model_id = MODEL
    mapper_digest = DIGEST
    limits = ServiceLimits(max_context_tokens=128, max_new_tokens=16)

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.completed = 0

    def health(self) -> dict[str, Any]:
        return {
            "status": "ready",
            "model": self.model_id,
            "mapper": {"digest": self.mapper_digest, "fused": True},
            "gpu_serialized": True,
        }

    def prepare(self, request: ChatRequest) -> PreparedChat:
        return PreparedChat(request=request, token_ids=(10, 11, 12), prepare_ms=0.25)

    def generate(self, prepared: PreparedChat, emit: Any, cancelled: Any) -> GenerationResult:
        with self.lock:
            assert cancelled() is False
            emit("hello ")
            emit("world")
            self.completed += 1
            return GenerationResult(
                text="hello world",
                prompt_tokens=len(prepared.token_ids),
                completion_tokens=2,
                finish_reason="stop",
                timings_ms={"ttft_after_queue": 1.0},
            )


@pytest.fixture
def server() -> Any:
    httpd = KVTHTTPServer(("127.0.0.1", 0), FakeRuntime())
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        yield httpd
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=5)


def request(server: Any, method: str, path: str, payload: Any | None = None) -> tuple[int, dict[str, str], bytes]:
    connection = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=5)
    body = None if payload is None else json.dumps(payload).encode()
    headers = {} if body is None else {"Content-Type": "application/json"}
    connection.request(method, path, body=body, headers=headers)
    response = connection.getresponse()
    result = response.status, {key.lower(): value for key, value in response.getheaders()}, response.read()
    connection.close()
    return result


def base_payload(**overrides: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": MODEL,
        "messages": [{"role": "user", "content": "hello"}],
        "max_tokens": 4,
        "temperature": 0,
    }
    payload.update(overrides)
    return payload


def post_chat(connection: http.client.HTTPConnection, payload: dict[str, Any]) -> http.client.HTTPResponse:
    connection.request(
        "POST",
        "/v1/chat/completions",
        body=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    return connection.getresponse()


def test_module_contract_can_import_without_torch() -> None:
    code = r'''
import builtins
original_import = builtins.__import__
def no_torch(name, *args, **kwargs):
    if name == "torch" or name.startswith("torch."):
        raise AssertionError("kvt.serve imported torch at module import time")
    return original_import(name, *args, **kwargs)
builtins.__import__ = no_torch
import kvt.serve
'''
    completed = subprocess.run(
        [sys.executable, "-c", code],
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert completed.returncode == 0, completed.stderr


def test_validate_request_accepts_greedy_openai_subset() -> None:
    parsed = validate_request(
        base_payload(
            stream=True,
            stream_options={"include_usage": True},
            max_completion_tokens=4,
        ),
        model_id=MODEL,
        limits=ServiceLimits(max_context_tokens=128, max_new_tokens=8),
    )
    assert parsed.stream is True
    assert parsed.include_usage is True
    assert parsed.max_tokens == 4
    assert parsed.messages == ({"role": "user", "content": "hello"},)


@pytest.mark.parametrize(
    ("change", "param"),
    [
        ({"model": "wrong"}, "model"),
        ({"messages": []}, "messages"),
        ({"max_tokens": 17}, "max_tokens"),
        ({"temperature": 0.1}, "temperature"),
        ({"top_p": 0.9}, "top_p"),
        ({"tools": []}, "tools"),
        ({"stream": "yes"}, "stream"),
    ],
)
def test_validate_request_rejects_unsupported_or_invalid_fields(change: dict[str, Any], param: str) -> None:
    with pytest.raises(APIError) as exc_info:
        validate_request(
            base_payload(**change),
            model_id=MODEL,
            limits=ServiceLimits(max_context_tokens=128, max_new_tokens=16),
        )
    assert exc_info.value.param == param


def test_prepare_uses_pinned_template_and_enforces_total_context_limit() -> None:
    class Tokenizer:
        def apply_chat_template(self, messages: Any, **kwargs: Any) -> list[int]:
            assert messages == [{"role": "user", "content": "hello"}]
            assert kwargs == {
                "tokenize": True,
                "add_generation_prompt": True,
                "enable_thinking": False,
            }
            return [1, 2, 3, 4, 5]

    runtime = object.__new__(KVTChatRuntime)
    runtime.target = SimpleNamespace(tokenizer=Tokenizer())
    runtime.limits = ServiceLimits(max_context_tokens=8, max_new_tokens=8)
    chat = ChatRequest(MODEL, ({"role": "user", "content": "hello"},), 3, False, False)
    prepared = runtime.prepare(chat)
    assert prepared.token_ids == (1, 2, 3, 4, 5)

    too_long = ChatRequest(MODEL, chat.messages, 4, False, False)
    with pytest.raises(APIError) as exc_info:
        runtime.prepare(too_long)
    assert exc_info.value.code == "context_length_exceeded"


def test_dynamic_boundary_path_preserves_exact_cache_and_legacy_result(monkeypatch: Any) -> None:
    import torch

    import kvt.arm as arm

    class Model:
        def parameters(self) -> Any:
            yield torch.nn.Parameter(torch.zeros(1))

    dynamic_cache = object()
    legacy_cache = ((object(), object()),)
    output = SimpleNamespace(
        logits=torch.tensor([[[1.0, 2.0], [3.0, 4.0]]]),
        past_key_values=dynamic_cache,
    )
    monkeypatch.setattr(arm, "decode_boundary", lambda *_args: output)
    monkeypatch.setattr(
        arm,
        "_detached_legacy",
        lambda cache: legacy_cache if cache is dynamic_cache else pytest.fail("unexpected cache"),
    )

    tail = torch.tensor([[7]])
    dynamic = arm.run_on_prefix_dynamic(Model(), tail, ())
    legacy = arm.run_on_prefix(Model(), tail, ())

    assert dynamic.cache is dynamic_cache
    assert torch.equal(dynamic.logits, output.logits[:, -1, :])
    assert isinstance(legacy, arm.BoundaryResult)
    assert legacy.cache is legacy_cache
    assert torch.equal(legacy.logits, dynamic.logits)


def _generate_runtime(torch: Any, tokenizer: Any, target_model: Any) -> KVTChatRuntime:
    class SourceModel:
        def parameters(self) -> Any:
            yield torch.nn.Parameter(torch.zeros(1))

    runtime = object.__new__(KVTChatRuntime)
    runtime.torch = torch
    runtime.source = SimpleNamespace(model=SourceModel())
    runtime.target = SimpleNamespace(model=target_model, tokenizer=tokenizer)
    runtime.artifact = object()
    runtime.source_rope = object()
    runtime.target_rope = object()
    runtime.stop_ids = {2}
    runtime.model_id = MODEL
    runtime.lock = threading.Lock()
    runtime._stats_lock = threading.Lock()
    runtime._completed = 0
    runtime._cancelled = 0
    runtime._failed = 0
    return runtime


def test_generate_reuses_boundary_dynamic_cache_without_rebuilding(monkeypatch: Any) -> None:
    import torch

    import kvt.arm as arm
    import kvt.cache_adapter as cache_adapter
    import kvt.serve as serve

    dynamic_cache = object()
    decode_cache = object()

    class Tokenizer:
        def decode(self, ids: list[int], *, skip_special_tokens: bool) -> str:
            assert skip_special_tokens is True
            return "".join({1: "hello"}[token] for token in ids)

    class TargetModel:
        def __init__(self) -> None:
            self.seen_cache: Any = None
            self.parameter = torch.nn.Parameter(torch.zeros(1))

        def parameters(self) -> Any:
            yield self.parameter

        def __call__(self, **kwargs: Any) -> Any:
            self.seen_cache = kwargs["past_key_values"]
            return SimpleNamespace(
                logits=torch.tensor([[[0.0, 0.0, 5.0]]]),
                past_key_values=decode_cache,
            )

    target_model = TargetModel()
    runtime = _generate_runtime(torch, Tokenizer(), target_model)
    monkeypatch.setattr(serve.serving_metrics, "attach_torch", lambda *_args: None)
    monkeypatch.setattr(arm, "bridged_prefix_cache", lambda *_args, **_kwargs: ())
    monkeypatch.setattr(
        arm,
        "run_on_prefix_dynamic",
        lambda *_args, **_kwargs: arm.DynamicBoundaryResult(
            logits=torch.tensor([[0.0, 5.0, 0.0]]),
            cache=dynamic_cache,
        ),
    )
    monkeypatch.setattr(
        cache_adapter,
        "create_dynamic_cache",
        lambda *_args, **_kwargs: pytest.fail("serve rebuilt the boundary DynamicCache"),
    )
    prepared = PreparedChat(
        ChatRequest(MODEL, ({"role": "user", "content": "hello"},), 2, False, False),
        token_ids=(10, 11, 12),
        prepare_ms=0.25,
    )
    emitted: list[str] = []

    result = runtime.generate(prepared, emitted.append, lambda: False)

    assert target_model.seen_cache is dynamic_cache
    assert result.text == "hello"
    assert result.finish_reason == "stop"
    assert emitted == ["hello"]
    assert runtime._completed == 1
    assert not runtime.lock.locked()


def test_generate_reuses_decode_tensors_without_changing_greedy_streaming(monkeypatch: Any) -> None:
    import torch

    import kvt.arm as arm
    import kvt.serve as serve

    dynamic_cache = object()
    decode_caches = [object(), object(), object()]

    class Tokenizer:
        pieces = {1: "a", 3: "b", 4: "c"}

        def decode(self, ids: list[int], *, skip_special_tokens: bool) -> str:
            assert skip_special_tokens is True
            return "".join(self.pieces[token] for token in ids)

    class TargetModel:
        def __init__(self) -> None:
            self.parameter = torch.nn.Parameter(torch.zeros(1))
            self.calls: list[dict[str, Any]] = []

        def parameters(self) -> Any:
            yield self.parameter

        def __call__(self, **kwargs: Any) -> Any:
            call_index = len(self.calls)
            self.calls.append(
                {
                    "input_object": kwargs["input_ids"],
                    "input_value": kwargs["input_ids"].clone(),
                    "cache": kwargs["past_key_values"],
                    "position_object": kwargs["cache_position"],
                    "position_value": kwargs["cache_position"].clone(),
                    "position_ids_object": kwargs["position_ids"],
                }
            )
            next_token = (3, 4, 2)[call_index]
            logits = torch.zeros((1, 1, 5))
            logits[0, 0, next_token] = 5.0
            return SimpleNamespace(logits=logits, past_key_values=decode_caches[call_index])

    target_model = TargetModel()
    runtime = _generate_runtime(torch, Tokenizer(), target_model)
    monkeypatch.setattr(serve.serving_metrics, "attach_torch", lambda *_args: None)
    monkeypatch.setattr(arm, "bridged_prefix_cache", lambda *_args, **_kwargs: ())
    monkeypatch.setattr(
        arm,
        "run_on_prefix_dynamic",
        lambda *_args, **_kwargs: arm.DynamicBoundaryResult(
            logits=torch.tensor([[0.0, 5.0, 0.0, 0.0, 0.0]]),
            cache=dynamic_cache,
        ),
    )
    prepared = PreparedChat(
        ChatRequest(MODEL, ({"role": "user", "content": "hello"},), 4, False, False),
        token_ids=(10, 11, 12),
        prepare_ms=0.25,
    )
    emitted: list[str] = []

    result = runtime.generate(prepared, emitted.append, lambda: False)

    assert result.text == "abc"
    assert result.completion_tokens == 3
    assert result.finish_reason == "stop"
    assert emitted == ["a", "b", "c"]
    assert [call["input_value"].item() for call in target_model.calls] == [1, 3, 4]
    assert [call["position_value"].item() for call in target_model.calls] == [3, 4, 5]
    assert [call["cache"] for call in target_model.calls] == [dynamic_cache, *decode_caches[:2]]
    assert len({id(call["input_object"]) for call in target_model.calls}) == 1
    assert len({id(call["position_object"]) for call in target_model.calls}) == 1
    assert len({id(call["position_ids_object"]) for call in target_model.calls}) == 1
    assert all(
        call["position_object"].data_ptr() == call["position_ids_object"].data_ptr()
        for call in target_model.calls
    )


def test_generate_cancellation_still_releases_dynamic_cache_and_lock(monkeypatch: Any) -> None:
    import torch

    import kvt.arm as arm
    import kvt.serve as serve

    dynamic_cache = object()

    class Tokenizer:
        def decode(self, ids: list[int], *, skip_special_tokens: bool) -> str:
            return ""

    class TargetModel:
        def parameters(self) -> Any:
            yield torch.nn.Parameter(torch.zeros(1))

        def __call__(self, **_kwargs: Any) -> Any:
            pytest.fail("cancelled request reached decode forward")

    runtime = _generate_runtime(torch, Tokenizer(), TargetModel())
    monkeypatch.setattr(serve.serving_metrics, "attach_torch", lambda *_args: None)
    monkeypatch.setattr(arm, "bridged_prefix_cache", lambda *_args, **_kwargs: ())
    monkeypatch.setattr(
        arm,
        "run_on_prefix_dynamic",
        lambda *_args, **_kwargs: arm.DynamicBoundaryResult(
            logits=torch.tensor([[0.0, 5.0, 0.0]]),
            cache=dynamic_cache,
        ),
    )
    prepared = PreparedChat(
        ChatRequest(MODEL, ({"role": "user", "content": "hello"},), 1, False, False),
        token_ids=(10, 11, 12),
        prepare_ms=0.25,
    )
    checks = iter((False, True))

    with pytest.raises(ClientDisconnected):
        runtime.generate(prepared, pytest.fail, lambda: next(checks))

    assert runtime._cancelled == 1
    assert not runtime.lock.locked()


def test_stream_decoder_emits_only_new_stable_text() -> None:
    class Tokenizer:
        pieces = {1: "hel", 2: "lo", 3: " world"}

        def decode(self, ids: list[int], *, skip_special_tokens: bool) -> str:
            assert skip_special_tokens is True
            return "".join(self.pieces[token] for token in ids)

    decoder = StreamDecoder(Tokenizer())
    assert decoder.push(1) == "hel"
    assert decoder.push(2) == "lo"
    assert decoder.push(3) == " world"
    assert decoder.decoded == "hello world"


def test_mapper_digest_is_explicit_and_strict() -> None:
    assert validate_mapper_digest("A" * 64) == "a" * 64
    with pytest.raises(ValueError):
        validate_mapper_digest("rc-8660e1807241")


def test_kvt_cli_exposes_serve_with_explicit_artifact_identity() -> None:
    from kvt.cli import build_parser

    args = build_parser().parse_args([
        "--device", "cuda:1",
        "serve",
        "--mapper", "/artifacts/mapper.safetensors",
        "--mapper-digest", DIGEST,
        "--bind", "0.0.0.0",
        "--port", "9000",
    ])
    assert args.command == "serve"
    assert str(args.mapper) == "/artifacts/mapper.safetensors"
    assert args.mapper_digest == DIGEST
    assert args.device == "cuda:1"
    assert args.bind == "0.0.0.0"
    assert args.port == 9000


def test_post_health_contract(server: Any) -> None:
    status, headers, body = request(server, "POST", "/health")
    assert status == 200
    assert headers["content-type"] == "application/json"
    payload = json.loads(body)
    assert payload["status"] == "ready"
    assert payload["mapper"]["fused"] is True


def test_non_stream_chat_completion_contract(server: Any) -> None:
    status, headers, body = request(server, "POST", "/v1/chat/completions", base_payload())
    assert status == 200
    assert headers["content-type"] == "application/json"
    payload = json.loads(body)
    assert payload["object"] == "chat.completion"
    assert payload["model"] == MODEL
    assert payload["system_fingerprint"] == f"kvt-{DIGEST[:12]}"
    assert payload["choices"] == [
        {
            "index": 0,
            "message": {"role": "assistant", "content": "hello world", "refusal": None},
            "logprobs": None,
            "finish_reason": "stop",
        }
    ]
    assert payload["usage"] == {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}


def test_profiled_completion_preserves_payload_and_logs_request_id(
    server: Any, monkeypatch: Any, caplog: Any
) -> None:
    monkeypatch.setenv("KVT_PROFILE_PHASES", "1")
    with caplog.at_level(logging.INFO, logger="kvt.serve"):
        status, _, body = request(server, "POST", "/v1/chat/completions", base_payload())

    payload = json.loads(body)
    records = [json.loads(record.message) for record in caplog.records if record.message.startswith("{")]
    completion = next(record for record in records if record.get("event") == "kvt_request_complete")
    assert status == 200
    assert payload["choices"][0]["message"]["content"] == "hello world"
    assert completion["schema_version"] == 1
    assert completion["request_id"] == payload["id"]
    assert [phase["name"] for phase in completion["phases"]] == [
        "request_validation",
        "tokenization_chat_rendering",
        "json_write",
    ]


def test_profiled_malformed_request_logs_complete_correlated_lifecycle(
    server: Any, monkeypatch: Any, caplog: Any
) -> None:
    monkeypatch.setenv("KVT_PROFILE_PHASES", "1")
    connection = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=5)
    with caplog.at_level(logging.INFO, logger="kvt.serve"):
        connection.request(
            "POST",
            "/v1/chat/completions",
            body=b"{not-json",
            headers={"Content-Type": "application/json"},
        )
        response = connection.getresponse()
        body = response.read()
    connection.close()

    records = [json.loads(record.message) for record in caplog.records if record.message.startswith("{")]
    completions = [record for record in records if record.get("event") == "kvt_request_complete"]
    assert response.status == 400
    assert json.loads(body)["error"]["message"] == "request body must be valid UTF-8 JSON"
    assert len(completions) == 1
    completion = completions[0]
    assert completion["request_id"].startswith("chatcmpl-")
    assert [phase["name"] for phase in completion["phases"]] == ["request_validation", "json_write"]
    assert "model" not in completion
    assert "stream" not in completion
    assert "prompt_tokens" not in completion


def test_stream_chat_completion_sse_contract(server: Any) -> None:
    status, headers, body = request(
        server,
        "POST",
        "/v1/chat/completions",
        base_payload(stream=True, stream_options={"include_usage": True}),
    )
    assert status == 200
    assert headers["content-type"] == "text/event-stream"
    events = [line[len("data: "):] for line in body.decode().splitlines() if line.startswith("data: ")]
    assert events[-1] == "[DONE]"
    chunks = [json.loads(event) for event in events[:-1]]
    assert chunks[0]["choices"][0]["delta"] == {"role": "assistant", "content": ""}
    assert [chunk["choices"][0]["delta"]["content"] for chunk in chunks[1:3]] == ["hello ", "world"]
    assert chunks[3]["choices"][0]["finish_reason"] == "stop"
    assert chunks[4]["choices"] == []
    assert chunks[4]["usage"]["total_tokens"] == 5


def test_json_completions_reuse_one_http11_connection(server: Any) -> None:
    connection = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=5)
    bodies: list[dict[str, Any]] = []
    socket_object: Any = None
    try:
        for _ in range(2):
            response = post_chat(connection, base_payload())
            assert response.status == 200
            assert response.getheader("Content-Type") == "application/json"
            assert response.getheader("Connection") is None
            body = response.read()
            assert response.getheader("Content-Length") == str(len(body))
            assert response.will_close is False
            bodies.append(json.loads(body))
            if socket_object is None:
                socket_object = connection.sock
            else:
                assert connection.sock is socket_object
    finally:
        connection.close()

    for payload in bodies:
        assert payload == {
            "id": payload["id"],
            "object": "chat.completion",
            "created": payload["created"],
            "model": MODEL,
            "system_fingerprint": f"kvt-{DIGEST[:12]}",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "hello world", "refusal": None},
                    "logprobs": None,
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
        }
    assert server.runtime.completed == 2
    assert not server.runtime.lock.locked()


def test_stream_completions_finish_chunks_and_reuse_one_http11_connection(server: Any) -> None:
    connection = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=5)
    socket_object: Any = None
    try:
        for _ in range(2):
            response = post_chat(
                connection,
                base_payload(stream=True, stream_options={"include_usage": True}),
            )
            assert response.status == 200
            assert response.getheader("Content-Type") == "text/event-stream"
            assert response.getheader("Transfer-Encoding") == "chunked"
            assert response.getheader("Content-Length") is None
            assert response.getheader("Connection") is None
            assert response.chunked is True
            assert response.will_close is False
            body = response.read()
            if socket_object is None:
                socket_object = connection.sock
            else:
                assert connection.sock is socket_object

            events = [line[6:] for line in body.splitlines() if line.startswith(b"data: ")]
            first = json.loads(events[0])
            request_id = first["id"]
            created = first["created"]
            fingerprint = f"kvt-{DIGEST[:12]}"
            expected_payloads = [
                {
                    "id": request_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": MODEL,
                    "system_fingerprint": fingerprint,
                    "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "logprobs": None, "finish_reason": None}],
                },
                {
                    "id": request_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": MODEL,
                    "system_fingerprint": fingerprint,
                    "choices": [{"index": 0, "delta": {"content": "hello "}, "logprobs": None, "finish_reason": None}],
                },
                {
                    "id": request_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": MODEL,
                    "system_fingerprint": fingerprint,
                    "choices": [{"index": 0, "delta": {"content": "world"}, "logprobs": None, "finish_reason": None}],
                },
                {
                    "id": request_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": MODEL,
                    "system_fingerprint": fingerprint,
                    "choices": [{"index": 0, "delta": {}, "logprobs": None, "finish_reason": "stop"}],
                },
                {
                    "id": request_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": MODEL,
                    "system_fingerprint": fingerprint,
                    "choices": [],
                    "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
                },
            ]
            expected_body = b"".join(
                b"data: " + json.dumps(payload, separators=(",", ":")).encode() + b"\n\n"
                for payload in expected_payloads
            ) + b"data: [DONE]\n\n"
            assert body == expected_body
    finally:
        connection.close()

    assert server.runtime.completed == 2
    assert not server.runtime.lock.locked()


def test_http_validation_uses_openai_error_envelope(server: Any) -> None:
    status, _, body = request(
        server,
        "POST",
        "/v1/chat/completions",
        base_payload(temperature=0.7),
    )
    assert status == 400
    error = json.loads(body)["error"]
    assert error["type"] == "invalid_request_error"
    assert error["param"] == "temperature"
