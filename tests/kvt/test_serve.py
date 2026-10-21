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
    GenerationResult,
    KVTChatRuntime,
    KVTHTTPServer,
    PreparedChat,
    ServiceLimits,
    StreamDecoder,
    _DecodeStepBuffers,
    validate_mapper_digest,
    validate_request,
)

MODEL = "kvt-qwen3-1.7b-to-8b"
DIGEST = "a" * 64


class FakeRuntime:
    model_id = MODEL
    mapper_digest = DIGEST
    limits = ServiceLimits(max_context_tokens=128, max_new_tokens=16)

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
        assert cancelled() is False
        emit("hello ")
        emit("world")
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


def test_decode_step_buffers_allocate_once_and_update_in_place() -> None:
    class Tensor:
        def __init__(self, shape: tuple[int, ...], *, dtype: Any, device: Any) -> None:
            self.shape = shape
            self.dtype = dtype
            self.device = device
            self.fills: list[int] = []
            self.view_source: Tensor | None = None

        def unsqueeze(self, dim: int) -> Tensor:
            assert self.shape == (1,)
            assert dim == 0
            view = Tensor((1, 1), dtype=self.dtype, device=self.device)
            view.view_source = self
            return view

        def fill_(self, value: int) -> Tensor:
            self.fills.append(value)
            return self

    class Torch:
        long = object()

        def __init__(self) -> None:
            self.allocations: list[Tensor] = []

        def empty(self, shape: tuple[int, ...], *, dtype: Any, device: Any) -> Tensor:
            tensor = Tensor(shape, dtype=dtype, device=device)
            self.allocations.append(tensor)
            return tensor

    torch = Torch()
    buffers = _DecodeStepBuffers.allocate(torch, "cuda:0")
    identities = tuple(map(id, (buffers.input_ids, buffers.cache_position, buffers.position_ids)))

    buffers.write(token=42, position=17)
    buffers.write(token=7, position=18)

    assert len(torch.allocations) == 2
    assert buffers.input_ids.shape == (1, 1)
    assert buffers.cache_position.shape == (1,)
    assert buffers.position_ids.shape == (1, 1)
    assert buffers.position_ids.view_source is buffers.cache_position
    assert buffers.input_ids.fills == [42, 7]
    assert buffers.cache_position.fills == [17, 18]
    assert tuple(map(id, (buffers.input_ids, buffers.cache_position, buffers.position_ids))) == identities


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
