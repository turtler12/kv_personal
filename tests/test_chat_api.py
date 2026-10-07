"""Contract and transport tests for the OpenAI-compatible chat endpoint."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen


ROOT = Path(__file__).parents[1]
DEMO = ROOT / "demos" / "onetriangle-transfer"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


chat = _load("onetriangle_chat_test", DEMO / "chat.py")
server_module = _load("onetriangle_server_chat_test", DEMO / "server.py")


class FakeChatEngine:
    def __init__(self, *, ready: bool = True, mapper_loaded: bool = True):
        self.ready = ready
        self.mapper_loaded = mapper_loaded
        self.requests = []
        self.started = threading.Event()
        self.release = threading.Event()
        self.block = False

    def models(self):
        return {
            "models": [
                {"id": "qwen3-8b", "loaded": self.ready},
                {"id": "qwen3-32b", "loaded": self.ready},
            ],
            "mapped_edges": [
                {
                    "source": "qwen3-8b",
                    "target": "qwen3-32b",
                    "loaded": self.mapper_loaded,
                }
            ],
        }

    def health(self):
        return {
            "status": "ready" if self.ready else "idle",
            "ready": self.ready,
            "error": None,
            "loaded_models": ["qwen3-8b", "qwen3-32b"] if self.ready else [],
            "loaded_mappers": ["qwen3-8b->qwen3-32b"] if self.mapper_loaded else [],
        }

    def chat_completion(self, payload):
        request = chat.validate_chat_request(payload, engine=self)
        self.requests.append(request)
        if self.block:
            self.started.set()
            if not self.release.wait(2):
                raise RuntimeError("fake generation was not released")
        return chat.format_chat_completion(
            {
                "model": request["model"],
                "mode": request["mode"],
                "text": "The endpoint works.",
                "prompt_tokens": 7,
                "completion_tokens": 4,
                "finish_reason": "stop",
                "token_ids": [1, 2, 3, 4],
                "target_forward_lengths": [1, 1, 1, 1],
                "timing_ms": {"total": 12.5},
            }
        )


class ValidationCase(unittest.TestCase):
    def setUp(self):
        self.engine = FakeChatEngine()
        self.payload = {
            "model": "qwen3-32b",
            "messages": [{"role": "user", "content": "Say hello"}],
        }

    def test_defaults_and_supported_sampling_values_are_canonical(self):
        request = chat.validate_chat_request(self.payload, engine=self.engine)
        self.assertEqual(request["mode"], "normal")
        self.assertEqual(request["max_tokens"], 128)
        self.assertEqual(request["temperature"], 0.0)
        self.assertEqual(request["top_p"], 1.0)
        self.assertEqual(request["top_k"], 0)
        self.assertEqual(request["seed"], 0)

        request = chat.validate_chat_request(
            {
                **self.payload,
                "mode": "normal",
                "max_tokens": 9,
                "temperature": 0.7,
                "top_p": 0.9,
                "top_k": 20,
                "seed": 42,
                "stream": False,
            },
            engine=self.engine,
        )
        self.assertEqual(
            {
                key: request[key]
                for key in ("max_tokens", "temperature", "top_p", "top_k", "seed")
            },
            {
                "max_tokens": 9,
                "temperature": 0.7,
                "top_p": 0.9,
                "top_k": 20,
                "seed": 42,
            },
        )

    def test_unknown_multimodal_streaming_and_unmapped_requests_are_rejected(self):
        cases = [
            ({**self.payload, "tools": []}, "tools"),
            ({**self.payload, "stream": True}, "stream"),
            (
                {
                    **self.payload,
                    "messages": [
                        {"role": "user", "content": [{"type": "text"}]}
                    ],
                },
                "messages.0.content",
            ),
            ({**self.payload, "model": "qwen3-8b", "mode": "onetriangle"}, "model"),
            ({**self.payload, "mode": []}, "mode"),
            (
                {
                    **self.payload,
                    "messages": [{"role": [], "content": "hello"}],
                },
                "messages.0.role",
            ),
            ({**self.payload, "temperature": float("nan")}, "temperature"),
            ({**self.payload, "temperature": 10**400}, "temperature"),
            ({**self.payload, "mode": "onetriangle"}, "context"),
            ({**self.payload, "context": " "}, "context"),
            ({**self.payload, "context": None}, "context"),
            ({**self.payload, "context": "facts", "messages": [
                {"role": "system", "content": "Brief"},
                {"role": "user", "content": "Who?"},
            ]}, "messages"),
        ]
        for payload, param in cases:
            with self.subTest(param=param):
                with self.assertRaises(chat.ChatValidationError) as caught:
                    chat.validate_chat_request(payload, engine=self.engine)
                self.assertEqual(caught.exception.param, param)

    def test_validated_text_can_be_tokenized_by_a_real_lightweight_tokenizer(self):
        try:
            from tokenizers import Tokenizer
            from tokenizers.models import WordLevel
            from tokenizers.pre_tokenizers import Whitespace
        except ImportError:
            self.skipTest("tokenizers is not installed")
        tokenizer = Tokenizer(
            WordLevel(
                {"[UNK]": 0, "system": 1, "Be": 2, "brief": 3, "Say": 4, "hello": 5},
                unk_token="[UNK]",
            )
        )
        tokenizer.pre_tokenizer = Whitespace()
        request = chat.validate_chat_request(
            {
                **self.payload,
                "messages": [
                    {"role": "system", "content": "Be brief"},
                    {"role": "user", "content": "Say hello"},
                ],
            },
            engine=self.engine,
        )
        encoded = tokenizer.encode(
            " ".join(message["content"] for message in request["messages"])
        )
        self.assertEqual(encoded.ids, [2, 3, 4, 5])


class TransportCase(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.engine = FakeChatEngine()
        self.server = server_module.StudioServer(
            ("127.0.0.1", 0),
            engine=self.engine,
            results=Path(self.tempdir.name),
            chat_enabled=True,
        )
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.base_url = f"http://127.0.0.1:{self.server.server_port}"

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(2)
        self.tempdir.cleanup()

    def request(self, path, *, payload=None, content_type="application/json"):
        data = None if payload is None else json.dumps(payload).encode()
        headers = {} if data is None else {"Content-Type": content_type}
        request = Request(self.base_url + path, data=data, headers=headers)
        try:
            with urlopen(request, timeout=2) as response:
                return response.status, json.load(response)
        except HTTPError as error:
            return error.code, json.load(error)

    def payload(self):
        return {
            "model": "qwen3-32b",
            "messages": [{"role": "user", "content": "private prompt marker"}],
            "context": "private context marker",
            "mode": "onetriangle",
            "max_tokens": 8,
        }

    def test_health_models_and_chat_response_are_openai_compatible(self):
        status, health = self.request("/health")
        self.assertEqual(status, 200)
        self.assertTrue(health["ready"])
        status, models = self.request("/v1/models")
        self.assertEqual(status, 200)
        self.assertEqual(models["object"], "list")
        self.assertEqual(
            [item["id"] for item in models["data"]], ["qwen3-8b", "qwen3-32b"]
        )

        status, response = self.request("/v1/chat/completions", payload=self.payload())
        self.assertEqual(status, 200)
        self.assertEqual(response["object"], "chat.completion")
        self.assertEqual(
            response["choices"][0]["message"]["content"], "The endpoint works."
        )
        self.assertEqual(response["usage"]["total_tokens"], 11)
        self.assertEqual(
            response["onetriangle"]["target_forward_lengths"], [1, 1, 1, 1]
        )

        audit = (Path(self.tempdir.name) / "events.jsonl").read_text()
        self.assertNotIn("private prompt marker", audit)
        self.assertNotIn("The endpoint works", audit)
        self.assertNotIn("token_ids", audit)

    def test_mapper_is_required_for_ready_health(self):
        self.engine.mapper_loaded = False
        status, health = self.request("/health")
        self.assertEqual(status, 503)
        self.assertFalse(health["ready"])

    def test_validation_errors_use_openai_shape_and_identify_parameter(self):
        status, response = self.request(
            "/v1/chat/completions", payload={**self.payload(), "stream": True}
        )
        self.assertEqual(status, 400)
        self.assertEqual(response["error"]["type"], "invalid_request_error")
        self.assertEqual(response["error"]["param"], "stream")

    def test_concurrent_chat_request_is_bounded(self):
        self.engine.block = True
        first = []
        worker = threading.Thread(
            target=lambda: first.append(
                self.request("/v1/chat/completions", payload=self.payload())
            )
        )
        worker.start()
        self.assertTrue(self.engine.started.wait(1))
        status, response = self.request("/v1/chat/completions", payload=self.payload())
        self.assertEqual(status, 429)
        self.assertIn("busy", response["error"]["message"])
        self.engine.release.set()
        worker.join(2)
        self.assertEqual(first[0][0], 200)


if __name__ == "__main__":
    unittest.main()


def test_http_with_actual_tiny_qwen_runtime_and_failure_recovery(tmp_path):
    fixtures = _load("onetriangle_http_tiny_fixtures", DEMO / "tests/test_chat_engine.py")
    engine = fixtures._engine()
    engine.prepare_chat()
    service = server_module.StudioServer(
        ("127.0.0.1", 0), engine=engine, results=tmp_path, chat_enabled=True
    )
    worker = threading.Thread(target=service.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    worker.start()
    base = f"http://127.0.0.1:{service.server_address[1]}"

    def call(payload):
        req = Request(base + "/v1/chat/completions", data=json.dumps(payload).encode(),
                      headers={"Content-Type": "application/json"})
        try:
            with urlopen(req, timeout=10) as response:
                return response.status, json.load(response)
        except HTTPError as error:
            return error.code, json.load(error)

    payload = {"model": "target", "messages": [{"role": "user", "content": "hello"}],
               "context": "The owner is Ana.",
               "mode": "onetriangle", "max_tokens": 3, "temperature": 0.7, "seed": 42}
    try:
        with urlopen(base + "/health", timeout=10) as response:
            assert json.load(response)["ready"] is True
        status, first = call(payload)
        assert status == 200
        assert first["onetriangle"]["target_forward_lengths"][0] == first["onetriangle"]["target_prompt_tokens"]
        assert all(n == 1 for n in first["onetriangle"]["target_forward_lengths"][1:])
        assert first["onetriangle"]["prefill_boundary"] == "context"
        assert "path" not in first["onetriangle"]["mapper"]
        assert call(payload)[1]["onetriangle"]["token_ids"] == first["onetriangle"]["token_ids"]
        status, normal = call({**payload, "mode": "normal"})
        assert status == 200
        assert normal["onetriangle"]["target_forward_lengths"][0] == normal["usage"]["prompt_tokens"]
        assert engine.health()["sessions"] == 0
        assert call({**payload, "stream": True})[0] == 400

        def fail(_pairs):
            raise RuntimeError("sensitive-internal-path-must-not-be-returned")

        engine._mappers[("source", "target")].packed.map = fail
        status, failure = call(payload)
        assert status == 500
        assert "sensitive-internal" not in json.dumps(failure)
        # A mapping error must not silently run native prefill or retain admission.
        assert call({**payload, "mode": "normal"})[0] == 200
        assert engine.health()["sessions"] == 0
    finally:
        service.shutdown()
        service.server_close()
        worker.join(timeout=5)
