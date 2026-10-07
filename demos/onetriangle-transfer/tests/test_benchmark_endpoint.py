from __future__ import annotations

from io import BytesIO
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import sys
import tempfile
import unittest
from unittest.mock import patch
from urllib.error import HTTPError


DEMO = Path(__file__).parents[1]


def _load():
    name = "onetriangle_benchmark_endpoint_test"
    spec = importlib.util.spec_from_file_location(name, DEMO / "benchmark_endpoint.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


benchmark = _load()


class _Response:
    def __init__(self, body, status=200):
        self.body = json.dumps(body).encode()
        self.status = status

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self):
        return self.body


class FakeClient:
    def __init__(self):
        self.payloads = []

    def get(self, path):
        if path == "/health":
            body = {"status": "ready", "ready": True, "sessions": 0}
        elif path == "/api/health":
            body = {
                "status": "ready",
                "ready": True,
                "sessions": 0,
                "cache_bytes": 0,
            }
        elif path == "/v1/models":
            body = {
                "object": "list",
                "data": [{"id": "qwen3-8b"}, {"id": benchmark.TARGET_MODEL}],
            }
        else:
            raise AssertionError(path)
        return {"status": 200, "body": body, "client_full_response_ms": 0.5}

    def chat(self, payload):
        self.payloads.append(payload)
        if payload.get("stream") is True or "tools" in payload:
            raise benchmark.EndpointError(
                400,
                {
                    "error": {
                        "message": "unsupported option",
                        "type": "invalid_request_error",
                    }
                },
            )
        context = payload.get("context")
        query = payload.get("messages", [{}])[0].get("content", "")
        if context is None:
            prompt = payload["messages"][0]["content"]
        else:
            prompt = context + " " + query
        if "changed-value" in prompt:
            text = "changed-value"
        elif "No deployment document" in prompt:
            text = "unknown"
        else:
            text = "gold-value"
        token_ids = [10, 11]
        prompt_tokens = len(prompt.split())
        target_prompt_tokens = max(1, len(query.split()))
        mapped_prefix_tokens = prompt_tokens - target_prompt_tokens
        body = {
            "id": "chatcmpl-fake",
            "object": "chat.completion",
            "model": benchmark.TARGET_MODEL,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": text},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": len(token_ids),
                "total_tokens": prompt_tokens + len(token_ids),
            },
            "onetriangle": {
                "mode": payload.get("mode", "onetriangle"),
                "token_ids": token_ids,
                "target_forward_lengths": [target_prompt_tokens, 1],
                "target_prompt_tokens": target_prompt_tokens,
                "mapped_prefix_tokens": mapped_prefix_tokens,
                "mapper": {"sha256": "fake-mapper-sha256"},
                "timing_ms": {
                    "first_target_forward": 3.0,
                    "first_token": 4.0,
                    "total": 5.0,
                },
            },
        }
        return {"status": 200, "body": body, "client_full_response_ms": 7.0}


class LatencyErrorClient(FakeClient):
    def chat(self, payload):
        context = payload.get("context")
        if context is None:
            context = payload.get("messages", [{}])[0].get("content", "")
        if (
            " note note" in context
            and payload.get("mode") == "normal"
            and payload.get("max_tokens") == 32
        ):
            raise benchmark.EndpointError(
                400,
                {"error": {"message": "request exceeds token budget"}},
                client_full_response_ms=2.0,
            )
        return super().chat(payload)


def _dataset():
    test = [
        {
            "id": "test-v4-document-1",
            "context": "The active value is gold-value.",
            "questions": [
                {
                    "query": f"Return gold value {index}.",
                    "answer": "gold-value",
                    "category": f"category-{index}",
                }
                for index in range(4)
            ],
            "control": {
                "wrong_context": "The active value is changed-value.",
                "wrong_context_question0_answer": "changed-value",
            },
        }
    ]
    return {
        "metadata": {
            "schema": "onetriangle.synthetic-operational-qa.v4",
            "test_split_sealed_before_training": True,
            "test_split_sha256": benchmark.hashlib.sha256(
                benchmark._canonical_json(test)
            ).hexdigest(),
        },
        "splits": {"train": [], "dev": [], "test": test},
    }


class ClientCase(unittest.TestCase):
    def test_stdlib_client_sends_json_to_real_endpoint_path(self):
        observed = {}

        def fake_urlopen(request, timeout):
            observed["url"] = request.full_url
            observed["payload"] = json.loads(request.data)
            observed["timeout"] = timeout
            return _Response({"object": "chat.completion"})

        client = benchmark.EndpointClient("http://127.0.0.1:9000", timeout=12)
        with patch.object(benchmark, "urlopen", side_effect=fake_urlopen):
            result = client.chat({"model": "qwen3-32b"})
        self.assertEqual(
            observed["url"], "http://127.0.0.1:9000/v1/chat/completions"
        )
        self.assertEqual(observed["payload"], {"model": "qwen3-32b"})
        self.assertEqual(observed["timeout"], 12)
        self.assertEqual(result["status"], 200)
        self.assertGreaterEqual(result["client_full_response_ms"], 0)

    def test_stdlib_client_preserves_openai_error_body(self):
        body = {"error": {"message": "bad mode", "param": "mode"}}
        error = HTTPError(
            "http://127.0.0.1/v1/chat/completions",
            400,
            "Bad Request",
            {},
            BytesIO(json.dumps(body).encode()),
        )
        client = benchmark.EndpointClient("http://127.0.0.1")
        with patch.object(benchmark, "urlopen", side_effect=error):
            with self.assertRaises(benchmark.EndpointError) as caught:
                client.chat({"mode": "bad"})
        self.assertEqual(caught.exception.status, 400)
        self.assertEqual(caught.exception.body, body)


class BenchmarkCase(unittest.TestCase):
    def test_request_formats_change_only_the_context_boundary(self):
        messages = benchmark.chat_payload(
            "context", "query", mode="normal", request_format="messages"
        )
        separated = benchmark.chat_payload(
            "context", "query", mode="normal", request_format="context"
        )
        self.assertEqual(messages["messages"][0]["content"], "context\n\nquery")
        self.assertNotIn("context", messages)
        self.assertEqual(separated["context"], "context")
        self.assertEqual(separated["messages"][0]["content"], "query")
        for key in (
            "model",
            "mode",
            "max_tokens",
            "temperature",
            "top_p",
            "top_k",
            "seed",
        ):
            self.assertEqual(messages[key], separated[key])

    def test_full_benchmark_persists_raw_responses_quality_controls_and_timings(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset_path = root / "datasets-v4.json"
            output = root / "endpoint-benchmark.json"
            dataset_path.write_text(json.dumps(_dataset()))
            args = SimpleNamespace(
                base_url="http://127.0.0.1:9000",
                dataset=dataset_path,
                output=output,
                documents=1,
                request_format="messages",
                latency_lengths=[64],
                latency_repetitions=3,
            )
            client = FakeClient()
            artifact = benchmark.run_benchmark(args, client=client)
            self.assertEqual(artifact["status"], "complete")
            self.assertEqual(len(artifact["rows"]), 8)
            self.assertEqual(len(artifact["latency"]), 6)
            self.assertEqual(len(artifact["latency_warmups"]), 2)
            self.assertTrue(all(row["correct"] for row in artifact["rows"]))
            self.assertTrue(
                all(item["accuracy"] == 1 for item in artifact["summary"]["quality"])
            )
            self.assertEqual(
                {row["actual_prompt_tokens"] for row in artifact["latency"]}, {9}
            )
            self.assertTrue(output.is_file())
            self.assertFalse(output.with_suffix(".json.partial").exists())
            saved = json.loads(output.read_text())
            self.assertIn("target_forward_lengths", saved["rows"][0]["response"]["onetriangle"])
            controls = saved["controls"]
            self.assertTrue(all(item["passed"] for item in controls))
            self.assertTrue(saved["summary"]["controls"]["all_passed"])
            self.assertEqual(
                saved["provenance"]["mapper_sha256"], "fake-mapper-sha256"
            )
            self.assertGreater(saved["provenance"]["audited_mapped_responses"], 0)
            self.assertEqual(
                saved["service"]["runtime_health_after"]["body"]["sessions"], 0
            )
            seeded = [
                payload
                for payload in client.payloads
                if payload.get("seed") == 20261007
            ]
            self.assertTrue(seeded)
            self.assertTrue(all(payload["temperature"] == 0.7 for payload in seeded))
            self.assertTrue(all(payload["top_p"] == 0.9 for payload in seeded))
            self.assertTrue(all(payload["top_k"] == 20 for payload in seeded))

            with self.assertRaises(FileExistsError):
                benchmark.run_benchmark(args, client=client)

    def test_latency_token_budget_errors_are_retained_without_losing_other_evidence(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset_path = root / "datasets-v4.json"
            output = root / "endpoint-benchmark.json"
            dataset_path.write_text(json.dumps(_dataset()))
            args = SimpleNamespace(
                base_url="http://127.0.0.1:9000",
                dataset=dataset_path,
                output=output,
                documents=1,
                request_format="context",
                latency_lengths=[600],
                latency_repetitions=3,
            )
            artifact = benchmark.run_benchmark(args, client=LatencyErrorClient())
            self.assertEqual(artifact["status"], "complete")
            normal = next(
                item
                for item in artifact["summary"]["latency"]
                if item["mode"] == "normal"
            )
            onetriangle = next(
                item
                for item in artifact["summary"]["latency"]
                if item["mode"] == "onetriangle"
            )
            self.assertEqual(normal["errors"], 3)
            self.assertEqual(normal["successful_repetitions"], 0)
            self.assertEqual(onetriangle["successful_repetitions"], 3)
            self.assertTrue(output.is_file())


if __name__ == "__main__":
    unittest.main()
