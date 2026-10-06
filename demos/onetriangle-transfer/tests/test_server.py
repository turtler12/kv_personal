"""Dependency-free transport tests for the local Cache Studio server."""

from __future__ import annotations

import importlib.util
import hashlib
import json
import math
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen


ROOT = Path(__file__).parents[1]


def _load_server_module():
    spec = importlib.util.spec_from_file_location(
        "onetriangle_transfer_server", ROOT / "server.py"
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


server_module = _load_server_module()


class FakeEngine:
    """Small deterministic runtime; it never loads models or touches a GPU."""

    models_available = {"qwen3-instruct", "qwen3-thinking"}

    def __init__(self, *, block_prefill: bool = False):
        self.caches: dict[str, dict] = {}
        self.calls: list[tuple[str, dict]] = []
        self.block_prefill = block_prefill
        self.prefill_started = threading.Event()
        self.release_prefill = threading.Event()

    def health(self):
        return {"status": "ready", "ready": True, "sessions": len(self.caches)}

    def models(self):
        return {"models": sorted(self.models_available)}

    def prefill(self, model, context):
        self.calls.append(("prefill", {"model": model, "context": context}))
        if model not in self.models_available:
            raise ValueError("unknown model")
        if not isinstance(context, str) or not context.strip():
            raise ValueError("context must be a non-empty string")
        if self.block_prefill:
            self.prefill_started.set()
            if not self.release_prefill.wait(2):
                raise RuntimeError("test prefill was not released")
        cache_id = f"cache-{len(self.caches) + 1}"
        self.caches[cache_id] = {"model": model, "context": context}
        return {
            "id": cache_id,
            "model": model,
            "context_tokens": len(context.split()),
            "cache_bytes": len(context.encode()),
            "prefill_ms": 1.25,
            "context_sha256": "fake-context-hash",
        }

    def transfer(self, source, target, mode="direct", refresh_tokens=0):
        self.calls.append(
            (
                "transfer",
                {
                    "source": source,
                    "target": target,
                    "mode": mode,
                    "refresh_tokens": refresh_tokens,
                },
            )
        )
        if source not in self.caches:
            raise KeyError("unknown cache id")
        if target not in self.models_available:
            raise ValueError("unknown model")
        if mode not in {"direct", "refresh", "native"}:
            raise ValueError("unsupported mode")
        if (
            not isinstance(refresh_tokens, int)
            or isinstance(refresh_tokens, bool)
            or refresh_tokens < 0
        ):
            raise ValueError("refresh_tokens must be a non-negative integer")
        cache_id = f"cache-{len(self.caches) + 1}"
        self.caches[cache_id] = {
            "model": target,
            "context": self.caches[source]["context"],
        }
        return {
            "id": cache_id,
            "source_id": source,
            "model": target,
            "mode": mode,
            "transfer_ms": 0.5,
            "refresh_ms": 0.0,
            "refreshed_tokens": refresh_tokens,
            "saved_prefill_tokens": 2,
            "context_tokens": 2,
            "cache_bytes": 8,
            "approximate": source != target,
        }

    def decode(
        self,
        cache,
        query,
        max_new_tokens=128,
        *,
        thinking=False,
        temperature=0.0,
        top_p=1.0,
        top_k=0,
        seed=0,
    ):
        self.calls.append(
            (
                "decode",
                {
                    "cache": cache,
                    "query": query,
                    "max_new_tokens": max_new_tokens,
                    "thinking": thinking,
                    "temperature": temperature,
                    "top_p": top_p,
                    "top_k": top_k,
                    "seed": seed,
                },
            )
        )
        if cache not in self.caches:
            raise KeyError("unknown cache id")
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string")
        if (
            not isinstance(max_new_tokens, int)
            or isinstance(max_new_tokens, bool)
            or not 1 <= max_new_tokens <= 4096
        ):
            raise ValueError("max_new_tokens must be between 1 and 4096")
        if not isinstance(thinking, bool):
            raise ValueError("thinking must be a boolean")
        if (
            isinstance(temperature, bool)
            or not isinstance(temperature, (int, float))
            or not math.isfinite(temperature)
            or not 0 <= temperature <= 100
        ):
            raise ValueError("temperature must be between 0 and 100")
        if (
            isinstance(top_p, bool)
            or not isinstance(top_p, (int, float))
            or not math.isfinite(top_p)
            or not 0 < top_p <= 1
        ):
            raise ValueError("top_p must be greater than 0 and at most 1")
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 0:
            raise ValueError("top_k must be a non-negative integer")
        if (
            isinstance(seed, bool)
            or not isinstance(seed, int)
            or not 0 <= seed <= 2**63 - 1
        ):
            raise ValueError("seed must be an integer between 0 and 2^63 - 1")
        return {
            "id": cache,
            "model": self.caches[cache]["model"],
            "text": f"answer: {query}",
            "generated_tokens": min(2, max_new_tokens),
            "decode_ms": 0.25,
            "tokens_per_second": 8000.0,
            "approximate": False,
            "sampling_policy": {
                "mode": "greedy" if temperature == 0 else "sample",
                "temperature": float(temperature),
                "top_p": 1.0 if temperature == 0 else float(top_p),
                "top_k": 0 if temperature == 0 else top_k,
                "seed": None if temperature == 0 else seed,
            },
        }

    def delete(self, cache):
        self.calls.append(("delete", {"cache": cache}))
        if cache not in self.caches:
            raise KeyError("unknown cache id")
        del self.caches[cache]
        return {"id": cache, "deleted": True}


class ServerCase(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.engine = FakeEngine()
        self.qasper_results = Path(self.tempdir.name) / "qasper"
        self.musique_results = Path(self.tempdir.name) / "musique"
        self.server = server_module.StudioServer(
            ("127.0.0.1", 0),
            engine=self.engine,
            results=Path(self.tempdir.name),
            qasper_results_path=self.qasper_results,
            musique_results_path=self.musique_results,
        )
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.base_url = f"http://127.0.0.1:{self.server.server_port}"

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(2)
        self.tempdir.cleanup()

    def request(self, path, *, payload=None, headers=None, method=None):
        body = None if payload is None else json.dumps(payload).encode()
        request_headers = dict(headers or {})
        request = Request(
            self.base_url + path, data=body, headers=request_headers, method=method
        )
        try:
            with urlopen(request, timeout=2) as response:
                raw = response.read()
                return (
                    response.status,
                    response.headers,
                    json.loads(raw) if raw else None,
                )
        except HTTPError as error:
            raw = error.read()
            return error.code, error.headers, json.loads(raw) if raw else None

    def post(self, path, payload, *, headers=None):
        all_headers = {"Content-Type": "application/json"}
        all_headers.update(headers or {})
        return self.request(path, payload=payload, headers=all_headers)

    def test_acceptance_badge_requires_matching_benchmark_hash(self):
        root = Path(self.tempdir.name)
        benchmark = b'{"status":"complete","rows":[],"summary":{}}'
        (root / "benchmark.json").write_bytes(benchmark)
        audit = {
            "overall_acceptance_passed": True,
            "input_hashes": {
                "benchmark_json_sha256": hashlib.sha256(benchmark).hexdigest()
            },
        }
        (root / "independent-verification.json").write_text(json.dumps(audit))
        status, _, result = self.request("/api/results")
        self.assertEqual(status, 200)
        self.assertEqual(result["verification"], audit)
        (root / "benchmark.json").write_bytes(benchmark + b"\n")
        status, _, result = self.request("/api/results")
        self.assertEqual(status, 200)
        self.assertNotIn("verification", result)

    def test_reasoning_results_require_the_active_mapper(self):
        root = Path(self.tempdir.name)
        (root / "benchmark.json").write_text(
            json.dumps({"provenance": {"mapper_sha256": "active"}})
        )
        probe = {
            "status": "complete",
            "provenance": {"mapper_sha256": "old"},
            "summary": {"arms": []},
        }
        path = root / "thinking-v4.json"
        path.write_text(json.dumps(probe))
        _, _, result = self.request("/api/results")
        self.assertNotIn("thinking", result)
        probe["provenance"]["mapper_sha256"] = "active"
        path.write_text(json.dumps(probe))
        _, _, result = self.request("/api/results")
        self.assertEqual(result["thinking"], probe)

    def test_qasper_route_is_pending_until_complete_and_never_exposes_test_data(self):
        status, _, result = self.request("/api/qasper")
        self.assertEqual(status, 200)
        self.assertEqual(result["status"], "pending")
        self.assertIsNone(result["selection"])

        data = self.qasper_results / "data"
        data.mkdir(parents=True)
        selection = {
            "status": "frozen",
            "schema": "onetriangle.qasper-selection.v2",
            "selection_semantic_sha256": "semantic",
            "provenance": {
                "dataset_id": "allenai/qasper",
                "dataset_revision": "revision",
                "test_split_accessed": False,
                "validation": {"split": "validation"},
                "source_model_id": "Qwen/Qwen3-8B",
                "source_model_revision": "source-revision",
                "target_model_id": "Qwen/Qwen3-32B",
                "target_model_revision": "target-revision",
                "mapper_sha256": "mapper",
            },
            "constraints": {"papers": 1, "questions_per_paper": 1},
            "missingness": {},
            "eligibility": [
                {
                    "paper_id": "paper-1",
                    "eligible": True,
                    "exclusion_reasons": [],
                }
            ],
            "papers": [
                {
                    "paper_id": "paper-1",
                    "title": "Public validation paper",
                    "selection_rank": 1,
                    "context": "Public paper context",
                    "context_sha256": "context-sha",
                    "context_chars": 20,
                    "prefix_tokens": 4,
                    "content_audit": {"missing_fields": []},
                    "questions": [
                        {
                            "question_id": "question-1",
                            "question": "What is public?",
                            "query": "Question: What is public?\nAnswer:",
                            "references": [{"text": "Public", "type": "extractive"}],
                        }
                    ],
                }
            ],
        }
        selection_bytes = json.dumps(selection).encode()
        (data / "qasper-selection.json").write_bytes(selection_bytes)
        status, _, result = self.request("/api/qasper")
        self.assertEqual(status, 200)
        self.assertEqual(result["status"], "pending")
        self.assertEqual(result["selection"]["split"], "validation")
        self.assertFalse(result["selection"]["test_split_accessed"])
        self.assertEqual(
            result["selection"]["papers"][0]["context"], "Public paper context"
        )

        artifact = {
            "status": "running",
            "evaluable": False,
            "provenance": {
                "selection_file_sha256": hashlib.sha256(selection_bytes).hexdigest()
            },
            "coverage": {
                "expected_case_arms": 3,
                "observed_case_arms": 2,
                "complete": False,
            },
            "partial_diagnostics": {"must_not_be_exposed": True},
        }
        (self.qasper_results / "qasper-v4-baseline.json").write_text(
            json.dumps(artifact)
        )
        status, _, result = self.request("/api/qasper")
        self.assertEqual(status, 200)
        self.assertEqual(result["status"], "running")
        self.assertFalse(result["evaluable"])
        self.assertEqual(result["coverage"]["observed_case_arms"], 2)
        self.assertNotIn("summary", result)
        self.assertNotIn("partial_diagnostics", result)

    def test_qasper_complete_result_and_report_are_json_objects_with_allowlisted_artifacts(
        self,
    ):
        data = self.qasper_results / "data"
        data.mkdir(parents=True)
        selection = {
            "status": "frozen",
            "schema": "onetriangle.qasper-selection.v2",
            "selection_semantic_sha256": "semantic",
            "provenance": {
                "dataset_id": "allenai/qasper",
                "dataset_revision": "revision",
                "test_split_accessed": False,
                "validation": {"split": "validation"},
            },
            "constraints": {},
            "missingness": {},
            "eligibility": [],
            "papers": [],
        }
        selection_bytes = json.dumps(selection).encode()
        (data / "qasper-selection.json").write_bytes(selection_bytes)
        artifact = {
            "status": "complete",
            "evaluable": True,
            "provenance": {
                "selection_file_sha256": hashlib.sha256(selection_bytes).hexdigest()
            },
            "coverage": {"complete": True},
            "summary": {"arms": [{"arm": "mapped", "answer_f1": 0.25}]},
            "rows": [{"paper_id": "paper", "question_id": "question"}],
        }
        artifact_bytes = json.dumps(artifact).encode()
        (self.qasper_results / "qasper-v4-baseline.json").write_bytes(artifact_bytes)
        report = {
            "decision": {"status": "stop-no-transfer-utility", "text": "Not useful."},
            "input_hashes": {
                "evaluation_sha256": hashlib.sha256(artifact_bytes).hexdigest()
            },
        }
        (self.qasper_results / "qasper-report.json").write_text(json.dumps(report))
        figure = b"fake-png"
        (self.qasper_results / "qasper-answer-f1.png").write_bytes(figure)

        status, _, result = self.request("/api/qasper")
        self.assertEqual(status, 200)
        self.assertIsInstance(result["summary"], dict)
        self.assertIsInstance(result["report"], dict)
        self.assertEqual(result["report"]["decision"]["text"], "Not useful.")
        self.assertEqual(result["figures"], ["qasper-answer-f1.png"])

        with urlopen(
            self.base_url + "/qasper-artifacts/qasper-answer-f1.png", timeout=2
        ) as response:
            self.assertEqual(response.read(), figure)
        status, _, body = self.request("/qasper-artifacts/../server.py")
        self.assertEqual(status, 404)
        self.assertEqual(body["error"], "Artifact not found.")

    def test_musique_route_requires_complete_hash_matched_artifacts_and_allowlists_files(
        self,
    ):
        status, _, result = self.request("/api/musique")
        self.assertEqual(status, 200)
        self.assertEqual(result["status"], "pending")
        self.musique_results.mkdir(parents=True)
        native = {
            "status": "complete",
            "evaluable": True,
            "coverage": {"complete": True},
        }
        control = {
            "status": "complete",
            "evaluable": True,
            "coverage": {"complete": True},
        }
        native_bytes = json.dumps(native).encode()
        control_bytes = json.dumps(control).encode()
        (self.musique_results / "musique-native-baseline-remote-v1.json").write_bytes(
            native_bytes
        )
        (self.musique_results / "musique-no-context-control.json").write_bytes(
            control_bytes
        )
        report = {
            "decision": "native-gate-failed-no-mapped",
            "metrics": {"source_native": {"f1": 0.48}},
            "cases": [{"id": "case-1", "answers": {}}],
            "input_hashes": {
                "native_sha256": hashlib.sha256(native_bytes).hexdigest(),
                "no_context_sha256": hashlib.sha256(control_bytes).hexdigest(),
            },
        }
        (self.musique_results / "musique-report.json").write_text(json.dumps(report))
        runtime = self.musique_results / "runtime"
        runtime.mkdir()
        verification = {
            "status": "verified-complete-native-gate-failed",
            "hashes": {
                "native_artifact": hashlib.sha256(native_bytes).hexdigest(),
                "control_artifact": hashlib.sha256(control_bytes).hexdigest(),
            },
        }
        (runtime / "musique-completion-verification.json").write_text(
            json.dumps(verification)
        )
        diagnostic = {
            "status": "complete-post-hoc-format-diagnostic",
            "inputs": {
                "native": {"sha256": hashlib.sha256(native_bytes).hexdigest()},
                "no_context": {"sha256": hashlib.sha256(control_bytes).hexdigest()},
            },
        }
        (self.musique_results / "MUSIQUE-FORMAT-DIAGNOSTIC.json").write_text(
            json.dumps(diagnostic)
        )
        figure = b"fake-musique-png"
        (self.musique_results / "musique-answer-quality.png").write_bytes(figure)

        status, _, result = self.request("/api/musique")
        self.assertEqual(status, 200)
        self.assertTrue(result["evaluable"])
        self.assertIsInstance(result["report"], dict)
        self.assertIsInstance(result["verification"], dict)
        self.assertIsInstance(result["format_diagnostic"], dict)
        self.assertEqual(result["figures"], ["musique-answer-quality.png"])
        with urlopen(
            self.base_url + "/musique-artifacts/musique-answer-quality.png",
            timeout=2,
        ) as response:
            self.assertEqual(response.read(), figure)
        status, _, body = self.request("/musique-artifacts/../server.py")
        self.assertEqual(status, 404)
        self.assertEqual(body["error"], "Artifact not found.")

        report["input_hashes"]["native_sha256"] = "tampered"
        (self.musique_results / "musique-report.json").write_text(json.dumps(report))
        status, _, result = self.request("/api/musique")
        self.assertEqual(status, 400)
        self.assertIn("does not match", result["error"])

    def test_health_models_and_prefill_write_an_audit_event(self):
        status, headers, health = self.request("/api/health")
        self.assertEqual(status, 200)
        self.assertTrue(health["ready"])
        self.assertEqual(headers["Cache-Control"], "no-store")
        self.assertIn("default-src 'self'", headers["Content-Security-Policy"])

        status, _, models = self.request("/api/models")
        self.assertEqual(status, 200)
        self.assertEqual(models["models"], ["qwen3-instruct", "qwen3-thinking"])

        status, _, cache = self.post(
            "/api/prefill", {"model": "qwen3-instruct", "context": "shared context"}
        )
        self.assertEqual(status, 200)
        self.assertEqual(cache["id"], "cache-1")
        events = (Path(self.tempdir.name) / "events.jsonl").read_text().splitlines()
        self.assertEqual(len(events), 1)
        self.assertEqual(json.loads(events[0])["action"], "prefill")

    def test_invalid_requests_and_runtime_errors_have_expected_http_statuses(self):
        status, _, body = self.post(
            "/api/prefill", {"model": "missing", "context": "context"}
        )
        self.assertEqual((status, body["error"]), (400, "unknown model"))

        status, _, body = self.post(
            "/api/transfer",
            {
                "source": "missing",
                "target": "qwen3-thinking",
                "mode": "direct",
                "refresh_tokens": 0,
            },
        )
        self.assertEqual(status, 404)
        self.assertIn("unknown cache id", body["error"])

        status, _, body = self.post("/api/prefill", ["not", "an", "object"])
        self.assertEqual(status, 400)
        self.assertIn("object", body["error"])

        status, _, body = self.request(
            "/api/prefill",
            payload={"model": "qwen3-instruct", "context": "context"},
            headers={"Content-Type": "text/plain"},
        )
        self.assertEqual(status, 415)
        self.assertIn("application/json", body["error"])

    def test_decode_sampling_policy_is_routed_and_invalid_values_return_400(self):
        _, _, cache = self.post(
            "/api/prefill", {"model": "qwen3-instruct", "context": "context"}
        )
        status, _, body = self.post(
            "/api/decode",
            {
                "cache": cache["id"],
                "query": "question",
                "max_new_tokens": 8,
                "temperature": 0.6,
                "top_p": 0.95,
                "top_k": 20,
                "seed": 0,
            },
        )
        self.assertEqual(status, 200)
        self.assertEqual(
            body["sampling_policy"],
            {
                "mode": "sample",
                "temperature": 0.6,
                "top_p": 0.95,
                "top_k": 20,
                "seed": 0,
            },
        )
        for key, value in (
            ("temperature", True),
            ("temperature", float("inf")),
            ("top_p", 0),
            ("top_k", True),
            ("seed", -1),
        ):
            with self.subTest(key=key, value=value):
                payload = {
                    "cache": cache["id"],
                    "query": "question",
                    key: value,
                }
                status, _, error = self.post("/api/decode", payload)
                self.assertEqual(status, 400)
                self.assertIn(key, error["error"])

    def test_loopback_origin_policy_rejects_spoofed_host_and_cross_origin(self):
        status, _, body = self.post(
            "/api/prefill",
            {"model": "qwen3-instruct", "context": "context"},
            headers={"Origin": self.base_url},
        )
        self.assertEqual(status, 200, body)

        status, _, body = self.post(
            "/api/prefill",
            {"model": "qwen3-instruct", "context": "context"},
            headers={"Origin": "http://example.test"},
        )
        self.assertEqual(status, 403)
        self.assertIn("Cross-origin", body["error"])

        status, _, body = self.post(
            "/api/prefill",
            {"model": "qwen3-instruct", "context": "context"},
            headers={"Host": "example.test"},
        )
        self.assertEqual(status, 403)
        self.assertIn("loopback", body["error"])

    def test_artifact_allowlist_refuses_traversal(self):
        status, _, body = self.request("/artifacts/../server.py")
        self.assertEqual(status, 404)
        self.assertEqual(body["error"], "Artifact not found.")

        status, _, body = self.request("/artifacts/%2e%2e%2fserver.py")
        self.assertEqual(status, 404)
        self.assertEqual(body["error"], "Artifact not found.")

    def test_json_artifact_bytes_are_returned_intact(self):
        artifact = b'{\n  "status": "complete",\n  "rows": []\n}\n'
        (Path(self.tempdir.name) / "benchmark.json").write_bytes(artifact)

        with urlopen(
            self.base_url + "/artifacts/benchmark.json", timeout=2
        ) as response:
            body = response.read()
            self.assertEqual(response.status, 200)
            self.assertEqual(response.headers.get_content_type(), "application/json")
            self.assertEqual(int(response.headers["Content-Length"]), len(artifact))
            self.assertEqual(body, artifact)

    def test_parallel_inference_is_rejected_while_a_prefill_is_running(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(2)

        blocking_engine = FakeEngine(block_prefill=True)
        self.server = server_module.StudioServer(
            ("127.0.0.1", 0),
            engine=blocking_engine,
            results=Path(self.tempdir.name),
            qasper_results_path=self.qasper_results,
        )
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.base_url = f"http://127.0.0.1:{self.server.server_port}"

        first_response = []

        def run_first_request():
            first_response.append(
                self.post(
                    "/api/prefill",
                    {"model": "qwen3-instruct", "context": "slow context"},
                )
            )

        worker = threading.Thread(target=run_first_request)
        worker.start()
        self.assertTrue(blocking_engine.prefill_started.wait(1))
        status, _, body = self.post(
            "/api/prefill", {"model": "qwen3-thinking", "context": "second context"}
        )
        self.assertEqual(status, 409)
        self.assertIn("busy", body["error"])

        blocking_engine.release_prefill.set()
        worker.join(2)
        self.assertEqual(first_response[0][0], 200)


if __name__ == "__main__":
    unittest.main()
