from __future__ import annotations

import importlib.util
import json
import os
import threading
import time
import unittest
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("demo_server", ROOT / "server.py")
demo = importlib.util.module_from_spec(spec)
assert spec.loader
spec.loader.exec_module(demo)


class MockUpstream(BaseHTTPRequestHandler):
    requests = []
    status = 200

    def do_POST(self):
        length = int(self.headers["Content-Length"])
        body = json.loads(self.rfile.read(length))
        type(self).requests.append({"body": body, "authorization": self.headers.get("Authorization")})
        if type(self).status != 200:
            self.send_response(type(self).status)
            self.end_headers()
            return
        payload = b'data: {"choices":[{"delta":{"content":"mock "}}]}\n\ndata: {"choices":[{"delta":{"content":"answer"}}]}\n\ndata: [DONE]\n\n'
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *_):
        pass


class DemoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.upstream = ThreadingHTTPServer(("127.0.0.1", 0), MockUpstream)
        cls.app = ThreadingHTTPServer(("127.0.0.1", 0), demo.Handler)
        cls.threads = [threading.Thread(target=s.serve_forever, daemon=True) for s in (cls.upstream, cls.app)]
        for thread in cls.threads:
            thread.start()
        cls.app_url = f"http://127.0.0.1:{cls.app.server_port}"
        cls.env = patch.dict(os.environ, {
            "DEEPSEEK_BASE_URL": f"http://127.0.0.1:{cls.upstream.server_port}/v1",
            "DEEPSEEK_API_KEY": "super-secret-test-key",
            "DEEPSEEK_MODEL": "mock-model",
        })
        cls.env.start()

    @classmethod
    def tearDownClass(cls):
        cls.env.stop()
        cls.app.shutdown(); cls.upstream.shutdown()
        cls.app.server_close(); cls.upstream.server_close()

    def setUp(self):
        MockUpstream.requests = []
        MockUpstream.status = 200

    def request(self, path, value=None):
        data = json.dumps(value).encode() if value is not None else None
        req = urllib.request.Request(self.app_url + path, data=data, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=5) as response:
            return response.status, json.load(response)

    def test_health(self):
        self.assertEqual(self.request("/health"), (200, {"ok": True}))

    def test_both_requests_compression_stream_metrics_and_no_key_exposure(self):
        context = "\n\n".join([("irrelevant filler %d " % i) * 90 for i in range(12)] + ["NEEDLE relevant fact is cobalt " * 60])
        with patch.object(demo, "TOKEN_THRESHOLD", 1):
            status, result = self.request("/api/compare", {"context": context, "question": "What is the NEEDLE fact?"})
        self.assertEqual(status, 200)
        self.assertEqual(len(MockUpstream.requests), 2)
        self.assertTrue(result["compression"]["applied"])
        self.assertLess(result["optimized"]["input_characters"], result["normal"]["input_characters"])
        self.assertIn("NEEDLE", next(r["body"]["messages"][0]["content"] for r in MockUpstream.requests if len(r["body"]["messages"][0]["content"]) < len(context)))
        self.assertTrue(all(r["authorization"] == "Bearer super-secret-test-key" for r in MockUpstream.requests))
        self.assertEqual(result["normal"]["answer"], "mock answer")
        self.assertIsNotNone(result["normal"]["ttft_ms"])
        self.assertGreaterEqual(result["compression"]["selector_latency_ms"], 0)
        self.assertTrue(all(r["body"]["temperature"] == 0 for r in MockUpstream.requests))
        self.assertTrue(all(r["body"]["max_tokens"] == demo.OUTPUT_CAP for r in MockUpstream.requests))
        self.assertNotIn("super-secret-test-key", json.dumps(result))

    def test_short_context_bypasses_compression_but_sends_two_requests(self):
        status, result = self.request("/api/compare", {"context": "short exact context", "question": "What?"})
        self.assertEqual(status, 200)
        self.assertFalse(result["compression"]["applied"])
        self.assertEqual(result["compression"]["retained_percentage"], 100.0)
        self.assertEqual(len(MockUpstream.requests), 2)
        prompts = [r["body"]["messages"][0]["content"] for r in MockUpstream.requests]
        self.assertEqual(prompts[0], prompts[1])

    def test_upstream_errors_are_reported_per_result(self):
        MockUpstream.status = 503
        _, result = self.request("/api/compare", {"context": "context", "question": "question"})
        self.assertEqual(result["normal"]["error"], "Upstream HTTP 503")
        self.assertEqual(result["optimized"]["error"], "Upstream HTTP 503")

    def test_bad_input_and_unsafe_path(self):
        with self.assertRaises(urllib.error.HTTPError) as bad:
            self.request("/api/compare", {"context": "", "question": "q"})
        self.assertEqual(bad.exception.code, 400)
        with self.assertRaises(urllib.error.HTTPError) as missing:
            self.request("/../server.py")
        self.assertEqual(missing.exception.code, 404)

    def test_request_size_cap(self):
        old = demo.MAX_REQUEST_BYTES
        demo.MAX_REQUEST_BYTES = 10
        try:
            with self.assertRaises(urllib.error.HTTPError) as oversized:
                self.request("/api/compare", {"context": "long context", "question": "q"})
            self.assertEqual(oversized.exception.code, 413)
        finally:
            demo.MAX_REQUEST_BYTES = old


if __name__ == "__main__":
    unittest.main()
