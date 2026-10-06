"""Client round-trip tests using the local server and a mocked runtime only."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import tempfile
import threading
import unittest

from test_server import FakeEngine, server_module


ROOT = Path(__file__).parents[1]


def _load_client_module():
    spec = importlib.util.spec_from_file_location(
        "onetriangle_transfer_client", ROOT / "onetriangle.py"
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


client_module = _load_client_module()


class ClientRoundTripCase(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.engine = FakeEngine()
        self.server = server_module.StudioServer(
            ("127.0.0.1", 0), engine=self.engine, results=Path(self.tempdir.name)
        )
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.client = client_module.Client(
            f"http://127.0.0.1:{self.server.server_port}", timeout=2
        )

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(2)
        self.tempdir.cleanup()

    def test_prefill_transfer_decode_delete_round_trip_with_dict_handles(self):
        prefetched = self.client.prefill("qwen3-instruct", "a shared cacheable context")
        moved = self.client.transfer(
            prefetched, "qwen3-thinking", mode="refresh", refresh_tokens=2
        )
        decoded = self.client.decode(moved, "What is shared?", max_new_tokens=5)
        deleted = self.client.delete(moved)

        self.assertEqual(prefetched["id"], "cache-1")
        self.assertEqual(moved["source_id"], prefetched["id"])
        self.assertEqual(decoded["id"], moved["id"])
        self.assertEqual(decoded["text"], "answer: What is shared?")
        self.assertEqual(deleted, {"id": moved["id"], "deleted": True})
        self.assertEqual(
            [action for action, _ in self.engine.calls],
            ["prefill", "transfer", "decode", "delete"],
        )
        self.assertEqual(self.engine.calls[1][1]["refresh_tokens"], 2)
        self.assertEqual(self.engine.calls[2][1]["cache"], moved["id"])

    def test_client_surfaces_server_validation_errors(self):
        with self.assertRaisesRegex(
            RuntimeError, r"OneTriangle \(400\): unknown model"
        ):
            self.client.prefill("not-a-qwen", "context")

        with self.assertRaisesRegex(
            RuntimeError, r"OneTriangle \(404\): .*unknown cache id"
        ):
            self.client.decode("does-not-exist", "question", max_new_tokens=1)

    def test_thinking_flag_is_only_sent_when_enabled(self):
        calls = []
        client = client_module.Client("http://unused")
        client._call = (
            lambda action, payload: calls.append((action, payload)) or payload
        )

        client.decode("cache-1", "closed", max_new_tokens=7)
        client.decode("cache-1", "open", max_new_tokens=1024, thinking=True)

        self.assertNotIn("thinking", calls[0][1])
        self.assertEqual(calls[1][1]["thinking"], True)
        self.assertEqual(calls[1][1]["max_new_tokens"], 1024)

    def test_sampling_options_are_optional_and_validated_before_transport(self):
        calls = []
        client = client_module.Client("http://unused")
        client._call = (
            lambda action, payload: calls.append((action, payload)) or payload
        )

        client.decode("cache", "greedy")
        client.decode(
            "cache",
            "reason",
            thinking=True,
            temperature=0.6,
            top_p=0.95,
            top_k=20,
            seed=0,
        )

        self.assertEqual(
            calls[0][1],
            {"cache": "cache", "query": "greedy", "max_new_tokens": 128},
        )
        self.assertEqual(
            {
                key: calls[1][1][key]
                for key in ("temperature", "top_p", "top_k", "seed")
            },
            {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "seed": 0},
        )
        before = len(calls)
        invalid = (
            ({"temperature": True}, "temperature"),
            ({"temperature": float("inf")}, "temperature"),
            ({"top_p": 0}, "top_p"),
            ({"top_k": True}, "top_k"),
            ({"seed": -1}, "seed"),
        )
        for options, message in invalid:
            with self.subTest(options=options):
                with self.assertRaisesRegex(ValueError, message):
                    client.decode("cache", "invalid", **options)
        self.assertEqual(len(calls), before)

    def test_transfer_defaults_to_mapped_and_allows_explicit_direct(self):
        calls = []
        client = client_module.Client("http://unused")
        client._call = (
            lambda action, payload: calls.append((action, payload)) or payload
        )

        client.transfer({"id": "cache-1"}, "qwen3-32b")
        client.transfer("cache-2", "qwen3-32b", mode="direct")

        self.assertEqual(calls[0][0], "transfer")
        self.assertEqual(calls[0][1]["source"], "cache-1")
        self.assertEqual(calls[0][1]["mode"], "mapped")
        self.assertEqual(calls[1][1]["source"], "cache-2")
        self.assertEqual(calls[1][1]["mode"], "direct")


if __name__ == "__main__":
    unittest.main()
