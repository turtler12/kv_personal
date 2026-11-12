import importlib.util
import os
import sys
import threading
import unittest
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

MODULE_PATH = Path(__file__).parents[1] / "server.py"
spec = importlib.util.spec_from_file_location("qwen38_server", MODULE_PATH)
server = importlib.util.module_from_spec(spec)
assert spec.loader
sys.modules[spec.name] = server
spec.loader.exec_module(server)

@dataclass
class Request:
    row_id: str

@dataclass
class Result:
    row_id: str
    text: str = "ok"
    error: str | None = None

class FakeGenerator:
    def __init__(self, *, fail=False, omit=None, reverse=False):
        self.calls = []
        self.fail = fail
        self.omit = omit
        self.reverse = reverse
        self.lock = threading.Lock()

    def run(self, requests, receive, done):
        with self.lock:
            self.calls.append([r.row_id for r in requests])
        if self.fail:
            raise RuntimeError("batch exploded")
        ordered = list(reversed(requests)) if self.reverse else requests
        for request in ordered:
            if request.row_id != self.omit:
                receive(Result(request.row_id, text=f"result-{request.row_id}"))

class MicroBatcherTests(unittest.TestCase):
    def test_concurrent_requests_batch_and_route_by_row_id(self):
        generator = FakeGenerator(reverse=True)
        batcher = server.MicroBatcher(generator, max_batch=4, batch_wait_ms=50)
        barrier = threading.Barrier(5)
        outputs = {}
        def call(index):
            barrier.wait()
            outputs[index] = batcher.submit(Request(str(index))).text
        threads = [threading.Thread(target=call, args=(i,)) for i in range(4)]
        for thread in threads: thread.start()
        barrier.wait()
        for thread in threads: thread.join(2)
        self.assertEqual(outputs, {i: f"result-{i}" for i in range(4)})
        self.assertEqual(len(generator.calls), 1)
        self.assertCountEqual(generator.calls[0], ["0", "1", "2", "3"])
        batcher.close()

    def test_max_batch_splits_work(self):
        generator = FakeGenerator()
        batcher = server.MicroBatcher(generator, max_batch=2, batch_wait_ms=50)
        barrier = threading.Barrier(6)
        threads = [threading.Thread(target=lambda i=i: (barrier.wait(), batcher.submit(Request(str(i))))) for i in range(5)]
        for thread in threads: thread.start()
        barrier.wait()
        for thread in threads: thread.join(2)
        self.assertEqual(sorted(map(len, generator.calls)), [1, 2, 2])
        batcher.close()

    def test_generator_exception_reaches_every_waiter(self):
        generator = FakeGenerator(fail=True)
        batcher = server.MicroBatcher(generator, max_batch=3, batch_wait_ms=50)
        barrier = threading.Barrier(4); errors = []
        def call(i):
            barrier.wait()
            try: batcher.submit(Request(str(i)))
            except Exception as exc: errors.append(str(exc))
        threads = [threading.Thread(target=call, args=(i,)) for i in range(3)]
        for thread in threads: thread.start()
        barrier.wait()
        for thread in threads: thread.join(2)
        self.assertEqual(len(errors), 3)
        self.assertTrue(all(error == "batch exploded" for error in errors))
        self.assertEqual(batcher.health()["generation_failures"], 3)
        batcher.close()

    def test_missing_and_per_result_failures(self):
        missing = server.MicroBatcher(FakeGenerator(omit="x"), batch_wait_ms=0)
        with self.assertRaisesRegex(RuntimeError, "no result"): missing.submit(Request("x"))
        missing.close()
        class ErrorGenerator:
            def run(self, requests, receive, done): receive(Result(requests[0].row_id, error="row failed"))
        failed = server.MicroBatcher(ErrorGenerator(), batch_wait_ms=0)
        with self.assertRaisesRegex(RuntimeError, "row failed"): failed.submit(Request("x"))
        failed.close()

    def test_health_reports_queue_configuration_and_worker(self):
        batcher = server.MicroBatcher(FakeGenerator(), max_batch=7, batch_wait_ms=3.5)
        health = batcher.health()
        self.assertTrue(health["worker_alive"])
        self.assertEqual(health["max_batch"], 7)
        self.assertEqual(health["batch_wait_ms"], 3.5)
        batcher.close()

class ValidationTests(unittest.TestCase):
    def valid(self, **changes):
        payload = {"model": server.MODEL_ID, "messages": [{"role": "user", "content": "hello"}]}
        payload.update(changes)
        return payload

    def test_payload_validation_and_stream_rejection(self):
        self.assertEqual(server.Runtime._validate_payload(self.valid()), 256)
        for changes in ({"stream": True}, {"model": "wrong"}, {"max_tokens": True}, {"max_tokens": 0},
                        {"temperature": 1}, {"n": 2}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                server.Runtime._validate_payload(self.valid(**changes))

    def test_message_validation(self):
        with self.assertRaises(ValueError): server.Runtime._normalize_messages([])
        with self.assertRaises(ValueError): server.Runtime._normalize_messages([{"role": "tool", "content": "x"}])
        messages, system = server.Runtime._normalize_messages([
            {"role": "system", "content": "be concise"}, {"role": "user", "content": "hello"}])
        self.assertEqual(system, "be concise")
        self.assertIn("System instructions", messages[0]["content"])

    def test_cli_and_env_configuration(self):
        argv = ["--map", "map.pt", "--api-key-file", "keys", "--max-batch", "3", "--batch-wait-ms", "4.5",
                "--ring-slots", "2", "--prefill-chunk", "1024", "--no-cuda-graphs"]
        args = server.parse_args(argv)
        self.assertEqual((args.max_batch, args.batch_wait_ms, args.ring_slots, args.prefill_chunk, args.cuda_graphs),
                         (3, 4.5, 2, 1024, False))
        with mock.patch.dict(os.environ, {"QWEN38_MAX_BATCH": "6", "QWEN38_CUDA_GRAPHS": "false"}, clear=False):
            args = server.parse_args(["--map", "map.pt", "--api-key-file", "keys"])
            self.assertEqual(args.max_batch, 6); self.assertFalse(args.cuda_graphs)

    def test_runtime_health_metadata(self):
        runtime = server.Runtime.__new__(server.Runtime)
        runtime._stats_lock = threading.Lock(); runtime.requests = 4; runtime.failures = 1; runtime.loaded_at = 10
        runtime.source_spec = SimpleNamespace(hf_id="source"); runtime.receiver_spec = SimpleNamespace(hf_id="receiver")
        runtime.tail_tokens = 256; runtime.max_context = 32768
        runtime.speed_config = {"prefill_chunk": 2048, "ring_slots": 1, "cuda_graphs": True}
        runtime.batcher = SimpleNamespace(health=lambda: {"worker_alive": True, "queue_depth": 2,
            "active_requests": 1, "max_batch": 8, "batch_wait_ms": 2.0, "batches": 3,
            "batched_requests": 5, "generation_failures": 0})
        health = runtime.health()
        self.assertEqual(health["status"], "ready"); self.assertTrue(health["busy"])
        self.assertEqual(health["batching"]["queue_depth"], 2)
        self.assertEqual(health["runtime_config"]["prefill_chunk"], 2048)

if __name__ == "__main__":
    unittest.main()
