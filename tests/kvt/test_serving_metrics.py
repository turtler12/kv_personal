from __future__ import annotations

import json
import logging
from contextlib import contextmanager

from kvt import serving_metrics


def test_disabled_collector_is_noop(monkeypatch) -> None:
    monkeypatch.delenv("KVT_PROFILE_PHASES", raising=False)
    collector, token = serving_metrics.start("chatcmpl-disabled")
    assert collector is None
    assert token is None
    with serving_metrics.phase("ignored"):
        pass
    assert serving_metrics.current() is None


def test_cpu_collector_is_context_scoped_and_versioned(monkeypatch) -> None:
    monkeypatch.setenv("KVT_PROFILE_PHASES", "1")
    collector, token = serving_metrics.start("chatcmpl-cpu")
    assert collector is serving_metrics.current()
    try:
        with serving_metrics.phase("source_prefill"):
            pass
        payload = collector.finish(model="test-model")
    finally:
        serving_metrics.stop(token)

    assert payload["event"] == "kvt_request_complete"
    assert payload["schema_version"] == 1
    assert payload["request_id"] == "chatcmpl-cpu"
    assert payload["model"] == "test-model"
    assert payload["phases"][0]["name"] == "source_prefill"
    assert "cuda_ms" not in payload["phases"][0]
    assert serving_metrics.current() is None


def test_completion_record_is_structured_json(caplog, monkeypatch) -> None:
    monkeypatch.setenv("KVT_PROFILE_PHASES", "1")
    collector, token = serving_metrics.start("chatcmpl-log")
    try:
        with serving_metrics.phase("cleanup"):
            pass
        with caplog.at_level(logging.INFO, logger="kvt.serve"):
            logging.getLogger("kvt.serve").info(json.dumps(collector.finish(), sort_keys=True))
    finally:
        serving_metrics.stop(token)

    record = json.loads(caplog.records[-1].message)
    assert record["request_id"] == "chatcmpl-log"
    assert [phase["name"] for phase in record["phases"]] == ["cleanup"]


def test_cuda_events_use_collector_device_and_only_wait_for_their_end_event(monkeypatch) -> None:
    monkeypatch.setenv("KVT_PROFILE_PHASES", "1")

    class Event:
        def __init__(self, cuda) -> None:
            self.cuda = cuda
            self.recorded_device = None
            self.synchronized = False

        def record(self) -> None:
            self.recorded_device = self.cuda.active_device

        def synchronize(self) -> None:
            self.synchronized = True

        def elapsed_time(self, other) -> float:
            assert self.recorded_device == other.recorded_device == "cuda:1"
            assert other.synchronized is True
            return 1.25

    class Cuda:
        active_device = None

        @staticmethod
        def is_available() -> bool:
            return True

        @contextmanager
        def device(self, device):
            previous = self.active_device
            self.active_device = device
            try:
                yield
            finally:
                self.active_device = previous

        def Event(self, *, enable_timing):
            assert enable_timing is True
            return Event(self)

        @staticmethod
        def memory_allocated(device) -> int:
            assert device == "cuda:1"
            return 10

        @staticmethod
        def memory_reserved(device) -> int:
            assert device == "cuda:1"
            return 20

        @staticmethod
        def synchronize(*_args, **_kwargs) -> None:
            raise AssertionError("collector must not device-synchronize unrelated work")

    class Torch:
        cuda = Cuda()

    collector, token = serving_metrics.start("chatcmpl-cuda")
    try:
        collector.attach_torch(Torch(), "cuda:1")
        with serving_metrics.phase("target_boundary"):
            pass
        payload = collector.finish()
    finally:
        serving_metrics.stop(token)

    assert payload["phases"][0]["cuda_ms"] == 1.25
    assert payload["phases"][0]["allocated_bytes"] == {"start": 10, "end": 10}
