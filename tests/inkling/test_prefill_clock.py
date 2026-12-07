from types import SimpleNamespace

import pytest
import torch

from kvt_vllm import inkling_prefill_clock as clock


@pytest.fixture
def worker(monkeypatch):
    processor = torch.nn.Identity()
    model = SimpleNamespace(logits_processor=processor)
    monkeypatch.setattr(clock, "clock_domain", lambda: "receiver")
    monkeypatch.setattr(clock, "_sync_logits", lambda worker, logits: isinstance(logits, torch.Tensor))
    return SimpleNamespace(rank=0, model_runner=SimpleNamespace(get_model=lambda: model)), processor


def test_projected_logits_precede_sampling_and_remove_hook(worker, monkeypatch):
    actor, processor = worker
    monkeypatch.setattr(clock.time, "monotonic_ns", lambda: 8_000_000)
    assert clock.arm_worker(actor, "id")["supported"]
    processor(torch.ones(1))
    assert not clock.read_worker(actor, "unrelated")["supported"]
    record = clock.read_worker(actor, "id")
    assert record["calls"] == 1 and record["has_logits"]
    gathered_peer = dict(record, rank=1, logits_ready_ns=9_000_000, has_logits=False)
    result = clock.prefill_result("id", 4_000_000, "receiver", [record, gathered_peer], 2)
    assert result["prefill_to_logits_ms"] == 5.0
    assert result["reason"] is None
    assert not processor._forward_hooks
    assert not clock.read_worker(actor, "id")["supported"]


def test_dropped_request_and_multiple_projections(worker):
    actor, processor = worker
    clock.arm_worker(actor, "stale")
    clock.arm_worker(actor, "current")
    processor(torch.zeros(1))
    processor(torch.zeros(1))
    record = clock.read_worker(actor, "current")
    assert record["calls"] == 2
    assert not processor._forward_hooks
    assert clock.prefill_result("current", 1, "receiver", [record], 1)["prefill_to_logits_ms"] is None


@pytest.mark.parametrize("change", [
    {"domain": "another-boot"}, {"nonce": "another-request"}, {"logits_ready_ns": 2},
    {"rank": 1}, {"has_logits": False}, {"supported": False}, {"logits_ready_ns": None},
])
def test_incomplete_proof_has_no_duration(change):
    row = {"rank": 0, "nonce": "request", "domain": "receiver", "calls": 1,
           "supported": True, "has_logits": True, "logits_ready_ns": 42}
    result = clock.prefill_result("request", 10, "receiver", [dict(row, **change)], 1)
    assert result["prefill_to_logits_ms"] is None and result["reason"]


def test_missing_clock_or_hook_keeps_native_forward_usable(worker, monkeypatch):
    actor, processor = worker
    monkeypatch.setattr(clock, "clock_domain", lambda: None)
    assert not clock.arm_worker(actor, "id")["supported"]
    assert not processor._forward_hooks
    record = clock.read_worker(actor, "id")
    assert record["calls"] == 0
    assert clock.prefill_result("id", 10, None, [record], 1)["prefill_to_logits_ms"] is None
