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
    config = SimpleNamespace(scheduler_config=SimpleNamespace(max_num_batched_tokens=4, max_num_seqs=1))
    return SimpleNamespace(rank=0, vllm_config=config, model_runner=SimpleNamespace(get_model=lambda: model)), processor


def test_projected_logits_precede_sampling_and_remove_hook(worker, monkeypatch):
    actor, processor = worker
    monkeypatch.setattr(clock.time, "monotonic_ns", lambda: 8_000_000)
    plan = clock.projection_plan(1, 4)
    assert clock.arm_worker(actor, "id", 1, 1)["supported"]
    processor(torch.ones(1))
    assert not clock.read_worker(actor, "unrelated")["supported"]
    record = clock.read_worker(actor, "id")
    assert record["calls"] == 1 and record["has_logits"]
    gathered_peer = dict(record, rank=1, logits_ready_ns=9_000_000, has_logits=False)
    result = clock.prefill_result("id", 4_000_000, "receiver", [record, gathered_peer], 2, plan=plan)
    assert result["prefill_to_logits_ms"] == 5.0
    assert result["reason"] is None
    assert not processor._forward_hooks
    assert not clock.read_worker(actor, "id")["supported"]


def test_dropped_request_and_multiple_projections(worker):
    actor, processor = worker
    clock.arm_worker(actor, "stale", 1, 1)
    clock.arm_worker(actor, "current", 1, 1)
    processor(torch.zeros(1))
    processor(torch.zeros(1))
    record = clock.read_worker(actor, "current")
    assert record["calls"] == 2
    assert not processor._forward_hooks
    assert record["logits_ready_ns"] is None
    assert clock.prefill_result("current", 1, "receiver", [record], 1, plan=clock.projection_plan(1, 4))["prefill_to_logits_ms"] is None


@pytest.mark.parametrize("change", [
    {"domain": "another-boot"}, {"nonce": "another-request"}, {"logits_ready_ns": 2},
    {"rank": 1}, {"has_logits": False}, {"supported": False}, {"logits_ready_ns": None},
    {"protocol": 1}, {"computed_prompt_tokens": 2}, {"expected_projection_calls": 2},
    {"timestamped_projection": 2}, {"calls": True}, {"batch_tokens": 8},
    {"computed_prompt_tokens": True},
])
def test_incomplete_proof_has_no_duration(change):
    plan = clock.projection_plan(1, 4)
    row = {**plan, "rank": 0, "nonce": "request", "domain": "receiver", "calls": 1,
           "supported": True, "has_logits": True, "logits_ready_ns": 42, "timestamped_projection": 1}
    result = clock.prefill_result("request", 10, "receiver", [dict(row, **change)], 1, plan=plan)
    assert result["prefill_to_logits_ms"] is None and result["reason"]


def test_missing_clock_or_hook_keeps_native_forward_usable(worker, monkeypatch):
    actor, processor = worker
    monkeypatch.setattr(clock, "clock_domain", lambda: None)
    assert not clock.arm_worker(actor, "id", 1, 1)["supported"]
    assert not processor._forward_hooks
    record = clock.read_worker(actor, "id")
    assert record["calls"] == 0
    assert clock.prefill_result("id", 10, None, [record], 1, plan=clock.projection_plan(1, 4))["prefill_to_logits_ms"] is None


@pytest.mark.parametrize("tokens,calls", [(8, 2), (9, 3), (1, 1)])
def test_only_final_expected_chunk_synchronizes_and_timestamps(worker, monkeypatch, tokens, calls):
    actor, processor = worker
    synchronized = []
    monkeypatch.setattr(clock, "_sync_logits", lambda worker, output: synchronized.append(worker._inkling_clock_state["calls"]) or True)
    monkeypatch.setattr(clock.time, "monotonic_ns", lambda: 15_000_000)
    assert clock.arm_worker(actor, "chunks", tokens, calls)["supported"]
    for _ in range(calls - 1):
        processor(torch.zeros(1))
        assert not synchronized and actor._inkling_clock_state["logits_ready_ns"] is None
    processor(torch.zeros(1))
    assert synchronized == [calls]
    record = clock.read_worker(actor, "chunks")
    assert record["calls"] == record["timestamped_projection"] == calls
    result = clock.prefill_result("chunks", 5_000_000, "receiver", [record], 1, plan=clock.projection_plan(tokens, 4))
    assert result["prefill_to_logits_ms"] == 10 and result["protocol"] == 2
    assert not processor._forward_hooks


@pytest.mark.parametrize("observed", [0, 1, 2, 4])
def test_missing_or_extra_chunks_never_produce_duration(worker, observed):
    actor, processor = worker
    clock.arm_worker(actor, "chunks", 9, 3)
    for _ in range(observed):
        processor(torch.zeros(1))
    record = clock.read_worker(actor, "chunks")
    result = clock.prefill_result("chunks", 1, "receiver", [record], 1, plan=clock.projection_plan(9, 4))
    assert result["prefill_to_logits_ms"] is None and record["logits_ready_ns"] is None


@pytest.mark.parametrize("tokens,calls", [(0, 1), (True, 1), (9, 2), (9, True)])
def test_worker_rejects_invalid_or_different_scheduler_contract(worker, tokens, calls):
    actor, processor = worker
    assert not clock.arm_worker(actor, "invalid", tokens, calls)["supported"]
    assert not processor._forward_hooks


def test_protocol_one_records_are_not_reclassified():
    legacy = {"rank": 0, "nonce": "old", "domain": "receiver", "supported": True,
              "calls": 3, "has_logits": True, "logits_ready_ns": 100}
    result = clock.prefill_result("old", 1, "receiver", [legacy], 1, plan=clock.projection_plan(9, 4))
    assert result["prefill_to_logits_ms"] is None and "protocol mismatch" in result["reason"]
