"""CPU proofs for fresh head transport; GPU timing remains an actual run."""
from types import SimpleNamespace as NS

import pytest
import torch
from test_vllm_map import identity, worker

from kvt_vllm import inkling_compact_head_timing as head
from kvt_vllm.inkling_live import Arena
from kvt_vllm.inkling_transfer import digest


def make_arena(path, world=2, length=12):
    bridge, _ = worker(0, world)
    return Arena.create(path, source_identity=identity("small", world), source_signature=bridge._signature(),
                        target_identity=identity("small", world), target_signature=bridge._signature(),
                        length=length, prefix_sha256=digest(list(range(length))))


def test_native_head_all_states_positions_ranks_bitwise_and_no_serialization(tmp_path, monkeypatch):
    arena = make_arena(tmp_path / "head")
    monkeypatch.setattr(torch, "save", lambda *a, **kw: pytest.fail("tensor serialization forbidden"))
    for rank in range(2):
        bridge, tables = worker(rank, 2)
        receipt = head.capture_audited(bridge, tables, arena, "same-native-request")
        assert receipt["all_states_bitwise_equal"]
        assert receipt["checked_state_tensors"] == 24
        assert receipt["checked_elements"] > 0
        assert receipt["extra_native_forwards"] == 0
        assert receipt["audit_charged_inside_client_ttft"]
        assert receipt["prefix_length"] == 12
        assert receipt["capture_wall_ms"] >= 0 and receipt["reference_audit_wall_ms"] >= 0
    envelopes = arena.envelopes("source")
    assert len(envelopes) == 2
    assert envelopes[0]["snapshot"]["states"][0]["kv_start"] == 9
    assert envelopes[0]["snapshot"]["states"][1]["kv_start"] == 0
    assert envelopes[0]["snapshot"]["states"][1]["conv_start"] == 9
    del envelopes
    arena.close()


def test_reference_difference_never_publishes_audit(tmp_path, monkeypatch):
    arena = make_arena(tmp_path / "head", world=1)
    bridge, tables = worker(0, 1)
    native = bridge.export_request
    def altered(*args, **kwargs):
        snapshot = native(*args, **kwargs)
        snapshot["states"][0]["groups"]["conv_attn"][0, 0] += 1
        return snapshot
    monkeypatch.setattr(bridge, "export_request", altered)
    with pytest.raises(ValueError, match="state differs"):
        head.capture_audited(bridge, tables, arena, "request")
    assert not (arena.directory / "head-audit.rank0.json").exists()
    arena.close()


def test_service_fresh_head_once_per_nonce_and_borrowed_envelopes_close(tmp_path, monkeypatch):
    bridge, _ = worker(0, 2)
    info = {"identity": identity("small", 2), "signature": bridge._signature()}
    service = object.__new__(head.Service)
    service.root, service.role, service.info = tmp_path / "small", "small", info
    service.metadata, service.llm = {"deployment_sha256": "pin"}, object()
    calls = []
    def generate(llm, ids, params, **kwargs):
        calls.append(list(ids))
        arena = Arena(service.root / kwargs["transfer"]["inkling_artifact"])
        for rank in range(2):
            native, tables = worker(rank, 2)
            head.capture_audited(native, tables, arena, f"request-{len(calls)}")
        arena.close()
    monkeypatch.setattr(head.base.pilot, "native_generate", generate)
    client = NS(metadata=info)
    for nonce in ("a" * 32, "b" * 32):
        body = dict(nonce=nonce, input_ids=list(range(12)), deployment_sha256="pin")
        receipt = service.request("/head-capture", body, None)
        assert len(receipt["audits"]) == 2 and not receipt["reused"]
        with head.head_context(client, receipt, body["input_ids"], tmp_path) as envelopes:
            assert len(envelopes) == 2
            assert envelopes[0]["snapshot"]["prefix_length"] == 12
        assert envelopes == []
    assert len(calls) == 2
    with pytest.raises(FileExistsError):
        service.request("/head-capture", body, None)
    assert len(calls) == 2
