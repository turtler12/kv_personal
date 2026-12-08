"""Actual tensor/page fixtures; no GPU or benchmark calls."""

import copy

import pytest
import torch
from test_vllm_map import identity, worker

from kvt_vllm.inkling_compact_target import TargetArena, restore_packed
from kvt_vllm.inkling_delta_state import DeltaArena, initialize_template, materialize, template_spec
from kvt_vllm.inkling_training import STATES
from kvt_vllm.inkling_transfer import digest


def setup(tmp_path, world=8):
    bridge, tables = worker(0, world, mini=False)
    ids = [0, 1, 9, 8, 7]
    spec = template_spec(identity("small", world), bridge._signature(), ids[:2], "deployment", head=2, rows=3)
    arena = DeltaArena.create(tmp_path / "delta", spec, ids, {"source": "same-native-head"})
    for rank in range(world):
        arena.claim("target", rank)
        for key in arena.slots:
            if key.startswith(f"target/{rank}/"):
                arena.tensor(key).fill_(rank + 0.25)
        arena.publish("target", rank, "real-projection")
    return arena, ids


@pytest.mark.parametrize("world", [1, 8])
def test_all_six_groups_all_ranks_actual_restore_equal_and_template_immutable(tmp_path, world):
    arena, ids = setup(tmp_path, world)
    reference = TargetArena.create(
        tmp_path / "reference",
        arena.config["target"]["identity"],
        arena.config["target"]["signature"],
        len(ids),
        digest(ids),
    )
    for rank in range(world):
        actual, tables = worker(rank, world, mini=False)
        baseline, other = worker(rank, world, mini=False)
        head = actual.export_request(tables, 2, request_id="actual-head")
        resident = initialize_template(arena, rank, head, "cpu")
        immutable = resident["packed"].clone()
        view = materialize(arena, rank, resident)
        # Independently construct baseline: retained opening KV + zeros,
        # then genuine per-request global predictions only.
        for spec in arena.config["target"]["signature"]:
            for state in STATES:
                value = reference.tensor(f"target/{rank}/{spec['visit']}/{state}")
                value.zero_()
                if state in STATES[:2]:
                    start = max(0, len(ids) - spec["window"] + 1) if spec["window"] else 0
                    if start < 2:
                        value[: 2 - start].copy_(head["states"][spec["visit"]]["groups"][state][start:2])
                    if spec["window"] is None:
                        value[2:].copy_(arena.tensor(f"target/{rank}/{spec['visit']}/{state}"))
                assert torch.equal(value.view(torch.uint8), view.tensor(spec["visit"], state).view(torch.uint8))
        del value
        restore_packed(actual, view, tables, "delta")
        restore_packed(baseline, reference, other, "baseline")
        assert all(
            torch.equal(a.kv.view(torch.uint8), b.kv.view(torch.uint8))
            and torch.equal(a.conv.view(torch.uint8), b.conv.view(torch.uint8))
            for a, b in zip(actual.visits, baseline.visits, strict=True)
        )
        assert torch.equal(resident["packed"].view(torch.uint8), immutable.view(torch.uint8))
        for key in arena.slots:
            if key.startswith(f"target/{rank}/"):
                arena.tensor(key).fill_(rank + 2)
        changed = materialize(arena, rank, resident)
        assert not torch.equal(changed.packed, view.packed)
        assert torch.equal(resident["packed"].view(torch.uint8), immutable.view(torch.uint8))
    reference.close()
    arena.close()


@pytest.mark.parametrize("field", ["head_sha256", "identity", "signature", "groups"])
def test_template_mutation_rejected_before_restore(tmp_path, field):
    arena, _ = setup(tmp_path)
    actual, tables = worker(0, 8, mini=False)
    resident = initialize_template(arena, 0, actual.export_request(tables, 2, request_id="h"), "cpu")
    altered = copy.deepcopy(arena.config["template"])
    altered[field] = "wrong"
    arena.config["template_key"] = digest(altered)
    before = actual.visits[0].kv.clone()
    with pytest.raises(ValueError, match="resident head provenance"):
        materialize(arena, 0, resident)
    assert torch.equal(actual.visits[0].kv, before)
    arena.close()


def test_dynamic_nan_rejected_and_native_conv_not_reused(tmp_path):
    arena, _ = setup(tmp_path)
    actual, tables = worker(0, 8, mini=False)
    head = actual.export_request(tables, 2, request_id="h")
    assert head["states"][0]["groups"]["conv_attn"].abs().sum() > 0
    resident = initialize_template(arena, 0, head, "cpu")
    view = materialize(arena, 0, resident)
    assert all(
        view.tensor(s["visit"], name).count_nonzero() == 0
        for s in arena.config["template"]["signature"]
        for name in STATES[2:]
    )
    arena.packed_rank(0)[0] = float("nan")
    with pytest.raises(ValueError, match="nonfinite dynamic"):
        materialize(arena, 0, resident)
    arena.close()


def test_delta_validates_last_owner_before_any_write(tmp_path):
    arena, _ = setup(tmp_path)
    actual, tables = worker(0, 8, mini=False)
    resident = initialize_template(arena, 0, actual.export_request(tables, 2, request_id="h"), "cpu")
    view = materialize(arena, 0, resident)
    before = [(v.kv.clone(), v.conv.clone()) for v in actual.visits]
    tables[actual.visits[-1].convolution_name] = torch.tensor([0, 0])
    with pytest.raises(ValueError, match="evicted/unallocated"):
        restore_packed(actual, view, tables, "delta")
    assert all(torch.equal(v.kv, k) and torch.equal(v.conv, c) for v, (k, c) in zip(actual.visits, before, strict=True))
    arena.close()


def test_exact_head_cache_isolated_by_ids_and_deployment(monkeypatch):
    from kvt_vllm import inkling_delta_runtime as runtime

    calls = []

    def capture(self, route, body, emit):
        calls.append(list(body["input_ids"]))
        return dict(artifact=digest(body["input_ids"]), rank_receipts=[], native_capture_and_audit_wall_ms=9)

    monkeypatch.setattr(runtime.anchor.Service, "request", capture)
    service = object.__new__(runtime.Service)
    bridge, _ = worker(0, 8, mini=False)
    service.role = "small"
    service.info = dict(identity=identity("small", 8), signature=bridge._signature())
    service.metadata = dict(deployment_sha256="fixed-weights-and-instance")
    body = dict(
        deployment_sha256="fixed-weights-and-instance", nonce="a" * 32, input_ids=list(range(12)), delta_template=True
    )
    first = service.request("/head-capture", body, None)
    second = service.request("/head-capture", dict(body, nonce="b" * 32), None)
    assert len(calls) == 1 and not first["reused"] and second["reused"]
    assert second["native_head_model_requests"] == 0 and second["native_capture_and_audit_wall_ms"] == 0
    assert first["template_key"] == second["template_key"]
    third = service.request("/head-capture", dict(body, input_ids=[99] + list(range(1, 12))), None)
    assert len(calls) == 2 and third["template_key"] != first["template_key"]
    with pytest.raises(ValueError, match="deployment mismatch"):
        service.request("/head-capture", dict(body, deployment_sha256="other-weights"), None)
    with pytest.raises(ValueError, match="nonce"):
        service.request("/head-capture", dict(body, nonce="stale"), None)
