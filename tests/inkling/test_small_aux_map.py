from types import SimpleNamespace

import pytest

from kvt_vllm.inkling_small_aux_map import AuxMapper, DepthMapper


def test_auxiliary_only_publishes_after_replacement(monkeypatch):
    events = []
    arena = SimpleNamespace(
        config={"target": {"identity": {"world": 2}}}, publish=lambda role, rank, rid: events.append((role, rank, rid))
    )
    mapper = AuxMapper.__new__(AuxMapper)
    mapper.arena = arena

    def base(_self, rid, heads, head):
        arena.publish("target", 0, rid)
        arena.publish("target", 1, rid)
        return {"base": True}

    def replace(head):
        assert events == [] and head == 12
        events.append("replaced")
        return {"valid": True}

    monkeypatch.setattr(DepthMapper, "run_head", base)
    mapper.replace_globals = replace
    result = mapper.run_head("request", [], 12)
    assert result == {"base": True, "auxiliary": {"valid": True}}
    assert events == ["replaced", ("target", 0, "request"), ("target", 1, "request")]


def test_auxiliary_failure_never_publishes(monkeypatch):
    events = []

    def original(*args):
        events.append(args)

    arena = SimpleNamespace(config={"target": {"identity": {"world": 1}}}, publish=original)
    mapper = AuxMapper.__new__(AuxMapper)
    mapper.arena = arena

    def base(_self, rid, heads, head):
        arena.publish("target", 0, rid)
        return {}

    def fail(_head):
        raise ValueError("bad auxiliary hash")

    monkeypatch.setattr(DepthMapper, "run_head", base)
    mapper.replace_globals = fail
    with pytest.raises(ValueError, match="bad auxiliary hash"):
        mapper.run_head("request", [], 12)
    assert events == [] and arena.publish is original


def test_zero_policy_only_changes_later_global_output_convolutions():
    import torch

    from kvt_vllm.inkling_small_aux_map import zero_global_output_convolutions

    signature = [{"kernel_size": 4} for _ in range(48)]
    buffers = {
        f"target/0/{visit}/{state}": torch.ones(3, 2)
        for visit in range(5, 48, 6)
        for state in ("conv_attn", "conv_mlp", "conv_k", "conv_v")
    }
    arena = SimpleNamespace(
        config={"length": 14, "target": {"identity": {"world": 1}, "signature": signature}},
        tensor=lambda key: buffers[key],
    )
    count = zero_global_output_convolutions(arena, 17, 12)
    assert count == 12
    for key, value in buffers.items():
        _, _, visit, state = key.split("/")
        if int(visit) >= 17 and state in ("conv_attn", "conv_mlp"):
            assert torch.equal(value[0], torch.ones(2))
            assert torch.equal(value[1:], torch.zeros(2, 2))
        else:
            assert torch.equal(value, torch.ones(3, 2))
