"""Feature-only runs must prove the cutoff and publish only executed cache visits."""

from types import SimpleNamespace

import pytest
from test_vllm_map import identity, worker

from kvt_vllm import inkling_compact_fast_timing as fast
from kvt_vllm.inkling_compact_shared import PooledArena, pool_native_cache
from kvt_vllm.inkling_early_timing import EarlyFastWorker, Service


def test_partial_source_pools_only_executed_visits(tmp_path):
    bridge, tables = worker(0, 1, mini=True)
    ids, bins = list(range(9)), [[1, 5]]
    arena = PooledArena.create(tmp_path / "first", identity("mini", 1), bridge._signature(), ids, bins, global_visits=[1])
    pool_native_cache(bridge, tables, arena, "first")
    assert set(arena.slots) == {"source/0/1/cached_k", "source/0/1/cached_v", "embeddings"}
    assert arena.ready("source", 0)["generation"] == arena.config["generation"]
    arena.close()
    with pytest.raises(ValueError, match="invalid donor feature visits"):
        PooledArena.create(tmp_path / "invalid", identity("mini", 1), bridge._signature(), ids, bins, global_visits=[0])


@pytest.mark.parametrize("visits,tokens,ok", [(24, 5, True), (48, 5, False), (24, 4, False)])
def test_timing_capture_validates_real_forward_receipt(monkeypatch, visits, tokens, ok):
    def rpc(name, **kwargs):
        if name == "inkling_early_steps":
            return [[{"visits": visits, "tokens": tokens}]] * 4
        assert name == "inkling_early_mode" and kwargs["args"] == (True,)

    service = object.__new__(Service)
    service.llm = SimpleNamespace(collective_rpc=rpc)
    monkeypatch.setattr(fast.Service, "request", lambda *args: {"artifact": "actual"})
    args = "/capture", {"input_ids": list(range(5))}, None
    if ok:
        result = service.request(*args)
        assert result["executed_donor_visits"] == 24 and result["artifact"] == "actual"
    else:
        with pytest.raises(ValueError, match="unverified feature-only donor"):
            service.request(*args)
    assert 4 in EarlyFastWorker.allowed_tensor_parallel_worlds
