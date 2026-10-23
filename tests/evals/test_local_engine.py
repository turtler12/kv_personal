"""End to end on agent F's local engine and the toy adapter: a native and a mapped (identity map) arm generate
through ``run_loaded``; with an identity map the mapped rows equal the native rows (same prefix, same streams)."""

from __future__ import annotations

import pytest
import torch
from h_evals_util import ChatTok, FakeBench, identity_map, item, make_spec, rules_with

from kvt.config.schema import BackendId, SpeedConfig
from kvt.evals import benches
from kvt.evals.base import ArmId, ResultRow
from kvt.evals.run import Loaded, run_loaded
from kvt.store.rowlog import read_with_shards
from tests.fakes.fake_adapter import FakeAdapter, FakeConfig

CFG = FakeConfig(layers=2, hidden=24, heads=2, kv_heads=1, head_dim=8, vocab=61, seed=5)


@pytest.fixture
def adapter():
    a = FakeAdapter.build(CFG)
    a.tok = ChatTok(61)
    return a


def test_native_and_identity_mapped_generate_alike(roots, adapter, monkeypatch):
    from kvt.gen.local import LocalGenerator

    items = [item(i, doc=f"d{i // 2}") for i in range(4)]
    monkeypatch.setitem(benches.BENCHES, "fakebench",
                        FakeBench(name="fakebench", eval_items=items))
    spec = make_spec(budget_first=6, budget_retry=12, task_splits=False)
    rules = rules_with(context_cap=400)
    m = adapter.spec
    native = ArmId(kind="native", label="native:receiver", model=m.name, backend=BackendId(kind="hf"))
    smap = identity_map(adapter)
    mapped = ArmId(kind="mapped", label="map:ident", model=m.name, backend=BackendId(kind="hf"), source=m.name,
                   pair="toy__toy", map_digest=smap.digest(), map_dtype="fp32", map_run_key="0" * 16)
    speed = SpeedConfig(ring_slots=2, cuda_graphs=False)
    out = {}
    for arm in (native, mapped):
        gen = LocalGenerator.from_adapter(adapter, speed=speed, loop=rules.loop)
        loaded = Loaded(model=m, tok=adapter.tok, decoder=adapter, source=adapter, slot_map=smap, generator=gen)
        with torch.no_grad():
            path = run_loaded(spec, arm, loaded, models={m.name: m}, n=4, items="eval", shard=None, n_shards=1,
                              speed=speed, rules=rules, filter_tok=None)
        gen.close()
        _, rows = read_with_shards(path)
        out[arm.kind] = {rid: ResultRow.from_json(r) for rid, r in rows.items()}
    assert out["native"].keys() == out["mapped"].keys() and len(out["native"]) >= 4
    for rid, r in out["native"].items():
        q = out["mapped"][rid]
        assert (r.text, r.finish, r.gen_tokens, r.max_new) == (q.text, q.finish, q.gen_tokens, q.max_new), rid
        assert r.context_tokens == q.context_tokens > 0 and r.served["gpu"] == "cpu"


def test_native_head_arm_generates_like_native(roots, adapter, monkeypatch):
    """``map:ident+nativehead`` through ``run_loaded``: the prompt's chat head ids reach the mapped prefix
    (``protocol.head_ids`` of the decoding model's format, matched in full), and with an identity map its rows equal
    the native arm's rows."""
    from kvt.gen.local import LocalGenerator
    from kvt.maps import bridge

    items = [item(i, doc=f"d{i // 2}") for i in range(4)]
    monkeypatch.setitem(benches.BENCHES, "fakebench", FakeBench(name="fakebench", eval_items=items))
    spec = make_spec(budget_first=6, budget_retry=12, task_splits=False)
    rules = rules_with(context_cap=400)
    m = adapter.spec
    smap = identity_map(adapter)
    native = ArmId(kind="native", label="native:receiver", model=m.name, backend=BackendId(kind="hf"))
    head = ArmId(kind="mapped", label="map:ident+nativehead", model=m.name, backend=BackendId(kind="hf"),
                 source=m.name, pair="toy__toy", map_digest=smap.digest(), map_dtype="fp32", map_run_key="0" * 16,
                 native_head=True)
    matched: list[list[int]] = []
    real = bridge.head_rows

    def spy(receiver, ids, h):  # noqa: ANN001, ANN202
        got = real(receiver, ids, h)
        matched.append([len(h or ()), *(got.lengths.tolist() if got is not None else [0])])
        return got

    monkeypatch.setattr(bridge, "head_rows", spy)
    monkeypatch.setattr("kvt.evals.arms.head_rows", spy)
    speed = SpeedConfig(ring_slots=2, cuda_graphs=False)
    out = {}
    for arm in (native, head):
        gen = LocalGenerator.from_adapter(adapter, speed=speed, loop=rules.loop)
        loaded = Loaded(model=m, tok=adapter.tok, decoder=adapter, source=adapter, slot_map=smap, generator=gen)
        with torch.no_grad():
            path = run_loaded(spec, arm, loaded, models={m.name: m}, n=4, items="eval", shard=None, n_shards=1,
                              speed=speed, rules=rules, filter_tok=None)
        gen.close()
        _, rows = read_with_shards(path)
        out[arm.label] = {rid: ResultRow.from_json(r) for rid, r in rows.items()}
    assert matched and all(h > 0 and n == h for h, n in matched), matched
    assert out["native:receiver"].keys() == out["map:ident+nativehead"].keys()
    for rid, r in out["native:receiver"].items():
        q = out["map:ident+nativehead"][rid]
        assert (r.text, r.finish, r.gen_tokens, r.max_new) == (q.text, q.finish, q.gen_tokens, q.max_new), rid
