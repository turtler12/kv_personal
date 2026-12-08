"""CPU numerical/lifecycle tests; real CUDA handoff needs the staged run."""
import copy
from types import SimpleNamespace as NS

import pytest
import torch
from test_compact_memory import Tokenizer
from test_vllm_map import arguments, identity, worker
from test_vllm_map import trained as trained

from kvt_vllm import inkling_compact_fast_timing as fast
from kvt_vllm import inkling_compact_timing as base
from kvt_vllm.inkling_compact_memory import compact_job, pool
from kvt_vllm.inkling_compact_shared import PooledArena, pool_native_cache, pooled_embeddings


def test_native_page_pool_and_paired_embeddings_match_materialized_reference(tmp_path):
    ids, bins = list(range(9)), [[0, 4], [4, 8]]
    bridge, tables = worker(0, 2, mini=True)
    arena = PooledArena.create(tmp_path / "source", identity("mini", 2), bridge._signature(), ids, bins)
    for rank in range(2):
        bridge, tables = worker(rank, 2, mini=True)
        pool_native_cache(bridge, tables, arena, "same-request")
        snapshot = bridge.export_request(tables, len(ids), request_id="reference")
        for visit, spec in enumerate(bridge._signature()):
            if spec["window"] is None:
                for state in ("cached_k", "cached_v"):
                    expected = pool(snapshot["states"][visit]["groups"][state].flatten(1), bins)
                    assert torch.equal(arena.tensor(f"source/{rank}/{visit}/{state}"), expected)
    torch.manual_seed(19)
    table = torch.randn(9, 8).bfloat16()
    expected = torch.stack((table, torch.cat((torch.zeros_like(table[:1]), table[:-1]))), 1)
    got = pooled_embeddings(lambda x: table[x], ids, bins, "cpu")
    torch.testing.assert_close(got, pool(expected.flatten(1), bins), rtol=0, atol=0)
    arena.claim("embeddings")
    arena.tensor("embeddings").copy_(got)
    arena.publish("embeddings", 0, "embedding")
    arena.verified(identity("mini", 2), bridge._signature(), ids, bins)
    assert all("conv" not in key for key in arena.slots)
    assert all(entry["shape"][0] == 2 for entry in arena.slots.values())
    with pytest.raises(ValueError, match="positions"):
        arena.verified(identity("mini", 2), bridge._signature(), ids, [[0, 3], [3, 8]])
    with pytest.raises(FileExistsError):
        arena.claim("source", 0)
    arena.close()


def test_pooled_target_all_states_ranks_and_native_opening_equal_reference(trained, tmp_path):
    directory, sources, kwargs = arguments(trained, head=2)
    mini = dict(identity=sources[0]["identity"], signature=sources[0]["snapshot"]["signature"])
    small = dict(identity=kwargs["target_identity"], signature=kwargs["target_signature"])
    baseline = base.ResidentCompact(directory, mini, small, "cpu")
    mapper = fast.ResidentPooled(directory, mini, small, "cpu")
    ids, bins = list(range(9)), [[2, 4], [4, 8]]
    job = {"boundary": {"input_ids": [0, 1, 3, 7, 8], "native_head_tokens": 2}, "prefix_length": 4,
           "replay": {"original_boundary": {"input_ids": ids}}, "memory": {"bins": bins}}
    source = PooledArena.create(tmp_path / "source", mini["identity"], mini["signature"], ids, bins)
    for rank in range(mini["identity"]["world"]):
        bridge, tables = worker(rank, mini["identity"]["world"], mini=True)
        pool_native_cache(bridge, tables, source, "native-request")
    source.claim("embeddings")
    source.tensor("embeddings").copy_(pool(kwargs["embedding_bundle"]["embeddings"].flatten(1), bins))
    source.publish("embeddings", 0, "embeddings")
    expected, _ = baseline.translate(job, sources, kwargs["embedding_bundle"], kwargs["heads"])
    target, receipt = mapper.translate_pooled(job, source, kwargs["heads"], tmp_path / "target")
    actual = target.envelopes("target")
    for left, right in zip(expected, actual, strict=True):
        for old, new in zip(left["snapshot"]["states"], right["snapshot"]["states"], strict=True):
            assert old["kv_start"] == new["kv_start"] and old["conv_start"] == new["conv_start"]
            for state in base.STATES:
                assert torch.equal(old["groups"][state], new["groups"][state])
    assert not receipt["tensor_serialization"]
    service = object.__new__(fast.Service)
    service.root, service.info = tmp_path, small
    receipts = service.verify_target("target", 4, job["boundary"]["input_ids"])
    assert len(receipts) == small["identity"]["world"]
    assert all(r["identity"] == small["identity"] for r in receipts)
    with pytest.raises(ValueError, match="provenance"):
        service.verify_target("target", 4, [1, 0, 3, 7, 8])
    del actual, right, new
    target.close()
    source.close()


@pytest.mark.parametrize("length", [100, 1024, 32768, 65536])
def test_preplanned_bins_equal_real_policy_after_salience(length):
    job = base.raw_job("fixture", list(range(length)))
    n = (length - 13 + 255) // 256
    salience = {**base.probe_spec(job), "mass": [[1 / n] * n] * 4}
    actual = compact_job(job, Tokenizer(), **base.POLICY,
                         salience=salience if length - 13 >= 1024 else None)
    assert fast.planned_bins(job, Tokenizer()) == actual["memory"]["bins"]


def test_pooled_arena_rejects_query_overlaps_and_stale_generation(tmp_path):
    bridge, _ = worker(0, 1, mini=True)
    for i, bins in enumerate(([[0, 9]], [[0, 5], [4, 8]], [[-1, 3]], [[2, 2]])):
        with pytest.raises(ValueError):
            PooledArena.create(tmp_path / str(i), identity("mini", 1), bridge._signature(), list(range(9)), bins)
    arena = PooledArena.create(tmp_path / "good", identity("mini", 1), bridge._signature(), list(range(9)), [[0, 8]])
    arena.claim("source", 0)
    arena.publish("source", 0, "request")
    arena.config["generation"] = "stale"
    with pytest.raises(ValueError, match="generation"):
        arena.ready("source", 0)
    arena.close()


def test_fast_service_keeps_original_settings_except_opt_in_transport():
    settings = {"kv_transfer_config": {"kv_connector": "original", "kv_connector_module_path": "original"}, "other": 17}
    service = object.__new__(fast.Service)
    for role in ("mini", "small"):
        value = copy.deepcopy(settings)
        service.configure_settings(value, role)
        assert value["other"] == 17
        assert value["kv_transfer_config"]["kv_connector"] == ("CompactSourceConnector" if role == "mini" else "CompactTargetConnector")


def test_fast_capture_uses_one_forward_and_no_full_embedding_export(tmp_path, monkeypatch):
    bridge, _ = worker(0, 1, mini=True)
    ident = identity("mini", 1)
    ids, nonce = list(range(9)), "a" * 32
    artifact = base.digest([nonce, "pooled-mini"])
    arena = PooledArena.create(tmp_path / artifact, ident, bridge._signature(), ids, [[0, 8]])
    arena.claim("source", 0)
    arena.publish("source", 0, "request")
    arena.claim("embeddings")
    arena.publish("embeddings", 0, "embeddings")
    generation = arena.config["generation"]
    arena.close()
    calls = []
    def rpc(name, **kwargs):
        calls.append(name)
        return [dict(rank=0, generation=generation)]
    service = object.__new__(fast.Service)
    service.root, service.role, service.maximum = tmp_path, "mini", 10
    service.info = dict(identity=ident, signature=bridge._signature())
    service.metadata = {"deployment_sha256": "pin"}
    service.llm = NS(collective_rpc=rpc)
    monkeypatch.setattr(base.pilot, "native_generate", lambda *a, **kw: calls.append("forward"))
    result = service.request("/capture", dict(deployment_sha256="pin", nonce=nonce, input_ids=ids, probe=None), lambda x: None)
    assert calls == ["forward", "inkling_compact_embeddings"]
    assert result["pooled_rows"] == 1


def test_fast_clock_charges_source_pool_handoff_map_and_native_head(tmp_path, monkeypatch):
    now, calls = [0.0], []
    def step(name, seconds):
        calls.append(name)
        now[0] += seconds
    bridge, _ = worker(0, 1, mini=True)
    class Small:
        metadata = {"identity": identity("small", 1)}
        def call(self, route, body):
            step(route, 1)
            return {"artifact": "head"}
        def generate(self, body, on_token):
            step("restore-and-native-evidence", 5)
            on_token([7])
            step("post-token-audit", 10)
            return {"token_ids": [7], "prefill_timing": {"prefill_to_logits_ms": None}}
    class Mini:
        metadata = {"identity": identity("mini", 1), "signature": bridge._signature()}
        def call(self, route, body):
            step("native-mini-pooling-and-handoff", 3)
            return {"artifact": base.digest([body["nonce"], "pooled-mini"]), "probe": None}
    class Mapper:
        checkpoint_sha256, device = "pinned", "cpu"
        def translate_pooled(self, job, source, heads, directory):
            step("resident-map-and-target-handoff", 4)
            return NS(config={"bytes": 64}, close=lambda: None), {}
    def read(*args):
        step("native-head-read", 2)
        return []
    monkeypatch.setattr(base.mapping, "read_envelopes", read)
    result = fast.measure_one(base.raw_job("fixture", list(range(100))), "compact-wide",
                              Mini(), Small(), Mapper(), Tokenizer(), tmp_path, clock=lambda: now[0])
    assert result["status"] == "ok", result
    assert result["client_ttft_ms"] == 16000
    assert result["request_through_receipt_ms"] == 26000
    assert result["mapping_wall_ms"] == 4000
    assert result["stage_wall_ms"] == {"setup": 1000, "head_capture": 1000, "donor_capture": 3000,
                                       "selector": 0, "head_read": 2000, "mapper_and_target_handoff": 4000,
                                       "receiver_to_first_token": 5000}
    assert sum(result["stage_wall_ms"].values()) == result["client_ttft_ms"]
    assert calls == ["/begin", "/head-capture", "native-mini-pooling-and-handoff", "native-head-read",
                     "resident-map-and-target-handoff", "restore-and-native-evidence", "post-token-audit"]
    assert not result["native_head_amortized"] and result["pure_engine_prefill_ms"] is None


def test_mass80_variant_preserves_compact_bins_and_expands_only_native_evidence():
    from scripts.inkling_attention_coverage import change
    job = base.raw_job("fixture", list(range(32768)))
    count = (32768 - 13 + 255) // 256
    probe = {**base.probe_spec(job), "mass": [[1 / count] * count] * 4}
    wide = compact_job(job, Tokenizer(), **base.POLICY, salience=probe)
    variant = change(wide, probe, Tokenizer())
    assert variant["memory"]["bins"] == wide["memory"]["bins"]
    assert variant["prefix_length"] == wide["prefix_length"] == 44
    assert variant["boundary"]["input_ids"][:44] == wide["boundary"]["input_ids"][:44]
    assert wide["memory"]["native_evidence_tokens"] <= variant["memory"]["native_evidence_tokens"] <= 16384
    assert variant["coverage"]["after"] >= variant["coverage"]["before"]
    assert variant["boundary"]["input_ids"][-1] == job["boundary"]["input_ids"][-1]


@pytest.mark.parametrize("bins", [[[0, 3],[3, 8]], [[2, 5],[5, 8]]])
def test_bounded_gather_matches_all_paged_rows_and_one_native_embedding_lookup(tmp_path,bins):
    from kvt_vllm.inkling_compact_shared import bounded_embeddings
    ids=list(range(9));bridge,tables=worker(0,2,mini=True)
    args=(identity("mini",2),bridge._signature(),ids,bins)
    ref=PooledArena.create(tmp_path/"ref",*args);new=PooledArena.create(tmp_path/"new",*args)
    pool_native_cache(bridge,tables,ref,"a")
    pool_native_cache(bridge,tables,new,"b",bounded=True)
    for k in ref.slots:
        if k.startswith("source/0/"):
            assert torch.equal(ref.tensor(k),new.tensor(k))
    ref.close();new.close()
    table=torch.randn(9,17).bfloat16();calls=[]
    def embed(ix):
        calls.append(len(ix))
        return table[ix]
    actual=bounded_embeddings(embed,ids,bins,"cpu")
    assert len(calls)==1
    assert torch.equal(actual,pooled_embeddings(embed,ids,bins,"cpu"))
