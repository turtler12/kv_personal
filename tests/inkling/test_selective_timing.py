from types import SimpleNamespace as NS

import pytest
import torch
from test_selective_donor import Tokenizer
from test_vllm_map import arguments
from test_vllm_map import trained as trained

from kvt_vllm import inkling_selective_timing as t
from kvt_vllm.inkling_selective_donor import selective_job


@pytest.mark.parametrize("request_started,extra_ms", [(None, 0), (-8.0, 8000)])
def test_clock_charges_full_selection_native_head_real_bounded_source_and_map(
    tmp_path, monkeypatch, request_started, extra_ms
):
    now, calls = [0.0], []

    def step(name, seconds):
        calls.append(name)
        now[0] += seconds

    actual_selector = t.selective_job

    def select(*args):
        step("full-original-lexical", 2)
        return actual_selector(*args)

    monkeypatch.setattr(t, "selective_job", select)

    class Small:
        metadata = dict(identity=dict(world=1))

        def call(self, route, body):
            step(route, 1)
            return dict(artifact="head")

        def generate(self, body, on_token):
            step("native-evidence", 5)
            on_token([7])
            step("after-first-token", 7)
            return dict(token_ids=[7], load_receipts=[{}], prefill_timing=dict(prefill_to_logits_ms=None))

    class Mini:
        metadata = dict(identity={}, signature=[])

        def call(self, route, body):
            step("selective-source-proof", 3)
            assert body["probe"] is None and len(body["input_ids"]) == 2048
            return dict(
                artifact=t.digest([body["nonce"], "pooled-mini"]),
                source_prompt_tokens=2048,
                original_full_prompt_forwarded=False,
            )

    class Mapper:
        checkpoint_sha256, device = "pinned", "cpu"

        def translate_pooled(self, job, source, heads, directory):
            step("mapped-genuine-memory", 4)
            assert len(job["selective"]["donor_input_ids"]) == 2048
            return NS(config=dict(bytes=100), close=lambda: None), {}

    def arena(*args, **kwargs):
        step("arena", 1)
        return NS(config=dict(bytes=200), close=lambda: None)

    monkeypatch.setattr(t.PooledArena, "create", arena)
    monkeypatch.setattr(t.base, "signature", lambda metadata: [])

    def read(*args):
        step("physical-head-read", 1)
        return []

    monkeypatch.setattr(t.base.mapping, "read_envelopes", read)
    job = t.base.raw_job("fixture", list(range(8192)))
    result = t.measure_one(
        job,
        "selective-transfer",
        Mini(),
        Small(),
        Mapper(),
        Tokenizer(),
        tmp_path,
        clock=lambda: now[0],
        request_started=request_started,
    )
    assert result["status"] == "ok", result
    assert result["client_ttft_ms"] == 18000 + extra_ms and result["request_through_receipt_ms"] == 25000 + extra_ms
    assert calls[:3] == ["/begin", "full-original-lexical", "arena"]
    assert result["full_original_lexical_preprocessing_ms"] == 2000
    assert result["bounded_donor_capture_and_qkv_proof_ms"] == 3000
    assert result["receiver_suffix_to_first_token_ms"] == 5000
    assert not result["native_head_amortized"]
    assert len(result["selective"]["donor_input_ids"]) == 2048


def test_service_rejects_full_donor_and_any_attention_selection():
    service = object.__new__(t.Service)
    service.role = "mini"
    for body in [dict(input_ids=list(range(2049)), probe=None), dict(input_ids=list(range(2048)), probe={})]:
        with pytest.raises(ValueError, match="forbids"):
            service.request("/capture", body, lambda x: None)


def test_pooled_mapper_consumes_selected_ids_and_matches_frozen_reference(trained, tmp_path):
    directory, sources, kwargs = arguments(trained, head=2)
    mini = dict(identity=sources[0]["identity"], signature=sources[0]["snapshot"]["signature"])
    small = dict(identity=kwargs["target_identity"], signature=kwargs["target_signature"])
    ids = list(range(1030))
    boundary = dict(
        input_ids=ids,
        input_ids_sha256=t.digest(ids),
        native_head_tokens=2,
        mapped_context_tokens=1024,
        native_suffix_tokens=4,
        prompt_tokens=len(ids),
        prompt_sha256="original",
    )
    original = t.base.pilot._job("fixture", boundary, dict(max_tokens=1), item_id="fixture", messages=[])
    job = selective_job(original, Tokenizer())
    donor = job["selective"]["donor_input_ids"]
    arena = t.PooledArena.create(tmp_path / "source", mini["identity"], mini["signature"], donor, job["memory"]["bins"])
    generator = torch.Generator().manual_seed(741)
    for key in arena.slots:
        tensor = arena.tensor(key)
        tensor.copy_(torch.randn(tensor.shape, generator=generator) * 0.01)
    del tensor
    for rank in range(mini["identity"]["world"]):
        arena.claim("source", rank)
        arena.publish("source", rank, "actual")
    arena.claim("embeddings")
    arena.publish("embeddings", 0, "actual")
    mapper = t.ResidentSelective(directory, mini, small, "cpu")
    target, receipt = mapper.translate_pooled(job, arena, kwargs["heads"], tmp_path / "target")
    for (visit, state), (neighbors, weights) in mapper.weights.items():
        rows = [
            arena.tensor(f"source/{rank}/{v}/{state}") for v in neighbors for rank in range(mini["identity"]["world"])
        ]
        expected = (torch.cat([*rows, arena.tensor("embeddings")], 1) @ weights).bfloat16()
        for rank in range(small["identity"]["world"]):
            actual = target.tensor(f"target/{rank}/{visit}/{state}").flatten(1)[2:]
            width = actual.shape[1]
            assert torch.equal(actual, expected[:, rank * width : (rank + 1) * width])
    assert receipt["source_actual_input_ids_sha256"] == t.digest(donor) != t.digest(ids)
    assert receipt["original_request_input_ids_sha256"] == t.digest(ids)
    assert receipt["source_total_forward_tokens"] == len(donor) <= 2048
    assert receipt["mapper_sha256"] == t.digest([t.POLICY, mapper.checkpoint_sha256])
    del actual, rows
    target.close()
    arena.close()


def test_native_qkv_hook_proves_each_actual_chunk_and_rejects_replay(monkeypatch):
    import contextlib
    import sys

    sync = NS(gpu_sync_allowed=contextlib.nullcontext)
    monkeypatch.setitem(sys.modules, "vllm.utils.gpu_sync_debug", sync)
    monkeypatch.setitem(sys.modules, "vllm.distributed", NS(get_tensor_model_parallel_rank=lambda: 0))
    cache = torch.zeros(1)
    keys = torch.arange(5 * 16 * 2).reshape(5, 16, 2).bfloat16()
    values = keys + 3
    calls = []
    att = NS(
        _fa4_attention=lambda *a: calls.append("native"),
        _pass_cache=lambda pi: (None, cache),
        _split_kv_cache=lambda c: (keys, values),
    )
    model = NS(model=NS(layers=[NS(attn=att)]), text_config=NS(layer_visit_ids=lambda p: [3]))
    monkeypatch.setattr(t, "from_model", lambda m: NS(visits=[NS(logical_visit=3, window=None)]))
    worker = object.__new__(t.SelectiveWorker)
    worker.model_runner = NS(get_model=lambda: model)
    worker.inkling_selective_arm(64, "hash")
    for end in [32, 64]:
        md = NS(seq_lens=[end], num_actual_tokens=32, block_table=torch.tensor([[1, 2, 3, 4]]))
        att._fa4_attention(md, cache, torch.ones(32, 2).bfloat16(), None, None, None, None, None, 0)
    proof = worker.inkling_selective_read()
    assert calls == ["native", "native"] and proof["ranges"][3] == [[0, 32], [32, 64]]
    assert [row["position"] for row in proof["samples"][3]] == [0, 32, 63]
    assert all(
        len(row["q"]["sha256"]) == len(row["k"]["sha256"]) == len(row["v"]["sha256"]) == 64
        for row in proof["samples"][3]
    )
    worker.inkling_selective_arm(64, "second")
    worker.selective_proof.update(ranges={3: [[0, 32], [0, 64]]}, samples=proof["samples"])
    with pytest.raises(ValueError, match="missing/replayed"):
        worker.inkling_selective_read()


def test_short_service_falls_back_before_any_donor_or_selection(tmp_path, monkeypatch):
    class Small:
        metadata = dict(identity={})

        def call(self, route, body):
            assert route == "/begin"

        def generate(self, body, first):
            assert body["input_ids"] == list(range(1024)) and "artifact" not in body
            first([7])
            return dict(token_ids=[7], prefill_timing=dict(prefill_to_logits_ms=1))

    class Mini:
        metadata = {}

        def call(self, *args):
            pytest.fail("short fallback must not run donor")

    monkeypatch.setattr(t, "selective_job", lambda *a: pytest.fail("short fallback must precede lexical selection"))
    job = t.base.raw_job("realtext-0-1024", list(range(1024)))
    result = t.measure_one(job, "native-fallback", Mini(), Small(), NS(checkpoint_sha256="pin"), Tokenizer(), tmp_path)
    assert result["status"] == "ok" and result["arm"] == "native-fallback"
    assert result["donor_model_requests"] == result["donor_forward_tokens"] == result["transferred_slots"] == 0
    assert result["full_original_native_prompt"] and result["actual_target_input_ids"] == list(range(1024))
    with pytest.raises(ValueError, match="restricted"):
        t.measure_one(
            t.base.raw_job("long", list(range(4096))), "native-fallback", Mini(), Small(), None, None, tmp_path
        )
