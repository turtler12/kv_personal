from types import SimpleNamespace as NS

import pytest
from test_selective_donor import Tokenizer
from test_skim_donor import steps

from kvt_vllm import inkling_skim_timing as t


def test_clock_includes_both_source_forwards_selection_native_head_and_suffix(tmp_path, monkeypatch):
    now, calls = [0.0], []

    def step(name, seconds):
        calls.append(name)
        now[0] += seconds

    selector = t.selected

    def select(*args):
        step("full-original-selection", 2)
        return selector(*args)

    monkeypatch.setattr(t, "selected", select)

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
        metadata = dict(identity=dict(world=1), signature=[])

        def call(self, route, body):
            if route == "/skim":
                step("true-original-skim", 6)
                original = body["job"]
                count = (original["prefix_length"] - 12 + 255) // 256
                return dict(
                    probe=dict(mass=[[1 / count] * count] * 2), input_tokens=8192, rank_visit_proofs=steps(8192, 12)
                )
            step("bounded-full48-proof", 3)
            assert body["probe"] is None and len(body["input_ids"]) == 2048
            return dict(
                artifact=t.digest([body["nonce"], "pooled-mini"]),
                source_prompt_tokens=2048,
                original_full_prompt_forwarded=False,
                full_depth_rank_visit_proofs=steps(2048, 48),
            )

    class Mapper:
        checkpoint_sha256, device = "pinned", "cpu"

        def translate_pooled(self, job, source, heads, directory):
            step("mapped-genuine-memory", 4)
            assert job["selective"]["policy"] == t.POLICY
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
        job, "skim12-selective-transfer", Mini(), Small(), Mapper(), Tokenizer(), tmp_path, clock=lambda: now[0]
    )
    assert result["status"] == "ok", result
    assert result["client_ttft_ms"] == 24000 and result["request_through_receipt_ms"] == 31000
    assert calls[:4] == ["/begin", "true-original-skim", "full-original-selection", "arena"]
    assert result["original_twelve_visit_skim_and_proof_ms"] == 6000
    assert result["full_original_lexical_and_probe_selection_ms"] == 2000
    assert result["bounded_donor_capture_and_qkv_proof_ms"] == 3000
    assert result["translation"]["source_total_forward_tokens"] == 8192 + 2048
    assert result["translation"]["source_visit_tokens"] == 12 * 8192 + 48 * 2048
    assert not result["native_head_amortized"]


def test_short_fallback_precedes_skim_or_selection(tmp_path, monkeypatch):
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
            pytest.fail("short fallback must not run either source forward")

    monkeypatch.setattr(t, "selected", lambda *a: pytest.fail("fallback must precede selector"))
    job = t.base.raw_job("short", list(range(1024)))
    result = t.measure_one(job, "native-fallback", Mini(), Small(), NS(checkpoint_sha256="pin"), Tokenizer(), tmp_path)
    assert result["status"] == "ok" and result["donor_model_requests"] == 0
    assert not result.get("skim_model_request_attempted", False)
