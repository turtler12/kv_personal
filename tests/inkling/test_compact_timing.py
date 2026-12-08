from types import SimpleNamespace as NS

import pytest
import torch
from test_vllm_map import arguments
from test_vllm_map import trained as trained

from kvt_vllm import inkling_compact_timing as t
from kvt_vllm.inkling_compact_memory import pool
from kvt_vllm.inkling_salience import chunk_mass
from kvt_vllm.inkling_training import STATES


def test_tp_salience_matches_full_head_mean():
    torch.manual_seed(5)
    q, k = torch.randn(3, 8, 4), torch.randn(777, 4, 4)
    mass = chunk_mass(q, k, 256) / len(q)
    spec = dict(head=0, end=777, chunk=256, q_positions=[777, 778, 779], original_ids_sha256="fixture", visits=[9, 21, 33, 45])
    replies = [{**spec, "rank": rank, "mass": [(chunk_mass(q[:, rank * 4:(rank + 1) * 4], k[:, rank * 2:(rank + 1) * 2], 256) / len(q)).tolist()] * 4}
               for rank in range(2)]
    result = t.merge_salience(replies)
    torch.testing.assert_close(torch.tensor(result["mass"][0]), mass)
    with pytest.raises(ValueError, match="ranks"):
        t.merge_salience([replies[0], replies[0]])
    with pytest.raises(ValueError, match="no salience"):
        t.merge_salience([])


def test_pooled_projection_all_ranks_matches_reference(trained):
    directory, sources, kwargs = arguments(trained)
    mini = dict(identity=sources[0]["identity"], signature=sources[0]["snapshot"]["signature"])
    small = dict(identity=kwargs["target_identity"], signature=kwargs["target_signature"])
    mapper = t.ResidentCompact(directory, mini, small, "cpu")
    bins = [[0, 4], [4, 8]]
    job = {"boundary": {"input_ids": [3, 7, 8], "native_head_tokens": 0}, "prefix_length": 2,
           "replay": {"original_boundary": {"input_ids": list(range(9))}}, "memory": {"bins": bins}}
    result, receipt = mapper.translate(job, sources, kwargs["embedding_bundle"])
    assert receipt["source_full_prompt_sha256"] == t.digest(list(range(9)))
    for visit, spec in enumerate(kwargs["target_signature"]):
        for state in STATES:
            if (visit, state) in mapper.weights:
                neighbors, w = mapper.weights[visit, state]
                rows = [pool(s["snapshot"]["states"][v]["groups"][state].flatten(1), bins) for v in neighbors for s in sources]
                expected = (torch.cat(rows + [pool(kwargs["embedding_bundle"]["embeddings"].flatten(1), bins)], 1) @ w).bfloat16()
                width = t.mapping._width(spec, state)
                for rank, envelope in enumerate(result):
                    assert torch.equal(envelope["snapshot"]["states"][visit]["groups"][state].flatten(1), expected[:, rank * width:(rank + 1) * width])
            else:
                assert all(not e["snapshot"]["states"][visit]["groups"][state].any() for e in result)


def test_end_to_end_clock_includes_head_capture_source_io_map_and_suffix(tmp_path, monkeypatch):
    now, calls = [0.0], []
    def step(name, amount):
        calls.append(name)
        now[0] += amount
    class Small:
        metadata = {"identity": "small"}
        def call(self, route, body):
            step(route, 1)
            return {"artifact": "head", "native_head_tokens": 12}
        def generate(self, body, on_token):
            step("native-suffix", 5)
            on_token([7])
            step("post-token-receipt", 10)
            return {"token_ids": [7], "prefill_timing": {"prefill_to_logits_ms": None}}
    class Mini:
        metadata = {"identity": "mini"}
        def call(self, route, body):
            step("full-mini-and-salience", 3)
            return {"artifact": "mini", "probe": {}}
    class Mapper:
        checkpoint_sha256, device = "pinned", "cpu"
        def translate(self, *args):
            step("actual-compact-map", 4)
            return [], {}
    def read(*args):
        step("read-ranks", 2)
        return []
    def save(*args):
        step("write-target-ranks", 6)
        return []
    monkeypatch.setattr(t.mapping, "read_envelopes", read)
    monkeypatch.setattr(t.mapping, "save_translated", save)
    monkeypatch.setattr(t.torch, "load", lambda *a, **kw: {})
    monkeypatch.setattr(t, "compact_job", lambda job, *a, **kw: {**job, "memory": {}})
    job = t.raw_job("fixture", list(range(100)))
    result = t.measure_one(job, "compact-wide", Mini(), Small(), Mapper(), None, tmp_path, clock=lambda: now[0])
    assert result["status"] == "ok"
    assert result["client_ttft_ms"] == 24000
    assert result["request_through_receipt_ms"] == 34000
    assert calls[:3] == ["/begin", "/head-capture", "full-mini-and-salience"]
    assert not result["native_head_amortized"]
    assert result["pure_engine_prefill_ms"] is None


def test_native_control_skips_all_donor_and_mapping_work(tmp_path):
    class Small:
        metadata = {}
        def call(self, *args):
            return {}
        def generate(self, body, on_token):
            assert "artifact" not in body and len(body["input_ids"]) == 100
            on_token([9])
            return {"token_ids": [9], "prefill_timing": {"prefill_to_logits_ms": None}}
    mini = NS(metadata={})
    mapper = NS(checkpoint_sha256="pinned")
    result = t.measure_one(t.raw_job("fixture", list(range(100))), "native-small", mini, Small(), mapper, None, tmp_path)
    assert result["status"] == "ok" and result["token_ids"] == [9]


def test_raw_opening_and_query_exact_positions():
    job = t.raw_job("fixture", list(range(32768)))
    assert job["boundary"]["native_head_tokens"] == 12
    assert job["boundary"]["mapped_context_tokens"] == 32755
    assert t.probe_spec(job)["q_positions"] == [32767]


def test_native_opening_is_preserved_in_compact_target(trained):
    directory, sources, kwargs = arguments(trained, head=2)
    mini = dict(identity=sources[0]["identity"], signature=sources[0]["snapshot"]["signature"])
    small = dict(identity=kwargs["target_identity"], signature=kwargs["target_signature"])
    mapper = t.ResidentCompact(directory, mini, small, "cpu")
    job = {"boundary": {"input_ids": [0, 1, 3, 7, 8], "native_head_tokens": 2}, "prefix_length": 4,
           "replay": {"original_boundary": {"input_ids": list(range(9))}}, "memory": {"bins": [[2, 4], [4, 8]]}}
    result, _ = mapper.translate(job, sources, kwargs["embedding_bundle"], kwargs["heads"])
    for rank, envelope in enumerate(result):
        for visit, state in enumerate(envelope["snapshot"]["states"]):
            for name, value in state["groups"].items():
                start = state["kv_start"] if name in STATES[:2] else state["conv_start"]
                if start < 2:
                    expected = t.mapping._slice([kwargs["heads"][rank]], visit, name, start, 2, "cpu", replicate=True)
                    assert torch.equal(value.flatten(1)[:2 - start], expected.bfloat16())


def test_gpu_runner_uses_exact_devices_and_same_host_identity():
    from pathlib import Path

    from scripts.inkling_compact_timing_runner import base_command
    config = {key: "/fixture/" + key for key in ("code", "models", "checkpoint", "inputs", "overnight_inputs")}
    command = base_command(config, Path("/output"), "0,1,2,3")
    assert command[command.index("--gpus") + 1] == '"device=0,1,2,3"'
    assert "--uts=host" in command and "--network=host" in command


def test_one_mini_forward_produces_both_salience_and_cache(tmp_path, monkeypatch):
    service = object.__new__(t.Service)
    service.role, service.root, service.maximum = "mini", tmp_path, 2048
    service.info = {"identity": {"world": 2}}
    service.metadata = {"deployment_sha256": "pin"}
    spec = dict(head=12, end=1024, chunk=256, q_positions=[1024], original_ids_sha256="fixture", visits=[9, 21, 33, 45])
    calls = []
    def rpc(method, *args, **kwargs):
        calls.append(method)
        if method == "inkling_salience_end":
            return [{**spec, "rank": rank, "mass": [[0.25] * 4] * 4} for rank in range(2)]
        return []
    service.llm = NS(collective_rpc=rpc)
    monkeypatch.setattr(t.pilot, "native_generate", lambda *a, **kw: calls.append("forward"))
    monkeypatch.setattr(t, "wait_capture_receipts", lambda *a: None)
    monkeypatch.setattr(t, "verify_ranks", lambda *a: [])
    result = service.request("/capture", {"deployment_sha256": "pin", "nonce": "a" * 32,
                                         "input_ids": list(range(1025)), "probe": spec}, lambda e: None)
    assert calls == ["inkling_salience_start", "forward", "inkling_salience_end", "inkling_embeddings"]
    assert result["source_prompt_tokens"] == 1025


def test_first_token_precedes_receipt_audit(tmp_path, monkeypatch):
    service = object.__new__(t.Service)
    service.role, service.root, service.maximum = "small", tmp_path, 100
    service.info = {"identity": {"world": 2}}
    service.metadata = {"deployment_sha256": "pin", "settings": {"max_num_batched_tokens": 1024}}
    service.clocks = {"a" * 32: {"start": 1, "domain": None}}
    service.llm = NS(collective_rpc=lambda *a, **kw: [])
    calls = []
    monkeypatch.setattr(t, "verify_ranks", lambda *a: [{"rank": 0}, {"rank": 1}])
    monkeypatch.setattr(t.pilot, "native_generate", lambda *a, **kw: NS(outputs=[NS(token_ids=[7])]))
    monkeypatch.setattr(t.pilot, "loaded_request_id", lambda *a: "internal")
    monkeypatch.setattr(t.pilot, "verify_loaded", lambda *a: calls.append("audit") or [])
    monkeypatch.setattr(t, "engine_timing", lambda *a: {})
    monkeypatch.setattr(t, "prefill_result", lambda *a, **kw: {"prefill_to_logits_ms": None})
    result = service.request("/generate", {"deployment_sha256": "pin", "nonce": "a" * 32,
                        "input_ids": [0, 1, 2, 3, 4], "artifact": "fixture", "prefix_length": 2}, lambda e: calls.append("first-token"))
    assert calls == ["first-token", "audit"]
    assert result["native_prompt_tokens"] == 3


def test_waiting_sweep_honors_new_quality_sessions(tmp_path, monkeypatch):
    import json

    from scripts import inkling_compact_timing_runner as runner
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"wait_sessions": []}))
    monkeypatch.setattr(runner, "predecessor_running", lambda names: "quality-next" in names)
    assert not runner.quality_pending(config)
    config.write_text(json.dumps({"wait_sessions": ["quality-next"]}))
    assert runner.quality_pending(config)


def test_future_profiles_can_reuse_flashinfer_cache_without_changing_gpu_flags():
    from pathlib import Path

    from scripts.inkling_compact_timing_runner import base_command
    config = {key: "/fixture/" + key for key in ("code", "models", "checkpoint", "inputs", "overnight_inputs")}
    config["kernel_cache"] = "/fixture/compiled-kernels"
    command = base_command(config, Path("/output"), "4")
    assert "/fixture/compiled-kernels:/root/.cache/flashinfer" in command
    assert command[command.index("--gpus") + 1] == '"device=4"'


def test_predecessor_matches_exact_tmux_session(monkeypatch):
    from scripts import inkling_compact_timing_runner as runner
    calls=[]
    def check(command,**kwargs):
        calls.append(command)
        return NS(returncode=0 if command[-1]=="timing" else 1)
    monkeypatch.setattr(runner.sp,"run",check)
    assert not runner.predecessor_running(["timing", "=timing"])
    assert all(call[-1] == "=timing" for call in calls)
