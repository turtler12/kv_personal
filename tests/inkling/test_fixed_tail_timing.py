from types import SimpleNamespace

import pytest

from kvt_vllm import inkling_fixed_tail_timing as timing


@pytest.mark.parametrize("tail", [1, 64])
def test_actual_tail_boundary_and_full_pipeline_are_inside_first_token_clock(tmp_path, monkeypatch, tail):
    now = [0.0]
    ids = list(range(100))
    end = len(ids) - tail
    calls = []

    def tick(name):
        now[0] += 1
        calls.append(name)

    class Small:
        metadata = dict(identity={"role": "small", "world": 1}, signature=[])

        def call(self, route, body):
            tick(route)
            if route == "/head-capture":
                assert body["input_ids"] == ids[:12]
            return dict(artifact="head")

        def generate(self, body, first_token):
            assert body["input_ids"] == ids and body["prefix_length"] == end
            tick("generate")
            first_token([9])
            tick("post-token-audit")
            return dict(
                token_ids=[9],
                prefill_timing=dict(prefill_to_logits_ms=7000),
                original_prompt_tokens=100,
                injected_tokens=end,
                native_prompt_tokens=tail,
                load_receipts=[{"rank": 0}],
            )

    class Mini:
        metadata = dict(identity="mini")

        def call(self, route, body):
            assert route == "/capture" and body["input_ids"] == ids[:end] and body["probe"] is None
            tick("capture")
            return dict(artifact="donor")

    def read_envelopes(root, artifact, identity, actual_ids):
        assert actual_ids == (ids[:12] if isinstance(identity, dict) else ids[:end])
        tick("load-" + ("small" if isinstance(identity, dict) else identity))
        return []

    def translate(mapper, sources, **kwargs):
        assert kwargs["source_input_ids"] == kwargs["target_input_ids"] == ids[:end]
        assert kwargs["head_input_ids"] == ids[:12]
        assert kwargs["adapter"] == "corrector"
        tick("mapping")
        return [], dict(prefix_length=end)

    def save(*args):
        tick("save")
        return []

    monkeypatch.setattr(timing.mapping, "read_envelopes", read_envelopes)
    monkeypatch.setattr(timing.mapping, "translate", translate)
    monkeypatch.setattr(timing.mapping, "save_translated", save)
    monkeypatch.setattr(timing.torch, "load", lambda *a, **kw: {})
    job = dict(uid="test", boundary=dict(input_ids=ids, native_head_tokens=12), prefix_length=end)
    result = timing.measure_one(
        job,
        "mapped",
        Mini(),
        Small(),
        SimpleNamespace(index={"run": {"provenance": {}}}),
        "corrector",
        tmp_path,
        clock=lambda: now[0],
    )
    assert result["status"] == "ok"
    assert result["native_suffix_tokens"] == tail
    assert result["client_ttft_ms"] == 8000
    assert result["request_through_audit_ms"] == 9000
    assert sum(result["phases_ms"].values()) == result["client_ttft_ms"]
    assert calls == [
        "/begin",
        "/head-capture",
        "capture",
        "load-mini",
        "load-small",
        "mapping",
        "save",
        "generate",
        "post-token-audit",
    ]


def test_real_dispatcher_captures_exact_opening_and_verifies_saved_native_ranks(tmp_path, monkeypatch):
    from kvt_vllm.inkling_transfer import digest, save_rank

    service = timing.Service.__new__(timing.Service)
    service.role, service.root, service.maximum = "small", tmp_path, 1024
    identity = dict(world=8, model_revision="pinned-small")
    service.info = dict(identity=identity)
    service.metadata = dict(deployment_sha256="deployment", settings={"max_num_batched_tokens": 1024})
    service.clocks = {}
    service.llm = object()
    ids, calls = list(range(12)), []
    body = dict(nonce="a" * 32, input_ids=ids, deployment_sha256="deployment")

    def generate(engine, actual, generation, *, capture=False, transfer=None):
        assert engine is service.llm and actual == ids and generation == {} and capture
        assert transfer["inkling_action"] == "capture"
        calls.append(actual)
        for rank in range(8):
            snapshot = dict(rank=rank, world=8, prefix_length=len(actual), signature=[])
            save_rank(tmp_path, transfer["inkling_artifact"], snapshot, identity, digest(actual))

    monkeypatch.setattr(timing.pilot, "native_generate", generate)
    assert service.request("/begin", body, lambda value: None) == {"started": True}
    receipt = service.request("/head-capture", body, lambda value: None)
    assert calls == [ids]
    assert receipt["native_head_tokens"] == 12 and receipt["reused"] is False
    assert [r["rank"] for r in receipt["rank_receipts"]] == list(range(8))
    assert all(r["identity"] == identity and r["prefix_sha256"] == digest(ids) for r in receipt["rank_receipts"])
    with pytest.raises(ValueError, match="artifact already exists"):
        service.request("/head-capture", body, lambda value: None)
    service.role = "mini"
    with pytest.raises(ValueError, match="native head"):
        service.request("/head-capture", {**body, "nonce": "b" * 32}, lambda value: None)


@pytest.mark.parametrize("prefix", [35, 99])
def test_real_receiver_dispatcher_checks_native_suffix_and_loaded_prefix(tmp_path, monkeypatch, prefix):
    from kvt_vllm.inkling_transfer import atomic_write, digest, save_rank

    service = timing.Service.__new__(timing.Service)
    service.role, service.root, service.maximum = "small", tmp_path, 1024
    identity = dict(world=1, model_revision="pinned-small")
    service.info = dict(identity=identity)
    service.metadata = dict(deployment_sha256="deployment", settings={"max_num_batched_tokens": 1024})
    service.clocks = {}
    service.llm = SimpleNamespace(collective_rpc=lambda *args, **kwargs: [])
    ids, emitted = list(range(100)), []
    rank = save_rank(
        tmp_path, "mapped", dict(rank=0, world=1, prefix_length=prefix, signature=[]), identity, digest(ids[:prefix])
    )
    body = dict(nonce="c" * 32, input_ids=ids, artifact="mapped", prefix_length=prefix, deployment_sha256="deployment")

    def generate(engine, actual, generation, *, transfer):
        assert actual == ids and generation["max_tokens"] == 1
        assert transfer == dict(inkling_action="load", inkling_artifact="mapped", inkling_prefix_length=prefix)
        atomic_write(
            tmp_path / "mapped.loaded.rank0.json",
            dict(
                request_id="internal",
                artifact="mapped",
                identity=identity,
                rank=0,
                prefix_sha256=digest(ids[:prefix]),
                prefix_length=prefix,
                rank_sha256=rank["sha256"],
                prompt_length=100,
                native_prompt_start=prefix,
                native_prompt_stop=100,
                native_tokens_expected=100 - prefix,
                native_tokens_scheduled=100 - prefix,
                native_tokens_observed=100 - prefix,
                prefill_complete=True,
                native_prefill_chunks=[
                    dict(start=prefix, stop=100, scheduled=100 - prefix, observed=100 - prefix, restored_prefix=True)
                ],
            ),
        )
        return SimpleNamespace(
            outputs=[SimpleNamespace(token_ids=[9])],
            kv_transfer_params=dict(
                inkling_loaded="mapped",
                injected_tokens=prefix,
                native_prompt_tokens=100 - prefix,
                internal_request_id="internal",
            ),
        )

    monkeypatch.setattr(timing.pilot, "native_generate", generate)
    service.request("/begin", body, emitted.append)
    terminal = service.request("/generate", body, emitted.append)
    assert terminal["injected_tokens"] == prefix and terminal["native_prompt_tokens"] == 100 - prefix
    assert terminal["original_prompt_tokens"] == 100 and len(terminal["load_receipts"]) == 1
    assert terminal["load_receipts"][0]["native_prefill_chunks"][0]["start"] == prefix
    assert emitted == [dict(event="token", token_ids=[9], nonce="c" * 32)]
