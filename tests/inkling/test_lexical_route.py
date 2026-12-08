import pytest

from scripts.inkling_lexical_route import route


def test_concentration_uses_partial_cell_mass_and_rejects_uniform_evidence():
    cells = [dict(range=[0, 512], score=3), dict(range=[512, 1024], score=1)]
    assert route(cells, [[0, 512]], 0, 1024)["route"] == "transfer"
    partial = route(cells, [[256, 768]], 0, 1024)
    assert partial["route"] == "native" and partial["lexical_score_mass"] == pytest.approx(0.5)
    assert route([dict(range=[0, 1024], score=0)], [[0, 512]], 0, 1024)["route"] == "native"
    assert route([], [], 12, 100)["reason"] == "short"


def test_native_route_clock_includes_dispatch_and_performs_no_donor_work():
    from kvt_vllm.inkling_lexical_panel_timing import run_request, summarize

    times = iter([1.0, 1.1, 1.3, 1.7])

    class Small:
        def call(self, path, body):
            assert path == "/begin" and len(body["nonce"]) == 32
            self.nonce = body["nonce"]

    def measure(job, arm, mini, small, mapper, tokenizer, directory, *, clock, prepare_job, begun_nonce):
        assert begun_nonce == small.nonce
        assert arm == "native-small"
        start = clock()
        return dict(status="ok", client_ttft_ms=(clock() - start) * 1000)

    j = dict(boundary={"native_head_tokens": 12, "input_ids": [1] * 64}, prefix_length=50)
    result = run_request(j, "routed", None, Small(), None, None, None, clock=lambda: next(times), measure=measure)
    assert result["client_ttft_ms"] == pytest.approx(700)
    assert result["lexical_routing_ms"] == pytest.approx(200)
    assert result["actual_donor_tokens"] == 0
    summary = summarize(
        [
            dict(native_ms=900, routed_ms=700, tokens=64, route="native"),
            dict(native_ms=2200, routed_ms=900, tokens=30000, route="transfer"),
        ]
    )
    assert summary["overall"]["ratio_of_total_elapsed"] == pytest.approx(3100 / 1600)
    assert summary["by_length"]["32768"]["n"] == 1


def test_parallel_runtime_keeps_bounded_qkv_proof_and_packed_target_connector():
    from kvt_vllm.inkling_lexical_parallel_timing import Service

    service = Service.__new__(Service)
    for role in ("mini", "small"):
        settings = {"kv_transfer_config": {}}
        service.configure_settings(settings, role)
        assert settings["max_num_batched_tokens"] == (2048 if role == "mini" else 8192)
        if role == "mini":
            assert settings["worker_extension_cls"].endswith(".BoundedSelectiveWorker")
            assert settings["kv_transfer_config"]["kv_connector"] == "BoundedSourceConnector"
        else:
            assert settings["kv_transfer_config"]["kv_connector"] == "PackedHeadConnector"
