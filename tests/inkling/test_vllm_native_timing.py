import copy
import io
import json

import pytest

from scripts import inkling_vllm_native_timing as timing


def snapshot(count=0, tokens=0, duration=0):
    labels = f'engine="0",model_name="{timing.MODEL}"'
    rows = ['process_start_time_seconds 1234',
            'vllm:cache_config_info{engine="0",enable_prefix_caching="False"} 1']
    for name in ("num_requests_running", "num_requests_waiting"):
        rows.append(f"vllm:{name}{{{labels}}} 0")
    for state, value in (("awake", 1), ("weights_offloaded", 0), ("discard_all", 0)):
        rows.append(f'vllm:engine_sleep_state{{{labels},sleep_state="{state}"}} {value}')
    for reason in ("stop", "length", "abort", "error", "repetition"):
        rows.append(f'vllm:request_success_total{{{labels},finished_reason="{reason}"}} {count if reason == "length" else 0}')
    values = {"request_prefill_time_seconds_count": count, "time_to_first_token_seconds_count": count,
              "request_prompt_tokens_count": count, "request_prompt_tokens_sum": tokens,
              "request_prefill_kv_computed_tokens_count": count, "request_prefill_kv_computed_tokens_sum": tokens,
              "prompt_tokens_total": tokens, "prompt_tokens_cached_total": 0, "prefix_cache_hits_total": 0,
              "num_preemptions_total": 0, "generation_tokens_total": count,
              "request_prefill_time_seconds_sum": duration, "time_to_first_token_seconds_sum": duration + count * 0.01}
    for key, value in values.items():
        rows.append(f"vllm:{key}{{{labels}}} {value}")
    for source in ("local_compute", "local_cache_hit", "external_kv_transfer"):
        rows.append(f'vllm:prompt_tokens_by_source_total{{{labels},source="{source}"}} '
                    f'{tokens if source == "local_compute" else 0}')
    return timing.metrics("\n".join(rows))


def test_isolated_metric_delta_is_separate_from_ttft():
    result = timing.metric_evidence(snapshot(64, 7000, 4), snapshot(65, 8024, 4.5), 1024)
    assert result["verified"] and result["engine_prefill_ms"] == 500
    assert result["server_ttft_ms"] == pytest.approx(510)


@pytest.mark.parametrize("kind", ["extra_request", "cached", "restart", "missing", "other_engine", "busy", "preempt"])
def test_ambiguous_metrics_never_create_a_prefill_measurement(kind):
    before, after = snapshot(64, 7000, 4), snapshot(65, 8024, 4.5)
    if kind == "extra_request":
        after = snapshot(66, 9048, 5)
    elif kind == "restart":
        after["process_start_time_seconds", ()] += 1
    else:
        names = {"cached": "vllm:prompt_tokens_cached_total", "missing": "vllm:request_prefill_time_seconds_count",
                 "other_engine": "vllm:request_prefill_time_seconds_sum", "busy": "vllm:num_requests_running",
                 "preempt": "vllm:num_preemptions_total"}
        key = next(k for k in after if k[0] == names[kind])
        if kind == "missing":
            del after[key]
        elif kind == "other_engine":
            labels = dict(key[1])
            labels["engine"] = "1"
            after[key[0], tuple(sorted(labels.items()))] = after.pop(key)
        else:
            after[key] += 1
    result = timing.metric_evidence(before, after, 1024)
    assert not result["verified"] and result["error"]
    assert result["engine_prefill_ms"] is result["server_ttft_ms"] is None


def test_exact_one_token_stream_and_raw_ids():
    item = {"id": "one", "input_ids": [1, 2, 3], "prompt_sha256": "fixture"}
    frames = [{"choices": [{"text": "", "finish_reason": None}]},
              {"choices": [{"text": "x", "finish_reason": "length"}]},
              {"usage": {"prompt_tokens": 3, "completion_tokens": 1}, "choices": []}]

    def opener(request, timeout):
        body = json.loads(request.data)
        assert body["prompt"] == [1, 2, 3] and body["max_tokens"] == 1
        assert body["ignore_eos"] and body["stream"]
        return io.BytesIO(("".join("data: " + json.dumps(f) + "\n\n" for f in frames) + "data: [DONE]\n\n").encode())

    ticks = iter([0, 0.25, 0.3])
    row = timing.stream_request(item, opener=opener, clock=lambda: next(ticks))
    assert row["status"] == "ok" and row["ttft_ms"] == 250 and row["request_ms"] == 300
    frames[-1]["usage"]["prompt_tokens"] = 4
    assert timing.stream_request(item, opener=opener)["status"] == "error"


def test_schedule_excludes_overnight_and_keeps_24_original_ids():
    rows = []
    for length in (*timing.LENGTHS, 524288, 1048576):
        for i in range(3):
            rows.append({"id": f"{i}-{length}", "input_ids": [1] * length, "context_tokens": length,
                         "tokenizer": timing.MODEL + "@" + timing.REVISION,
                         "prompt": "fixture", "prompt_sha256": timing.sha(b"fixture")})
    selected = timing.select_inputs(rows)
    assert len(selected) == 24
    assert all(len(r["input_ids"]) <= 262144 for r in selected)
    assert selected == timing.select_inputs(list(reversed(rows)))
    diagnostic = timing.diagnostic_inputs(rows)
    assert [len(r["input_ids"]) for r in diagnostic] == [32768, 131072, 262144]
    assert diagnostic == timing.diagnostic_inputs(list(reversed(rows)))
    assert all(r["id"] == next(x["id"] for x in selected if x["context_tokens"] == r["context_tokens"])
               for r in diagnostic)
    invalid = copy.copy(rows)
    invalid.pop(0)
    with pytest.raises(ValueError, match="24 daytime"):
        timing.select_inputs(invalid)


def test_small_profile_preserves_shared_mini_tokenizer_and_strict_quality_ids(tmp_path):
    try:
        timing.configure_profile("small")
        assert timing.TP == 8 and timing.URL.endswith(":18482")
        assert timing.MODEL == "thinkingmachines/Inkling-2-Small"
        assert timing.TOKENIZER.startswith("thinkingmachines/Inkling-2-Mini@")
        assert timing.metric_evidence(snapshot(64, 7000, 4), snapshot(65, 8024, 4.5), 1024)["verified"]
        path = tmp_path / "small-quality.jsonl"
        manifest = {"manifest_sha256": "fixture", "items": [{"uid": str(i)} for i in range(64)]}
        path.with_suffix(".jsonl.manifest.json").write_text(json.dumps(manifest))
        rows = [{"uid": str(i), "status": "ok", "arm": "big", "manifest_sha256": "fixture",
                 "backend": {"model": timing.MODEL, "revision": timing.REVISION}} for i in range(64)]
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        assert timing.quality_evidence(path)["rows"] == 64
        rows[-1]["uid"] = "0"
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        with pytest.raises(ValueError, match="exact quality IDs"):
            timing.quality_evidence(path)
        rows[-1]["uid"] = "63"
        rows[-1]["status"] = "error"
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        with pytest.raises(ValueError, match="incomplete"):
            timing.quality_evidence(path)
    finally:
        timing.configure_profile("mini")


def test_diagnostic_profiles_select_fixed_endpoints_without_overwriting_tokenizer():
    try:
        for tp, port in [(4, 18484), (8, 18485)]:
            timing.configure_profile("mini", tp)
            assert timing.TP == tp and timing.URL.endswith(str(port))
            assert timing.CONTAINER == f"inkling-day1-mini-tp{tp}"
            assert timing.MODEL == "thinkingmachines/Inkling-2-Mini"
            assert "Single-sample" in timing.summarize([])["claim"]
        with pytest.raises(ValueError, match="Mini TP4 or TP8"):
            timing.configure_profile("small", 4)
    finally:
        timing.configure_profile("mini")


def test_overnight_exact_lengths_and_one_output_headroom():
    rows = [{"id": f"realtext-{i}-{length}", "input_ids": [1] * length,
             "context_tokens": length, "tokenizer": timing.TOKENIZER,
             "prompt": "fixture", "prompt_sha256": timing.sha(b"fixture")}
            for length in timing.OVERNIGHT_LENGTHS for i in range(3)]
    selected = timing.select_inputs(rows, window="overnight")
    assert [r["id"] for r in selected] == [f"realtext-{i}-{n}" for n, order in
                                          ((524288, (1, 0, 2)), (1048575, (2, 1, 0))) for i in order]
    assert len(timing.select_inputs(rows, window="overnight", context_tokens=524288)) == 3
    assert timing.select_inputs(rows, window="overnight", context_tokens=1048575) == selected[3:]
    try:
        for profile in ("mini", "small"):
            timing.configure_profile(profile, window="overnight", tp=8, context_tokens=1048575)
            assert timing.MAX_MODEL_LEN == 1048576
            assert timing.ACTIVE_LENGTHS == (1048575,)
            assert timing.CONTAINER == f"inkling-night-{profile}-tp8-1048575"
            assert timing.TOKENIZER.startswith("thinkingmachines/Inkling-2-Mini@")
        with pytest.raises(ValueError, match="daytime diagnostic"):
            timing.configure_profile("mini", 4, window="overnight")
        with pytest.raises(ValueError, match="overnight layout"):
            timing.configure_profile("mini", tp=8)
        with pytest.raises(ValueError, match="unsupported overnight"):
            timing.configure_profile("mini", window="overnight", context_tokens=1048576)
    finally:
        timing.configure_profile("mini")
    rows[-1]["input_ids"].append(1)
    with pytest.raises(ValueError, match="exactly 6 overnight"):
        timing.select_inputs(rows, window="overnight")


def test_overnight_dry_run_has_no_external_access_and_reserves_diagnostics(tmp_path, monkeypatch):
    import argparse

    monkeypatch.setattr(timing, "OVERNIGHT_LENGTHS", (5, 9))
    rows = [{"id": f"{i}-{n}", "input_ids": [1] * n, "context_tokens": n,
             "tokenizer": timing.TOKENIZER, "prompt": "fixture", "prompt_sha256": timing.sha(b"fixture")}
            for n in (5, 9) for i in range(3)]
    items = tmp_path / "inputs.jsonl"
    items.write_text("".join(json.dumps(row) + "\n" for row in rows))
    monkeypatch.setattr(timing, "quality_evidence", lambda path: {"rows": 64})

    def forbidden(*args, **kwargs):
        raise AssertionError("dry run accessed external runtime")

    for name in ("deployment", "fetch", "stream_request", "command"):
        monkeypatch.setattr(timing, name, forbidden)
    args = argparse.Namespace(profile="mini", window="overnight", tp=8, context_tokens=None,
                              items=items, quality_output=tmp_path / "quality", output=tmp_path / "dry",
                              dry_run=True, prior_requests=94)
    try:
        result = timing.run(args)
        assert result["inference_requests"] == 0 and result["planned_requests"] == 6
        assert result["total_reserved_requests"] == 100 and not result["capacity_verified"]
        assert list(args.output.iterdir()) == [args.output / "dry-run.json"]
        args.output = tmp_path / "invalid"
        for prior in (88, 93, 95):
            args.prior_requests = prior
            with pytest.raises(ValueError, match="exceed100"):
                timing.run(args)
        assert not args.output.exists()
    finally:
        timing.configure_profile("mini")


def test_standalone_panel_can_clock_an_invisible_first_token_by_id():
    item = dict(id="x", input_ids=[1, 2], prompt_sha256="test")
    def opener(request, timeout):
        assert json.loads(request.data)["return_token_ids"]
        return io.BytesIO(b'data: {"choices":[{"text":"","token_ids":[0],"finish_reason":"length"}]}\n\ndata: {"usage":{"prompt_tokens":2,"completion_tokens":1},"choices":[]}\n\ndata: [DONE]\n\n')
    t=iter([0,.1,.2])
    record=timing.stream_request(item,return_token_ids=True,opener=opener,clock=lambda:next(t))
    assert record["status"]=="ok" and record["ttft_ms"]==100
