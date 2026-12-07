"""Offline protocol and paired-statistic tests; no GPU/network inference."""

import io
import json

import pytest

from scripts.inkling_latency import ARMS, preflight, sample, summarize, validate


def config():
    value = {"tokenizer": "test@commit", "arms": {
        a: {"url": "http://localhost/completions", "model": a, "revision": "large",
            "mapped": a == "mini_to_small"} for a in ARMS}}
    value["arms"]["mini_native"]["revision"] = "mini"
    value["arms"]["mini_to_small"].update(capabilities_url="http://localhost/capabilities",
                                         mapper_digest="sha256:example", source_revision="mini")
    return value


def item():
    return {"id": "one", "input_ids": [1, 2, 3], "tokenizer": "test@commit"}


def response(metrics=None, reasoning=False, transfer=None):
    events = [{"choices": [{"delta": {"role": "assistant"}}]},
              {"choices": [{"delta": {"reasoning_content" if reasoning else "content": "A"}}]},
              {"choices": [{"finish_reason": "length"}], "usage": {"prompt_tokens": 3},
               "kvt_metrics": metrics or {"cache_hit_tokens": 0, "weights_resident": True},
               "transfer": transfer or {}}]
    return io.BytesIO(("".join("data: " + json.dumps(e) + "\n\n" for e in events)
                       + "data: [DONE]\n\n").encode())


def run(metrics=None, arm="small_native", reasoning=False, transfer=None):
    ticks = iter([0, 0.2, 0.5, 0.6])
    return sample(arm, config()["arms"][arm], item(), 1,
                  opener=lambda *a, **kw: response(metrics, reasoning, transfer), clock=lambda: next(ticks))


@pytest.mark.parametrize("reasoning", [False, True])
def test_first_real_emission_not_role_event(reasoning):
    row = run(reasoning=reasoning)
    assert row["status"] == "ok"
    assert row["ttft_ms"] == 200
    assert row["prefill_ms"] is None
    assert row["request_ms"] == 500


def test_exact_ids_sent_with_fixed_generation():
    def opener(request, **kwargs):
        body = json.loads(request.data)
        assert body["prompt"] == [1, 2, 3]
        assert body["max_tokens"] == body["n"] == 1
        assert body["temperature"] == 0
        return response()
    assert sample("small_native", config()["arms"]["small_native"], item(), 1, opener=opener)["status"] == "ok"


def test_prefill_measurement_required_for_full_pilot():
    row = sample("small_native", config()["arms"]["small_native"], item(), 1,
                 opener=lambda *a, **kw: response(), require_prefill=True)
    assert row["status"] == "error"
    assert row["prefill_ms"] is None and row["ttft_ms"] is not None
    assert "measured prefill_ms" in row["error"]


def test_mapped_rejects_native_success():
    row = run(arm="mini_to_small")
    assert row["status"] == "error"
    assert "mapped-cache evidence" in row["error"]
    assert row["ttft_ms"] == 200


def test_mapping_proof_and_server_prefill():
    row = run({"cache_hit_tokens": 0, "weights_resident": True,
               "prefill_ms": 120, "mapping_ms": 1}, arm="mini_to_small",
              transfer={"mapper_digest": "sha256:example", "source_revision": "mini",
                        "target_revision": "large", "mapped_context_tokens": 2,
                        "target_native_context_tokens": 0, "native_head_tokens": 0, "native_suffix_tokens": 1})
    assert row["status"] == "ok"
    assert row["prefill_ms"] == 120
    assert row["mapping_ms"] == 1
    assert row["source_prefill_ms"] is None


def test_mapped_request_splits_native_final_token():
    def opener(request, **kwargs):
        body = json.loads(request.data)
        assert "prompt" not in body
        assert body["head_input_ids"] == []
        assert body["context_input_ids"] == [1, 2]
        assert body["suffix_input_ids"] == [3]
        return response(transfer={"mapper_digest": "sha256:example", "source_revision": "mini",
                                  "target_revision": "large", "mapped_context_tokens": 2,
                                  "target_native_context_tokens": 0,
                                  "native_head_tokens": 0, "native_suffix_tokens": 1})
    assert sample("mini_to_small", config()["arms"]["mini_to_small"], item(), 1, opener=opener)["status"] == "ok"


def test_mapping_only_a_fraction_is_not_valid_transfer():
    row = run(arm="mini_to_small", transfer={"mapper_digest": "sha256:example", "source_revision": "mini",
                "target_revision": "large", "mapped_context_tokens": 1, "target_native_context_tokens": 0,
                "native_head_tokens": 0, "native_suffix_tokens": 1})
    assert row["status"] == "error"


@pytest.mark.parametrize("metrics", [
    {"cache_hit_tokens": 1, "weights_resident": True},
    {"cache_hit_tokens": False, "weights_resident": True},
    {"cache_hit_tokens": 0},
    {"cache_hit_tokens": 0, "weights_resident": True, "prefill_ms": -1},
])
def test_rejects_invalid_evidence(metrics):
    assert run(metrics)["status"] == "error"


def test_truncated_stream_is_error():
    row = sample("small_native", config()["arms"]["small_native"], item(), 1,
                 opener=lambda *a, **kw: io.BytesIO(b'data: {"choices":[{"text":"x"}]}\n\n'))
    assert row["status"] == "error"
    assert "finish event" in row["error"]


def test_transport_error_preserved():
    def fail(*args, **kwargs):
        raise TimeoutError("sensitive URL")
    row = sample("small_native", config()["arms"]["small_native"], item(), 1, opener=fail)
    assert row["status"] == "error"
    assert row["error"] == "TimeoutError"
    assert row["ttft_ms"] is None


def test_only_complete_paired_trials_contribute():
    rows = []
    for repetition in range(2):
        for arm in ARMS:
            row = run()
            row.update(arm=arm, repetition=repetition, warmup=False,
                       ttft_ms=100 if arm == "mini_to_small" else 400)
            if repetition == 1 and arm == "mini_to_small":
                row["status"] = "error"
            rows.append(row)
    warm = dict(rows[0], warmup=True, ttft_ms=99999)
    result = summarize(rows + [warm])["lengths"][0]
    assert result["complete_pairs"] == 1
    assert result["attempted_pairs"] == 2
    assert result["ttft_ms_paired_speedup_median"] == 4
    assert result["prefill_ms_paired_speedup_median"] is None
    assert result["arms"]["small_native"]["ttft_ms_median"] == 400


def test_validation_caps_pilot_and_forbids_overrides():
    validate(config(), [item()], 100, 0)
    with pytest.raises(ValueError, match="1..100"):
        validate(config(), [item()], 101, 1)
    c = config()
    c["arms"]["mini_native"]["body"] = {"prompt": "different"}
    with pytest.raises(ValueError, match="override"):
        validate(c, [item()], 1, 1)


def test_requires_tokenizer_provenance_and_mapped_opt_in():
    i = item()
    i["tokenizer"] = "another"
    with pytest.raises(ValueError, match="shared tokenizer"):
        validate(config(), [i], 1, 1)
    c = config()
    c["arms"]["mini_to_small"]["mapped"] = False
    with pytest.raises(ValueError, match="mapped=true"):
        validate(c, [item()], 1, 1)


def test_preflight_refuses_ordinary_chat_server():
    with pytest.raises(ValueError, match="KV injection"):
        preflight(config()["arms"]["mini_to_small"], 1,
                  opener=lambda *a, **kw: io.BytesIO(b'{"status":"ok"}'))
    capability = {"protocol": "inkling-kv-transfer-v1", "kv_injection": True, "input_ids": True, "stream": True}
    assert preflight(config()["arms"]["mini_to_small"], 1,
                     opener=lambda *a, **kw: io.BytesIO(json.dumps(capability).encode())) == capability


def test_mapped_revisions_must_match_baselines():
    c = config()
    c["arms"]["mini_to_small"]["revision"] = "different"
    with pytest.raises(ValueError, match="native baselines"):
        validate(c, [item()], 1, 1)
