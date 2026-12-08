import json

import pytest

from scripts import inkling_stock_warm64 as warm
from scripts import inkling_vllm_native_timing as native
from scripts.inkling_quality import digest


def test_synthetic_warmup_and_balanced_freeze(monkeypatch):
    jobs = [
        dict(
            uid=str(i),
            declared_window=65536,
            boundary=dict(input_ids=[900000 + i, 2, 3], input_ids_sha256=digest([900000 + i, 2, 3])),
        )
        for i in range(3)
    ]
    plan = dict(items=jobs)
    plan["plan_sha256"] = digest(plan)
    monkeypatch.setattr(warm, "PLAN", plan["plan_sha256"])
    frozen = warm.freeze(dict(plan=plan), {})
    assert frozen["warmup"]["input_ids_sha256"] == "dea1d0459864eefbab9c90f4f4b830dc5d2a2bad4427a8e5df2eb51e0f44d215"
    assert frozen["warmup"]["token_count"] == 65000
    assert frozen["orders"] == [[0, 1, 2], [1, 2, 0], [2, 0, 1]]
    assert frozen["benchmark_timing_requests"] == 9 and frozen["synthetic_warmup_requests"] == 1
    assert not frozen["prefix_caching"] and not frozen["confirmation_release_authority"]


def test_explicit_native_request_id_is_transmitted_and_bound():
    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def __iter__(self):
            for frame in frames:
                yield ("data: " + json.dumps(frame) + "\n").encode()
            yield b"data: [DONE]\n"

    frames = [
        dict(
            id="cmpl-unique",
            choices=[dict(token_ids=[7], finish_reason="length")],
            usage=dict(prompt_tokens=3, completion_tokens=1),
        )
    ]

    def opener(request, **kwargs):
        assert json.loads(request.data)["request_id"] == "unique"
        return Response()

    item = dict(id="case", input_ids=[1, 2, 3], prompt_sha256="x")
    result = native.stream_request(item, opener=opener, return_token_ids=True, request_id="unique")
    assert result["status"] == "ok" and result["client_request_id"] == "unique"
    frames[0]["id"] = "cmpl-foreign"
    assert native.stream_request(item, opener=opener, return_token_ids=True, request_id="unique")["status"] == "error"


def test_repetitions_report_warmup_separately_and_require_unique_ids():
    records = [
        dict(uid=str(j), cycle=i, client_request_id=f"{i}-{j}", ttft_ms=100 + i, metrics=dict(engine_prefill_ms=80))
        for i, order in enumerate(warm.ORDERS)
        for j in order
    ]
    warmup = dict(ttft_ms=9000, request_ms=9100, metrics=dict(engine_prefill_ms=8900))
    result = warm.summary(records, warmup, 123, "pin")
    assert result["n"] == 9 and result["total_warmed_client_ttft_ms"] == 909
    assert result["synthetic_warmup_request_ms"] == 9100 and result["startup_seconds"] == 123
    records[1]["client_request_id"] = records[0]["client_request_id"]
    with pytest.raises(ValueError, match="repeated"):
        warm.summary(records, warmup, 123, "pin")
