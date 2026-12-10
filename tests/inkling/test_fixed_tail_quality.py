from types import SimpleNamespace

import pytest

from kvt_vllm import inkling_fixed_tail_quality as quality
from kvt_vllm.inkling_transfer import digest


def fixture():
    ids = list(range(20))
    job = dict(
        boundary=dict(input_ids=ids, input_ids_sha256=digest(ids)),
        prefix_length=15,
        generation=dict(temperature=0, seed=42, max_tokens=2048),
        messages=[],
    )
    service = SimpleNamespace(
        role="small",
        metadata={"deployment_sha256": "deploy"},
        maximum=4096,
        info={"identity": {"model_revision": "revision"}},
        root="store",
        llm=object(),
    )
    return service, dict(deployment_sha256="deploy", job=job, max_tokens=64)


def test_short_and_full_generations_preserve_ids_and_budget(monkeypatch):
    service, body = fixture()
    calls = []

    def generate(llm, ids, generation, transfer):
        calls.append((ids, generation, transfer))
        return SimpleNamespace(outputs=[SimpleNamespace(token_ids=[1, 2, 3])])

    monkeypatch.setattr(quality.pilot, "native_generate", generate)
    monkeypatch.setattr(quality.pilot, "parsed_quality", lambda *_: dict(raw_output_ids=[1, 2, 3]))
    for budget, expected in [(64, 64), (0, 2048)]:
        result = quality.quality_request(service, {**body, "max_tokens": budget})
        assert calls[-1] == (list(range(20)), dict(temperature=0, seed=42, max_tokens=expected), None)
        assert result["injected_tokens"] == 0
        assert result["input_ids_sha256"] == digest(list(range(20)))
    assert body["job"]["generation"]["max_tokens"] == 2048


def test_mapped_route_requires_current_load_audit(monkeypatch):
    service, body = fixture()
    ranks = [dict(rank=i) for i in range(8)]
    service.verify_target = lambda *_: ranks
    result = SimpleNamespace(outputs=[object()])
    calls = []
    monkeypatch.setattr(quality.pilot, "native_generate", lambda *_, **kw: calls.append(kw) or result)
    monkeypatch.setattr(quality.pilot, "loaded_request_id", lambda *_: "current")
    monkeypatch.setattr(quality.pilot, "parsed_quality", lambda *_: {})

    def verify(root, artifact, got, job, request_id, start):
        assert root == "store" and artifact == "artifact" and got == ranks
        assert job["prefix_length"] == 15 and request_id == "current" and start > 0
        return ranks

    monkeypatch.setattr(quality.pilot, "verify_loaded", verify)
    output = quality.quality_request(service, {**body, "artifact": "artifact", "prefix_length": 15})
    assert output["load_receipts"] == ranks
    assert calls[0]["transfer"]["inkling_prefix_length"] == 15
    assert output["native_prompt_tokens"] == 5


@pytest.mark.parametrize("change", [{"deployment_sha256": "other"}, {"max_tokens": 4096}, {"prefix_length": 15}])
def test_invalid_requests_fail_before_generation(change):
    service, body = fixture()
    with pytest.raises(ValueError):
        quality.quality_request(service, {**body, **change})


def test_protocol_token_agreement_does_not_count_as_continuation_agreement():
    result = quality.compare_ids([200001, 2, 3], [200001, 7, 8])
    assert result["first_token_equal"]
    assert result["shared_prefix_tokens"] == 1
    assert not result["first32_equal"]
    assert not result["complete_sequence_equal"]


def test_native_mini_resets_full_depth_and_prohibits_injection(monkeypatch):
    service, body = fixture()
    service.role = "mini"
    service.scope = "trained-depth-full-state-cuda-ipc-v1"
    service.info["identity"]["world"] = 2
    calls = []
    traces = [[dict(tokens=20, visits=48)] for _ in range(2)]

    def rpc(method, **kwargs):
        calls.append((method, kwargs))
        return traces if method == "inkling_depth_steps" else None

    service.llm = SimpleNamespace(collective_rpc=rpc)
    monkeypatch.setattr(quality.pilot, "native_generate", lambda *_args, **_kw: SimpleNamespace(outputs=[object()]))
    monkeypatch.setattr(quality.pilot, "parsed_quality", lambda *_args: {})
    result = quality.quality_request(service, dict(body, native_mini=True))
    assert calls[0] == ("inkling_depth_mode", dict(args=(48,)))
    assert result["native_donor_step_trace"] == traces
    with pytest.raises(ValueError, match="cannot load"):
        quality.quality_request(service, dict(body, native_mini=True, artifact="bad", prefix_length=15))
