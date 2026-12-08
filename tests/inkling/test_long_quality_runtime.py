from types import SimpleNamespace

import pytest

from kvt_vllm import inkling_long_quality_runtime as r


def test_full_answers_never_retain_callback_as_ttft():
    row = dict(
        client_ttft_ms=900,
        receiver_suffix_to_first_token_ms=800,
        prefill_to_logits_ms=400,
        pure_engine_prefill_ms=300,
        request_through_receipt_ms=950,
        terminal=dict(token_ids=[1, 2]),
    )
    clean = r.answer_record(row)
    assert clean["client_ttft_ms"] is None and clean["answer_end_to_end_ms"] == 950
    assert "receiver_suffix_to_first_token_ms" not in clean and "prefill_to_logits_ms" not in clean
    assert row["client_ttft_ms"] == 900


def test_answer_client_uses_blocking_answer_endpoint_only():
    calls = []

    class Client:
        metadata = {}

        def call(self, endpoint, body):
            calls.append((endpoint, body))
            return dict(token_ids=[4, 5], load_receipts=[])

    job = dict(generation=dict(max_tokens=128))
    result = r.AnswerClient(Client(), job).generate(dict(nonce="x"), lambda tokens: calls.append(tokens))
    assert calls == [("/answer", dict(nonce="x", job=job)), [4, 5]]
    assert result["token_ids"] == [4, 5]


def test_answer_endpoint_preserves_actual_native_ids_and_no_capture(monkeypatch):
    service = object.__new__(r.Service)
    service.metadata = dict(deployment_sha256="deployment")
    service.info = dict(identity=dict(model_revision="pin"))
    service.role, service.maximum, service.clocks, service.llm = "mini", 256, {}, object()
    output = SimpleNamespace(token_ids=[9, 10])
    seen = []

    def generate(llm, ids, generation, **kwargs):
        seen.append((ids, generation, kwargs))
        return SimpleNamespace(outputs=[output], request_id="actual-1")

    monkeypatch.setattr(r.base.pilot, "native_generate", generate)
    monkeypatch.setattr(
        r.base.pilot, "parsed_quality", lambda llm, job, out, revision: dict(actual=job["boundary"]["input_ids"])
    )
    body = dict(
        deployment_sha256="deployment",
        nonce="a" * 32,
        input_ids=[1, 2],
        job=dict(boundary=dict(input_ids=[1, 2]), generation=dict(temperature=0, seed=42, max_tokens=128)),
    )
    result = service.request("/answer", body, lambda event: pytest.fail("full answer cannot emit TTFT"))
    assert result["client_ttft_ms"] is None and result["response"]["actual"] == [1, 2]
    assert seen == [([1, 2], body["job"]["generation"], dict(transfer=None))]
    body["input_ids"] = list(range(129))
    with pytest.raises(ValueError, match="capacity"):
        service.request("/answer", body, None)


def test_proof_rejects_changed_route_or_missing_receiver_rank():
    frozen = dict(
        routes={
            "u": dict(
                route="transfer",
                original_input_ids_sha256="orig",
                bounded_donor_ids_sha256="src",
                forced_receiver_ids_sha256="target",
                forced_native_evidence_spans=[[12, 20]],
            )
        }
    )
    row = dict(
        uid="u",
        arm="routed",
        status="ok",
        original_input_ids_sha256="orig",
        route=dict(route="transfer"),
        capture=dict(source_prompt_tokens=2048),
        selective=dict(donor_input_ids_sha256="src"),
        compact_input_ids_sha256="target",
        memory=dict(native_evidence_spans=[[12, 20]]),
        terminal=dict(load_receipts=[dict(rank=i) for i in range(8)]),
    )
    r.verify_route(row, frozen)
    row["terminal"]["load_receipts"].pop()
    with pytest.raises(ValueError, match="proof"):
        r.verify_route(row, frozen)
    row["route"]["route"] = "native"
    with pytest.raises(ValueError, match="route"):
        r.verify_route(row, frozen)


def test_runtime_bundle_rejects_reference_sidecar_before_model_access():
    with pytest.raises(ValueError, match="exclude references"):
        r.validate_bundle(dict(plan={}, routes={}, index={}, references=[]), 65536)


def test_standalone_native_answers_cannot_capture_or_load(tmp_path, monkeypatch):
    import json

    args = SimpleNamespace(mini_port=1, small_port=2, output=tmp_path / "out", length=65536)
    calls = []

    class Client:
        metadata = dict(
            implementation_sha256="pin",
            role="mini",
            deployment_sha256="actual",
            identity={"model_revision": r.MODEL_PINS["mini"]},
        )

        def __init__(self, port):
            assert port == 1

        def call(self, route, body):
            calls.append((route, body))
            assert "artifact" not in body and route == "/answer"
            return dict(token_ids=[5], response=dict(text="answer"))

    monkeypatch.setattr(r, "implementation", lambda: "pin")
    monkeypatch.setattr(r.base, "Client", Client)
    jobs = [
        dict(
            uid=str(i),
            source_task=t,
            generation=dict(max_tokens=128, temperature=0, seed=42),
            boundary=dict(input_ids=[1, i, 2], input_ids_sha256=r.digest([1, i, 2])),
        )
        for i, t in enumerate(r.TASKS)
    ]
    r.standalone(args, dict(plan=dict(plan_sha256="frozen")), jobs, "mini", identity=lambda: "pin")
    summary = json.loads((args.output / "summary.json").read_text())
    assert len(calls) == summary["complete_answers"] == 3 and summary["complete_timing_controls"] == 0
    for row in summary["records"]:
        answer = json.loads((args.output / row["file"]).read_text())
        assert answer["client_ttft_ms"] is None and answer["full_native_reference_never_used_as_donor"]
