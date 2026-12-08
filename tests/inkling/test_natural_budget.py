import copy
import io
import json
from types import SimpleNamespace

import pytest

from scripts import inkling_natural_budget as budget
from scripts import inkling_natural_stock_answers as stock
from scripts.inkling_natural_quality_score import SMALL_REVISION, score_answer


def source_rows():
    return [
        dict(uid=str(i), answers={a: dict(finish="stop", raw_output_ids=[1], score=0) for a in budget.ARMS})
        for i in range(6)
    ]


def test_selection_uses_cap_not_correctness_and_reuses_wrong_stops():
    rows = source_rows()
    rows[0]["answers"]["mini"].update(finish="length", raw_output_ids=list(range(128)), score=1)
    requests, reused = budget.select_requests(rows)
    assert requests == [dict(uid="0", arm="mini")]
    assert len(reused) == 23
    for row in rows:
        for answer in row["answers"].values():
            answer["score"] = 1 - answer["score"]
    assert budget.select_requests(rows) == (requests, reused)
    rows[0]["answers"]["mini"]["raw_output_ids"].pop()
    with pytest.raises(ValueError, match="128"):
        budget.select_requests(rows)


def test_prefix_comparison_keeps_early_divergence_and_shorter_outputs():
    assert budget.prefix_check([1, 2], [1, 2, 3])["matches_original_prefix"]
    assert budget.prefix_check([1, 2], [1, 3])["first_divergent_position"] == 1
    assert budget.prefix_check([1, 2], [1])["first_divergent_position"] == 1


def test_subset_plan_changes_only_budget_and_preserves_unicode():
    from kvt_vllm.inkling_pilot import check_plan, freeze_plan

    job = dict(uid="u", messages=["café"], generation=dict(max_tokens=128, temperature=0, seed=42))
    original = dict(plan=freeze_plan(dict(items=[job])), routes={})
    result = budget.native_inputs(original, [job])
    check_plan(result["plan"])
    assert result["plan"]["items"] == [dict(job, generation=dict(max_tokens=2048, temperature=0, seed=42))]
    assert original["plan"]["items"][0]["generation"]["max_tokens"] == 128


def test_summary_exposes_denominators_and_prefix_divergence():
    rows = []
    for _row in source_rows():
        arms = {a: dict(score=0, finish="length") for a in budget.ARMS}
        rows.append(
            dict(
                cap128=copy.deepcopy(arms),
                cap2048=copy.deepcopy(arms),
                provenance={a: dict(reused=True) for a in budget.ARMS},
            )
        )
    rows[0]["cap2048"]["small"]["score"] = 1
    rows[0]["provenance"]["mini"] = dict(reused=False, prefix=dict(matches_original_prefix=False))
    result = budget.summarize(rows)
    assert result["views"]["cap128"]["native_full_credit_retained"] is None
    assert result["views"]["cap2048"]["native_full_credit"] == 1
    assert result["views"]["cap2048"]["lost_native_full_credit"] == 1
    assert result["prefix_divergence_by_arm"]["mini"] == 1
    assert result["new_answer_requests"] == 1 and not result["prospective_release_authority"]


def test_2048_stock_request_profiles_actual_tokens_without_timing_query(tmp_path):
    ids = [1, 2]
    job = dict(
        uid="u",
        boundary=dict(input_ids=ids, input_ids_sha256=budget.digest(ids)),
        generation=dict(max_tokens=2048, seed=42, temperature=0),
    )
    calls = []
    tokens = list(range(256))
    frame = dict(
        choices=[dict(token_ids=tokens, finish_reason="stop")], usage=dict(prompt_tokens=2, completion_tokens=256)
    )
    payload = "data: " + json.dumps(frame) + "\n\ndata: [DONE]\n"

    def opener(request, timeout):
        calls.append(json.loads(request.data))
        return io.BytesIO(payload.encode())

    stock.collect(tmp_path, [job], {}, opener=opener, answer_budget=2048, maximum_answer_seconds=600)
    raw = json.loads(next((tmp_path / "answers").glob("*.raw.json")).read_text())
    assert len(calls) == 1 and calls[0]["max_tokens"] == 2048 and calls[0]["prompt"] == ids
    assert raw["stream_profile"]["observed_token_ids"] == tokens
    assert set(raw["stream_profile"]["token_milestones_ms"]) == {"128", "256"}
    assert raw["client_ttft_ms"] is None


def test_2048_official_scoring_requires_explicit_cap():
    ids, tokens = [1], list(range(129))
    job = dict(uid="u", generation=dict(max_tokens=2048, temperature=0, seed=42))
    ref = dict(
        gold="B",
        scorer="letter",
        spec=dict(budget_first=2048, prompt=dict(boxed_fallback=True, answer_pattern=r"Answer:\s*([A-J])\b")),
    )
    response = dict(
        text="Answer: B",
        raw_output_text="Answer: B",
        raw_output_ids=tokens,
        gen_tokens=len(tokens),
        input_ids_sha256=budget.digest(ids),
        finish="stop",
    )
    raw = dict(
        uid="u",
        status="ok",
        client_ttft_ms=None,
        terminal=dict(
            response=response,
            token_ids=tokens,
            actual_input_ids=ids,
            actual_input_ids_sha256=budget.digest(ids),
            identity=dict(model_revision=SMALL_REVISION),
            client_ttft_ms=None,
        ),
    )
    with pytest.raises(ValueError):
        score_answer(raw, job, ref, "small", ids, SMALL_REVISION)
    assert score_answer(raw, job, ref, "small", ids, SMALL_REVISION, generation_cap=2048)["score"] == 1
    response["finish"] = "length"
    assert score_answer(raw, job, ref, "small", ids, SMALL_REVISION, generation_cap=2048)["score"] == 0


def test_native_runtime_rejects_changed_prompt_before_call(tmp_path, monkeypatch):
    from kvt_vllm import inkling_natural_budget_native as runtime
    from kvt_vllm.inkling_pilot import freeze_plan

    job = dict(uid="u", boundary=dict(input_ids=[1]), generation=dict(max_tokens=128, temperature=0, seed=42))
    original = dict(plan=freeze_plan(dict(items=[job])))
    result = budget.native_inputs(original, [job])
    result["plan"]["items"][0]["boundary"] = dict(input_ids=[2])
    result["plan"] = freeze_plan({k: v for k, v in result["plan"].items() if k != "plan_sha256"})
    path = tmp_path / "inputs.json"
    path.write_text(json.dumps(result))
    monkeypatch.setattr(runtime, "validate_bundle", lambda b, l: ([job], {}))
    monkeypatch.setenv("INKLING_LONG_PHASE", "native-mini")
    monkeypatch.setattr(runtime.long, "standalone", lambda *a, **k: pytest.fail("must reject before call"))
    with pytest.raises(ValueError, match="more than completion"):
        runtime.measure(SimpleNamespace(inputs=path, length=65536))


def test_candidate_runtime_has_no_timing_or_duplicate_requests(tmp_path, monkeypatch):
    from kvt_vllm import inkling_natural_budget_runtime as runtime

    monkeypatch.setattr(runtime, "jobs_with_budget", lambda *a: ([dict(uid="u")], {}))
    monkeypatch.setattr(runtime.linked, "measure", lambda *a, **k: pytest.fail("must reject before call"))
    for requests in ([dict(uid="u", arm="timing")], [dict(uid="u", arm="mapped")] * 2):
        path = tmp_path / "inputs.json"
        path.write_text(json.dumps(dict(budget=2048, natural={}, requests=requests)))
        with pytest.raises(ValueError, match="subset"):
            runtime.measure(SimpleNamespace(inputs=path, length=65536))


def test_budget_service_accepts_only_explicit_2048_and_counts_capacity(monkeypatch):
    from kvt_vllm import inkling_long_quality_runtime as original
    from kvt_vllm.inkling_natural_budget_native import Service

    service = object.__new__(Service)
    service.metadata = dict(deployment_sha256="d")
    service.info = dict(identity=dict(model_revision="pin"))
    service.role, service.maximum, service.clocks, service.llm = "mini", 2050, {}, object()
    seen = []

    def generate(llm, ids, generation, **kwargs):
        seen.append((ids, generation))
        return SimpleNamespace(outputs=[SimpleNamespace(token_ids=[9] * 129)], request_id="actual")

    monkeypatch.setattr(original.base.pilot, "native_generate", generate)
    monkeypatch.setattr(original.base.pilot, "parsed_quality", lambda *a: {})
    body = dict(
        deployment_sha256="d",
        nonce="a" * 32,
        input_ids=[1, 2],
        job=dict(boundary=dict(input_ids=[1, 2]), generation=dict(max_tokens=2048, temperature=0, seed=42)),
    )
    assert len(service.request("/answer", body, None)["token_ids"]) == 129
    assert len(seen) == 1
    body["job"]["generation"]["max_tokens"] = 128
    with pytest.raises(ValueError, match="generation"):
        service.request("/answer", body, None)
    body["job"]["generation"]["max_tokens"] = 2048
    body["input_ids"].append(3)
    with pytest.raises(ValueError, match="capacity"):
        service.request("/answer", body, None)
    assert len(seen) == 1


def test_stock_time_bound_preserves_actual_partial_stream_and_no_retry(tmp_path):
    job = dict(
        uid="u",
        boundary=dict(input_ids=[1], input_ids_sha256=budget.digest([1])),
        generation=dict(max_tokens=2048, seed=42, temperature=0),
    )
    frame = dict(choices=[dict(token_ids=[8] * 128, finish_reason=None)])
    payload = "data: " + json.dumps(frame) + "\n\ndata: [DONE]\n"
    ticks = iter([0, 1, 2, 3, 601, 602])
    calls = []

    def opener(request, timeout):
        calls.append(timeout)
        return io.BytesIO(payload.encode())

    with pytest.raises(ValueError):
        stock.collect(
            tmp_path,
            [job],
            {},
            opener=opener,
            clock=lambda: next(ticks),
            answer_budget=2048,
            maximum_answer_seconds=600,
        )
    raw = json.loads(next((tmp_path / "answers").glob("*.raw.json")).read_text())
    assert calls == [600] and raw["status"] == "error"
    assert raw["stream_profile"]["observed_token_ids"] == [8] * 128
    assert raw["answer_end_to_end_ms"] == 602000


def test_pre_forward_intent_resume_is_exact_and_immutable(tmp_path):
    p = tmp_path / "intent.json"
    budget.save_frozen(p, {"requests": [1]})
    prior = p.read_bytes()
    budget.save_frozen(p, {"requests": [1]})
    assert p.read_bytes() == prior
    with pytest.raises(ValueError, match="differs"):
        budget.save_frozen(p, {"requests": [2]})
    assert p.read_bytes() == prior


def test_budget_recovery_refuses_any_prior_model_intent(tmp_path):
    from scripts.inkling_natural_queue_recovery import verify_boundary

    for name in ["request-freeze.json", "release-intent.json"]:
        (tmp_path / name).write_text("{}")
    verify_boundary(tmp_path, "budget")
    d = tmp_path / "standalone/65536/mini"
    d.mkdir(parents=True)
    (d / "intent.json").write_text("{}")
    with pytest.raises(ValueError, match="first model"):
        verify_boundary(tmp_path, "budget")


def test_large_recovery_preserves_completed_windows_only(tmp_path):
    from scripts.inkling_natural_queue_recovery import verify_boundary

    for w in [65536, 131072]:
        p = tmp_path / "profiles" / str(w)
        p.mkdir(parents=True)
        (p / "outcome.json").write_text('{"status":"complete"}')
    verify_boundary(tmp_path, "large")
    p = tmp_path / "profiles/262144"
    p.mkdir()
    (p / "intent.json").write_text("{}")
    with pytest.raises(ValueError, match="already attempted"):
        verify_boundary(tmp_path, "large")
