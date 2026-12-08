import copy

import pytest

from scripts.inkling_confirmation_run import IMAGE
from scripts.inkling_natural_quality_score import SMALL_REVISION, score_answer, summarize
from scripts.inkling_quality import digest


def example():
    ids = [1, 2, 3]
    job = dict(uid="case", generation=dict(temperature=0, seed=42, max_tokens=128))
    ref = dict(
        gold="B",
        scorer="letter",
        spec=dict(budget_first=2048, prompt=dict(boxed_fallback=True, answer_pattern=r"Answer:\s*([A-J])\b")),
    )
    response = dict(
        text="Answer: B",
        raw_output_text="Answer: B",
        raw_output_ids=[7],
        gen_tokens=1,
        input_ids_sha256=digest(ids),
        finish="stop",
    )
    record = dict(
        uid="case",
        status="ok",
        client_ttft_ms=None,
        terminal=dict(
            client_ttft_ms=None,
            identity=dict(model_revision=SMALL_REVISION),
            actual_input_ids=ids,
            actual_input_ids_sha256=digest(ids),
            token_ids=[7],
            response=response,
        ),
    )
    return record, job, ref, ids


def test_official_letter_and_caps_use_final_only():
    record, job, ref, ids = example()
    assert score_answer(record, job, ref, "small", ids, SMALL_REVISION)["score"] == 1
    record["terminal"]["response"]["finish"] = "length"
    assert score_answer(record, job, ref, "small", ids, SMALL_REVISION)["outcome"] == "out_of_budget"
    record["terminal"]["response"].update(finish="stop", text="No final choice", reasoning="Answer: B")
    assert score_answer(record, job, ref, "small", ids, SMALL_REVISION)["score"] == 0
    record["terminal"]["response"]["text"] = r"\boxed{B}"
    assert score_answer(record, job, ref, "small", ids, SMALL_REVISION)["score"] == 1
    record["terminal"]["response"]["looped"] = True
    assert score_answer(record, job, ref, "small", ids, SMALL_REVISION)["outcome"] == "looped"


def stock_example():
    record, job, ref, ids = example()
    deployment = dict(
        revision=SMALL_REVISION,
        image=IMAGE,
        download_metadata={"config": SMALL_REVISION},
        command=["vllm", "--no-enable-prefix-caching", "--tensor-parallel-size", "8", "--max-num-seqs", "1"],
    )
    record.update(
        revision=SMALL_REVISION,
        deployment_sha256=digest(deployment),
        generation=job["generation"],
        actual_input_ids=ids,
        input_ids_sha256=digest(ids),
        original_input_ids_sha256=digest(ids),
        frames=[dict(choices=[dict(token_ids=[7], finish_reason="stop")])],
        token_ids=[7],
        finish_reason="stop",
        usage=dict(prompt_tokens=3, completion_tokens=1),
        cpu_only_parsing=True,
        official_parser="installed pinned vLLM Inkling ReasoningParserManager",
    )
    return record, job, ref, ids, deployment


def test_stock_compiled_answer_requires_actual_stream_and_deployment():
    args = stock_example()
    record, job, ref, ids, deployment = args
    assert score_answer(record, job, ref, "small", ids, SMALL_REVISION, deployment)["score"] == 1
    for change in ["stream", "eager", "revision", "usage", "ids", "generation"]:
        r, j, f, i, d = copy.deepcopy(args)
        if change == "stream":
            r["frames"][0]["choices"][0]["token_ids"] = [8]
        elif change == "eager":
            d["command"].append("--enforce-eager")
            r["deployment_sha256"] = digest(d)
        elif change == "revision":
            r["revision"] = "foreign"
        elif change == "usage":
            r["usage"]["prompt_tokens"] = 2
        elif change == "ids":
            r["actual_input_ids"] = [9]
        else:
            r["generation"] = dict(max_tokens=2048)
        with pytest.raises(ValueError):
            score_answer(r, j, f, "small", i, SMALL_REVISION, d)


def test_no_eligible_windows_is_not_zero_accuracy():
    result = summarize([], [dict(uid=str(i), reason="RULER window did not qualify") for i in range(6)])
    assert result["evaluated_n"] == 0 and result["frozen_n"] == 6
    assert all(v["mean_score"]["small"] is None for v in result["by_length"].values())
    assert result["service_transfer_n"] == 0 and not result["confirmation_release_authority"]


def test_partial_window_cannot_publish():
    with pytest.raises(ValueError, match="partial"):
        summarize([dict(declared_window=65536)], [])


def test_frozen_unicode_plan_and_skipped_windows(monkeypatch):
    import hashlib
    import json

    from scripts import inkling_natural_quality_score as score

    jobs = [
        dict(
            uid=str(i),
            declared_window=w,
            messages=["café"],
            boundary=dict(input_ids=[i], input_ids_sha256=digest([i])),
            generation=dict(temperature=0, seed=42, max_tokens=128),
        )
        for i, w in enumerate([65536, 65536, 131072, 131072, 262144, 262144])
    ]
    plan = dict(items=jobs)
    plan["plan_sha256"] = hashlib.sha256(json.dumps(plan, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    routes = dict(checkpoint_sha256=score.CHECKPOINT_SHA256, routes={j["uid"]: dict(route="native") for j in jobs})
    routes["route_freeze_sha256"] = digest(routes)
    monkeypatch.setattr(score, "PLAN", plan["plan_sha256"])
    monkeypatch.setattr(score, "ROUTES", routes["route_freeze_sha256"])
    m = {
        "offline-scoring/input-manifest.json": dict(files={}),
        "runtime-only.json": dict(plan=plan, routes=routes),
        "offline-scoring/runtime-plan.json": plan,
        "offline-scoring/routes.json": routes,
        "offline-scoring/references.json": [
            dict(uid=j["uid"], original_input_ids_sha256=j["boundary"]["input_ids_sha256"]) for j in jobs
        ],
        "length-gates.json": {
            str(w): dict(qualified=False, declared_window=w, record=dict(qualified=False, declared_window=w))
            for w in score.WINDOWS
        },
    }
    summary, rows = score.score_members(m, {})
    assert not rows and summary["evaluated_n"] == 0 and len(summary["not_evaluated"]) == 6
    m["standalone/65536/mini/measurements/foreign.json"] = {}
    with pytest.raises(ValueError, match="unqualified"):
        score.score_members(m, {})
