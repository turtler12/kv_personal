import json
from types import SimpleNamespace

import pytest

from scripts import inkling_natural_coverage as c
from scripts.inkling_natural_coverage_score import summary


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def fixture(root, arm="mapped", finish="stop"):
    job = dict(uid="same-original", boundary=dict(input_ids=[1, 2, 3]))
    expected = dict(policy={"frozen": True}, donor="d", receiver="r", control=c.digest([1, 3]))
    row = dict(
        uid=job["uid"],
        arm=arm,
        status="ok",
        original_input_ids_sha256=c.digest([1, 2, 3]),
        forced_intervention=True,
        qualifies_router_policy=False,
        policy=expected["policy"],
        terminal=dict(token_ids=[7], response=dict(finish=finish), load_receipts=[]),
        selective=dict(donor_input_ids_sha256="d"),
        compact_input_ids_sha256="r",
        actual_target_input_ids=[1, 3],
    )
    path = root / (c.digest([job["uid"], arm]) + ".json")
    write(path, row)
    write(root / "deployment.json", dict(actual=True))
    return job, expected, path


@pytest.mark.parametrize("arm", ["mapped", "evidence_only"])
@pytest.mark.parametrize("finish", ["stop", "length"])
def test_reuse_actual_success_even_capped(tmp_path, arm, finish):
    job, expected, path = fixture(tmp_path, arm, finish)
    result = c.existing_answer(tmp_path, job, arm, expected)
    assert result["reused"] and result["sha256"] == c.sha(path)


def test_unknown_attempt_never_repeated(tmp_path):
    job, expected, path = fixture(tmp_path)
    path.unlink()
    assert c.existing_answer(tmp_path, job, "mapped", expected) is None
    write(path.with_name(path.stem + ".intent.json"), {})
    with pytest.raises(ValueError, match="no duplicate"):
        c.existing_answer(tmp_path, job, "mapped", expected)


@pytest.mark.parametrize(
    "field,value", [("status", "error"), ("uid", "different"), ("policy", {}), ("qualifies_router_policy", True)]
)
def test_foreign_or_failed_prior_answer_blocks(tmp_path, field, value):
    job, expected, path = fixture(tmp_path)
    row = json.loads(path.read_text())
    row[field] = value
    write(path, row)
    with pytest.raises(ValueError, match="no repeat"):
        c.existing_answer(tmp_path, job, "mapped", expected)


def test_runtime_only_missing_requested_arms(monkeypatch, tmp_path):
    from kvt_vllm import inkling_natural_coverage_runtime as r

    requests = [dict(uid="u", arm="evidence_only")]
    write(tmp_path / "input.json", dict(natural={}, requests=requests))
    monkeypatch.setattr(r.linked, "validate_natural", lambda *a: ([dict(uid="u"), dict(uid="v")], {}))
    calls = []
    monkeypatch.setattr(r.linked, "measure", lambda args, **kw: calls.append(kw))
    args = SimpleNamespace(inputs=tmp_path / "input.json", length=65536)
    r.measure(args)
    assert calls[0]["requests"] == {("u", "evidence_only")}
    assert calls[0]["windows"] == (65536, 131072, 262144)
    for invalid in [requests * 2, [dict(uid="u", arm="timing")], [dict(uid="foreign", arm="mapped")], []]:
        write(args.inputs, dict(natural={}, requests=invalid))
        with pytest.raises(ValueError, match="duplicates, foreign"):
            r.measure(args)
    assert len(calls) == 1


def test_diagnostic_summary_never_releases_and_separates_reuse():
    row = dict(
        uid="u",
        answers={
            a: dict(score=s) for a, s in [("mini", 0), ("small", 1), ("linked_mapped", 1), ("linked_evidence_only", 0)]
        },
        flags=[],
        provenance=dict(mapped=dict(reused=True), evidence_only=dict(reused=False)),
    )
    result = summary([row])
    assert result["new_candidate_answers"] == 1 and result["reused_candidate_answers"] == 1
    assert result["original_six_service_transfer_n"] == 0
    assert result["confirmation_release_authority"] is False and result["new_timing_requests"] == 0


def test_stock_answers_only_never_calls_timing(tmp_path, monkeypatch):
    from scripts import inkling_long_quality_stock as stock
    from scripts import inkling_natural_stock_answers as answers

    calls = []
    monkeypatch.setattr(stock.native, "configure_profile", lambda *a: None)
    monkeypatch.setattr(stock.native, "fetch", lambda *a: b"ok")
    monkeypatch.setattr(stock.native, "deployment", lambda: dict(command=["compiled"]))
    monkeypatch.setattr(
        stock.sp, "check_output", lambda command, **kw: "true" if "inspect" in command else "owned-container"
    )
    monkeypatch.setattr(stock.sp, "run", lambda *a, **kw: None)
    monkeypatch.setattr(stock, "collect", lambda *a, **kw: pytest.fail("unrequested timing"))
    monkeypatch.setattr(answers, "collect", lambda directory, jobs, deployment: calls.append(jobs))
    config = dict(
        stock_timing=False,
        stock_full_answers=True,
        stock_case_count=2,
        stock_port=18889,
        models="/models",
        image="pinned",
        code="/code",
        inputs="/inputs",
    )
    jobs = [dict(uid=str(i), declared_window=65536) for i in range(2)]
    stock.run(config, dict(length=65536), tmp_path, dict(plan=dict(items=jobs, plan_sha256="original")))
    assert calls == [jobs]
    intent = json.loads((tmp_path / "stock-small/65536/intent.json").read_text())
    assert intent["requests"] == 2 and intent["timing_requests"] == 0 and intent["answer_requests"] == 2
    stock.run(config, dict(length=65536), tmp_path, dict(plan=dict(items=jobs)))
    assert len(calls) == 1
