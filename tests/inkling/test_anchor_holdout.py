import json

import pytest

from scripts import inkling_anchor_holdout_prepare as prep
from scripts import inkling_anchor_holdout_run as run


def test_opaque_membership_uses_only_authorized_fields_and_preserves_original(tmp_path):
    source = tmp_path / "original.json"
    value = dict(
        items=[
            dict(
                uid="sealed-uid",
                doc="sealed-doc",
                input_sha256="input-digest",
                context_sha256="context-digest",
                gold="must-not-escape",
                question="private question",
                context="private context",
                scorer="private scorer",
            )
        ]
    )
    source.write_text(json.dumps(value))
    pin = prep.sha(source)
    out = tmp_path / "membership.json"
    result = prep.extract_membership(source, out)
    text = out.read_text()
    assert all(
        secret not in text
        for secret in [
            "sealed-uid",
            "sealed-doc",
            "must-not-escape",
            "private question",
            "private context",
            "private scorer",
        ]
    )
    assert prep.sha(source) == pin == result["source_file_sha256"]
    assert result["parser_reads_complete_json_bytes"] and not result["prompt_gold_answer_scorer_fields_used"]
    assert result["rows"][0]["uid"] == prep.opaque("uid", "sealed-uid")
    with pytest.raises(FileExistsError):
        prep.extract_membership(source, out)


def test_gate_rejects_incomplete_actual_population_before_scores(tmp_path, monkeypatch):
    (tmp_path / "verified.json").write_text(json.dumps(dict(files={})))
    (tmp_path / "completion-audit.json").write_text(
        json.dumps(dict(complete=True, n=31, answers=62, plan_sha256=run.DEV_PLAN))
    )
    monkeypatch.setattr(run, "verified_directory", lambda *a: None)
    with pytest.raises(ValueError, match="incomplete"):
        run.gate(tmp_path, {})


def test_prospective_runner_cannot_use_original_archive_or_release():
    import inspect

    source = inspect.getsource(run.HoldoutRunner.execute_heldout)
    assert "extract_released" not in source and "sealed-panels" not in source and "claim_release" not in source
    assert 'root / "release-intent.json"' in source
    assert "exclusive=True" in source
    assert "mapped_batch=8" in source


def test_sixteen_candidate_completion_does_not_silently_report_thirtytwo(tmp_path, monkeypatch):
    from kvt_vllm import inkling_linked_anchor_development as candidate

    with pytest.raises(ValueError, match="population"):
        candidate.completion(dict(items=[{}] * 15), tmp_path, expected_n=16, posthoc=False)


@pytest.mark.parametrize("losses,gap,passed", [(1, -2.0, True), (2, -2.0, False), (0, -3.1, False)])
def test_gate_requires_both_retention_and_gap_on_all32(tmp_path, monkeypatch, losses, gap, passed):
    source = tmp_path / "union"
    source.mkdir()

    def write(p, v):
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(v))

    manifest = dict(items=[dict(uid=str(i), eval_id="task", doc=str(i)) for i in range(32)])
    plan = dict(items=[dict(uid=str(i)) for i in range(32)], quality=dict(manifest=manifest), label="café")
    pin = run.plan_digest(plan)
    assert pin != run.digest(plan)
    plan["plan_sha256"] = pin
    monkeypatch.setattr(run, "DEV_PLAN", pin)
    write(source.parent / "linked-anchor-v2-replay-long32/archive/plan.json", plan)
    write(source / "verified.json", dict(files={"all-long-paired.jsonl": "paired-pin"}))
    write(source / "completion-audit.json", dict(complete=True, n=32, answers=64, plan_sha256=pin))
    write(
        source / "summary.json",
        dict(
            source_receipt_sha256={
                k: "pin" for k in ["linked-anchor-v2-replay-long32", "linked-anchor-v2-control-long32"]
            }
        ),
    )
    rows = []
    for i in range(32):
        answers = {
            a: dict(score_status="scored", score=1, source_plan_sha256=pin)
            for a in ["small", "big", "mapped", "evidence_only"]
        }
        answers["mapped"]["runtime_attempt"] = dict(mapping_receipt=dict(translation=dict(mapper_sha256=run.MAPPER)))
        rows.append(dict(uid=str(i), answers=answers))
    (source / "all-long-paired.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    monkeypatch.setattr(run, "verified_directory", lambda *a: None)
    monkeypatch.setattr(
        run,
        "summarize",
        lambda *a: dict(
            native_small_full_credit=22,
            native_small_full_credit_retained=(22 - losses) / 22,
            candidate_minus_small_pp=gap,
        ),
    )
    registration = dict(
        conditional_launch=dict(macro_gap_min_pp=-3, native_full_credit_min=1, native_full_credit_retention_min=0.95)
    )
    decision = run.gate(source, registration)
    assert decision["passed"] is passed and decision["genuine_n"] == 32
    rows.pop()
    (source / "all-long-paired.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    with pytest.raises(ValueError, match="population"):
        run.gate(source, registration)
