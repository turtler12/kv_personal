import copy
import json

import pytest
from test_early_selector_screen import fixture
from test_selective_donor import Tokenizer

from kvt_vllm.inkling_skim_donor import selected
from scripts import inkling_score_candidate as scorer
from scripts import inkling_skim_expand as e


def paired_fixture(monkeypatch, scores=(1, 1, 0.5, 0)):
    original, _, probe = fixture()
    jobs = []
    mapped = []
    control = []
    for i in range(4):
        job = selected(original, Tokenizer(), probe["mass"][:2])
        job["uid"] = str(i)
        jobs.append(job)
    plan = dict(items=jobs)
    plan["plan_sha256"] = e.digest(plan)
    monkeypatch.setattr(e, "INITIAL", plan["plan_sha256"])
    monkeypatch.setattr(scorer, "skim_work", lambda *a: dict(verified=True))
    freeze = dict(rule=e.RULE)
    freeze["freeze_sha256"] = e.digest(freeze)
    for i, job in enumerate(jobs):
        old = job["replay"]["original_boundary"]
        big = dict(
            status="ok",
            score_status="scored",
            score=1 if i < 3 else 0,
            original_input_ids_sha256=old["input_ids_sha256"],
        )
        answers = []
        for arm in ("mapped_replay", "evidence_only"):
            ids = job["boundary"]["input_ids"] if arm == "mapped_replay" else job["replay"]["compressed_input_ids"]
            record = dict(
                actual_input_ids=ids,
                plan_sha256=e.INITIAL,
                generation=job["generation"],
                status="ok",
                mapping_receipt=dict(translation=dict(mapper_sha256=e.MAPPER)),
                load_receipts=[dict(rank=r, prefill_complete=True) for r in range(8)],
            )
            row = dict(
                status="ok",
                score_status="scored",
                score=scores[i],
                original_input_ids_sha256=old["input_ids_sha256"],
                source_plan_sha256=e.INITIAL,
                variant=arm,
                actual_input_ids=ids,
                runtime_attempt=record,
            )
            answers.append(dict(uid=str(i), answers=dict(big=copy.deepcopy(big), mapped=row)))
        mapped.append(answers[0])
        control.append(answers[1])
    return plan, freeze, mapped, control


def test_tie_at_lexical_mean_with_two_native_full_credit_retained_releases(monkeypatch):
    args = paired_fixture(monkeypatch)
    result = e.evaluate(*args)
    assert result["passed"] and result["mapped_mean"] == 0.625
    assert len(result["native_full_credit_uids"]) == 3 and len(result["retained_native_full_credit_uids"]) == 2
    assert not result["timing_release"] and not result["confirmation_release"]


@pytest.mark.parametrize("scores", [(1, 1, 0.49, 0), (1, 0.75, 0.75, 1)])
def test_both_mean_and_native_retention_are_required(monkeypatch, scores):
    assert not e.evaluate(*paired_fixture(monkeypatch, scores))["passed"]


@pytest.mark.parametrize("fault", ["uid", "rank", "mapper", "control_ids", "native", "score", "plan", "rule"])
def test_foreign_or_incomplete_evidence_fails_closed(monkeypatch, fault):
    p, f, m, c = paired_fixture(monkeypatch)
    if fault == "uid":
        m.pop()
    elif fault == "rank":
        m[0]["answers"]["mapped"]["runtime_attempt"]["load_receipts"].pop()
    elif fault == "mapper":
        m[0]["answers"]["mapped"]["runtime_attempt"]["mapping_receipt"]["translation"]["mapper_sha256"] = "wrong"
    elif fault == "control_ids":
        c[0]["answers"]["mapped"]["actual_input_ids"] = []
    elif fault == "native":
        c[0]["answers"]["big"]["score"] = 0
    elif fault == "score":
        m[0]["answers"]["mapped"]["score"] = float("nan")
    elif fault == "plan":
        m[0]["answers"]["mapped"]["source_plan_sha256"] = "wrong"
    else:
        f["rule"] = dict(e.RULE, minimum_mapped_mean=0)
    with pytest.raises(ValueError):
        e.evaluate(p, f, m, c)


def test_official_gate_requires_complete_readback_and_file_hashes(tmp_path):
    def write(name, value):
        (tmp_path / name).write_text(json.dumps(value))

    assert e.verified_rows(tmp_path) is None
    write("status.json", dict(stage="complete"))
    write("summary.json", dict(n=4, fully_scored=True))
    (tmp_path / "paired.jsonl").write_text("{}\n" * 4)
    write(
        "verified.json",
        dict(readback_verified=True, files={n: e.sha(tmp_path / n) for n in ("summary.json", "paired.jsonl")}),
    )
    assert len(e.verified_rows(tmp_path)[0]) == 4
    (tmp_path / "paired.jsonl").write_text("{}\n" * 3)
    with pytest.raises(ValueError, match="SHA"):
        e.verified_rows(tmp_path)


def test_completion_requires_exact_paired_batches_and_every_actual_rank(tmp_path, monkeypatch):
    from kvt_vllm import inkling_selective_donor as bounded
    from kvt_vllm import inkling_skim_donor as skim
    from kvt_vllm import inkling_transfer as transfer

    jobs = [
        dict(
            uid=str(i),
            boundary=dict(input_ids=[1, 2, 3]),
            prefix_length=2,
            generation=dict(max_tokens=1),
            replay=dict(compressed_input_ids=[1, 3]),
        )
        for i in range(28)
    ]
    plan = dict(items=jobs)
    plan["plan_sha256"] = e.digest(plan)
    monkeypatch.setattr(e, "REMAINING", plan["plan_sha256"])
    monkeypatch.setattr(bounded, "validate_job", lambda job: None)
    monkeypatch.setattr(skim, "source_cost_receipt", lambda *a: {})
    monkeypatch.setattr(transfer, "verify_ranks", lambda *a: [dict(rank=r, sha256=str(r)) for r in range(8)])
    captures = {}
    mapped = {}
    for i, j in enumerate(jobs):
        captures[j["uid"]] = dict(
            request_id="full" + str(i),
            skim=dict(request_id="skim" + str(i)),
            artifact="source" + str(i),
            input_ids=[1, 2, 3],
        )
        entry = dict(
            artifact="mapped" + str(i), translation=dict(target_identity=dict(world=8), source_identity=dict(world=1))
        )
        mapped[j["uid"]] = entry
        for arm in ("mapped_replay", "evidence_only"):
            ids = j["boundary"]["input_ids"] if arm == "mapped_replay" else j["replay"]["compressed_input_ids"]
            rec = dict(
                status="ok",
                plan_sha256=e.REMAINING,
                generation=j["generation"],
                actual_input_ids=ids,
                actual_input_ids_sha256=e.digest(ids),
                batch_size=8 if i < 24 else 4,
                mapping_receipt=entry,
                load_receipts=[
                    dict(
                        rank=r,
                        rank_sha256=str(r),
                        prefix_sha256=e.digest([1, 2]),
                        prefix_length=2,
                        prefill_complete=True,
                    )
                    for r in range(8)
                ],
            )
            e.save(tmp_path / "replay-responses" / arm / (e.digest(j["uid"]) + ".json"), rec)
    e.save(tmp_path / "plan.json", plan)
    e.save(tmp_path / "mini/capture.json", dict(complete=True, plan_sha256=e.REMAINING, records=captures))
    e.save(tmp_path / "mapping.json", dict(plan_sha256=e.REMAINING, mapper_digest=e.MAPPER, items=mapped))
    e.completed(tmp_path)
    assert json.loads((tmp_path / "completion-audit.json").read_text())["n"] == 28
    path = tmp_path / "replay-responses/mapped_replay" / (e.digest("24") + ".json")
    rec = json.loads(path.read_text())
    rec["batch_size"] = 8
    e.save(path, rec)
    with pytest.raises(ValueError, match="batch"):
        e.completed(tmp_path)
    rec["batch_size"] = 4
    rec["load_receipts"].pop()
    e.save(path, rec)
    with pytest.raises(ValueError, match="rank"):
        e.completed(tmp_path)
