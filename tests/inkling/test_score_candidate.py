import pytest

from scripts import inkling_quality as quality
from scripts.inkling_score_candidate import export_records, plan_digest


def fixture(monkeypatch):
    item = dict(
        id="one", doc="doc", context="text", history=[], question="question", options=[], gold="answer", meta={}
    )
    provenance = {"evals": {"task": {"spec": {"budget_first": 8}}}}
    manifest = quality.freeze_manifest({"task": [item]}, 1, 20261208, provenance)
    uid = manifest["items"][0]["uid"]
    ids = [12, 50, 51]
    generation = {"temperature": 0, "seed": 42, "max_tokens": 8}
    boundary = {
        "uid": uid,
        "input_ids": ids,
        "input_ids_sha256": quality.digest(ids),
        "native_suffix_tokens": 1,
        "mapped_context_tokens": 1,
        "prompt_sha256": "original",
    }
    backend = {"revision": "pin", "model": "Small", "chat": "inkling2"}
    plan = {
        "kind": "quality",
        "items": [{"uid": uid, "boundary": boundary, "generation": generation, "prefix_length": 2}],
        "quality": {
            "manifest": manifest,
            "ledger": {"items": [boundary]},
            "config": {"generation": {"seed": 42}, "arms": {"big": backend, "small": backend}},
        },
    }
    plan["unicode_provenance"] = "π résumé"
    plan["plan_sha256"] = plan_digest(plan)
    actual = [12, 50, 99, 51]
    record = {
        "uid": uid,
        "plan_sha256": plan["plan_sha256"],
        "generation": generation,
        "status": "ok",
        "identity": {"model_revision": "pin"},
        "actual_input_ids": actual,
        "actual_input_ids_sha256": quality.digest(actual),
        "load_receipts": [{"verified": True}],
        "raw_generation": {"token_ids": [7]},
        "response": {
            "response_format": quality.FINAL_CONTENT,
            "text": "answer",
            "finish": "stop",
            "served": {"revision": "pin", "thinking": False},
            "input_ids_sha256": quality.digest(actual),
            "prompt_sha256": "modified",
            "prompt_tokens": 4,
            "gen_tokens": 1,
        },
    }
    monkeypatch.setattr(quality, "score_response", lambda *a: {"score": 1.0, "score_status": "scored"})
    return plan, {uid: record}, uid


def test_changed_prompt_is_not_relabelled_original(monkeypatch):
    plan, records, uid = fixture(monkeypatch)
    out = export_records(plan, records, "mapped_replay")[0]
    assert out["changed_prompt"] and out["actual_token_ids_verified"]
    assert not out["token_ids_verified"] and not out["prompt_verified"]
    assert out["original_input_ids_sha256"] != out["input_ids_sha256"]
    assert out["candidate_kind"] == "cache_transfer"
    control = export_records(plan, records, "evidence_only")[0]
    assert control["candidate_kind"] == "evidence_only_control"


def test_missing_receipt_and_partial_panel_rejected(monkeypatch):
    plan, records, uid = fixture(monkeypatch)
    with pytest.raises(ValueError, match="partial"):
        export_records(plan, {}, "mapped")
    records[uid].pop("load_receipts")
    with pytest.raises(ValueError, match="load receipts"):
        export_records(plan, records, "mapped")


def test_changed_question_suffix_rejected(monkeypatch):
    plan, records, uid = fixture(monkeypatch)
    r = records[uid]
    r["actual_input_ids"][-1] = 8
    r["actual_input_ids_sha256"] = quality.digest(r["actual_input_ids"])
    r["response"]["input_ids_sha256"] = r["actual_input_ids_sha256"]
    with pytest.raises(ValueError, match="question suffix"):
        export_records(plan, records, "mapped_replay")


def test_donor_draft_cost_provenance_preserved_for_both_arms(monkeypatch):
    plan, records, uid = fixture(monkeypatch)
    draft = {"tokens_used": 2, "token_ids": [70, 71], "budget": 32, "source_request_id": "native-donor"}
    plan["items"][0]["donor_draft"] = draft
    plan["plan_sha256"] = plan_digest({k: v for k, v in plan.items() if k != "plan_sha256"})
    records[uid]["plan_sha256"] = plan["plan_sha256"]
    for variant in ("mapped_replay", "evidence_only"):
        row = export_records(plan, records, variant)[0]
        assert row["donor_draft"] == draft
        assert row["donor_decode_tokens_used"] == 2


def test_native_evidence_fraction_excludes_virtual_slots_and_question(monkeypatch):
    plan, records, uid = fixture(monkeypatch)
    memory = {"native_evidence_tokens": 1, "native_evidence_spans": [[1, 2]]}
    plan["items"][0]["memory"] = memory

    def repin():
        plan["plan_sha256"] = plan_digest({k: v for k, v in plan.items() if k != "plan_sha256"})
        records[uid]["plan_sha256"] = plan["plan_sha256"]

    repin()
    for variant in ("mapped_replay", "evidence_only"):
        row = export_records(plan, records, variant)[0]
        assert row["native_recomputed_original_context_tokens"] == 1
        assert row["original_context_tokens"] == 1
        assert row["native_recomputed_original_context_fraction"] == 1.0
    memory["native_evidence_tokens"] = 2
    repin()
    with pytest.raises(ValueError, match="accounting mismatch"):
        export_records(plan, records, "mapped_replay")
