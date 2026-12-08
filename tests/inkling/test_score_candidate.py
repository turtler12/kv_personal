import copy

import pytest

from scripts import inkling_quality as quality
from scripts.inkling_score_candidate import export_partitions, export_records, plan_digest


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
    draft = {
        "tokens_used": 2,
        "token_ids": [70, 71],
        "budget": 32,
        "source_request_id": "native-donor",
        "donor_decode_steps": 500,
    }
    plan["items"][0]["donor_draft"] = draft
    plan["plan_sha256"] = plan_digest({k: v for k, v in plan.items() if k != "plan_sha256"})
    records[uid]["plan_sha256"] = plan["plan_sha256"]
    for variant in ("mapped_replay", "evidence_only"):
        row = export_records(plan, records, variant)[0]
        assert row["donor_draft"] == draft
        assert row["donor_decode_tokens_used"] == 2
        assert row["donor_decode_steps"] == 500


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


def test_native_patch_cost_is_separate_from_suffix_recomputation(monkeypatch):
    plan, records, uid = fixture(monkeypatch)
    records[uid]["response"]["transfer"] = {"target_native_context_tokens": 0}
    patch = dict(
        spans=[[1, 2]],
        patched_document_tokens=1,
        additional_small_prefill_tokens=6,
        native_chunk_receipts=[{"receiver_prefill_tokens": 6}],
    )
    records[uid]["mapping_receipt"] = {"translation": {"native_patch": patch}}
    row = export_records(plan, records, "mapped")[0]
    assert row["native_recomputed_original_context_tokens"] == 0
    assert row["patched_document_tokens"] == 1
    assert row["additional_small_prefill_tokens"] == 6
    assert row["patch_prefill_overhead_tokens"] == 5
    assert row["native_patch"] == patch
    patch["additional_small_prefill_tokens"] = 1
    with pytest.raises(ValueError, match="patch token accounting"):
        export_records(plan, records, "mapped")


def test_grounding_deduplicates_evidence_but_preserves_repeated_prefill_cost(monkeypatch):
    plan, records, uid = fixture(monkeypatch)
    job = plan["items"][0]
    job["memory"] = {"native_evidence_tokens": 1, "native_evidence_spans": [[1, 2]]}
    job["grounding"] = dict(
        donor_decode_steps=32,
        additional_spans=[[1, 2]],
        unique_evidence_tokens=1,
        additional_prefill_tokens=10,
        proposal_given_to_receiver=False,
    )
    plan["plan_sha256"] = plan_digest({k: v for k, v in plan.items() if k != "plan_sha256"})
    records[uid]["plan_sha256"] = plan["plan_sha256"]
    row = export_records(plan, records, "mapped_replay")[0]
    assert row["native_recomputed_original_context_tokens"] == 1
    assert row["grounding_additional_prefill_tokens"] == 10
    assert row["donor_decode_steps"] == 32
    assert row["donor_decode_tokens_used"] == 0
    assert row["donor_draft"] is None


def test_selective_donor_preserves_changed_source_scope_and_checks_budget(monkeypatch):
    plan, records, uid = fixture(monkeypatch)
    job = plan["items"][0]
    donor_ids = [12, 51]
    job["memory"] = {"source_length": 2, "source_ids_sha256": quality.digest(donor_ids)}
    job["selective"] = {
        "donor_input_ids": donor_ids,
        "donor_input_ids_sha256": quality.digest(donor_ids),
        "original_input_ids_sha256": job["boundary"]["input_ids_sha256"],
        "source_state_scope": "causal changed selective input, not native full-context states",
        "dropped_by_both_models": [[1, 2]],
    }

    def repin():
        plan["plan_sha256"] = plan_digest({k: v for k, v in plan.items() if k != "plan_sha256"})
        records[uid]["plan_sha256"] = plan["plan_sha256"]

    repin()
    for arm in ("mapped_replay", "evidence_only"):
        row = export_records(plan, records, arm)[0]
        assert row["selective_donor"] == job["selective"]
        assert row["selective_donor_input_tokens"] == 2
    job["memory"]["source_length"] = 2049
    repin()
    with pytest.raises(ValueError, match="selective donor"):
        export_records(plan, records, "mapped_replay")


def partitions(monkeypatch):
    base, records, old_uid = fixture(monkeypatch)
    item = dict(id="a", doc="a", context="text", history=[], question="question", options=[], gold="answer", meta={})
    manifest = quality.freeze_manifest(
        {"task": [item, dict(item, id="b", doc="b")]},
        2,
        20261208,
        base["quality"]["manifest"]["provenance"],
    )
    originals = [dict(base["items"][0]["boundary"], uid=i["uid"]) for i in manifest["items"]]
    base["quality"].update(manifest=manifest, ledger={"items": originals})
    base["policy"] = dict(
        protect_literals=True,
        evidence_fraction=0.5,
        slots=32,
        budget=8192,
        short_fraction=0.9,
        salience_policy="native-mini-qk-rrf",
    )
    base["source_plan_sha256"] = "frozen-original"
    parts = []
    for original in originals:
        uid = original["uid"]
        plan = copy.deepcopy(base)
        job = plan["items"][0]
        job.update(
            uid=uid,
            boundary=original,
            replay={"original_boundary": original},
            memory={"native_evidence_tokens": 1, "native_evidence_spans": [[1, 2]]},
        )
        plan["plan_sha256"] = plan_digest({k: v for k, v in plan.items() if k != "plan_sha256"})
        entry = {"translation": {"mapper_sha256": "mapper", "memory": job["memory"]}}
        mapping = {"plan_sha256": plan["plan_sha256"], "mapper_digest": "mapper", "items": {uid: entry}}
        record = copy.deepcopy(records[old_uid])
        record.update(uid=uid, plan_sha256=plan["plan_sha256"], mapping_receipt=entry)
        parts.append((plan, {uid: record}, mapping))
    return parts


def test_partitions_preserve_original_plans_and_combine_complete_panel(monkeypatch):
    parts = partitions(monkeypatch)
    rows = export_partitions(parts, "mapped_replay")
    assert len(rows) == 2
    assert all(r["evaluation_n"] == 2 and r["partition_evaluation_n"] == 1 for r in rows)
    assert {r["source_plan_sha256"] for r in rows} == {p[0]["plan_sha256"] for p in parts}
    assert len({r["evaluation_set_sha256"] for r in rows}) == 1


@pytest.mark.parametrize("failure", ["policy", "mapper", "overlap", "receipt"])
def test_partitions_reject_semantic_drift_and_duplicate_questions(monkeypatch, failure):
    parts = partitions(monkeypatch)
    if failure == "policy":
        parts[1][0]["policy"]["budget"] = 4096
    elif failure == "mapper":
        parts[1][2]["mapper_digest"] = "other"
    elif failure == "overlap":
        parts[1] = parts[0]
    else:
        record = next(iter(parts[1][1].values()))
        record["mapping_receipt"] = {"wrong": "artifact"}
    with pytest.raises(ValueError):
        export_partitions(parts, "mapped_replay")


def test_skim_export_charges_actual_two_forwards_and_checks_visit_coverage():
    from scripts.inkling_score_candidate import skim_work

    original = {"input_ids": [1, 2, 3, 4]}
    job = {"selective": {"donor_input_ids": [1, 4]}}

    def proof(n, visits):
        return [
            {
                "rank": 0,
                "native_loop_sha256": "56ee5d67f7db0a585566eb508633756d2842fa6fb575ecc3c90c3b5acc040ae6",
                "steps": [{"tokens": n, "positions": [0, n], "visits": visits, "logical_visits": list(range(visits))}],
            }
        ]

    skim = dict(
        input_ids=original["input_ids"],
        input_ids_sha256=quality.digest(original["input_ids"]),
        input_tokens=4,
        actual_visits=12,
        rank_visit_proofs=proof(4, 12),
        probe={
            "rank_proofs": [
                {
                    "rank": 0,
                    "sampled_kv_sha256": {"5": {"k": "a" * 64, "v": "b" * 64}, "11": {"k": "c" * 64, "v": "d" * 64}},
                }
            ]
        },
    )
    trans = dict(
        format="inkling-early12-selective-global-memory-v1",
        skim=skim,
        source_identity={"world": 1},
        source_skim_forward_tokens=4,
        source_full_depth_forward_tokens=2,
        source_total_forward_tokens=6,
        source_visit_tokens=144,
        source_full_original_context_visits=12,
        full_depth_rank_visit_proofs=proof(2, 48),
        actual_qkv_rank_proofs=[dict(rank=0, length=2, input_ids_sha256=quality.digest([1, 4]))],
    )
    record = {"mapping_receipt": {"translation": trans}}
    assert skim_work(job, record, original)["source_visit_tokens"] == 144
    trans["source_total_forward_tokens"] = 2
    with pytest.raises(ValueError, match="accounting"):
        skim_work(job, record, original)
    trans["source_total_forward_tokens"] = 6
    skim["rank_visit_proofs"][0]["steps"][0]["logical_visits"] = list(range(11))
    with pytest.raises(ValueError, match="depth/position"):
        skim_work(job, record, original)
