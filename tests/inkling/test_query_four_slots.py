import copy

import pytest

from kvt_vllm import inkling_query_four_slots as four
from kvt_vllm import inkling_selective_donor as donor
from tests.inkling.test_selective_donor import Tokenizer, original


def parent_job():
    j = original(8192, question=37)
    selected = donor.lexical_evidence(j["boundary"]["input_ids"], 12, j["prefix_length"], Tokenizer())
    return donor.selected_job(j, Tokenizer(), selected, policy=four.ORIGINAL_POLICY)


def test_exact_four_balanced_bins_preserve_every_native_and_source_id():
    old = parent_job()
    snapshot = copy.deepcopy(old)
    new = four.repack(old, Tokenizer())
    assert old == snapshot
    assert new["prefix_length"] == 16 and new["boundary"]["mapped_context_tokens"] == 4
    assert new["boundary"]["input_ids"][:12] == old["boundary"]["input_ids"][:12]
    assert new["boundary"]["input_ids"][16:] == old["boundary"]["input_ids"][44:]
    assert new["replay"] == old["replay"]
    assert new["selective"]["donor_input_ids"] == old["selective"]["donor_input_ids"]
    bins = new["memory"]["bins"]
    a, b = new["selective"]["donor_context"]
    assert bins[0][0] == a and bins[-1][1] == b and len(bins) == 4
    assert max(y - x for x, y in bins) - min(y - x for x, y in bins) <= 1
    assert new["generation"] == dict(max_tokens=2048, temperature=0, seed=42)
    donor.validate_job(new)


def test_rejects_changed_geometry_and_foreign_parent():
    old = parent_job()
    new = four.repack(old, Tokenizer())
    new["selective"]["evidence_position_ledger"][0]["receiver"][0] += 1
    with pytest.raises(ValueError):
        donor.validate_job(new)
    old["selective"]["policy"] = dict(old["selective"]["policy"], slots=4)
    with pytest.raises(ValueError):
        four.repack(old, Tokenizer())


def test_four_slot_receiver_receipts_require_native_suffix_from16_on_all_ranks():
    from test_confirmation_release import timing

    from kvt_vllm.inkling_transfer import digest
    from scripts.inkling_long_quality_score import verify_mapped_answer

    _, _, attempts, quality = timing()
    record = copy.deepcopy(attempts[1])
    target = record["actual_target_input_ids"]
    terminal = record["terminal"]
    terminal["identity"] = terminal["load_receipts"][0]["identity"]
    record["memory"] = dict(native_evidence_spans=[[12, 20]])
    proof = record["capture"]["actual_qkv_proofs"][0]
    record["capture"]["actual_qkv_proofs"] = [dict(copy.deepcopy(proof), rank=r) for r in range(4)]
    for row in terminal["load_receipts"]:
        row.update(
            prefix_length=16,
            prefix_sha256=digest(target[:16]),
            native_tokens_expected=len(target) - 16,
            native_tokens_scheduled=len(target) - 16,
            native_tokens_observed=len(target) - 16,
            native_prefill_chunks=[
                dict(
                    start=16,
                    stop=len(target),
                    scheduled=len(target) - 16,
                    observed=len(target) - 16,
                    restored_prefix=True,
                )
            ],
        )
    frozen = dict(
        bounded_donor_ids_sha256=digest(record["selective"]["donor_input_ids"]),
        bounded_donor_tokens=80,
        forced_receiver_ids_sha256=digest(target),
        forced_native_evidence_spans=[[12, 20]],
    )
    assert verify_mapped_answer(record, frozen, quality["mapper_sha256"], prefix_length=16) == target
    with pytest.raises(ValueError):
        verify_mapped_answer(record, frozen, quality["mapper_sha256"])
    terminal["load_receipts"][0]["native_prefill_chunks"][0]["start"] = 17
    with pytest.raises(ValueError):
        verify_mapped_answer(record, frozen, quality["mapper_sha256"], prefix_length=16)


def test_quality_separates_slot_effect_from_native_retention():
    from scripts.inkling_query_four_slots_score import summarize

    rows = [
        dict(
            answers={
                a: dict(score=s)
                for a, s in zip(["mapped4", "mapped32", "evidence_only", "mini", "small"], scores, strict=True)
            }
        )
        for scores in [
            (1, 0, 1, 0, 1),
            (0, 1, 1, 0, 1),
            (1, 1, 1, 0, 0),
            (0, 0, 0, 0, 0),
            (0, 0, 0, 0, 0),
            (0, 0, 0, 0, 0),
        ]
    ]
    summary = summarize(rows, True)
    assert summary["paired_effects"]["mapped32"] == dict(wins=1, losses=1, ties=4, difference_pp=0)
    assert summary["paired_effects"]["evidence_only"]["losses"] == 1
    assert summary["native_full_credit"] == 2
    assert summary["retention"]["mapped4"] == dict(retained=1, denominator=2)
    assert not summary["native2048_pending"]
