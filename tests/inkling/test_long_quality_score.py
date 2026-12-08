import copy

import pytest
from test_confirmation_release import timing

from scripts.inkling_confirmation_release import SMALL_REVISION
from scripts.inkling_long_quality_score import scored_answer, verify_mapped_answer
from scripts.inkling_quality import digest


def test_raw_reference_match_and_harness_cap_rule_are_both_preserved():
    job = dict(uid="case", source_task="niah_single_1")
    ref = dict(references=["Rome"])
    ids = [1, 2, 3]
    response = dict(
        text="Rome",
        reasoning=None,
        raw_output_ids=[7],
        raw_output_text="Rome",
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
    scored = scored_answer(record, job, ref, "small", expected_ids=ids, revision=SMALL_REVISION)
    assert scored["score"] == scored["reference_metric_score"] == 1
    response["finish"] = "length"
    capped = scored_answer(record, job, ref, "small", expected_ids=ids, revision=SMALL_REVISION)
    assert capped["score"] == 0 and capped["reference_metric_score"] == 1 and capped["cap_reached"]
    record["terminal"]["actual_input_ids"] = [999]
    with pytest.raises(ValueError, match="exact input"):
        scored_answer(record, job, ref, "small", expected_ids=ids, revision=SMALL_REVISION)


def test_mapped_full_answer_requires_actual_donor_and_all_receiver_ranks():
    _, _, attempts, quality = timing()
    record = copy.deepcopy(attempts[1])
    terminal = record["terminal"]
    terminal["identity"] = terminal["load_receipts"][0]["identity"]
    record["memory"] = dict(native_evidence_spans=[[12, 20]])
    proof = record["capture"]["actual_qkv_proofs"][0]
    record["capture"]["actual_qkv_proofs"] = [dict(copy.deepcopy(proof), rank=i) for i in range(4)]
    frozen = dict(
        bounded_donor_ids_sha256=digest(record["selective"]["donor_input_ids"]),
        bounded_donor_tokens=80,
        forced_receiver_ids_sha256=digest(record["actual_target_input_ids"]),
        forced_native_evidence_spans=[[12, 20]],
    )
    assert verify_mapped_answer(record, frozen, quality["mapper_sha256"]) == record["actual_target_input_ids"]
    record["terminal"]["load_receipts"].pop()
    with pytest.raises(ValueError, match="rank"):
        verify_mapped_answer(record, frozen, quality["mapper_sha256"])


@pytest.mark.parametrize(
    "native,mapped,expected",
    [
        ([1, 1, 0], [1, 1, 0], True),
        ([1, 1, 0], [1, 0, 1], False),
        ([0, 0, 0], [0, 0, 0], False),
        ([1, 0.5, 0], [1, 0.3, 0], False),
    ],
)
def test_same_window_gate_requires_native_full_credit_and_preserves_it(native, mapped, expected):
    from scripts.inkling_long_quality_score import TASKS, qualify_window

    paired = [
        dict(declared_window=65536, source_task=t, answers=dict(small=dict(score=n), routed=dict(score=m)))
        for t, n, m in zip(TASKS, native, mapped, strict=True)
    ]
    result = qualify_window(paired, 65536)
    assert result["qualified"] is expected
    assert result["n"] == 3 and result["sealed64_validates_long_window_generalization"] is False
