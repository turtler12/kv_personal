import copy

import pytest

from scripts.inkling_official_compact_collect import audit_answer, normalize_compact, paired_row


def fixture():
    expected = dict(
        input_ids_sha256="full",
        model_revisions={"small": "mini-r", "big": "small-r"},
        generation={"max_tokens": 2048},
        dataset="quality_chat@off",
        source_dataset="quality_chat@off",
        partition="test",
        prompt_tokens=5000,
    )
    audit = dict(
        route="compact_transfer",
        receiver_input_ids_sha256="short",
        original_input_ids_sha256="full",
        receiver_prompt_tokens=1600,
    )
    answer = dict(
        status="ok",
        score_status="scored",
        score=1,
        answer_raw="answer",
        input_ids_sha256="short",
        generation=expected["generation"],
        runtime_attempt=dict(
            identity={"model_revision": "small-r"},
            load_receipts=[{"rank": 0}],
            raw_generation={"token_ids": [1]},
            response={"gen_tokens": 1, "finish": "stop"},
        ),
    )
    native = dict(
        uid="q",
        original_input_ids_sha256="full",
        doc="document",
        question="question",
        gold="answer",
        answers={
            arm: dict(input_ids_sha256="full", model_revision=revision, score=1, gen_tokens=1)
            for arm, revision in expected["model_revisions"].items()
        },
    )
    return expected, audit, answer, native


def test_compact_pair_preserves_both_input_identities_and_real_native_controls():
    expected, audit, answer, native = fixture()
    mapped = normalize_compact(answer, expected, audit)
    assert mapped["input_ids_sha256"] == "short"
    assert mapped["original_input_ids_sha256"] == "full" and mapped["changed_receiver_input"]
    row = paired_row(native, mapped, expected, audit, "candidate", {"source": "archived"})
    assert row["answers"]["big"]["input_ids_sha256"] == "full"
    assert row["answers"]["mapped"]["input_ids_sha256"] == "short"
    native["answers"]["big"]["input_ids_sha256"] = "foreign"
    with pytest.raises(ValueError, match="native controls differ"):
        paired_row(native, mapped, expected, audit, "candidate", {})


def test_changed_physical_input_and_hidden_native_injection_are_rejected():
    expected, audit, answer, _ = fixture()
    answer["input_ids_sha256"] = "full"
    with pytest.raises(ValueError, match="token IDs differ"):
        normalize_compact(answer, expected, audit)
    audit.update(route="native_small", receiver_input_ids_sha256="full")
    raw = dict(execution_route="native_small", actual_input_ids_sha256="full", compact_input_audit=audit)
    audit_answer(raw, {}, {}, audit)
    raw["mapping_receipt"] = {"artifact": "cache"}
    with pytest.raises(ValueError, match="injected a cache"):
        audit_answer(raw, {}, {}, audit)
    raw.pop("mapping_receipt")
    raw["compact_input_audit"] = copy.deepcopy(audit)
    raw["compact_input_audit"]["receiver_prompt_tokens"] -= 1
    with pytest.raises(ValueError, match="generation audit differs"):
        audit_answer(raw, {}, {}, audit)


def test_full_native_fallback_needs_no_transfer_receipts_and_is_labeled():
    expected, audit, answer, native = fixture()
    audit.update(route="native_small", receiver_input_ids_sha256="full", receiver_prompt_tokens=5000)
    answer["input_ids_sha256"] = "full"
    answer["runtime_attempt"].pop("load_receipts")
    mapped = normalize_compact(answer, expected, audit)
    assert not mapped["changed_receiver_input"] and mapped["execution_route"] == "native_small"
    row = paired_row(native, mapped, expected, audit, "candidate", {})
    assert row["flags"] == ["route:native_small"]


def test_compact_report_keeps_native_and_transfer_denominators_separate(tmp_path):
    import json

    from scripts.inkling_official_compact_report import build

    expected, audit, answer, native = fixture()
    mapped = normalize_compact(answer, expected, audit)
    first = paired_row(native, mapped, expected, audit, "candidate", {})
    second = copy.deepcopy(first)
    second["uid"] = "q-native"
    second["execution_route"] = "native_small"
    second["input_transformation"].update(route="native_small", receiver_input_ids_sha256="full")
    second["answers"]["mapped"].update(
        input_ids_sha256="full", changed_receiver_input=False, execution_route="native_small", load_receipts=None
    )
    path = tmp_path / "paired.jsonl"
    path.write_text("\n".join(json.dumps(row) for row in (first, second)))
    result = build(path, tmp_path / "report")
    assert result["routes"]["compact_transfer"]["n"] == 1
    assert result["routes"]["native_small"]["n"] == 1
    assert result["routes"]["compact_native_control"]["n"] == 0
    assert "not a full-position KV translation claim" in (tmp_path / "report.html").read_text()
    first["answers"]["mapped"]["input_ids_sha256"] = "full"
    path.write_text(json.dumps(first))
    with pytest.raises(ValueError, match="receiver identity hidden"):
        build(path, tmp_path / "bad-report")


def test_declared_subset_retains_all_100_ids_and_does_not_claim_full_suite():
    from scripts.inkling_official_compact_collect import requested_population
    from scripts.inkling_official_inventory import TASKS

    membership = {f"{task}:{i}": {"dataset": task} for task in TASKS for i in range(100)}
    tasks, expected = requested_population(membership, ["quality_chat@off"])
    assert tasks == ["quality_chat@off"] and len(expected) == 100
    assert all(uid.startswith("quality_chat@off:") for uid in expected)
    assert len(requested_population(membership)[1]) == 1300
    for invalid in ([], ["unknown"], ["quality_chat@off", "quality_chat@off"]):
        with pytest.raises(ValueError, match="invalid requested"):
            requested_population(membership, invalid)
    del membership["quality_chat@off:0"]
    with pytest.raises(ValueError, match="frozen 100"):
        requested_population(membership, ["quality_chat@off"])
