import json

import pytest

from scripts.inkling_realdev_oracle_report import report


def fixture(tmp_path):
    case = tmp_path / "case-02"
    case.mkdir()
    generation = dict(max_tokens=2048, seed=42, temperature=0)
    native = dict(
        generation=generation,
        score=1.0,
        raw_response=dict(raw_output_ids=[3, 4]),
        question="question",
        gold="A",
        answer_raw="A",
    )
    control = dict(uid="q", input_ids_sha256="prompt", answers=dict(big=native))
    controls = tmp_path / "controls.jsonl"
    controls.write_text(json.dumps(control) + "\n")
    (tmp_path / "queue.json").write_text(
        json.dumps(
            dict(cases=[dict(name="native_all", root="case-02", oracle_only=True, plan_sha256="plan")], complete=True)
        )
    )
    (case / "plan.json").write_text(
        json.dumps(
            dict(
                plan_sha256="plan",
                items=[dict(uid="q", generation=generation, boundary=dict(input_ids_sha256="prompt"))],
            )
        )
    )
    response = dict(
        original_input_ids_sha256="prompt",
        actual_input_ids_sha256="prompt",
        status="ok",
        load_receipts=[dict(rank=r) for r in range(8)],
        generation=generation,
        response=dict(finish="stop", text="A"),
        raw_generation=dict(token_ids=[3, 4]),
    )
    summary = dict(
        complete=True,
        oracle_only=True,
        deployable=False,
        rows=[dict(uid="q", response=response, full_budget=True, scoring=dict(score=1.0, score_status="scored"))],
    )
    (case / "summary.json").write_text(json.dumps(summary))
    return controls, case / "summary.json", summary


def test_reports_native_agreement_and_preserves_answers(tmp_path):
    controls, _, _ = fixture(tmp_path)
    result = report(tmp_path, controls)
    assert result["complete"] and result["oracle_only"] and not result["deployable"]
    assert result["variants"]["native_all"]["native_equal_sequences"] == 1
    assert result["rows"][0]["answer"] == result["rows"][0]["native_answer"] == "A"


@pytest.mark.parametrize("corrupt", ["prompt", "rank", "budget"])
def test_rejects_wrong_prompt_missing_load_or_reduced_budget(tmp_path, corrupt):
    controls, path, obj = fixture(tmp_path)
    response = obj["rows"][0]["response"]
    if corrupt == "prompt":
        response["actual_input_ids_sha256"] = "different"
    elif corrupt == "rank":
        response["load_receipts"].pop()
    else:
        response["generation"]["max_tokens"] = 32
    path.write_text(json.dumps(obj))
    with pytest.raises(AssertionError):
        report(tmp_path, controls)
