"""Scientific provenance failures must stop normalization rather than alter denominators."""

import copy

import pytest

from scripts.inkling_official_inventory import ROLES, TASKS, normalize_answer


def fixture():
    expected = dict(
        input_ids_sha256="original",
        model_revisions={"small": "mini", "big": "small"},
        generation={"max_tokens": 2048, "temperature": 0, "seed": 42},
    )
    answer = dict(
        status="ok",
        score_status="scored",
        score=1,
        answer_raw="A",
        input_ids_sha256="original",
        generation=expected["generation"],
        runtime_attempt=dict(
            identity={"model_revision": "small"},
            load_receipts=[{"rank": 0}],
            response=dict(raw_output_ids=[10], gen_tokens=1),
        ),
    )
    return answer, expected


def test_schema_keeps_all_requested_denominators():
    assert len(TASKS) == 13
    assert {"math500@off", "deveval@off"} <= set(TASKS)
    assert ROLES == {"small": "native_mini", "big": "native_small", "mapped": "transfer"}


def test_normalize_preserves_output_and_score():
    answer, expected = fixture()
    result = normalize_answer(answer, expected, "mapped")
    assert result["raw_output_ids"] == [10]
    assert result["score"] == 1


@pytest.mark.parametrize(
    "field,value",
    [
        ("score", None),
        ("score_status", "missing"),
        ("input_ids_sha256", "changed"),
        ("changed_prompt", True),
        ("score", float("nan")),
    ],
)
def test_rejects_invalid_answer(field, value):
    answer, expected = fixture()
    answer[field] = value
    with pytest.raises(ValueError):
        normalize_answer(answer, expected, "mapped")


def test_rejects_changed_budget_model_and_missing_load():
    answer, expected = fixture()
    for mutate in [
        lambda a: a.update(generation={"max_tokens": 32}),
        lambda a: a["runtime_attempt"].update(identity={"model_revision": "wrong"}),
        lambda a: a["runtime_attempt"].update(load_receipts=[]),
    ]:
        candidate = copy.deepcopy(answer)
        mutate(candidate)
        with pytest.raises(ValueError):
            normalize_answer(candidate, expected, "mapped")
