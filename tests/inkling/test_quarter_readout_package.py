import copy

import pytest

from scripts.inkling_quarter_readout_package import controls


def fixture():
    jobs, native, quarter = [], [], []
    for i in range(12):
        uid, token_hash = str(i), "hash-" + str(i)
        generation = dict(max_tokens=2048)
        jobs.append(dict(uid=uid, boundary=dict(input_ids_sha256=token_hash), generation=generation))
        native.append(
            dict(
                uid=uid,
                input_ids_sha256=token_hash,
                generation=generation,
                answers=dict(big=dict(score=1), small=dict(score=0)),
            )
        )
        quarter.append(
            dict(
                uid=uid,
                variant="blocks-quarter",
                full_budget=True,
                scoring=dict(score=0.5),
                response=dict(
                    original_input_ids_sha256=token_hash,
                    generation=generation,
                    load_receipts=[dict(rank=r) for r in range(8)],
                ),
            )
        )
    return dict(items=jobs, plan_sha256="plan"), native, dict(complete=True, n=12, plan_sha256="plan", rows=quarter)


def test_pairs_exact_inputs_budgets_all_rank_controls():
    p, n, q = fixture()
    rows = controls(p, n, q)
    assert len(rows) == 12 and rows[0]["native_answers"]["big"]["score"] == 1
    assert rows[0]["quarter_score"]["score"] == 0.5


@pytest.mark.parametrize("problem", ["tokens", "budget", "rank", "incomplete"])
def test_rejects_unmatched_controls(problem):
    p, n, q = fixture()
    q = copy.deepcopy(q)
    if problem == "tokens":
        q["rows"][0]["response"]["original_input_ids_sha256"] = "other"
    if problem == "budget":
        q["rows"][0]["response"]["generation"]["max_tokens"] = 32
    if problem == "rank":
        q["rows"][0]["response"]["load_receipts"].pop()
    if problem == "incomplete":
        q["complete"] = False
    with pytest.raises(AssertionError):
        controls(p, n, q)
