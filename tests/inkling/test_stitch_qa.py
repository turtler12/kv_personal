import copy
import json

import pytest
import torch

from scripts import inkling_stitch_qa as qa
from scripts import inkling_stitch_qa_run as runner


def test_four_case_plan_preserves_original_ids_question_budget_and_heading(monkeypatch):
    items = []
    for i, uid in enumerate(qa.UIDS):
        ids = list(range(2200 + i))
        boundary = dict(
            input_ids=ids,
            input_ids_sha256=qa.digest(ids),
            native_head_tokens=12,
            mapped_context_tokens=2100,
            native_suffix_tokens=len(ids) - 2112,
        )
        items.append(
            qa.pilot._job(
                uid,
                boundary,
                dict(max_tokens=2048, temperature=0, seed=42),
                item_id=uid,
                messages=[dict(role="user", content="original")],
            )
        )
    original = qa.pilot.freeze_plan(dict(kind="quality", items=items, quality=dict(gold="must not propagate")))
    monkeypatch.setattr(qa, "ORIGINAL_PLAN", original["plan_sha256"])
    plan = qa.make_plan(original)
    assert "quality" not in plan and "gold" not in json.dumps(plan)
    for expected, actual in zip(original["items"], plan["items"], strict=True):
        assert expected["boundary"]["input_ids"] == actual["boundary"]["input_ids"]
        assert expected["generation"] == actual["generation"] and expected["messages"] == actual["messages"]
        assert actual["boundary"]["native_head_tokens"] == 0 and actual["prefix_length"] == 2048
        assert actual["boundary"]["native_suffix_tokens"] == len(expected["boundary"]["input_ids"]) - 2048
        assert actual["original_boundary"] == expected["boundary"]


def test_pairwise_lower_equality_checks_all_six_groups_and_offsets():
    states = [
        dict(
            kv_start=1, conv_start=2, groups={key: torch.tensor([float(i)], dtype=torch.bfloat16) for key in qa.STATES}
        )
        for i in range(48)
    ]
    lower = dict(states=states)
    learned = copy.deepcopy(lower)
    learned["states"][40]["groups"][qa.STATES[0]].zero_()
    assert qa.lower_equal(lower, learned) == 36 * 6
    learned["states"][35]["groups"][qa.STATES[4]].zero_()
    with pytest.raises(ValueError, match="lower36"):
        qa.lower_equal(lower, learned)


def test_incomplete_base_screen_never_gets_gpu(tmp_path, monkeypatch):
    learned = tmp_path / "learned"
    learned.mkdir()
    (learned / "small-outcome.json").write_text('{"exit_code":1}')
    monkeypatch.setattr(runner, "container", lambda *a: pytest.fail("model before successful base screen"))
    monkeypatch.setattr(runner, "acquire", lambda *a: pytest.fail("GPU lease before base screen"))
    with pytest.raises(ValueError, match="base functional"):
        runner.run(dict(root=str(tmp_path / "run"), learned=str(learned), wait_seconds=2))


def test_mirror_keeps_json_proof_not_tensors_and_rejects_answer_mutation(tmp_path):
    root = tmp_path / "run"
    answers = root / "responses/whole-ridge"
    answers.mkdir(parents=True)
    (answers / "case.json").write_text('{"real":true}')
    (root / "large.pt").write_bytes(b"not copied")
    mirror = tmp_path / "mirror"
    runner.copy_json(root, mirror)
    assert not (mirror / "large.pt").exists()
    (answers / "case.json").write_text('{"real":false}')
    with pytest.raises(ValueError, match="immutable QA mirror"):
        runner.copy_json(root, mirror)
