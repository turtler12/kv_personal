import json

import pytest

from scripts.inkling_official_inventory import read, save
from scripts.inkling_official_native_merge import merge


def fixture(tmp_path):
    membership, rows = {}, []
    for task in range(13):
        for number in range(100):
            uid = f"task{task}:{number}"
            expected = dict(dataset=f"task{task}", original_input_ids_sha256=uid, model_revisions={"small":"mini-r","big":"small-r"}, generation={"max_tokens":2048})
            membership[uid] = expected
            rows.append(dict(uid=uid, dataset=expected["dataset"], mapper_digest="old-map", fixed_policy={"tail":64}, flags=["old-map-failure"],
                             answers={arm:dict(status="ok", score_status="scored", score=1., input_ids_sha256=uid,
                                               model_revision=expected["model_revisions"][arm], generation=expected["generation"])
                                      for arm in ("small","big")}))
    save(tmp_path/"membership.json", membership)
    (tmp_path/"baseline.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))
    return rows


def test_native_panel_is_complete_immutable_and_does_not_inherit_mapper_claims(tmp_path):
    fixture(tmp_path)
    args = tmp_path/"membership.json", tmp_path/"baseline.jsonl", [], tmp_path/"out"
    result = merge(*args)
    assert result["questions"] == 1300 and result["actual_native_answers"] == 2600
    first = json.loads((tmp_path/"out/paired.jsonl").read_text().splitlines()[0])
    assert not {"mapper_digest","fixed_policy","flags"}.intersection(first)
    assert set(first["answers"]) == {"small","big"}
    assert merge(*args)["paired_sha256"] == result["paired_sha256"]
    source = tmp_path/"out/paired.jsonl"
    source.write_text(source.read_text()+"\n")
    with pytest.raises(ValueError, match="frozen native panel changed"):
        merge(*args)


def test_native_panel_rejects_missing_uid_changed_generation_and_task(tmp_path):
    rows = fixture(tmp_path)
    baseline = tmp_path/"baseline.jsonl"
    args = tmp_path/"membership.json", baseline, [], tmp_path/"out"
    baseline.write_text("".join(json.dumps(r)+"\n" for r in rows[:-1]))
    with pytest.raises(ValueError, match="cover the frozen"):
        merge(*args)
    rows[0]["answers"]["small"]["generation"] = {"max_tokens":1}
    baseline.write_text("".join(json.dumps(r)+"\n" for r in rows))
    with pytest.raises(ValueError, match="protocol"):
        merge(*args)
    rows[0]["answers"]["small"]["generation"] = {"max_tokens":2048}
    rows[0]["dataset"] = "task1"
    baseline.write_text("".join(json.dumps(r)+"\n" for r in rows))
    with pytest.raises(ValueError, match="another benchmark"):
        merge(*args)
    assert len(read(tmp_path/"membership.json")) == 1300
