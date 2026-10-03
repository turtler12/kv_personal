import importlib.util
import json
from pathlib import Path
import pytest

H = Path(__file__).parent
s = importlib.util.spec_from_file_location(
    "v2", H / "verify_remote_completion_repair_v2.py"
)
assert s and s.loader
m = importlib.util.module_from_spec(s)
s.loader.exec_module(m)


def validate(before, after):
    if (
        not isinstance(before, list)
        or len(before) != 2
        or not all(isinstance(x, dict) and x.get("finite") is True for x in before)
    ):
        raise ValueError
    if before != after:
        raise ValueError


def test_real_retrieved_evaluation_manifests_are_two_finite_rows():
    r = H / "retrieved-v1/gh200/run-v1/recipient/evaluation/starting_checkpoint"
    before = json.loads((r / "adapter-before.json").read_text())
    after = json.loads((r / "adapter-after.json").read_text())
    validate(before, after)
    code = m._remote_code(
        {"output_root": "/x", "code": {"driver": {"path": "/c/pilot_driver.py"}}},
        ["python"],
    )
    assert (
        "array(evaluation/'adapter-before.json')==array(evaluation/'adapter-after.json')"
        in code
    )


def test_nonlist_or_mutated_after_rejected():
    with pytest.raises(ValueError):
        validate({}, {})
    r = H / "retrieved-v1/gh200/run-v1/recipient/evaluation/starting_checkpoint"
    before = json.loads((r / "adapter-before.json").read_text())
    after = json.loads(json.dumps(before))
    after[0]["finite"] = False
    with pytest.raises(ValueError):
        validate(before, after)
