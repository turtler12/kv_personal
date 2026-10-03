import copy
import importlib.util
import json
from pathlib import Path
import pytest

H = Path(__file__).parent
s = importlib.util.spec_from_file_location("d", H / "prepare_data.py")
assert s and s.loader
m = importlib.util.module_from_spec(s)
s.loader.exec_module(m)
v = json.loads((H / "cases-v1.json").read_text())


def test_inventory_schedule_and_quartiles():
    m.validate_payload(v)
    assert (
        v["updates"] == 8192
        and v["epochs"] == 4
        and len(v["training_schedule"]) == 8192
    )
    assert [x["case_id"] for x in v["training_schedule"][:2048]] == [
        x["case_id"] for x in v["training_order"]
    ]
    for b in ("approximately-256", "approximately-512"):
        rows = [
            x
            for x in v["cases"]
            if x["study_split"] == "validation" and x["prefix_bucket"] == b
        ]
        assert len(rows) == 32 and {
            q: sum(x["phi_prefix_quantile_stratum"] == q for x in rows)
            for q in (1, 2, 3, 4)
        } == {q: 8 for q in (1, 2, 3, 4)}


def test_mutations_fail():
    x = copy.deepcopy(v)
    x["training_schedule"][0]["case_id"] = "bad"
    x["payload_sha256"] = m.canonical(
        {k: z for k, z in x.items() if k != "payload_sha256"}
    )
    with pytest.raises(ValueError):
        m.validate_payload(x)
