from __future__ import annotations
import copy
import importlib.util
import json
from pathlib import Path
import pytest

HERE = Path(__file__).parent
s = importlib.util.spec_from_file_location("hgen_data", HERE / "prepare_data.py")
assert s and s.loader
m = importlib.util.module_from_spec(s)
s.loader.exec_module(m)
payload = json.loads((HERE / "cases-v1.json").read_text())
original = json.loads(
    (HERE.parent / "phi-granite-natural-pilot-v1/cases-v1.json").read_text()
)


def test_frozen_payload_reuses_exact_train_and_balances_fresh_dev():
    m.validate_payload(payload, original)
    train = [x for x in payload["cases"] if x["study_split"] == "training"]
    dev = [x for x in payload["cases"] if x["study_split"] == "validation"]
    assert train == [x for x in original["cases"] if x["study_split"] == "training"]
    assert len(dev) == 64 and len({x["article_sha256"] for x in dev}) == 64
    assert len(payload["training_schedule"]) == 2048
    for bucket in m.BUCKETS:
        rows = [x for x in dev if x["prefix_bucket"] == bucket]
        assert {
            q: sum(x["granite_prefix_quantile_stratum"] == q for x in rows)
            for q in ("q1", "q2", "q3", "q4")
        } == {q: 8 for q in ("q1", "q2", "q3", "q4")}


def test_schedule_is_sixteen_exact_original_repetitions():
    ids = [x["case_id"] for x in original["training_order"]]
    for epoch in range(16):
        rows = payload["training_schedule"][epoch * 128 : (epoch + 1) * 128]
        assert [x["case_id"] for x in rows] == ids and {x["epoch"] for x in rows} == {
            epoch + 1
        }


def mutate(change):
    value = copy.deepcopy(payload)
    change(value)
    value["payload_sha256"] = m.canonical(
        {k: v for k, v in value.items() if k != "payload_sha256"}
    )
    return value


def test_mislabeled_quartile_rejected():
    value = mutate(
        lambda x: x["cases"][128].__setitem__(
            "granite_prefix_quantile_stratum",
            "q4"
            if x["cases"][128]["granite_prefix_quantile_stratum"] != "q4"
            else "q1",
        )
    )
    with pytest.raises(ValueError, match="quartile"):
        m.validate_payload(value, original)


def test_train_or_wrong_source_mutation_rejected():
    value = mutate(lambda x: x["cases"][0].__setitem__("id", "changed"))
    with pytest.raises(ValueError, match="TRAIN"):
        m.validate_payload(value, original)
    value = mutate(
        lambda x: x["wrong_source_ids"].__setitem__(
            x["validation_ids"][0], x["validation_ids"][0]
        )
    )
    with pytest.raises(ValueError, match="wrong source"):
        m.validate_payload(value, original)


def test_history_includes_original_and_active_gh():
    assert len(payload["historical_bindings"]) == 2
    assert len({x["sha256"] for x in payload["historical_bindings"]}) == 2
    assert (
        payload["exposed_article_count_before_selection"] > 0
        and not payload["outcomes_inspected"]
    )


def test_fresh_dev_is_disjoint_from_recomputed_history():
    exposed = m.exposed_article_hashes(HERE.parent, HERE)
    articles = {
        row["article_sha256"]
        for row in payload["cases"]
        if row["study_split"] == "validation"
    }
    assert not articles & exposed
    assert payload["exposed_article_count_before_selection"] == len(exposed)
    assert payload["exposed_article_hashes_sha256"] == m.canonical(sorted(exposed))
