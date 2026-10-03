from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path

import pytest


HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("coverage_data", HERE / "prepare_data.py")
assert spec is not None and spec.loader is not None
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
payload = json.loads((HERE / "cases-v1.json").read_text())
original = json.loads(
    (HERE.parent / "phi-granite-natural-pilot-v1/cases-v1.json").read_text()
)


def mutated(change):
    value = copy.deepcopy(payload)
    change(value)
    value["payload_sha256"] = module.canonical(
        {key: item for key, item in value.items() if key != "payload_sha256"}
    )
    return value


def test_frozen_payload_reuses_original_and_balances_new_cohorts():
    module.validate_payload(payload, original)
    module.validate_payload(payload)
    module.validate_payload(payload, original_order=original["training_order"])
    training = [row for row in payload["cases"] if row["study_split"] == "training"]
    validation = [
        row for row in payload["cases"] if row["study_split"] == "validation"
    ]
    original_training = [
        row for row in original["cases"] if row["study_split"] == "training"
    ]
    assert training[:128] == original_training
    assert len(training) == 2048 and len(validation) == 64
    assert len(payload["capture_reuse_ids"]) == 128
    assert len(payload["capture_required_ids"]) == 1984
    for bucket in module.BUCKETS:
        added = [
            row
            for row in training[128:]
            if row["prefix_bucket"] == bucket
        ]
        dev = [row for row in validation if row["prefix_bucket"] == bucket]
        assert {
            label: sum(
                row["granite_prefix_quantile_stratum"] == label for row in added
            )
            for label in module.STRATA
        } == {label: 240 for label in module.STRATA}
        assert {
            label: sum(row["granite_prefix_quantile_stratum"] == label for row in dev)
            for label in module.STRATA
        } == {label: 8 for label in module.STRATA}


def test_schedule_replays_original_first_then_shuffles_only_new_cases():
    order = payload["training_order"]
    assert [row["case_id"] for row in order[:128]] == [
        row["case_id"] for row in original["training_order"]
    ]
    assert [row["case_id"] for row in order[128:]] == [
        row["case_id"]
        for row in module.training_order([], payload["new_training_ids"])
    ]
    assert all(row["epoch"] == 1 for row in order)
    assert payload["runtime_seed"] == 2026100111
    assert payload["selection_seed"] == 2026100113


def test_all_new_articles_are_disjoint_from_recomputed_history():
    exposed = module.exposed_article_hashes(HERE.parent, HERE)
    fresh = payload["cases"][128:]
    assert not {row["article_sha256"] for row in fresh} & exposed
    assert payload["exposed_article_count_before_selection"] == len(exposed)
    assert payload["exposed_article_hashes_sha256"] == module.canonical(sorted(exposed))


def test_mislabeled_quartile_and_original_reuse_mutations_fail():
    value = mutated(
        lambda item: item["cases"][128].__setitem__(
            "granite_prefix_quantile_stratum",
            "q4"
            if item["cases"][128]["granite_prefix_quantile_stratum"] != "q4"
            else "q1",
        )
    )
    with pytest.raises(module.DataError, match="quartile"):
        module.validate_payload(value, original)
    value = mutated(lambda item: item["cases"][0].__setitem__("id", "changed"))
    with pytest.raises(module.DataError, match="original 128"):
        module.validate_payload(value, original)


def test_schedule_capture_and_wrong_source_mutations_fail():
    value = mutated(
        lambda item: item["training_order"].__setitem__(
            0, {**item["training_order"][0], "case_id": item["training_order"][1]["case_id"]}
        )
    )
    with pytest.raises(module.DataError, match="order"):
        module.validate_payload(value, original)
    value = mutated(lambda item: item["capture_required_ids"].pop())
    with pytest.raises(module.DataError, match="capture"):
        module.validate_payload(value, original)
    first = payload["validation_ids"][0]
    value = mutated(lambda item: item["wrong_source_ids"].__setitem__(first, first))
    with pytest.raises(module.DataError, match="wrong source"):
        module.validate_payload(value, original)


def test_standalone_replay_prefix_requires_exact_reuse_permutation():
    value = mutated(
        lambda item: item["training_order"].__setitem__(
            0, {**item["training_order"][0], "case_id": item["training_order"][1]["case_id"]}
        )
    )
    with pytest.raises(module.DataError, match="replay prefix"):
        module.validate_payload(value)


def test_external_replay_reference_rejects_reordered_prefix():
    value = copy.deepcopy(payload)
    value["training_order"][0], value["training_order"][1] = (
        value["training_order"][1],
        value["training_order"][0],
    )
    value["training_order"][0]["step"] = 1
    value["training_order"][1]["step"] = 2
    value["training_schedule"] = copy.deepcopy(value["training_order"])
    value["training_order_sha256"] = module.canonical(value["training_order"])
    value["training_schedule_sha256"] = module.canonical(value["training_schedule"])
    value["payload_sha256"] = module.canonical(
        {key: item for key, item in value.items() if key != "payload_sha256"}
    )
    with pytest.raises(module.DataError, match="training order"):
        module.validate_payload(value, original_order=original["training_order"])
