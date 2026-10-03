from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path
import sys

import pytest


HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("qwen_phi_layer_data", HERE / "prepare_data.py")
assert spec and spec.loader
data = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = data
spec.loader.exec_module(data)


def artifacts() -> tuple[dict, dict, set[str]]:
    payload = json.loads((HERE / "cases-v1.json").read_text())
    prior = json.loads((HERE.parent / "natural-scale-pilot-v1/cases-v1.json").read_text())
    excluded = set(json.loads((HERE / "exclusions-v1.json").read_text())["article_sha256s"])
    return payload, prior, excluded


def test_frozen_payload_validates() -> None:
    payload, prior, excluded = artifacts()
    data.validate(payload, prior, excluded)


def test_inventory_order_and_capture_reuse_are_exact() -> None:
    payload, prior, _excluded = artifacts()
    captures = json.loads((HERE / "training-captures-v1.json").read_text())
    assert payload["cases"][:2048] == [
        row for row in prior["cases"] if row["study_split"] == "training"
    ]
    assert payload["training_order"] == prior["training_order"]
    expected_initialization = [row["case_id"] for row in prior["training_order"][:16]]
    assert payload["initialization_ids"] == expected_initialization
    assert payload["initialization_ids_sha256"] == data.canonical(
        expected_initialization
    )
    assert payload["seed"] == data.RUNTIME_SEED
    assert payload["runtime_seed"] == data.RUNTIME_SEED
    assert payload["initialization_seed"] == data.INITIALIZATION_SEED
    assert payload["initialization_provenance"] == {
        "selection": "first_16_cases_in_frozen_training_schedule",
        "historical_initializer_replay": False,
        "outcome_blind": True,
    }
    assert payload["capture_reuse_ids"] == prior["training_ids"]
    assert list(captures) == sorted(prior["training_ids"])
    assert set(captures) == set(prior["training_ids"])


def test_dev_is_fresh_balanced_and_quartile_labels_recompute() -> None:
    payload, _prior, excluded = artifacts()
    rows = payload["cases"][2048:]
    assert not ({row["article_sha256"] for row in rows} & excluded)
    coverage = data.load(
        HERE.parent / "natural-pure-kl-coverage-v1/prepare_data.py",
        "qwen_phi_layer_test_coverage",
    )
    for bucket in coverage.BUCKETS:
        group = [row for row in rows if row["prefix_bucket"] == bucket]
        assert len(group) == 32
        assert {label: sum(row["phi_prefix_quantile_stratum"] == label for row in group)
                for label in coverage.STRATA} == {label: 8 for label in coverage.STRATA}
        assert all(
            row["phi_prefix_quantile_stratum"]
            == coverage.stratum(row, payload["phi_prefix_quartile_matching"])
            for row in group
        )


@pytest.mark.parametrize(
    "mutation",
    [
        "reorder_train",
        "reorder_initialization",
        "seed",
        "runtime_seed",
        "initialization_seed",
        "reuse_dev",
        "mislabel_quartile",
    ],
)
def test_hostile_payload_mutations_fail(mutation: str) -> None:
    payload, prior, excluded = artifacts()
    changed = copy.deepcopy(payload)
    if mutation == "reorder_train":
        changed["training_order"][0], changed["training_order"][1] = (
            changed["training_order"][1], changed["training_order"][0]
        )
    elif mutation == "reorder_initialization":
        changed["initialization_ids"][0], changed["initialization_ids"][1] = (
            changed["initialization_ids"][1],
            changed["initialization_ids"][0],
        )
    elif mutation == "seed":
        changed["seed"] = data.INITIALIZATION_SEED
    elif mutation == "runtime_seed":
        changed["runtime_seed"] = data.INITIALIZATION_SEED
    elif mutation == "initialization_seed":
        changed["initialization_seed"] = data.RUNTIME_SEED
    elif mutation == "reuse_dev":
        changed["cases"][2048]["article_sha256"] = next(iter(excluded))
    else:
        changed["cases"][2048]["phi_prefix_quantile_stratum"] = "q4"
    changed["payload_sha256"] = data.canonical(
        {key: value for key, value in changed.items() if key != "payload_sha256"}
    )
    with pytest.raises(ValueError):
        data.validate(changed, prior, excluded)
