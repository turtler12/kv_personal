from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys

import pytest


ROOT = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location(
    "supervised_init_data", ROOT / "prepare_data.py"
)
assert spec is not None and spec.loader is not None
data = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = data
spec.loader.exec_module(data)


@pytest.fixture
def cohort():
    prior = json.loads(
        (ROOT.parent / "natural-scale-pilot-v1/cases-v1.json").read_text()
    )
    payload = json.loads((ROOT / "cases-v1.json").read_text())
    return payload, prior


def test_reuses_exact_training_and_initializer(cohort):
    payload, prior = cohort
    data.validate(payload, prior, set())
    payload["training_order"] = list(reversed(payload["training_order"]))
    with pytest.raises(ValueError, match="TRAIN schedule changed"):
        data.validate(payload, prior, set())


def test_rejects_previously_exposed_dev_article(cohort):
    payload, prior = cohort
    exposed = payload["cases"][2048]["article_sha256"]
    with pytest.raises(ValueError, match="overlaps historical exposure"):
        data.validate(payload, prior, {exposed})


def test_rejects_unregistered_arm_or_selection_seed(cohort):
    payload, prior = cohort
    payload["new_training_arms"].append("primary_monotone")
    with pytest.raises(ValueError, match="arm contract"):
        data.validate(payload, prior, set())
    payload["new_training_arms"] = ["supervised_reduced_rank"]
    payload["selection_seed"] += 1
    with pytest.raises(ValueError, match="selection seed"):
        data.validate(payload, prior, set())


def test_rejects_seed_and_quartile_corruption(cohort):
    payload, prior = cohort
    payload["runtime_seed"] += 1
    with pytest.raises(ValueError, match="runtime seed"):
        data.validate(payload, prior, set())
    payload = json.loads((ROOT / "cases-v1.json").read_text())
    payload["cases"][2048]["phi_prefix_quantile_stratum"] = "q4"
    with pytest.raises(ValueError, match="quartile balance"):
        data.validate(payload, prior, set())
