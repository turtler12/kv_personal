import copy
import importlib.util
from pathlib import Path
import random

import pytest


ROOT = Path(__file__).resolve().parent


def load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


NEW = load(ROOT / "compare_route.py", "new_route_comparator")
OLD = load(ROOT.parent / "phi-granite-pure-kl-coverage-v1/compare_generalization.py", "accepted_coverage_comparator")


def synthetic():
    result = {candidate: [] for candidate in NEW.CANDIDATES}
    for bucket in NEW.BUCKETS:
        for index in range(32):
            for candidate in NEW.CANDIDATES:
                result[candidate].append({
                    "case_id": f"{bucket}-{index}", "bucket": bucket,
                    "parity": {"passed": True},
                    "arms": {
                        "mapped_correct_source": {"kl": 1.0 if candidate == "initialized_start" else .8, "nll_delta": .1},
                        **{control: {"kl": 1.5, "nll_delta": .5} for control in NEW.CONTROLS},
                    },
                })
    return result


def old_rows(rows):
    converted = {}
    for old, new in (("starting_checkpoint", "initialized_start"), ("narrow_endpoint", "initialized_start"), ("coverage_endpoint", "endpoint")):
        converted[old] = copy.deepcopy(rows[new])
        for row in converted[old]:
            row["arms"]["shuffled_source"] = row["arms"].pop("within_bucket_wrong_source")
            row["arms"]["frozen_untrained_mapper"] = row["arms"].pop("seeded_untrained")
    return converted


@pytest.mark.parametrize("seed", range(10))
def test_pure_formulas_match_accepted_comparator(seed):
    rng = random.Random(seed)
    rows = synthetic()
    for row in rows["endpoint"]:
        row["arms"]["mapped_correct_source"]["kl"] = rng.uniform(.6, 1.1)
        row["arms"]["mapped_correct_source"]["nll_delta"] = rng.uniform(-.1, .4)
        row["parity"]["passed"] = rng.random() > .02
    actual = NEW.summarize(rows)
    reference = OLD.summarize_pair(old_rows(rows), "starting_checkpoint")
    assert actual["classification"] == reference["classification"].replace("PHI_GRANITE_COVERAGE_", "OLMO_GRANITE_ROUTE_")
    for bucket in NEW.BUCKETS:
        for key in ("gates", "mean_kl_gain", "paired_kl_improvements", "mean_nll_degradation", "large_nll_degradations", "cases_beating_all_controls", "absolute_endpoint_references"):
            assert actual["buckets"][bucket][key] == reference["buckets"][bucket][key]


def test_supported_relative_result_does_not_certify_absolute_quality():
    result = NEW.summarize(synthetic())
    assert result["classification"] == "OLMO_GRANITE_ROUTE_GENERALIZATION_SUPPORTED"
    assert all(result[k] is False for k in NEW.NON_QUALIFYING)
    for bucket in result["buckets"].values():
        assert not bucket["absolute_endpoint_references"]["mean_kl_at_most_0_02"]


def test_harmful_requires_kl_success_in_both_buckets():
    rows = synthetic()
    for row in rows["endpoint"]:
        row["arms"]["mapped_correct_source"]["nll_delta"] = .4
    assert NEW.summarize(rows)["classification"].endswith("HARMFUL_TRADEOFF")
    for row in rows["endpoint"][:32]:
        row["arms"]["mapped_correct_source"]["kl"] = 1.0
    assert NEW.summarize(rows)["classification"].endswith("NOT_SUPPORTED")


def test_one_control_metric_tie_prevents_same_case_control_win():
    rows = synthetic()
    for row in rows["endpoint"][:13]:
        row["arms"]["seeded_untrained"]["nll_delta"] = .1
    result = NEW.summarize(rows)
    assert result["buckets"][NEW.BUCKETS[0]]["cases_beating_all_controls"] == 19
    assert result["classification"].endswith("NOT_SUPPORTED")


@pytest.mark.parametrize("bad", [float("nan"), -1.1e-5, True])
def test_nonfinite_material_negative_and_boolean_kl_are_rejected(bad):
    rows = synthetic()
    rows["endpoint"][0]["arms"]["mapped_correct_source"]["kl"] = bad
    with pytest.raises(NEW.ComparisonError):
        NEW.summarize(rows)
