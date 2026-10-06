from copy import deepcopy
import importlib.util
import json
from pathlib import Path

import pytest


HERE = Path(__file__).resolve().parent
CAMPAIGN = HERE.parent.parent


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


subject = module("matched_fresh_compare", HERE / "compare_matched_fresh.py")
fixtures = module(
    "repeat_synthetic_fixtures",
    CAMPAIGN
    / "qwen-granite-repeat-pass-v1/evaluation-resource-contract-v1/test_compare_repeat_pass.py",
)


def measured():
    old_rows, old_cases = fixtures.measured()
    rows = {
        name: old_rows["dev"][previous]
        for name, previous in zip(
            subject.CANDIDATES, fixtures.subject.CANDIDATES, strict=True
        )
    }
    train = [
        {
            "id": f"train-{i}",
            "article_sha256": f"{i + 10000:064x}",
            "prefix_bucket": subject.BUCKETS[i // 480],
            "granite_prefix_quantile_stratum": subject.QUARTILES[(i // 120) % 4],
            "study_split": "training",
        }
        for i in range(960)
    ]
    return rows, old_cases["dev"], train


def test_frozen_relative_math_and_no_qualification():
    rows, dev, train = measured()
    before = deepcopy((rows, dev, train))
    result = subject.summarize(rows, dev, train)
    reference = subject._helper("gates").summarize(
        {
            "initialized_start": rows[subject.CANDIDATES[0]],
            "endpoint": rows[subject.CANDIDATES[1]],
        }
    )
    assert result["classification"] == "FRESH_COVERAGE_RELATIVE_EVIDENCE_SUPPORTED"
    assert result["relative_gates"] == reference["relative_gates"]
    assert (
        result["baseline_cumulative_updates"]
        == result["candidate_cumulative_updates"]
        == 2496
    )
    assert result["evaluation_rows"] == 128
    assert all(result[key] is False for key in subject.FLAGS)
    assert result["mechanism_identified"] is False
    assert result["intervention_includes_training_composition_and_order"] is True
    for bucket in subject.BUCKETS:
        metric = result["buckets"][bucket]
        assert metric["mean_kl_gain"] == pytest.approx(0.2)
        assert metric["relative_gates"] == reference["buckets"][bucket]["gates"]
        assert metric["paired_kl_improvements"] == 32
        assert not metric["absolute_references_by_candidate"][subject.CANDIDATES[1]][
            "mean_kl_at_most_0_02"
        ]
        assert all(q["paired_cases"] == 8 for q in result["quartiles"][bucket].values())
    assert before == (rows, dev, train)


def test_good_other_bucket_cannot_override_failed_bucket():
    rows, dev, train = measured()
    for row in rows[subject.CANDIDATES[1]][32:]:
        row["arms"]["mapped_correct_source"]["kl"] = 0.85
    assert (
        subject.summarize(rows, dev, train)["classification"]
        == "FRESH_COVERAGE_NOT_SUPPORTED"
    )


def test_natural_train_quartile_composition_has_no_gate():
    rows, dev, train = measured()
    for case in train:
        case["granite_prefix_quantile_stratum"] = "q4"
    result = subject.summarize(rows, dev, train)
    assert result["classification"] == "FRESH_COVERAGE_RELATIVE_EVIDENCE_SUPPORTED"
    assert result["training_composition"]["buckets"][subject.BUCKETS[0]] == {
        "q1": 0,
        "q2": 0,
        "q3": 0,
        "q4": 480,
    }


@pytest.mark.parametrize(
    "tamper",
    [
        "candidate",
        "order",
        "article",
        "target",
        "native",
        "parity",
        "nan",
        "flags",
        "train_scope",
        "train_count",
        "train_bucket",
        "overlap",
        "duplicate_train",
    ],
)
def test_invalid_evidence_rejected(tamper):
    rows, dev, train = measured()
    row = rows[subject.CANDIDATES[1]][0]
    if tamper == "candidate":
        rows["accepted_endpoint_01536"] = rows.pop(subject.CANDIDATES[0])
    elif tamper == "order":
        rows[subject.CANDIDATES[1]].reverse()
    elif tamper == "article":
        row["article_sha256"] = "f" * 64
    elif tamper == "target":
        row["arms"]["physical_source_zero"]["evidence"]["suffix_proof"][
            "target_ids"
        ] = [0] * 64
    elif tamper == "native":
        row["arms"]["native_cached"]["evidence"]["frozen_native_reference"][
            "sha256"
        ] = "a" * 64
    elif tamper == "parity":
        row["parity"]["argmax_matches"] = 63
    elif tamper == "nan":
        row["arms"]["seeded_untrained"]["kl"] = float("nan")
    elif tamper == "flags":
        row["quality_certified"] = True
    elif tamper == "train_scope":
        row["scope"] = "training_fit_diagnostic"
    elif tamper == "train_count":
        train.pop()
    elif tamper == "train_bucket":
        train[0]["prefix_bucket"] = subject.BUCKETS[1]
    elif tamper == "overlap":
        train[0]["article_sha256"] = dev[0]["article_sha256"]
    else:
        train[0] = deepcopy(train[1])
    with pytest.raises(ValueError):
        subject.summarize(rows, dev, train)


def test_actual_frozen_cohort_metadata_contract():
    data = json.loads((HERE.parent / "data-v1/cases-v1.json").read_bytes())
    cohort = subject._helper("validation")._cohort(data["validation_cases"])
    composition = subject._training_composition(data["training_cases"], cohort)
    assert composition["buckets"] == {
        "approximately-256": {"q1": 26, "q2": 109, "q3": 199, "q4": 146},
        "approximately-512": {"q1": 29, "q2": 186, "q3": 167, "q4": 98},
    }
