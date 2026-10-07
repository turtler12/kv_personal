from __future__ import annotations

import copy
import hashlib
import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent
NORM = ROOT.parent / "qwen-granite-input-normalization-diagnostic-v1"


def load(path):
    spec = importlib.util.spec_from_file_location(path.stem + "_screen_test", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


SCREEN = load(ROOT / "summarize_screen.py")
REFERENCE = load(NORM / "summarize_normalization.py")
FIXTURES = load(NORM / "test_summarize_normalization.py")


def rows():
    result = FIXTURES.rows()
    for index, row in enumerate(result):
        row["arms"] = row["arms"][:2]
        for arm_index, (arm, item) in enumerate(
            zip(SCREEN.ARMS, row["arms"], strict=True)
        ):
            multiplier = arm_index + 1
            item["arm"] = arm
            item["metric_rows"] = FIXTURES.metric_rows(float(multiplier), index)
            item["mapped"] = FIXTURES.evidence(
                0.25 * multiplier, 0.125 * multiplier, zero=False
            )
    return result


def summarize(value):
    return SCREEN.summarize(value, reference=REFERENCE)


def test_exact_boundary_accepts_numerics_without_authorizing_training():
    assert (
        hashlib.sha256((NORM / "summarize_normalization.py").read_bytes()).hexdigest()
        == SCREEN.REFERENCE_SHA256
    )
    value = summarize(rows())
    assert value["cases"] == 32 and value["arm_case_rows"] == 64
    assert value["metric_rows"] == 5120 and value["numerical_screen_passed"]
    assert not value["training_authorized_by_summary"]
    assert value["full_execution_and_physical_closure_validation_required"]
    assert all(value[key] is False for key in SCREEN.FLAGS)
    for bucket in SCREEN.BUCKETS:
        b = value["buckets"][bucket]
        assert all(b["numerical_gates"].values())
        assert b["arms"][SCREEN.ARMS[0]]["mean_case_cache_error"] == 1
        assert b["arms"][SCREEN.ARMS[1]]["pooled_cache_error"] == 2
        assert b["paired_contrast"]["mapped"]["kl_mean_difference"] == 0.25


@pytest.mark.parametrize("which", ["kl", "nll", "cache"])
def test_one_bucket_failure_blocks_the_whole_numeric_screen(which):
    value = rows()
    for i, row in enumerate(value[16:], start=16):
        item = row["arms"][1]
        if which == "kl":
            item["mapped"] = FIXTURES.evidence(0.501, 0.25, zero=False)
        elif which == "nll":
            item["mapped"] = FIXTURES.evidence(0.5, 0.251, zero=False)
        else:
            item["metric_rows"] = FIXTURES.metric_rows(2.001, i)
    summary = summarize(value)
    assert summary["buckets"][SCREEN.BUCKETS[0]]["numerical_gates_passed"]
    assert not summary["buckets"][SCREEN.BUCKETS[1]]["numerical_gates_passed"]
    assert not summary["numerical_screen_passed"]


@pytest.mark.parametrize(
    "baseline,candidate,passed",
    [
        (0, 0, True),
        (0, -0.1, False),
        (0, 0.1, False),
        (-0.1, -0.2, False),
        (0.125, -0.1, True),
    ],
)
def test_nll_nonpositive_denominator_contract(baseline, candidate, passed):
    value = rows()
    for row in value:
        for item, gap in zip(row["arms"], (baseline, candidate), strict=True):
            item["mapped"] = FIXTURES.evidence(0.25, gap, zero=False)
    summary = summarize(value)
    assert summary["numerical_screen_passed"] is passed


@pytest.mark.parametrize(
    "attack",
    [
        "missing",
        "duplicate",
        "article",
        "arms",
        "domain",
        "sst",
        "parity",
        "nan",
        "promote",
        "control",
        "arithmetic",
    ],
)
def test_invalid_evidence_rejected(attack):
    value = rows()
    if attack == "missing":
        value.pop()
    elif attack == "duplicate":
        value[1] = copy.deepcopy(value[0])
    elif attack == "article":
        value[1]["article_sha256"] = value[0]["article_sha256"]
    elif attack == "arms":
        value[0]["arms"].reverse()
    elif attack == "domain":
        value[0]["arms"][1]["mapped"]["metrics"]["target_ids_sha256"] = "b" * 64
    elif attack == "sst":
        metric = value[0]["arms"][1]["metric_rows"][0]
        metric["sst"] *= 2
        metric["normalized_error"] = metric["sse"] / metric["sst"]
    elif attack == "parity":
        value[0]["native"]["parity"]["argmax_matches"] = 63
    elif attack == "nan":
        value[0]["arms"][1]["mapped"]["metrics"]["kl_native_to_arm"] = float("nan")
    elif attack == "promote":
        value[0]["quality_certified"] = True
    elif attack == "control":
        value[0]["arms"][1]["wrong_source_rerun"] = True
    else:
        value[0]["arms"][1]["mapped"]["metrics"]["nll_delta"] += 0.1
    with pytest.raises(
        (SCREEN.ScreenSummaryError, REFERENCE.NormalizationSummaryError)
    ):
        summarize(value)
