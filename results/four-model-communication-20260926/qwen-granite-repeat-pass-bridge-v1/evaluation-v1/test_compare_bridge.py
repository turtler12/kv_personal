from __future__ import annotations

from copy import deepcopy
import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fixture():
    subject = load("bridge_subject", ROOT / "compare_bridge.py")
    previous = load("previous_synthetic_fixture", subject.PRIOR.parent / "test_compare_repeat_pass.py")
    rows, cases = previous.measured()
    accepted = previous.subject.summarize(rows, cases)["scopes"]["dev"]
    bridge_rows = deepcopy(rows["dev"])
    bridge_rows[subject.LABELS[0]] = deepcopy(bridge_rows[subject.LABELS[1]])
    for row in bridge_rows[subject.LABELS[0]]:
        row["arms"]["mapped_correct_source"].update(kl=1.05, nll_delta=0.25)
    return subject, bridge_rows, cases["dev"], accepted


def test_three_checkpoint_arithmetic_preserves_repeat_and_inputs():
    m, rows, cases, accepted = fixture()
    before = deepcopy((rows, cases, accepted))
    result = m.summarize(rows, cases, accepted)
    assert result["comparisons"]["steps_1536_to_2496"] == accepted
    assert result["accepted_repeat_replayed_exactly"] is True
    assert result["classification"] == "BRIDGE_DIAGNOSTIC_COMPLETE_UNQUALIFIED"
    for bucket, value in result["descriptive_interval_contrast"].items():
        assert value["mean_kl_gain_576_to_1536"] == pytest.approx(0.25)
        assert value["mean_kl_gain_1536_to_2496"] == pytest.approx(0.2)
        assert value["difference_between_interval_gains"] == pytest.approx(0.05)
        bridge = result["comparisons"]["steps_576_to_1536"]
        assert bridge["buckets"][bucket]["all_relative_gates_passed"] is True
        assert set(bridge["buckets"][bucket]["candidates"]) == set(m.LABELS[:2])
        assert all(q["paired_cases"] == 8 for q in bridge["quartiles"][bucket].values())
    assert all(result[key] is False for key in m.FLAGS)
    assert (rows, cases, accepted) == before


@pytest.mark.parametrize("tamper", ["old_metric", "old_summary", "new_native", "new_target", "new_order", "new_nan", "qualify", "extra_candidate"])
def test_changed_evidence_cannot_form_bridge(tamper):
    m, rows, cases, accepted = fixture()
    new = rows[m.LABELS[0]][0]
    if tamper == "old_metric":
        rows[m.LABELS[1]][0]["arms"]["mapped_correct_source"]["kl"] += 0.01
    elif tamper == "old_summary":
        accepted["classification"] = "invented"
    elif tamper == "new_native":
        new["arms"]["native_cached"]["evidence"]["frozen_native_reference"]["sha256"] = "f" * 64
    elif tamper == "new_target":
        new["arms"]["mapped_correct_source"]["evidence"]["suffix_proof"]["target_ids"][0] += 1
    elif tamper == "new_order":
        rows[m.LABELS[0]][:2] = reversed(rows[m.LABELS[0]][:2])
    elif tamper == "new_nan":
        new["arms"]["mapped_correct_source"]["kl"] = float("nan")
    elif tamper == "qualify":
        new["quality_certified"] = True
    else:
        rows["extra"] = rows[m.LABELS[0]]
    with pytest.raises(ValueError):
        m.summarize(rows, cases, accepted)


def test_absolute_gain_threshold_and_bucket_failure_cannot_be_overridden():
    m, rows, cases, accepted = fixture()
    for row in rows[m.LABELS[0]][:32]:
        row["arms"]["mapped_correct_source"]["kl"] = 0.85
    result = m.summarize(rows, cases, accepted)
    bridge = result["comparisons"]["steps_576_to_1536"]
    assert result["relative_gates"]["minimum_mean_kl_gain"] == 0.1
    assert bridge["buckets"]["approximately-256"]["relative_gates"]["mean_kl_gain"] is False
    assert bridge["buckets"]["approximately-512"]["all_relative_gates_passed"] is True
    assert bridge["classification"] == "BRIDGE_RELATIVE_GATES_FAILED"
    assert all(result[key] is False for key in m.FLAGS)
