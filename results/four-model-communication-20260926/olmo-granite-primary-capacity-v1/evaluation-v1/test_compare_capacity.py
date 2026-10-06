from copy import deepcopy
import importlib.util
from pathlib import Path

import pytest


HERE = Path(__file__).resolve().parent
CAMPAIGN = HERE.parents[1]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


subject = load("primary_capacity_comparison_test", HERE / "compare_capacity.py")
fixtures = load(
    "primary_capacity_comparison_synthetic_fixtures",
    CAMPAIGN
    / "olmo-granite-two-source-gate-v1/evaluation-v1/test_compare_two_source_gate.py",
)


def measured(**kwargs):
    previous, dev = fixtures.measurements(**kwargs)
    rows = {}
    for current, old in zip(
        subject.CANDIDATES, fixtures.module.CANDIDATES, strict=True
    ):
        rows[current] = previous[old]
        for row in rows[current]:
            row["candidate"] = current
    return rows, dev


def test_exact_predeclared_h_gates_replay_and_no_input_mutation():
    rows, dev = measured()
    before = deepcopy((rows, dev))
    result = subject.summarize(rows, dev)
    original_rows, original_dev = fixtures.measurements()
    old = fixtures.module.summarize(original_rows, original_dev)
    assert result["classification"] == "PRIMARY_CAPACITY_RELATIVE_EVIDENCE_ONLY"
    assert result["relative_gates"] == old["relative_gates"]
    assert result["absolute_targets"] == old["absolute_targets"]
    for bucket, observed in result["buckets"].items():
        for key in ("relative_gates", "relative_gates_passed", "paired_nll_wins"):
            assert observed[key] == old["buckets"][bucket][key]
    assert result["baseline_cumulative_updates"] == 2048
    assert result["candidate_cumulative_updates"] == 2048
    assert result["added_trainable_parameters"] == 47_185_920
    assert result["shared_starting_updates"] == 0
    assert result["added_optimizer_steps_each"] == 2048
    assert not any(result[key] for key in fixtures.module.FLAGS)
    assert result["mechanism_identified"] is False
    assert result["speedup_demonstrated"] is False
    assert "plan_sha256" not in result and "prospective_inputs_sha256" not in result
    assert before == (rows, dev)


def test_absolute_conjunction_does_not_qualify_route():
    rows, dev = measured(
        reference_nll=0.10, treatment_nll=0.01, reference_kl=0.03, treatment_kl=0.01
    )
    result = subject.summarize(rows, dev)
    assert result["classification"] == "PRIMARY_CAPACITY_ABSOLUTE_EVIDENCE_SUPPORTED"
    assert result["absolute_evidence_conjunction_passed"] is True
    assert not any(result[key] for key in fixtures.module.FLAGS)


def test_one_failed_bucket_cannot_be_overridden():
    rows, dev = measured()
    for row in rows[subject.CANDIDATES[1]][32:]:
        row["arms"]["mapped_correct_source"]["nll_delta"] = 0.11
    assert (
        subject.summarize(rows, dev)["classification"]
        == "PRIMARY_CAPACITY_INTERVENTION_NOT_SUPPORTED"
    )


@pytest.mark.parametrize("treatment,expected", [(0.0, False), (-0.01, True)])
def test_zero_control_requires_strictly_negative_treatment(treatment, expected):
    rows, dev = measured(reference_nll=0.0, treatment_nll=treatment)
    assert subject.summarize(rows, dev)["all_relative_gates_passed"] is expected


@pytest.mark.parametrize("tamper", ["order", "native", "zero", "nan", "flags"])
def test_invalid_paired_or_target_evidence_fails_closed(tamper):
    rows, dev = measured()
    row = rows[subject.CANDIDATES[1]][0]
    if tamper == "order":
        rows[subject.CANDIDATES[1]].reverse()
    elif tamper == "native":
        row["native_reference"]["sha256"] = "f" * 64
    elif tamper == "zero":
        row["arms"]["physical_source_zero"]["evidence"]["suffix_proof"][
            "target_ids"
        ] = [0] * 64
    elif tamper == "nan":
        row["arms"]["mapped_correct_source"]["kl"] = float("nan")
    else:
        row["quality_certified"] = True
    with pytest.raises(ValueError):
        subject.summarize(rows, dev)


def test_changed_reference_rejected_before_outcome_processing(tmp_path, monkeypatch):
    reference = tmp_path / "reference.py"
    reference.write_text("raise RuntimeError('must not execute')\n")
    monkeypatch.setattr(subject, "REFERENCE_PATH", reference)
    with pytest.raises(subject.ComparisonError, match="reference changed"):
        subject.summarize({}, [])
