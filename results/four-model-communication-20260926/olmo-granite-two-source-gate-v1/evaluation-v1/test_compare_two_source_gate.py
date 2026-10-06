from __future__ import annotations

import copy
import importlib.util
from pathlib import Path
import sys
from typing import Any

import pytest


HERE = Path(__file__).resolve().parent
PATH = HERE / "compare_two_source_gate.py"
SPEC = importlib.util.spec_from_file_location("two_source_gate_comparator_tested", PATH)
assert SPEC is not None and SPEC.loader is not None
module = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = module
SPEC.loader.exec_module(module)


def cohort() -> list[dict[str, Any]]:
    rows = []
    index = 0
    for bucket in module.BUCKETS:
        for quartile in module.QUARTILES:
            for _ in range(8):
                target_ids = list(range(index, index + 64))
                rows.append(
                    {
                        "id": f"case-{index:02d}",
                        "article_sha256": f"{index + 1:064x}",
                        "prefix_bucket": bucket,
                        "granite_prefix_quantile_stratum": quartile,
                        "render_checks": {
                            "granite": {
                                "target_ids": {
                                    "count": 64,
                                    "sha256": module.canonical(target_ids),
                                }
                            }
                        },
                    }
                )
                index += 1
    return rows


def measurements(
    *,
    reference_nll: float = 0.20,
    treatment_nll: float = 0.08,
    reference_kl: float = 0.50,
    treatment_kl: float = 0.50,
) -> tuple[dict[str, list[dict[str, Any]]], list[dict[str, Any]]]:
    frozen = cohort()
    result: dict[str, list[dict[str, Any]]] = {label: [] for label in module.CANDIDATES}
    for label, nll, kl in (
        (module.CANDIDATES[0], reference_nll, reference_kl),
        (module.CANDIDATES[1], treatment_nll, treatment_kl),
    ):
        for index, case in enumerate(frozen):
            target_ids = list(range(index, index + 64))
            target = module.canonical([target_ids])
            arms = {}
            for arm in module.ARMS:
                is_mapped = arm in {"native_cached", "mapped_correct_source"}
                arms[arm] = {
                    "kl": kl if is_mapped else kl + 1.0,
                    "nll_delta": nll if is_mapped else nll + 1.0,
                    "evidence": {
                        "suffix_proof": {
                            "execution_kind": "cached_suffix",
                            "input_tokens": 64,
                            "prefix_tokens": 256,
                            "scored_tokens": 64,
                            "target_ids": target_ids,
                            "target_ids_sha256": target,
                        }
                    },
                }
            result[label].append(
                {
                    "candidate": label,
                    "case_id": case["id"],
                    "article_sha256": case["article_sha256"],
                    "bucket": case["prefix_bucket"],
                    "granite_prefix_quantile_stratum": case[
                        "granite_prefix_quantile_stratum"
                    ],
                    "native_reference": {
                        "path": f"/remote/native/{index:02d}.pt",
                        "bytes": 1024,
                        "sha256": f"{index + 200:064x}",
                    },
                    "parity": {
                        "passed": True,
                        "kl": 1e-8,
                        "nll_delta": 1e-7,
                        "argmax_matches": 64,
                    },
                    "arms": arms,
                    **module.FLAGS,
                }
            )
    return result, frozen


def test_relative_positive_and_absolute_descriptive_failure() -> None:
    rows, frozen = measurements()
    result = module.summarize(rows, frozen)
    assert result["classification"] == "TWO_SOURCE_GATE_RELATIVE_EVIDENCE_ONLY"
    assert result["all_relative_gates_passed"] is True
    assert result["absolute_evidence_conjunction_passed"] is False
    assert all(bucket["paired_nll_wins"] == 32 for bucket in result["buckets"].values())
    assert not any(result[key] for key in module.FLAGS)


def test_accepts_producer_flat_and_batched_target_digest_domains() -> None:
    rows, frozen = measurements()
    proof = rows[module.CANDIDATES[0]][0]["arms"]["mapped_correct_source"]["evidence"][
        "suffix_proof"
    ]
    flat = frozen[0]["render_checks"]["granite"]["target_ids"]["sha256"]
    assert flat == module.canonical(proof["target_ids"])
    assert proof["target_ids_sha256"] == module.canonical([proof["target_ids"]])
    assert flat != proof["target_ids_sha256"]
    assert module.summarize(rows, frozen)["execution_evidence_valid"] is True


def test_absolute_positive() -> None:
    rows, frozen = measurements(
        reference_nll=0.10, treatment_nll=0.01, reference_kl=0.03, treatment_kl=0.01
    )
    result = module.summarize(rows, frozen)
    assert result["classification"] == "TWO_SOURCE_GATE_ABSOLUTE_EVIDENCE_SUPPORTED"
    assert result["absolute_evidence_conjunction_passed"] is True


def test_negative_gate_result_is_not_invalid_execution() -> None:
    rows, frozen = measurements(reference_nll=0.10, treatment_nll=0.11)
    result = module.summarize(rows, frozen)
    assert result["execution_evidence_valid"] is True
    assert result["classification"] == "TWO_SOURCE_GATE_INTERVENTION_NOT_SUPPORTED"
    assert result["all_relative_gates_passed"] is False


def test_zero_reference_requires_strictly_negative_treatment() -> None:
    rows, frozen = measurements(reference_nll=0.0, treatment_nll=0.0)
    assert module.summarize(rows, frozen)["all_relative_gates_passed"] is False
    rows, frozen = measurements(reference_nll=0.0, treatment_nll=-0.01)
    assert module.summarize(rows, frozen)["all_relative_gates_passed"] is True


@pytest.mark.parametrize(
    "tamper",
    ["metadata", "arms", "tokens", "target_order", "target_digest", "cohort"],
)
def test_metadata_arms_tokens_and_cohort_tamper_rejected(tamper: str) -> None:
    rows, frozen = measurements()
    if tamper == "metadata":
        rows[module.CANDIDATES[1]][0]["article_sha256"] = "f" * 64
    elif tamper == "arms":
        rows[module.CANDIDATES[1]][0]["arms"].pop("physical_source_zero")
    elif tamper == "tokens":
        rows[module.CANDIDATES[1]][0]["arms"]["mapped_correct_source"]["evidence"][
            "suffix_proof"
        ]["scored_tokens"] = 63
    elif tamper == "target_order":
        proof = rows[module.CANDIDATES[1]][0]["arms"]["mapped_correct_source"][
            "evidence"
        ]["suffix_proof"]
        proof["target_ids"] = list(reversed(proof["target_ids"]))
        proof["target_ids_sha256"] = module.canonical([proof["target_ids"]])
    elif tamper == "target_digest":
        proof = rows[module.CANDIDATES[1]][0]["arms"]["mapped_correct_source"][
            "evidence"
        ]["suffix_proof"]
        proof["target_ids_sha256"] = module.canonical(proof["target_ids"])
    else:
        frozen[0]["granite_prefix_quantile_stratum"] = "q2"
    with pytest.raises(module.ComparisonError):
        module.summarize(rows, frozen)


def test_native_parity_failure_is_invalid_not_a_frozen_gate_failure() -> None:
    rows, frozen = measurements()
    rows[module.CANDIDATES[0]][0]["parity"]["passed"] = False
    with pytest.raises(module.ComparisonError, match="execution evidence is invalid"):
        module.summarize(rows, frozen)


def test_candidates_must_share_exact_native_reference() -> None:
    rows, frozen = measurements()
    changed = copy.deepcopy(rows)
    changed[module.CANDIDATES[1]][0]["native_reference"]["sha256"] = "f" * 64
    with pytest.raises(module.ComparisonError, match="share native references"):
        module.summarize(changed, frozen)


def test_fixed_contemporary_labels_and_plan_bindings() -> None:
    rows, frozen = measurements()
    result = module.summarize(rows, frozen)
    assert module.CANDIDATES == (
        "contemporaneous_primary_pure_kl",
        "two_source_scalar_gate_pure_kl",
    )
    assert (
        result["plan_sha256"]
        == "658ac801300392103fcc6450eb878397c0bf692919ff73f557957867e8613368"
    )
    assert (
        result["prospective_inputs_sha256"]
        == "04903ac0fecb4d0c79d4310a8768465e662bdf6784c52e596f2e2c1b1162b8c1"
    )
    assert result["sequential_arm_order_confounding_retained"] is True
    assert result["causal_mediation_claim_allowed"] is False


def test_one_bucket_failure_cannot_be_overridden_by_other_bucket() -> None:
    rows, frozen = measurements()
    for row in rows[module.CANDIDATES[1]][32:]:
        row["arms"]["mapped_correct_source"]["nll_delta"] = 0.15
    result = module.summarize(rows, frozen)
    assert result["buckets"][module.BUCKETS[0]]["relative_gates_passed"] is True
    assert result["buckets"][module.BUCKETS[1]]["relative_gates_passed"] is False
    assert result["all_relative_gates_passed"] is False


def test_control_gate_counts_joint_strict_wins_per_case() -> None:
    rows, frozen = measurements()
    treatment = rows[module.CANDIDATES[1]]
    # Two distinct cases each fail a different metric/control by an exact tie.
    for i, control, metric in (
        (0, module.CONTROLS[0], "kl"),
        (1, module.CONTROLS[2], "nll_delta"),
    ):
        treatment[i]["arms"][control][metric] = treatment[i]["arms"][
            "mapped_correct_source"
        ][metric]
    bucket = module.summarize(rows, frozen)["buckets"][module.BUCKETS[0]]
    assert bucket["cases_beating_all_controls"] == 30
    assert bucket["relative_gates"]["beats_all_source_controls"] is False


@pytest.mark.parametrize(
    "reference,treatment,passed",
    [
        (0.125, 0.10, False),
        (-0.125, -0.15, False),
        (0.125, 0.099, True),
        (-0.125, -0.151, True),
    ],
)
def test_relative_gain_uses_absolute_reference_without_relaxing_float_boundary(
    reference: float, treatment: float, passed: bool
) -> None:
    # Direct frozen floating arithmetic is retained; no outcome-dependent epsilon.
    assert module._nll_gain_pass(reference, treatment) is passed


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), True])
def test_nonfinite_or_boolean_metrics_rejected(bad: Any) -> None:
    rows, frozen = measurements()
    rows[module.CANDIDATES[1]][0]["arms"]["mapped_correct_source"]["kl"] = bad
    with pytest.raises(module.ComparisonError):
        module.summarize(rows, frozen)
