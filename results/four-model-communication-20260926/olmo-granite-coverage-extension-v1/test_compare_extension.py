"""Lock exact frozen truth-table behavior for the two endpoint comparison."""

from __future__ import annotations

from copy import deepcopy
import importlib.util
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location(
    "extension_comparator_test", Path(__file__).with_name("compare_extension.py")
)
assert SPEC and SPEC.loader
module = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(module)


def rows(*, extended_kl=0.8, extended_nll=0.1, controls=2.0):
    values = {}
    for name, kl, nll in [
        ("current_endpoint", 1.0, 0.2),
        ("extended_endpoint", extended_kl, extended_nll),
    ]:
        values[name] = [
            {
                "case_id": f"{bucket}-{index}",
                "bucket": bucket,
                "parity": {"passed": True},
                "arms": {
                    "mapped_correct_source": {"kl": kl, "nll_delta": nll},
                    **{
                        key: {"kl": controls, "nll_delta": controls}
                        for key in (
                            "physical_source_zero",
                            "within_bucket_wrong_source",
                            "seeded_untrained",
                        )
                    },
                },
            }
            for bucket in ("approximately-256", "approximately-512")
            for index in range(32)
        ]
    return values


@pytest.mark.parametrize(
    "kwargs,classification",
    [
        ({}, "SUPPORTED"),
        ({"extended_kl": 1.1}, "NOT_SUPPORTED"),
        ({"controls": 0.0}, "NOT_SUPPORTED"),
        ({"extended_nll": 0.4}, "HARMFUL_TRADEOFF"),
        ({"extended_nll": 0.4, "controls": 0.0}, "HARMFUL_TRADEOFF"),
    ],
)
def test_exact_reference_arithmetic_and_truth_table(kwargs, classification):
    measured = rows(**kwargs)
    snapshot = deepcopy(measured)
    result = module.summarize(measured)
    reference = module.reference_comparator().summarize(
        {old: measured[new] for old, new in module.ALIASES.items()}
    )
    assert (
        result["classification"] == "OLMO_GRANITE_COVERAGE_EXTENSION_" + classification
    )
    assert result["relative_gates"] == reference["relative_gates"]
    for name, bucket in result["buckets"].items():
        assert bucket["gates"] == reference["buckets"][name]["gates"]
        assert set(bucket["candidates"]) == set(module.CANDIDATES)
    assert all(
        result[key] is False for key in module.reference_comparator().NON_QUALIFYING
    )
    assert (
        result["baseline"] == "current_endpoint"
        and result["baseline_cumulative_updates"] == 2048
    )
    assert measured == snapshot


@pytest.mark.parametrize(
    "mutation",
    [
        "native_parity",
        "nonfinite_control",
        "wrong_order",
        "initialized_instead_of_current",
    ],
)
def test_invalid_execution_or_wrong_primary_comparison_has_no_verdict(mutation):
    measured = rows()
    if mutation == "native_parity":
        measured["extended_endpoint"][0]["parity"]["passed"] = False
    elif mutation == "nonfinite_control":
        measured["extended_endpoint"][0]["arms"]["seeded_untrained"]["kl"] = float(
            "nan"
        )
    elif mutation == "wrong_order":
        measured["current_endpoint"].reverse()
    else:
        measured["initialized_start"] = measured.pop("current_endpoint")
    with pytest.raises(ValueError):
        module.summarize(measured)
