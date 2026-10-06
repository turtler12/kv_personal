"""Scientific and hostile tests for the pure TRAIN-fit comparator."""

from __future__ import annotations

from copy import deepcopy
import importlib.util
from pathlib import Path

import pytest


SPEC = importlib.util.spec_from_file_location(
    "train_fit_comparator_test", Path(__file__).with_name("compare_train_fit.py")
)
assert SPEC and SPEC.loader
subject = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(subject)


def measured(*, extended_kl: float = 0.7, extended_nll: float = 0.1, controls: float = 2.0):
    result = {}
    for candidate, kl, nll in (
        ("current_endpoint_00576", 0.9, 0.12),
        ("extended_endpoint_01536", extended_kl, extended_nll),
    ):
        rows = []
        for bucket in subject.BUCKETS:
            for quartile in subject.QUARTILES:
                for index in range(8):
                    arms = {
                        arm: {
                            "kl": kl if arm == "mapped_correct_source" else controls,
                            "nll_delta": nll if arm == "mapped_correct_source" else controls,
                            "evidence": {"arm": arm},
                        }
                        for arm in subject.ARMS
                    }
                    rows.append(
                        {
                            "case_id": f"{bucket}-{quartile}-{index}",
                            "article_sha256": f"article-{bucket}-{quartile}-{index}",
                            "bucket": bucket,
                            "granite_prefix_quantile_stratum": quartile,
                            "scope": "training_fit_diagnostic",
                            "selection": {
                                "case_id": f"{bucket}-{quartile}-{index}",
                                "article_sha256": f"article-{bucket}-{quartile}-{index}",
                                "prefix_bucket": bucket,
                                "granite_prefix_quantile_stratum": quartile,
                                "stratum_hash_rank": index + 1,
                                "selection_hash": f"selection-{index}",
                                "original_training_step": index + 1,
                                "corpus_source_file_sha256": {"file": "hash"},
                                "case_record_sha256": "c" * 64,
                                "render_checks": {"qwen3": {}, "granite": {}},
                                "wrong_source_case_id": f"donor-{bucket}-{quartile}-{index}",
                                "wrong_source_article_sha256": f"donor-article-{bucket}-{quartile}-{index}",
                            },
                            "parity": {
                                "passed": True,
                                "kl": 0.0,
                                "nll_delta": 0.0,
                                "argmax_matches": 64,
                            },
                            "arms": arms,
                            **subject.FLAGS,
                        }
                    )
        result[candidate] = rows
    return result


def test_complete_train_summary_replays_frozen_bucket_arithmetic() -> None:
    rows = measured()
    snapshot = deepcopy(rows)
    result = subject.summarize(rows)
    reference = subject._reference().summarize(
        {name: rows[label] for name, label in subject.REFERENCE_ALIASES.items()}
    )
    assert result["classification"] == "TRAIN_FIT_DIAGNOSTIC_COMPLETE_UNQUALIFIED"
    assert result["training_only"] is True
    assert result["relative_gates"] == reference["relative_gates"]
    assert all(result[key] is False for key in subject.FLAGS)
    for bucket in subject.BUCKETS:
        summary = result["buckets"][bucket]
        assert summary["relative_gates"] == reference["buckets"][bucket]["gates"]
        assert summary["paired_kl_improvements"] == 32
        assert summary["paired_cases"] == 32
        assert len(summary["paired_kl_gains"]) == 32
        assert len(summary["paired_nll_degradations"]) == 32
        assert all(value["cases"] == 32 for value in summary["candidates"].values())
        assert set(result["quartiles"][bucket]) == set(subject.QUARTILES)
        assert all(
            value["paired_cases"] == 8
            and len(value["paired_kl_gains"]) == 8
            and all(metric["cases"] == 8 for metric in value["candidates"].values())
            for value in result["quartiles"][bucket].values()
        )
    assert rows == snapshot


@pytest.mark.parametrize(
    "kwargs", [{"extended_kl": 1.2}, {"extended_nll": 0.5}, {"controls": 0.0}]
)
def test_numbers_never_change_unqualified_train_classification(kwargs) -> None:
    result = subject.summarize(measured(**kwargs))
    assert result["classification"] == "TRAIN_FIT_DIAGNOSTIC_COMPLETE_UNQUALIFIED"
    assert result["quality_certified"] is False
    assert result["qualification_allowed"] is False


@pytest.mark.parametrize(
    "mutation,match",
    [
        ("parity", "native parity"),
        ("nonfinite", "nonfinite"),
        ("order", "paired TRAIN order"),
        ("article", "case or article"),
        ("balance", "quartile balance"),
        ("arms", "arm inventory"),
        ("flags", "fields or flags"),
        ("selection", "selection record"),
    ],
)
def test_invalid_execution_evidence_has_no_summary(mutation: str, match: str) -> None:
    rows = measured()
    extended = rows["extended_endpoint_01536"]
    if mutation == "parity":
        extended[0]["parity"]["argmax_matches"] = 63
    elif mutation == "nonfinite":
        extended[0]["arms"]["seeded_untrained"]["kl"] = float("nan")
    elif mutation == "order":
        extended.reverse()
    elif mutation == "article":
        extended[1]["article_sha256"] = extended[0]["article_sha256"]
    elif mutation == "balance":
        extended[0]["granite_prefix_quantile_stratum"] = "q2"
        extended[0]["selection"]["granite_prefix_quantile_stratum"] = "q2"
    elif mutation == "arms":
        extended[0]["arms"].pop("physical_source_zero")
    elif mutation == "flags":
        extended[0]["quality_certified"] = True
    else:
        extended[0]["selection"]["case_id"] = "changed"
    with pytest.raises(ValueError, match=match):
        subject.summarize(rows)
