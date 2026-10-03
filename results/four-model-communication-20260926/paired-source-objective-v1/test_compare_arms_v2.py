from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest


HERE = Path(__file__).resolve().parent


def _load(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


COMPAT = _load("compare_arms_v2_under_test", HERE / "compare_arms_v2.py")
PUBLISHER = _load("run_comparison_v2_under_test", HERE / "run_comparison_v2.py")


def test_exact_legacy_bindings_from_all_three_real_plans_are_accepted() -> None:
    right = {
        "runtime_validate.py": {
            "path": str(HERE.parent / "counterfactual-logit-diagnostic/runtime_validate.py"),
            "sha256": "e7331ef6bf4b103943a2f48100b2ec4a9b2b2aea38f74526e3f9d3339a83d4be",
            "bytes": 15841,
        },
        "scorer.py": {
            "path": str(HERE.parent / "counterfactual-logit-diagnostic/scorer.py"),
            "sha256": "2ac24109b3ded04e7f31d5da57fe17e978e965191b4261170f84cf0e9596fff8",
            "bytes": 63294,
        },
    }
    for arm in ("parent", "control", "sensitivity"):
        plan = json.loads((
            HERE / f"retrieved-evaluation-v2/evaluate-{arm}-v2/evaluation-plan.json"
        ).read_text())
        for name, frozen in right.items():
            legacy = plan["bindings"][name]
            assert set(legacy) == {"path", "sha256"}
            assert COMPAT._same_payload(legacy, frozen)


def test_legacy_exception_rejects_wrong_hash_path_foreign_fields_and_declared_size() -> None:
    digest, path = next(iter(COMPAT.LEGACY_BINDINGS.items()))
    frozen = {"path": "/local/runtime_validate.py", "sha256": digest, "bytes": 15841}
    exact = {"path": path, "sha256": digest}
    assert COMPAT._same_payload(exact, frozen)
    assert not COMPAT._same_payload({**exact, "sha256": "0" * 64}, frozen)
    assert not COMPAT._same_payload({**exact, "path": "/foreign.py"}, frozen)
    assert not COMPAT._same_payload({**exact, "foreign": True}, frozen)
    assert not COMPAT._same_payload({**exact, "bytes": 1}, frozen)
    assert COMPAT._same_payload({**exact, "bytes": 15841}, frozen)


def test_real_completed_evidence_fails_original_predicate_and_passes_compatibility(
    tmp_path: Path,
) -> None:
    publisher_v1 = _load("approved_publisher_for_regression", HERE / "run_comparison.py")
    frozen, evaluations, train_fit = publisher_v1.build_inputs(
        HERE / "retrieved-evaluation-v2", run_version=2,
    )
    scorer = publisher_v1._load_module("regression_frozen_scorer", frozen["scorer"])
    runtime_validate = publisher_v1._load_module(
        "regression_runtime_validate", frozen["runtime_validate"],
    )
    original = COMPAT._load_original()
    with pytest.raises(original.ComparisonError, match="parent evaluation provenance"):
        original.compare_arms(
            scorer, runtime_validate, frozen=frozen, evaluations=evaluations,
            train_fit=train_fit,
        )

    output = tmp_path / "comparison.json"
    result = PUBLISHER.run_comparison(
        HERE / "retrieved-evaluation-v2", output, run_version=2,
    )
    assert result == json.loads(output.read_text())
    assert result["schema"] == "paired-source-development-comparison/v1"
    assert result["postprocess_compatibility"]["scientific_gates_changed"] is False
    assert (
        result["postprocess_compatibility"]["compatibility_adapter_sha256"]
        == PUBLISHER.ADAPTER_SHA256
    )
    assert (
        result["postprocess_compatibility"]["frozen_publisher_sha256"]
        == PUBLISHER.PUBLISHER_SHA256
    )
    assert result["quality_certified"] is False
    assert result["promotion_allowed"] is False


def test_compatibility_adapter_drift_is_rejected_before_import(tmp_path: Path) -> None:
    changed = tmp_path / "compare_arms_v2.py"
    changed.write_bytes((HERE / "compare_arms_v2.py").read_bytes() + b"\n# drift\n")
    with pytest.raises(ValueError, match="compatibility adapter changed"):
        PUBLISHER._validate_file(
            changed, PUBLISHER.ADAPTER_SHA256, PUBLISHER.ADAPTER_BYTES,
            "compatibility adapter",
        )
