from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
from typing import Any

import pytest

HERE = Path(__file__).resolve().parent


def load() -> Any:
    path = HERE / "compare_descriptive.py"
    spec = importlib.util.spec_from_file_location("descriptive_comparator_test", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def row(module: Any, case_id: str, bucket: str, offset: float, *, passed: bool = True) -> dict:
    arms = {}
    for index, arm in enumerate(("native_cached", "mapped_correct_source", *module.CONTROLS)):
        value = offset + index / 10
        arms[arm] = {"nll_delta": value, "kl": value / 2}
    return {"case_id": case_id, "bucket": bucket, "arms": arms,
            "parity": {"passed": passed, "exact_argmax": passed,
                "maximum_abs_logit_delta": 0.001, "maximum_abs_nll_delta": 1e-6,
                "kl": 1e-7}}


def fixture_rows(module: Any) -> dict[str, list[dict]]:
    values = {}
    for candidate_index, candidate in enumerate(module.CANDIDATES):
        values[candidate] = [row(module, f"case-{index:02d}",
            module.BUCKETS[index // 32], candidate_index / 100) for index in range(64)]
    return values


def test_summary_is_descriptive_and_replays_arithmetic() -> None:
    module = load()
    result = module.summarize(fixture_rows(module))
    short = result["candidates"]["starting_checkpoint"][module.BUCKETS[0]]
    assert short["mean_mapped_nll_delta"] == pytest.approx(0.1)
    assert short["control_advantages"]["physical_source_zero"]["mean_nll_advantage_over_mapped"] == pytest.approx(0.1)
    assert short["mapped_strictly_better_than_all_controls_count"] == 32
    paired = result["paired_differences"]["kl_cache_ablation_minus_unchanged_objective"]
    assert paired[module.BUCKETS[1]]["mean_mapped_nll_delta_difference"] == pytest.approx(0.01)
    assert result["winner_selected"] is False
    assert result["qualification_evaluated"] is False
    assert result["descriptive_only"] is True


def test_summary_rejects_missing_direction_and_wrong_bucket_count() -> None:
    module = load()
    values = fixture_rows(module)
    values["starting_checkpoint"].pop()
    with pytest.raises(module.ComparisonError, match="three exact 64"):
        module.summarize(values)
    values = fixture_rows(module)
    values["starting_checkpoint"][0]["bucket"] = "invented"
    with pytest.raises(module.ComparisonError, match="bucket inventory"):
        module.summarize(values)


def test_failed_argmax_parity_is_retained_but_not_rejected() -> None:
    module = load()
    parity = {"maximum_abs_logit_delta": 0.00014, "exact_argmax": False,
        "maximum_abs_nll_delta": 4.7e-7, "kl": 1e-8, "passed": False,
        "original_strict_gate_passed": False}
    value = module._parity({"arms": {"native_cached": {"parity": parity}}})
    assert value["passed"] is False
    assert value["exact_argmax"] is False


def test_parity_arithmetic_and_nonfinite_values_fail_closed() -> None:
    module = load()
    parity = {"maximum_abs_logit_delta": 0.0, "exact_argmax": False,
        "maximum_abs_nll_delta": 0.0, "kl": 0.0, "passed": True,
        "original_strict_gate_passed": True}
    with pytest.raises(module.ComparisonError, match="arithmetic"):
        module._parity({"arms": {"native_cached": {"parity": parity}}})
    parity.update({"passed": False, "original_strict_gate_passed": False,
                   "maximum_abs_nll_delta": float("nan")})
    with pytest.raises(module.ComparisonError, match="nonfinite"):
        module._parity({"arms": {"native_cached": {"parity": parity}}})


def test_relaxed_validator_changes_only_the_strict_argmax_gate() -> None:
    module = load()
    observed = {}

    class Validator:
        @staticmethod
        def _validate_row(value, *_args):
            observed.update(value)
            return {"case_id": "c", "bucket": module.BUCKETS[0], "arms": {}}

    original = {"maximum_abs_logit_delta": 0.1, "exact_argmax": False,
        "maximum_abs_nll_delta": 1e-6, "kl": 1e-7, "passed": False,
        "original_strict_gate_passed": False}
    row_value = {"arms": {"native_cached": {"parity": original}}}
    parsed = module._validate_row_relaxed(Validator(), row_value, {}, {}, {})
    assert observed["arms"]["native_cached"]["parity"]["passed"] is True
    assert observed["arms"]["native_cached"]["parity"]["exact_argmax"] is True
    assert row_value["arms"]["native_cached"]["parity"] == original
    assert parsed["parity"]["passed"] is False


def test_remote_binding_allows_retrieval_path_but_rejects_remote_path_mutation(tmp_path: Path) -> None:
    module = load()
    local = tmp_path / "retrieved.json"
    local.write_text("{}\n")
    remote = Path("/remote/run-v1/result.json")
    record = {**module.binding(local), "path": str(remote)}
    module._remote_binding(record, local, remote, "result")
    record["path"] = "/remote/other.json"
    with pytest.raises(module.ComparisonError, match="retrieved binding"):
        module._remote_binding(record, local, remote, "result")
