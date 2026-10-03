from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

import pytest

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location(
    "retry_v2_compare", HERE / "compare_pilot.py"
)
assert spec is not None and spec.loader is not None
compare = importlib.util.module_from_spec(spec)
spec.loader.exec_module(compare)


def arm(nll: float, kl: float, native: float = 1.0) -> dict[str, float]:
    return {"native_nll": native, "arm_nll": nll, "nll_delta": nll - native, "kl": kl}


def rows() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    parent, endpoint = [], []
    for bucket in compare.BUCKETS:
        for index in range(16):
            identity = {"case_id": f"{bucket}-{index}", "bucket": bucket}
            parent.append(
                {**identity, "arms": {"mapped_correct_source": arm(1.25, 0.25)}}
            )
            endpoint.append(
                {
                    **identity,
                    "arms": {
                        "mapped_correct_source": arm(1.05, 0.05),
                        "physical_source_zero": arm(1.4, 0.4),
                        "shuffled_source": arm(1.5, 0.5),
                        "frozen_untrained_mapper": arm(1.6, 0.6),
                    },
                }
            )
    return parent, endpoint


def test_decision_arithmetic_is_unchanged() -> None:
    parent, endpoint = rows()
    result = compare.score_rows(parent, endpoint)
    assert result["relative_pilot_criteria_passed"] is True
    assert result["quality_certified"] is False
    assert result["promotion_allowed"] is False
    for row in endpoint[:7] + endpoint[16:23]:
        row["arms"]["physical_source_zero"] = arm(0.5, 0.01)
    assert (
        compare.score_rows(parent, endpoint)["relative_pilot_criteria_passed"] is False
    )


def solver_validation() -> dict[str, Any]:
    return {
        "schema": "phi-granite-cuda-fp64-ridge-validation/v1",
        "solver": "torch.linalg.solve/cuda/fp64",
        "layer_count": 40,
        "layers": [{"layer": i, "rows": 7715} for i in range(40)],
        "all_backward_errors_at_most_1e-10": True,
        "all_regularized_training_objectives_no_worse_than_zero": True,
        "all_postcast_coefficients_and_reports_finite": True,
        "training_performed": False,
        "optimizer_created": False,
        "dev_accessed": False,
        "quality_certified": False,
        "promotion_allowed": False,
    }


def test_solver_validation_requires_all_40_layers_and_guards() -> None:
    value = solver_validation()
    assert compare._solver_validation(value) == compare.canonical(value)
    for mutation in (
        lambda x: x["layers"].pop(),
        lambda x: x.__setitem__("all_backward_errors_at_most_1e-10", False),
        lambda x: x["layers"][3].__setitem__("rows", 7714),
    ):
        bad = solver_validation()
        mutation(bad)
        with pytest.raises(compare.ComparisonError, match="solver validation"):
            compare._solver_validation(bad)


def test_real_all_layer_validation_uses_frozen_hyphenated_gate_key() -> None:
    path = HERE.parent / "repair-v3/retrieved-v1/run-v1/all-layer-validation.json"
    value = compare._json(path)
    assert "all_backward_errors_at_most_1e-10" in value
    assert compare._solver_validation(value) == compare.canonical(value)


def journal(path: Path) -> dict[str, Any]:
    source = HERE.parent / "repair-v3/retrieved-v1/run-v1/layer-evidence.jsonl"
    path.write_bytes(source.read_bytes())
    return {
        "initializer_backend": compare.INITIALIZER_BACKEND,
        "process_samples": [{"own_bytes": 100}, {"own_bytes": 200}],
        "process_sample_count": 2,
        "maximum_sampled_own_bytes": 200,
        "torch_peak_allocated_bytes": 300,
        "torch_peak_reserved_bytes": 400,
        "layers": 40,
        "all_backward_errors_at_most_1e-10": True,
        "solver_evidence": compare.binding(path),
        "solver_evidence_sha256": compare.sha(path),
    }


def test_repair_journal_binds_samples_caps_and_event_digest(tmp_path: Path) -> None:
    protocol = {
        "memory_preflight": {
            "process_ceiling_bytes": 43 << 30,
            "allocator_limit_bytes": 44 << 30,
        }
    }
    path = tmp_path / "events.jsonl"
    value = journal(path)
    validation = compare._json(
        HERE.parent / "repair-v3/retrieved-v1/run-v1/all-layer-validation.json"
    )
    assert (
        compare._repair_journal(value, protocol, path, validation)
        == value["solver_evidence_sha256"]
    )
    for key, bad_value in (
        ("maximum_sampled_own_bytes", 99),
        ("solver_evidence_sha256", "0" * 64),
        ("torch_peak_reserved_bytes", (44 << 30) + 1),
    ):
        bad = journal(path)
        bad[key] = bad_value
        with pytest.raises(compare.ComparisonError, match="repair journal"):
            compare._repair_journal(bad, protocol, path, validation)


def test_recomputed_journal_digest_cannot_hide_numeric_mutation(tmp_path: Path) -> None:
    path = tmp_path / "events.jsonl"
    value = journal(path)
    rows = compare._jsonl(path)
    rows[1]["backward_error"] = 0.5
    path.write_text(
        "".join(compare.json.dumps(row, sort_keys=True) + "\n" for row in rows)
    )
    value["solver_evidence"] = compare.binding(path)
    value["solver_evidence_sha256"] = compare.sha(path)
    validation = compare._json(
        HERE.parent / "repair-v3/retrieved-v1/run-v1/all-layer-validation.json"
    )
    protocol = {
        "memory_preflight": {
            "process_ceiling_bytes": 43 << 30,
            "allocator_limit_bytes": 44 << 30,
        }
    }
    with pytest.raises(compare.ComparisonError, match="numerical replay"):
        compare._repair_journal(value, protocol, path, validation)


def test_physical_checkpoint_inventory_rejects_extra_endpoint(tmp_path: Path) -> None:
    for name in (
        "step-00000.pt",
        "step-00000.json",
        "step-00128.pt",
        "step-00128.json",
    ):
        (tmp_path / name).write_text("x")
    compare._validate_checkpoint_inventory(tmp_path)
    (tmp_path / "step-00064.pt").write_text("x")
    with pytest.raises(compare.ComparisonError, match="physical checkpoint inventory"):
        compare._validate_checkpoint_inventory(tmp_path)


def test_frozen_v3_protocol_binds_accepted_lifetime_probe(tmp_path: Path) -> None:
    protocol_path = HERE / "protocol-h100-v3.json"
    protocol, payload, _ = compare._inputs(protocol_path)
    assert len(payload["training_order"]) == 128
    assert protocol["post_update_lifetime_barrier"] == {
        "sequence": compare.POST_UPDATE_LIFETIME_BARRIER,
        "every_updates": 1,
        "validated_updates": 16,
        "acceptance_sha256": compare.MEMORY_PROBE_ACCEPTANCE_SHA256,
    }

    bad = dict(protocol)
    bad["post_update_lifetime_barrier"] = {
        **protocol["post_update_lifetime_barrier"],
        "validated_updates": 15,
    }
    path = tmp_path / "bad-protocol.json"
    path.write_text(compare.json.dumps(bad))
    with pytest.raises(compare.ComparisonError, match="protocol decision contract"):
        compare._inputs(path)


def test_training_summary_requires_all_128_lifetime_barriers() -> None:
    totals = {
        "teacher_forward_calls": 128,
        "mapped_forward_calls": 128,
        "source_mappings": 128,
        "optimizer_updates": 128,
    }
    after = {"manifest_sha256": "a" * 64}
    summary = {
        **totals,
        "updates": 128,
        "epochs": 1,
        "blocks": 1,
        "cases_per_block": 128,
        "unique_cases": 128,
        "post_update_lifetime_barriers": 128,
        "post_update_lifetime_barrier": compare.POST_UPDATE_LIFETIME_BARRIER,
        "endpoint_manifest_sha256": after["manifest_sha256"],
        "quality_certified": False,
        "promotion_allowed": False,
    }
    compare._validate_training_summary(summary, totals, after)
    summary["post_update_lifetime_barriers"] = 127
    with pytest.raises(compare.ComparisonError, match="training summary"):
        compare._validate_training_summary(summary, totals, after)
