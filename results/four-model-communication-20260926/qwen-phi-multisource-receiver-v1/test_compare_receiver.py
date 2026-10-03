from __future__ import annotations

import copy
import json
from pathlib import Path

import compare_receiver as subject


HERE = Path(__file__).resolve().parent


def row(case_id: str, bucket: str, *, kl: float, nll: float) -> dict:
    arms = {
        "mapped_correct_source": {"kl": kl, "nll_delta": nll},
        "physical_source_zero": {"kl": 2.0, "nll_delta": 2.0},
        "shuffled_source": {"kl": 1.5, "nll_delta": 1.5},
        "frozen_untrained_mapper": {"kl": 2.5, "nll_delta": 2.5},
    }
    return {
        "case_id": case_id,
        "bucket": bucket,
        "arms": arms,
        "parity": {"passed": True},
    }


def rows(*, treatment_kl: float = 0.7, treatment_nll: float = 0.5) -> dict:
    result = {name: [] for name in subject.CANDIDATES}
    for bucket in subject.BUCKETS:
        for index in range(32):
            case_id = f"{bucket}-{index:02d}"
            result[subject.REFERENCE].append(
                row(case_id, bucket, kl=0.9, nll=0.5)
            )
            result[subject.TREATMENT].append(
                row(case_id, bucket, kl=treatment_kl, nll=treatment_nll)
            )
    return result


def test_all_frozen_relative_gates_support_treatment() -> None:
    result = subject.summarize(rows())
    assert (
        result["classification"]
        == "MULTISOURCE_RECEIVER_RELATIVE_IMPROVEMENT_SUPPORTED"
    )
    assert all(value["all_gates_passed"] for value in result["buckets"].values())
    assert all(result[key] is False for key in subject.FLAGS)


def test_harmful_requires_both_bucket_kl_and_control_prerequisites() -> None:
    values = rows(treatment_nll=0.7)
    result = subject.summarize(values)
    assert result["classification"] == "MULTISOURCE_RECEIVER_NLL_TRADEOFF"
    asymmetric = copy.deepcopy(values)
    for row_value in asymmetric[subject.TREATMENT]:
        if row_value["bucket"] == subject.BUCKETS[1]:
            row_value["arms"]["mapped_correct_source"]["kl"] = 0.9
    result = subject.summarize(asymmetric)
    assert (
        result["classification"]
        == "MULTISOURCE_RECEIVER_RELATIVE_IMPROVEMENT_NOT_SUPPORTED"
    )


def control() -> dict:
    return {
        "schema": subject.CONTROL_SCHEMA,
        "seed": 2026100207,
        "companion_seed": 2026100207,
        "adapter_class": "MultisourcePositionAwareAdapter",
        "copied_buffers": subject.CONTROL_BUFFERS,
        "fresh_trainable_parameter_names": subject.CONTROL_PARAMETERS,
        "fresh_trainable_parameters": 110_444_544,
        "companion_target_layers": subject.COMPANION_TARGETS,
        "companion_source_layers": subject.COMPANION_SOURCES,
        "companion_parameter_count": 13_107_200,
        "normalization_sha256": "a" * 64,
        "endpoint_parameters_copied": False,
        "buffer_storage_aliased": False,
        "parameter_storage_aliased": False,
        "all_parameters_frozen": True,
        "finite": True,
        **subject.FLAGS,
    }


def test_multisource_control_exact_contract_and_hostile_mutations() -> None:
    value = control()
    assert subject.validate_treatment_control(value) is value
    for key, bad in (
        ("adapter_class", "PositionAwareAdapter"),
        ("endpoint_parameters_copied", True),
        ("fresh_trainable_parameters", 97_337_344),
        ("companion_target_layers", subject.COMPANION_TARGETS[:-1]),
        ("normalization_sha256", "not-a-digest"),
    ):
        mutated = copy.deepcopy(value)
        mutated[key] = bad
        try:
            subject.validate_treatment_control(mutated)
        except subject.ReceiverComparisonError:
            pass
        else:
            raise AssertionError(f"accepted mutated control field {key}")
    extra = copy.deepcopy(value)
    extra["unexpected"] = False
    try:
        subject.validate_treatment_control(extra)
    except subject.ReceiverComparisonError:
        pass
    else:
        raise AssertionError("accepted extra control metadata")


def test_exact_one_pass_schedule_and_reorder_rejection() -> None:
    rows = [
        {"step": step, "block": (step - 1) // 128 + 1, "case_id": f"case-{step}"}
        for step in range(1, 2049)
    ]
    payload = {"training_schedule": rows, "training_order": copy.deepcopy(rows)}
    derived = subject._schedule(payload)
    assert derived[0] == {
        "continuation_step": 1,
        "cumulative_step": 1,
        "epoch": 1,
        "case_id": "case-1",
    }
    mutated = copy.deepcopy(payload)
    mutated["training_schedule"][0], mutated["training_schedule"][1] = (
        mutated["training_schedule"][1],
        mutated["training_schedule"][0],
    )
    try:
        subject._schedule(mutated)
    except subject.ReceiverComparisonError:
        pass
    else:
        raise AssertionError("accepted reordered TRAIN schedule")


def test_treatment_control_is_required_for_control_gate() -> None:
    values = rows()
    for row_value in values[subject.TREATMENT]:
        row_value["arms"]["frozen_untrained_mapper"]["kl"] = 0.1
    result = subject.summarize(values)
    assert (
        result["classification"]
        == "MULTISOURCE_RECEIVER_RELATIVE_IMPROVEMENT_NOT_SUPPORTED"
    )
    assert not all(
        bucket["gates"]["beats_each_source_control_mean"]
        for bucket in result["buckets"].values()
    )


def test_absolute_nll_reference_uses_magnitude_and_remains_descriptive() -> None:
    values = rows(treatment_nll=-0.5)
    result = subject.summarize(values)
    for bucket in result["buckets"].values():
        assert not bucket["absolute_references_by_candidate"][subject.TREATMENT][
            "absolute_mean_nll_delta_at_most_0_02"
        ]
    assert result["absolute_references_descriptive_only"] is True


def test_additive_kernel_preflight_is_exact_and_nonqualifying() -> None:
    value = {
        "deterministic_index_add_forward_backward": True,
        "strict_zero": True,
        "model_loaded": False,
        "quality_evidence": False,
        **subject.FLAGS,
    }
    subject._kernel_preflight(value)
    for key in ("deterministic_index_add_forward_backward", "strict_zero", "model_loaded"):
        mutated = copy.deepcopy(value)
        mutated[key] = not mutated[key]
        try:
            subject._kernel_preflight(mutated)
        except subject.ReceiverComparisonError:
            pass
        else:
            raise AssertionError(f"accepted changed kernel preflight {key}")


def test_production_protocol_and_baseline_roundtrip() -> None:
    candidate = HERE / "candidate-v2"
    protocol_path = candidate / "protocol-gh200-v1.json"
    protocol_value = json.loads(protocol_path.read_text())
    payload = json.loads((candidate / "upload-v1/cases-v1.json").read_text())
    protocol = subject._protocol(
        protocol_value, protocol_path, subject.sha(protocol_path), payload
    )
    endpoint, evidence = subject._baseline(protocol_path, protocol, payload)
    assert endpoint["checkpoint"]["sha256"] == subject.BASELINE_CHECKPOINT_SHA
    assert set(evidence["bindings"]) == set(subject.BASELINE_HASHES)
    assert evidence["adapter_manifest_sha256"] == (
        "a47367e64e8c04c4db1df0677ad65e75bd92f00c0aceea2ab6edf3ff312c47d0"
    )

    hostile = copy.deepcopy(protocol_value)
    hostile["baseline_reference"]["updates"]["sha256"] = "0" * 64
    try:
        subject._protocol(hostile, protocol_path, subject.sha(protocol_path), payload)
    except subject.ReceiverComparisonError:
        pass
    else:
        raise AssertionError("accepted rebound baseline update evidence")
