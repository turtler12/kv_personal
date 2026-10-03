from __future__ import annotations

import copy
import json
from pathlib import Path

import compare_receiver as subject
import pytest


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
        == "SUPERVISED_INITIALIZATION_RECEIVER_RELATIVE_IMPROVEMENT_SUPPORTED"
    )
    assert all(value["all_gates_passed"] for value in result["buckets"].values())
    assert all(result[key] is False for key in subject.FLAGS)


def test_nll_failure_and_asymmetric_kl_remain_not_supported() -> None:
    values = rows(treatment_nll=0.7)
    result = subject.summarize(values)
    assert result["classification"] == (
        "SUPERVISED_INITIALIZATION_RECEIVER_RELATIVE_IMPROVEMENT_NOT_SUPPORTED"
    )
    asymmetric = copy.deepcopy(values)
    for row_value in asymmetric[subject.TREATMENT]:
        if row_value["bucket"] == subject.BUCKETS[1]:
            row_value["arms"]["mapped_correct_source"]["kl"] = 0.9
    result = subject.summarize(asymmetric)
    assert (
        result["classification"]
        == "SUPERVISED_INITIALIZATION_RECEIVER_RELATIVE_IMPROVEMENT_NOT_SUPPORTED"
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
        "study_role": "supervised_initializer_architecture_matched_untrained_control",
        "supervised_endpoint_parameters_copied": False,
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
        == "SUPERVISED_INITIALIZATION_RECEIVER_RELATIVE_IMPROVEMENT_NOT_SUPPORTED"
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
    candidate = HERE / "candidate-v5"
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
        "a66ebc7b5e8ec40aa25caab92fb2dc6b63294fdd5c850f4a08b23f7f2d419e9d"
    )
    hostile = copy.deepcopy(protocol_value)
    hostile["baseline_reference"]["updates"]["sha256"] = "0" * 64
    try:
        subject._protocol(hostile, protocol_path, subject.sha(protocol_path), payload)
    except subject.ReceiverComparisonError:
        pass
    else:
        raise AssertionError("accepted rebound baseline update evidence")


@pytest.mark.parametrize('changed', ['companion_mean', 'companion_scale'])
def test_comparator_rejects_each_companion_normalization_mutation(changed: str) -> None:
    names = ('x_mean', 'x_scale', 'y_mean', 'y_scale', 'companion_mean', 'companion_scale')
    baseline = {
        'tensors': [
            {'name': name, 'sha256': name + '-accepted', 'finite': True}
            for name in names
        ]
    }
    actual = {'tensors': [dict(row) for row in baseline['tensors']]}
    next(row for row in actual['tensors'] if row['name'] == changed)['sha256'] = 'mutated'
    with pytest.raises(subject.ReceiverComparisonError, match=changed):
        subject._normalization_crosslink(actual, baseline)


def test_control_manifest_and_receipt_digest_are_crosslinked() -> None:
    endpoint = {
        'tensors': [
            {
                'name': name, 'native_sha256': (str(index) * 64)[:64],
                'finite': True, 'dtype': 'torch.float32', 'shape': [1],
            }
            for index, name in enumerate(subject.CONTROL_FLOAT_BUFFERS, start=1)
        ]
    }
    control = copy.deepcopy(endpoint)
    digests = dict(subject.CONTROL_INTEGER_DIGESTS)
    digests.update({row['name']: row['native_sha256'] for row in control['tensors']})
    receipt = {'normalization_sha256': subject.canonical(digests)}
    subject._control_manifest_crosslink(endpoint, control, receipt)

    changed = copy.deepcopy(control)
    changed['tensors'][0]['native_sha256'] = 'f' * 64
    with pytest.raises(subject.ReceiverComparisonError, match='copied buffer'):
        subject._control_manifest_crosslink(endpoint, changed, receipt)

    rebound = {'normalization_sha256': '0' * 64}
    with pytest.raises(subject.ReceiverComparisonError, match='normalization digest'):
        subject._control_manifest_crosslink(endpoint, control, rebound)


def test_initializer_parameters_and_training_start_are_manifest_bound() -> None:
    manifest = {
        'manifest_sha256': 'a' * 64,
        'tensors': [
            {
                'name': 'encoder', 'shape': [2, 3], 'dtype': 'torch.float32',
                'native_sha256': 'b' * 64, 'finite': True,
            }
        ],
    }
    rows = [{
        'name': 'encoder', 'shape': [2, 3], 'dtype': 'torch.float32',
        'sha256': 'b' * 64, 'requires_grad': True,
    }]
    subject._post_parameters_crosslink(rows, manifest)
    subject._training_start_crosslink(manifest, copy.deepcopy(manifest))

    changed_row = copy.deepcopy(rows)
    changed_row[0]['sha256'] = 'c' * 64
    with pytest.raises(subject.ReceiverComparisonError, match='post-parameter'):
        subject._post_parameters_crosslink(changed_row, manifest)

    changed_before = copy.deepcopy(manifest)
    changed_before['tensors'][0]['native_sha256'] = 'c' * 64
    changed_before['manifest_sha256'] = 'd' * 64
    with pytest.raises(subject.ReceiverComparisonError, match='did not start'):
        subject._training_start_crosslink(changed_before, manifest)


def test_initializer_proof_reports_are_crosslinked_to_layer_evidence() -> None:
    case_ids = [f'case-{index}' for index in range(16)]
    rows = [
        {
            'rows': 6491,
            'diagnostics': {'postcast_reconstruction_sse': float(layer + 1)},
        }
        for layer in range(32)
    ]
    reports = [
        {
            'layer': layer, 'rows': 6491,
            'normalized_mse': float(layer + 1) / (6491 * 6144),
        }
        for layer in range(32)
    ]
    report = {
        'mapping': subject.PRIMARY_MAPPING,
        'mapping_sha256': subject.canonical(subject.PRIMARY_MAPPING),
        'load_precision_evidence': {'domain': 'fp16_load_fp32_execution'},
        'proof': {
            'schema': 'qwen-phi-fresh-adapter-initialization/v1',
            'seed': 2026100112, 'cases': 16, 'case_ids': case_ids,
            'pairs': [{'case_id': case_id} for case_id in case_ids],
            'reports': reports, 'dimensions': subject.DIMENSIONS,
            'parameters': 110_444_544, 'ridge': .01, 'maximum_tokens': 16_384,
            'training_only': True, 'runtime_io_performed': False,
            'quality_certified': False, 'promotion_allowed': False,
        },
    }
    payload = {'initialization_ids': case_ids}
    expected_pairs = report['proof']['pairs']
    subject._initialization_proof_crosslink(report, rows, payload, expected_pairs)
    changed = copy.deepcopy(report)
    changed['proof']['reports'][0]['normalized_mse'] += 1.0
    with pytest.raises(subject.ReceiverComparisonError, match='proof'):
        subject._initialization_proof_crosslink(changed, rows, payload, expected_pairs)


def test_actual_frozen_initializer_proof_schema_is_accepted() -> None:
    staged = HERE / 'candidate-v4/upload-v1'
    report = json.loads((staged / 'baseline-initialization_report.json').read_text())
    payload = json.loads((staged / 'cases-v1.json').read_text())
    rows = [
        {
            'rows': row['rows'],
            'diagnostics': {
                'postcast_reconstruction_sse': row['normalized_mse']
                * row['rows'] * 6144,
            },
        }
        for row in report['proof']['reports']
    ]
    subject._initialization_proof_crosslink(
        report, rows, payload, report['proof']['pairs']
    )


@pytest.mark.parametrize(
    'relative',
    [
        'FAILED.json', 'source/stage-error.json', 'recipient/stage-error.json',
        'recipient/primary-error.json', 'recipient/cleanup-error.json',
        '../dispatch-failed.json',
    ],
)
def test_terminal_rejects_every_contradictory_failure_marker(
    tmp_path: Path, relative: str
) -> None:
    run = tmp_path / 'run-v1'
    run.mkdir()
    marker = run / relative
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text('{}')
    with pytest.raises(subject.ReceiverComparisonError, match='failure evidence'):
        subject._reject_failure_evidence(run)
