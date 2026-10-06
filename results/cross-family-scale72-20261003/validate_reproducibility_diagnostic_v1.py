"""Validate retrieved CPU diagnostic provenance, event arithmetic and scalar statistics."""
import hashlib
import importlib.util
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent
BASE = HERE / 'remote-evidence'


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate():
    result_path = BASE / 'reproducibility-diagnostic-v1/result.json'
    result = read(result_path)
    launch_path = BASE / 'reproducibility-diagnostic-v1-launch.json'
    exit_path = BASE / 'reproducibility-diagnostic-v1-exit.json'
    prefix_path = BASE / 'reproducibility-diagnostic-v1-events-prefix-bindings.json'
    launch, end, prefixes = [read(path) for path in (launch_path, exit_path, prefix_path)]
    assert end['exit_code'] == 0 and end['cpu_only'] and launch['cpu_only']
    assert launch['gpu_processes_before_launch'] == ''
    assert result['diagnostic_completed'] and result['cpu_only']
    assert not result['models_captures_evaluation_loaded'] and not result['checkpoint_payloads_transferred']
    assert launch['time'] <= end['started'] <= result['started'] < result['finished'] <= end['finished']
    bindings = {
        'script_sha256': HERE / 'diagnose_two_pass_repro_v1.py',
        'supervisor_sha256': BASE / 'campaign-v11-supervisor.json',
        'failure_log_sha256': BASE / 'campaign-v11-checkpoint-proof.log',
        'candidate_done_sha256': BASE / 'campaign-v11/train/DONE.json',
        'parent_done_sha256': BASE / 'campaign-v10/train/DONE.json',
        'candidate_config_sha256': BASE / 'campaign-v11/config.json',
        'parent_config_sha256': BASE / 'campaign-v10/config.json',
    }
    assert all(result['bindings'][key] == sha(path) for key, path in bindings.items())
    assert launch['script_sha256'] == result['bindings']['script_sha256']
    assert launch['runner_sha256'] == sha(HERE / 'supervise_repro_diagnostic_v1.py')
    for campaign, version in [('campaign-v11', 'v10'), ('campaign-v10', 'v9')]:
        assert result['bindings']['source_manifest_sha256'][campaign] == sha(
            HERE / f'deployment-manifest-{version}.json')
    inputs = result['unchanged_inputs']
    for name, digest in inputs['frozen_data_and_capture_metadata_equal_sha256'].items():
        assert digest == sha(BASE / 'campaign-v11' / name) == sha(BASE / 'campaign-v10' / name)
    assert inputs['config_only_budget_and_source_provenance_change']
    assert inputs['ridge_report_exact_after_config_sha_substitution']
    spec = importlib.util.spec_from_file_location('repro_diag', HERE / 'diagnose_two_pass_repro_v1.py')
    assert spec and spec.loader
    diagnostic = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(diagnostic)
    local_events = diagnostic.compare_training_events(
        BASE / 'campaign-v11/events.jsonl', BASE / 'campaign-v10/events.jsonl')
    assert prefixes['diagnostic_result_sha256'] == sha(result_path)
    for campaign, field in [('campaign-v11', 'candidate_events_sha256'),
                            ('campaign-v10', 'parent_events_sha256')]:
        bound = prefixes['files'][campaign]
        assert bound['full_sha256'] == result['training_events'][field]
        assert bound['completed_training_prefix_sha256'] == local_events[field]
        local_events[field] = bound['full_sha256']
    assert local_events == result['training_events']
    assert [row['step'] for row in result['checkpoints']] == [0, 128, 256, 384, 512]
    for row in result['checkpoints']:
        filename = f"step-{row['step']:05d}.pt"
        for campaign, field in [('campaign-v11', 'candidate_sha256'), ('campaign-v10', 'parent_sha256')]:
            assert row[field] == read(BASE / campaign / 'train/DONE.json')['checkpoint_sha256'][filename]
        assert set(row['tensors']) == diagnostic.FIELDS
        for name, tensor in row['tensors'].items():
            assert tensor['finite'] and tensor['elements'] == math.prod(tensor['shape'])
            if name not in ('down', 'up') or row['step'] == 0:
                assert tensor['exact']
                continue
            assert not tensor['exact'] and 0 < tensor['different_elements'] <= tensor['elements']
            assert tensor['different_fraction'] == tensor['different_elements'] / tensor['elements']
            assert math.isclose(tensor['relative_l2'], tensor['difference_l2'] / tensor['parent_l2'])
            update = row['residual_updates'][name]
            assert math.isclose(update['update_disagreement_relative_to_parent_update'],
                                tensor['difference_l2'] / update['parent_update_l2'])
            error_squared = (update['candidate_update_l2'] ** 2 + update['parent_update_l2'] ** 2
                             - 2 * update['update_cosine'] * update['candidate_update_l2']
                             * update['parent_update_l2'])
            # Independent FP64 norm/dot reductions cancel large terms here.
            # Use a conservative dimension-scaled reduction error bound, not a
            # tolerance on the failed cross-run tensor-equality requirement.
            neps = tensor['elements'] * math.ulp(1.0)
            roundoff = 8 * neps / (1 - neps) * (
                update['candidate_update_l2'] ** 2 + update['parent_update_l2'] ** 2)
            assert abs(error_squared - tensor['difference_l2'] ** 2) <= roundoff
    return {
        'schema_version': 'independent-scale72-reproducibility-diagnostic-validation/v1',
        'validation_passed': True, 'result_sha256': sha(result_path),
        'launch_sha256': sha(launch_path), 'exit_sha256': sha(exit_path),
        'event_prefix_bindings_sha256': sha(prefix_path), 'validator_sha256': sha(Path(__file__)),
        'artifact_sha256': {key: sha(path) for key, path in bindings.items()},
        'common_checkpoint_steps': [0, 128, 256, 384, 512],
        'all_frozen_fields_exact': True, 'step0_all_state_exact': True,
        'finite_residual_drift_confirmed': True,
        'failed_exact_reproduction_proof_remains_failed': True, 'quality_or_speed_claim': False,
        'limitations': [
            'No tensor payloads transferred; in-place computation provenance and aggregate arithmetic checked.',
            'Backward nondeterminism remains a hypothesis pending a controlled GPU gradient replay.',
        ],
    }


if __name__ == '__main__':
    output = BASE / 'independent-reproducibility-diagnostic-v1-validation.json'
    result = validate()
    with output.open('x') as stream:
        json.dump(result, stream, indent=2, sort_keys=True)
        stream.write('\n')
    print(json.dumps({'validation_passed': True, 'audit_sha256': sha(output)}))
