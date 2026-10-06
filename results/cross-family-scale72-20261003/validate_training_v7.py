"""Read-only independent completed-training audit for paired scale72 campaigns."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import importlib.util
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
EVIDENCE = HERE / 'remote-evidence'
VALIDATE_RESULTS_PATH = HERE / 'validate_results_v11.py'
SMOKE_PATH = HERE / 'validate_smoke_v6.py'


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path: Path):
    return json.loads(path.read_text())


def jsonl(path: Path):
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


strict = load_module('scale72_training_contract', VALIDATE_RESULTS_PATH)
smoke_contract = load_module('scale72_smoke_contract', SMOKE_PATH)


def _numbers(rows: list[dict], field: str) -> dict:
    values = [row[field] for row in rows]
    assert all(isinstance(value, (int, float)) and not isinstance(value, bool)
               and math.isfinite(value) for value in values)
    return {'min': min(values), 'max': max(values), 'mean': sum(values) / len(values)}


def _source_version(iteration: dict) -> str:
    return strict._iteration_source_version(iteration)


def _require_prelaunch_bindings(prelaunch: dict, iteration: dict, root: Path) -> None:
    assert prelaunch['validation_passed'] is True
    schema = iteration['schema_version']
    if schema in {'scale72-residual-only/v1', 'scale72-residual-two-pass/v1'}:
        expected_campaign = {
            'scale72-residual-only/v1': 'campaign-v10',
            'scale72-residual-two-pass/v1': 'campaign-v11',
        }[schema]
        assert prelaunch['campaign'] == root.name == expected_campaign
        assert prelaunch['iteration_sha256'] == sha(root / 'iteration.json')
        assert prelaunch['config_sha256'] == sha(root / 'config.json')
    else:
        assert prelaunch['artifact_sha256']['iteration'] == sha(root / 'iteration.json')
        assert prelaunch['artifact_sha256']['config'] == sha(root / 'config.json')


def _training_geometry(iteration: dict) -> dict:
    if iteration['schema_version'] == 'scale72-residual-two-pass/v1':
        return {
            'updates': 1024,
            'event_count': 2049,
            'visits_per_case': 2,
            'coverage_questions': 32,
            'coverage_context_questions': 16,
            'checkpoint_steps': list(range(0, 1025, 128)),
        }
    return {
        'updates': 512,
        'event_count': 1537,
        'visits_per_case': 1,
        'coverage_questions': 16,
        'coverage_context_questions': 8,
        'checkpoint_steps': [0, 128, 256, 384, 512],
    }


def validate(campaign: Path) -> dict:
    root = campaign.resolve()
    assert root.name.startswith('campaign-v')
    config = strict.contract.read(root / 'config.json')
    iteration = strict.contract.read(root / 'iteration.json')
    residual_only = iteration['schema_version'] == 'scale72-residual-only/v1'
    two_pass = iteration['schema_version'] == 'scale72-residual-two-pass/v1'
    residual_training = residual_only or two_pass
    geometry = _training_geometry(iteration)
    train_done = strict.contract.read(root / 'train/DONE.json')

    # Reuse the frozen strict lineage, paired-context, FP64-ridge, and checkpoint contracts.
    strict._require_iteration(root, config)
    strict._require_training_checkpoints(train_done, config)
    strict._require_paired_training_context(root, config)
    smoke = smoke_contract.validate(root)
    assert smoke['validation_passed'] is True

    name = root.name
    exit_path = EVIDENCE / f'{name}-train-exit.json'
    supervisor_path = EVIDENCE / f'{name}-supervisor-at-train-completion.json'
    capture_audit_path = EVIDENCE / f'{name}-capture-metadata-validation-v1.json'
    ridge_audit_path = EVIDENCE / f'{name}-ridge-validation-v1.json'
    prelaunch_path = EVIDENCE / f'{name}-prelaunch-validation-v1.json'
    for path in (exit_path, supervisor_path, capture_audit_path, ridge_audit_path, prelaunch_path):
        assert path.is_file(), f'missing required retrieved artifact: {path.name}'

    train_exit = read(exit_path)
    assert train_exit == {
        'stage': 'train', 'execution': 'new', 'exit_code': 0,
        'finished': train_exit['finished'], 'worker_pid': train_exit['worker_pid'],
    }
    assert isinstance(train_exit['finished'], (int, float)) and isinstance(train_exit['worker_pid'], int)

    supervisor = read(supervisor_path)
    assert supervisor['campaign'] == name
    assert supervisor['iteration_sha256'] == sha(root / 'iteration.json')
    assert supervisor['source_version'] == _source_version(iteration)
    assert supervisor['source_manifest_sha256'] == sha(
        HERE / f"deployment-manifest-{_source_version(iteration).removeprefix('src-')}.json"
    )
    if iteration['schema_version'] == 'scale72-rank128/v1':
        assert supervisor['old_rank'] == iteration['old_rank'] == 64
        assert supervisor['new_rank'] == iteration['new_rank'] == 128
        assert config['lr'] == iteration['lr_unchanged'] == 7.5e-6
        strict._require_rank_step0_proof(root)
    elif residual_only:
        assert config['rank'] == iteration['old_rank'] == iteration['new_rank'] == 64
        assert config['lr'] == iteration['lr_unchanged'] == 7.5e-6
        assert config['mapper_training_policy'] == strict.RESIDUAL_ONLY_POLICY
        strict._require_residual_only_checkpoint_proof(root)
    elif two_pass:
        assert config['steps'] == iteration['new_steps'] == 1024
        assert iteration['old_steps'] == 512
        assert config['rank'] == iteration['rank_unchanged'] == 64
        assert config['lr'] == iteration['lr_unchanged'] == 7.5e-6
        assert config['mapper_training_policy'] == strict.RESIDUAL_ONLY_POLICY
        strict._require_residual_two_pass_checkpoint_proof(root)
        proof_path = root / 'train/residual-two-pass-checkpoint-proof.json'
        proof_receipt = supervisor['residual_two_pass_validation']
        assert proof_receipt['exit_code'] == 0
        assert proof_receipt['artifact_sha256'] == sha(proof_path)
        assert isinstance(proof_receipt['pid'], int) and proof_receipt['pid'] > 0
    else:
        assert supervisor['old_lr'] == iteration['old_lr'] == 1e-5
        assert supervisor['new_lr'] == iteration['new_lr'] == 7.5e-6
    assert supervisor['prepare_audit_sha256'] == sha(root / 'prepare/independent-tokenizer-audit.json')
    completed = supervisor['completed']
    assert completed == [
        {'stage': 'smoke', 'execution': 'new', 'exit_code': 0,
         'finished': read(EVIDENCE / f'{name}-smoke-exit.json')['finished'],
         'worker_pid': read(EVIDENCE / f'{name}-smoke-exit.json')['worker_pid']},
        {'stage': 'train', 'execution': 'new', 'exit_code': 0,
         'finished': train_exit['finished'], 'worker_pid': train_exit['worker_pid']},
    ]
    assert supervisor['stage'] == 'development' and supervisor['status'] == 'running'

    assert train_done['smoke_done_sha256'] == sha(root / 'smoke/DONE.json')
    assert train_done['ridge_fit_sha256'] == sha(root / 'train/ridge-fit.json')
    if residual_training:
        assert train_done['training_policy_sha256'] == sha(root / 'train/training-policy.json')
    assert train_done['development_or_final_evaluated'] is False

    capture_audit = read(capture_audit_path)
    assert capture_audit['validation_passed'] is True
    assert capture_audit['counts']['contexts'] == 1024
    assert capture_audit['artifact_sha256']['train/capture-manifest.json'] == sha(root / 'train/capture-manifest.json')
    assert capture_audit['artifact_sha256']['train/paired-capture-contexts.json'] == sha(root / 'train/paired-capture-contexts.json')
    ridge_audit = read(ridge_audit_path)
    assert ridge_audit['validation_passed'] is True
    assert ridge_audit['artifact_sha256']['ridge_fit'] == sha(root / 'train/ridge-fit.json')
    assert ridge_audit['artifact_sha256']['config'] == sha(root / 'config.json')
    prelaunch = read(prelaunch_path)
    _require_prelaunch_bindings(prelaunch, iteration, root)

    events = jsonl(root / 'events.jsonl')
    training = [row for row in events if row.get('stage') == 'training']
    captures = [row for row in events if row.get('stage') == 'capture']
    assert len(events) == geometry['event_count']
    assert [row.get('stage') for row in events].count('load_models') == 1
    assert all(row.get('stage') in {'load_models', 'capture', 'training'} for row in events)
    assert all(isinstance(row.get('time'), (int, float))
               and row['time'] <= train_done['time'] for row in events)
    coverage = read(root / 'train/coverage.json')
    assert len(training) == geometry['updates'] and len(coverage) == 512
    assert [row['step'] for row in training] == list(range(1, geometry['updates'] + 1))
    counts = Counter(row['case_id'] for row in training)
    assert len(counts) == 512 and set(counts.values()) == {geometry['visits_per_case']}
    if two_pass:
        parent_training = [
            row for row in jsonl(EVIDENCE / 'campaign-v10/events.jsonl')
            if row.get('stage') == 'training'
        ]
        assert len(parent_training) == 512
        assert [row['case_id'] for row in training[:512]] == [
            row['case_id'] for row in parent_training
        ]
    coverage_by_case = {row['case_id']: row for row in coverage}
    assert len(coverage_by_case) == 512
    for row in training:
        proof = coverage_by_case[row['case_id']]
        assert row['questions'] == 16
        assert proof['questions'] == geometry['coverage_questions']
        assert row['supervised_tokens'] == 32
        assert proof['original_questions'] == proof['counterfactual_questions'] == (
            geometry['coverage_context_questions']
        )
        assert row['total'] == geometry['updates']
    assert len(captures) == 1024

    artifact_paths = {
        'config': root / 'config.json',
        'iteration': root / 'iteration.json',
        'prepare_done': root / 'prepare/DONE.json',
        'smoke_done': root / 'smoke/DONE.json',
        'train_done': root / 'train/DONE.json',
        'train_exit': exit_path,
        'supervisor_snapshot': supervisor_path,
        'events': root / 'events.jsonl',
        'coverage': root / 'train/coverage.json',
        'capture_manifest': root / 'train/capture-manifest.json',
        'paired_capture_contexts': root / 'train/paired-capture-contexts.json',
        'ridge_fit': root / 'train/ridge-fit.json',
        'models': root / 'train/models.json',
        'prelaunch_audit': prelaunch_path,
        'capture_audit': capture_audit_path,
        'ridge_audit': ridge_audit_path,
        'smoke_audit': EVIDENCE / f'{name}-smoke-validation-v1.json',
    }
    if residual_training:
        artifact_paths.update({
            'smoke_training_policy': root / 'smoke/training-policy.json',
            'train_training_policy': root / 'train/training-policy.json',
        })
    if residual_only:
        artifact_paths['residual_only_checkpoint_proof'] = (
            root / 'train/residual-only-checkpoint-proof.json'
        )
    if two_pass:
        artifact_paths['residual_two_pass_checkpoint_proof'] = (
            root / 'train/residual-two-pass-checkpoint-proof.json'
        )
    result = {
        'schema_version': 'independent-scale72-completed-training-validation/v1',
        'campaign': name,
        'validation_passed': True,
        'scope': 'Completed paired training protocol, frozen source/model/placement provenance, numerical training records, checkpoint manifest, and stage receipts only.',
        'artifact_sha256': {label: sha(path) for label, path in artifact_paths.items()},
        'strict_validate_results_component_checks': {
            'iteration_lineage': True,
            'paired_capture_and_training_context': True,
            'fp64_ridge_done_binding': True,
            'checkpoint_manifest': True,
            'residual_only_checkpoint_proof': residual_only,
            'residual_two_pass_checkpoint_proof': two_pass,
        },
        'bindings': {
            'train_done_to_smoke_done': True,
            'train_done_to_ridge_fit': True,
            'supervisor_to_iteration_and_source_manifest': True,
            'supervisor_completed_receipts_match_exit_receipts': True,
            'prelaunch_capture_ridge_smoke_audits_match_current_artifacts': True,
        },
        'captures': {'events': len(captures), 'contexts': 1024, 'strict_metadata_contract_passed': True},
        'coverage': {'rows': len(coverage), 'unique_case_ids': len(coverage_by_case),
                     'questions_per_update': 16, 'original_questions_per_update': 8,
                     'counterfactual_questions_per_update': 8,
                     'questions_per_case_across_training': geometry['coverage_questions'],
                     'visits_per_case': geometry['visits_per_case'],
                     'supervised_tokens_per_update': 32},
        'training': {
            'execution': 'new', 'exit_code': 0, 'worker_pid': train_exit['worker_pid'],
            'steps': len(training), 'ordered_steps': True, 'all_metrics_finite': True,
            'metric_summary': {field: _numbers(training, field)
                               for field in ('loss', 'ce', 'mse', 'gradient_norm')},
        },
        'checkpoints': {
            'expected_schedule': geometry['checkpoint_steps'],
            'manifest': train_done['checkpoint_sha256'],
            'manifest_shape_and_digest_format_valid': True,
            'payload_digests_independently_rehashed': residual_training,
        },
        'quality_speed_selection_status': {
            'claims_permitted': False, 'development_audited': False,
            'selection_audited': False, 'final_audited': False, 'latency_audited': False,
        },
        'limitations': ([
            'Checkpoint tensor payloads were not retrieved or independently rehashed; the five digests are validated as the training manifest only.'
        ] if not residual_training else []) + [
            'Development was running in the immutable supervisor snapshot; checkpoint selection, paired quality, controls, latency, and acceptance are outside this audit.',
            'Final evaluation is outside this audit; no quality, speed, selection, or final claim is made.',
        ],
    }
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('campaign', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = validate(args.campaign)
    with args.output.open('x') as stream:
        json.dump(result, stream, indent=2, sort_keys=True)
        stream.write('\n')
    print(json.dumps({'campaign': result['campaign'], 'validation_passed': True,
                      'audit_sha256': sha(args.output)}))


if __name__ == '__main__':
    main()
