"""Shared CPU-only contract for the V10-to-V11 two-pass experiment."""

import hashlib
import json
from pathlib import Path


ROOT = Path('/home/ubuntu/cross-family-scale72-20261003')
SOURCE = ROOT / 'src-v10'
OUTPUT = ROOT / 'campaign-v11'
PARENT = ROOT / 'campaign-v10'
DATA_NAMES = ['train.json', 'dev.json', 'test.json', 'warmup.json', 'final.json']
SCHEMA = 'scale72-residual-two-pass/v1'
PREPARE_SCHEMA = 'scale72-residual-two-pass-preparation-validation/v1'
PARENT_AUDIT_SHA256 = '25c55a7d76d1f96684fb019798fe6964a61db1e2df8edc68641da0f3a0cda51d'
CHECKPOINT_STEPS = list(range(0, 1025, 128))
POLICY = {
    'mode': 'residual-only',
    'trainable_parameters': ['down', 'up'],
    'frozen_parameters': ['weight', 'bias'],
    'immutable_buffers_after_ridge': ['selected', 'x_mean', 'x_scale', 'y_mean', 'y_scale'],
}
SCIENTIFIC_CHANGE = 'training steps 512 to 1024; all other protocol fields unchanged'
TRAINING_INITIALIZATION = 'fresh ridge fit, captures, and AdamW; no inherited stages or checkpoints'
LINEAGE_FIELDS = (
    'parent_prefill_source_sha256',
    'parent_ridge_diagnostic_independent_audit_sha256',
    'parent_ridge_diagnostic_result_sha256',
    'parent_ridge_diagnostic_done_sha256',
    'parent_ridge_diagnostic_supervisor_sha256',
    'parent_ridge_diagnostic_exit_sha256',
)


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, sort_keys=True)
        stream.write('\n')


def verify_source():
    manifest_path = SOURCE / 'deployment-manifest.json'
    manifest = read(manifest_path)
    assert manifest.get('version') == 'src-v10'
    for name, expected in manifest.get('files', {}).items():
        assert sha(SOURCE / name) == expected, name
    return {'source_manifest_sha256': sha(manifest_path)}


def _parent_paths():
    return {
        'config': PARENT / 'config.json',
        'development_exit': ROOT / 'campaign-v10-development-exit.json',
        'iteration': PARENT / 'iteration.json',
        'paired_cases': PARENT / 'development/paired-cases.json',
        'paired_rows': PARENT / 'development/paired-rows.jsonl',
        'paired_summary': PARENT / 'development/paired-summary.json',
        'prepare_done': PARENT / 'prepare/DONE.json',
        'selection': PARENT / 'development/selection.json',
        'supervisor_receipt': ROOT / 'campaign-v10-supervisor.json',
        'tokenizer_audit': ROOT / 'campaign-v10-development-tokenizer-audit.json',
        'verdict': PARENT / 'development/REJECTED.json',
    }


def verify_parent():
    audit_path = ROOT / 'independent-development-validation-v10.json'
    assert sha(audit_path) == PARENT_AUDIT_SHA256
    audit = read(audit_path)
    assert audit.get('schema_version') == 'independent-scale72-development-validation/v1'
    assert audit.get('campaign') == 'campaign-v10' and audit.get('protocol_valid') is True
    assert audit.get('scientific_acceptance_passed') is False
    assert audit.get('driver_accepted') is False and audit.get('verdict') == 'REJECTED.json'
    assert not (PARENT / 'final').exists()
    verdict = read(PARENT / 'development/REJECTED.json')
    assert verdict.get('accepted') is False and verdict.get('final_has_not_run') is True
    supervisor = read(ROOT / 'campaign-v10-supervisor.json')
    assert supervisor.get('status') == 'development_rejected'
    assert [(row['stage'], row['exit_code']) for row in supervisor['completed']] == [
        ('smoke', 0), ('train', 0), ('development', 2)]
    paths = _parent_paths()
    assert set(audit['artifact_sha256']) == set(paths) | {'validator'}
    assert isinstance(audit['artifact_sha256']['validator'], str)
    assert len(audit['artifact_sha256']['validator']) == 64
    for name, path in paths.items():
        assert audit['artifact_sha256'][name] == sha(path), name
    expected_selection = {
        f'selection-step-{step:05d}{suffix}'
        for step in (0, 128, 256, 384, 512)
        for suffix in ('.jsonl', '.summary.json')
    }
    assert set(audit['selection_artifact_sha256']) == expected_selection
    for name, expected in audit['selection_artifact_sha256'].items():
        assert Path(name).name == name and sha(PARENT / 'development' / name) == expected

    train_done_path = PARENT / 'train/DONE.json'
    train_done = read(train_done_path)
    expected_parent_checkpoints = {f'step-{step:05d}.pt' for step in (0, 128, 256, 384, 512)}
    assert set(train_done['checkpoint_sha256']) == expected_parent_checkpoints
    proof_path = PARENT / 'train/residual-only-checkpoint-proof.json'
    proof = read(proof_path)
    assert proof.get('schema_version') == 'scale72-residual-only-checkpoint-proof/v1'
    assert proof.get('validation_passed') is True and proof.get('cpu_only') is True
    assert proof.get('campaign') == 'campaign-v10'
    assert proof.get('step0_matches_v7_all_state') is True
    assert proof.get('frozen_state_bit_identical_all_checkpoints') is True
    assert proof.get('checkpoint_sha256') == train_done['checkpoint_sha256']
    assert proof.get('train_done_sha256') == sha(train_done_path)
    proof_receipt = supervisor.get('residual_only_validation')
    assert isinstance(proof_receipt, dict) and proof_receipt.get('exit_code') == 0
    assert proof_receipt.get('artifact_sha256') == sha(proof_path)
    selection = read(PARENT / 'development/selection.json')
    assert selection.get('step') == 512
    assert selection.get('checkpoint_sha256') == train_done['checkpoint_sha256']['step-00512.pt']
    capture_path = PARENT / 'train/capture-manifest.json'
    assert capture_path.is_file()
    return {
        'parent_v10_independent_audit_sha256': PARENT_AUDIT_SHA256,
        'parent_v10_development_artifact_sha256': audit['artifact_sha256'],
        'parent_v10_selection_artifact_sha256': audit['selection_artifact_sha256'],
        'parent_v10_residual_only_proof_sha256': sha(proof_path),
        'parent_v10_train_done_sha256': sha(train_done_path),
        'parent_v10_capture_manifest_sha256': sha(capture_path),
        'parent_v10_selected_checkpoint_sha256': selection['checkpoint_sha256'],
    }


def verify_config(old, new, source=SOURCE):
    assert set(new) == set(old)
    for key, value in old.items():
        if key not in {'steps', 'excluded_identities', 'source_code_sha256'}:
            assert new[key] == value, key
    assert old['steps'] == 512 and new['steps'] == 1024
    assert old['rank'] == new['rank'] == 64
    assert old['lr'] == new['lr'] == 7.5e-6
    assert old['mapper_training_policy'] == new['mapper_training_policy'] == POLICY
    assert new['excluded_identities']['sha256'] == old['excluded_identities']['sha256']
    assert Path(new['excluded_identities']['path']).parent == source
    old_source, new_source = old['source_code_sha256'], new['source_code_sha256']
    assert set(old_source) == set(new_source)
    assert new_source['cross_family_scale72.py'] != old_source['cross_family_scale72.py']
    for name, value in old_source.items():
        if name != 'cross_family_scale72.py':
            assert new_source[name] == value, name
    manifest = read(source / 'deployment-manifest.json')
    for name, expected in new_source.items():
        deployed = f'research/router/research/real_kv_transfer/{name}'
        assert manifest['files'].get(deployed) == expected, name
    return {
        'old_steps': 512, 'new_steps': 1024, 'training_case_visits': 2,
        'checkpoint_steps': CHECKPOINT_STEPS, 'rank_unchanged': 64,
        'lr_unchanged': 7.5e-6, 'mapper_training_policy': POLICY,
        'changed_source_modules': ['cross_family_scale72.py'],
        'old_driver_sha256': old_source['cross_family_scale72.py'],
        'new_driver_sha256': new_source['cross_family_scale72.py'],
    }


def verify_prepared():
    parent = verify_parent()
    source = verify_source()
    old, new = read(PARENT / 'config.json'), read(OUTPUT / 'config.json')
    config = verify_config(old, new, SOURCE)
    hashes = read(OUTPUT / 'data/hashes.json')
    assert hashes == read(PARENT / 'data/hashes.json')
    for name in DATA_NAMES:
        assert hashes[name] == sha(OUTPUT / 'data' / name) == sha(PARENT / 'data' / name)
    prepared, iteration = read(OUTPUT / 'prepare/DONE.json'), read(OUTPUT / 'iteration.json')
    assert prepared['config_sha256'] == sha(OUTPUT / 'config.json')
    assert prepared['data_hash_manifest_sha256'] == sha(OUTPUT / 'data/hashes.json')
    assert prepared['parent_config_sha256'] == sha(PARENT / 'config.json')
    assert prepared['mapper_training_policy'] == POLICY
    for key, value in parent.items():
        assert prepared.get(key) == value, key
    assert iteration['schema_version'] == SCHEMA and iteration['parent_campaign'] == 'campaign-v10'
    assert iteration['new_config_sha256'] == sha(OUTPUT / 'config.json')
    assert iteration['new_prepare_done_sha256'] == sha(OUTPUT / 'prepare/DONE.json')
    assert iteration['parent_data_hashes'] == iteration['new_data_hashes'] == hashes
    assert iteration['scientific_change'] == SCIENTIFIC_CHANGE
    assert iteration['training_initialization'] == TRAINING_INITIALIZATION
    assert iteration['inherited_stages'] == []
    assert iteration['new_stages'] == ['smoke', 'train', 'development', 'final']
    assert iteration['final_has_not_run'] is True
    for key, value in {**parent, **config, **source}.items():
        assert iteration.get(key) == value, key
    parent_iteration = read(PARENT / 'iteration.json')
    for key in LINEAGE_FIELDS:
        assert iteration.get(key) == parent_iteration.get(key), key
    return {**parent, **config, **source, 'config_sha256': sha(OUTPUT / 'config.json'),
            'iteration_sha256': sha(OUTPUT / 'iteration.json'), 'data_hashes': hashes}
