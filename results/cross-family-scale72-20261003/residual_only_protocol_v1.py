"""Shared CPU-only contract for the V7-to-V10 residual-only experiment."""

import hashlib
import json
from pathlib import Path


ROOT = Path('/home/ubuntu/cross-family-scale72-20261003')
SOURCE = ROOT / 'src-v9'
OUTPUT = ROOT / 'campaign-v10'
PARENT = ROOT / 'campaign-v7'
COMPARISON = ROOT / 'campaign-v9'
DATA_NAMES = ['train.json', 'dev.json', 'test.json', 'warmup.json', 'final.json']
SCHEMA = 'scale72-residual-only/v1'
POLICY = {
    'mode': 'residual-only',
    'trainable_parameters': ['down', 'up'],
    'frozen_parameters': ['weight', 'bias'],
    'immutable_buffers_after_ridge': ['selected', 'x_mean', 'x_scale', 'y_mean', 'y_scale'],
}
SCIENTIFIC_CHANGE = (
    'mapper training from full affine+residual to residual-only; '
    'all other protocol fields unchanged'
)
TRAINING_INITIALIZATION = 'fresh ridge fit, captures, and AdamW; no inherited stages or checkpoints'
V7_AUDIT_SHA256 = 'be4d1a504667c37b197861a5d3b5d0e4d8d2aa7e42365c2b7260607a60ae54f9'
V9_AUDIT_SHA256 = '5e5e282b73b9a641c1466d9e944a7500ad5a82e0c4bcc7516f720559292a44c6'
DRIFT_SHA256 = 'cbed8968fe6671fe5c1028cbeae224096ef9d41871d028e49a61b21ef9c5b9b8'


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
    assert manifest.get('version') == 'src-v9'
    for name, expected in manifest.get('files', {}).items():
        assert sha(SOURCE / name) == expected, name
    return {'source_manifest_sha256': sha(manifest_path), 'source_files': manifest['files']}


def _campaign_paths(campaign):
    name = campaign.name
    return {
        'config': campaign / 'config.json',
        'development_exit': ROOT / f'{name}-development-exit.json',
        'iteration': campaign / 'iteration.json',
        'paired_cases': campaign / 'development/paired-cases.json',
        'paired_rows': campaign / 'development/paired-rows.jsonl',
        'paired_summary': campaign / 'development/paired-summary.json',
        'prepare_done': campaign / 'prepare/DONE.json',
        'selection': campaign / 'development/selection.json',
        'supervisor_receipt': ROOT / f'{name}-supervisor.json',
        'tokenizer_audit': ROOT / f'{name}-development-tokenizer-audit.json',
        'verdict': campaign / 'development/REJECTED.json',
    }


def _verify_rejected(campaign, audit_path, expected_sha):
    assert sha(audit_path) == expected_sha
    audit = read(audit_path)
    assert audit.get('schema_version') == 'independent-scale72-development-validation/v1'
    assert audit.get('campaign') == campaign.name
    assert audit.get('protocol_valid') is True
    assert audit.get('scientific_acceptance_passed') is False
    assert audit.get('driver_accepted') is False
    assert audit.get('verdict') == 'REJECTED.json'
    assert not (campaign / 'final').exists()
    verdict = read(campaign / 'development/REJECTED.json')
    assert verdict.get('accepted') is False and verdict.get('final_has_not_run') is True
    receipt = read(ROOT / f'{campaign.name}-supervisor.json')
    assert receipt.get('status') == 'development_rejected'
    assert [(row['stage'], row['exit_code']) for row in receipt['completed']] == [
        ('smoke', 0), ('train', 0), ('development', 2)]
    paths = _campaign_paths(campaign)
    assert set(audit['artifact_sha256']) == set(paths) | {'validator'}
    validator = audit['artifact_sha256']['validator']
    assert isinstance(validator, str) and len(validator) == 64
    for name, path in paths.items():
        assert audit['artifact_sha256'][name] == sha(path), (campaign.name, name)
    expected_selection = {
        f'selection-step-{step:05d}{suffix}'
        for step in (0, 128, 256, 384, 512)
        for suffix in ('.jsonl', '.summary.json')
    }
    assert set(audit['selection_artifact_sha256']) == expected_selection
    for name, expected in audit['selection_artifact_sha256'].items():
        assert Path(name).name == name
        assert sha(campaign / 'development' / name) == expected
    return audit


def verify_parents():
    v7_path = ROOT / 'independent-development-validation-v7.json'
    v9_path = ROOT / 'independent-development-validation-v9.json'
    v7 = _verify_rejected(PARENT, v7_path, V7_AUDIT_SHA256)
    v9 = _verify_rejected(COMPARISON, v9_path, V9_AUDIT_SHA256)
    drift_path = ROOT / 'mapper-drift-diagnostic-v1-independent-validation.json'
    assert sha(drift_path) == DRIFT_SHA256
    drift = read(drift_path)
    assert drift.get('schema_version') == 'scale72-mapper-drift-independent-validation/v1'
    assert drift.get('valid') is True
    assert all(drift.get('checks', {}).values())
    assert drift.get('scope', {}).get('analytical_parameters_only') is True
    assert drift['scope'].get('evaluation_or_final_data_accessed') is False
    for name, expected in drift['artifact_sha256'].items():
        path = Path(name)
        assert not path.is_absolute() and '..' not in path.parts and path.as_posix() == name
        assert sha(ROOT / name) == expected, name
    return {
        'parent_v7_independent_audit_sha256': V7_AUDIT_SHA256,
        'comparison_v9_independent_audit_sha256': V9_AUDIT_SHA256,
        'mapper_drift_diagnostic_sha256': DRIFT_SHA256,
        'parent_v7_development_artifact_sha256': v7['artifact_sha256'],
        'parent_v7_selection_artifact_sha256': v7['selection_artifact_sha256'],
        'comparison_v9_development_artifact_sha256': v9['artifact_sha256'],
        'comparison_v9_selection_artifact_sha256': v9['selection_artifact_sha256'],
    }


def verify_config(old, new, source=SOURCE):
    assert set(new) == set(old) | {'mapper_training_policy'}
    for key, value in old.items():
        if key not in {'excluded_identities', 'source_code_sha256'}:
            assert new[key] == value, key
    assert old['rank'] == new['rank'] == 64
    assert old['lr'] == new['lr'] == 7.5e-6
    assert new['mapper_training_policy'] == POLICY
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
        'old_rank': 64,
        'new_rank': 64,
        'lr_unchanged': 7.5e-6,
        'mapper_training_policy': POLICY,
        'changed_source_modules': ['cross_family_scale72.py'],
        'old_driver_sha256': old_source['cross_family_scale72.py'],
        'new_driver_sha256': new_source['cross_family_scale72.py'],
    }


def verify_prepared():
    parents = verify_parents()
    verify_source()
    old, new = read(PARENT / 'config.json'), read(OUTPUT / 'config.json')
    config_meta = verify_config(old, new, SOURCE)
    hashes = read(OUTPUT / 'data/hashes.json')
    parent_hashes = read(PARENT / 'data/hashes.json')
    assert hashes == parent_hashes
    for name in DATA_NAMES:
        assert hashes[name] == sha(OUTPUT / 'data' / name) == sha(PARENT / 'data' / name)
    prepared, iteration = read(OUTPUT / 'prepare/DONE.json'), read(OUTPUT / 'iteration.json')
    assert prepared['config_sha256'] == sha(OUTPUT / 'config.json')
    assert prepared['data_hash_manifest_sha256'] == sha(OUTPUT / 'data/hashes.json')
    assert prepared['parent_config_sha256'] == sha(PARENT / 'config.json')
    assert prepared['mapper_training_policy'] == POLICY
    assert all(prepared.get(key) == value for key, value in parents.items()
               if key.endswith('_audit_sha256') or key == 'mapper_drift_diagnostic_sha256')
    assert iteration['schema_version'] == SCHEMA
    assert iteration['parent_campaign'] == 'campaign-v7'
    assert iteration['comparison_campaign'] == 'campaign-v9'
    assert iteration['new_config_sha256'] == sha(OUTPUT / 'config.json')
    assert iteration['new_prepare_done_sha256'] == sha(OUTPUT / 'prepare/DONE.json')
    assert iteration['parent_data_hashes'] == iteration['new_data_hashes'] == hashes
    assert iteration['mapper_training_policy'] == POLICY
    assert iteration['scientific_change'] == SCIENTIFIC_CHANGE
    assert iteration['training_initialization'] == TRAINING_INITIALIZATION
    assert iteration['inherited_stages'] == []
    assert iteration['new_stages'] == ['smoke', 'train', 'development', 'final']
    assert iteration['final_has_not_run'] is True
    for key, value in parents.items():
        assert iteration.get(key) == value, key
    return {**parents, **config_meta, 'config_sha256': sha(OUTPUT / 'config.json'),
            'iteration_sha256': sha(OUTPUT / 'iteration.json'), 'data_hashes': hashes}
