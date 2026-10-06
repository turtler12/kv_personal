"""Freeze the lower-learning-rate successor using CPU-only metadata work."""

from argparse import Namespace
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import time
from copy import deepcopy


ROOT = Path('/home/ubuntu/cross-family-scale72-20261003')
PARENT = ROOT / 'campaign-v6'
OUTPUT = ROOT / 'campaign-v7'
SOURCE = ROOT / 'src-v6'
DATA_NAMES = ['train.json', 'dev.json', 'test.json', 'warmup.json', 'final.json']
OLD_LR = 1e-5
NEW_LR = 7.5e-6
ITERATION_SCHEMA = 'scale72-lower-lr/v1'
SCIENTIFIC_CHANGE = 'learning rate 1e-5 to 7.5e-6; all other protocol fields unchanged'
TRAINING_INITIALIZATION = 'fresh ridge fit, captures, and AdamW; no inherited stages or checkpoints'
DEVELOPMENT_AUDIT_SCHEMA = 'independent-scale72-development-validation/v1'
DEVELOPMENT_AUDIT = ROOT / 'independent-development-validation-v6.json'
PARENT_VALIDATOR_SHA256 = 'cd5434df02433a45b2ee43dac584bf84534077b42817806ebe80eb4842d9a3b2'
PARENT_RECHECK_SHA256 = '78c0e39150677f8105b151b7ea7132d27cdb04cef9f6aeda3231d9faeb7e1fbb'
RIDGE_PATHS = {
    'parent_ridge_diagnostic_independent_audit_sha256': ROOT / 'independent-ridge-diagnostic-v1-validation.json',
    'parent_ridge_diagnostic_result_sha256': ROOT / 'ridge-diagnostic-v1/result.json',
    'parent_ridge_diagnostic_done_sha256': ROOT / 'ridge-diagnostic-v1/DONE.json',
    'parent_ridge_diagnostic_supervisor_sha256': ROOT / 'ridge-diagnostic-v1-supervisor.json',
    'parent_ridge_diagnostic_exit_sha256': ROOT / 'ridge-diagnostic-v1-exit.json',
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, sort_keys=True)
        stream.write('\n')


def parent_artifact_paths():
    return {
        'config': PARENT / 'config.json',
        'development_exit': ROOT / 'campaign-v6-development-exit.json',
        'iteration': PARENT / 'iteration.json',
        'paired_cases': PARENT / 'development/paired-cases.json',
        'paired_rows': PARENT / 'development/paired-rows.jsonl',
        'paired_summary': PARENT / 'development/paired-summary.json',
        'prepare_done': PARENT / 'prepare/DONE.json',
        'selection': PARENT / 'development/selection.json',
        'supervisor_receipt': ROOT / 'campaign-v6-supervisor.json',
        'tokenizer_audit': ROOT / 'campaign-v6-development-tokenizer-audit.json',
        'verdict': PARENT / 'development/REJECTED.json',
    }


def require_rejected_parent():
    audit = read(DEVELOPMENT_AUDIT)
    assert audit.get('schema_version') == DEVELOPMENT_AUDIT_SCHEMA
    assert audit.get('campaign') == PARENT.name
    assert audit.get('protocol_valid') is True
    assert audit.get('scientific_acceptance_passed') is False
    assert audit.get('driver_accepted') is False
    receipt = read(ROOT / 'campaign-v6-supervisor.json')
    assert receipt.get('status') == 'development_rejected'
    assert [(row['stage'], row['exit_code']) for row in receipt.get('completed', [])] == [
        ('smoke', 0), ('train', 0), ('development', 2)]
    verdict = read(PARENT / 'development/REJECTED.json')
    assert verdict.get('accepted') is False and verdict.get('final_has_not_run') is True
    assert not (PARENT / 'final').exists(), 'parent final outcomes must remain unseen'
    paths = parent_artifact_paths()
    assert set(audit.get('artifact_sha256', {})) == set(paths) | {'validator'}
    assert audit['artifact_sha256']['validator'] == PARENT_VALIDATOR_SHA256
    for name, path in paths.items():
        assert path.is_file(), f'missing parent evidence: {path}'
        assert audit['artifact_sha256'][name] == sha(path), name
    selection_hashes = audit.get('selection_artifact_sha256', {})
    expected_selection = {
        f'selection-step-{step:05d}{suffix}'
        for step in (0, 128, 256, 384, 512)
        for suffix in ('.jsonl', '.summary.json')
    }
    assert set(selection_hashes) == expected_selection
    for name, expected in selection_hashes.items():
        assert Path(name).name == name
        assert sha(PARENT / 'development' / name) == expected, name
    recheck_path = SOURCE / 'independent-development-validation-v6-recheck-v1.json'
    validator_path = SOURCE / 'validate_results.py'
    assert sha(recheck_path) == PARENT_RECHECK_SHA256
    recheck = read(recheck_path)
    assert recheck.get('schema_version') == DEVELOPMENT_AUDIT_SCHEMA
    assert recheck.get('protocol_valid') is True
    assert recheck.get('scientific_acceptance_passed') is False
    assert recheck.get('driver_accepted') is False
    assert recheck['artifact_sha256']['validator'] == sha(validator_path)
    normalized = deepcopy(recheck)
    normalized['artifact_sha256']['validator'] = audit['artifact_sha256']['validator']
    assert normalized == audit, 'current-validator V6 recheck differs beyond validator metadata'
    return audit, sha(recheck_path), sha(validator_path)


def require_ridge_bindings(parent_iteration):
    bindings = {}
    for field, path in RIDGE_PATHS.items():
        assert path.is_file(), f'missing ridge evidence: {path}'
        value = sha(path)
        parent_field = field.removeprefix('parent_')
        assert parent_iteration.get(parent_field) == value, field
        bindings[field] = value
    done = read(RIDGE_PATHS['parent_ridge_diagnostic_done_sha256'])
    assert done.get('result_sha256') == bindings['parent_ridge_diagnostic_result_sha256']
    return bindings


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'CPU-only preparation required'
    lock = (ROOT / 'h100-campaign.lock').open('a')
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    assert not OUTPUT.exists(), 'successor already exists; never overwrite'
    parent_audit, parent_recheck_sha, parent_recheck_validator_sha = require_rejected_parent()
    manifest = read(SOURCE / 'deployment-manifest.json')
    assert manifest.get('version') == 'src-v6'
    for name, expected in manifest.get('files', {}).items():
        assert sha(SOURCE / name) == expected, name

    from router.research.real_kv_transfer import cross_family_scale72 as campaign
    import torch

    assert not torch.cuda.is_initialized()
    old = read(PARENT / 'config.json')
    assert old.get('lr') == OLD_LR
    parent_hashes = read(PARENT / 'data/hashes.json')
    for name in DATA_NAMES:
        assert parent_hashes.get(name) == sha(PARENT / 'data' / name), name
    args = Namespace(
        source=Path(old['source']), target=Path(old['target']), output=OUTPUT,
        train_count=128, paired_counterfactual_training=True, ridge_accumulation='fp64',
        excluded_identities=SOURCE / 'historical-excluded-identities.json',
        seed=old['seed'], rank=old['rank'], steps=old['steps'], ridge=old['ridge'],
        lr=NEW_LR, mse_weight=old['mse_weight'],
    )
    new = campaign._config(args)
    assert set(new) == set(old)
    for key, value in old.items():
        if key not in {'lr', 'excluded_identities'}:
            assert new[key] == value, ('unexpected protocol change', key)
    assert new['lr'] == NEW_LR
    assert new['excluded_identities']['sha256'] == old['excluded_identities']['sha256']
    assert Path(new['excluded_identities']['path']).parent == SOURCE
    assert new['source_code_sha256'] == old['source_code_sha256']
    assert new['ridge_fit_policy'] == old['ridge_fit_policy']
    assert new['training_context_policy'] == old['training_context_policy']
    for name, expected in new['source_code_sha256'].items():
        deployed_name = f'research/router/research/real_kv_transfer/{name}'
        assert manifest['files'].get(deployed_name) == expected, name

    parent_iteration = read(PARENT / 'iteration.json')
    ridge_bindings = require_ridge_bindings(parent_iteration)
    parent_prefill = parent_iteration.get('parent_prefill_source_sha256')
    assert isinstance(parent_prefill, str) and len(parent_prefill) == 64
    OUTPUT.mkdir()
    (OUTPUT / 'data').mkdir()
    for name in DATA_NAMES:
        shutil.copyfile(PARENT / 'data' / name, OUTPUT / 'data' / name)
        assert sha(OUTPUT / 'data' / name) == parent_hashes[name]
    hashes = {name: sha(OUTPUT / 'data' / name) for name in DATA_NAMES}
    write(OUTPUT / 'data/hashes.json', hashes)
    write(OUTPUT / 'config.json', new)
    write(OUTPUT / 'prepare/DONE.json', {
        'time': time.time(),
        'config_sha256': sha(OUTPUT / 'config.json'),
        'data_hash_manifest_sha256': sha(OUTPUT / 'data/hashes.json'),
        'excluded_identities_sha256': sha(args.excluded_identities),
        'excluded_identity_count': 1004,
        'frozen_identity_count': 424,
        'parent_config_sha256': sha(PARENT / 'config.json'),
        'parent_independent_audit_sha256': sha(DEVELOPMENT_AUDIT),
        'old_lr': OLD_LR,
        'new_lr': NEW_LR,
        'gpu_used': False,
    })
    iteration = {
        'schema_version': ITERATION_SCHEMA,
        'time': time.time(),
        'parent_campaign': PARENT.name,
        'parent_config_sha256': sha(PARENT / 'config.json'),
        'parent_verdict_sha256': sha(PARENT / 'development/REJECTED.json'),
        'parent_supervisor_sha256': sha(ROOT / 'campaign-v6-supervisor.json'),
        'parent_independent_audit_sha256': sha(DEVELOPMENT_AUDIT),
        'parent_recheck_audit_sha256': parent_recheck_sha,
        'parent_recheck_validator_sha256': parent_recheck_validator_sha,
        'parent_development_artifact_sha256': parent_audit['artifact_sha256'],
        'parent_selection_artifact_sha256': parent_audit['selection_artifact_sha256'],
        'parent_data_hashes': parent_hashes,
        'new_config_sha256': sha(OUTPUT / 'config.json'),
        'new_prepare_done_sha256': sha(OUTPUT / 'prepare/DONE.json'),
        'new_data_hashes': hashes,
        'changed_source_modules': [],
        'source_code_sha256_unchanged': True,
        'old_lr': OLD_LR,
        'new_lr': NEW_LR,
        **ridge_bindings,
        'parent_prefill_source_sha256': parent_prefill,
        'ridge_fit_policy': old['ridge_fit_policy'],
        'scientific_change': SCIENTIFIC_CHANGE,
        'training_initialization': TRAINING_INITIALIZATION,
        'evaluation_data_byte_identical': DATA_NAMES,
        'inherited_stages': [],
        'new_stages': ['smoke', 'train', 'development', 'final'],
        'final_has_not_run': True,
    }
    write(OUTPUT / 'iteration.json', iteration)
    campaign._validate_existing_campaign(args)
    assert not torch.cuda.is_initialized()
    print(json.dumps(iteration, indent=2))


if __name__ == '__main__':
    main()
