"""Freeze the FP64-ridge successor using only CPU metadata work.

This is a candidate preparer.  It deliberately refuses to run until an
independent completed ridge diagnostic supplies evidence that the frozen v5
FP32 solve is bad and its FP64 counterpart is good.
"""
from argparse import Namespace
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import time

ROOT = Path('/home/ubuntu/cross-family-scale72-20261003')
PARENT = ROOT / 'campaign-v5'
OUTPUT = ROOT / 'campaign-v6'
SOURCE = ROOT / 'src-v5'
DATA_NAMES = ['train.json', 'dev.json', 'test.json', 'warmup.json', 'final.json']
PARENT_PREFILL_SHA256 = '542ba2ee0813eac1f519889013205e83db3e19f28d3ab3f5c18e0919fda2f399'
PREFILL_MANIFEST_PATH = 'research/router/research/real_kv_transfer/cross_family_prefill.py'
RIDGE_POLICY = {
    'normalization': 'fp32', 'accumulation': 'fp64',
    'statistics': 'normalized_by_rows', 'solve': 'fp64_cholesky',
    'chunk_rows': 8192, 'state_dtype': 'fp32',
    'regularization_objective_unchanged': True,
}
DIAGNOSTIC_AUDIT_SCHEMA = 'independent-scale72-ridge-diagnostic-validation/v1'
DIAGNOSTIC_AUDIT = ROOT / 'independent-ridge-diagnostic-v1-validation.json'
DIAGNOSTIC_FILES = {
    'ridge_diagnostic_done_sha256': ROOT / 'ridge-diagnostic-v1/DONE.json',
    'ridge_diagnostic_result_sha256': ROOT / 'ridge-diagnostic-v1/result.json',
    'ridge_diagnostic_supervisor_sha256': ROOT / 'ridge-diagnostic-v1-supervisor.json',
    'ridge_diagnostic_exit_sha256': ROOT / 'ridge-diagnostic-v1-exit.json',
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


def require_ridge_diagnostic():
    """Return immutable diagnostic hashes only after independent validation.

    Required independent-audit contract (intentionally explicit):
      schema_version; validation_passed; numerical_defect_confirmed;
      fp64_repair_supported; artifact_sha256 for each diagnostic receipt.
    No result threshold is duplicated here; the independent audit owns it.
    """
    audit = read(DIAGNOSTIC_AUDIT)
    assert audit.get('schema_version') == DIAGNOSTIC_AUDIT_SCHEMA
    assert audit.get('validation_passed') is True
    assert audit.get('numerical_defect_confirmed') is True
    assert audit.get('fp64_repair_supported') is True
    audit_fields = {
        'ridge_diagnostic_done_sha256': 'done',
        'ridge_diagnostic_result_sha256': 'result',
        'ridge_diagnostic_supervisor_sha256': 'supervisor_receipt',
        'ridge_diagnostic_exit_sha256': 'exit_receipt',
    }
    for field, path in DIAGNOSTIC_FILES.items():
        assert path.is_file(), f'missing diagnostic evidence: {path}'
        assert audit.get('artifact_sha256', {}).get(audit_fields[field]) == sha(path), field
    done = read(DIAGNOSTIC_FILES['ridge_diagnostic_done_sha256'])
    result = read(DIAGNOSTIC_FILES['ridge_diagnostic_result_sha256'])
    receipt = read(DIAGNOSTIC_FILES['ridge_diagnostic_supervisor_sha256'])
    exit_receipt = read(DIAGNOSTIC_FILES['ridge_diagnostic_exit_sha256'])
    assert done.get('result_sha256') == sha(DIAGNOSTIC_FILES['ridge_diagnostic_result_sha256'])
    assert receipt.get('status') == 'complete' and receipt.get('exit_code') == 0
    assert exit_receipt.get('exit_code') == 0
    assert result.get('schema_version') == 'cross-family-scale72-ridge-diagnostic/v1'
    return {
        'ridge_diagnostic_independent_audit_sha256': sha(DIAGNOSTIC_AUDIT),
        **{field: sha(path) for field, path in DIAGNOSTIC_FILES.items()},
    }


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'CPU-only preparation required'
    lock = (ROOT / 'h100-campaign.lock').open('a')
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    assert not OUTPUT.exists(), 'Successor already exists; never overwrite'
    diagnostic_hashes = require_ridge_diagnostic()
    receipt = read(ROOT / 'campaign-v5-supervisor.json')
    assert receipt['status'] == 'development_rejected'
    assert [(row['stage'], row['exit_code']) for row in receipt['completed']] == [
        ('smoke', 0), ('train', 0), ('development', 2)]
    verdict = read(PARENT / 'development/REJECTED.json')
    assert not verdict['accepted'] and verdict['final_has_not_run']
    assert not (PARENT / 'final').exists(), 'Final outcomes must remain unseen'
    audit_path = SOURCE / 'independent-development-validation-v5.json'
    audit = read(audit_path)
    assert audit['protocol_valid'] and not audit['scientific_acceptance_passed']
    for key, path in {
        'paired_cases': PARENT / 'development/paired-cases.json',
        'paired_rows': PARENT / 'development/paired-rows.jsonl',
        'paired_summary': PARENT / 'development/paired-summary.json',
        'verdict': PARENT / 'development/REJECTED.json',
        'supervisor_receipt': ROOT / 'campaign-v5-supervisor.json',
    }.items():
        assert audit['artifact_sha256'][key] == sha(path), key
    manifest = read(SOURCE / 'deployment-manifest.json')
    assert manifest['version'] == 'src-v5'
    for name, expected in manifest['files'].items():
        assert sha(SOURCE / name) == expected, name
    from router.research.real_kv_transfer import cross_family_scale72 as campaign
    import torch
    assert not torch.cuda.is_initialized()
    old = read(PARENT / 'config.json')
    parent_hashes = read(PARENT / 'data/hashes.json')
    parent_source = Path(old['excluded_identities']['path']).parent
    parent_manifest = read(parent_source / 'deployment-manifest.json')
    parent_prefill = parent_manifest['files'][PREFILL_MANIFEST_PATH]
    assert parent_prefill == PARENT_PREFILL_SHA256
    for name, expected in parent_hashes.items():
        assert sha(PARENT / 'data' / name) == expected, name
    args = Namespace(
        source=Path(old['source']), target=Path(old['target']), output=OUTPUT,
        train_count=128, paired_counterfactual_training=True, ridge_accumulation='fp64',
        excluded_identities=SOURCE / 'historical-excluded-identities.json',
        **{key: old[key] for key in ('seed', 'rank', 'steps', 'ridge', 'lr', 'mse_weight')},
    )
    new = campaign._config(args)
    assert set(new) == set(old) | {'ridge_fit_policy'}
    assert new['training_context_policy'] == campaign.PAIRED_TRAINING_POLICY
    assert new['ridge_fit_policy'] == RIDGE_POLICY
    for key in old:
        if key not in {'source_code_sha256', 'excluded_identities'}:
            assert new[key] == old[key], ('unexpected protocol change', key)
    assert new['excluded_identities']['sha256'] == old['excluded_identities']['sha256']
    old_hashes, new_hashes = old['source_code_sha256'], new['source_code_sha256']
    assert set(new_hashes) == set(old_hashes) | {'cross_family_prefill.py'}
    assert new_hashes['cross_family_prefill.py'] == manifest['files'][PREFILL_MANIFEST_PATH]
    assert new_hashes['cross_family_prefill.py'] != parent_prefill
    changed_existing = sorted(name for name in old_hashes if old_hashes[name] != new_hashes[name])
    assert changed_existing == ['cross_family_scale72.py'], changed_existing
    changed = ['cross_family_prefill.py', 'cross_family_scale72.py']
    OUTPUT.mkdir()
    (OUTPUT / 'data').mkdir()
    for name in DATA_NAMES:
        shutil.copyfile(PARENT / 'data' / name, OUTPUT / 'data' / name)
        assert sha(OUTPUT / 'data' / name) == parent_hashes[name]
    hashes = {name: sha(OUTPUT / 'data' / name) for name in DATA_NAMES}
    write(OUTPUT / 'data/hashes.json', hashes)
    write(OUTPUT / 'config.json', new)
    write(OUTPUT / 'prepare/DONE.json', {
        'time': time.time(), 'config_sha256': sha(OUTPUT / 'config.json'),
        'data_hash_manifest_sha256': sha(OUTPUT / 'data/hashes.json'),
        'excluded_identities_sha256': sha(args.excluded_identities),
        'excluded_identity_count': 1004, 'frozen_identity_count': 424, 'gpu_used': False,
    })
    iteration = {
        'schema_version': 'scale72-fp64-ridge/v1', 'time': time.time(),
        'parent_campaign': PARENT.name, 'parent_config_sha256': sha(PARENT / 'config.json'),
        'parent_verdict_sha256': sha(PARENT / 'development/REJECTED.json'),
        'parent_supervisor_sha256': sha(ROOT / 'campaign-v5-supervisor.json'),
        'parent_independent_audit_sha256': sha(audit_path), 'parent_data_hashes': parent_hashes,
        'new_config_sha256': sha(OUTPUT / 'config.json'),
        'new_prepare_done_sha256': sha(OUTPUT / 'prepare/DONE.json'),
        'new_data_hashes': hashes, 'changed_source_modules': changed,
        'added_source_hash_keys': ['cross_family_prefill.py'],
        'parent_prefill_source_sha256': parent_prefill,
        'ridge_fit_policy': RIDGE_POLICY,
        'scientific_change': 'FP64 ridge accumulation and solve; same objective and paired training',
        'training_initialization': 'fresh ridge fit and fresh AdamW; no checkpoint warm-start',
        'evaluation_data_byte_identical': DATA_NAMES,
        'inherited_stages': [], 'new_stages': ['smoke', 'train', 'development', 'final'],
        'final_has_not_run': True, **diagnostic_hashes,
    }
    write(OUTPUT / 'iteration.json', iteration)
    campaign._validate_existing_campaign(args)
    assert not torch.cuda.is_initialized()
    print(json.dumps(iteration, indent=2))


if __name__ == '__main__':
    main()
