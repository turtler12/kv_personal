"""Freeze paired-context training without changing any data or evaluation gates."""
from argparse import Namespace
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import time

ROOT = Path('/home/ubuntu/cross-family-scale72-20261003')
PARENT = ROOT / 'campaign-v4'
OUTPUT = ROOT / 'campaign-v5'
SOURCE = ROOT / 'src-v4'
DATA_NAMES = ['train.json', 'dev.json', 'test.json', 'warmup.json', 'final.json']


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, sort_keys=True)
        stream.write('\n')


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'CPU-only preparation required'
    lock = (ROOT / 'h100-campaign.lock').open('a')
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    assert not OUTPUT.exists(), 'Successor already exists; never overwrite'
    receipt = read(ROOT / 'campaign-v4-supervisor.json')
    assert receipt['status'] == 'development_rejected'
    assert [(row['stage'], row['exit_code']) for row in receipt['completed']] == [
        ('smoke', 0), ('train', 0), ('development', 2)]
    verdict = read(PARENT / 'development/REJECTED.json')
    assert not verdict['accepted'] and verdict['final_has_not_run']
    assert not (PARENT / 'final').exists(), 'Final outcomes must remain unseen'
    audit_path = SOURCE / 'independent-development-validation-v4.json'
    audit = read(audit_path)
    assert audit['protocol_valid'] and not audit['scientific_acceptance_passed']
    for key, path in {
        'paired_cases': PARENT / 'development/paired-cases.json',
        'paired_rows': PARENT / 'development/paired-rows.jsonl',
        'paired_summary': PARENT / 'development/paired-summary.json',
        'verdict': PARENT / 'development/REJECTED.json',
        'supervisor_receipt': ROOT / 'campaign-v4-supervisor.json',
    }.items():
        assert audit['artifact_sha256'][key] == sha(path), key
    manifest = read(SOURCE / 'deployment-manifest.json')
    assert manifest['version'] == 'src-v4'
    for name, expected in manifest['files'].items():
        assert sha(SOURCE / name) == expected, name
    from router.research.real_kv_transfer import cross_family_scale72 as campaign
    import torch
    assert not torch.cuda.is_initialized()
    old = read(PARENT / 'config.json')
    parent_hashes = read(PARENT / 'data/hashes.json')
    for name, expected in parent_hashes.items():
        assert sha(PARENT / 'data' / name) == expected, name
    args = Namespace(source=Path(old['source']), target=Path(old['target']),
                     output=OUTPUT, train_count=128, paired_counterfactual_training=True,
                     excluded_identities=SOURCE / 'historical-excluded-identities.json',
                     **{key: old[key] for key in ('seed', 'rank', 'steps', 'ridge', 'lr', 'mse_weight')})
    new = campaign._config(args)
    assert set(new) == set(old) | {'training_context_policy'}
    assert new['training_context_policy'] == campaign.PAIRED_TRAINING_POLICY
    for key in old:
        if key not in {'source_code_sha256', 'excluded_identities'}:
            assert new[key] == old[key], ('unexpected protocol change', key)
    assert new['excluded_identities']['sha256'] == old['excluded_identities']['sha256']
    changed = sorted(name for name in old['source_code_sha256']
                     if old['source_code_sha256'][name] != new['source_code_sha256'][name])
    assert changed == ['cross_family_scale.py', 'cross_family_scale72.py'], changed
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
        'schema_version': 'scale72-paired-training/v1', 'time': time.time(),
        'parent_campaign': PARENT.name, 'parent_config_sha256': sha(PARENT / 'config.json'),
        'parent_verdict_sha256': sha(PARENT / 'development/REJECTED.json'),
        'parent_supervisor_sha256': sha(ROOT / 'campaign-v4-supervisor.json'),
        'parent_independent_audit_sha256': sha(audit_path),
        'parent_data_hashes': parent_hashes,
        'new_config_sha256': sha(OUTPUT / 'config.json'),
        'new_prepare_done_sha256': sha(OUTPUT / 'prepare/DONE.json'),
        'new_data_hashes': hashes, 'changed_source_modules': changed,
        'scientific_change': 'paired original and counterfactual training; same 512-update budget',
        'training_initialization': 'fresh ridge fit and fresh AdamW; no checkpoint warm-start',
        'evaluation_data_byte_identical': DATA_NAMES,
        'inherited_stages': [], 'new_stages': ['smoke', 'train', 'development', 'final'],
        'final_has_not_run': True,
    }
    write(OUTPUT / 'iteration.json', iteration)
    campaign._validate_existing_campaign(args)
    assert not torch.cuda.is_initialized()
    print(json.dumps(iteration, indent=2))


if __name__ == '__main__':
    main()
