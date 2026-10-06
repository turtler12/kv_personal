"""Freeze an evaluation-only successor without changing data or trained weights."""
from argparse import Namespace
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import time

ROOT = Path('/home/ubuntu/cross-family-scale72-20261003')
PARENT = ROOT / 'campaign-v2'
OUTPUT = ROOT / 'campaign-v3'
SOURCE = ROOT / 'src-v2'
ALLOWED = {'cross_family_scale72.py', 'cross_family_scale_eval.py',
           'cross_family_sparse_experiment.py'}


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
    supervisor = read(ROOT / 'campaign-v2-supervisor.json')
    assert supervisor['status'] == 'failed' and supervisor['stage'] == 'development'
    assert [(x['stage'], x['exit_code']) for x in supervisor['completed']] == [
        ('smoke', 0), ('train', 0), ('development', 1)]
    assert not (PARENT / 'final').exists(), 'Final outcomes must remain unseen'
    manifest = read(SOURCE / 'deployment-manifest.json')
    assert manifest['version'] == 'src-v2'
    for name, expected in manifest['files'].items():
        assert sha(SOURCE / name) == expected, name

    from router.research.real_kv_transfer import cross_family_scale72 as campaign
    import torch
    assert not torch.cuda.is_initialized()
    old = read(PARENT / 'config.json')
    prepared = read(PARENT / 'prepare/DONE.json')
    assert prepared['config_sha256'] == sha(PARENT / 'config.json')
    assert prepared['data_hash_manifest_sha256'] == sha(PARENT / 'data/hashes.json')
    old_sources = old['source_code_sha256']
    new_sources = campaign._source_hashes()
    assert set(old_sources) == set(new_sources)
    changed = {name for name in old_sources if old_sources[name] != new_sources[name]}
    assert changed == ALLOWED, changed
    args = Namespace(source=Path(old['source']), target=Path(old['target']),
                     output=OUTPUT, excluded_identities=SOURCE / 'historical-excluded-identities.json',
                     **{key: old[key] for key in ('seed', 'rank', 'steps', 'ridge', 'lr', 'mse_weight')})
    new = campaign._config(args)
    assert set(new) == set(old) | {'development_control_policy'}
    for key in old:
        if key not in {'source_code_sha256', 'excluded_identities'}:
            assert new[key] == old[key], ('unexpected protocol change', key)
    assert new['excluded_identities']['sha256'] == old['excluded_identities']['sha256']
    campaign._validate_smoke(PARENT)
    campaign._validate_checkpoint_hashes(PARENT)
    hashes = read(PARENT / 'data/hashes.json')
    for name, expected in hashes.items():
        assert sha(PARENT / 'data' / name) == expected

    OUTPUT.mkdir()
    shutil.copytree(PARENT / 'data', OUTPUT / 'data')
    for name, expected in hashes.items():
        assert sha(OUTPUT / 'data' / name) == expected
    # Only links on this original host; no tensors or checkpoints are transferred.
    (OUTPUT / 'train').symlink_to(PARENT / 'train', target_is_directory=True)
    (OUTPUT / 'smoke').symlink_to(PARENT / 'smoke', target_is_directory=True)
    write(OUTPUT / 'config.json', new)
    successor_prepared = {**prepared, 'config_sha256': sha(OUTPUT / 'config.json'),
                          'time': time.time(), 'inherited_from': str(PARENT),
                          'data_regenerated': False}
    write(OUTPUT / 'prepare/DONE.json', successor_prepared)
    selection = read(PARENT / 'development/selection.json')
    recovery = {
        'schema_version': 'scale72-evaluation-recovery/v1', 'time': time.time(),
        'reason': 'Expanded development questions include unchanged counterfactual answers; explicitly run them and add stratified control gates without altering frozen data or weights.',
        'parent_campaign': PARENT.name, 'parent_root': str(PARENT),
        'parent_config_sha256': sha(PARENT / 'config.json'),
        'parent_prepare_done_sha256': sha(PARENT / 'prepare/DONE.json'),
        'parent_train_done_sha256': sha(PARENT / 'train/DONE.json'),
        'parent_smoke_done_sha256': sha(PARENT / 'smoke/DONE.json'),
        'parent_supervisor_sha256': sha(ROOT / 'campaign-v2-supervisor.json'),
        'parent_selected_checkpoint_sha256': selection['checkpoint_sha256'],
        'parent_paired_cases_sha256': sha(PARENT / 'development/paired-cases.json'),
        'frozen_data_hashes': hashes,
        'checkpoint_sha256': read(PARENT / 'train/DONE.json')['checkpoint_sha256'],
        'changed_source_modules': sorted(changed), 'allowed_source_changes': sorted(ALLOWED),
        'new_config_sha256': sha(OUTPUT / 'config.json'),
        'new_prepare_done_sha256': sha(OUTPUT / 'prepare/DONE.json'),
        'inherited_stages': ['smoke', 'train'], 'new_stages': ['development', 'final'],
        'final_has_not_run': True,
    }
    write(OUTPUT / 'recovery.json', recovery)
    campaign._validate_existing_campaign(args)
    campaign._validate_checkpoint_hashes(OUTPUT)
    assert not torch.cuda.is_initialized()
    print(json.dumps(recovery, indent=2))


if __name__ == '__main__':
    main()
