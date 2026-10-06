"""Prepare the immutable V10 residual-only mapper campaign on CPU."""

from argparse import Namespace
import fcntl
import json
import os
from pathlib import Path
import shutil
import time

import residual_only_protocol_v1 as protocol


def campaign_lock():
    lock_path = protocol.ROOT / 'h100-campaign.lock'
    inherited = os.environ.get('SCALE72_CAMPAIGN_LOCK_FD')
    if inherited is not None:
        fd = int(inherited)
        descriptor, path = os.fstat(fd), lock_path.stat()
        assert (descriptor.st_dev, descriptor.st_ino) == (path.st_dev, path.st_ino)
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return fd
    stream = lock_path.open('a')
    fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    return stream


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'CPU-only preparation required'
    _lock = campaign_lock()
    assert not protocol.OUTPUT.exists(), 'campaign-v10 already exists; never overwrite'
    source_meta = protocol.verify_source()
    parent_meta = protocol.verify_parents()

    from router.research.real_kv_transfer import cross_family_scale72 as campaign
    import torch

    assert not torch.cuda.is_initialized()
    old = protocol.read(protocol.PARENT / 'config.json')
    args = Namespace(
        source=Path(old['source']), target=Path(old['target']), output=protocol.OUTPUT,
        train_count=old['train_count'], paired_counterfactual_training=True,
        ridge_accumulation='fp64',
        excluded_identities=protocol.SOURCE / 'historical-excluded-identities.json',
        seed=old['seed'], rank=old['rank'], steps=old['steps'], ridge=old['ridge'],
        lr=old['lr'], mse_weight=old['mse_weight'], mapper_training='residual-only',
    )
    new = campaign._config(args)
    config_meta = protocol.verify_config(old, new, protocol.SOURCE)
    parent_hashes = protocol.read(protocol.PARENT / 'data/hashes.json')
    for name in protocol.DATA_NAMES:
        assert parent_hashes[name] == protocol.sha(protocol.PARENT / 'data' / name)

    protocol.OUTPUT.mkdir()
    (protocol.OUTPUT / 'data').mkdir()
    for name in protocol.DATA_NAMES:
        shutil.copyfile(protocol.PARENT / 'data' / name, protocol.OUTPUT / 'data' / name)
        assert protocol.sha(protocol.OUTPUT / 'data' / name) == parent_hashes[name]
    protocol.write(protocol.OUTPUT / 'data/hashes.json', parent_hashes)
    protocol.write(protocol.OUTPUT / 'config.json', new)
    prepare = {
        'time': time.time(),
        'config_sha256': protocol.sha(protocol.OUTPUT / 'config.json'),
        'data_hash_manifest_sha256': protocol.sha(protocol.OUTPUT / 'data/hashes.json'),
        'excluded_identities_sha256': protocol.sha(args.excluded_identities),
        'excluded_identity_count': 1004,
        'frozen_identity_count': 424,
        'parent_config_sha256': protocol.sha(protocol.PARENT / 'config.json'),
        'mapper_training_policy': protocol.POLICY,
        'old_rank': 64,
        'new_rank': 64,
        'lr_unchanged': 7.5e-6,
        'gpu_used': False,
        **{key: value for key, value in parent_meta.items()
           if key.endswith('_audit_sha256') or key == 'mapper_drift_diagnostic_sha256'},
    }
    protocol.write(protocol.OUTPUT / 'prepare/DONE.json', prepare)
    parent_iteration = protocol.read(protocol.PARENT / 'iteration.json')
    inherited = {
        key: parent_iteration[key]
        for key in (
            'parent_prefill_source_sha256',
            'parent_ridge_diagnostic_independent_audit_sha256',
            'parent_ridge_diagnostic_result_sha256',
            'parent_ridge_diagnostic_done_sha256',
            'parent_ridge_diagnostic_supervisor_sha256',
            'parent_ridge_diagnostic_exit_sha256',
        )
    }
    iteration = {
        'schema_version': protocol.SCHEMA,
        'time': time.time(),
        'parent_campaign': 'campaign-v7',
        'comparison_campaign': 'campaign-v9',
        'parent_config_sha256': protocol.sha(protocol.PARENT / 'config.json'),
        'comparison_config_sha256': protocol.sha(protocol.COMPARISON / 'config.json'),
        'new_config_sha256': protocol.sha(protocol.OUTPUT / 'config.json'),
        'new_prepare_done_sha256': protocol.sha(protocol.OUTPUT / 'prepare/DONE.json'),
        'parent_data_hashes': parent_hashes,
        'new_data_hashes': parent_hashes,
        'evaluation_data_byte_identical': protocol.DATA_NAMES,
        'scientific_change': protocol.SCIENTIFIC_CHANGE,
        'training_initialization': protocol.TRAINING_INITIALIZATION,
        'mapper_training_policy': protocol.POLICY,
        'inherited_stages': [],
        'new_stages': ['smoke', 'train', 'development', 'final'],
        'final_has_not_run': True,
        'source_manifest_sha256': source_meta['source_manifest_sha256'],
        **config_meta,
        **parent_meta,
        **inherited,
    }
    protocol.write(protocol.OUTPUT / 'iteration.json', iteration)
    campaign._validate_existing_campaign(args)
    protocol.verify_prepared()
    assert not torch.cuda.is_initialized()
    print(json.dumps(iteration, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
