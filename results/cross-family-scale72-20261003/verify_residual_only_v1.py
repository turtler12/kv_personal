"""CPU-only, original-host proof of residual-only training across checkpoints."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

FROZEN = ('selected', 'x_mean', 'x_scale', 'y_mean', 'y_scale', 'weight', 'bias')
STEPS = (0, 128, 256, 384, 512)


def sha(path):
    value = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            value.update(chunk)
    return value.hexdigest()


def read(path):
    return json.loads(path.read_text())


def compare(reference, current, *, step):
    import torch
    assert set(current) == set(reference) == set(FROZEN) | {'down', 'up'}
    for name in FROZEN:
        assert torch.equal(reference[name], current[name]), f'frozen state changed: {name}'
    for name, value in current.items():
        assert value.shape == reference[name].shape and value.dtype == reference[name].dtype
        if value.is_floating_point():
            assert all(bool(torch.isfinite(layer).all()) for layer in value), name
    changed = [name for name in ('down', 'up') if not torch.equal(reference[name], current[name])]
    if step == 0:
        assert not changed and torch.count_nonzero(current['up']).item() == 0
    else:
        assert set(changed) == {'down', 'up'} and torch.count_nonzero(current['up']).item() > 0
    return {'step': step, 'frozen_state_bit_identical': True,
            'all_floating_state_finite': True, 'changed_residual_parameters': changed}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == '' and not args.output.exists()
    import torch
    assert not torch.cuda.is_initialized()
    root = args.root.resolve()
    campaign = root / 'campaign-v10'
    source = root / 'src-v9'
    config = read(campaign / 'config.json')
    done = read(campaign / 'train/DONE.json')
    manifest = read(source / 'deployment-manifest.json')
    assert sha(Path(__file__)) == manifest['files'][Path(__file__).name]
    assert config['rank'] == 64 and config['lr'] == 7.5e-6
    assert config['mapper_training_policy'] == {
        'mode': 'residual-only', 'trainable_parameters': ['down', 'up'],
        'frozen_parameters': ['weight', 'bias'],
        'immutable_buffers_after_ridge': ['selected', 'x_mean', 'x_scale', 'y_mean', 'y_scale'],
    }
    policy_hashes = {}
    expected_counts = {'weight': 80 * 4096 * 2048, 'bias': 80 * 2048,
                       'down': 80 * 4096 * 64, 'up': 80 * 64 * 2048}
    for stage in ('smoke', 'train'):
        path = campaign / stage / 'training-policy.json'
        policy = read(path)
        policy_hashes[stage] = sha(path)
        assert read(campaign / stage / 'DONE.json')['training_policy_sha256'] == sha(path)
        assert policy['schema_version'] == 'scale72-mapper-training-policy/v1'
        assert policy['stage'] == stage and policy['config_sha256'] == sha(campaign / 'config.json')
        for field, expected in config['mapper_training_policy'].items():
            assert policy[field] == expected, field
        counts = policy['parameter_counts']
        assert counts == expected_counts
        assert policy['total_parameters'] == sum(counts.values())
        assert policy['trainable_parameter_count'] == policy['optimizer_parameter_count'] == counts['down'] + counts['up']
        assert policy['frozen_parameter_count'] == counts['weight'] + counts['bias']
    parent_path = root / 'campaign-v7/train/checkpoints/step-00000.pt'
    parent_sha = sha(parent_path)
    assert parent_sha == read(root / 'campaign-v7/train/DONE.json')['checkpoint_sha256'][parent_path.name]
    parent = torch.load(parent_path, map_location='cpu', weights_only=True, mmap=True)
    assert parent['step'] == 0 and parent['rank'] == 64
    assert parent['alignment'] == 'overlap'
    assert parent['config'] == read(root / 'campaign-v7/config.json')
    zero_path = campaign / 'train/checkpoints/step-00000.pt'
    reference = torch.load(zero_path, map_location='cpu', weights_only=True, mmap=True)['state_dict']
    assert set(reference) == set(parent['state_dict'])
    assert all(torch.equal(value, parent['state_dict'][name]) for name, value in reference.items())
    expected_shapes = {'weight': (80, 4096, 2048), 'bias': (80, 1, 2048),
                       'down': (80, 4096, 64), 'up': (80, 64, 2048)}
    for name, shape in expected_shapes.items():
        assert tuple(reference[name].shape) == shape, (name, reference[name].shape)
        assert expected_counts[name] == reference[name].numel(), name
    del parent
    checkpoints = {}
    reports = []
    assert set(done['checkpoint_sha256']) == {f'step-{step:05d}.pt' for step in STEPS}
    for step in STEPS:
        path = campaign / 'train/checkpoints' / f'step-{step:05d}.pt'
        actual = sha(path)
        assert actual == done['checkpoint_sha256'][path.name]
        payload = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
        assert payload['step'] == step and payload['rank'] == 64 and payload['config'] == config
        assert payload['alignment'] == 'overlap'
        assert payload['source'] == config['source'] and payload['target'] == config['target']
        reports.append(compare(reference, payload['state_dict'], step=step))
        checkpoints[path.name] = actual
        del payload
    assert not torch.cuda.is_initialized()
    result = {
        'schema_version': 'scale72-residual-only-checkpoint-proof/v1',
        'validation_passed': True, 'cpu_only': True, 'campaign': campaign.name,
        'step0_matches_v7_all_state': True, 'frozen_state_bit_identical_all_checkpoints': True,
        'checkpoint_payloads_remain_in_place': True, 'models_captures_or_evaluation_loaded': False,
        'checkpoint_sha256': checkpoints, 'parent_step0_sha256': parent_sha,
        'config_sha256': sha(campaign / 'config.json'), 'train_done_sha256': sha(campaign / 'train/DONE.json'),
        'training_policy_sha256': policy_hashes, 'script_sha256': sha(Path(__file__)),
        'frozen_fields': list(FROZEN), 'checkpoints': reports,
    }
    with args.output.open('x') as stream:
        json.dump(result, stream, indent=2, sort_keys=True)
        stream.write('\n')
    print(json.dumps({'validation_passed': True, 'sha256': sha(args.output)}))


if __name__ == '__main__':
    main()
