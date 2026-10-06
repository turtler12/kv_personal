"""Quantify V11/V10 checkpoint differences in place; never certify acceptance."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import time


STEPS = (0, 128, 256, 384, 512)
FIELDS = {'selected', 'x_mean', 'x_scale', 'y_mean', 'y_scale',
          'weight', 'bias', 'down', 'up'}


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def read(path: Path):
    return json.loads(path.read_text())


def compare_tensor(left, right) -> dict:
    import torch
    assert left.device.type == right.device.type == 'cpu'
    assert left.shape == right.shape and left.dtype == right.dtype
    finite = (not left.is_floating_point()
              or bool(torch.isfinite(left).all() and torch.isfinite(right).all()))
    result = {'shape': list(left.shape), 'dtype': str(left.dtype),
              'elements': left.numel(), 'finite': finite,
              'exact': torch.equal(left, right)}
    if not result['exact']:
        a, b = left.to(torch.float64), right.to(torch.float64)
        delta = a - b
        norm = float(torch.linalg.vector_norm(b))
        error = float(torch.linalg.vector_norm(delta))
        result.update(
            different_elements=int(torch.count_nonzero(left != right)),
            different_fraction=float(torch.count_nonzero(left != right)) / left.numel(),
            max_absolute_difference=float(delta.abs().max()),
            mean_absolute_difference=float(delta.abs().mean()),
            difference_l2=error, parent_l2=norm,
            relative_l2=error / norm if norm else None,
            outside_rtol_1e_5_atol_1e_8=int(torch.count_nonzero(
                ~torch.isclose(a, b, rtol=1e-5, atol=1e-8))),
        )
    return result


def compare_updates(candidate, parent, initial) -> dict:
    import torch
    left = candidate.to(torch.float64) - initial.to(torch.float64)
    right = parent.to(torch.float64) - initial.to(torch.float64)
    left_norm, right_norm = [float(torch.linalg.vector_norm(t)) for t in (left, right)]
    error = float(torch.linalg.vector_norm(left - right))
    return {
        'candidate_update_l2': left_norm, 'parent_update_l2': right_norm,
        'update_disagreement_relative_to_parent_update': error / right_norm if right_norm else None,
        'update_norm_ratio': left_norm / right_norm if right_norm else None,
        'update_cosine': float((left * right).sum()) / (left_norm * right_norm)
        if left_norm and right_norm else None,
    }


def compare_training_events(candidate_path: Path, parent_path: Path) -> dict:
    def rows(path):
        return [row for line in path.read_text().splitlines()
                if (row := json.loads(line)).get('stage') == 'training']
    candidate, parent = rows(candidate_path), rows(parent_path)
    assert len(candidate) == 1024 and len(parent) == 512
    assert [row['step'] for row in candidate] == list(range(1, 1025))
    assert [row['step'] for row in parent] == list(range(1, 513))
    assert [row['case_id'] for row in candidate[:512]] == [row['case_id'] for row in parent]
    assert all(row['questions'] == 16 and row['supervised_tokens'] == 32
               for row in candidate + parent)
    metrics = {}
    for field in ('ce', 'mse', 'loss', 'gradient_norm'):
        assert all(math.isfinite(row[field]) for row in candidate + parent)
        deltas = [a[field] - b[field] for a, b in zip(candidate[:512], parent, strict=True)]
        differing = [i + 1 for i, delta in enumerate(deltas) if delta != 0]
        first = differing[0] - 1 if differing else None
        metrics[field] = {
            'first_different_step': differing[0] if differing else None,
            'different_steps': len(differing),
            'maximum_absolute_difference': max(map(abs, deltas)),
            'mean_absolute_difference': sum(map(abs, deltas)) / len(deltas),
            'first_step_candidate': candidate[0][field], 'first_step_parent': parent[0][field],
            'first_difference': {
                'step': first + 1, 'candidate': candidate[first][field],
                'parent': parent[first][field], 'delta': deltas[first],
            } if first is not None else None,
        }
    return {'first_512_case_order_exact': True, 'metrics': metrics,
            'candidate_events_sha256': sha(candidate_path), 'parent_events_sha256': sha(parent_path)}


def unchanged_inputs(candidate: Path, parent: Path) -> dict:
    configs = [read(path / 'config.json') for path in (candidate, parent)]
    current, previous = configs
    assert current['steps'] == 1024 and previous['steps'] == 512
    assert set(current) == set(previous)
    normalized = dict(current)
    normalized['steps'] = previous['steps']
    assert set(current['source_code_sha256']) == set(previous['source_code_sha256'])
    changed_modules = [name for name, digest in current['source_code_sha256'].items()
                       if digest != previous['source_code_sha256'][name]]
    assert changed_modules == ['cross_family_scale72.py']
    normalized['source_code_sha256'] = previous['source_code_sha256']
    current_excluded, previous_excluded = [dict(config['excluded_identities']) for config in configs]
    current_path, previous_path = [Path(item['path']) for item in (current_excluded, previous_excluded)]
    assert sha(current_path) == sha(previous_path)
    current_excluded['path'] = previous_excluded['path']
    assert current_excluded == previous_excluded
    normalized['excluded_identities'] = previous_excluded
    assert normalized == previous
    paths = ['data/' + name + '.json' for name in ('train', 'dev', 'test', 'warmup', 'final')]
    paths += ['prepare/derived-counterfactual-cases.json',
              'train/capture-manifest.json', 'train/paired-capture-contexts.json']
    hashes = {}
    for relative in paths:
        hashes[relative] = sha(candidate / relative)
        assert hashes[relative] == sha(parent / relative), relative
    ridge = [read(campaign / 'train/ridge-fit.json') for campaign in (candidate, parent)]
    ridge[0]['config_sha256'] = ridge[1]['config_sha256']
    assert ridge[0] == ridge[1]
    return {'config_only_budget_and_source_provenance_change': True,
            'changed_source_modules': changed_modules, 'old_steps': 512, 'new_steps': 1024,
            'frozen_data_and_capture_metadata_equal_sha256': hashes,
            'excluded_identities_sha256': sha(current_path),
            'ridge_report_exact_after_config_sha_substitution': True}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    assert root == Path('/home/ubuntu/cross-family-scale72-20261003')
    assert args.output.resolve().parent == root / 'reproducibility-diagnostic-v1'
    assert args.output.name == 'result.json' and not args.output.exists()
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    lock = (root / 'h100-campaign.lock').open('a')
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    candidate, parent = root / 'campaign-v11', root / 'campaign-v10'
    supervisor_path = root / 'campaign-v11-supervisor.json'
    supervisor = read(supervisor_path)
    assert supervisor['status'] == 'failed'
    assert [item['stage'] for item in supervisor['completed']] == ['smoke', 'train']
    assert all(item['exit_code'] == 0 for item in supervisor['completed'])
    assert supervisor['residual_two_pass_validation']['exit_code'] == 1
    assert supervisor['residual_two_pass_validation']['artifact_sha256'] is None
    assert not (candidate / 'development').exists() and not (candidate / 'final').exists()
    assert not (candidate / 'train/residual-two-pass-checkpoint-proof.json').exists()
    failure = root / 'campaign-v11-checkpoint-proof.log'
    assert 'AssertionError: mapper state differs: down' in failure.read_text()
    candidate_done, parent_done = [read(p / 'train/DONE.json') for p in (candidate, parent)]
    assert set(candidate_done['checkpoint_sha256']) == {
        f'step-{step:05d}.pt' for step in range(0, 1025, 128)}
    assert set(parent_done['checkpoint_sha256']) == {f'step-{step:05d}.pt' for step in STEPS}
    import torch
    assert not torch.cuda.is_initialized()
    torch.set_num_threads(8)
    started = time.time()
    inputs = unchanged_inputs(candidate, parent)
    event_comparison = compare_training_events(candidate / 'events.jsonl', parent / 'events.jsonl')
    manifests = {}
    for campaign, version in ((candidate, 'src-v10'), (parent, 'src-v9')):
        manifest_path = root / version / 'deployment-manifest.json'
        manifest = read(manifest_path)
        config = read(campaign / 'config.json')
        for module, expected in config['source_code_sha256'].items():
            relative = 'research/router/research/real_kv_transfer/' + module
            assert manifest['files'][relative] == expected == sha(root / version / relative)
        manifests[campaign.name] = sha(manifest_path)
    initial = torch.load(parent / 'train/checkpoints/step-00000.pt',
                         map_location='cpu', weights_only=True, mmap=True)['state_dict']
    reports = []
    for step in STEPS:
        name = f'step-{step:05d}.pt'
        paths = [p / 'train/checkpoints' / name for p in (candidate, parent)]
        digests = [sha(path) for path in paths]
        assert digests == [done['checkpoint_sha256'][name]
                           for done in (candidate_done, parent_done)]
        payloads = [torch.load(path, map_location='cpu', weights_only=True, mmap=True)
                    for path in paths]
        for payload, campaign in zip(payloads, (candidate, parent), strict=True):
            assert payload['step'] == step and payload['rank'] == 64
            assert payload['config'] == read(campaign / 'config.json')
            assert set(payload['state_dict']) == FIELDS
        left, right = [payload['state_dict'] for payload in payloads]
        tensors = {name: compare_tensor(left[name], right[name]) for name in sorted(FIELDS)}
        reports.append({'step': step, 'candidate_sha256': digests[0],
                        'parent_sha256': digests[1], 'tensors': tensors,
                        'residual_updates': {
                            name: compare_updates(left[name], right[name], initial[name])
                            for name in ('down', 'up')
                        } if step else {}})
        del payloads, left, right
    assert not torch.cuda.is_initialized()
    result = {
        'schema_version': 'scale72-two-pass-reproducibility-diagnostic/v1',
        'diagnostic_completed': True, 'cpu_only': True,
        'candidate': candidate.name, 'parent': parent.name,
        'started': started, 'finished': time.time(), 'checkpoints': reports,
        'training_events': event_comparison,
        'unchanged_inputs': inputs,
        'bindings': {
            'script_sha256': sha(Path(__file__)),
            'supervisor_sha256': sha(supervisor_path), 'failure_log_sha256': sha(failure),
            'candidate_done_sha256': sha(candidate / 'train/DONE.json'),
            'parent_done_sha256': sha(parent / 'train/DONE.json'),
            'candidate_config_sha256': sha(candidate / 'config.json'),
            'parent_config_sha256': sha(parent / 'config.json'),
            'source_manifest_sha256': manifests,
        },
        'models_captures_evaluation_loaded': False,
        'checkpoint_payloads_transferred': False,
        'scope': 'Diagnostic differences only; no proof relaxation, quality or acceptance claim.',
    }
    with args.output.open('x') as stream:
        json.dump(result, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')
    print(json.dumps({'diagnostic_completed': True, 'result_sha256': sha(args.output)}))


if __name__ == '__main__':
    main()
