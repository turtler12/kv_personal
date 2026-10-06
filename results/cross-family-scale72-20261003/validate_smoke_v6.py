"""Read-only independent smoke validator for paired scale72 campaigns."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
EVIDENCE = HERE / 'remote-evidence'
PAIR_POLICY = {
    'contexts': ['original', 'counterfactual'], 'objective_reduction': 'mean',
    'questions_per_update': 16, 'supervised_tokens_per_update': 32, 'ridge_contexts': 'both',
}
RIDGE_POLICY = {
    'normalization': 'fp32', 'accumulation': 'fp64', 'statistics': 'normalized_by_rows',
    'solve': 'fp64_cholesky', 'chunk_rows': 8192, 'state_dtype': 'fp32',
    'regularization_objective_unchanged': True,
}
RESIDUAL_ONLY_POLICY = {
    'mode': 'residual-only', 'trainable_parameters': ['down', 'up'],
    'frozen_parameters': ['weight', 'bias'],
    'immutable_buffers_after_ridge': ['selected', 'x_mean', 'x_scale', 'y_mean', 'y_scale'],
}
PARAMETER_COUNTS = {
    'weight': 80 * 4096 * 2048, 'bias': 80 * 2048,
    'down': 80 * 4096 * 64, 'up': 80 * 64 * 2048,
}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path: Path):
    return json.loads(path.read_text())


def jsonl(path: Path):
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def finite(value) -> bool:
    if isinstance(value, bool):
        return True
    if isinstance(value, (int, float)):
        return math.isfinite(value)
    if isinstance(value, list):
        return all(finite(item) for item in value)
    if isinstance(value, dict):
        return all(finite(item) for item in value.values())
    return True


def require_smoke_generation_geometry(row: dict) -> None:
    """An 8-token smoke can terminate early; EOS is omitted from generated_ids."""
    tokens = row['generated_ids']
    assert isinstance(tokens, list) and row['generated_tokens'] == tokens
    assert all(type(token) is int and token >= 0 and token not in {151643, 151645} for token in tokens)
    assert type(row['terminated']) is bool
    if row['terminated']:
        assert 0 <= len(tokens) < 8
        decode_forwards = len(tokens)
    else:
        assert len(tokens) == 8
        decode_forwards = len(tokens) - 1
    assert row['target_forward_lengths'] == [15] + [1] * decode_forwards
    assert row['first_result_cache_tokens'] == 8214
    assert row['final_cache_tokens'] == 8214 + decode_forwards


def source_version(iteration: dict) -> str:
    schema = iteration.get('schema_version')
    versions = {
        'scale72-fp64-ridge/v1': 'src-v5',
        'scale72-lower-lr/v1': 'src-v6',
        'scale72-rank128/v1': 'src-v8',
        'scale72-residual-only/v1': 'src-v9',
        'scale72-residual-two-pass/v1': 'src-v10',
    }
    if schema not in versions:
        raise ValueError('unsupported iteration schema for smoke validation')
    return versions[schema]


def validate(campaign: Path) -> dict:
    root = campaign.resolve()
    name = root.name
    if not name.startswith('campaign-v'):
        raise ValueError('campaign must have a versioned campaign-v* name')
    smoke = root / 'smoke'
    paths = {
        'smoke_done': smoke / 'DONE.json', 'backward': smoke / 'backward.json',
        'native_preflight_summary': smoke / 'native-preflight-summary.json',
        'native_preflight_rows': smoke / 'native-preflight.jsonl',
        'optimized_8k': smoke / 'optimized-8k.json', 'placement': smoke / 'placement.json',
        'rope_roundtrip': smoke / 'rope-roundtrip.json',
        'smoke_exit': EVIDENCE / f'{name}-smoke-exit.json',
        'config': root / 'config.json', 'iteration': root / 'iteration.json',
        'prepare_done': root / 'prepare/DONE.json', 'models': root / 'train/models.json',
    }
    done, exit_receipt = read(paths['smoke_done']), read(paths['smoke_exit'])
    assert exit_receipt.get('stage') == 'smoke' and exit_receipt.get('execution') == 'new'
    assert exit_receipt.get('exit_code') == 0
    artifact_names = [
            'placement.json', 'rope-roundtrip.json', 'native-preflight-summary.json',
            'backward.json', 'optimized-8k.json']
    config = read(root / 'config.json')
    residual_only = config.get('mapper_training_policy') == RESIDUAL_ONLY_POLICY
    if residual_only:
        artifact_names.append('training-policy.json')
    expected_done = {name: sha(smoke / name) for name in artifact_names}
    assert done.get('artifact_sha256') == expected_done
    assert done.get('backward_buckets') == [128, 1024]
    assert done.get('native_preflight_validation_errors') == [] and done.get('optimized_8k_finite') is True

    iteration, prepared = read(paths['iteration']), read(paths['prepare_done'])
    assert prepared.get('config_sha256') == sha(paths['config'])
    assert prepared.get('data_hash_manifest_sha256') == sha(root / 'data/hashes.json')
    assert config.get('training_context_policy') == PAIR_POLICY
    assert config.get('ridge_fit_policy') == RIDGE_POLICY
    if residual_only:
        policy = read(smoke / 'training-policy.json')
        assert done.get('training_policy_sha256') == sha(smoke / 'training-policy.json')
        assert policy == {
            'schema_version': 'scale72-mapper-training-policy/v1', 'stage': 'smoke',
            'config_sha256': sha(paths['config']), **RESIDUAL_ONLY_POLICY,
            'parameter_counts': PARAMETER_COUNTS,
            'total_parameters': sum(PARAMETER_COUNTS.values()),
            'trainable_parameter_count': PARAMETER_COUNTS['down'] + PARAMETER_COUNTS['up'],
            'frozen_parameter_count': PARAMETER_COUNTS['weight'] + PARAMETER_COUNTS['bias'],
            'optimizer_parameter_count': PARAMETER_COUNTS['down'] + PARAMETER_COUNTS['up'],
        }
    else:
        assert 'training_policy_sha256' not in done and not (smoke / 'training-policy.json').exists()
    manifest = read(HERE / f"deployment-manifest-{source_version(iteration).removeprefix('src-')}.json")
    assert manifest['version'] == source_version(iteration)
    for source_file, expected in config['source_code_sha256'].items():
        assert manifest['files'][f'research/router/research/real_kv_transfer/{source_file}'] == expected

    train = {case['id']: case for case in read(root / 'data/train.json')}
    backward = read(paths['backward'])
    assert [row.get('bucket') for row in backward] == [128, 1024]
    for row in backward:
        assert row.get('case_id') in train and train[row['case_id']]['bucket'] == row['bucket']
        assert row.get('questions') == 16 and row.get('supervised_tokens') == 32
        assert row.get('gradient_norm', 0) > 0 and finite(row)

    warmup = {case['id']: case for case in read(root / 'data/warmup.json')}
    rows = jsonl(paths['native_preflight_rows'])
    arms = {'native', 'split_native', 'wrong_native', 'no_context'}
    assert len(rows) == 64
    assert set((row.get('arm'), row.get('case')) for row in rows) == {(arm, case) for arm in arms for case in warmup}
    by = {(row['arm'], row['case']): row for row in rows}
    for case_id, case in warmup.items():
        native, split = by['native', case_id], by['split_native', case_id]
        wrong, no_context = by['wrong_native', case_id], by['no_context', case_id]
        for row in (native, split, wrong, no_context):
            assert row.get('schema_version') == 'cross-family-scale-eval/v1'
            assert row.get('bucket') == case['bucket'] and row.get('source_tokens') == 0
            assert row.get('target_prefix_tokens') == case['target_prefix_tokens']
            assert row.get('finite_logits') is True and row.get('terminated') is True and finite(row)
            assert row.get('generated_tokens') == row.get('generated_ids')
            assert isinstance(row['generated_ids'], list) and all(type(token) is int and token >= 0 for token in row['generated_ids'])
            assert not any(token in {151643, 151645} for token in row['generated_ids'])
        assert native['answer'] == split['answer'] == case['answer'] and native['correct'] is split['correct'] is True
        assert native['generated_tokens'] == split['generated_tokens'] and native['terminated'] == split['terminated']
        assert native['target_input_tokens'] == case['target_prefix_tokens'] + native['suffix_tokens']
        assert native['target_forward_lengths'] == [native['target_input_tokens'], 1]
        assert split['target_input_tokens'] == split['suffix_tokens']
        assert split['target_forward_lengths'] == [case['target_prefix_tokens'], split['suffix_tokens'], 1]
        assert wrong['answer'] == case['wrong_answer'] and wrong['counterfactual_correct'] is True
    summary = read(paths['native_preflight_summary'])
    assert summary.get('validation_errors') == [] and summary.get('case_count') == 16
    assert summary['acceptance'].get('applicable') is False
    assert summary['arms']['native']['correct'] == summary['arms']['split_native']['correct'] == 16
    assert Counter(row['bucket'] for row in rows) == Counter({128: 16, 256: 16, 512: 16, 1024: 16})

    rope = read(paths['rope_roundtrip'])
    assert len(rope) == 4
    for row in rope:
        assert row.get('dtype') == 'torch.bfloat16' and row.get('values_bit_equal') is True
        assert row.get('key_max_absolute_error', math.inf) <= row['tolerance']['atol']

    placement, models = read(paths['placement']), read(paths['models'])
    assert models.get('source_frozen') is True and models.get('target_frozen') is True
    assert placement['hf_device_map'] == models['target_device_map'] == config['target_device_map']
    assert placement['participating_cuda_devices'] == ['cuda:0', 'cuda:1', 'cuda:2', 'cuda:3']
    assert placement['source_input_device'] == placement['mapper_devices'][0] == 'cuda:0'
    assert placement['target_input_device'] == placement['target_embedding_device'] == 'cuda:1'
    assert placement['target_lm_head_device'] == placement['target_norm_device'] == 'cuda:3'
    assert len(placement['cuda_devices']) == 4
    assert all(device['index'] == index and device['name'] == 'NVIDIA H100 80GB HBM3'
               and device['free_bytes'] > 0 for index, device in enumerate(placement['cuda_devices']))
    assert placement['target_layer_devices'] == ['cuda:1'] * 27 + ['cuda:2'] * 27 + ['cuda:3'] * 26

    long = read(paths['optimized_8k'])
    assert long.get('arm') == 'mapped' and long.get('bucket') == 8192 and long.get('finite_logits') is True and finite(long)
    assert long['target_prefix_tokens'] == long['prefix_cache_tokens'] == 8199
    assert long['target_input_tokens'] == long['suffix_tokens'] == 15
    require_smoke_generation_geometry(long)

    return {
        'schema_version': 'independent-scale72-smoke-validation/v1', 'campaign': name,
        'validation_passed': True,
        'scope': 'smoke receipt, recorded artifact hashes, paired backward smoke, native/split raw preflight, RoPE roundtrip, frozen GPU/model/code configuration, and optimized 8K finite-logit smoke only',
        'artifact_sha256': {label: sha(path) for label, path in paths.items()},
        'checks': {
            'smoke_exit_new_success': True, 'done_artifact_hashes_verified': sorted(expected_done),
            'paired_backward_buckets': [128, 1024], 'paired_backward_questions_per_row': 16,
            'paired_backward_supervised_tokens_per_row': 32, 'native_preflight_rows': 64,
            'native_split_token_eos_exact_cases': 16, 'native_preflight_buckets': [128, 256, 512, 1024],
            'rope_roundtrip_records': 4, 'placement_gpus': [item['name'] for item in placement['cuda_devices']],
            'optimized_8k_finite': True, 'paired_fp64_config_verified': True,
        },
        'limitations': [
            'Smoke uses 16 warmup cases and does not evaluate mapped dense/sparse quality or development/final acceptance gates.',
            'The optimized 8K row establishes finite logits only; it is not a quality, latency, or throughput result.',
            'No capture payload, completed training, checkpoint selection, paired development, or final artifacts were audited here.',
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('campaign', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = validate(args.campaign)
    with args.output.open('x') as stream:
        json.dump(result, stream, indent=2, sort_keys=True)
        stream.write('\n')
    print(json.dumps({'campaign': result['campaign'], 'validation_passed': result['validation_passed']}))


if __name__ == '__main__':
    main()
