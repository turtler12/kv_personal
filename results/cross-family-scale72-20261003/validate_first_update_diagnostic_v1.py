"""Independently validate the metadata from the four first-update GPU replays.

Only JSON metadata is admitted. Private scratch tensors remain on the original
host and are neither loaded nor transferred by this validator.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any, cast

HERE = Path(__file__).resolve().parent
REMOTE_ROOT = Path('/home/ubuntu/cross-family-scale72-20261003')
SCHEMA = 'scale72-first-update-reproducibility-diagnostic/v1'
TRIALS = {
    'A1': ('campaign-v10', 'src-v9'),
    'A2': ('campaign-v10', 'src-v9'),
    'B1': ('campaign-v11', 'src-v10'),
    'B2': ('campaign-v11', 'src-v10'),
}
PAIRS = {
    'within_A': ('A1', 'A2'),
    'within_B': ('B1', 'B2'),
    'cross_A1_B1': ('A1', 'B1'),
    'cross_A1_B2': ('A1', 'B2'),
    'cross_A2_B1': ('A2', 'B1'),
    'cross_A2_B2': ('A2', 'B2'),
}
EXPECTED = {
    'campaign-v10': {
        'config_sha256': 'a922615518cfe66e3a5dc36a6b71eda60514b68daa5b7651a18f23a7cb73305e',
        'done_sha256': '1de7039bb8107878c5544d639ef6d1c50e0f74038e078c20dc19f2f4aa496a71',
        'source_manifest_sha256': '1d36e5c8b4902213ce48499c7dd96ead8ac412a5070c43a6161a9ba9c276428e',
        'events_sha256': '8cf9b799e0f39aca63ac1006f7635c93d42410541c4c7db7e6b5363fff0ae5e1',
        'training_events_sha256': '86d6fe15b2663b7180988cf7f2ce97158bf13fc1fc3ba7a305e5c7e26bccbd7b',
        'training_event_lines': 1537,
        'events_through_step1_sha256': '3dba2862cd45fe3841e8ee556b80c135b42317c07519ff9e0521306c389d8176',
    },
    'campaign-v11': {
        'config_sha256': '2ee9c2627fbe5cca0e8795e5e1d6b3dc71160161e1fbd3551dabd590e4227b36',
        'done_sha256': '4209b6e59013295d3bc395b86f12419ca2a63d88f39a606241b450de1f465ca5',
        'source_manifest_sha256': '58a3d5c807d21be5fff3a0a279b2fb6935fda5df1f11e59f19dd7d5463e951f6',
        'events_sha256': '6aba394d6dc33d30bf91c46deb79bca3322c45c99cbe02ba79eb263923ec7aa8',
        'training_events_sha256': '6aba394d6dc33d30bf91c46deb79bca3322c45c99cbe02ba79eb263923ec7aa8',
        'training_event_lines': 2049,
        'events_through_step1_sha256': 'b7e80577822fff4bcc582f5ac856bbb24c1ac66bd5ef39719432f4203e9307c8',
    },
}
SHARED = {
    'train': '81895b15a43d7ab86b35f4481ab68c0ef997263927502900dbbd586d8e994856',
    'counterfactual': '7ad4859da6636530ceef3ef6ed1c5751e1692999a9c0bc33e4ed5a5caf60b513',
    'capture_manifest': '3b2d420c0cac14470112728557321c47f98dee392915f3b3df4ef7ca01bbe3f8',
    'capture_contexts': '992842169fdd84b8c83b211b752561a5a12f3f04a40af3763efa91eae44b9585',
}
STEP0 = '3bdd0fd9b4381efb5ab9cbdd817f50f8c0861daac0490037bb16cf79c60f3fc1'
CASE_ID = 'train-202620030-0038-t256'
COUNTERFACTUAL_ID = CASE_ID + '-counterfactual'
GROUPS = ('pre_update', 'raw_gradient', 'clipped_gradient', 'post_update', 'exp_avg', 'exp_avg_sq')
PARAMETERS = ('down', 'up')
METRICS = ('loss', 'ce', 'mse', 'gradient_norm')
HASH = set('0123456789abcdef')


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def read(path: Path) -> Any:
    return json.loads(path.read_text())


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def is_hash(value: Any) -> bool:
    return isinstance(value, str) and len(value) == 64 and set(value) <= HASH


def finite(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def close(left: Any, right: Any, *, tolerance: float = 1e-12) -> bool:
    return finite(left) and finite(right) and math.isclose(left, right, rel_tol=tolerance, abs_tol=tolerance)


def expected_files() -> set[str]:
    values = {
        'first-update-diagnostic-v1/aggregate.json',
        'first-update-diagnostic-v1/DONE.json',
        'first-update-diagnostic-v1-supervisor.json',
        'first-update-diagnostic-v1-exit.json',
    }
    for trial in TRIALS:
        values.add(f'first-update-diagnostic-v1/{trial}/result.json')
        values.add(f'first-update-diagnostic-v1/{trial}/DONE.json')
    return values


def validate_transfer(evidence: Path, manifest_path: Path) -> dict[str, str]:
    manifest = read(manifest_path)
    files = manifest.get('files')
    require(isinstance(files, dict) and set(files) == expected_files(),
            'transfer manifest must contain exactly the 12 allowlisted JSON files')
    hashes: dict[str, str] = {}
    for relative, record in files.items():
        require(isinstance(record, dict) and is_hash(record.get('sha256'))
                and isinstance(record.get('bytes'), int) and record['bytes'] >= 0,
                f'invalid transfer record: {relative}')
        path = evidence / relative
        require(path.is_file() and path.stat().st_size == record['bytes']
                and sha(path) == record['sha256'], f'transfer binding differs: {relative}')
        hashes[relative] = record['sha256']
    return hashes


def validate_placement(value: Any) -> None:
    require(isinstance(value, dict), 'runtime placement is absent')
    expected_layers = ['cuda:1'] * 27 + ['cuda:2'] * 27 + ['cuda:3'] * 26
    require(value.get('source_input_device') == 'cuda:0'
            and value.get('mapper_devices') == ['cuda:0']
            and value.get('target_input_device') == 'cuda:1'
            and value.get('target_embedding_device') == 'cuda:1'
            and value.get('target_layer_devices') == expected_layers
            and value.get('target_norm_device') == 'cuda:3'
            and value.get('target_lm_head_device') == 'cuda:3'
            and value.get('target_rotary_devices') in ([], ['cuda:1'])
            and value.get('participating_cuda_devices') == ['cuda:0', 'cuda:1', 'cuda:2', 'cuda:3'],
            'runtime placement differs from the frozen 4-H100 split')
    device_map = value.get('hf_device_map')
    require(isinstance(device_map, dict)
            and device_map.get('model.embed_tokens') == 1
            and device_map.get('model.norm') == device_map.get('lm_head') == 3
            and [device_map.get(f'model.layers.{index}') for index in range(80)]
            == [1] * 27 + [2] * 27 + [3] * 26,
            'declared receiver device map differs')
    devices = value.get('cuda_devices')
    require(isinstance(devices, list) and len(devices) == 4
            and [item.get('index') for item in devices] == [0, 1, 2, 3]
            and len({item.get('uuid') for item in devices}) == 4,
            'runtime CUDA device inventory differs')
    for item in devices:
        require(isinstance(item.get('name'), str) and 'H100' in item['name']
                and isinstance(item.get('free_bytes'), int) and item['free_bytes'] > 0
                and isinstance(item.get('total_bytes'), int)
                and item['total_bytes'] >= item['free_bytes'], 'invalid runtime CUDA device record')


def validate_summary(summary: Any, label: str) -> None:
    require(isinstance(summary, dict) and summary.get('finite') is True, label + ' is nonfinite')
    shape = summary.get('shape')
    require(isinstance(shape, list) and len(shape) > 0 and shape[0] == 80
            and all(isinstance(item, int) and item > 0 for item in shape), label + ' shape differs')
    shape = cast(list[int], shape)
    elements = math.prod(shape)
    require(summary.get('elements') == elements and summary.get('dtype') == 'torch.float32'
            and isinstance(summary.get('nonzero'), int) and 0 <= summary['nonzero'] <= elements
            and is_hash(summary.get('sha256')) and finite(summary.get('l2')) and summary['l2'] >= 0
            and finite(summary.get('max_abs')) and summary['max_abs'] >= 0,
            label + ' summary differs')
    layers = summary.get('per_layer_l2')
    require(isinstance(layers, list) and len(layers) == 80
            and all(finite(item) and item >= 0 for item in layers), label + ' layer norms differ')
    layers = cast(list[float], layers)
    require(close(summary['l2'], math.sqrt(sum(item * item for item in layers)), tolerance=2e-6),
            label + ' global norm does not match layer norms')


def validate_trial(result: dict, done: dict, trial: str, script_hash: str) -> None:
    campaign, source = TRIALS[trial]
    require(result.get('schema_version') == SCHEMA and result.get('mode') == 'replay'
            and result.get('trial') == done.get('trial') == trial
            and result.get('campaign_runtime') == campaign and result.get('source_version') == source,
            trial + ' identity differs')
    for flag in ('same_v10_step0_and_capture_pair', 'production_train_update_used',
                 'one_adamw_update_applied_to_scratch_runtime_only'):
        require(result.get(flag) is True, trial + ' scope flag failed: ' + flag)
    require(result.get('case_id') == CASE_ID and result.get('counterfactual_case_id') == COUNTERFACTUAL_ID
            and result.get('clip_observer_calls') == 1
            and result.get('optimizer_steps') == {'down': 1.0, 'up': 1.0}
            and result.get('scope') == 'Diagnostic replay only; no quality, latency, or acceptance claim.',
            trial + ' replay policy differs')
    metrics = result.get('metrics', {})
    require(metrics.get('questions') == 16 and metrics.get('supervised_tokens') == 32
            and all(finite(metrics.get(name)) for name in METRICS), trial + ' metrics differ')
    historical = result.get('historical_metric_comparison', {})
    row = result.get('bindings', {}).get('historical_first_training_row', {})
    require(row.get('step') == 1 and row.get('case_id') == CASE_ID
            and row.get('questions') == 16 and row.get('supervised_tokens') == 32,
            trial + ' historical row differs')
    for name in METRICS:
        item = historical.get(name, {})
        require(close(item.get('replay'), metrics[name]) and close(item.get('historical'), row.get(name))
                and close(item.get('difference'), metrics[name] - row[name]),
                trial + ' historical metric arithmetic differs: ' + name)
    runtime = result.get('runtime', {})
    validate_placement(runtime.get('placement'))
    cuda_environment = runtime.get('cuda_environment')
    sdpa = runtime.get('sdpa_backends')
    require(runtime.get('float32_matmul_precision') == 'highest'
            and runtime.get('cuda_matmul_allow_tf32') is False
            and runtime.get('deterministic_algorithms') is False
            and runtime.get('source_eval') is True and runtime.get('target_eval') is True
            and runtime.get('source_frozen') is True and runtime.get('target_frozen') is True,
            trial + ' numerical/frozen policy differs')
    require(isinstance(runtime.get('torch_version'), str) and runtime['torch_version']
            and isinstance(runtime.get('transformers_version'), str) and runtime['transformers_version']
            and isinstance(runtime.get('cuda_version'), str) and runtime['cuda_version']
            and runtime.get('source_attention_implementation') == 'sdpa'
            and runtime.get('target_attention_implementation') == 'sdpa'
            and isinstance(runtime.get('cudnn_allow_tf32'), bool)
            and isinstance(cuda_environment, dict)
            and set(cuda_environment) == {
                'CUBLAS_WORKSPACE_CONFIG', 'CUDA_LAUNCH_BLOCKING', 'NVIDIA_TF32_OVERRIDE'}
            and isinstance(sdpa, dict) and set(sdpa) == {'flash', 'memory_efficient', 'math', 'cudnn'}
            and all(isinstance(item, bool) for item in sdpa.values()),
            trial + ' runtime library/attention policy differs')
    bindings = result.get('bindings', {})
    expected = EXPECTED[campaign]
    source_binding = bindings.get('source', {})
    require(bindings.get('config_sha256') == expected['config_sha256']
            and bindings.get('done_sha256') == expected['done_sha256']
            and bindings.get('events_sha256') == expected['events_sha256']
            and bindings.get('training_events_sha256') == expected['training_events_sha256']
            and bindings.get('training_event_lines') == expected['training_event_lines']
            and bindings.get('events_through_step1_sha256') == expected['events_through_step1_sha256']
            and bindings.get('v10_step0_sha256') == STEP0
            and bindings.get('checkpoint_sha256_declared_by_v10_done') == STEP0
            and bindings.get('shared_sha256') == SHARED
            and set(bindings.get('capture_sha256', {})) == {'0409.pt', '0409-counterfactual.pt'}
            and all(is_hash(digest) for digest in bindings['capture_sha256'].values())
            and source_binding.get('version') == source
            and source_binding.get('manifest_sha256') == expected['source_manifest_sha256']
            and isinstance(source_binding.get('files'), dict) and source_binding['files']
            and all(isinstance(name, str) and is_hash(digest)
                    for name, digest in source_binding['files'].items())
            and bindings.get('diagnostic_script_sha256') == script_hash
            and is_hash(bindings.get('scratch_sha256')),
            trial + ' immutable bindings differ')
    require(done.get('result_sha256') is not None and done.get('scratch_sha256') == bindings['scratch_sha256'],
            trial + ' receipt binding differs')
    summaries = result.get('summaries', {})
    require(set(summaries) == set(GROUPS), trial + ' tensor summary groups differ')
    for group in GROUPS:
        require(set(summaries[group]) == set(PARAMETERS), trial + ' tensor parameters differ: ' + group)
        for parameter in PARAMETERS:
            validate_summary(summaries[group][parameter], f'{trial}/{group}/{parameter}')


def validate_comparison(value: Any, left_hash: str, right_hash: str,
                        elements: int, layers: int, label: str) -> None:
    require(isinstance(value, dict) and isinstance(value.get('exact'), bool), label + ' is absent')
    differing = value.get('different_elements')
    require(isinstance(differing, int) and 0 <= differing <= elements
            and close(value.get('different_fraction'), differing / elements), label + ' count arithmetic differs')
    scalar_names = ('mean_absolute_error', 'max_absolute_error', 'rmse')
    require(all(finite(value.get(name)) and value[name] >= 0 for name in scalar_names),
            label + ' error statistic is invalid')
    relative = value.get('relative_l2_to_left')
    cosine = value.get('cosine_similarity')
    require((relative is None or finite(relative) and relative >= 0)
            and (cosine is None or finite(cosine) and -1.000001 <= cosine <= 1.000001),
            label + ' relative/cosine statistic is invalid')
    maxima, layer_l2 = value.get('per_layer_max_absolute_error'), value.get('per_layer_l2_error')
    require(isinstance(maxima, list) and isinstance(layer_l2, list)
            and len(maxima) == len(layer_l2) == layers,
            label + ' per-layer statistics differ')
    maxima = cast(list[float], maxima)
    layer_l2 = cast(list[float], layer_l2)
    require(all(finite(item) and item >= 0 for item in (*maxima, *layer_l2)),
            label + ' per-layer statistics are invalid')
    require(close(value['max_absolute_error'], max(maxima))
            and close(value['rmse'], math.sqrt(sum(item * item for item in layer_l2) / elements),
                      tolerance=2e-9), label + ' global/layer error arithmetic differs')
    hashes_equal = left_hash == right_hash
    require(value['exact'] is hashes_equal and (differing == 0) is hashes_equal,
            label + ' exactness contradicts tensor hashes')
    if hashes_equal:
        require(all(value[name] == 0 for name in scalar_names)
                and all(item == 0 for item in (*maxima, *layer_l2)),
                label + ' exact comparison has nonzero error')


def validate(evidence: Path, transfer_manifest: Path) -> dict[str, Any]:
    transferred = validate_transfer(evidence, transfer_manifest)
    script_hash = sha(HERE / 'diagnose_first_update_v1.py')
    trial_results: dict[str, dict] = {}
    trial_dones: dict[str, dict] = {}
    for trial in TRIALS:
        base = evidence / 'first-update-diagnostic-v1' / trial
        result, done = read(base / 'result.json'), read(base / 'DONE.json')
        require(done.get('result_sha256') == sha(base / 'result.json'), trial + ' result hash differs')
        validate_trial(result, done, trial, script_hash)
        trial_results[trial], trial_dones[trial] = result, done

    capture_bindings = [result['bindings']['capture_sha256'] for result in trial_results.values()]
    require(all(value == capture_bindings[0] for value in capture_bindings[1:]),
            'shared capture payload hashes differ across replay arms')
    runtime_policy_fields = (
        'torch_version', 'transformers_version', 'float32_matmul_precision',
        'cuda_matmul_allow_tf32', 'cudnn_allow_tf32', 'deterministic_algorithms',
        'cuda_version', 'cuda_environment', 'sdpa_backends', 'source_eval', 'target_eval',
        'source_frozen', 'target_frozen', 'source_attention_implementation',
        'target_attention_implementation',
    )
    policies = [{name: result['runtime'].get(name) for name in runtime_policy_fields}
                for result in trial_results.values()]
    require(all(value == policies[0] for value in policies[1:]),
            'runtime numerical policy differs across fresh replay processes')
    placements = []
    for result in trial_results.values():
        placement = json.loads(json.dumps(result['runtime']['placement']))
        for device in placement['cuda_devices']:
            device.pop('free_bytes')
        placements.append(placement)
    require(all(value == placements[0] for value in placements[1:]),
            'runtime model/device placement differs across fresh replay processes')

    aggregate_path = evidence / 'first-update-diagnostic-v1/aggregate.json'
    aggregate_done_path = evidence / 'first-update-diagnostic-v1/DONE.json'
    aggregate, aggregate_done = read(aggregate_path), read(aggregate_done_path)
    require(aggregate.get('schema_version') == SCHEMA and aggregate.get('mode') == 'aggregate'
            and aggregate.get('diagnostic_completed') is True
            and aggregate.get('scope') == 'Diagnostic comparison only; no quality, latency, or acceptance claim.'
            and aggregate_done.get('diagnostic_completed') is True
            and aggregate_done.get('private_scratch_retained') is True
            and aggregate_done.get('aggregate_sha256') == sha(aggregate_path),
            'aggregate receipt or scope differs')
    require(aggregate.get('bindings', {}).get('diagnostic_script_sha256') == script_hash
            and aggregate['bindings'].get('trial_done_sha256') == {
                trial: sha(evidence / f'first-update-diagnostic-v1/{trial}/DONE.json') for trial in TRIALS},
            'aggregate source/trial binding differs')
    aggregate_trials = aggregate.get('trials', {})
    require(set(aggregate_trials) == set(TRIALS), 'aggregate trial set differs')
    for trial, (campaign, source) in TRIALS.items():
        item, result = aggregate_trials[trial], trial_results[trial]
        expected_hashes = {
            group: {parameter: result['summaries'][group][parameter]['sha256'] for parameter in PARAMETERS}
            for group in GROUPS
        }
        require(item.get('campaign_runtime') == campaign and item.get('source_version') == source
                and item.get('result_sha256') == sha(
                    evidence / f'first-update-diagnostic-v1/{trial}/result.json')
                and item.get('tensor_hashes') == expected_hashes,
                trial + ' aggregate trial binding differs')
        scratch = aggregate.get('private_scratch_retained_on_original_host', {}).get(trial, {})
        require(scratch.get('path') == str(
            REMOTE_ROOT / f'first-update-diagnostic-v1/{trial}/private-scratch.pt')
                and scratch.get('sha256') == trial_dones[trial]['scratch_sha256'],
                trial + ' private-scratch retention binding differs')

    comparisons = aggregate.get('tensor_comparisons', {})
    metric_comparisons = aggregate.get('metric_comparisons', {})
    require(set(comparisons) == set(metric_comparisons) == set(PAIRS), 'six-pair comparison set differs')
    for label, (left, right) in PAIRS.items():
        require(set(comparisons[label]) == set(GROUPS), label + ' tensor group set differs')
        for group in GROUPS:
            require(set(comparisons[label][group]) == set(PARAMETERS), label + ' parameters differ')
            for parameter in PARAMETERS:
                left_summary = trial_results[left]['summaries'][group][parameter]
                right_summary = trial_results[right]['summaries'][group][parameter]
                validate_comparison(comparisons[label][group][parameter], left_summary['sha256'],
                                    right_summary['sha256'], left_summary['elements'],
                                    left_summary['shape'][0], f'{label}/{group}/{parameter}')
        require(set(metric_comparisons[label]) == set(METRICS), label + ' metric set differs')
        for metric in METRICS:
            item = metric_comparisons[label][metric]
            left_value, right_value = trial_results[left]['metrics'][metric], trial_results[right]['metrics'][metric]
            require(close(item.get('left'), left_value) and close(item.get('right'), right_value)
                    and close(item.get('difference'), right_value - left_value),
                    f'{label}/{metric} arithmetic differs')

    # The shared initial tensors must be bit-identical in all six pairwise comparisons.
    require(all(comparisons[label]['pre_update'][parameter]['exact'] is True
                for label in PAIRS for parameter in PARAMETERS),
            'pre-update mapper tensors are not exact across all trials')

    supervisor_path = evidence / 'first-update-diagnostic-v1-supervisor.json'
    exit_path = evidence / 'first-update-diagnostic-v1-exit.json'
    supervisor, exit_record = read(supervisor_path), read(exit_path)
    require(supervisor.get('schema_version') == 'scale72-first-update-reproducibility-supervisor/v1'
            and supervisor.get('status') == 'complete'
            and supervisor.get('script_sha256') == script_hash
            and supervisor.get('purpose') == 'diagnostic only; no quality, latency, or acceptance claim'
            and exit_record.get('exit_code') == 0
            and exit_record.get('supervisor_pid') == supervisor.get('pid')
            and supervisor.get('aggregate_sha256') == sha(aggregate_path)
            and supervisor.get('done_sha256') == sha(aggregate_done_path),
            'supervisor/exit binding differs')
    require(supervisor.get('source_manifest_sha256') == {
        'src-v9': EXPECTED['campaign-v10']['source_manifest_sha256'],
        'src-v10': EXPECTED['campaign-v11']['source_manifest_sha256'],
    }, 'supervisor source-manifest bindings differ')
    admission = supervisor.get('admission', {})
    admitted_gpus = admission.get('gpus')
    require(isinstance(admitted_gpus, list) and len(admitted_gpus) >= 4
            and all(isinstance(item, list) and len(item) == 3 for item in admitted_gpus),
            'supervisor GPU inventory differs')
    selected = [item for item in admitted_gpus if int(item[0]) in range(4)]
    require([int(item[0]) for item in selected] == [0, 1, 2, 3]
            and len({item[1] for item in selected}) == 4
            and all(int(item[2]) >= 70 * 1024 for item in selected),
            'supervisor GPU admission differs')
    processes = admission.get('gpu_processes')
    require(isinstance(processes, str), 'supervisor GPU process inventory differs')
    occupied = {line.split(',', 1)[0].strip() for line in processes.splitlines() if line.strip()}
    require(not occupied.intersection(item[1] for item in selected),
            'a selected GPU was occupied at supervisor admission')
    trial_receipts = supervisor.get('trials')
    require(isinstance(trial_receipts, list) and len(trial_receipts) == 4
            and [item.get('trial') for item in trial_receipts] == list(TRIALS),
            'supervisor trial order differs')
    pids = [item.get('pid') for item in trial_receipts]
    require(all(isinstance(pid, int) and pid > 0 for pid in pids) and len(set(pids)) == 4
            and exit_record.get('worker_pids') == pids, 'fresh replay PIDs differ')
    previous_finished = None
    runtime_python = str(REMOTE_ROOT / 'runtime-v2/bin/python')
    script = str(REMOTE_ROOT / 'first-update-diagnostic-src-v1/diagnose_first_update_v1.py')
    for item, (trial, (campaign, source)) in zip(trial_receipts, TRIALS.items(), strict=True):
        expected_command = [runtime_python, '-u', script, 'replay', '--root', str(REMOTE_ROOT),
                            '--output', str(REMOTE_ROOT / 'first-update-diagnostic-v1' / trial),
                            '--campaign', campaign, '--source-version', source, '--trial', trial]
        require(item.get('campaign') == campaign and item.get('source_version') == source
                and item.get('command') == expected_command and item.get('exit_code') == 0
                and item.get('done_sha256') == sha(
                    evidence / f'first-update-diagnostic-v1/{trial}/DONE.json')
                and finite(item.get('started')) and finite(item.get('finished'))
                and item['finished'] >= item['started']
                and (previous_finished is None or item['started'] >= previous_finished),
                trial + ' supervisor receipt differs or trials overlapped')
        previous_finished = item['finished']
    aggregate_receipt = supervisor.get('aggregate', {})
    expected_aggregate_command = [runtime_python, '-u', script, 'aggregate', '--root', str(REMOTE_ROOT),
                                  '--output', str(REMOTE_ROOT / 'first-update-diagnostic-v1')]
    require(aggregate_receipt.get('command') == expected_aggregate_command
            and aggregate_receipt.get('exit_code') == 0
            and isinstance(aggregate_receipt.get('pid'), int)
            and aggregate_receipt['pid'] not in set(pids)
            and exit_record.get('aggregate_pid') == aggregate_receipt['pid']
            and aggregate_receipt.get('started') >= previous_finished
            and aggregate_receipt.get('finished') >= aggregate_receipt['started'],
            'aggregate process receipt differs')

    within = {}
    for label in ('within_A', 'within_B'):
        within[label] = {
            group: {parameter: comparisons[label][group][parameter]['exact']
                    for parameter in PARAMETERS}
            for group in ('raw_gradient', 'post_update')
        }
    observed = any(not exact for value in within.values()
                   for group in value.values() for exact in group.values())
    interpretation = (
        'At least one within-arm raw-gradient or post-update tensor differs across two fresh processes.'
        if observed else
        'Both within-arm replay pairs are exact for raw gradients and post-update tensors.'
    )
    return {
        'schema_version': 'independent-scale72-first-update-diagnostic-validation/v1',
        'validation_passed': True,
        'diagnostic_only': True,
        'scientific_acceptance_or_promotion': False,
        'private_tensor_payloads_accessed': False,
        'transferred_file_sha256': transferred,
        'transfer_manifest_sha256': sha(transfer_manifest),
        'diagnostic_script_sha256': script_hash,
        'supervisor_sha256': sha(supervisor_path),
        'exit_sha256': sha(exit_path),
        'aggregate_sha256': sha(aggregate_path),
        'aggregate_done_sha256': sha(aggregate_done_path),
        'trials': {trial: {
            'result_sha256': sha(evidence / f'first-update-diagnostic-v1/{trial}/result.json'),
            'done_sha256': sha(evidence / f'first-update-diagnostic-v1/{trial}/DONE.json'),
            'pid': trial_receipts[index]['pid'],
        } for index, trial in enumerate(TRIALS)},
        'within_arm_exactness': within,
        'bounded_interpretation': interpretation +
        ' With n=2 per arm, this diagnostic does not estimate either arm distribution, prove a cause, '
        'or justify any quality, latency, acceptance, final-evaluation, or deployment claim.',
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evidence-root', type=Path, required=True)
    parser.add_argument('--transfer-manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = validate(args.evidence_root.resolve(), args.transfer_manifest.resolve())
    result['validator_sha256'] = sha(Path(__file__))
    with args.output.open('x') as stream:
        json.dump(result, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')


if __name__ == '__main__':
    main()
