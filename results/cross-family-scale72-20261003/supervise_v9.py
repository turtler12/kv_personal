"""Run the immutable rank-128 successor after CPU validation."""

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
import traceback


ROOT = Path('/home/ubuntu/cross-family-scale72-20261003')
DATA_NAMES = ['train.json', 'dev.json', 'test.json', 'warmup.json', 'final.json']
UNCHANGED_LR = 7.5e-6
OLD_RANK = 64
NEW_RANK = 128
ITERATION_SCHEMA = 'scale72-rank128/v1'
PREPARE_AUDIT_SCHEMA = 'scale72-rank128-preparation-validation/v1'
SCIENTIFIC_CHANGE = 'residual rank 64 to 128; all other protocol fields unchanged'
TRAINING_INITIALIZATION = 'fresh ridge fit, captures, and AdamW; no inherited stages or checkpoints'
DEVELOPMENT_AUDIT_SCHEMA = 'independent-scale72-development-validation/v1'
PARENT_VALIDATOR_SHA256 = '52a993b85f0f3f839f7e1b112be694d64067e661c3041977f0df6b93fdb6a0b3'
PARENT_AUDIT_SHA256 = 'be4d1a504667c37b197861a5d3b5d0e4d8d2aa7e42365c2b7260607a60ae54f9'


def write(path, value):
    temp = path.with_suffix(path.suffix + '.partial')
    temp.write_text(json.dumps(value, indent=2, sort_keys=True) + '\n')
    temp.replace(path)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def verify_deployment(root, expected):
    for name, sha256 in expected.items():
        path = root / name
        if not path.is_file() or digest(path) != sha256:
            raise RuntimeError(f'deployed source hash mismatch: {name}')


def parent_artifact_paths():
    parent = ROOT / 'campaign-v7'
    return {
        'config': parent / 'config.json',
        'development_exit': ROOT / 'campaign-v7-development-exit.json',
        'iteration': parent / 'iteration.json',
        'paired_cases': parent / 'development/paired-cases.json',
        'paired_rows': parent / 'development/paired-rows.jsonl',
        'paired_summary': parent / 'development/paired-summary.json',
        'prepare_done': parent / 'prepare/DONE.json',
        'selection': parent / 'development/selection.json',
        'supervisor_receipt': ROOT / 'campaign-v7-supervisor.json',
        'tokenizer_audit': ROOT / 'campaign-v7-development-tokenizer-audit.json',
        'verdict': parent / 'development/REJECTED.json',
    }


def require_parent_rejection(source_root, iteration):
    parent = ROOT / 'campaign-v7'
    audit_path = ROOT / 'independent-development-validation-v7.json'
    audit = read(audit_path)
    if digest(audit_path) != PARENT_AUDIT_SHA256:
        raise RuntimeError('parent independent audit hash differs')
    if (audit.get('schema_version') != DEVELOPMENT_AUDIT_SCHEMA or
            audit.get('campaign') != parent.name or
            audit.get('protocol_valid') is not True or
            audit.get('scientific_acceptance_passed') is not False or
            audit.get('driver_accepted') is not False):
        raise RuntimeError('parent development audit does not prove a valid rejection')
    receipt = read(ROOT / 'campaign-v7-supervisor.json')
    completed = [(row['stage'], row['exit_code']) for row in receipt.get('completed', [])]
    verdict = read(parent / 'development/REJECTED.json')
    if (receipt.get('status') != 'development_rejected' or
            completed != [('smoke', 0), ('train', 0), ('development', 2)] or
            verdict.get('accepted') is not False or
            verdict.get('final_has_not_run') is not True or
            (parent / 'final').exists()):
        raise RuntimeError('parent must remain rejected with final unseen')
    paths = parent_artifact_paths()
    if set(audit.get('artifact_sha256', {})) != set(paths) | {'validator'}:
        raise RuntimeError('parent audit artifact set differs')
    if audit['artifact_sha256']['validator'] != PARENT_VALIDATOR_SHA256:
        raise RuntimeError('parent audit historical validator identifier differs')
    for name, path in paths.items():
        if not path.is_file() or audit['artifact_sha256'][name] != digest(path):
            raise RuntimeError('parent audit artifact differs: ' + name)
    selection_hashes = audit.get('selection_artifact_sha256', {})
    expected_selection = {
        f'selection-step-{step:05d}{suffix}'
        for step in (0, 128, 256, 384, 512)
        for suffix in ('.jsonl', '.summary.json')
    }
    if set(selection_hashes) != expected_selection:
        raise RuntimeError('parent selection artifact set differs')
    for name, expected in selection_hashes.items():
        if Path(name).name != name or digest(parent / 'development' / name) != expected:
            raise RuntimeError('parent selection artifact differs: ' + name)
    if (iteration.get('parent_independent_audit_sha256') != digest(audit_path) or
            iteration.get('parent_development_artifact_sha256') != audit['artifact_sha256'] or
            iteration.get('parent_selection_artifact_sha256') != selection_hashes):
        raise RuntimeError('iteration does not bind all parent development evidence')
    validator_path = source_root / 'validate_results.py'
    if digest(validator_path) != PARENT_VALIDATOR_SHA256:
        raise RuntimeError('parent validator source hash differs')
    if iteration.get('parent_validator_sha256') != PARENT_VALIDATOR_SHA256:
        raise RuntimeError('iteration does not bind the parent validator')
    return digest(audit_path)


def require_ridge_lineage(iteration):
    parent_iteration = read(ROOT / 'campaign-v7/iteration.json')
    paths = {
        'parent_ridge_diagnostic_independent_audit_sha256': (
            'parent_ridge_diagnostic_independent_audit_sha256',
            ROOT / 'independent-ridge-diagnostic-v1-validation.json'),
        'parent_ridge_diagnostic_result_sha256': (
            'parent_ridge_diagnostic_result_sha256', ROOT / 'ridge-diagnostic-v1/result.json'),
        'parent_ridge_diagnostic_done_sha256': (
            'parent_ridge_diagnostic_done_sha256', ROOT / 'ridge-diagnostic-v1/DONE.json'),
        'parent_ridge_diagnostic_supervisor_sha256': (
            'parent_ridge_diagnostic_supervisor_sha256', ROOT / 'ridge-diagnostic-v1-supervisor.json'),
        'parent_ridge_diagnostic_exit_sha256': (
            'parent_ridge_diagnostic_exit_sha256', ROOT / 'ridge-diagnostic-v1-exit.json'),
    }
    values = {}
    for new_field, (parent_field, path) in paths.items():
        if not path.is_file():
            raise RuntimeError('missing inherited ridge evidence: ' + str(path))
        value = digest(path)
        if iteration.get(new_field) != value or parent_iteration.get(parent_field) != value:
            raise RuntimeError('inherited ridge binding differs: ' + new_field)
        values[new_field] = value
    done = read(paths['parent_ridge_diagnostic_done_sha256'][1])
    if done.get('result_sha256') != values['parent_ridge_diagnostic_result_sha256']:
        raise RuntimeError('inherited ridge DONE does not bind its result')
    if iteration.get('parent_prefill_source_sha256') != parent_iteration.get('parent_prefill_source_sha256'):
        raise RuntimeError('inherited prefill source binding differs')
    return values


def require_precision_lineage(iteration):
    paths = {
        'independent_audit': ROOT / 'precision-diagnostic-v2-independent-validation-v1.json',
        'result': ROOT / 'precision-diagnostic-v2/result.json',
        'done': ROOT / 'precision-diagnostic-v2/DONE.json',
        'rows': ROOT / 'precision-diagnostic-v2/rows.jsonl',
        'exit': ROOT / 'precision-diagnostic-v2-exit.json',
        'supervisor': ROOT / 'precision-diagnostic-v2-supervisor.json',
        'token_audit': ROOT / 'precision-diagnostic-v2-token-audit-v1.json',
    }
    values = {name: digest(path) for name, path in paths.items()}
    if values != iteration.get('parent_precision_diagnostic_sha256'):
        raise RuntimeError('precision diagnostic lineage differs')
    if (values['independent_audit'] !=
            '043ee147b28961badc23077f273c26d157fe03bac9e0bf486c31bef9c14024fc' or
            values['token_audit'] !=
            'ded665ff91615a9bac9025c20e189e05e22aa01204757799a7266f4e553e6a3e'):
        raise RuntimeError('precision diagnostic independent evidence differs')
    audit = read(paths['independent_audit'])
    artifact = audit.get('artifact_sha256', {})
    for name in ('result', 'done', 'rows', 'exit', 'supervisor'):
        key = 'diagnostic_' + name if name in {'exit', 'supervisor'} else name
        if artifact.get(key) != values[name]:
            raise RuntimeError('precision diagnostic artifact differs: ' + name)
    candidates = audit['diagnostic_gates']['precision_candidates']
    if (audit.get('validation_passed') is not True or
            not all(not row['8192']['primary_accuracy_at_least_95pct']
                    for row in candidates.values()) or
            not all(not row['8192']['wrong_source_overall_at_least_90pct']
                    for row in candidates.values()) or
            not all(not row['8192']['wrong_source_changed_at_least_90pct'] and
                    not row['8192']['wrong_source_unchanged_at_least_90pct']
                    for row in candidates.values()) or
            any(all(row[length]['primary_accuracy_at_least_95pct'] and
                    row[length]['wrong_source_overall_at_least_90pct']
                    for length in ('1024', '8192')) for row in candidates.values()) or
            iteration.get('parent_precision_diagnostic_non_rescue') is not True):
        raise RuntimeError('precision diagnostic does not establish non-rescue')
    token = read(paths['token_audit'])
    if (token.get('valid') is not True or token.get('cuda_initialized') is not False or
            token.get('models_or_checkpoints_loaded') is not False):
        raise RuntimeError('precision token audit is invalid')
    for name in ('result', 'done', 'rows'):
        if token['artifact_sha256'].get(name) != values[name]:
            raise RuntimeError('precision token audit artifact differs: ' + name)
    return values


def require_rank_step0_result(result):
    expected = {
        'schema_version': 'scale72-rank128-step0-equivalence/v1',
        'validation_passed': True,
        'old_rank': OLD_RANK,
        'new_rank': NEW_RANK,
        'static_and_affine_bit_identical': True,
        'both_up_zero': True,
        'prediction_bit_identical': True,
    }
    if any(result.get(key) != value for key, value in expected.items()):
        raise RuntimeError('rank-128 step-zero equivalence proof is invalid')
    if result.get('cpu_only') is not True:
        raise RuntimeError('rank-128 step-zero equivalence proof must be CPU-only')
    checkpoints = result.get('checkpoint_sha256')
    if not isinstance(checkpoints, dict) or set(checkpoints) != {'campaign-v7', 'campaign-v9'}:
        raise RuntimeError('rank-128 step-zero checkpoint bindings are incomplete')
    for value in checkpoints.values():
        if not isinstance(value, str) or len(value) != 64:
            raise RuntimeError('rank-128 step-zero checkpoint hash is malformed')
    configs = result.get('config_sha256')
    if not isinstance(configs, dict) or set(configs) != {'campaign-v7', 'campaign-v9'}:
        raise RuntimeError('rank-128 step-zero config bindings are incomplete')
    for value in configs.values():
        if not isinstance(value, str) or len(value) != 64:
            raise RuntimeError('rank-128 step-zero config hash is malformed')
    return True


def require_rank_step0_bindings(result, source_root):
    for campaign_name in ('campaign-v7', 'campaign-v9'):
        campaign = ROOT / campaign_name
        checkpoint = campaign / 'train/checkpoints/step-00000.pt'
        done = read(campaign / 'train/DONE.json')
        value = digest(checkpoint)
        if (result['checkpoint_sha256'].get(campaign_name) != value or
                done.get('checkpoint_sha256', {}).get(checkpoint.name) != value or
                result['config_sha256'].get(campaign_name) != digest(campaign / 'config.json')):
            raise RuntimeError('rank step-zero campaign binding differs: ' + campaign_name)
    checker = source_root / 'verify_rank128_step0_v2.py'
    prefill = source_root / 'research/router/research/real_kv_transfer/cross_family_prefill.py'
    manifest = read(source_root / 'deployment-manifest.json')
    if (result.get('script_sha256') != digest(checker) or
            result.get('prefill_source_sha256') != digest(prefill) or
            manifest['files'].get(str(prefill.relative_to(source_root))) != digest(prefill) or
            result.get('models_captures_or_evaluation_loaded') is not False):
        raise RuntimeError('rank step-zero source or scope binding differs')
    return True


def require_runtime_repair():
    paths = {
        'failed_prepare_launch_sha256': ROOT / 'prepare-v8-launch.json',
        'failed_prepare_supervisor_sha256': ROOT / 'prepare-v8-supervisor.json',
        'failed_prepare_exit_sha256': ROOT / 'prepare-v8-exit.json',
        'failed_prepare_log_sha256': ROOT / 'prepare-v8.log',
    }
    if ((ROOT / 'campaign-v8').exists() or (ROOT / 'campaign-v8-supervisor.json').exists()
            or (ROOT / 'campaign-v8-launch.json').exists()):
        raise RuntimeError('failed V8 preparation must have no campaign/GPU output')
    launch, supervisor, exit_receipt = (read(paths[name]) for name in (
        'failed_prepare_launch_sha256', 'failed_prepare_supervisor_sha256',
        'failed_prepare_exit_sha256'))
    completed = supervisor.get('completed')
    if (launch.get('campaign') != 'campaign-v8' or launch.get('source') != 'src-v7'
            or launch.get('gpu_used') is not False or supervisor.get('status') != 'failed'
            or supervisor.get('last_exit_code') != 1 or supervisor.get('gpu_used') is not False
            or exit_receipt.get('exit_code') != 1 or exit_receipt.get('gpu_used') is not False
            or completed != exit_receipt.get('completed') or not isinstance(completed, list)
            or len(completed) != 1 or completed[0].get('exit_code') != 1):
        raise RuntimeError('failed V8 CPU preparation provenance differs')
    log = paths['failed_prepare_log_sha256'].read_text()
    if ('missing parent evidence' not in log or
            'campaign-v7-development-tokenizer-audit.json' not in log or
            digest(ROOT / 'campaign-v7-development-tokenizer-audit.json') !=
            '4222837597732da7fdb7ba08ea0afa37347d44776f29e9e48e9806f7ea2e46f7'):
        raise RuntimeError('runtime repair does not bind the omitted parent evidence')
    values = {field: digest(path) for field, path in paths.items()}
    expected_values = {
        'failed_prepare_launch_sha256': 'd3dbaaa8415f06429975b692ffe54fab2405881da46454c18fed48b0d393b13b',
        'failed_prepare_supervisor_sha256': '2cd41fa3c3f9cbd9733621e3958dbacc1b5353dd8cd32213928b0ce4e6cfc035',
        'failed_prepare_exit_sha256': 'e555bbdc0b35470ff0f68ad98722c8596382ced0cb8c320388ec890552acbbaf',
        'failed_prepare_log_sha256': 'd5ca97eb7530f5e479759ec36700c8bf81cc1d9376595247c8d6c655afafe8c2',
    }
    if values != expected_values:
        raise RuntimeError('failed V8 CPU evidence hashes differ')
    return {
        'schema_version': 'scale72-rank128-runtime-repair/v1',
        'predecessor_source_version': 'src-v7',
        'predecessor_campaign': 'campaign-v8',
        **values,
        'failed_stage': 'prepare',
        'failed_exit_code': 1,
        'gpu_used': False,
        'predecessor_output_absent': True,
        'repair': 'stage the omitted parent tokenizer-audit evidence; scientific protocol unchanged',
    }


def require_rank_only_config(old_config, config, source_root):
    if set(config) != set(old_config):
        raise RuntimeError('configuration key set changed')
    for name, value in old_config.items():
        if name not in {'rank', 'excluded_identities'} and config[name] != value:
            raise RuntimeError('unexpected configuration change: ' + name)
    if (old_config.get('rank') != OLD_RANK or config.get('rank') != NEW_RANK or
            old_config.get('lr') != UNCHANGED_LR or config.get('lr') != UNCHANGED_LR or
            config.get('source_code_sha256') != old_config.get('source_code_sha256') or
            config.get('ridge_fit_policy') != old_config.get('ridge_fit_policy') or
            config.get('training_context_policy') != old_config.get('training_context_policy') or
            config['excluded_identities'].get('sha256') != old_config['excluded_identities'].get('sha256') or
            Path(config['excluded_identities'].get('path', '')).parent != source_root):
        raise RuntimeError('configuration has more than the declared rank change')
    return True


def gpu_admission():
    output = subprocess.check_output([
        'nvidia-smi', '--query-gpu=index,uuid,memory.free',
        '--format=csv,noheader,nounits'], text=True)
    rows = [[value.strip() for value in line.split(',')]
            for line in output.splitlines() if line.strip()]
    selected = {uuid for index, uuid, _ in rows if int(index) in range(4)}
    if len(selected) != 4:
        raise RuntimeError('four selected H100 GPUs are not present')
    for index, _, free in rows:
        if int(index) in range(4) and int(free) < 70 * 1024:
            raise RuntimeError(f'GPU{index} has less than 70 GiB free')
    processes = subprocess.check_output([
        'nvidia-smi', '--query-compute-apps=gpu_uuid,pid,process_name',
        '--format=csv,noheader,nounits'], text=True)
    for line in processes.splitlines():
        if line.split(',')[0].strip() in selected:
            raise RuntimeError('selected GPU occupied: ' + line)
    memory = {
        line.split(':')[0]: int(line.split()[1]) * 1024
        for line in Path('/proc/meminfo').read_text().splitlines()
    }
    disk_free = shutil.disk_usage(ROOT).free
    if memory['MemAvailable'] < 300 * 1024**3 or disk_free < 300 * 1024**3:
        raise RuntimeError('paired captures require 300 GiB available host RAM and disk')
    return {
        'gpus': rows,
        'gpu_processes': processes,
        'host_memory_available_bytes': memory['MemAvailable'],
        'disk_free_bytes': disk_free,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source-version', default='src-v8')
    parser.add_argument('--campaign', default='campaign-v9')
    args = parser.parse_args()
    if args.source_version != 'src-v8' or args.campaign != 'campaign-v9':
        raise ValueError('V9 supervisor is frozen to src-v8/campaign-v9')
    for value in (args.source_version, args.campaign):
        if not value or '/' in value or '..' in value:
            raise ValueError('version names must be simple path components')
    source_root = ROOT / args.source_version
    campaign = ROOT / args.campaign
    manifest = read(source_root / 'deployment-manifest.json')
    if manifest.get('version') != args.source_version:
        raise RuntimeError('source manifest version differs from requested deployment')
    verify_deployment(source_root, manifest['files'])
    public = read(ROOT / 'public-model-manifest.json')
    if not (ROOT / 'staging-DONE.json').is_file():
        raise RuntimeError('public model staging is incomplete')
    lock = (ROOT / 'h100-campaign.lock').open('a')
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    receipt_path = ROOT / f'{args.campaign}-supervisor.json'
    if receipt_path.exists():
        raise RuntimeError('supervisor receipt already exists; never duplicate')
    if not (campaign / 'prepare/DONE.json').is_file():
        raise RuntimeError('CPU preparation must finish before GPU supervisor')
    for stage in ('smoke', 'train', 'development', 'final'):
        if (campaign / stage).exists():
            raise RuntimeError('V9 must start every GPU stage fresh: ' + stage)
        for suffix in ('.log', '-exit.json'):
            if (ROOT / f'{args.campaign}-{stage}{suffix}').exists():
                raise RuntimeError('V9 stage evidence already exists: ' + stage + suffix)

    iteration = read(campaign / 'iteration.json')
    runtime_repair = require_runtime_repair()
    expected_iteration = {
        'schema_version': ITERATION_SCHEMA,
        'parent_campaign': 'campaign-v7',
        'changed_source_modules': [],
        'source_code_sha256_unchanged': True,
        'old_rank': OLD_RANK,
        'new_rank': NEW_RANK,
        'lr_unchanged': UNCHANGED_LR,
        'scientific_change': SCIENTIFIC_CHANGE,
        'training_initialization': TRAINING_INITIALIZATION,
        'evaluation_data_byte_identical': DATA_NAMES,
        'inherited_stages': [],
        'new_stages': ['smoke', 'train', 'development', 'final'],
        'final_has_not_run': True,
        'runtime_repair': runtime_repair,
    }
    if any(iteration.get(key) != value for key, value in expected_iteration.items()):
        raise RuntimeError('rank-128 declaration differs from the frozen protocol')
    parent_audit_sha = require_parent_rejection(source_root, iteration)
    ridge_bindings = require_ridge_lineage(iteration)
    precision_bindings = require_precision_lineage(iteration)
    parent = ROOT / 'campaign-v7'
    for field, path in {
        'parent_config_sha256': parent / 'config.json',
        'parent_verdict_sha256': parent / 'development/REJECTED.json',
        'parent_supervisor_sha256': ROOT / 'campaign-v7-supervisor.json',
        'new_config_sha256': campaign / 'config.json',
        'new_prepare_done_sha256': campaign / 'prepare/DONE.json',
    }.items():
        if digest(path) != iteration.get(field):
            raise RuntimeError('iteration provenance changed: ' + field)

    config, old_config = read(campaign / 'config.json'), read(parent / 'config.json')
    require_rank_only_config(old_config, config, source_root)
    if iteration.get('ridge_fit_policy') != old_config.get('ridge_fit_policy'):
        raise RuntimeError('iteration ridge policy differs')
    for name, expected in config['source_code_sha256'].items():
        deployed_name = f'research/router/research/real_kv_transfer/{name}'
        if manifest['files'].get(deployed_name) != expected:
            raise RuntimeError('production source differs from V7: ' + name)
    parent_hashes = read(parent / 'data/hashes.json')
    new_hashes = read(campaign / 'data/hashes.json')
    if (iteration.get('parent_data_hashes') != parent_hashes or
            iteration.get('new_data_hashes') != new_hashes or new_hashes != parent_hashes):
        raise RuntimeError('data hash manifests differ')
    for name in DATA_NAMES:
        if digest(parent / 'data' / name) != digest(campaign / 'data' / name):
            raise RuntimeError('frozen data changed: ' + name)

    audit_path = campaign / 'prepare/independent-tokenizer-audit.json'
    audit = read(audit_path)
    prepared = read(campaign / 'prepare/DONE.json')
    if prepared.get('runtime_repair') != runtime_repair:
        raise RuntimeError('prepare receipt runtime repair provenance differs')
    expected_audit = {
        'schema_version': PREPARE_AUDIT_SCHEMA,
        'validation_passed': True,
        'gpu_used': False,
        'config_sha256': digest(campaign / 'config.json'),
        'iteration_sha256': digest(campaign / 'iteration.json'),
        'evaluation_data_byte_identical': True,
        'original_training_rows_retained': 512,
        'derived_counterfactual_cases': 512,
        'total_training_contexts': 1024,
        'questions_per_update': 16,
        'supervised_tokens_per_update': 32,
        'parent_config_sha256': digest(parent / 'config.json'),
        'parent_independent_audit_sha256': parent_audit_sha,
        'parent_rank': OLD_RANK,
        'new_rank': NEW_RANK,
        'lr_unchanged': UNCHANGED_LR,
        'parent_precision_diagnostic_sha256': precision_bindings,
        'parent_precision_diagnostic_non_rescue': True,
        'runtime_repair': runtime_repair,
        'audit_script_sha256': digest(source_root / 'validate_prepared_v7.py'),
        **ridge_bindings,
    }
    if any(audit.get(key) != value for key, value in expected_audit.items()):
        raise RuntimeError('independent CPU preparation audit differs from V9 protocol')
    derived = campaign / 'prepare/derived-counterfactual-cases.json'
    if audit.get('derived_counterfactual_sha256') != digest(derived):
        raise RuntimeError('paired training contexts are not bound by the CPU audit')
    if (audit.get('rows_per_split') != {'train': 512, 'dev': 64, 'test': 256,
                                        'warmup': 16, 'final': 256} or
            audit.get('frozen_identities') != 424 or
            audit.get('historical_exclusions') != 1004):
        raise RuntimeError('CPU audit split or identity shape differs')

    state = {
        'pid': os.getpid(),
        'time': time.time(),
        'status': 'admission',
        'source_version': args.source_version,
        'campaign': args.campaign,
        'source_manifest_sha256': digest(source_root / 'deployment-manifest.json'),
        'iteration_sha256': digest(campaign / 'iteration.json'),
        'prepare_audit_sha256': digest(audit_path),
        'old_rank': OLD_RANK,
        'new_rank': NEW_RANK,
        'lr_unchanged': UNCHANGED_LR,
        'parent_precision_diagnostic_sha256': precision_bindings,
        'runtime_repair': runtime_repair,
        **ridge_bindings,
        'completed': [],
    }
    write(receipt_path, state)
    try:
        state['admission'] = gpu_admission()
        base = [
            str(ROOT / 'runtime-v2/bin/python'), '-u', '-m',
            'router.research.real_kv_transfer.cross_family_scale72',
            '--source', public['source']['path'],
            '--target', public['target']['path'],
            '--output', str(campaign),
            '--excluded-identities', str(source_root / 'historical-excluded-identities.json'),
            '--train-count', '128',
            '--paired-counterfactual-training',
            '--ridge-accumulation', 'fp64',
            '--rank', str(NEW_RANK),
            '--lr', str(UNCHANGED_LR),
        ]
        env = {
            **os.environ,
            'PYTHONPATH': str(source_root / 'research'),
            'CUDA_VISIBLE_DEVICES': '0,1,2,3',
            'USE_TF': '0',
            'USE_FLAX': '0',
            'TOKENIZERS_PARALLELISM': 'false',
            'PYTORCH_CUDA_ALLOC_CONF': 'expandable_segments:True',
            'OMP_NUM_THREADS': '8',
            'MKL_NUM_THREADS': '8',
        }
        for stage in ('smoke', 'train', 'development', 'final'):
            verify_deployment(source_root, manifest['files'])
            if stage == 'final' and not (campaign / 'development/ACCEPTED.json').is_file():
                raise RuntimeError('final is forbidden without development acceptance')
            command = [*base, '--stage', stage]
            with (ROOT / f'{args.campaign}-{stage}.log').open('x') as log:
                child = subprocess.Popen(
                    command,
                    cwd=source_root,
                    env=env,
                    stdin=subprocess.DEVNULL,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    pass_fds=(lock.fileno(),),
                )
                state.update(
                    status='running', stage=stage, worker_pid=child.pid,
                    time=time.time(), command=command)
                write(receipt_path, state)
                code = child.wait()
            finished = {
                'stage': stage,
                'worker_pid': child.pid,
                'execution': 'new',
                'exit_code': code,
                'finished': time.time(),
            }
            with (ROOT / f'{args.campaign}-{stage}-exit.json').open('x') as stream:
                json.dump(finished, stream, indent=2, sort_keys=True)
                stream.write('\n')
            state['completed'].append(finished)
            if stage == 'development' and code == 2:
                state.update(status='development_rejected', time=time.time())
                write(receipt_path, state)
                return
            if code:
                raise RuntimeError(f'{stage} exited {code}; preserve evidence')
            if stage == 'train':
                verify_deployment(source_root, manifest['files'])
                proof_path = campaign / 'train/step0-rank-equivalence.json'
                if proof_path.exists():
                    raise RuntimeError('rank step-zero proof already exists; never overwrite')
                proof_command = [
                    str(ROOT / 'runtime-v2/bin/python'),
                    '-u',
                    str(source_root / 'verify_rank128_step0_v2.py'),
                    '--root', str(ROOT),
                    '--output', str(proof_path),
                ]
                proof_env = {
                    **env,
                    'CUDA_VISIBLE_DEVICES': '',
                    'PYTHONPATH': str(source_root / 'research'),
                }
                proof_child = subprocess.Popen(
                    proof_command,
                    cwd=source_root,
                    env=proof_env,
                    stdin=subprocess.DEVNULL,
                    pass_fds=(lock.fileno(),),
                )
                proof_code = proof_child.wait()
                proof_receipt = {
                    'command': proof_command,
                    'pid': proof_child.pid,
                    'exit_code': proof_code,
                    'finished': time.time(),
                    'artifact_sha256': digest(proof_path) if proof_path.is_file() else None,
                }
                state['rank_step0_validation'] = proof_receipt
                write(receipt_path, state)
                if proof_code or not proof_path.is_file():
                    raise RuntimeError('rank step-zero equivalence validation failed')
                require_rank_step0_result(read(proof_path))
                require_rank_step0_bindings(read(proof_path), source_root)
        state.update(status='complete', time=time.time())
        write(receipt_path, state)
    except BaseException as error:
        state.update(
            status='failed', time=time.time(), error=repr(error),
            traceback=traceback.format_exc())
        write(receipt_path, state)
        raise


if __name__ == '__main__':
    main()
