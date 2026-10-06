"""Run the immutable lower-learning-rate successor after CPU validation."""

import argparse
from copy import deepcopy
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
OLD_LR = 1e-5
NEW_LR = 7.5e-6
ITERATION_SCHEMA = 'scale72-lower-lr/v1'
PREPARE_AUDIT_SCHEMA = 'scale72-lower-lr-preparation-validation/v1'
SCIENTIFIC_CHANGE = 'learning rate 1e-5 to 7.5e-6; all other protocol fields unchanged'
TRAINING_INITIALIZATION = 'fresh ridge fit, captures, and AdamW; no inherited stages or checkpoints'
DEVELOPMENT_AUDIT_SCHEMA = 'independent-scale72-development-validation/v1'
PARENT_VALIDATOR_SHA256 = 'cd5434df02433a45b2ee43dac584bf84534077b42817806ebe80eb4842d9a3b2'
PARENT_RECHECK_SHA256 = '78c0e39150677f8105b151b7ea7132d27cdb04cef9f6aeda3231d9faeb7e1fbb'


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
    parent = ROOT / 'campaign-v6'
    return {
        'config': parent / 'config.json',
        'development_exit': ROOT / 'campaign-v6-development-exit.json',
        'iteration': parent / 'iteration.json',
        'paired_cases': parent / 'development/paired-cases.json',
        'paired_rows': parent / 'development/paired-rows.jsonl',
        'paired_summary': parent / 'development/paired-summary.json',
        'prepare_done': parent / 'prepare/DONE.json',
        'selection': parent / 'development/selection.json',
        'supervisor_receipt': ROOT / 'campaign-v6-supervisor.json',
        'tokenizer_audit': ROOT / 'campaign-v6-development-tokenizer-audit.json',
        'verdict': parent / 'development/REJECTED.json',
    }


def require_parent_rejection(source_root, iteration):
    parent = ROOT / 'campaign-v6'
    audit_path = ROOT / 'independent-development-validation-v6.json'
    audit = read(audit_path)
    if (audit.get('schema_version') != DEVELOPMENT_AUDIT_SCHEMA or
            audit.get('campaign') != parent.name or
            audit.get('protocol_valid') is not True or
            audit.get('scientific_acceptance_passed') is not False or
            audit.get('driver_accepted') is not False):
        raise RuntimeError('parent development audit does not prove a valid rejection')
    receipt = read(ROOT / 'campaign-v6-supervisor.json')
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
    recheck_path = source_root / 'independent-development-validation-v6-recheck-v1.json'
    validator_path = source_root / 'validate_results.py'
    if digest(recheck_path) != PARENT_RECHECK_SHA256:
        raise RuntimeError('current-validator V6 recheck hash differs')
    recheck = read(recheck_path)
    if (recheck.get('schema_version') != DEVELOPMENT_AUDIT_SCHEMA or
            recheck.get('protocol_valid') is not True or
            recheck.get('scientific_acceptance_passed') is not False or
            recheck.get('driver_accepted') is not False or
            recheck['artifact_sha256'].get('validator') != digest(validator_path)):
        raise RuntimeError('current-validator V6 recheck is invalid')
    normalized = deepcopy(recheck)
    normalized['artifact_sha256']['validator'] = audit['artifact_sha256']['validator']
    if normalized != audit:
        raise RuntimeError('current-validator V6 recheck differs beyond validator metadata')
    if (iteration.get('parent_recheck_audit_sha256') != digest(recheck_path) or
            iteration.get('parent_recheck_validator_sha256') != digest(validator_path)):
        raise RuntimeError('iteration does not bind the current-validator V6 recheck')
    return digest(audit_path)


def require_ridge_lineage(iteration):
    parent_iteration = read(ROOT / 'campaign-v6/iteration.json')
    paths = {
        'parent_ridge_diagnostic_independent_audit_sha256': (
            'ridge_diagnostic_independent_audit_sha256',
            ROOT / 'independent-ridge-diagnostic-v1-validation.json'),
        'parent_ridge_diagnostic_result_sha256': (
            'ridge_diagnostic_result_sha256', ROOT / 'ridge-diagnostic-v1/result.json'),
        'parent_ridge_diagnostic_done_sha256': (
            'ridge_diagnostic_done_sha256', ROOT / 'ridge-diagnostic-v1/DONE.json'),
        'parent_ridge_diagnostic_supervisor_sha256': (
            'ridge_diagnostic_supervisor_sha256', ROOT / 'ridge-diagnostic-v1-supervisor.json'),
        'parent_ridge_diagnostic_exit_sha256': (
            'ridge_diagnostic_exit_sha256', ROOT / 'ridge-diagnostic-v1-exit.json'),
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
    parser.add_argument('--source-version', default='src-v6')
    parser.add_argument('--campaign', default='campaign-v7')
    args = parser.parse_args()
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
            raise RuntimeError('V7 must start every GPU stage fresh: ' + stage)

    iteration = read(campaign / 'iteration.json')
    expected_iteration = {
        'schema_version': ITERATION_SCHEMA,
        'parent_campaign': 'campaign-v6',
        'changed_source_modules': [],
        'source_code_sha256_unchanged': True,
        'old_lr': OLD_LR,
        'new_lr': NEW_LR,
        'scientific_change': SCIENTIFIC_CHANGE,
        'training_initialization': TRAINING_INITIALIZATION,
        'evaluation_data_byte_identical': DATA_NAMES,
        'inherited_stages': [],
        'new_stages': ['smoke', 'train', 'development', 'final'],
        'final_has_not_run': True,
    }
    if any(iteration.get(key) != value for key, value in expected_iteration.items()):
        raise RuntimeError('lower-learning-rate declaration differs from the frozen protocol')
    parent_audit_sha = require_parent_rejection(source_root, iteration)
    ridge_bindings = require_ridge_lineage(iteration)
    parent = ROOT / 'campaign-v6'
    for field, path in {
        'parent_config_sha256': parent / 'config.json',
        'parent_verdict_sha256': parent / 'development/REJECTED.json',
        'parent_supervisor_sha256': ROOT / 'campaign-v6-supervisor.json',
        'new_config_sha256': campaign / 'config.json',
        'new_prepare_done_sha256': campaign / 'prepare/DONE.json',
    }.items():
        if digest(path) != iteration.get(field):
            raise RuntimeError('iteration provenance changed: ' + field)

    config, old_config = read(campaign / 'config.json'), read(parent / 'config.json')
    if set(config) != set(old_config):
        raise RuntimeError('configuration key set changed')
    for name, value in old_config.items():
        if name not in {'lr', 'excluded_identities'} and config[name] != value:
            raise RuntimeError('unexpected configuration change: ' + name)
    if (old_config.get('lr') != OLD_LR or config.get('lr') != NEW_LR or
            config.get('source_code_sha256') != old_config.get('source_code_sha256') or
            config.get('ridge_fit_policy') != old_config.get('ridge_fit_policy') or
            iteration.get('ridge_fit_policy') != old_config.get('ridge_fit_policy') or
            config.get('training_context_policy') != old_config.get('training_context_policy') or
            config['excluded_identities'].get('sha256') != old_config['excluded_identities'].get('sha256') or
            Path(config['excluded_identities'].get('path', '')).parent != source_root):
        raise RuntimeError('configuration has more than the declared learning-rate change')
    for name, expected in config['source_code_sha256'].items():
        deployed_name = f'research/router/research/real_kv_transfer/{name}'
        if manifest['files'].get(deployed_name) != expected:
            raise RuntimeError('production source differs from V6: ' + name)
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
        'parent_lr': OLD_LR,
        'new_lr': NEW_LR,
        'audit_script_sha256': digest(source_root / 'validate_prepared_v5.py'),
        **ridge_bindings,
    }
    if any(audit.get(key) != value for key, value in expected_audit.items()):
        raise RuntimeError('independent CPU preparation audit differs from V7 protocol')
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
        'old_lr': OLD_LR,
        'new_lr': NEW_LR,
        'parent_recheck_audit_sha256': iteration['parent_recheck_audit_sha256'],
        'parent_recheck_validator_sha256': iteration['parent_recheck_validator_sha256'],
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
            '--lr', str(NEW_LR),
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
            write(ROOT / f'{args.campaign}-{stage}-exit.json', finished)
            state['completed'].append(finished)
            if stage == 'development' and code == 2:
                state.update(status='development_rejected', time=time.time())
                write(receipt_path, state)
                return
            if code:
                raise RuntimeError(f'{stage} exited {code}; preserve evidence')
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
