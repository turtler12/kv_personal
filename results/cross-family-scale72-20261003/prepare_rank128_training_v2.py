"""Freeze the rank-128 successor using CPU-only metadata work."""

from argparse import Namespace
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import time


ROOT = Path('/home/ubuntu/cross-family-scale72-20261003')
PARENT = ROOT / 'campaign-v7'
OUTPUT = ROOT / 'campaign-v9'
SOURCE = ROOT / 'src-v8'
DATA_NAMES = ['train.json', 'dev.json', 'test.json', 'warmup.json', 'final.json']
UNCHANGED_LR = 7.5e-6
OLD_RANK = 64
NEW_RANK = 128
ITERATION_SCHEMA = 'scale72-rank128/v1'
SCIENTIFIC_CHANGE = 'residual rank 64 to 128; all other protocol fields unchanged'
TRAINING_INITIALIZATION = 'fresh ridge fit, captures, and AdamW; no inherited stages or checkpoints'
DEVELOPMENT_AUDIT_SCHEMA = 'independent-scale72-development-validation/v1'
DEVELOPMENT_AUDIT = ROOT / 'independent-development-validation-v7.json'
PARENT_VALIDATOR_SHA256 = '52a993b85f0f3f839f7e1b112be694d64067e661c3041977f0df6b93fdb6a0b3'
PRECISION_PATHS = {
    'independent_audit': ROOT / 'precision-diagnostic-v2-independent-validation-v1.json',
    'result': ROOT / 'precision-diagnostic-v2/result.json',
    'done': ROOT / 'precision-diagnostic-v2/DONE.json',
    'rows': ROOT / 'precision-diagnostic-v2/rows.jsonl',
    'exit': ROOT / 'precision-diagnostic-v2-exit.json',
    'supervisor': ROOT / 'precision-diagnostic-v2-supervisor.json',
    'token_audit': ROOT / 'precision-diagnostic-v2-token-audit-v1.json',
}
FAILED_PREPARE_PATHS = {
    'failed_prepare_launch_sha256': ROOT / 'prepare-v8-launch.json',
    'failed_prepare_supervisor_sha256': ROOT / 'prepare-v8-supervisor.json',
    'failed_prepare_exit_sha256': ROOT / 'prepare-v8-exit.json',
    'failed_prepare_log_sha256': ROOT / 'prepare-v8.log',
}
RIDGE_PATHS = {
    'parent_ridge_diagnostic_independent_audit_sha256': ROOT / 'independent-ridge-diagnostic-v1-validation.json',
    'parent_ridge_diagnostic_result_sha256': ROOT / 'ridge-diagnostic-v1/result.json',
    'parent_ridge_diagnostic_done_sha256': ROOT / 'ridge-diagnostic-v1/DONE.json',
    'parent_ridge_diagnostic_supervisor_sha256': ROOT / 'ridge-diagnostic-v1-supervisor.json',
    'parent_ridge_diagnostic_exit_sha256': ROOT / 'ridge-diagnostic-v1-exit.json',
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


def parent_artifact_paths():
    return {
        'config': PARENT / 'config.json',
        'development_exit': ROOT / 'campaign-v7-development-exit.json',
        'iteration': PARENT / 'iteration.json',
        'paired_cases': PARENT / 'development/paired-cases.json',
        'paired_rows': PARENT / 'development/paired-rows.jsonl',
        'paired_summary': PARENT / 'development/paired-summary.json',
        'prepare_done': PARENT / 'prepare/DONE.json',
        'selection': PARENT / 'development/selection.json',
        'supervisor_receipt': ROOT / 'campaign-v7-supervisor.json',
        'tokenizer_audit': ROOT / 'campaign-v7-development-tokenizer-audit.json',
        'verdict': PARENT / 'development/REJECTED.json',
    }


def require_rejected_parent():
    assert sha(DEVELOPMENT_AUDIT) == 'be4d1a504667c37b197861a5d3b5d0e4d8d2aa7e42365c2b7260607a60ae54f9'
    audit = read(DEVELOPMENT_AUDIT)
    assert audit.get('schema_version') == DEVELOPMENT_AUDIT_SCHEMA
    assert audit.get('campaign') == PARENT.name
    assert audit.get('protocol_valid') is True
    assert audit.get('scientific_acceptance_passed') is False
    assert audit.get('driver_accepted') is False
    receipt = read(ROOT / 'campaign-v7-supervisor.json')
    assert receipt.get('status') == 'development_rejected'
    assert [(row['stage'], row['exit_code']) for row in receipt.get('completed', [])] == [
        ('smoke', 0), ('train', 0), ('development', 2)]
    verdict = read(PARENT / 'development/REJECTED.json')
    assert verdict.get('accepted') is False and verdict.get('final_has_not_run') is True
    assert not (PARENT / 'final').exists(), 'parent final outcomes must remain unseen'
    paths = parent_artifact_paths()
    assert set(audit.get('artifact_sha256', {})) == set(paths) | {'validator'}
    assert audit['artifact_sha256']['validator'] == PARENT_VALIDATOR_SHA256
    for name, path in paths.items():
        assert path.is_file(), f'missing parent evidence: {path}'
        assert audit['artifact_sha256'][name] == sha(path), name
    selection_hashes = audit.get('selection_artifact_sha256', {})
    expected_selection = {
        f'selection-step-{step:05d}{suffix}'
        for step in (0, 128, 256, 384, 512)
        for suffix in ('.jsonl', '.summary.json')
    }
    assert set(selection_hashes) == expected_selection
    for name, expected in selection_hashes.items():
        assert Path(name).name == name
        assert sha(PARENT / 'development' / name) == expected, name
    validator_path = SOURCE / 'validate_results.py'
    assert sha(validator_path) == PARENT_VALIDATOR_SHA256
    return audit, sha(validator_path)


def require_ridge_bindings(parent_iteration):
    bindings = {}
    for field, path in RIDGE_PATHS.items():
        assert path.is_file(), f'missing ridge evidence: {path}'
        value = sha(path)
        assert parent_iteration.get(field) == value, field
        bindings[field] = value
    done = read(RIDGE_PATHS['parent_ridge_diagnostic_done_sha256'])
    assert done.get('result_sha256') == bindings['parent_ridge_diagnostic_result_sha256']
    return bindings


def require_precision_bindings():
    hashes = {name: sha(path) for name, path in PRECISION_PATHS.items()}
    assert hashes['independent_audit'] == '043ee147b28961badc23077f273c26d157fe03bac9e0bf486c31bef9c14024fc'
    assert hashes['token_audit'] == 'ded665ff91615a9bac9025c20e189e05e22aa01204757799a7266f4e553e6a3e'
    audit = read(PRECISION_PATHS['independent_audit'])
    assert audit.get('validation_passed') is True
    assert audit.get('request_count') == 1280 and audit.get('frozen_cases') == 128
    artifact = audit.get('artifact_sha256', {})
    for name in ('result', 'done', 'rows', 'exit', 'supervisor'):
        assert artifact.get('diagnostic_' + name if name in {'exit', 'supervisor'} else name) == hashes[name]
    gates = audit['diagnostic_gates']
    assert gates['dense_sparse_exact']['bf16_1024_dense_sparse_exact_tokens_and_eos'] is False
    candidates = gates['precision_candidates']
    assert all(candidate['8192']['primary_accuracy_at_least_95pct'] is False
               for candidate in candidates.values())
    assert all(candidate['8192']['wrong_source_overall_at_least_90pct'] is False
               for candidate in candidates.values())
    assert all(candidate['8192']['wrong_source_changed_at_least_90pct'] is False
               and candidate['8192']['wrong_source_unchanged_at_least_90pct'] is False
               for candidate in candidates.values())
    assert not any(all(candidate[length]['primary_accuracy_at_least_95pct'] and
                       candidate[length]['wrong_source_overall_at_least_90pct']
                       for length in ('1024', '8192'))
                   for candidate in candidates.values())
    token_audit = read(PRECISION_PATHS['token_audit'])
    assert token_audit.get('valid') is True
    assert token_audit.get('decoded_answers_equal_recorded') is True
    assert token_audit.get('correctness_recomputed_from_decoded_ids') is True
    assert token_audit.get('models_or_checkpoints_loaded') is False
    assert token_audit.get('cuda_initialized') is False
    for name in ('result', 'done', 'rows'):
        assert token_audit['artifact_sha256'][name] == hashes[name]
    return hashes


def require_runtime_repair():
    assert not (ROOT / 'campaign-v8').exists()
    assert not (ROOT / 'campaign-v8-supervisor.json').exists()
    assert not (ROOT / 'campaign-v8-launch.json').exists()
    values = {field: sha(path) for field, path in FAILED_PREPARE_PATHS.items()}
    assert values == {
        'failed_prepare_launch_sha256': 'd3dbaaa8415f06429975b692ffe54fab2405881da46454c18fed48b0d393b13b',
        'failed_prepare_supervisor_sha256': '2cd41fa3c3f9cbd9733621e3958dbacc1b5353dd8cd32213928b0ce4e6cfc035',
        'failed_prepare_exit_sha256': 'e555bbdc0b35470ff0f68ad98722c8596382ced0cb8c320388ec890552acbbaf',
        'failed_prepare_log_sha256': 'd5ca97eb7530f5e479759ec36700c8bf81cc1d9376595247c8d6c655afafe8c2',
    }
    launch = read(FAILED_PREPARE_PATHS['failed_prepare_launch_sha256'])
    supervisor = read(FAILED_PREPARE_PATHS['failed_prepare_supervisor_sha256'])
    exit_receipt = read(FAILED_PREPARE_PATHS['failed_prepare_exit_sha256'])
    assert launch.get('campaign') == 'campaign-v8' and launch.get('source') == 'src-v7'
    assert launch.get('gpu_used') is False
    assert supervisor.get('status') == 'failed' and supervisor.get('gpu_used') is False
    assert supervisor.get('last_exit_code') == 1
    assert exit_receipt.get('exit_code') == 1 and exit_receipt.get('gpu_used') is False
    assert supervisor.get('completed') == exit_receipt.get('completed')
    completed = supervisor['completed']
    assert len(completed) == 1 and completed[0]['exit_code'] == 1
    assert completed[0]['command'] == [
        str(ROOT / 'runtime-v2/bin/python'), '-u',
        str(ROOT / 'src-v7/prepare_rank128_training_v1.py')]
    log = FAILED_PREPARE_PATHS['failed_prepare_log_sha256'].read_text()
    assert 'missing parent evidence' in log
    assert str(ROOT / 'campaign-v7-development-tokenizer-audit.json') in log
    tokenizer = ROOT / 'campaign-v7-development-tokenizer-audit.json'
    assert sha(tokenizer) == '4222837597732da7fdb7ba08ea0afa37347d44776f29e9e48e9806f7ea2e46f7'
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


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'CPU-only preparation required'
    lock = (ROOT / 'h100-campaign.lock').open('a')
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    assert not OUTPUT.exists(), 'successor already exists; never overwrite'
    parent_audit, parent_validator_sha = require_rejected_parent()
    manifest = read(SOURCE / 'deployment-manifest.json')
    assert manifest.get('version') == 'src-v8'
    for name, expected in manifest.get('files', {}).items():
        assert sha(SOURCE / name) == expected, name

    from router.research.real_kv_transfer import cross_family_scale72 as campaign
    import torch

    assert not torch.cuda.is_initialized()
    old = read(PARENT / 'config.json')
    assert old.get('lr') == UNCHANGED_LR and old.get('rank') == OLD_RANK
    parent_hashes = read(PARENT / 'data/hashes.json')
    for name in DATA_NAMES:
        assert parent_hashes.get(name) == sha(PARENT / 'data' / name), name
    args = Namespace(
        source=Path(old['source']), target=Path(old['target']), output=OUTPUT,
        train_count=128, paired_counterfactual_training=True, ridge_accumulation='fp64',
        excluded_identities=SOURCE / 'historical-excluded-identities.json',
        seed=old['seed'], rank=NEW_RANK, steps=old['steps'], ridge=old['ridge'],
        lr=UNCHANGED_LR, mse_weight=old['mse_weight'],
    )
    new = campaign._config(args)
    assert set(new) == set(old)
    for key, value in old.items():
        if key not in {'rank', 'excluded_identities'}:
            assert new[key] == value, ('unexpected protocol change', key)
    assert new['rank'] == NEW_RANK and new['lr'] == UNCHANGED_LR
    assert new['excluded_identities']['sha256'] == old['excluded_identities']['sha256']
    assert Path(new['excluded_identities']['path']).parent == SOURCE
    assert new['source_code_sha256'] == old['source_code_sha256']
    assert new['ridge_fit_policy'] == old['ridge_fit_policy']
    assert new['training_context_policy'] == old['training_context_policy']
    for name, expected in new['source_code_sha256'].items():
        deployed_name = f'research/router/research/real_kv_transfer/{name}'
        assert manifest['files'].get(deployed_name) == expected, name

    parent_iteration = read(PARENT / 'iteration.json')
    runtime_repair = require_runtime_repair()
    ridge_bindings = require_ridge_bindings(parent_iteration)
    precision_bindings = require_precision_bindings()
    parent_prefill = parent_iteration.get('parent_prefill_source_sha256')
    assert isinstance(parent_prefill, str) and len(parent_prefill) == 64
    OUTPUT.mkdir()
    (OUTPUT / 'data').mkdir()
    for name in DATA_NAMES:
        shutil.copyfile(PARENT / 'data' / name, OUTPUT / 'data' / name)
        assert sha(OUTPUT / 'data' / name) == parent_hashes[name]
    hashes = {name: sha(OUTPUT / 'data' / name) for name in DATA_NAMES}
    write(OUTPUT / 'data/hashes.json', hashes)
    write(OUTPUT / 'config.json', new)
    write(OUTPUT / 'prepare/DONE.json', {
        'time': time.time(),
        'config_sha256': sha(OUTPUT / 'config.json'),
        'data_hash_manifest_sha256': sha(OUTPUT / 'data/hashes.json'),
        'excluded_identities_sha256': sha(args.excluded_identities),
        'excluded_identity_count': 1004,
        'frozen_identity_count': 424,
        'parent_config_sha256': sha(PARENT / 'config.json'),
        'parent_independent_audit_sha256': sha(DEVELOPMENT_AUDIT),
        'old_rank': OLD_RANK,
        'new_rank': NEW_RANK,
        'lr_unchanged': UNCHANGED_LR,
        'parent_precision_diagnostic_sha256': precision_bindings,
        'parent_precision_diagnostic_non_rescue': True,
        'runtime_repair': runtime_repair,
        'gpu_used': False,
    })
    iteration = {
        'schema_version': ITERATION_SCHEMA,
        'time': time.time(),
        'parent_campaign': PARENT.name,
        'parent_config_sha256': sha(PARENT / 'config.json'),
        'parent_verdict_sha256': sha(PARENT / 'development/REJECTED.json'),
        'parent_supervisor_sha256': sha(ROOT / 'campaign-v7-supervisor.json'),
        'parent_independent_audit_sha256': sha(DEVELOPMENT_AUDIT),
        'parent_validator_sha256': parent_validator_sha,
        'parent_development_artifact_sha256': parent_audit['artifact_sha256'],
        'parent_selection_artifact_sha256': parent_audit['selection_artifact_sha256'],
        'parent_data_hashes': parent_hashes,
        'new_config_sha256': sha(OUTPUT / 'config.json'),
        'new_prepare_done_sha256': sha(OUTPUT / 'prepare/DONE.json'),
        'new_data_hashes': hashes,
        'changed_source_modules': [],
        'source_code_sha256_unchanged': True,
        'old_rank': OLD_RANK,
        'new_rank': NEW_RANK,
        'lr_unchanged': UNCHANGED_LR,
        'parent_precision_diagnostic_sha256': precision_bindings,
        'parent_precision_diagnostic_non_rescue': True,
        'runtime_repair': runtime_repair,
        **ridge_bindings,
        'parent_prefill_source_sha256': parent_prefill,
        'ridge_fit_policy': old['ridge_fit_policy'],
        'scientific_change': SCIENTIFIC_CHANGE,
        'training_initialization': TRAINING_INITIALIZATION,
        'evaluation_data_byte_identical': DATA_NAMES,
        'inherited_stages': [],
        'new_stages': ['smoke', 'train', 'development', 'final'],
        'final_has_not_run': True,
    }
    write(OUTPUT / 'iteration.json', iteration)
    campaign._validate_existing_campaign(args)
    assert not torch.cuda.is_initialized()
    print(json.dumps(iteration, indent=2))


if __name__ == '__main__':
    main()
