"""Focused mutation checks for the scale72 lower-learning-rate lineage contract.

Uses only copied/symlinked JSON evidence in a temporary directory. It never
modifies retrieved campaign evidence or accesses model/checkpoint payloads.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
EVIDENCE = HERE / 'remote-evidence'
PARENT = EVIDENCE / 'campaign-v6'


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path: Path):
    return json.loads(path.read_text())


def write(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + '\n')


def validator_module():
    spec = importlib.util.spec_from_file_location('v7_validation_under_test', HERE / 'validate_results.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fixture(base: Path) -> Path:
    root = base / 'campaign-v7'
    (root / 'data').mkdir(parents=True)
    parent_config = read(PARENT / 'config.json')
    config = dict(parent_config)
    config['lr'] = 7.5e-6
    config['excluded_identities'] = dict(parent_config['excluded_identities'])
    config['excluded_identities']['path'] = '/synthetic/src-v6/historical-excluded-identities.json'
    write(root / 'config.json', config)
    for name in ('train.json', 'dev.json', 'test.json', 'warmup.json', 'final.json'):
        (root / 'data' / name).symlink_to(PARENT / 'data' / name)
    write(root / 'data/hashes.json', read(PARENT / 'data/hashes.json'))
    write(root / 'prepare/DONE.json', {
        'fixture': True,
        'config_sha256': sha(root / 'config.json'),
        'data_hash_manifest_sha256': sha(root / 'data/hashes.json'),
        'parent_config_sha256': sha(PARENT / 'config.json'),
        'parent_independent_audit_sha256': sha(EVIDENCE / 'independent-development-validation-v6.json'),
        'old_lr': 1e-5, 'new_lr': 7.5e-6,
    })
    parent_iteration = read(PARENT / 'iteration.json')
    iteration = {
        'schema_version': 'scale72-lower-lr/v1', 'parent_campaign': 'campaign-v6',
        'parent_config_sha256': sha(PARENT / 'config.json'),
        'parent_supervisor_sha256': sha(EVIDENCE / 'campaign-v6-supervisor.json'),
        'parent_verdict_sha256': sha(PARENT / 'development/REJECTED.json'),
        'parent_independent_audit_sha256': sha(EVIDENCE / 'independent-development-validation-v6.json'),
        'parent_data_hashes': read(PARENT / 'data/hashes.json'),
        'new_data_hashes': read(PARENT / 'data/hashes.json'),
        'new_config_sha256': sha(root / 'config.json'),
        'new_prepare_done_sha256': sha(root / 'prepare/DONE.json'),
        'evaluation_data_byte_identical': ['train.json', 'dev.json', 'test.json', 'warmup.json', 'final.json'],
        'old_lr': 1e-5, 'new_lr': 7.5e-6, 'changed_source_modules': [],
        'parent_prefill_source_sha256': parent_iteration['parent_prefill_source_sha256'],
        'scientific_change': 'learning rate 1e-5 to 7.5e-6; all other protocol fields unchanged',
        'training_initialization': 'fresh ridge fit, captures, and AdamW; no inherited stages or checkpoints',
        'inherited_stages': [], 'new_stages': ['smoke', 'train', 'development', 'final'],
        'final_has_not_run': True,
    }
    for field in ('ridge_diagnostic_independent_audit_sha256', 'ridge_diagnostic_result_sha256',
                  'ridge_diagnostic_done_sha256', 'ridge_diagnostic_supervisor_sha256',
                  'ridge_diagnostic_exit_sha256'):
        iteration['parent_' + field] = parent_iteration[field]
    write(root / 'iteration.json', iteration)
    return root


def rebind_config(root: Path) -> None:
    iteration = read(root / 'iteration.json')
    iteration['new_config_sha256'] = sha(root / 'config.json')
    write(root / 'iteration.json', iteration)


def mutate_lr(root: Path) -> None:
    config = read(root / 'config.json')
    config['lr'] = 1e-5
    write(root / 'config.json', config)
    rebind_config(root)


def mutate_source_hash(root: Path) -> None:
    config = read(root / 'config.json')
    config['source_code_sha256']['cross_family_scale72.py'] = '0' * 64
    write(root / 'config.json', config)
    rebind_config(root)


def mutate_data_bytes(root: Path) -> None:
    path = root / 'data/train.json'
    path.unlink()
    path.write_bytes((PARENT / 'data/train.json').read_bytes() + b' ')
    hashes = read(root / 'data/hashes.json')
    hashes['train.json'] = sha(path)
    write(root / 'data/hashes.json', hashes)
    iteration = read(root / 'iteration.json')
    iteration['new_data_hashes'] = hashes
    write(root / 'iteration.json', iteration)


def mutate_inherited_stage(root: Path) -> None:
    iteration = read(root / 'iteration.json')
    iteration['inherited_stages'] = ['smoke']
    write(root / 'iteration.json', iteration)


def mutate_parent_audit_binding(root: Path) -> None:
    iteration = read(root / 'iteration.json')
    iteration['parent_independent_audit_sha256'] = '0' * 64
    write(root / 'iteration.json', iteration)


def mutate_prepare_lr(root: Path) -> None:
    prepared = read(root / 'prepare/DONE.json')
    prepared['new_lr'] = 1e-5
    write(root / 'prepare/DONE.json', prepared)
    iteration = read(root / 'iteration.json')
    iteration['new_prepare_done_sha256'] = sha(root / 'prepare/DONE.json')
    write(root / 'iteration.json', iteration)


def rejects(module, root: Path, label: str) -> None:
    try:
        module._require_lower_lr_iteration(root, read(root / 'config.json'))
    except (AssertionError, ValueError):
        return
    raise AssertionError('mutation was accepted: ' + label)


def main() -> None:
    module = validator_module()
    with tempfile.TemporaryDirectory(prefix='scale72-v7-validator-') as temp:
        base = Path(temp)
        clean = fixture(base / 'clean')
        module._require_lower_lr_iteration(clean, read(clean / 'config.json'))
        mutations = {
            'lr': mutate_lr,
            'source_hash': mutate_source_hash,
            'data_bytes': mutate_data_bytes,
            'inherited_stage': mutate_inherited_stage,
            'parent_audit_binding': mutate_parent_audit_binding,
            'prepare_lr_receipt': mutate_prepare_lr,
        }
        for label, mutate in mutations.items():
            candidate = fixture(base / label)
            mutate(candidate)
            rejects(module, candidate, label)
    print(json.dumps({'baseline_accepted': True, 'rejected_mutations': sorted(mutations)}, indent=2))


if __name__ == '__main__':
    main()
