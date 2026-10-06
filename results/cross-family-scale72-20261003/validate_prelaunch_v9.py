"""Independently validate completed V9 CPU preparation before GPU admission."""
import hashlib
import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
EVIDENCE = HERE / 'remote-evidence'
REMOTE = Path('/home/ubuntu/cross-family-scale72-20261003')


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    spec = importlib.util.spec_from_file_location('strict_v9', HERE / 'validate_results_v9.py')
    assert spec and spec.loader
    strict = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(strict)
    root = EVIDENCE / 'campaign-v9'
    config = read(root / 'config.json')
    iteration = strict._require_rank128_iteration(root, config)
    manifest_path = HERE / 'deployment-manifest-v8.json'
    manifest = read(manifest_path)
    assert manifest['version'] == 'src-v8' and manifest['changed_production_modules'] == []
    for name, expected in config['source_code_sha256'].items():
        assert manifest['files']['research/router/research/real_kv_transfer/' + name] == expected
    audit_path = root / 'prepare/independent-tokenizer-audit.json'
    audit = read(audit_path)
    expected = {
        'schema_version': 'scale72-rank128-preparation-validation/v1',
        'validation_passed': True, 'gpu_used': False,
        'config_sha256': sha(root / 'config.json'),
        'iteration_sha256': sha(root / 'iteration.json'),
        'rows_per_split': {'train': 512, 'dev': 64, 'test': 256, 'warmup': 16, 'final': 256},
        'frozen_identities': 424, 'historical_exclusions': 1004,
        'evaluation_data_byte_identical': True, 'original_training_rows_retained': 512,
        'derived_counterfactual_cases': 512, 'total_training_contexts': 1024,
        'questions_per_update': 16, 'supervised_tokens_per_update': 32,
        'parent_rank': 64, 'new_rank': 128, 'lr_unchanged': 7.5e-6,
        'runtime_repair': iteration['runtime_repair'],
        'parent_config_sha256': sha(EVIDENCE / 'campaign-v7/config.json'),
        'parent_independent_audit_sha256': sha(EVIDENCE / 'independent-development-validation-v7.json'),
        'parent_precision_diagnostic_sha256': iteration['parent_precision_diagnostic_sha256'],
        'parent_precision_diagnostic_non_rescue': True,
        'audit_script_sha256': sha(HERE / 'validate_prepared_v7.py'),
    }
    for key, value in expected.items():
        assert audit[key] == value, key
    for key, value in iteration.items():
        if key.startswith('parent_ridge_'):
            assert audit[key] == value, key
    derived = root / 'prepare/derived-counterfactual-cases.json'
    assert sha(derived) == audit['derived_counterfactual_sha256']
    assert derived.read_bytes() == (EVIDENCE / 'campaign-v7/prepare/derived-counterfactual-cases.json').read_bytes()
    assert len(read(derived)) == 512
    supervisor_path = EVIDENCE / 'prepare-v9-supervisor.json'
    exit_path = EVIDENCE / 'prepare-v9-exit.json'
    supervisor, exit_receipt = read(supervisor_path), read(exit_path)
    assert supervisor['status'] == 'complete' and exit_receipt['exit_code'] == 0
    assert supervisor['gpu_used'] is exit_receipt['gpu_used'] is False
    assert supervisor['exit_receipt_sha256'] == sha(exit_path)
    assert supervisor['manifest_sha256'] == exit_receipt['manifest_sha256'] == sha(manifest_path)
    assert supervisor['completed'] == exit_receipt['completed']
    assert len(supervisor['completed']) == 2
    commands = [
        [str(REMOTE / 'runtime-v2/bin/python'), '-u', str(REMOTE / 'src-v8/prepare_rank128_training_v2.py')],
        [str(REMOTE / 'runtime-v2/bin/python'), '-u', str(REMOTE / 'src-v8/validate_prepared_v7.py'),
         str(REMOTE / 'campaign-v9'), '--excluded', str(REMOTE / 'src-v8/historical-excluded-identities.json'),
         '--output', str(REMOTE / 'campaign-v9/prepare/independent-tokenizer-audit.json')],
    ]
    for stage, command in zip(supervisor['completed'], commands, strict=True):
        assert stage['exit_code'] == 0 and stage['command'] == command and stage['pid'] > 0
    result = {
        'schema_version': 'independent-scale72-v9-prelaunch-validation/v1',
        'validation_passed': True, 'data_bytes_unchanged': True,
        'production_source_unchanged': True, 'derived_counterfactual_cases': 512,
        'scientific_change': 'rank 64 to 128 only; V8 packaging failure repaired in V9',
        'runtime_repair': iteration['runtime_repair'],
        'artifact_sha256': {name: sha(path) for name, path in {
            'config': root / 'config.json', 'iteration': root / 'iteration.json',
            'prepare_done': root / 'prepare/DONE.json', 'cpu_audit': audit_path,
            'derived_cases': derived, 'prepare_supervisor': supervisor_path, 'prepare_exit': exit_path,
            'manifest': manifest_path, 'validator': HERE / 'validate_results_v9.py',
            'prelaunch_validator': Path(__file__),
        }.items()},
    }
    output = EVIDENCE / 'campaign-v9-prelaunch-validation-v1.json'
    with output.open('x') as stream:
        json.dump(result, stream, indent=2, sort_keys=True)
        stream.write('\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
