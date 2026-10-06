"""Validate retrieved V11 preparation metadata without data or tensor export."""

import json
from pathlib import Path

import residual_two_pass_protocol_v1 as protocol

HERE = Path(__file__).resolve().parent
EVIDENCE = HERE / 'remote-evidence'


def main():
    read, sha = protocol.read, protocol.sha
    protocol.ROOT = EVIDENCE
    protocol.PARENT = EVIDENCE / 'campaign-v10'
    protocol.OUTPUT = EVIDENCE / 'campaign-v11'
    parent_meta = protocol.verify_parent()
    root, parent = protocol.OUTPUT, protocol.PARENT
    old, config = read(parent / 'config.json'), read(root / 'config.json')
    manifest_path = HERE / 'deployment-manifest-v10.json'
    manifest = read(manifest_path)
    assert manifest['version'] == 'src-v10'
    assert set(config) == set(old)
    for key, value in old.items():
        if key not in {'steps', 'excluded_identities', 'source_code_sha256'}:
            assert config[key] == value, key
    assert old['steps'] == 512 and config['steps'] == 1024
    assert config['rank'] == 64 and config['lr'] == 7.5e-6
    assert config['mapper_training_policy'] == protocol.POLICY
    assert config['excluded_identities']['sha256'] == old['excluded_identities']['sha256']
    assert Path(config['excluded_identities']['path']).parent.name == 'src-v10'
    changed = [name for name in old['source_code_sha256']
               if old['source_code_sha256'][name] != config['source_code_sha256'][name]]
    assert changed == ['cross_family_scale72.py']
    for name, value in config['source_code_sha256'].items():
        deployed = 'research/router/research/real_kv_transfer/' + name
        assert manifest['files'][deployed] == value

    iteration = read(root / 'iteration.json')
    prepared = read(root / 'prepare/DONE.json')
    audit = read(root / 'prepare/independent-tokenizer-audit.json')
    expected_iteration = {
        'schema_version': protocol.SCHEMA, 'parent_campaign': 'campaign-v10',
        'scientific_change': protocol.SCIENTIFIC_CHANGE,
        'training_initialization': protocol.TRAINING_INITIALIZATION,
        'old_steps': 512, 'new_steps': 1024, 'training_case_visits': 2,
        'checkpoint_steps': protocol.CHECKPOINT_STEPS, 'rank_unchanged': 64,
        'lr_unchanged': 7.5e-6, 'mapper_training_policy': protocol.POLICY,
        'changed_source_modules': ['cross_family_scale72.py'],
        'inherited_stages': [], 'new_stages': ['smoke', 'train', 'development', 'final'],
        'final_has_not_run': True,
    }
    assert all(iteration.get(key) == value for key, value in expected_iteration.items())
    assert iteration['source_manifest_sha256'] == sha(manifest_path)
    assert iteration['new_config_sha256'] == prepared['config_sha256'] == audit['config_sha256'] == sha(root / 'config.json')
    assert iteration['new_prepare_done_sha256'] == sha(root / 'prepare/DONE.json')
    assert audit['iteration_sha256'] == sha(root / 'iteration.json')
    assert all(iteration.get(key) == value for key, value in parent_meta.items())
    assert all(prepared.get(key) == value for key, value in parent_meta.items())
    parent_iteration = read(parent / 'iteration.json')
    for key in protocol.LINEAGE_FIELDS:
        assert iteration.get(key) == parent_iteration.get(key), key
    hashes = read(root / 'data/hashes.json')
    assert hashes == read(parent / 'data/hashes.json')
    assert hashes == iteration['new_data_hashes'] == iteration['parent_data_hashes']
    assert prepared['data_hash_manifest_sha256'] == sha(root / 'data/hashes.json')
    for name in protocol.DATA_NAMES:
        assert sha(root / 'data' / name) == sha(parent / 'data' / name) == hashes[name]
    derived = root / 'prepare/derived-counterfactual-cases.json'
    assert sha(derived) == sha(parent / 'prepare/derived-counterfactual-cases.json')
    assert audit['derived_counterfactual_sha256'] == audit['parent_derived_counterfactual_sha256'] == sha(derived)
    assert audit['schema_version'] == protocol.PREPARE_SCHEMA
    assert audit['validation_passed'] is True and audit['gpu_used'] is False
    assert audit['rows_per_split'] == {'train': 512, 'dev': 64, 'test': 256, 'warmup': 16, 'final': 256}
    assert audit['total_frozen_rows_checked'] == 1104 and audit['frozen_identities'] == 424
    assert audit['historical_exclusions'] == 1004 and audit['total_training_contexts'] == 1024
    assert audit['old_steps'] == 512 and audit['new_steps'] == 1024
    assert audit['training_case_visits'] == 2 and audit['checkpoint_steps'] == protocol.CHECKPOINT_STEPS
    assert audit['audit_script_sha256'] == manifest['files']['validate_prepared_v9.py']
    exit_receipt = read(EVIDENCE / 'prepare-v11-exit.json')
    supervisor = read(EVIDENCE / 'prepare-v11-supervisor.json')
    assert exit_receipt['exit_code'] == 0 and exit_receipt['gpu_used'] is False
    assert supervisor['status'] == 'complete' and supervisor['completed'] == exit_receipt['completed']
    assert supervisor['exit_receipt_sha256'] == sha(EVIDENCE / 'prepare-v11-exit.json')
    assert exit_receipt['manifest_sha256'] == supervisor['manifest_sha256'] == sha(manifest_path)
    assert len(exit_receipt['completed']) == 2 and all(item['exit_code'] == 0 for item in exit_receipt['completed'])
    result = {
        'campaign': 'campaign-v11', 'validation_passed': True,
        'config_sha256': sha(root / 'config.json'),
        'iteration_sha256': sha(root / 'iteration.json'),
        'prepare_audit_sha256': sha(root / 'prepare/independent-tokenizer-audit.json'),
        'source_manifest_sha256': sha(manifest_path),
        'frozen_data_reused_locally_after_remote_hash_match': True,
        'datasets_or_tensor_payloads_downloaded': False,
        'validator_sha256': sha(Path(__file__)),
    }
    protocol.write(EVIDENCE / 'campaign-v11-prelaunch-validation-v1.json', result)
    print(json.dumps(result))


if __name__ == '__main__':
    main()
