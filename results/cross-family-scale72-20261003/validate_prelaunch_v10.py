"""Validate retrieved V10 metadata against existing local data without data export."""
import json
from pathlib import Path

import residual_only_protocol_v1 as protocol

HERE = Path(__file__).resolve().parent
EVIDENCE = HERE / 'remote-evidence'


def main():
    read, sha = protocol.read, protocol.sha
    protocol.ROOT = EVIDENCE
    protocol.PARENT = EVIDENCE / 'campaign-v7'
    protocol.COMPARISON = EVIDENCE / 'campaign-v9'
    parents = protocol.verify_parents()
    root = EVIDENCE / 'campaign-v10'
    old = read(protocol.PARENT / 'config.json')
    config = read(root / 'config.json')
    manifest = read(HERE / 'deployment-manifest-v9.json')
    assert set(config) == set(old) | {'mapper_training_policy'}
    for key, value in old.items():
        if key not in {'excluded_identities', 'source_code_sha256'}:
            assert config[key] == value, key
    assert config['mapper_training_policy'] == protocol.POLICY
    assert config['excluded_identities']['sha256'] == old['excluded_identities']['sha256']
    assert Path(config['excluded_identities']['path']).parent == protocol.SOURCE
    changed = [name for name in old['source_code_sha256']
               if old['source_code_sha256'][name] != config['source_code_sha256'][name]]
    assert changed == ['cross_family_scale72.py']
    for name, value in config['source_code_sha256'].items():
        assert manifest['files']['research/router/research/real_kv_transfer/' + name] == value
    iteration = read(root / 'iteration.json')
    prepared = read(root / 'prepare/DONE.json')
    audit = read(root / 'prepare/independent-tokenizer-audit.json')
    assert iteration['schema_version'] == protocol.SCHEMA
    assert iteration['scientific_change'] == protocol.SCIENTIFIC_CHANGE
    assert iteration['training_initialization'] == protocol.TRAINING_INITIALIZATION
    assert iteration['parent_campaign'] == 'campaign-v7' and iteration['comparison_campaign'] == 'campaign-v9'
    assert iteration['inherited_stages'] == [] and iteration['final_has_not_run'] is True
    assert iteration['source_manifest_sha256'] == sha(HERE / 'deployment-manifest-v9.json')
    assert iteration['new_config_sha256'] == prepared['config_sha256'] == audit['config_sha256'] == sha(root / 'config.json')
    assert iteration['new_prepare_done_sha256'] == sha(root / 'prepare/DONE.json')
    assert audit['iteration_sha256'] == sha(root / 'iteration.json')
    assert all(iteration[key] == value for key, value in parents.items())
    hashes = read(root / 'data/hashes.json')
    assert hashes == read(protocol.PARENT / 'data/hashes.json') == iteration['new_data_hashes'] == iteration['parent_data_hashes']
    assert prepared['data_hash_manifest_sha256'] == sha(root / 'data/hashes.json')
    for name in protocol.DATA_NAMES:
        assert sha(root / 'data' / name) == sha(protocol.PARENT / 'data' / name) == hashes[name]
    derived = root / 'prepare/derived-counterfactual-cases.json'
    assert sha(derived) == sha(protocol.PARENT / 'prepare/derived-counterfactual-cases.json')
    assert audit['derived_counterfactual_sha256'] == audit['parent_derived_counterfactual_sha256'] == sha(derived)
    assert audit['schema_version'] == 'scale72-residual-only-preparation-validation/v1'
    assert audit['validation_passed'] is True and audit['gpu_used'] is False
    assert audit['rows_per_split'] == {'train': 512, 'dev': 64, 'test': 256, 'warmup': 16, 'final': 256}
    assert audit['total_frozen_rows_checked'] == 1104 and audit['frozen_identities'] == 424
    assert audit['historical_exclusions'] == 1004 and audit['total_training_contexts'] == 1024
    assert audit['questions_per_update'] == 16 and audit['supervised_tokens_per_update'] == 32
    assert audit['audit_script_sha256'] == manifest['files']['validate_prepared_v8.py']
    exit_receipt = read(EVIDENCE / 'prepare-v10-exit.json')
    supervisor = read(EVIDENCE / 'prepare-v10-supervisor.json')
    assert exit_receipt['exit_code'] == 0 and exit_receipt['gpu_used'] is False
    assert supervisor['status'] == 'complete' and supervisor['completed'] == exit_receipt['completed']
    assert supervisor['exit_receipt_sha256'] == sha(EVIDENCE / 'prepare-v10-exit.json')
    assert exit_receipt['manifest_sha256'] == supervisor['manifest_sha256'] == sha(HERE / 'deployment-manifest-v9.json')
    assert len(exit_receipt['completed']) == 2 and all(item['exit_code'] == 0 for item in exit_receipt['completed'])
    result = {'campaign': 'campaign-v10', 'validation_passed': True,
              'config_sha256': sha(root / 'config.json'), 'iteration_sha256': sha(root / 'iteration.json'),
              'prepare_audit_sha256': sha(root / 'prepare/independent-tokenizer-audit.json'),
              'source_manifest_sha256': sha(HERE / 'deployment-manifest-v9.json'),
              'frozen_data_reused_locally_after_remote_hash_match': True,
              'datasets_or_tensor_payloads_downloaded': False,
              'validator_sha256': sha(Path(__file__))}
    protocol.write(EVIDENCE / 'campaign-v10-prelaunch-validation-v1.json', result)
    print(json.dumps(result))


if __name__ == '__main__':
    main()
