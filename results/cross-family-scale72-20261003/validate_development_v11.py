"""Independently validate a completed scale72 recovery or iteration development stage.

This intentionally stops before final evaluation: a rejected development stage can
be protocol-valid evidence even when its scientific acceptance gates fail.
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
EVIDENCE = HERE / 'remote-evidence'
VALIDATOR_PATH = HERE / 'validate_results_v11.py'
TOKEN_AUDIT_SCRIPT = HERE / 'audit_development_tokens_v1.py'
spec = importlib.util.spec_from_file_location('scale72_final_validator', VALIDATOR_PATH)
assert spec and spec.loader
validator = importlib.util.module_from_spec(spec)
spec.loader.exec_module(validator)
contract = validator.contract


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def require(condition, message):
    contract.require(condition, message)


def _require_supervisor_stage(root, lineage, *, accepted):
    """Check stage ownership and the development exit without requiring final completion."""
    receipt_path = EVIDENCE / f'{root.name}-supervisor.json'
    require(receipt_path.is_file(), 'missing retrieved supervisor receipt')
    receipt = read(receipt_path)
    is_iteration = (root / 'iteration.json').is_file()
    expected_version = (validator._iteration_source_version(read(root / 'iteration.json'))
                        if is_iteration else 'src-v2')
    manifest_path = HERE / f'deployment-manifest-{expected_version.removeprefix("src-")}.json'
    require(receipt.get('campaign') == root.name and receipt.get('source_version') == expected_version,
            'receipt campaign/source version differs')
    require(receipt.get('source_manifest_sha256') == sha(manifest_path),
            'recovery receipt source manifest differs')
    lineage_name = 'iteration' if is_iteration else 'recovery'
    require(receipt.get(lineage_name + '_sha256') == sha(root / (lineage_name + '.json')),
            'receipt does not bind lineage metadata')
    completed = receipt.get('completed')
    require(isinstance(completed, list) and len(completed) >= 3,
            'recovery receipt lacks a development stage')
    first_stages = completed[:2]
    require([item.get('stage') for item in first_stages] == ['smoke', 'train'],
            'receipt smoke/train stage order differs')
    if is_iteration:
        require(all(item.get('execution') == 'new' and item.get('exit_code') == 0
                    for item in first_stages), 'iteration smoke/train were not fresh successes')
    else:
        for item in first_stages:
            require(item.get('execution') == 'inherited'
                    and item.get('from_campaign') == lineage['parent_campaign']
                    and item.get('exit_code') == 0
                    and item.get('done_sha256') == sha(root / item['stage'] / 'DONE.json'),
                    'recovery inherited stage provenance differs')
    development = completed[2]
    require(development.get('stage') == 'development' and development.get('execution') == 'new',
            'development was not a newly executed recovery stage')
    exit_path = EVIDENCE / f'{root.name}-development-exit.json'
    require(exit_path.is_file() and read(exit_path) == development,
            'development exit artifact differs from supervisor receipt')
    expected_exit = 0 if accepted else 2
    require(development.get('exit_code') == expected_exit,
            'development supervisor exit differs from acceptance verdict')
    if accepted:
        # A successful supervisor may be running final, complete, or already have
        # entered a recorded final-stage failure; none of those alter development.
        require(receipt.get('status') in {'running', 'complete', 'failed'},
                'accepted development receipt has an invalid supervisor status')
    else:
        require(receipt.get('status') == 'development_rejected',
                'rejected development receipt has an invalid supervisor status')
        require(not (root / 'final').exists(),
                'final artifacts exist after a rejected development stage')
    return receipt_path, exit_path, receipt


def _require_runtime_contract(root, config):
    """Recheck the inherited placement/model facts needed to interpret dev rows."""
    require(not ((root / 'recovery.json').is_file() and (root / 'iteration.json').is_file()),
            'campaign cannot be both a recovery and iteration')
    lineage = (validator._require_iteration(root, config) if (root / 'iteration.json').is_file()
               else validator._require_recovery(root, config))
    if lineage.get('schema_version') == 'scale72-rank128/v1':
        validator._require_rank_step0_proof(root)
    if lineage.get('schema_version') == 'scale72-residual-only/v1':
        validator._require_residual_only_checkpoint_proof(root)
    if lineage.get('schema_version') == validator.TWO_PASS_SCHEMA:
        validator._require_residual_two_pass_checkpoint_proof(root)
    models = read(root / 'train/models.json')
    expected_layers = [1] * 27 + [2] * 27 + [3] * 26
    mapping = config['target_device_map']
    require([mapping[f'model.layers.{index}'] for index in range(80)] == expected_layers,
            'receiver placement map differs')
    require(mapping['model.embed_tokens'] == 1
            and mapping['model.norm'] == mapping['lm_head'] == 3,
            'receiver placement boundaries differ')
    require(models['source']['model_type'] == 'llama'
            and models['source']['num_hidden_layers'] == 32
            and models['target']['model_type'] == 'qwen2'
            and models['target']['num_hidden_layers'] == 80,
            'inherited model geometry differs')
    require(models['source_frozen'] and models['target_frozen'],
            'inherited language models were not frozen')
    require(models['target_device_map'] == mapping, 'observed model placement differs')
    placement = read(root / 'smoke/placement.json')
    require(placement['target_layer_devices'] == ['cuda:' + str(index) for index in expected_layers],
            'inherited smoke layer placement differs')
    require(placement['source_input_device'] == 'cuda:0'
            and placement['mapper_devices'] == ['cuda:0'],
            'inherited source/mapper placement differs')
    return lineage


def _require_tokenizer_audit(root, cases):
    """Use the CPU tokenizer audit, never stale development source metadata."""
    path = EVIDENCE / f'{root.name}-development-tokenizer-audit.json'
    require(path.is_file(), 'missing retrieved development tokenizer audit')
    audit = read(path)
    require(audit.get('schema_version') == 'scale72-development-tokenizer-audit/v1'
            and audit.get('campaign') == root.name
            and audit.get('cpu_only') is True
            and audit.get('validation_passed') is True,
            'development tokenizer audit header differs')
    require(audit.get('script_sha256') == sha(TOKEN_AUDIT_SCRIPT),
            'development tokenizer audit script differs')
    require(audit.get('cases_sha256') == sha(root / 'development/paired-cases.json')
            and audit.get('config_sha256') == sha(root / 'config.json')
            and audit.get('case_count') == len(cases) == 256,
            'development tokenizer audit bindings differ')
    config = read(root / 'config.json')
    public = read(EVIDENCE / 'public-model-manifest.json')
    models = audit.get('models')
    require(isinstance(models, dict), 'development tokenizer audit models are missing')
    for name in ('source', 'target'):
        recorded = models.get(name)
        public_files = {entry['file']: entry['sha256'] for entry in public[name]['files']}
        require(isinstance(recorded, dict)
                and recorded.get('path') == config[name]
                and recorded.get('config_sha256') == config['model_config_sha256'][name]
                == public_files.get('config.json')
                and recorded.get('tokenizer_sha256') == public_files.get('tokenizer.json'),
                'development tokenizer audit model binding differs: ' + name)
    audited_cases = audit.get('cases')
    case_by_id = {case['id']: case for case in cases}
    require(isinstance(audited_cases, dict) and set(audited_cases) == set(case_by_id),
            'tokenizer audit case IDs differ from paired cases')
    stale = {
        case_id for case_id, case in case_by_id.items()
        if case['source_tokens'] != audited_cases[case_id].get('source_tokens')
    }
    require(stale and set(audit.get('stale_case_source_metadata_ids', [])) == stale,
            'tokenizer audit stale source metadata record differs')
    for case_id, audited in audited_cases.items():
        case = case_by_id[case_id]
        for field in ('source_tokens', 'target_prefix_tokens', 'suffix_tokens', 'answer_tokens'):
            require(type(audited.get(field)) is int and audited[field] >= 0,
                    'tokenizer audit has invalid ' + field)
        require(case['target_prefix_tokens'] == audited['target_prefix_tokens'],
                'paired case target metadata differs from tokenizer audit')
        require(audited['answer_tokens'] == 1,
                'tokenizer audit answer geometry differs')
        require(all(isinstance(audited.get(field), str) and len(audited[field]) == 64
                    for field in ('source_token_hash', 'target_token_hash',
                                  'wrong_source_token_hash', 'wrong_target_token_hash',
                                  'suffix_token_hash')),
                'tokenizer audit token hashes are invalid')
    return audit, path, stale


def _require_case_and_row_linkage(root, selection, lineage, tokenizer_audit):
    """Validate the exact full development product before evaluating its gates."""
    data = read(root / 'data/hashes.json')
    for name, expected in data.items():
        require(sha(root / 'data' / name) == expected, 'frozen data hash differs: ' + name)
    cases = contract.read(root / 'development/paired-cases.json')
    if (root / 'recovery.json').is_file():
        require(sha(root / 'development/paired-cases.json') == lineage['parent_paired_cases_sha256'],
                'recovery development paired cases differ from parent')
    else:
        parent_cases = EVIDENCE / lineage['parent_campaign'] / 'development/paired-cases.json'
        require(parent_cases.is_file() and sha(root / 'development/paired-cases.json') == sha(parent_cases),
                'iteration development paired cases differ from frozen parent evaluation')
    require(len(cases) == 256, 'development case count differs')
    require({case['bucket'] for case in cases} == set(contract.LENGTHS),
            'development buckets differ')
    validator._require_shared_bases(cases, expected_bases=8,
                                    cases_per_base_per_bucket=8, label='development')
    require(all(sum(case['bucket'] == length for case in cases) == 64
                for length in contract.LENGTHS), 'development per-length count differs')

    validator.contract.CHECKPOINT = selection['checkpoint_sha256']
    rows = contract.jsonl(root / 'development/paired-rows.jsonl')
    indexed = contract.check_rows(rows, cases, stage='development', controls=True)
    require(len(rows) == 3840, 'development raw row count differs from required full product')
    case_by_id = {case['id']: case for case in cases}
    audited_cases = tokenizer_audit['cases']
    require(isinstance(audited_cases, dict) and set(audited_cases) == set(case_by_id),
            'tokenizer audit case IDs differ from paired cases')
    for row in rows:
        audited = audited_cases[row['case']]
        arm = row['arm']
        expected_source = (audited['source_tokens'] if arm in {
            'dense', 'sparse', 'wrong_source', 'source_zero', 'target_zero'
        } else 0)
        require(row['source_tokens'] == expected_source,
                'development source-token geometry differs from tokenizer audit')
        require(row['target_prefix_tokens'] == audited['target_prefix_tokens'],
                'development target-prefix geometry differs from tokenizer audit')
        require(row['suffix_tokens'] == audited['suffix_tokens'],
                'development suffix-token geometry differs from tokenizer audit')
    return cases, rows, indexed


def audit(root):
    config = read(root / 'config.json')
    lineage = _require_runtime_contract(root, config)
    prepared = read(root / 'prepare/DONE.json')
    require(prepared['config_sha256'] == sha(root / 'config.json'),
            'recovery config hash differs from prepare record')
    require(prepared['data_hash_manifest_sha256'] == sha(root / 'data/hashes.json'),
            'recovery data manifest hash differs from prepare record')

    selection = read(root / 'development/selection.json')
    train_done = read(root / 'train/DONE.json')
    validator._require_training_checkpoints(train_done, config)
    validator._require_paired_training_context(root, config)
    validator._require_selection(selection, train_done)
    if (root / 'recovery.json').is_file():
        require(selection['checkpoint_sha256'] == lineage['parent_selected_checkpoint_sha256'],
                'development selection differs from recovery parent selection')
    paired_cases = contract.read(root / 'development/paired-cases.json')
    tokenizer_audit, tokenizer_audit_path, stale_source_metadata = _require_tokenizer_audit(
        root, paired_cases
    )
    selection_artifacts = validator._require_selection_raw_rows(root, selection, train_done)
    cases, rows, indexed = _require_case_and_row_linkage(
        root, selection, lineage, tokenizer_audit
    )
    metrics = validator._metrics(rows, cases, indexed, bootstrap=False)
    summary = read(root / 'development/paired-summary.json')
    validator._require_summary(summary, metrics, rows, cases, indexed, label='development')
    gates = validator._acceptance_gates(
        metrics, rows, cases, indexed,
        development_policy=bool(config.get('development_control_policy')),
    )

    accepted_path = root / 'development/ACCEPTED.json'
    rejected_path = root / 'development/REJECTED.json'
    require(accepted_path.is_file() != rejected_path.is_file(),
            'development requires exactly one acceptance verdict')
    verdict_path = accepted_path if accepted_path.is_file() else rejected_path
    verdict = read(verdict_path)
    scientifically_accepted = all(gates.values())
    require(verdict.get('selection') == selection, 'development verdict selection differs')
    require(verdict.get('paired_gates') == summary['gates'],
            'development verdict runtime gates differ')
    require(verdict.get('acceptance_gates') == gates,
            'development verdict acceptance gates differ')
    require(verdict.get('failed_gates') == sorted(name for name, passed in gates.items() if not passed),
            'development verdict failed gate list differs')
    require(verdict.get('accepted') is scientifically_accepted,
            'development verdict acceptance differs from independently recomputed gates')
    require(verdict.get('final_has_not_run') is True,
            'development verdict was not recorded before final')
    receipt_path, exit_path, _ = _require_supervisor_stage(
        root, lineage, accepted=scientifically_accepted
    )

    return {
        'schema_version': 'independent-scale72-development-validation/v1',
        'protocol_valid': True,
        'scientific_acceptance_passed': scientifically_accepted,
        'driver_accepted': verdict['accepted'],
        'verdict': verdict_path.name,
        'campaign': root.name,
        'checkpoint_sha256': selection['checkpoint_sha256'],
        'raw_rows': len(rows),
        'cases': len(cases),
        'stale_unused_development_source_metadata_cases': len(stale_source_metadata),
        'metrics': metrics,
        'acceptance_gates': gates,
        'artifact_sha256': {
            ('iteration' if (root / 'iteration.json').is_file() else 'recovery'):
                sha(root / ('iteration.json' if (root / 'iteration.json').is_file() else 'recovery.json')),
            'config': sha(root / 'config.json'),
            'prepare_done': sha(root / 'prepare/DONE.json'),
            'paired_cases': sha(root / 'development/paired-cases.json'),
            'paired_rows': sha(root / 'development/paired-rows.jsonl'),
            'paired_summary': sha(root / 'development/paired-summary.json'),
            'selection': sha(root / 'development/selection.json'),
            'tokenizer_audit': sha(tokenizer_audit_path),
            'verdict': sha(verdict_path),
            'supervisor_receipt': sha(receipt_path),
            'development_exit': sha(exit_path),
            'validator': sha(VALIDATOR_PATH),
        },
        'selection_artifact_sha256': selection_artifacts,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('campaign', type=Path)
    parser.add_argument('--output', type=Path,
                        default=HERE / 'remote-evidence/independent-development-validation-v1.json')
    args = parser.parse_args()
    result = audit(args.campaign)
    temporary = args.output.with_suffix(args.output.suffix + '.partial')
    temporary.write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
    temporary.replace(args.output)
    print(json.dumps({key: result[key] for key in (
        'protocol_valid', 'scientific_acceptance_passed', 'driver_accepted', 'raw_rows'
    )}))


if __name__ == '__main__':
    main()
