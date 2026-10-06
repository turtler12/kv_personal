"""Independently validate adaptive V13 development without weakening any gate."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
from typing import Any, cast

HERE = Path(__file__).resolve().parent
EVIDENCE = HERE / 'remote-evidence'
COMMON_PATH = HERE / 'validate_results_v13.py'
LEGACY_DEVELOPMENT_PATH = HERE / 'validate_development_v11.py'
POST_AUDIT_SCRIPTS = {
    'audit_development_tokens_v1.py': HERE / 'audit_development_tokens_v1.py',
    'run_completed_v13_audits.py': HERE / 'run_completed_v13_audits.py',
    'run_completed_v13_decode_audit.py': HERE / 'run_completed_v13_decode_audit.py',
}
EOS_CAVEAT = (
    'The producer omits the terminal EOS ID from generated_ids. This audit verifies the '
    'recorded termination flag and exact forward/cache trace geometry; it cannot recover '
    'the omitted terminal ID from stored rows.'
)


def _load(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError('cannot import reviewed validator: ' + str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


common = _load(COMMON_PATH, 'scale72_v13_common_contract')
legacy_dev = _load(LEGACY_DEVELOPMENT_PATH, 'scale72_v11_development_contract')
legacy = common.legacy
contract = common.contract


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def read(path: Path) -> Any:
    return json.loads(path.read_text())


def require(condition: bool, message: str) -> None:
    contract.require(condition, message)


def _require_case_and_rows(root: Path, selection: dict, tokenizer_audit: dict) -> tuple:
    cases = contract.read(root / 'development/paired-cases.json')
    require(len(cases) == 256 and {case['bucket'] for case in cases} == set(contract.LENGTHS)
            and all(sum(case['bucket'] == length for case in cases) == 64
                    for length in contract.LENGTHS),
            'V13 development case cardinality differs')
    legacy._require_shared_bases(cases, expected_bases=8,
                                 cases_per_base_per_bucket=8, label='development')
    excluded = set(read(HERE / 'historical-excluded-identities.json'))
    owners: dict[str, str] = {}
    for split in ('train', 'dev', 'test', 'warmup'):
        for case in read(root / 'data' / (split + '.json')):
            for field in ('prefix', 'wrong_prefix'):
                identity = legacy.identity_hash(case[field])
                require(identity not in excluded
                        and (identity not in owners or owners[identity] == split),
                        'frozen identity exclusion/split differs')
                owners[identity] = split
    require(all(owners.get(legacy.identity_hash(case[field])) == 'dev'
                for case in cases for field in ('prefix', 'wrong_prefix')),
            'V13 development identity is outside the frozen dev split')
    contract.CHECKPOINT = selection['checkpoint_sha256']
    rows = contract.jsonl(root / 'development/paired-rows.jsonl')
    indexed = contract.check_rows(rows, cases, stage='development', controls=True)
    require(len(rows) == 3840, 'V13 development raw-row count differs')
    case_by_id = {case['id']: case for case in cases}
    audited = tokenizer_audit.get('cases')
    require(isinstance(audited, dict) and set(audited) == set(case_by_id),
            'V13 tokenizer audit case IDs differ')
    audited = cast(dict[str, dict], audited)
    for row in rows:
        token = audited[row['case']]
        expected_source = token['source_tokens'] if row['arm'] in {
            'dense', 'sparse', 'wrong_source', 'source_zero', 'target_zero'} else 0
        require(row['source_tokens'] == expected_source
                and row['target_prefix_tokens'] == token['target_prefix_tokens']
                and row['suffix_tokens'] == token['suffix_tokens'],
                'V13 raw-row token geometry differs from CPU tokenizer audit')
    return cases, rows, indexed


def _require_completed_cpu_audits(
    root: Path, selection: dict, train_done: dict, verdict_path: Path
) -> dict[str, str]:
    paths = {
        'deployment': EVIDENCE / 'completed-v13-audit-deployment.json',
        'tokenizer': EVIDENCE / 'campaign-v13-development-tokenizer-audit.json',
        'checkpoints': EVIDENCE / 'campaign-v13-checkpoint-hash-validation-v1.json',
        'receipt': EVIDENCE / 'campaign-v13-completed-cpu-audits.json',
        'decode': EVIDENCE / 'campaign-v13-generated-token-decode-audit-v1.json',
    }
    require(all(path.is_file() for path in paths.values()),
            'completed V13 CPU audit artifact is missing')
    deployment = read(paths['deployment'])
    expected_scripts = {name: sha(path) for name, path in POST_AUDIT_SCRIPTS.items()}
    require(deployment.get('manifest') == {
                'version': 'completed-v13-audit-src-v1', 'files': expected_scripts}
            and deployment.get('source')
            == str(common.REMOTE_ROOT / 'completed-v13-audit-src-v1'),
            'completed V13 CPU audit deployment differs')

    tokenizer = read(paths['tokenizer'])
    paired_cases = root / 'development/paired-cases.json'
    require(tokenizer.get('schema_version') == 'scale72-development-tokenizer-audit/v1'
            and tokenizer.get('campaign') == 'campaign-v13'
            and tokenizer.get('validation_passed') is True and tokenizer.get('cpu_only') is True
            and tokenizer.get('case_count') == 256
            and tokenizer.get('cases_sha256') == sha(paired_cases)
            and tokenizer.get('config_sha256') == sha(root / 'config.json')
            and tokenizer.get('script_sha256') == expected_scripts['audit_development_tokens_v1.py'],
            'post-timing development tokenizer audit differs')

    checkpoint_audit = read(paths['checkpoints'])
    expected_checkpoint_hashes = train_done['checkpoint_sha256']
    checkpoint_rows = checkpoint_audit.get('checkpoints')
    require(checkpoint_audit.get('campaign') == 'campaign-v13'
            and checkpoint_audit.get('validation_passed') is True
            and checkpoint_audit.get('checkpoint_payloads_rehashed_on_original_host') is True
            and checkpoint_audit.get('checkpoint_payloads_transferred') is False
            and checkpoint_audit.get('train_done_sha256') == sha(root / 'train/DONE.json')
            and isinstance(checkpoint_rows, list) and len(checkpoint_rows) == 9
            and {row.get('file'): row.get('sha256') for row in checkpoint_rows}
            == expected_checkpoint_hashes
            and all(type(row.get('bytes')) is int and row['bytes'] > 0 for row in checkpoint_rows)
            and checkpoint_audit.get('adoption_sha256') == sha(root / 'adoption.json')
            and checkpoint_audit.get('adoption_proof_sha256') == sha(root / 'adoption-proof.json')
            and checkpoint_audit.get('selection_sha256')
            == sha(root / 'development/selection.json')
            and checkpoint_audit.get('selected_checkpoint_sha256')
            == selection['checkpoint_sha256'],
            'original-host checkpoint hash audit differs')

    receipt = read(paths['receipt'])
    require(receipt.get('campaign') == 'campaign-v13'
            and receipt.get('validation_passed') is True and receipt.get('cpu_only') is True
            and receipt.get('supervisor_status_at_start') in {'development_rejected', 'complete'}
            and receipt.get('token_audit_exit_code') == 0
            and receipt.get('token_audit_sha256') == sha(paths['tokenizer'])
            and receipt.get('checkpoint_hash_audit_sha256') == sha(paths['checkpoints'])
            and receipt.get('supervisor_sha256')
            == sha(EVIDENCE / 'campaign-v13-supervisor.json')
            and receipt.get('adoption_sha256') == sha(root / 'adoption.json')
            and receipt.get('adoption_proof_sha256') == sha(root / 'adoption-proof.json')
            and receipt.get('selection_sha256') == sha(root / 'development/selection.json')
            and receipt.get('selected_checkpoint_sha256') == selection['checkpoint_sha256']
            and receipt.get('development_tokenizer_audit_performed') is True
            and receipt.get('final_tokenization_covered_by_preparation_audit') is True
            and receipt.get('script_sha256') == expected_scripts['run_completed_v13_audits.py']
            and receipt.get('token_script_sha256')
            == expected_scripts['audit_development_tokens_v1.py']
            and receipt.get('frozen_dataset_contents_transferred') is False
            and receipt.get('tensor_payloads_transferred') is False,
            'completed V13 CPU audit receipt differs')

    decode = read(paths['decode'])
    selection_products = decode.get('selection_products', {})
    expected_selection_products = {
        name: sha(root / 'development' / name)
        for step in common.STEPS
        for name in (f'selection-step-{step:05d}.jsonl',
                     f'selection-step-{step:05d}.summary.json')
    }
    development_decode = decode.get('stages', {}).get('development', {})
    public_manifest = EVIDENCE / 'public-model-manifest.json'
    staging_done = EVIDENCE / 'staging-DONE.json'
    target_public = read(public_manifest)['target']
    target_files = {item['file']: item['sha256'] for item in target_public['files']}
    tokenizer_files = decode.get('tokenizer', {}).get('target_files_sha256', {})
    required_tokenizer_files = {
        'config.json', 'tokenizer.json', 'tokenizer_config.json', 'generation_config.json'}
    require(decode.get('schema_version') == 'scale72-v13-generated-token-decode-audit/v1'
            and decode.get('campaign') == 'campaign-v13'
            and decode.get('supervisor_status') in {'development_rejected', 'complete'}
            and decode.get('validation_passed') is True and decode.get('cpu_only') is True
            and decode.get('checkpoint_sha256') == selection['checkpoint_sha256']
            and decode.get('target_tokenizer_loaded_local_files_only') is True
            and decode.get('generated_ids_or_tensor_payloads_transferred') is False
            and decode.get('eos_caveat') == EOS_CAVEAT
            and decode.get('script_sha256') == expected_scripts['run_completed_v13_decode_audit.py']
            and decode.get('tokenizer', {}).get('public_model_manifest_sha256')
            == sha(public_manifest)
            and decode.get('tokenizer', {}).get('staging_done_sha256') == sha(staging_done)
            and required_tokenizer_files <= set(tokenizer_files)
            and all(target_files.get(name) == digest for name, digest in tokenizer_files.items())
            and selection_products.get('checkpoints') == 9
            and selection_products.get('rows_per_checkpoint') == 512
            and selection_products.get('total_rows') == 4608
            and selection_products.get('artifact_sha256') == expected_selection_products
            and selection_products.get('all_answers_redecoded_exactly') is True
            and selection_products.get('all_correctness_recomputed') is True
            and selection_products.get('no_terminal_eos_ids_retained') is True
            and selection_products.get('termination_trace_geometry_valid') is True
            and development_decode.get('rows') == 3840
            and development_decode.get('cases') == 256
            and development_decode.get('rows_per_case') == 15
            and development_decode.get('rows_sha256')
            == sha(root / 'development/paired-rows.jsonl')
            and development_decode.get('cases_sha256') == sha(paired_cases)
            and development_decode.get('all_answers_redecoded_exactly') is True
            and development_decode.get('all_correctness_recomputed') is True
            and development_decode.get('no_terminal_eos_ids_retained') is True
            and development_decode.get('termination_trace_geometry_valid') is True,
            'generated-token decode audit differs')
    decode_artifacts = decode.get('artifact_sha256', {})
    expected_decode_artifacts = {
        'config': sha(root / 'config.json'),
        'train_done': sha(root / 'train/DONE.json'),
        'adoption': sha(root / 'adoption.json'),
        'adoption_proof': sha(root / 'adoption-proof.json'),
        'selection': sha(root / 'development/selection.json'),
        'development_verdict': sha(verdict_path),
        'selected_checkpoint': selection['checkpoint_sha256'],
        'development_rows': sha(root / 'development/paired-rows.jsonl'),
        'development_cases': sha(paired_cases),
        'supervisor': sha(EVIDENCE / 'campaign-v13-supervisor.json'),
        'development_exit': sha(EVIDENCE / 'campaign-v13-development-exit.json'),
    }
    require(all(decode_artifacts.get(name) == digest
                for name, digest in expected_decode_artifacts.items()),
            'decode audit artifact binding differs')
    return {name: sha(path) for name, path in paths.items()}


def audit(root: Path) -> dict:
    adoption, proof, _, _ = common.require_lineage(root)
    config = read(root / 'config.json')
    common.require_frozen_runtime(root, config)
    prepared = read(root / 'prepare/DONE.json')
    require(prepared.get('config_sha256') == sha(root / 'config.json')
            and prepared.get('data_hash_manifest_sha256') == sha(root / 'data/hashes.json'),
            'inherited preparation/config/data binding differs')
    selection = read(root / 'development/selection.json')
    train_done = read(root / 'train/DONE.json')
    legacy._require_selection(selection, train_done)
    selection_artifacts = legacy._require_selection_raw_rows(root, selection, train_done)
    require(selection.get('step') in common.STEPS
            and selection.get('checkpoint_sha256')
            == adoption['inherited_artifacts'].get(
                'train/checkpoints/' + Path(selection['checkpoint']).name)
            and selection.get('checkpoint') == str(
                common.REMOTE_ROOT / 'campaign-v13/train/checkpoints'
                / f"step-{selection['step']:05d}.pt")
            and all(candidate.get('checkpoint') == str(
                common.REMOTE_ROOT / 'campaign-v13/train/checkpoints'
                / f"step-{candidate['step']:05d}.pt")
                    for candidate in selection['candidates']),
            'V13 selection is not one of the adopted V11 checkpoints')
    paired_cases = contract.read(root / 'development/paired-cases.json')
    tokenizer_audit, tokenizer_path, stale = legacy_dev._require_tokenizer_audit(
        root, paired_cases)
    cases, rows, indexed = _require_case_and_rows(root, selection, tokenizer_audit)
    metrics = legacy._metrics(rows, cases, indexed, bootstrap=False)
    summary = read(root / 'development/paired-summary.json')
    legacy._require_summary(summary, metrics, rows, cases, indexed, label='development')
    gates = legacy._acceptance_gates(
        metrics, rows, cases, indexed,
        development_policy=bool(config.get('development_control_policy')),
    )
    accepted_path = root / 'development/ACCEPTED.json'
    rejected_path = root / 'development/REJECTED.json'
    require(accepted_path.is_file() != rejected_path.is_file(),
            'V13 development requires exactly one verdict')
    verdict_path = accepted_path if accepted_path.is_file() else rejected_path
    verdict = read(verdict_path)
    scientifically_accepted = all(gates.values())
    require(verdict.get('selection') == selection
            and verdict.get('paired_gates') == summary['gates']
            and verdict.get('acceptance_gates') == gates
            and verdict.get('failed_gates')
            == sorted(name for name, passed in gates.items() if not passed)
            and verdict.get('accepted') is scientifically_accepted
            and verdict.get('final_has_not_run') is True,
            'V13 development verdict differs from independently recomputed gates')
    receipt_path, exit_path, _ = common.require_development_supervisor(
        root, accepted=scientifically_accepted)
    completed_audits = _require_completed_cpu_audits(root, selection, train_done, verdict_path)
    return {
        'schema_version': 'independent-scale72-adaptive-development-validation/v1',
        'protocol_valid': True, 'protocol_amended': True, 'no_training_rerun': True,
        'causal_second_pass_claim': False,
        'private_checkpoint_payloads_accessed': False,
        'scientific_acceptance_passed': scientifically_accepted,
        'driver_accepted': verdict['accepted'], 'verdict': verdict_path.name,
        'campaign': 'campaign-v13', 'checkpoint_sha256': selection['checkpoint_sha256'],
        'raw_rows': len(rows), 'cases': len(cases),
        'stale_unused_development_source_metadata_cases': len(stale),
        'metrics': metrics, 'acceptance_gates': gates,
        'artifact_sha256': {
            'adoption': sha(root / 'adoption.json'),
            'adoption_proof': sha(root / 'adoption-proof.json'),
            'adoption_preparation_done': sha(root / 'adoption-preparation-DONE.json'),
            'config': sha(root / 'config.json'), 'prepare_done': sha(root / 'prepare/DONE.json'),
            'paired_cases': sha(root / 'development/paired-cases.json'),
            'paired_rows': sha(root / 'development/paired-rows.jsonl'),
            'paired_summary': sha(root / 'development/paired-summary.json'),
            'selection': sha(root / 'development/selection.json'),
            'tokenizer_audit': sha(tokenizer_path), 'verdict': sha(verdict_path),
            'supervisor_receipt': sha(receipt_path), 'development_exit': sha(exit_path),
            'lineage_validator': sha(COMMON_PATH),
            'validator': sha(Path(__file__)),
            'completed_cpu_audit_deployment': completed_audits['deployment'],
            'completed_cpu_audit_receipt': completed_audits['receipt'],
            'post_timing_tokenizer_audit': completed_audits['tokenizer'],
            'checkpoint_hash_audit': completed_audits['checkpoints'],
            'generated_token_decode_audit': completed_audits['decode'],
        },
        'selection_artifact_sha256': selection_artifacts,
        'adopted_checkpoint_proof_sha256': sha(root / 'adoption-proof.json'),
        'superseded_v12_preparation_sha256': adoption['required_evidence'][
            'campaign-v12/adoption-preparation-DONE.json'],
        'adopted_checkpoint_count': len(proof['checkpoint_sha256']),
        'scope': 'synthetic recall; 2K-8K extrapolate beyond 1K training; adaptive evaluation only',
        'terminal_eos_id_observation_limitation': EOS_CAVEAT,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('campaign', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.campaign.resolve())
    with args.output.open('x') as stream:
        json.dump(result, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')
    print(json.dumps({name: result[name] for name in (
        'protocol_valid', 'scientific_acceptance_passed', 'driver_accepted', 'raw_rows')}))


if __name__ == '__main__':
    main()
