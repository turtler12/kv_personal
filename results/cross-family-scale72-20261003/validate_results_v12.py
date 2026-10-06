"""Shared independent lineage checks and final validator for adaptive V12."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
EVIDENCE = HERE / 'remote-evidence'
V11_VALIDATOR = HERE / 'validate_results_v11.py'
V11_DEVELOPMENT_VALIDATOR = HERE / 'validate_development_v11.py'
TEMPLATE = HERE / 'adoption-v12-template.json'
WRAPPER_MANIFEST = HERE / 'deployment-manifest-v11.json'
PRODUCTION_MANIFEST = HERE / 'deployment-manifest-v10.json'
STEPS = tuple(range(0, 1025, 128))
FROZEN_FIELDS = ['selected', 'x_mean', 'x_scale', 'y_mean', 'y_scale', 'weight', 'bias']
POLICY = {
    'mode': 'residual-only', 'trainable_parameters': ['down', 'up'],
    'frozen_parameters': ['weight', 'bias'],
    'immutable_buffers_after_ridge': ['selected', 'x_mean', 'x_scale', 'y_mean', 'y_scale'],
}


def _load(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError('cannot import reviewed validator: ' + str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


legacy = _load(V11_VALIDATOR, 'scale72_v11_result_contract')
contract = legacy.contract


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


def _finite(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _require_source_lineage(root: Path, adoption: dict, receipt: dict) -> None:
    wrapper = read(WRAPPER_MANIFEST)
    production = read(PRODUCTION_MANIFEST)
    require(wrapper.get('version') == 'src-v11' and production.get('version') == 'src-v10',
            'wrapper/production source versions differ')
    require(receipt.get('source_version') == adoption.get('source_version') == 'src-v11'
            and receipt.get('production_source_version')
            == adoption.get('production_source_version') == 'src-v10'
            and receipt.get('source_manifest_sha256') == sha(WRAPPER_MANIFEST),
            'supervisor wrapper/production source provenance differs')
    require(adoption.get('source_manifest_sha256') == {'src-v10': sha(PRODUCTION_MANIFEST)},
            'adoption production manifest binding differs')
    config = read(root / 'config.json')
    for name, expected in config['source_code_sha256'].items():
        require(production['files'].get('research/router/research/real_kv_transfer/' + name) == expected,
                'production inference source differs: ' + name)


def _require_adoption_policy(root: Path) -> tuple[dict, dict]:
    adoption_path = root / 'adoption.json'
    proof_path = root / 'adoption-proof.json'
    adoption, proof, template = read(adoption_path), read(proof_path), read(TEMPLATE)
    frozen_runtime = {'frozen_at', 'template_sha256', 'adoption_source_manifest_sha256'}
    require({key: value for key, value in adoption.items() if key not in frozen_runtime} == template,
            'frozen adoption policy differs from the reviewed template')
    require(_finite(adoption.get('frozen_at'))
            and adoption.get('template_sha256') == sha(TEMPLATE)
            and adoption.get('adoption_source_manifest_sha256') == sha(WRAPPER_MANIFEST),
            'adoption freeze/source binding differs')
    required = {
        'campaign': 'campaign-v12', 'parent_campaign': 'campaign-v11',
        'protocol_amended': True, 'no_training_rerun': True,
        'evaluation_outcomes_unseen_at_freeze': True,
        'step512_original_reproduction_requirement': 'failed',
        'new_policy': 'execution-lineage-without-cross-run-bit-identity',
        'scientific_evaluation_gates_unchanged': True,
    }
    require(all(adoption.get(name) == value for name, value in required.items())
            and adoption.get('training_mutation_permitted') is False
            and adoption.get('private_tensor_transfer_permitted') is False
            and adoption.get('checkpoint_steps') == list(STEPS)
            and adoption.get('selection_rule')
            == 'highest development exact-answer accuracy, then lower first-token NLL, then earliest step',
            'adaptive adoption policy differs')
    for name, expected in adoption['inherited_artifacts'].items():
        path = root / name
        require(path.is_file() and sha(path) == expected, 'inherited artifact differs: ' + name)
    parent = EVIDENCE / 'campaign-v11'
    for name, expected in adoption['inherited_artifacts'].items():
        parent_path = parent / name
        if parent_path.is_file():
            require(sha(parent_path) == expected, 'adopted artifact differs from failed V11: ' + name)
    for name, expected in adoption['required_evidence'].items():
        require((EVIDENCE / name).is_file() and sha(EVIDENCE / name) == expected,
                'required failed-parent/diagnostic evidence differs: ' + name)
    for name, expected in adoption['independent_audit_sha256'].items():
        path = EVIDENCE / name
        require(path.is_file() and sha(path) == expected, 'independent diagnostic audit differs: ' + name)

    require(proof.get('schema_version') == 'scale72-adopted-training-proof/v1'
            and proof.get('validation_passed') is True and proof.get('cpu_only') is True
            and proof.get('campaign') == 'campaign-v12'
            and proof.get('adopted_parent') == 'campaign-v11'
            and proof.get('protocol_amended') is True and proof.get('no_training_rerun') is True
            and proof.get('evaluation_outcomes_unseen_at_freeze') is True
            and proof.get('failed_cross_run_step512_exact_requirement_recorded') is True
            and proof.get('numeric_tolerance_substituted_for_exactness') is False
            and proof.get('step0_matches_v10_all_state') is True
            and proof.get('frozen_state_bit_identical_all_v11_checkpoints') is True
            and proof.get('all_floating_state_finite') is True
            and proof.get('residual_changed_after_step0') is True
            and proof.get('checkpoint_payloads_remain_in_place') is True
            and proof.get('models_captures_or_evaluation_loaded') is False
            and proof.get('quality_or_speed_claim') is False,
            'adopted-training proof scope differs')
    require(proof.get('adoption_required_fields') == required
            and proof.get('checkpoint_steps') == list(STEPS),
            'adopted-training proof policy/schedule differs')
    checkpoint_hashes = proof.get('checkpoint_sha256')
    train_done = read(root / 'train/DONE.json')
    expected_checkpoints = {f'step-{step:05d}.pt' for step in STEPS}
    require(isinstance(checkpoint_hashes, dict) and set(checkpoint_hashes) == expected_checkpoints
            and checkpoint_hashes == train_done.get('checkpoint_sha256'),
            'adopted checkpoint hashes differ from inherited training receipt')
    for name, digest in checkpoint_hashes.items():
        require(adoption['inherited_artifacts'].get('train/checkpoints/' + name) == digest,
                'adoption/checkpoint-proof hash differs: ' + name)
    reports = proof.get('checkpoints')
    require(isinstance(reports, list) and [item.get('step') for item in reports] == list(STEPS),
            'adopted checkpoint report schedule differs')
    for item in reports:
        require(item.get('frozen_state_bit_identical') is True
                and item.get('all_floating_state_finite') is True
                and item.get('changed_residual_parameters')
                == ([] if item['step'] == 0 else ['down', 'up']),
                'adopted checkpoint state report differs')
    order = proof.get('training_order', {})
    require(set(order) == {
        'candidate_training_events', 'parent_training_events', 'distinct_training_cases',
        'visits_per_case', 'first_pass_case_order_sha256', 'second_pass_case_order_sha256',
        'full_case_order_sha256', 'first_pass_matches_v10',
        'deterministic_two_pass_order_matches_config_seed', 'all_training_metrics_finite'}
            and order['candidate_training_events'] == 1024
            and order['parent_training_events'] == order['distinct_training_cases'] == 512
            and order['visits_per_case'] == 2
            and order['first_pass_matches_v10'] is True
            and order['deterministic_two_pass_order_matches_config_seed'] is True
            and order['all_training_metrics_finite'] is True
            and all(isinstance(order[name], str) and len(order[name]) == 64 for name in (
                'first_pass_case_order_sha256', 'second_pass_case_order_sha256',
                'full_case_order_sha256')),
            'adopted training-order proof differs')
    first = proof.get('first_update_evidence')
    expected_first = {
        'pre_update_down_up_exact': True, 'forward_loss_ce_mse_exact': True,
        'raw_up_gradient_nonexact': True, 'post_update_up_nonexact': True,
    }
    require(first == {'within_A': expected_first, 'within_B': expected_first},
            'adoption proof does not bind the validated within-arm diagnostic')
    require(proof.get('training_policy_sha256') == {
        stage: sha(root / stage / 'training-policy.json') for stage in ('smoke', 'train')},
        'adopted mapper-policy hash binding differs')
    bindings = proof.get('bindings', {})
    require(bindings.get('script_sha256') == sha(HERE / 'verify_adopted_training_v12.py')
            and bindings.get('helper_sha256') == sha(HERE / 'verify_residual_two_pass_v1.py')
            and bindings.get('adoption_sha256') == sha(adoption_path)
            and bindings.get('v11_config_sha256') == sha(root / 'config.json')
            and bindings.get('v11_train_done_sha256') == sha(root / 'train/DONE.json')
            and bindings.get('v10_config_sha256') == sha(EVIDENCE / 'campaign-v10/config.json')
            and bindings.get('v10_train_done_sha256') == sha(EVIDENCE / 'campaign-v10/train/DONE.json')
            and bindings.get('cpu_reproducibility_audit_sha256')
            == adoption['independent_audit_sha256'][
                'independent-reproducibility-diagnostic-v1-validation.json']
            and bindings.get('first_update_audit_sha256')
            == adoption['independent_audit_sha256'][
                'independent-first-update-diagnostic-v1-validation.json']
            and bindings.get('first_update_aggregate_sha256')
            == adoption['required_evidence']['first-update-diagnostic-v1/aggregate.json']
            and bindings.get('v11_supervisor_sha256')
            == adoption['required_evidence']['campaign-v11-supervisor.json'],
            'adopted-training proof bindings differ')
    return adoption, proof


def require_lineage(root: Path) -> tuple[dict, dict, Path, dict]:
    require(root.name == 'campaign-v12', 'expected campaign-v12')
    adoption, proof = _require_adoption_policy(root)
    parent_supervisor = read(EVIDENCE / 'campaign-v11-supervisor.json')
    require(parent_supervisor.get('status') == 'failed'
            and [item.get('stage') for item in parent_supervisor.get('completed', [])]
            == ['smoke', 'train']
            and parent_supervisor.get('residual_two_pass_validation', {}).get('exit_code') == 1
            and not (EVIDENCE / 'campaign-v11/development').exists()
            and not (EVIDENCE / 'campaign-v11/final').exists(),
            'failed V11 parent status/evaluation boundary differs')
    prepared_path = EVIDENCE / 'prepare-v12-supervisor.json'
    prepared = read(prepared_path)
    require(prepared.get('campaign') == 'campaign-v12' and prepared.get('phase') == 'prepare'
            and prepared.get('status') == 'complete'
            and prepared.get('source_version') == 'src-v11'
            and prepared.get('production_source_version') == 'src-v10'
            and prepared.get('protocol_amended') is True and prepared.get('no_training_rerun') is True
            and prepared.get('adoption_sha256') == sha(root / 'adoption.json')
            and prepared.get('adoption_proof_sha256') == sha(root / 'adoption-proof.json'),
            'V12 adoption preparation receipt differs')
    proof_stage = prepared.get('completed')
    require(isinstance(proof_stage, list) and len(proof_stage) == 1
            and proof_stage[0].get('stage') == 'adoption-proof'
            and proof_stage[0].get('execution') == 'new'
            and proof_stage[0].get('exit_code') == 0,
            'V12 adoption-proof stage differs')
    receipt_path = EVIDENCE / 'campaign-v12-supervisor.json'
    receipt = read(receipt_path)
    require(receipt.get('campaign') == 'campaign-v12' and receipt.get('phase') == 'gpu'
            and receipt.get('protocol_amended') is True and receipt.get('no_training_rerun') is True
            and receipt.get('adoption_sha256') == sha(root / 'adoption.json')
            and receipt.get('adoption_proof_sha256') == sha(root / 'adoption-proof.json'),
            'V12 GPU supervisor adoption binding differs')
    _require_source_lineage(root, adoption, receipt)
    completed = receipt.get('completed')
    require(isinstance(completed, list) and len(completed) >= 3
            and [item.get('stage') for item in completed[:2]] == ['smoke', 'train'],
            'V12 supervisor inherited stage order differs')
    for item in completed[:2]:
        require(item.get('execution') == 'inherited' and item.get('from_campaign') == 'campaign-v11'
                and item.get('exit_code') == 0
                and item.get('done_sha256') == sha(root / item['stage'] / 'DONE.json'),
                'V12 inherited stage provenance differs')
    return adoption, proof, receipt_path, receipt


def require_development_supervisor(root: Path, *, accepted: bool) -> tuple[Path, Path, dict]:
    _, _, receipt_path, receipt = require_lineage(root)
    completed = receipt['completed']
    require(len(completed) >= 3 and completed[2].get('stage') == 'development'
            and completed[2].get('execution') == 'new',
            'V12 development was not newly executed')
    exit_path = EVIDENCE / 'campaign-v12-development-exit.json'
    require(exit_path.is_file() and read(exit_path) == completed[2],
            'V12 development exit/receipt binding differs')
    require(completed[2].get('exit_code') == (0 if accepted else 2),
            'V12 development exit differs from independent verdict')
    if accepted:
        require(receipt.get('status') in {'running', 'complete', 'failed'},
                'accepted V12 supervisor status differs')
    else:
        require(receipt.get('status') == 'development_rejected' and len(completed) == 3
                and not (root / 'final').exists(),
                'rejected V12 proceeded to final')
    return receipt_path, exit_path, receipt


def require_frozen_runtime(root: Path, config: dict) -> None:
    adoption = read(root / 'adoption.json')
    require(config.get('steps') == 1024 and config.get('rank') == 64
            and config.get('lr') == 7.5e-6 and config.get('mapper_training_policy') == POLICY,
            'adopted training configuration differs')
    train_done = read(root / 'train/DONE.json')
    legacy._require_training_checkpoints(train_done, config)
    legacy._require_paired_training_context(root, config)
    models = read(root / 'train/models.json')
    mapping = config['target_device_map']
    expected_layers = [1] * 27 + [2] * 27 + [3] * 26
    require([mapping[f'model.layers.{index}'] for index in range(80)] == expected_layers
            and mapping['model.embed_tokens'] == 1
            and mapping['model.norm'] == mapping['lm_head'] == 3,
            'adopted receiver placement map differs')
    require(models['source']['model_type'] == 'llama' and models['source']['num_hidden_layers'] == 32
            and models['target']['model_type'] == 'qwen2'
            and models['target']['num_hidden_layers'] == 80
            and models['source_frozen'] and models['target_frozen']
            and models['target_device_map'] == mapping,
            'adopted frozen model metadata differs')
    placement = read(root / 'smoke/placement.json')
    require(placement['target_layer_devices'] == ['cuda:' + str(index) for index in expected_layers]
            and placement['source_input_device'] == 'cuda:0'
            and placement['mapper_devices'] == ['cuda:0'],
            'adopted observed model placement differs')
    for name, expected in read(root / 'data/hashes.json').items():
        require(sha(root / 'data' / name) == expected, 'frozen data differs: ' + name)
    require(adoption['evaluation_policy'] == {
        'cold_metadata': True, 'controls': 6, 'development_cases_per_length': 64,
        'final_only_after_all_development_gates': True, 'fresh_source_prefill': True,
        'gates': 'all unchanged production _development_acceptance and run_paired_rows gates',
        'lengths': [1024, 2048, 4096, 8192], 'native_receiver_same_placement': True,
        'primary_repeats': 3, 'same_selected_checkpoint_quality_and_timing': True,
    }, 'V12 evaluation policy differs')


def audit(root: Path) -> dict:
    """Validate a completed V12 final after independently rechecking development."""
    development = _load(HERE / 'validate_development_v12.py', 'scale72_v12_development_contract')
    development_audit = development.audit(root)
    require(development_audit['scientific_acceptance_passed'] is True,
            'V12 development did not pass every unchanged gate')
    _, _, receipt_path, receipt = require_lineage(root)
    completed = receipt['completed']
    require(receipt.get('status') == 'complete' and len(completed) == 4
            and [item.get('stage') for item in completed] == ['smoke', 'train', 'development', 'final']
            and completed[3].get('execution') == 'new' and completed[3].get('exit_code') == 0,
            'V12 final supervisor sequence differs')
    final_exit = EVIDENCE / 'campaign-v12-final-exit.json'
    require(final_exit.is_file() and read(final_exit) == completed[3],
            'V12 final exit/receipt binding differs')
    done = read(root / 'final/DONE.json')
    accepted = read(root / 'development/ACCEPTED.json')
    selection = read(root / 'development/selection.json')
    require(done.get('evaluation_completed') is True and accepted.get('accepted') is True
            and done.get('selection') == selection == accepted.get('selection')
            and done.get('checkpoint_sha256') == selection['checkpoint_sha256'],
            'V12 final/selection/development checkpoint binding differs')
    train_done = read(root / 'train/DONE.json')
    legacy._require_selection(selection, train_done)
    legacy._require_selection_raw_rows(root, selection, train_done)
    owners: dict[str, str] = {}
    excluded = set(read(HERE / 'historical-excluded-identities.json'))
    for split in ('train', 'dev', 'test', 'warmup'):
        for case in read(root / 'data' / (split + '.json')):
            for field in ('prefix', 'wrong_prefix'):
                identity = legacy.identity_hash(case[field])
                require(identity not in excluded and (identity not in owners or owners[identity] == split),
                        'frozen identity exclusion/split differs')
                owners[identity] = split
    cases = read(root / 'data/final.json')
    require(len(cases) == 256 and Counter(case['bucket'] for case in cases)
            == Counter({length: 64 for length in contract.LENGTHS}),
            'V12 final case geometry differs')
    legacy._require_shared_bases(cases, expected_bases=64,
                                 cases_per_base_per_bucket=1, label='final')
    require(all(owners.get(legacy.identity_hash(case[field])) == 'test'
                for case in cases for field in ('prefix', 'wrong_prefix')),
            'V12 final identity is outside the frozen test split')
    contract.CHECKPOINT = selection['checkpoint_sha256']
    rows = contract.jsonl(root / 'final/rows.jsonl')
    indexed = contract.check_rows(rows, cases, stage='fresh_final', controls=True)
    metrics = legacy._metrics(rows, cases, indexed, bootstrap=True)
    summary = read(root / 'final/summary.json')
    legacy._require_summary(summary, metrics, rows, cases, indexed, label='final')
    gates = legacy._acceptance_gates(metrics, rows, cases, indexed, development_policy=False)
    for name, path in {
        'rows': root / 'final/rows.jsonl', 'summary': root / 'final/summary.json',
        'cases': root / 'data/final.json',
    }.items():
        require(done['artifact_sha256'][name] == sha(path), 'V12 final artifact hash differs: ' + name)
    quality = all(gates.values())
    require(done.get('runtime_gates') == summary['gates']
            and done.get('quality_gates') == gates
            and done.get('failed_quality_gates')
            == sorted(name for name, passed in gates.items() if not passed)
            and done.get('quality_passed') is quality
            and done.get('quality_failed') is (not quality),
            'V12 final reported gates differ from raw rows')
    return {
        'schema_version': 'independent-scale72-adaptive-final-validation/v1',
        'validation_passed': True, 'protocol_amended': True,
        'no_training_rerun': True, 'causal_second_pass_claim': False,
        'quality_acceptance_passed': quality,
        'speed_acceptance_passed': gates['sparse_8k_paired_savings_positive'],
        'success': quality, 'checkpoint_sha256': selection['checkpoint_sha256'],
        'raw_rows': len(rows), 'metrics': metrics, 'quality_gates': gates,
        'raw_rows_sha256': sha(root / 'final/rows.jsonl'),
        'development_validator_sha256': sha(HERE / 'validate_development_v12.py'),
        'development_evidence_sha256': development_audit['artifact_sha256'],
        'reviewed_row_contract_sha256': sha(legacy.CONTRACT_PATH),
        'supervisor_receipt_sha256': sha(receipt_path),
        'final_exit_sha256': sha(final_exit),
        'scope': 'synthetic recall; 2K-8K extrapolate beyond 1K training; adaptive evaluation only',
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


if __name__ == '__main__':
    main()
