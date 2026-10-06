"""Independently audit 72B raw rows using the previously reviewed row contracts."""
import argparse
from collections import Counter
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import random

HERE = Path(__file__).resolve().parent
EVIDENCE = HERE / 'remote-evidence'
RESIDUAL_ONLY_POLICY = {
    'mode': 'residual-only', 'trainable_parameters': ['down', 'up'],
    'frozen_parameters': ['weight', 'bias'],
    'immutable_buffers_after_ridge': ['selected', 'x_mean', 'x_scale', 'y_mean', 'y_scale'],
}
RESIDUAL_FROZEN_FIELDS = ['selected', 'x_mean', 'x_scale', 'y_mean', 'y_scale', 'weight', 'bias']
RESIDUAL_STEPS = (0, 128, 256, 384, 512)
TWO_PASS_STEPS = tuple(range(0, 1025, 128))
TWO_PASS_SCHEMA = 'scale72-residual-two-pass/v1'
RESIDUAL_PARAMETER_COUNTS = {
    'weight': 80 * 4096 * 2048, 'bias': 80 * 2048,
    'down': 80 * 4096 * 64, 'up': 80 * 64 * 2048,
}
CONTRACT_PATH = HERE.parent / 'cross-family-sparse-scale32-20261002/validate_final.py'
spec = importlib.util.spec_from_file_location('reviewed_raw_row_contract', CONTRACT_PATH)
assert spec and spec.loader
contract = importlib.util.module_from_spec(spec)
spec.loader.exec_module(contract)


def identity_hash(prefix):
    return hashlib.sha256(json.dumps(contract.identity(prefix)).encode()).hexdigest()


def _require_equal_number(observed, expected, message):
    contract.require(
        isinstance(observed, (int, float)) and not isinstance(observed, bool)
        and math.isclose(observed, expected, abs_tol=1e-12, rel_tol=1e-12),
        message,
    )


def _require_remote_provenance(root, config, models, recovery=None, iteration=None):
    """Bind the retrieved result to the immutable source and staged public models."""
    read, sha, require = contract.read, contract.sha, contract.require
    source_version = (_iteration_source_version(iteration) if iteration is not None
                      else ('src-v2' if recovery is not None else 'src-v1'))
    deployment_path = HERE / f'deployment-manifest-{source_version.removeprefix("src-")}.json'
    deployment = read(deployment_path)
    receipt_path = EVIDENCE / f'{root.name}-supervisor.json'
    require(receipt_path.is_file(), 'missing retrieved supervisor completion receipt')
    receipt = read(receipt_path)
    require(receipt.get('status') == 'complete', 'supervisor did not complete')
    require(receipt.get('campaign') == root.name, 'receipt campaign differs from result directory')
    require(receipt.get('source_version') == source_version == deployment['version'],
            'receipt source version differs')
    require(receipt.get('source_manifest_sha256') == sha(deployment_path),
            'executed source manifest differs from reviewed deployment')
    completed = receipt.get('completed')
    require(isinstance(completed, list) and [item.get('stage') for item in completed]
            == ['smoke', 'train', 'development', 'final'], 'supervisor stage sequence differs')
    require(all(item.get('exit_code') == 0 for item in completed),
            'supervisor recorded a failed stage')
    if recovery is None and iteration is None:
        require(all('execution' not in item for item in completed),
                'non-recovery receipt contains inherited stage metadata')
    elif recovery is not None:
        for item in completed[:2]:
            require(item.get('execution') == 'inherited'
                    and item.get('from_campaign') == recovery['parent_campaign'],
                    'recovery inherited stage provenance differs')
            require(item.get('done_sha256') == sha(root / item['stage'] / 'DONE.json'),
                    'recovery inherited stage DONE hash differs')
        require(all(item.get('execution') == 'new' for item in completed[2:]),
                'recovery evaluation stages were not recorded as new')
    else:
        require(receipt.get('iteration_sha256') == sha(root / 'iteration.json'),
                'iteration receipt does not bind iteration metadata')
        require(all(item.get('execution') == 'new' for item in completed),
                'iteration receipt contains an inherited stage')
    for name, expected in config['source_code_sha256'].items():
        require(deployment['files'].get('research/router/research/real_kv_transfer/' + name) == expected,
                'campaign source differs from reviewed deployment: ' + name)

    public = read(EVIDENCE / 'public-model-manifest.json')
    staging = read(EVIDENCE / 'staging-DONE.json')
    require(staging.get('models') == public, 'staging receipt differs from public model manifest')
    for name in ('source', 'target'):
        model = public.get(name)
        require(isinstance(model, dict), 'public model manifest lacks ' + name)
        revision = model.get('revision')
        require(isinstance(revision, str) and config[name].endswith('/' + revision),
                'campaign model path differs from staged revision: ' + name)
        files = {entry.get('file'): entry.get('sha256') for entry in model.get('files', [])}
        require(files.get('config.json') == config['model_config_sha256'][name],
                'campaign model config differs from staged manifest: ' + name)
    require(models['source']['model_type'] == 'llama' and models['source']['num_hidden_layers'] == 32,
            'wrong source model')
    require(models['target']['model_type'] == 'qwen2' and models['target']['num_hidden_layers'] == 80,
            'wrong target model')
    return receipt_path, receipt


def _require_shared_bases(cases, *, expected_bases, cases_per_base_per_bucket, label):
    """Require each factual identity pair to recur at every reported context length."""
    require = contract.require
    require(len({case['base_id'] for case in cases}) == expected_bases,
            label + ' base fact-set cardinality differs')
    for base_id in {case['base_id'] for case in cases}:
        group = [case for case in cases if case['base_id'] == base_id]
        require(len(group) == len(contract.LENGTHS) * cases_per_base_per_bucket,
                label + ' base fact set has wrong length count')
        require({case['bucket'] for case in group} == set(contract.LENGTHS),
                label + ' base fact set lacks a length bucket')
        require(Counter(case['bucket'] for case in group)
                == Counter({length: cases_per_base_per_bucket for length in contract.LENGTHS}),
                label + ' base fact set has unequal bucket counts')
        require(len({identity_hash(case['prefix']) for case in group}) == 1,
                label + ' original fact varies by length')
        require(len({identity_hash(case['wrong_prefix']) for case in group}) == 1,
                label + ' counterfactual fact varies by length')


def _metrics(rows, cases, indexed, *, bootstrap):
    """Recompute the reusable raw-row metrics and each per-length control set."""
    metrics = contract.summary(rows, cases, indexed, controls=True, bootstrap=bootstrap)
    metrics['per_bucket'] = {}
    for length in contract.LENGTHS:
        subset = [case for case in cases if case['bucket'] == length]
        selected_rows = [row for row in rows if row['bucket'] == length]
        bucket = contract.summary(selected_rows, subset, indexed, controls=True, bootstrap=bootstrap)
        bucket['quality_gates'] = contract.quality_gates(
            selected_rows, subset, indexed, bucket['arms']
        )
        bucket['quality_gates']['sparse_accuracy_at_least_95pct'] = (
            bucket['arms']['sparse']['accuracy'] >= .95
        )
        metrics['per_bucket'][str(length)] = bucket
    return metrics


def _acceptance_gates(metrics, rows, cases, indexed, *, development_policy):
    """Exactly reproduce the frozen driver acceptance gates from independently checked rows."""
    require = contract.require
    gates = {
        'dense_sparse_generated_token_eos_exact': all(
            metrics['per_bucket'][str(length)]['quality_gates']
            ['sparse_dense_exact_generated_tokens_and_eos']
            for length in contract.LENGTHS
        ),
        'all_timing_logits_finite': all(bool(row['finite_logits']) for row in rows
                                        if row['arm'] in ('native', 'dense', 'sparse')),
        'sparse_8k_paired_savings_positive': (
            metrics['per_bucket']['8192']['paired']['sparse_vs_native']
            ['median_percent_saved'] > 0.0
        ),
    }
    geometry_fields = (
        'source_tokens', 'target_prefix_tokens', 'suffix_tokens',
        'prefix_cache_tokens', 'target_input_tokens',
    )
    control_arms = {
        'split_native', 'wrong_source', 'wrong_native', 'source_zero',
        'target_zero', 'no_context',
    }
    for length in contract.LENGTHS:
        bucket = metrics['per_bucket'][str(length)]
        arms = bucket['arms']
        prefix = f'length_{length}'
        subset = [case for case in cases if case['bucket'] == length]
        gates[f'{prefix}_at_least_64_development_questions'] = (
            int(arms['sparse']['unique_case_count']) >= 64
        )
        gates[f'{prefix}_native_accuracy_at_least_95pct'] = arms['native']['accuracy'] >= .95
        gates[f'{prefix}_sparse_accuracy_at_least_95pct'] = arms['sparse']['accuracy'] >= .95
        gates[f'{prefix}_native_sparse_gap_at_most_5pp'] = (
            arms['native']['accuracy'] - arms['sparse']['accuracy'] <= .05 + 1e-12
        )
        gates[f'{prefix}_wrong_source_counterfactual_at_least_90pct'] = (
            arms['wrong_source']['counterfactual_accuracy'] >= .90
        )
        gates[f'{prefix}_wrong_native_counterfactual_at_least_95pct'] = (
            arms['wrong_native']['counterfactual_accuracy'] >= .95
        )
        for arm in ('source_zero', 'target_zero', 'no_context'):
            gates[f'{prefix}_{arm}_accuracy_at_most_40pct'] = arms[arm]['accuracy'] <= .40
        case_ids = {case['id'] for case in subset}
        bucket_rows = [
            row for row in rows if row['bucket'] == length and row['repeat'] == 0
        ]

        def answer_changed(row):
            return contract.normalized(row['gold']) != contract.normalized(row['counterfactual_gold'])

        changed_ids = {
            case_id for case_id in case_ids
            if answer_changed(indexed[(case_id, 0, 'sparse')])
        }
        unchanged_ids = case_ids - changed_ids
        if development_policy:
            for row in rows:
                require(row.get('counterfactual_answer_changed') is answer_changed(row),
                        'development counterfactual label differs from its gold fields')
                require(row.get('unchanged_counterfactual_allowed')
                        is (row['arm'] in control_arms),
                        'development unchanged-answer opt-in is not control-only')
        else:
            for row in rows:
                require(row.get('counterfactual_answer_changed') is answer_changed(row),
                        'final counterfactual label differs from its gold fields')
                require(row.get('unchanged_counterfactual_allowed') is False,
                        'final evaluation permits unchanged counterfactual answers')
            require(not unchanged_ids, 'final contains unchanged counterfactual answers')
        gates[f'{prefix}_counterfactual_labels_consistent'] = all(
            row.get('counterfactual_answer_changed') is answer_changed(row)
            for row in bucket_rows
        )
        gates[f'{prefix}_changed_counterfactual_count_valid'] = (
            len(changed_ids) == (16 if unchanged_ids else 64)
        )
        gates[f'{prefix}_unchanged_counterfactual_count_valid'] = (
            len(unchanged_ids) in (0, 48)
        )
        for group, ids in (('changed', changed_ids), ('unchanged', unchanged_ids)):
            for arm, threshold in (('wrong_source', .90), ('wrong_native', .95)):
                rate = (
                    sum(bool(indexed[(case_id, 0, arm)]['counterfactual_correct'])
                        for case_id in ids) / len(ids) if ids else None
                )
                gates[f'{prefix}_{group}_{arm}_accuracy_at_least_{int(threshold * 100)}pct'] = (
                    rate >= threshold if rate is not None else group == 'unchanged'
                )
        gates[f'{prefix}_native_split_exact'] = all(
            contract.behavior(indexed[(case_id, 0, 'native')])
            == contract.behavior(indexed[(case_id, 0, 'split_native')])
            for case_id in case_ids
        )
        gates[f'{prefix}_counterfactual_geometry_equal'] = all(
            indexed[(case_id, 0, 'sparse')][field]
            == indexed[(case_id, 0, 'wrong_source')][field]
            for case_id in case_ids for field in geometry_fields
        )
        gates[f'{prefix}_all_control_logits_finite'] = all(
            bool(row['finite_logits'])
            for row in bucket_rows if row['arm'] in control_arms
        )
    return gates


def _require_summary(report, metrics, rows, cases, indexed, *, label):
    """Check driver-produced summaries in addition to recalculating their raw metrics."""
    require = contract.require
    contract.reconcile(report, metrics)
    require(report.get('selection') is None, label + ' summary selection is not null')
    require(report.get('case_count') == len(cases) and report.get('repeats') == 3,
            label + ' summary cardinality differs')
    expected_gates = {
        'dense_sparse_generated_token_eos_exact': all(
            contract.behavior(indexed[(case['id'], repeat, 'dense')])
            == contract.behavior(indexed[(case['id'], repeat, 'sparse')])
            for case in cases for repeat in range(3)
        ),
        'all_timing_logits_finite': all(
            bool(row['finite_logits'])
            for row in rows if row['arm'] in ('native', 'dense', 'sparse')
        ),
    }
    require(report.get('gates') == expected_gates, label + ' summary runtime gates differ')


def _require_selection(selection, train_done):
    """Verify the declared accuracy/NLL/earliest checkpoint selection rule."""
    require = contract.require
    candidates = selection.get('candidates')
    require(selection.get('rule')
            == 'highest development exact-answer accuracy, then lower first-token NLL, then earliest step',
            'selection rule differs from the frozen protocol')
    require(isinstance(candidates, list) and candidates, 'selection candidates missing')
    valid = []
    seen = set()
    for candidate in candidates:
        require(isinstance(candidate, dict), 'selection candidate is not an object')
        checkpoint = candidate.get('checkpoint_sha256')
        require(isinstance(checkpoint, str) and checkpoint not in seen,
                'selection candidate checkpoint is invalid or duplicated')
        seen.add(checkpoint)
        require(checkpoint in train_done['checkpoint_sha256'].values(),
                'selection candidate is not a completed training checkpoint')
        require(type(candidate.get('step')) is int, 'selection candidate step is invalid')
        for field in ('accuracy', 'mean_gold_first_token_nll'):
            require(isinstance(candidate.get(field), (int, float))
                    and not isinstance(candidate[field], bool)
                    and math.isfinite(candidate[field]),
                    'selection candidate has invalid ' + field)
        errors = candidate.get('validation_errors')
        require(isinstance(errors, list), 'selection candidate validation errors are invalid')
        if not errors:
            valid.append(candidate)
    require(valid, 'selection has no valid candidate')
    expected = max(valid, key=lambda item: (
        float(item['accuracy']), -float(item['mean_gold_first_token_nll']), -int(item['step'])
    ))
    require(selection.get('checkpoint_sha256') == expected['checkpoint_sha256'],
            'selected checkpoint does not maximize accuracy/NLL/earliest rule')
    require(selection.get('checkpoint') == expected['checkpoint'],
            'selected checkpoint path differs from its winning candidate')
    require(selection.get('step') == expected['step'], 'selected checkpoint step differs')
    _require_equal_number(selection.get('accuracy'), expected['accuracy'], 'selected accuracy differs')
    _require_equal_number(selection.get('mean_gold_first_token_nll'),
                          expected['mean_gold_first_token_nll'], 'selected NLL differs')


def _checkpoint_steps(config):
    steps = config.get('steps')
    contract.require(type(steps) is int and steps in (512, 1024),
                     'training update budget differs')
    if steps == 1024:
        contract.require(config.get('mapper_training_policy') == RESIDUAL_ONLY_POLICY,
                         'two-pass training must retain residual-only policy')
    return tuple(range(0, steps + 1, 128))


def _require_training_checkpoints(train_done, config):
    """Bind training to the declared 128-update checkpoint cadence."""
    require = contract.require
    expected = {f'step-{step:05d}.pt' for step in _checkpoint_steps(config)}
    checkpoints = train_done.get('checkpoint_sha256')
    require(isinstance(checkpoints, dict) and set(checkpoints) == expected,
            'training checkpoint schedule differs')
    require(all(isinstance(value, str) and len(value) == 64 for value in checkpoints.values()),
            'training checkpoint hash is invalid')


def _require_paired_training_context(root, config):
    """Require the v5-only doubled-context training evidence and smoke metrics."""
    _require_fp64_ridge_evidence(root, config)
    policy = config.get('training_context_policy')
    if policy is None:
        return
    read, sha, require = contract.read, contract.sha, contract.require
    train_cases = read(root / 'data/train.json')
    case_ids = {case['id'] for case in train_cases}
    preparation_audit = read(root / 'prepare/independent-tokenizer-audit.json')
    derived_path = root / 'prepare/derived-counterfactual-cases.json'
    require(preparation_audit.get('validation_passed') is True
            and preparation_audit.get('config_sha256') == sha(root / 'config.json')
            and preparation_audit.get('derived_counterfactual_cases') == 512
            and preparation_audit.get('total_training_contexts') == 1024
            and preparation_audit.get('questions_per_update') == 16
            and preparation_audit.get('supervised_tokens_per_update') == 32
            and preparation_audit.get('derived_counterfactual_sha256') == sha(derived_path),
            'paired-training preparation tokenizer audit differs')
    derived_cases = read(derived_path)
    require(isinstance(derived_cases, list) and len(derived_cases) == len(train_cases) == 512,
            'paired-training derived counterfactual cardinality differs')
    for original, derived in zip(train_cases, derived_cases, strict=True):
        require(isinstance(derived, dict)
                and derived.get('id') == original['id'] + '-counterfactual'
                and derived.get('prefix') == original['wrong_prefix']
                and derived.get('wrong_prefix') == original['prefix']
                and derived.get('answer') == original['wrong_answer']
                and derived.get('wrong_answer') == original['answer']
                and derived.get('original_identity') == original['wrong_identity']
                and derived.get('wrong_identity') == original['original_identity']
                and identity_hash(derived['prefix']) == derived['original_identity']
                and identity_hash(derived['wrong_prefix']) == derived['wrong_identity'],
                'paired-training derived counterfactual differs from frozen training case')
        derived_hashes = ('source_token_hash', 'target_token_hash',
                          'wrong_source_token_hash', 'wrong_target_token_hash')
        require(all(isinstance(derived.get(field), str) and len(derived[field]) == 64
                    for field in derived_hashes),
                'paired-training derived token hash is invalid')
        require(derived.get('source_tokens') == original['source_tokens']
                and derived.get('target_prefix_tokens') == original['target_prefix_tokens']
                and derived.get('wrong_source_token_hash') == original['source_token_hash']
                and derived.get('wrong_target_token_hash') == original['target_token_hash'],
                'paired-training derived token metadata differs')
        for field in ('source_token_hash', 'target_token_hash'):
            original_wrong = original.get('wrong_' + field)
            if original_wrong is not None:
                require(derived.get(field) == original_wrong,
                        'paired-training derived token metadata differs')
    passes = config['steps'] // 512
    coverage = read(root / 'train/coverage.json')
    require(isinstance(coverage, list) and len(coverage) == len(train_cases) == 512,
            'paired-training coverage cardinality differs')
    require({row.get('case_id') for row in coverage} == case_ids
            and all(row.get('questions') == 16 * passes
                    and row.get('original_questions') == 8 * passes
                    and row.get('counterfactual_questions') == 8 * passes for row in coverage),
            'paired-training coverage metrics differ')
    captures = read(root / 'train/capture-manifest.json')
    require(isinstance(captures, list) and len(captures) == 1024,
            'paired-training capture cardinality differs')
    require(all(isinstance(row.get('file'), str) and isinstance(row.get('sha256'), str)
                and len(row['sha256']) == 64 and type(row.get('bytes')) is int
                and row['bytes'] > 0 for row in captures),
            'paired-training capture manifest differs')
    manifest_by_file = {row['file']: row for row in captures}
    require(len(manifest_by_file) == 1024, 'paired-training capture files are duplicated')
    contexts = read(root / 'train/paired-capture-contexts.json')
    require(isinstance(contexts, list) and len(contexts) == 1024,
            'paired-training capture context cardinality differs')
    expected_contexts = []
    for index, (case, derived) in enumerate(zip(train_cases, derived_cases, strict=True)):
        require(identity_hash(case['prefix']) == case['original_identity']
                and identity_hash(case['wrong_prefix']) == case['wrong_identity'],
                'paired-training frozen training identity differs')
        stem = f'{index:04d}'
        expected_contexts.extend((
            {
                'training_case_id': case['id'], 'case_id': case['id'],
                'context': 'original', 'file': stem + '.pt',
                'identity': case['original_identity'],
                'source_token_hash': case['source_token_hash'],
                'target_token_hash': case['target_token_hash'],
            },
            {
                'training_case_id': case['id'], 'case_id': derived['id'],
                'context': 'counterfactual', 'file': stem + '-counterfactual.pt',
                'identity': derived['original_identity'],
                'source_token_hash': derived['source_token_hash'],
                'target_token_hash': derived['target_token_hash'],
            },
        ))
    for observed, expected in zip(contexts, expected_contexts, strict=True):
        require(isinstance(observed, dict) and all(observed.get(key) == value
                for key, value in expected.items()),
                'paired-training capture context label differs')
        require(observed['file'] in manifest_by_file, 'paired-training context file absent from manifest')
    events = contract.jsonl(root / 'events.jsonl')
    capture_events = [row for row in events if row.get('stage') == 'capture']
    training_events = [row for row in events if row.get('stage') == 'training']
    require(len(capture_events) == 1024
            and [row.get('completed') for row in capture_events] == list(range(1, 1025))
            and all(row.get('total') == 1024 for row in capture_events)
            and all(all(row.get(key) == context[key]
                        for key in ('context', 'file', 'case_id'))
                    for row, context in zip(capture_events, contexts, strict=True)),
            'paired-training capture events differ')
    require(len(training_events) == config['steps']
            and [row.get('step') for row in training_events] == list(range(1, config['steps'] + 1))
            and Counter(row.get('case_id') for row in training_events) == Counter({case_id: passes for case_id in case_ids})
            and all(row.get('total') == config['steps'] and row.get('case_id') in case_ids
                    and row.get('questions') == 16 and row.get('supervised_tokens') == 32
                    for row in training_events),
            'paired-training update events differ')
    require(all(isinstance(row.get(field), (int, float)) and not isinstance(row[field], bool)
                and math.isfinite(row[field]) for row in training_events
                for field in ('loss', 'ce', 'mse', 'gradient_norm')),
            'paired-training update metric is non-finite')
    backward = read(root / 'smoke/backward.json')
    require(isinstance(backward, list) and [row.get('bucket') for row in backward] == [128, 1024]
            and all(row.get('questions') == 16 and row.get('supervised_tokens') == 32
                    and all(isinstance(row.get(field), (int, float))
                            and not isinstance(row[field], bool) and math.isfinite(row[field])
                            for field in ('loss', 'ce', 'mse', 'gradient_norm'))
                    for row in backward),
            'paired-training smoke backward metrics differ')


def _require_selection_raw_rows(root, selection, train_done):
    """Recompute every selected-checkpoint candidate from its raw development rows."""
    require = contract.require
    candidates = selection.get('candidates')
    expected_steps = _checkpoint_steps(contract.read(root / 'config.json'))
    require(isinstance(candidates, list) and len(candidates) == len(expected_steps),
            'selection checkpoint count differs')
    checkpoint_hashes = train_done['checkpoint_sha256']
    seen_steps, artifact_hashes = set(), {}
    for candidate in candidates:
        step = candidate.get('step')
        require(type(step) is int and step not in seen_steps, 'selection step is invalid or repeated')
        seen_steps.add(step)
        stem = f'selection-step-{step:05d}'
        rows_path = root / 'development' / f'{stem}.jsonl'
        summary_path = root / 'development' / f'{stem}.summary.json'
        rows, summary = contract.jsonl(rows_path), contract.read(summary_path)
        require(len(rows) == 512 and all(row.get('arm') == 'mapped' for row in rows),
                'selection raw product differs: ' + stem)
        correct, nll = [], []
        for row in rows:
            expected = bool(row.get('terminated')) and contract.normalized(row['answer']) == contract.normalized(row['gold'])
            require(row.get('correct') is expected, 'selection stored correctness differs: ' + stem)
            value = row.get('gold_first_token_nll')
            require(isinstance(value, (int, float)) and not isinstance(value, bool)
                    and math.isfinite(value) and value >= 0, 'selection NLL is invalid: ' + stem)
            correct.append(expected)
            nll.append(float(value))
        accuracy, mean_nll = sum(correct) / len(rows), sum(nll) / len(nll)
        require(candidate.get('checkpoint_sha256') == checkpoint_hashes.get(f'step-{step:05d}.pt'),
                'selection candidate checkpoint differs from training: ' + stem)
        require(str(candidate.get('checkpoint', '')).endswith(f'step-{step:05d}.pt'),
                'selection candidate path differs from its step: ' + stem)
        require(candidate.get('validation_errors') == summary.get('validation_errors') == [],
                'selection candidate has validation errors: ' + stem)
        _require_equal_number(candidate.get('accuracy'), accuracy, 'selection candidate accuracy differs: ' + stem)
        _require_equal_number(candidate.get('mean_gold_first_token_nll'), mean_nll,
                              'selection candidate NLL differs: ' + stem)
        arm = summary.get('arms', {}).get('mapped', {})
        require(arm.get('count') == len(rows) and arm.get('correct') == sum(correct),
                'selection summary counts differ: ' + stem)
        _require_equal_number(arm.get('accuracy'), accuracy, 'selection summary accuracy differs: ' + stem)
        _require_equal_number(arm.get('mean_gold_first_token_nll'), mean_nll,
                              'selection summary NLL differs: ' + stem)
        artifact_hashes[rows_path.name], artifact_hashes[summary_path.name] = contract.sha(rows_path), contract.sha(summary_path)
    require(seen_steps == set(expected_steps), 'selection steps differ')
    return artifact_hashes


def _require_recovery(root, config):
    """Validate an evaluation-only successor without claiming its inherited stages reran."""
    read, sha, require = contract.read, contract.sha, contract.require
    recovery = read(root / 'recovery.json')
    require(recovery.get('schema_version') == 'scale72-evaluation-recovery/v1',
            'unknown recovery schema')
    require(recovery.get('parent_campaign') == 'campaign-v2', 'unexpected recovery parent')
    parent = EVIDENCE / recovery['parent_campaign']
    require(parent.is_dir(), 'retrieved parent campaign is missing')
    require(Path(recovery.get('parent_root', '')).name == recovery['parent_campaign'],
            'recovery parent root differs')
    for field, path in {
        'parent_config_sha256': parent / 'config.json',
        'parent_prepare_done_sha256': parent / 'prepare/DONE.json',
        'parent_train_done_sha256': parent / 'train/DONE.json',
        'parent_smoke_done_sha256': parent / 'smoke/DONE.json',
        'parent_supervisor_sha256': EVIDENCE / 'campaign-v2-supervisor.json',
        'parent_paired_cases_sha256': parent / 'development/paired-cases.json',
        'new_config_sha256': root / 'config.json',
        'new_prepare_done_sha256': root / 'prepare/DONE.json',
    }.items():
        require(recovery.get(field) == sha(path), 'recovery binding differs: ' + field)
    parent_receipt = read(EVIDENCE / 'campaign-v2-supervisor.json')
    require(parent_receipt.get('status') == 'failed' and parent_receipt.get('stage') == 'development',
            'parent did not fail at development as recorded')
    require([(item.get('stage'), item.get('exit_code')) for item in parent_receipt.get('completed', [])]
            == [('smoke', 0), ('train', 0), ('development', 1)],
            'parent supervisor stage history differs')
    frozen_data = recovery.get('frozen_data_hashes')
    require(isinstance(frozen_data, dict) and frozen_data == read(parent / 'data/hashes.json')
            == read(root / 'data/hashes.json'), 'recovery data manifest differs')
    for name, expected in frozen_data.items():
        require(sha(parent / 'data' / name) == expected == sha(root / 'data' / name),
                'recovery frozen data differs: ' + name)
    parent_config = read(parent / 'config.json')
    require(set(config) == set(parent_config) | {'development_control_policy'},
            'recovery changed unexpected config fields')
    for key in parent_config:
        if key not in {'source_code_sha256', 'excluded_identities'}:
            require(config[key] == parent_config[key], 'recovery changed config field: ' + key)
    require(config['excluded_identities']['sha256'] == parent_config['excluded_identities']['sha256'],
            'recovery changed exclusion content')
    changed = sorted(name for name in parent_config['source_code_sha256']
                     if parent_config['source_code_sha256'][name] != config['source_code_sha256'][name])
    require(changed == recovery.get('changed_source_modules')
            == recovery.get('allowed_source_changes'),
            'recovery source changes differ from allowlist')
    require(set(changed) == {
        'cross_family_scale72.py', 'cross_family_scale_eval.py',
        'cross_family_sparse_experiment.py',
    }, 'recovery changed unexpected source modules')
    policy = config.get('development_control_policy')
    require(policy == {
        'unchanged_answer_controls': 'explicit development-only opt-in; all six controls retained',
        'changed_questions_per_length': 16, 'unchanged_questions_per_length': 48,
        'pooled_gates_retained': True, 'stratified_wrong_source_minimum': .90,
        'stratified_wrong_native_minimum': .95, 'final_unchanged_answer_opt_in': False,
    }, 'recovery development control policy differs')
    require(recovery.get('checkpoint_sha256') == read(parent / 'train/DONE.json')['checkpoint_sha256'],
            'recovery checkpoint manifest differs from parent training')
    require(read(root / 'train/DONE.json')['checkpoint_sha256'] == recovery['checkpoint_sha256'],
            'recovery inherited training checkpoint hashes differ')
    require(sha(root / 'smoke/DONE.json') == recovery['parent_smoke_done_sha256'],
            'recovery inherited smoke DONE differs')
    require(sha(root / 'train/DONE.json') == recovery['parent_train_done_sha256'],
            'recovery inherited train DONE differs')
    require(recovery.get('inherited_stages') == ['smoke', 'train']
            and recovery.get('new_stages') == ['development', 'final']
            and recovery.get('final_has_not_run') is True,
            'recovery stage ownership differs')
    return recovery


def _require_broader_iteration(root, config):
    """Validate the fresh 128-identity retraining iteration rooted in v3's rejection."""
    read, sha, require = contract.read, contract.sha, contract.require
    iteration = read(root / 'iteration.json')
    require(iteration.get('schema_version') == 'scale72-broader-training/v1',
            'unknown iteration schema')
    require(iteration.get('parent_campaign') == 'campaign-v3', 'unexpected iteration parent')
    parent = EVIDENCE / iteration['parent_campaign']
    require(parent.is_dir(), 'retrieved iteration parent is missing')
    for field, path in {
        'parent_config_sha256': parent / 'config.json',
        'parent_supervisor_sha256': EVIDENCE / 'campaign-v3-supervisor.json',
        'parent_verdict_sha256': parent / 'development/REJECTED.json',
        'parent_independent_audit_sha256': EVIDENCE / 'independent-development-validation-v1.json',
        'new_config_sha256': root / 'config.json',
        'new_prepare_done_sha256': root / 'prepare/DONE.json',
    }.items():
        require(iteration.get(field) == sha(path), 'iteration binding differs: ' + field)
    parent_receipt = read(EVIDENCE / 'campaign-v3-supervisor.json')
    parent_audit = read(EVIDENCE / 'independent-development-validation-v1.json')
    parent_verdict = read(parent / 'development/REJECTED.json')
    require(parent_receipt.get('status') == 'development_rejected',
            'iteration parent was not development-rejected')
    require(parent_audit.get('protocol_valid') is True
            and parent_audit.get('driver_accepted') is False
            and parent_audit.get('scientific_acceptance_passed') is False,
            'iteration parent independent audit was not a valid rejection')
    require(parent_verdict.get('accepted') is False, 'iteration parent verdict was not rejected')
    parent_data, new_data = read(parent / 'data/hashes.json'), read(root / 'data/hashes.json')
    require(iteration.get('parent_data_hashes') == parent_data
            and iteration.get('new_data_hashes') == new_data,
            'iteration data manifests differ')
    evaluation = iteration.get('evaluation_data_byte_identical')
    require(evaluation == ['dev.json', 'test.json', 'warmup.json', 'final.json'],
            'iteration evaluation identity declaration differs')
    for name in evaluation:
        require(parent_data[name] == new_data[name]
                and sha(parent / 'data' / name) == parent_data[name] == sha(root / 'data' / name),
                'iteration evaluation data differs: ' + name)
    old_train, new_train = read(parent / 'data/train.json'), read(root / 'data/train.json')
    require(iteration.get('original_train_rows_retained') == len(old_train) == 256,
            'iteration original training cardinality differs')
    require(iteration.get('added_train_bases') == 64 and iteration.get('added_train_rows') == 256,
            'iteration added training cardinality differs')
    require(len(new_train) == 512 and all(row in new_train for row in old_train),
            'iteration did not retain all original training rows')
    old_bases = {row['base_id'] for row in old_train}
    new_bases = {row['base_id'] for row in new_train}
    require(len(old_bases) == 64 and len(new_bases) == 128 and not (old_bases & (new_bases - old_bases)),
            'iteration training bases are not disjoint')
    added = [row for row in new_train if row['base_id'] not in old_bases]
    require(len({row['base_id'] for row in added}) == 64 and len(added) == 256,
            'iteration added training bases differ')
    old_identities = {row[field] for row in old_train for field in ('original_identity', 'wrong_identity')}
    added_identities = {row[field] for row in added for field in ('original_identity', 'wrong_identity')}
    require(not (old_identities & added_identities), 'iteration added training identities overlap parent')
    require(parent_data['train.json'] != new_data['train.json']
            and sha(root / 'data/train.json') == new_data['train.json'],
            'iteration training data hash differs')
    parent_config = read(parent / 'config.json')
    require(set(config) == set(parent_config), 'iteration changed config keys')
    for key in config:
        if key not in {'train_count', 'source_code_sha256', 'excluded_identities'}:
            require(config[key] == parent_config[key], 'iteration changed config field: ' + key)
    require(config.get('train_count') == 128 and parent_config.get('train_count') == 64,
            'iteration train_count differs')
    require(config['excluded_identities']['sha256'] == parent_config['excluded_identities']['sha256'],
            'iteration exclusion content differs')
    changed = sorted(name for name in config['source_code_sha256']
                     if config['source_code_sha256'][name] != parent_config['source_code_sha256'][name])
    require(changed == ['cross_family_scale72.py'] == iteration.get('changed_source_modules'),
            'iteration source changes differ from allowlist')
    require(iteration.get('inherited_stages') == []
            and iteration.get('new_stages') == ['smoke', 'train', 'development', 'final']
            and iteration.get('final_has_not_run') is True,
            'iteration stage ownership differs')
    require(iteration.get('scientific_change') == '64 to 128 training identities; same 512-update budget',
            'iteration scientific change declaration differs')
    return iteration


def _require_paired_iteration(root, config):
    """Validate v5's fresh paired-context training successor of v4's rejection."""
    read, sha, require = contract.read, contract.sha, contract.require
    iteration = read(root / 'iteration.json')
    require(iteration.get('schema_version') == 'scale72-paired-training/v1',
            'unknown paired-training iteration schema')
    require(iteration.get('parent_campaign') == 'campaign-v4', 'unexpected paired-training parent')
    parent = EVIDENCE / iteration['parent_campaign']
    require(parent.is_dir(), 'retrieved paired-training parent is missing')
    for field, path in {
        'parent_config_sha256': parent / 'config.json',
        'parent_supervisor_sha256': EVIDENCE / 'campaign-v4-supervisor.json',
        'parent_verdict_sha256': parent / 'development/REJECTED.json',
        'parent_independent_audit_sha256': EVIDENCE / 'independent-development-validation-v4.json',
        'new_config_sha256': root / 'config.json',
        'new_prepare_done_sha256': root / 'prepare/DONE.json',
    }.items():
        require(iteration.get(field) == sha(path), 'paired-training iteration binding differs: ' + field)
    parent_receipt = read(EVIDENCE / 'campaign-v4-supervisor.json')
    parent_audit = read(EVIDENCE / 'independent-development-validation-v4.json')
    parent_verdict = read(parent / 'development/REJECTED.json')
    require(parent_receipt.get('status') == 'development_rejected',
            'paired-training parent was not development-rejected')
    require(parent_audit.get('protocol_valid') is True
            and parent_audit.get('driver_accepted') is False
            and parent_audit.get('scientific_acceptance_passed') is False,
            'paired-training parent independent audit was not a valid rejection')
    require(parent_verdict.get('accepted') is False, 'paired-training parent verdict was not rejected')
    parent_data, new_data = read(parent / 'data/hashes.json'), read(root / 'data/hashes.json')
    all_data = ['train.json', 'dev.json', 'test.json', 'warmup.json', 'final.json']
    require(iteration.get('parent_data_hashes') == parent_data
            and iteration.get('new_data_hashes') == new_data
            and iteration.get('evaluation_data_byte_identical') == all_data,
            'paired-training data manifest declaration differs')
    for name in all_data:
        require(parent_data[name] == new_data[name]
                and sha(parent / 'data' / name) == parent_data[name] == sha(root / 'data' / name),
                'paired-training frozen data differs: ' + name)
    parent_config = read(parent / 'config.json')
    policy = {
        'contexts': ['original', 'counterfactual'], 'objective_reduction': 'mean',
        'questions_per_update': 16, 'supervised_tokens_per_update': 32,
        'ridge_contexts': 'both',
    }
    require(set(config) == set(parent_config) | {'training_context_policy'},
            'paired-training changed config keys')
    for key in parent_config:
        if key not in {'source_code_sha256', 'excluded_identities'}:
            require(config[key] == parent_config[key], 'paired-training changed config field: ' + key)
    require(config.get('training_context_policy') == policy,
            'paired-training context policy differs')
    require(config.get('train_count') == parent_config.get('train_count') == 128,
            'paired-training train count differs')
    require(config['excluded_identities']['sha256'] == parent_config['excluded_identities']['sha256'],
            'paired-training exclusion content differs')
    changed = sorted(name for name in config['source_code_sha256']
                     if config['source_code_sha256'][name] != parent_config['source_code_sha256'][name])
    require(changed == ['cross_family_scale.py', 'cross_family_scale72.py']
            == iteration.get('changed_source_modules'),
            'paired-training source changes differ from allowlist')
    require(iteration.get('scientific_change')
            == 'paired original and counterfactual training; same 512-update budget',
            'paired-training scientific change declaration differs')
    require(iteration.get('training_initialization')
            == 'fresh ridge fit and fresh AdamW; no checkpoint warm-start',
            'paired-training initialization declaration differs')
    require(iteration.get('inherited_stages') == []
            and iteration.get('new_stages') == ['smoke', 'train', 'development', 'final']
            and iteration.get('final_has_not_run') is True,
            'paired-training stage ownership differs')
    return iteration


FP64_RIDGE_POLICY = {
    'normalization': 'fp32', 'accumulation': 'fp64', 'statistics': 'normalized_by_rows',
    'solve': 'fp64_cholesky', 'chunk_rows': 8192, 'state_dtype': 'fp32',
    'regularization_objective_unchanged': True,
}


def _require_fp64_ridge_evidence(root, config):
    if 'ridge_fit_policy' not in config:
        return
    read, sha, require = contract.read, contract.sha, contract.require
    require(config['ridge_fit_policy'] == FP64_RIDGE_POLICY, 'ridge precision policy differs')
    path = root / 'train/ridge-fit.json'
    report = read(path)
    require(read(root / 'train/DONE.json').get('ridge_fit_sha256') == sha(path),
            'training does not bind ridge diagnostics')
    require(report.get('policy') == FP64_RIDGE_POLICY
            and report.get('config_sha256') == sha(root / 'config.json')
            and report.get('capture_manifest_sha256') == sha(root / 'train/capture-manifest.json')
            and report.get('paired_capture_contexts_sha256') == sha(root / 'train/paired-capture-contexts.json'),
            'ridge diagnostics provenance differs')
    require(report.get('float32_matmul_precision') == 'highest'
            and report.get('cuda_matmul_allow_tf32') is False, 'ridge float32 execution policy differs')
    layers = report.get('layers')
    require(isinstance(layers, list) and len(layers) == 80, 'ridge lacks all 80 layers')
    for index, row in enumerate(layers):
        for key, expected in {
            'layer': index, 'accumulation': 'fp64', 'normalization_dtype': 'float32',
            'statistics_dtype': 'float64', 'solve_dtype': 'float64', 'output_dtype': 'float32',
            'chunk_rows': 8192, 'rows': 494272, 'regularization': .01,
            'system': 'X.T@X/rows + regularization*I', 'cholesky_info': 0,
            'finite_weight': True, 'bound_satisfied': True,
        }.items():
            require(row.get(key) == expected, f'ridge layer {index}: {key} differs')
        for key in ('relative_residual', 'max_abs_weight', 'max_output_column_l2_norm', 'max_spd_ridge_bound'):
            require(isinstance(row.get(key), (int, float)) and math.isfinite(row[key])
                    and row[key] >= 0, f'ridge layer {index}: {key} invalid')
        require(row['relative_residual'] <= 1e-8 and row['max_spd_ridge_bound'] <= 5.0001
                and row['max_output_column_l2_norm'] <= row['max_spd_ridge_bound'] + 5.1e-5,
                f'ridge layer {index}: numerical checks failed')


def _require_fp64_iteration(root, config):
    read, sha, require = contract.read, contract.sha, contract.require
    iteration = read(root / 'iteration.json')
    require(iteration.get('schema_version') == 'scale72-fp64-ridge/v1'
            and iteration.get('parent_campaign') == 'campaign-v5', 'unknown FP64 ridge lineage')
    parent = EVIDENCE / 'campaign-v5'
    old = read(parent / 'config.json')
    _require_paired_iteration(parent, old)
    for field, path in {
        'parent_config_sha256': parent / 'config.json',
        'parent_supervisor_sha256': EVIDENCE / 'campaign-v5-supervisor.json',
        'parent_verdict_sha256': parent / 'development/REJECTED.json',
        'parent_independent_audit_sha256': EVIDENCE / 'independent-development-validation-v5.json',
        'new_config_sha256': root / 'config.json',
        'new_prepare_done_sha256': root / 'prepare/DONE.json',
        'ridge_diagnostic_independent_audit_sha256': EVIDENCE / 'ridge-diagnostic-v1-validation.json',
        'ridge_diagnostic_result_sha256': EVIDENCE / 'ridge-diagnostic-v1/result.json',
        'ridge_diagnostic_done_sha256': EVIDENCE / 'ridge-diagnostic-v1/DONE.json',
        'ridge_diagnostic_supervisor_sha256': EVIDENCE / 'ridge-diagnostic-v1-supervisor.json',
        'ridge_diagnostic_exit_sha256': EVIDENCE / 'ridge-diagnostic-v1-exit.json',
    }.items():
        require(iteration.get(field) == sha(path), 'FP64 iteration binding differs: ' + field)
    parent_audit = read(EVIDENCE / 'independent-development-validation-v5.json')
    require(parent_audit['protocol_valid'] and not parent_audit['scientific_acceptance_passed']
            and read(EVIDENCE / 'campaign-v5-supervisor.json')['status'] == 'development_rejected'
            and not read(parent / 'development/REJECTED.json')['accepted'], 'FP64 parent was not rejected')
    diagnostic = read(EVIDENCE / 'ridge-diagnostic-v1-validation.json')
    require(all(diagnostic.get(key) is True for key in (
        'validation_passed', 'numerical_defect_confirmed', 'fp64_repair_supported')),
        'FP64 numerical diagnostic did not establish the repair')
    names = ['train.json', 'dev.json', 'test.json', 'warmup.json', 'final.json']
    require(iteration.get('evaluation_data_byte_identical') == names, 'FP64 frozen data set differs')
    old_data, new_data = read(parent / 'data/hashes.json'), read(root / 'data/hashes.json')
    require(iteration.get('parent_data_hashes') == old_data == new_data == iteration.get('new_data_hashes'),
            'FP64 data hash manifests differ')
    for name in names:
        require(sha(root / 'data' / name) == new_data[name] == sha(parent / 'data' / name),
                'FP64 data changed: ' + name)
    require(set(config) == set(old) | {'ridge_fit_policy'}, 'FP64 config fields differ')
    for key in old:
        if key not in {'source_code_sha256', 'excluded_identities'}:
            require(config[key] == old[key], 'FP64 changed config: ' + key)
    require(config['excluded_identities']['sha256'] == old['excluded_identities']['sha256'],
            'FP64 exclusion content changed')
    require(config.get('ridge_fit_policy') == iteration.get('ridge_fit_policy') == FP64_RIDGE_POLICY,
            'FP64 ridge policy differs')
    previous_hashes = dict(old['source_code_sha256'])
    previous_prefill = read(HERE / 'deployment-manifest-v4.json')['files'][
        'research/router/research/real_kv_transfer/cross_family_prefill.py']
    require(iteration.get('parent_prefill_source_sha256') == previous_prefill,
            'FP64 parent prefill hash differs')
    previous_hashes['cross_family_prefill.py'] = previous_prefill
    require(set(config['source_code_sha256']) == set(previous_hashes), 'FP64 source key set differs')
    changed = sorted(name for name, expected in previous_hashes.items()
                     if config['source_code_sha256'][name] != expected)
    require(changed == iteration.get('changed_source_modules')
            == ['cross_family_prefill.py', 'cross_family_scale72.py'], 'FP64 source change allowlist differs')
    require(iteration.get('added_source_hash_keys') == ['cross_family_prefill.py'], 'FP64 added hash keys differ')
    require(iteration.get('scientific_change') == 'FP64 ridge accumulation and solve; same objective and paired training'
            and iteration.get('training_initialization') == 'fresh ridge fit and fresh AdamW; no checkpoint warm-start'
            and iteration.get('inherited_stages') == []
            and iteration.get('new_stages') == ['smoke', 'train', 'development', 'final']
            and iteration.get('final_has_not_run') is True, 'FP64 training/stage declaration differs')
    return iteration



def _require_lower_lr_iteration(root, config):
    """Validate v7's single-factor lower-learning-rate successor of v6."""
    read, sha, require = contract.read, contract.sha, contract.require
    iteration = read(root / 'iteration.json')
    require(iteration.get('schema_version') == 'scale72-lower-lr/v1'
            and iteration.get('parent_campaign') == 'campaign-v6',
            'unknown lower-learning-rate lineage')
    parent = EVIDENCE / 'campaign-v6'
    old = read(parent / 'config.json')
    _require_fp64_iteration(parent, old)
    for field, path in {
        'parent_config_sha256': parent / 'config.json',
        'parent_supervisor_sha256': EVIDENCE / 'campaign-v6-supervisor.json',
        'parent_verdict_sha256': parent / 'development/REJECTED.json',
        'parent_independent_audit_sha256': EVIDENCE / 'independent-development-validation-v6.json',
        'new_config_sha256': root / 'config.json',
        'new_prepare_done_sha256': root / 'prepare/DONE.json',
    }.items():
        require(iteration.get(field) == sha(path), 'lower-LR iteration binding differs: ' + field)
    parent_audit = read(EVIDENCE / 'independent-development-validation-v6.json')
    parent_receipt = read(EVIDENCE / 'campaign-v6-supervisor.json')
    parent_verdict = read(parent / 'development/REJECTED.json')
    require(parent_audit.get('protocol_valid') is True
            and parent_audit.get('driver_accepted') is False
            and parent_audit.get('scientific_acceptance_passed') is False
            and parent_receipt.get('status') == 'development_rejected'
            and parent_verdict.get('accepted') is False
            and parent_verdict.get('final_has_not_run') is True
            and not (parent / 'final').exists(),
            'lower-LR parent was not the validated v6 rejection')
    for field, path in {
        'config': parent / 'config.json',
        'iteration': parent / 'iteration.json',
        'prepare_done': parent / 'prepare/DONE.json',
        'selection': parent / 'development/selection.json',
        'paired_cases': parent / 'development/paired-cases.json',
        'paired_rows': parent / 'development/paired-rows.jsonl',
        'paired_summary': parent / 'development/paired-summary.json',
        'verdict': parent / 'development/REJECTED.json',
        'development_exit': EVIDENCE / 'campaign-v6-development-exit.json',
        'supervisor_receipt': EVIDENCE / 'campaign-v6-supervisor.json',
        'tokenizer_audit': EVIDENCE / 'campaign-v6-development-tokenizer-audit.json',
    }.items():
        require(parent_audit.get('artifact_sha256', {}).get(field) == sha(path),
                'lower-LR parent development audit binding differs: ' + field)
    names = ['train.json', 'dev.json', 'test.json', 'warmup.json', 'final.json']
    old_data, new_data = read(parent / 'data/hashes.json'), read(root / 'data/hashes.json')
    require(iteration.get('parent_data_hashes') == old_data == new_data == iteration.get('new_data_hashes')
            and iteration.get('evaluation_data_byte_identical') == names,
            'lower-LR frozen data declaration differs')
    for name in names:
        require(sha(parent / 'data' / name) == old_data[name]
                == sha(root / 'data' / name), 'lower-LR data changed: ' + name)
    require(set(config) == set(old), 'lower-LR config keys differ')
    for key in old:
        if key not in {'lr', 'excluded_identities'}:
            require(config[key] == old[key], 'lower-LR changed config: ' + key)
    require(old.get('lr') == iteration.get('old_lr') == 1e-5
            and config.get('lr') == iteration.get('new_lr') == 7.5e-6,
            'lower-LR transition differs')
    prepared = read(root / 'prepare/DONE.json')
    require(prepared.get('config_sha256') == sha(root / 'config.json')
            and prepared.get('data_hash_manifest_sha256') == sha(root / 'data/hashes.json')
            and prepared.get('parent_config_sha256') == sha(parent / 'config.json')
            and prepared.get('parent_independent_audit_sha256')
            == sha(EVIDENCE / 'independent-development-validation-v6.json')
            and prepared.get('old_lr') == 1e-5 and prepared.get('new_lr') == 7.5e-6,
            'lower-LR prepare receipt differs')
    require(config['excluded_identities']['sha256'] == old['excluded_identities']['sha256'],
            'lower-LR exclusion content changed')
    require(config['source_code_sha256'] == old['source_code_sha256']
            and iteration.get('changed_source_modules') == [],
            'lower-LR production source changed')
    parent_iteration = read(parent / 'iteration.json')
    require(iteration.get('parent_prefill_source_sha256')
            == parent_iteration.get('parent_prefill_source_sha256'),
            'lower-LR parent prefill binding differs')
    for field in ('ridge_diagnostic_independent_audit_sha256', 'ridge_diagnostic_result_sha256',
                  'ridge_diagnostic_done_sha256', 'ridge_diagnostic_supervisor_sha256',
                  'ridge_diagnostic_exit_sha256'):
        require(iteration.get('parent_' + field) == parent_iteration.get(field),
                'lower-LR inherited ridge binding differs: ' + field)
    require(iteration.get('scientific_change')
            == 'learning rate 1e-5 to 7.5e-6; all other protocol fields unchanged'
            and iteration.get('training_initialization')
            == 'fresh ridge fit, captures, and AdamW; no inherited stages or checkpoints'
            and iteration.get('inherited_stages') == []
            and iteration.get('new_stages') == ['smoke', 'train', 'development', 'final']
            and iteration.get('final_has_not_run') is True,
            'lower-LR stage/change declaration differs')
    return iteration


def _require_rank128_runtime_repair(root, iteration):
    read, sha, require = contract.read, contract.sha, contract.require
    require(root.name == 'campaign-v9', 'rank128 runtime successor campaign differs')
    expected = {
        'schema_version': 'scale72-rank128-runtime-repair/v1',
        'predecessor_source_version': 'src-v7',
        'predecessor_campaign': 'campaign-v8',
        'failed_prepare_launch_sha256': 'd3dbaaa8415f06429975b692ffe54fab2405881da46454c18fed48b0d393b13b',
        'failed_prepare_supervisor_sha256': '2cd41fa3c3f9cbd9733621e3958dbacc1b5353dd8cd32213928b0ce4e6cfc035',
        'failed_prepare_exit_sha256': 'e555bbdc0b35470ff0f68ad98722c8596382ced0cb8c320388ec890552acbbaf',
        'failed_prepare_log_sha256': 'd5ca97eb7530f5e479759ec36700c8bf81cc1d9376595247c8d6c655afafe8c2',
        'failed_stage': 'prepare', 'failed_exit_code': 1, 'gpu_used': False,
        'predecessor_output_absent': True,
        'repair': 'stage the omitted parent tokenizer-audit evidence; scientific protocol unchanged',
    }
    repair = iteration.get('runtime_repair')
    require(repair == expected, 'rank128 runtime repair declaration differs')
    for field, name in {
        'failed_prepare_launch_sha256': 'prepare-v8-launch.json',
        'failed_prepare_supervisor_sha256': 'prepare-v8-supervisor.json',
        'failed_prepare_exit_sha256': 'prepare-v8-exit.json',
        'failed_prepare_log_sha256': 'prepare-v8.log',
    }.items():
        require(sha(EVIDENCE / name) == expected[field], 'rank128 failed preparation binding: ' + name)
    launch = read(EVIDENCE / 'prepare-v8-launch.json')
    supervisor = read(EVIDENCE / 'prepare-v8-supervisor.json')
    exit_receipt = read(EVIDENCE / 'prepare-v8-exit.json')
    require(supervisor['status'] == 'failed' and exit_receipt['exit_code'] == 1
            and supervisor['exit_receipt_sha256'] == sha(EVIDENCE / 'prepare-v8-exit.json')
            and supervisor['completed'] == exit_receipt['completed']
            and len(exit_receipt['completed']) == 1
            and exit_receipt['completed'][0]['exit_code'] == 1
            and launch['gpu_used'] is supervisor['gpu_used'] is exit_receipt['gpu_used'] is False,
            'rank128 failed CPU execution differs')
    require(not (EVIDENCE / 'campaign-v8').exists()
            and not (EVIDENCE / 'campaign-v8-supervisor.json').exists()
            and not (EVIDENCE / 'campaign-v8-launch.json').exists(),
            'rank128 failed predecessor has unexpected GPU evidence')
    require(read(root / 'prepare/DONE.json').get('runtime_repair') == repair,
            'rank128 preparation does not bind runtime repair')
    return repair


def _require_rank128_iteration(root, config):
    """Permit only the predeclared V7-to-V9 residual-capacity change."""
    read, sha, require = contract.read, contract.sha, contract.require
    iteration = read(root / 'iteration.json')
    _require_rank128_runtime_repair(root, iteration)
    require(iteration.get('schema_version') == 'scale72-rank128/v1'
            and iteration.get('parent_campaign') == 'campaign-v7', 'rank128 lineage differs')
    parent = EVIDENCE / 'campaign-v7'
    old = read(parent / 'config.json')
    _require_lower_lr_iteration(parent, old)
    parent_audit_path = EVIDENCE / 'independent-development-validation-v7.json'
    require(sha(parent_audit_path) == 'be4d1a504667c37b197861a5d3b5d0e4d8d2aa7e42365c2b7260607a60ae54f9',
            'rank128 parent audit differs')
    parent_audit = read(parent_audit_path)
    require(parent_audit.get('protocol_valid') is True
            and parent_audit.get('scientific_acceptance_passed') is False
            and parent_audit.get('driver_accepted') is False
            and read(EVIDENCE / 'campaign-v7-supervisor.json').get('status') == 'development_rejected'
            and read(parent / 'development/REJECTED.json').get('final_has_not_run') is True
            and not (parent / 'final').exists(), 'rank128 parent rejection differs')
    paths = {
        'config': parent / 'config.json', 'iteration': parent / 'iteration.json',
        'prepare_done': parent / 'prepare/DONE.json',
        'selection': parent / 'development/selection.json',
        'paired_cases': parent / 'development/paired-cases.json',
        'paired_rows': parent / 'development/paired-rows.jsonl',
        'paired_summary': parent / 'development/paired-summary.json',
        'verdict': parent / 'development/REJECTED.json',
        'development_exit': EVIDENCE / 'campaign-v7-development-exit.json',
        'supervisor_receipt': EVIDENCE / 'campaign-v7-supervisor.json',
        'tokenizer_audit': EVIDENCE / 'campaign-v7-development-tokenizer-audit.json',
    }
    for key, path in paths.items():
        require(parent_audit['artifact_sha256'][key] == sha(path), 'rank128 parent binding: ' + key)
    require(iteration.get('parent_development_artifact_sha256') == parent_audit['artifact_sha256']
            and iteration.get('parent_selection_artifact_sha256') == parent_audit['selection_artifact_sha256'],
            'rank128 parent raw audit maps differ')
    for name, digest in parent_audit['selection_artifact_sha256'].items():
        require(Path(name).name == name and sha(parent / 'development' / name) == digest,
                'rank128 parent selection artifact differs: ' + name)
    validator_sha = '52a993b85f0f3f839f7e1b112be694d64067e661c3041977f0df6b93fdb6a0b3'
    require(iteration.get('parent_validator_sha256') == parent_audit['artifact_sha256']['validator']
            == sha(HERE / 'validate_results.py') == validator_sha, 'rank128 original validator missing')
    for field, path in {
        'parent_config_sha256': parent / 'config.json',
        'parent_verdict_sha256': parent / 'development/REJECTED.json',
        'parent_supervisor_sha256': EVIDENCE / 'campaign-v7-supervisor.json',
        'parent_independent_audit_sha256': parent_audit_path,
        'new_config_sha256': root / 'config.json',
        'new_prepare_done_sha256': root / 'prepare/DONE.json',
    }.items():
        require(iteration.get(field) == sha(path), 'rank128 iteration binding: ' + field)
    names = ['train.json', 'dev.json', 'test.json', 'warmup.json', 'final.json']
    old_data, new_data = read(parent / 'data/hashes.json'), read(root / 'data/hashes.json')
    require(iteration.get('parent_data_hashes') == old_data == new_data == iteration.get('new_data_hashes')
            and iteration.get('evaluation_data_byte_identical') == names, 'rank128 data declaration differs')
    for name in names:
        require(sha(parent / 'data' / name) == old_data[name] == sha(root / 'data' / name),
                'rank128 data changed: ' + name)
    require(set(config) == set(old), 'rank128 config keys differ')
    for key in old:
        if key not in {'rank', 'excluded_identities'}:
            require(config[key] == old[key], 'rank128 undeclared config change: ' + key)
    require(old['rank'] == iteration.get('old_rank') == 64
            and config['rank'] == iteration.get('new_rank') == 128
            and old['lr'] == config['lr'] == iteration.get('lr_unchanged') == 7.5e-6,
            'rank128 rank or learning-rate transition differs')
    require(config['excluded_identities']['sha256'] == old['excluded_identities']['sha256']
            and Path(config['excluded_identities']['path']).parent.name == 'src-v8',
            'rank128 exclusions differ')
    require(config['source_code_sha256'] == old['source_code_sha256']
            and iteration.get('changed_source_modules') == []
            and iteration.get('source_code_sha256_unchanged') is True, 'rank128 production source changed')
    parent_iteration = read(parent / 'iteration.json')
    for field in ('parent_prefill_source_sha256', 'parent_ridge_diagnostic_independent_audit_sha256',
                  'parent_ridge_diagnostic_result_sha256', 'parent_ridge_diagnostic_done_sha256',
                  'parent_ridge_diagnostic_supervisor_sha256', 'parent_ridge_diagnostic_exit_sha256'):
        require(iteration.get(field) == parent_iteration.get(field), 'rank128 inherited ridge binding: ' + field)
    require(config['ridge_fit_policy'] == iteration.get('ridge_fit_policy') == FP64_RIDGE_POLICY,
            'rank128 ridge policy differs')
    require(iteration.get('scientific_change') == 'residual rank 64 to 128; all other protocol fields unchanged'
            and iteration.get('training_initialization') == 'fresh ridge fit, captures, and AdamW; no inherited stages or checkpoints'
            and iteration.get('inherited_stages') == []
            and iteration.get('new_stages') == ['smoke', 'train', 'development', 'final']
            and iteration.get('final_has_not_run') is True, 'rank128 stage declaration differs')
    diagnostic_paths = {
        'independent_audit': EVIDENCE / 'precision-diagnostic-v2-independent-validation-v1.json',
        'result': EVIDENCE / 'precision-diagnostic-v2/result.json',
        'done': EVIDENCE / 'precision-diagnostic-v2/DONE.json',
        'rows': EVIDENCE / 'precision-diagnostic-v2/rows.jsonl',
        'exit': EVIDENCE / 'precision-diagnostic-v2-exit.json',
        'supervisor': EVIDENCE / 'precision-diagnostic-v2-supervisor.json',
        'token_audit': EVIDENCE / 'precision-diagnostic-v2-token-audit-v1.json',
    }
    require(iteration.get('parent_precision_diagnostic_sha256')
            == {name: sha(path) for name, path in diagnostic_paths.items()}, 'rank128 precision evidence differs')
    require(sha(diagnostic_paths['independent_audit']) == '043ee147b28961badc23077f273c26d157fe03bac9e0bf486c31bef9c14024fc'
            and sha(diagnostic_paths['token_audit']) == 'ded665ff91615a9bac9025c20e189e05e22aa01204757799a7266f4e553e6a3e',
            'rank128 independent precision evidence differs')
    diagnostic = read(diagnostic_paths['independent_audit'])
    require(diagnostic['validation_passed'] is True and diagnostic['request_count'] == 1280,
            'rank128 precision matrix was not validated')
    require(iteration.get('parent_precision_diagnostic_non_rescue') is True
            and all(not item['8192']['primary_accuracy_at_least_95pct']
                    for item in diagnostic['diagnostic_gates']['precision_candidates'].values()),
            'rank128 precision non-rescue decision differs')
    prepared = read(root / 'prepare/DONE.json')
    require(prepared['config_sha256'] == sha(root / 'config.json')
            and prepared['data_hash_manifest_sha256'] == sha(root / 'data/hashes.json')
            and prepared['parent_config_sha256'] == sha(parent / 'config.json')
            and prepared['parent_independent_audit_sha256'] == sha(parent_audit_path)
            and prepared['old_rank'] == 64 and prepared['new_rank'] == 128
            and prepared['gpu_used'] is False, 'rank128 prepare receipt differs')
    return iteration


def _require_rank_step0_proof(root):
    read, sha, require = contract.read, contract.sha, contract.require
    proof_path = root / 'train/step0-rank-equivalence.json'
    proof = read(proof_path)
    require(proof.get('schema_version') == 'scale72-rank128-step0-equivalence/v1'
            and proof.get('validation_passed') is True and proof.get('cpu_only') is True
            and proof.get('old_rank') == 64 and proof.get('new_rank') == 128,
            'rank128 initial-function proof differs')
    for field in ('static_and_affine_bit_identical', 'both_up_zero', 'prediction_bit_identical',
                  'all_floating_state_finite', 'full_affine_and_residual_trainability_unchanged'):
        require(proof.get(field) is True, 'rank128 initial-function property failed: ' + field)
    require(proof['prediction_max_abs_difference'] == 0 and proof['prediction_shape'] == [80, 3, 2048],
            'rank128 initial predictions differ')
    require(proof['script_sha256'] == sha(HERE / 'verify_rank128_step0_v2.py'),
            'rank128 proof script differs')
    require(proof.get('models_captures_or_evaluation_loaded') is False
            and proof.get('checkpoint_payloads_remain_in_place') is True
            and proof.get('prefill_source_sha256')
            == read(root / 'config.json')['source_code_sha256']['cross_family_prefill.py'],
            'rank128 proof scope/source differs')
    require(set(proof['checkpoint_sha256']) == set(proof['config_sha256'])
            == {'campaign-v7', 'campaign-v9'}, 'rank128 proof campaign set differs')
    for campaign in ('campaign-v7', 'campaign-v9'):
        path = EVIDENCE / campaign
        require(proof['checkpoint_sha256'][campaign] == read(path / 'train/DONE.json')['checkpoint_sha256']['step-00000.pt']
                and proof['config_sha256'][campaign] == sha(path / 'config.json'), 'rank128 proof payload differs')
    supervisor = read(EVIDENCE / f'{root.name}-supervisor.json')
    require(supervisor.get('runtime_repair') == read(root / 'iteration.json')['runtime_repair'],
            'rank128 supervisor runtime repair binding differs')
    receipt = supervisor['rank_step0_validation']
    require(receipt.get('exit_code') == 0 and receipt.get('artifact_sha256') == sha(proof_path),
            'rank128 proof supervisor binding differs')
    remote = Path('/home/ubuntu/cross-family-scale72-20261003')
    require(receipt.get('command') == [str(remote / 'runtime-v2/bin/python'), '-u',
            str(remote / 'src-v8/verify_rank128_step0_v2.py'), '--root', str(remote),
            '--output', str(remote / 'campaign-v9/train/step0-rank-equivalence.json')]
            and type(receipt.get('pid')) is int and receipt['pid'] > 0,
            'rank128 proof execution command differs')


def _require_residual_only_checkpoint_proof(root):
    read, sha, require = contract.read, contract.sha, contract.require
    proof_path = root / 'train/residual-only-checkpoint-proof.json'
    proof = read(proof_path)
    require(proof.get('schema_version') == 'scale72-residual-only-checkpoint-proof/v1'
            and proof.get('validation_passed') is True
            and proof.get('cpu_only') is True
            and proof.get('campaign') == 'campaign-v10',
            'residual-only checkpoint proof header differs')
    require(proof.get('step0_matches_v7_all_state') is True
            and proof.get('frozen_state_bit_identical_all_checkpoints') is True
            and proof.get('checkpoint_payloads_remain_in_place') is True
            and proof.get('models_captures_or_evaluation_loaded') is False,
            'residual-only checkpoint proof scope differs')
    require(proof.get('frozen_fields') == RESIDUAL_FROZEN_FIELDS,
            'residual-only frozen-state declaration differs')
    config_path, done_path = root / 'config.json', root / 'train/DONE.json'
    done = read(done_path)
    require(proof.get('config_sha256') == sha(config_path)
            and proof.get('train_done_sha256') == sha(done_path)
            and proof.get('checkpoint_sha256') == done.get('checkpoint_sha256'),
            'residual-only proof config/training binding differs')
    require(proof.get('script_sha256') == sha(HERE / 'verify_residual_only_v1.py'),
            'residual-only proof script differs')
    parent_step0 = EVIDENCE / 'campaign-v7/train/checkpoints/step-00000.pt'
    require(proof.get('parent_step0_sha256')
            == read(EVIDENCE / 'campaign-v7/train/DONE.json')['checkpoint_sha256']['step-00000.pt'],
            'residual-only parent step-zero binding differs')
    policy_hashes = proof.get('training_policy_sha256')
    require(policy_hashes == {
        stage: sha(root / stage / 'training-policy.json') for stage in ('smoke', 'train')
    }, 'residual-only training policy proof binding differs')
    for stage in ('smoke', 'train'):
        policy_path = root / stage / 'training-policy.json'
        policy = read(policy_path)
        require(policy == {
            'schema_version': 'scale72-mapper-training-policy/v1', 'stage': stage,
            'config_sha256': sha(config_path), **RESIDUAL_ONLY_POLICY,
            'parameter_counts': RESIDUAL_PARAMETER_COUNTS,
            'total_parameters': sum(RESIDUAL_PARAMETER_COUNTS.values()),
            'trainable_parameter_count': (
                RESIDUAL_PARAMETER_COUNTS['down'] + RESIDUAL_PARAMETER_COUNTS['up']),
            'frozen_parameter_count': (
                RESIDUAL_PARAMETER_COUNTS['weight'] + RESIDUAL_PARAMETER_COUNTS['bias']),
            'optimizer_parameter_count': (
                RESIDUAL_PARAMETER_COUNTS['down'] + RESIDUAL_PARAMETER_COUNTS['up']),
        }, 'residual-only mapper training policy differs: ' + stage)
        require(read(root / stage / 'DONE.json').get('training_policy_sha256') == sha(policy_path),
                'residual-only stage does not bind training policy: ' + stage)
    reports = proof.get('checkpoints')
    require(isinstance(reports, list)
            and [row.get('step') for row in reports] == list(RESIDUAL_STEPS),
            'residual-only checkpoint proof schedule differs')
    for row in reports:
        require(row.get('frozen_state_bit_identical') is True
                and row.get('all_floating_state_finite') is True,
                'residual-only checkpoint state validation failed')
        expected_changed = [] if row['step'] == 0 else ['down', 'up']
        require(row.get('changed_residual_parameters') == expected_changed,
                'residual-only changed parameter set differs')
    supervisor = read(EVIDENCE / f'{root.name}-supervisor.json')
    receipt = supervisor.get('residual_only_validation')
    remote = Path('/home/ubuntu/cross-family-scale72-20261003')
    require(isinstance(receipt, dict) and receipt.get('exit_code') == 0
            and receipt.get('artifact_sha256') == sha(proof_path)
            and type(receipt.get('pid')) is int and receipt['pid'] > 0,
            'residual-only proof supervisor receipt differs')
    require(receipt.get('command') == [str(remote / 'runtime-v2/bin/python'), '-u',
            str(remote / 'src-v9/verify_residual_only_v1.py'), '--root', str(remote),
            '--output', str(remote / 'campaign-v10/train/residual-only-checkpoint-proof.json')],
            'residual-only proof execution command differs')
    require(parent_step0.name == 'step-00000.pt', 'residual-only parent checkpoint path differs')
    return proof


def _development_audit_paths(campaign):
    name = campaign.name
    return {
        'config': campaign / 'config.json',
        'development_exit': EVIDENCE / f'{name}-development-exit.json',
        'iteration': campaign / 'iteration.json',
        'paired_cases': campaign / 'development/paired-cases.json',
        'paired_rows': campaign / 'development/paired-rows.jsonl',
        'paired_summary': campaign / 'development/paired-summary.json',
        'prepare_done': campaign / 'prepare/DONE.json',
        'selection': campaign / 'development/selection.json',
        'supervisor_receipt': EVIDENCE / f'{name}-supervisor.json',
        'tokenizer_audit': EVIDENCE / f'{name}-development-tokenizer-audit.json',
        'verdict': campaign / 'development/REJECTED.json',
    }


def _require_residual_parent_audit(campaign, audit_path, expected_sha, iteration, prefix):
    read, sha, require = contract.read, contract.sha, contract.require
    require(sha(audit_path) == expected_sha, prefix + ' independent audit differs')
    audit = read(audit_path)
    require(audit.get('schema_version') == 'independent-scale72-development-validation/v1'
            and audit.get('campaign') == campaign.name
            and audit.get('protocol_valid') is True
            and audit.get('scientific_acceptance_passed') is False
            and audit.get('driver_accepted') is False
            and audit.get('verdict') == 'REJECTED.json', prefix + ' rejection audit differs')
    require(not (campaign / 'final').exists()
            and read(campaign / 'development/REJECTED.json').get('final_has_not_run') is True,
            prefix + ' final-data boundary differs')
    paths = _development_audit_paths(campaign)
    require(set(audit.get('artifact_sha256', {})) == set(paths) | {'validator'},
            prefix + ' development artifact set differs')
    for name, path in paths.items():
        require(audit['artifact_sha256'][name] == sha(path),
                prefix + ' development artifact differs: ' + name)
    selection = audit.get('selection_artifact_sha256')
    require(isinstance(selection, dict) and all(
        Path(name).name == name and sha(campaign / 'development' / name) == digest
        for name, digest in selection.items()), prefix + ' selection artifacts differ')
    require(iteration.get(prefix + '_development_artifact_sha256') == audit['artifact_sha256']
            and iteration.get(prefix + '_selection_artifact_sha256') == selection,
            prefix + ' iteration audit maps differ')
    return audit


def _require_residual_only_iteration(root, config):
    read, sha, require = contract.read, contract.sha, contract.require
    require(root.name == 'campaign-v10', 'residual-only campaign differs')
    iteration = read(root / 'iteration.json')
    require(iteration.get('schema_version') == 'scale72-residual-only/v1'
            and iteration.get('parent_campaign') == 'campaign-v7'
            and iteration.get('comparison_campaign') == 'campaign-v9',
            'residual-only lineage differs')
    parent, comparison = EVIDENCE / 'campaign-v7', EVIDENCE / 'campaign-v9'
    old, compared = read(parent / 'config.json'), read(comparison / 'config.json')
    _require_lower_lr_iteration(parent, old)
    _require_rank128_iteration(comparison, compared)
    parent_audit = _require_residual_parent_audit(
        parent, EVIDENCE / 'independent-development-validation-v7.json',
        'be4d1a504667c37b197861a5d3b5d0e4d8d2aa7e42365c2b7260607a60ae54f9',
        iteration, 'parent_v7')
    comparison_audit = _require_residual_parent_audit(
        comparison, EVIDENCE / 'independent-development-validation-v9.json',
        '5e5e282b73b9a641c1466d9e944a7500ad5a82e0c4bcc7516f720559292a44c6',
        iteration, 'comparison_v9')
    require(iteration.get('parent_v7_independent_audit_sha256')
            == sha(EVIDENCE / 'independent-development-validation-v7.json')
            and iteration.get('comparison_v9_independent_audit_sha256')
            == sha(EVIDENCE / 'independent-development-validation-v9.json'),
            'residual-only parent audit hashes differ')
    drift_path = EVIDENCE / 'mapper-drift-diagnostic-v1-independent-validation.json'
    require(sha(drift_path) == 'cbed8968fe6671fe5c1028cbeae224096ef9d41871d028e49a61b21ef9c5b9b8'
            == iteration.get('mapper_drift_diagnostic_sha256'),
            'residual-only mapper-drift audit differs')
    drift = read(drift_path)
    require(drift.get('schema_version') == 'scale72-mapper-drift-independent-validation/v1'
            and drift.get('valid') is True and all(drift.get('checks', {}).values())
            and drift.get('scope', {}).get('analytical_parameters_only') is True
            and drift['scope'].get('evaluation_or_final_data_accessed') is False,
            'residual-only mapper-drift evidence is invalid')
    for name, expected in drift['artifact_sha256'].items():
        path = Path(name)
        require(not path.is_absolute() and '..' not in path.parts
                and path.as_posix() == name and sha(EVIDENCE / path) == expected,
                'residual-only mapper-drift artifact differs: ' + name)
    require(set(config) == set(old) | {'mapper_training_policy'},
            'residual-only config keys differ')
    for key, value in old.items():
        if key not in {'excluded_identities', 'source_code_sha256'}:
            require(config.get(key) == value, 'residual-only undeclared config change: ' + key)
    require(config.get('mapper_training_policy') == iteration.get('mapper_training_policy')
            == RESIDUAL_ONLY_POLICY, 'residual-only mapper policy differs')
    require(old['rank'] == config['rank'] == iteration.get('old_rank')
            == iteration.get('new_rank') == 64
            and old['lr'] == config['lr'] == iteration.get('lr_unchanged') == 7.5e-6,
            'residual-only rank or learning rate differs')
    require(config['excluded_identities']['sha256'] == old['excluded_identities']['sha256']
            and Path(config['excluded_identities']['path']).parent.name == 'src-v9',
            'residual-only exclusions differ')
    old_source, new_source = old['source_code_sha256'], config['source_code_sha256']
    require(set(old_source) == set(new_source)
            and iteration.get('changed_source_modules') == ['cross_family_scale72.py']
            and new_source['cross_family_scale72.py'] != old_source['cross_family_scale72.py'],
            'residual-only source delta differs')
    for name, value in old_source.items():
        if name != 'cross_family_scale72.py':
            require(new_source[name] == value, 'residual-only unrelated source changed: ' + name)
    manifest_path = HERE / 'deployment-manifest-v9.json'
    manifest = read(manifest_path)
    require(manifest.get('version') == 'src-v9'
            and iteration.get('source_manifest_sha256') == sha(manifest_path),
            'residual-only source manifest binding differs')
    for name, expected in new_source.items():
        require(manifest['files'].get(
            'research/router/research/real_kv_transfer/' + name) == expected,
            'residual-only deployed source differs: ' + name)
    require(iteration.get('old_driver_sha256') == old_source['cross_family_scale72.py']
            and iteration.get('new_driver_sha256') == new_source['cross_family_scale72.py'],
            'residual-only driver hash declaration differs')
    names = ['train.json', 'dev.json', 'test.json', 'warmup.json', 'final.json']
    old_data, new_data = read(parent / 'data/hashes.json'), read(root / 'data/hashes.json')
    require(iteration.get('parent_data_hashes') == old_data == new_data
            == iteration.get('new_data_hashes')
            and iteration.get('evaluation_data_byte_identical') == names,
            'residual-only data declaration differs')
    for name in names:
        require(sha(parent / 'data' / name) == old_data[name] == sha(root / 'data' / name),
                'residual-only data changed: ' + name)
    for field, path in {
        'parent_config_sha256': parent / 'config.json',
        'comparison_config_sha256': comparison / 'config.json',
        'new_config_sha256': root / 'config.json',
        'new_prepare_done_sha256': root / 'prepare/DONE.json',
    }.items():
        require(iteration.get(field) == sha(path), 'residual-only binding differs: ' + field)
    parent_iteration = read(parent / 'iteration.json')
    for field in ('parent_prefill_source_sha256',
                  'parent_ridge_diagnostic_independent_audit_sha256',
                  'parent_ridge_diagnostic_result_sha256',
                  'parent_ridge_diagnostic_done_sha256',
                  'parent_ridge_diagnostic_supervisor_sha256',
                  'parent_ridge_diagnostic_exit_sha256'):
        require(iteration.get(field) == parent_iteration.get(field),
                'residual-only inherited ridge binding differs: ' + field)
    require(iteration.get('scientific_change')
            == 'mapper training from full affine+residual to residual-only; all other protocol fields unchanged'
            and iteration.get('training_initialization')
            == 'fresh ridge fit, captures, and AdamW; no inherited stages or checkpoints'
            and iteration.get('inherited_stages') == []
            and iteration.get('new_stages') == ['smoke', 'train', 'development', 'final']
            and iteration.get('final_has_not_run') is True,
            'residual-only stage/change declaration differs')
    prepared = read(root / 'prepare/DONE.json')
    require(prepared.get('config_sha256') == sha(root / 'config.json')
            and prepared.get('data_hash_manifest_sha256') == sha(root / 'data/hashes.json')
            and prepared.get('parent_config_sha256') == sha(parent / 'config.json')
            and prepared.get('mapper_training_policy') == RESIDUAL_ONLY_POLICY
            and prepared.get('old_rank') == prepared.get('new_rank') == 64
            and prepared.get('lr_unchanged') == 7.5e-6
            and prepared.get('parent_v7_independent_audit_sha256')
            == iteration.get('parent_v7_independent_audit_sha256')
            and prepared.get('comparison_v9_independent_audit_sha256')
            == iteration.get('comparison_v9_independent_audit_sha256')
            and prepared.get('mapper_drift_diagnostic_sha256')
            == iteration.get('mapper_drift_diagnostic_sha256')
            and prepared.get('gpu_used') is False,
            'residual-only preparation receipt differs')
    require(parent_audit['campaign'] == 'campaign-v7'
            and comparison_audit['campaign'] == 'campaign-v9',
            'residual-only parent campaign audits differ')
    return iteration


def _require_residual_two_pass_checkpoint_proof(root):
    read, sha, require = contract.read, contract.sha, contract.require
    proof_path = root / 'train/residual-two-pass-checkpoint-proof.json'
    proof = read(proof_path)
    require(root.name == proof.get('campaign') == 'campaign-v11'
            and proof.get('parent_campaign') == 'campaign-v10'
            and proof.get('schema_version') == 'scale72-residual-two-pass-checkpoint-proof/v1'
            and proof.get('validation_passed') is True and proof.get('cpu_only') is True,
            'two-pass proof header differs')
    for field in ('step0_matches_v10_all_state', 'step512_matches_v10_all_state',
                  'first_pass_case_order_matches_v10', 'each_training_case_visited_twice',
                  'frozen_state_bit_identical_all_checkpoints', 'all_floating_state_finite',
                  'checkpoint_payloads_remain_in_place'):
        require(proof.get(field) is True, 'two-pass proof failed: ' + field)
    require(proof.get('models_captures_or_evaluation_loaded') is False
            and proof.get('training_updates') == 1024
            and proof.get('checkpoint_steps') == list(TWO_PASS_STEPS)
            and proof.get('frozen_fields') == RESIDUAL_FROZEN_FIELDS
            and proof.get('parameter_counts') == RESIDUAL_PARAMETER_COUNTS,
            'two-pass proof scope or parameter geometry differs')
    config = read(root / 'config.json')
    done = read(root / 'train/DONE.json')
    parent = EVIDENCE / 'campaign-v10'
    parent_done = read(parent / 'train/DONE.json')
    for field, path in {
        'config_sha256': root / 'config.json',
        'train_done_sha256': root / 'train/DONE.json',
        'parent_train_done_sha256': parent / 'train/DONE.json',
        'source_manifest_sha256': HERE / 'deployment-manifest-v10.json',
        'script_sha256': HERE / 'verify_residual_two_pass_v1.py',
    }.items():
        require(proof.get(field) == sha(path), 'two-pass proof binding differs: ' + field)
    _require_training_checkpoints(done, config)
    require(proof.get('checkpoint_sha256') == done['checkpoint_sha256']
            and proof.get('parent_checkpoint_sha256') == {
                name: parent_done['checkpoint_sha256'][name]
                for name in ('step-00000.pt', 'step-00512.pt')},
            'two-pass proof payload hashes differ')
    require(proof.get('training_policy_sha256') == {
        stage: sha(root / stage / 'training-policy.json') for stage in ('smoke', 'train')},
        'two-pass policy hash binding differs')
    for stage in ('smoke', 'train'):
        path = root / stage / 'training-policy.json'
        residual_count = RESIDUAL_PARAMETER_COUNTS['down'] + RESIDUAL_PARAMETER_COUNTS['up']
        require(read(path) == {
            'schema_version': 'scale72-mapper-training-policy/v1', 'stage': stage,
            'config_sha256': sha(root / 'config.json'), **RESIDUAL_ONLY_POLICY,
            'parameter_counts': RESIDUAL_PARAMETER_COUNTS,
            'total_parameters': sum(RESIDUAL_PARAMETER_COUNTS.values()),
            'trainable_parameter_count': residual_count,
            'frozen_parameter_count': RESIDUAL_PARAMETER_COUNTS['weight'] + RESIDUAL_PARAMETER_COUNTS['bias'],
            'optimizer_parameter_count': residual_count,
        }, 'two-pass exact policy differs: ' + stage)
        require(read(root / stage / 'DONE.json').get('training_policy_sha256') == sha(path),
                'two-pass stage policy binding differs: ' + stage)
    reports = proof.get('checkpoints')
    require(isinstance(reports, list) and [row.get('step') for row in reports] == list(TWO_PASS_STEPS),
            'two-pass proof checkpoint schedule differs')
    for row in reports:
        require(row.get('frozen_state_bit_identical') is True
                and row.get('all_floating_state_finite') is True
                and row.get('changed_residual_parameters') == ([] if row['step'] == 0 else ['down', 'up']),
                'two-pass checkpoint state proof failed')
    events = [row for row in contract.jsonl(root / 'events.jsonl') if row.get('stage') == 'training']
    parent_events = [row for row in contract.jsonl(parent / 'events.jsonl') if row.get('stage') == 'training']
    ids = [row['case_id'] for row in events]
    case_ids = [row['id'] for row in read(root / 'data/train.json')]
    require(len(events) == 1024 and len(parent_events) == len(case_ids) == 512
            and ids[:512] == [row['case_id'] for row in parent_events]
            and Counter(ids) == Counter({case_id: 2 for case_id in case_ids}),
            'two-pass event coverage or parent order differs')
    rng, expected = random.Random(config['seed'] + 100), []
    for _ in range(2):
        order = list(range(512))
        rng.shuffle(order)
        expected.extend(case_ids[index] for index in reversed(order))
    require(ids == expected, 'two-pass deterministic order differs')

    def order_hash(values):
        return hashlib.sha256(json.dumps(values, sort_keys=True, separators=(',', ':')).encode()).hexdigest()

    require(proof.get('training_order') == {
        'candidate_training_events': 1024, 'parent_training_events': 512,
        'distinct_training_cases': 512, 'visits_per_case': 2,
        'first_pass_case_order_sha256': order_hash(ids[:512]),
        'second_pass_case_order_sha256': order_hash(ids[512:]),
        'full_case_order_sha256': order_hash(ids),
        'first_pass_matches_v10': True,
        'deterministic_two_pass_order_matches_config_seed': True,
        'all_training_metrics_finite': True,
    }, 'two-pass order proof differs from raw events')
    receipt = read(EVIDENCE / f'{root.name}-supervisor.json').get('residual_two_pass_validation')
    remote = Path('/home/ubuntu/cross-family-scale72-20261003')
    require(isinstance(receipt, dict) and receipt.get('exit_code') == 0
            and receipt.get('artifact_sha256') == sha(proof_path)
            and type(receipt.get('pid')) is int and receipt['pid'] > 0
            and receipt.get('command') == [str(remote / 'runtime-v2/bin/python'), '-u',
                str(remote / 'src-v10/verify_residual_two_pass_v1.py'), '--root', str(remote),
                '--output', str(remote / 'campaign-v11/train/residual-two-pass-checkpoint-proof.json')],
            'two-pass proof supervisor receipt differs')
    return proof


def _require_residual_two_pass_iteration(root, config):
    read, sha, require = contract.read, contract.sha, contract.require
    require(root.name == 'campaign-v11', 'two-pass campaign differs')
    iteration = read(root / 'iteration.json')
    parent = EVIDENCE / 'campaign-v10'
    old = read(parent / 'config.json')
    _require_residual_only_iteration(parent, old)
    _require_residual_only_checkpoint_proof(parent)
    require(iteration.get('schema_version') == TWO_PASS_SCHEMA
            and iteration.get('parent_campaign') == 'campaign-v10',
            'two-pass lineage differs')
    audit_path = EVIDENCE / 'independent-development-validation-v10.json'
    audit_sha = '25c55a7d76d1f96684fb019798fe6964a61db1e2df8edc68641da0f3a0cda51d'
    _require_residual_parent_audit(parent, audit_path, audit_sha, iteration, 'parent_v10')
    require(iteration.get('parent_v10_independent_audit_sha256') == audit_sha,
            'two-pass parent rejection differs')
    for field, path in {
        'parent_v10_residual_only_proof_sha256': parent / 'train/residual-only-checkpoint-proof.json',
        'parent_v10_train_done_sha256': parent / 'train/DONE.json',
        'parent_v10_capture_manifest_sha256': parent / 'train/capture-manifest.json',
    }.items():
        require(iteration.get(field) == sha(path), 'two-pass parent binding differs: ' + field)
    require(iteration.get('parent_v10_selected_checkpoint_sha256')
            == read(parent / 'development/selection.json')['checkpoint_sha256'],
            'two-pass parent selection differs')
    require(set(config) == set(old), 'two-pass configuration keys differ')
    for key, value in old.items():
        if key not in {'steps', 'source_code_sha256', 'excluded_identities'}:
            require(config.get(key) == value, 'two-pass undeclared change: ' + key)
    require(old['steps'] == iteration.get('old_steps') == 512
            and config['steps'] == iteration.get('new_steps') == 1024
            and iteration.get('training_case_visits') == 2
            and iteration.get('checkpoint_steps') == list(TWO_PASS_STEPS),
            'two-pass training budget or checkpoint cadence differs')
    require(old['rank'] == config['rank'] == iteration.get('rank_unchanged') == 64
            and old['lr'] == config['lr'] == iteration.get('lr_unchanged') == 7.5e-6
            and config['mapper_training_policy'] == iteration.get('mapper_training_policy')
            == RESIDUAL_ONLY_POLICY, 'two-pass mapper policy differs')
    require(config['excluded_identities']['sha256'] == old['excluded_identities']['sha256']
            and Path(config['excluded_identities']['path']).parent.name == 'src-v10',
            'two-pass exclusions differ')
    old_source, new_source = old['source_code_sha256'], config['source_code_sha256']
    require(set(old_source) == set(new_source)
            and iteration.get('changed_source_modules') == ['cross_family_scale72.py']
            and new_source['cross_family_scale72.py'] != old_source['cross_family_scale72.py'],
            'two-pass source delta differs')
    for name, expected in old_source.items():
        if name != 'cross_family_scale72.py':
            require(new_source[name] == expected, 'two-pass unrelated source changed: ' + name)
    manifest_path = HERE / 'deployment-manifest-v10.json'
    manifest = read(manifest_path)
    require(manifest.get('version') == 'src-v10'
            and iteration.get('source_manifest_sha256') == sha(manifest_path),
            'two-pass manifest binding differs')
    for name, expected in new_source.items():
        require(manifest['files'].get('research/router/research/real_kv_transfer/' + name)
                == expected, 'two-pass deployed source differs: ' + name)
    require(iteration.get('old_driver_sha256') == old_source['cross_family_scale72.py']
            and iteration.get('new_driver_sha256') == new_source['cross_family_scale72.py'],
            'two-pass driver hash declaration differs')
    names = ['train.json', 'dev.json', 'test.json', 'warmup.json', 'final.json']
    old_data, new_data = read(parent / 'data/hashes.json'), read(root / 'data/hashes.json')
    require(old_data == new_data == iteration.get('parent_data_hashes')
            == iteration.get('new_data_hashes')
            and iteration.get('evaluation_data_byte_identical') == names,
            'two-pass data declaration differs')
    for name in names:
        require(sha(parent / 'data' / name) == old_data[name] == sha(root / 'data' / name),
                'two-pass frozen data changed: ' + name)
    for field, path in {
        'parent_config_sha256': parent / 'config.json',
        'new_config_sha256': root / 'config.json',
        'new_prepare_done_sha256': root / 'prepare/DONE.json',
    }.items():
        require(iteration.get(field) == sha(path), 'two-pass binding differs: ' + field)
    parent_iteration = read(parent / 'iteration.json')
    for field in ('parent_prefill_source_sha256',
                  'parent_ridge_diagnostic_independent_audit_sha256',
                  'parent_ridge_diagnostic_result_sha256',
                  'parent_ridge_diagnostic_done_sha256',
                  'parent_ridge_diagnostic_supervisor_sha256',
                  'parent_ridge_diagnostic_exit_sha256'):
        require(iteration.get(field) == parent_iteration.get(field),
                'two-pass inherited ridge binding differs: ' + field)
    require(iteration.get('scientific_change')
            == 'training steps 512 to 1024; all other protocol fields unchanged'
            and iteration.get('training_initialization')
            == 'fresh ridge fit, captures, and AdamW; no inherited stages or checkpoints'
            and iteration.get('inherited_stages') == []
            and iteration.get('new_stages') == ['smoke', 'train', 'development', 'final']
            and iteration.get('final_has_not_run') is True,
            'two-pass stage declarations differ')
    prepared = read(root / 'prepare/DONE.json')
    require(prepared.get('config_sha256') == sha(root / 'config.json')
            and prepared.get('data_hash_manifest_sha256') == sha(root / 'data/hashes.json')
            and prepared.get('parent_config_sha256') == sha(parent / 'config.json')
            and prepared.get('mapper_training_policy') == RESIDUAL_ONLY_POLICY
            and prepared.get('old_steps') == 512 and prepared.get('new_steps') == 1024
            and prepared.get('rank_unchanged') == 64
            and prepared.get('lr_unchanged') == 7.5e-6
            and prepared.get('parent_v10_independent_audit_sha256') == audit_sha
            and prepared.get('gpu_used') is False,
            'two-pass preparation receipt differs')
    return iteration


def _iteration_source_version(iteration):
    schema = iteration.get('schema_version')
    if schema == 'scale72-broader-training/v1':
        return 'src-v3'
    if schema == 'scale72-paired-training/v1':
        return 'src-v4'
    if schema == 'scale72-fp64-ridge/v1':
        return 'src-v5'
    if schema == 'scale72-lower-lr/v1':
        return 'src-v6'
    if schema == 'scale72-rank128/v1':
        return 'src-v8'
    if schema == 'scale72-residual-only/v1':
        return 'src-v9'
    if schema == TWO_PASS_SCHEMA:
        return 'src-v10'
    raise ValueError('unknown iteration schema')


def _require_iteration(root, config):
    schema = contract.read(root / 'iteration.json').get('schema_version')
    if schema == 'scale72-broader-training/v1':
        return _require_broader_iteration(root, config)
    if schema == 'scale72-paired-training/v1':
        return _require_paired_iteration(root, config)
    if schema == 'scale72-fp64-ridge/v1':
        return _require_fp64_iteration(root, config)
    if schema == 'scale72-lower-lr/v1':
        return _require_lower_lr_iteration(root, config)
    if schema == 'scale72-rank128/v1':
        return _require_rank128_iteration(root, config)
    if schema == 'scale72-residual-only/v1':
        return _require_residual_only_iteration(root, config)
    if schema == TWO_PASS_SCHEMA:
        return _require_residual_two_pass_iteration(root, config)
    contract.require(False, 'unknown iteration schema')


def audit(root):
    read, sha, require = contract.read, contract.sha, contract.require
    config = read(root / 'config.json')
    require(not ((root / 'recovery.json').is_file() and (root / 'iteration.json').is_file()),
            'campaign cannot be both a recovery and iteration')
    recovery = _require_recovery(root, config) if (root / 'recovery.json').is_file() else None
    iteration = _require_iteration(root, config) if (root / 'iteration.json').is_file() else None
    done = read(root / 'final/DONE.json')
    accepted = read(root / 'development/ACCEPTED.json')
    prepared = read(root / 'prepare/DONE.json')
    selection = read(root / 'development/selection.json')
    models = read(root / 'train/models.json')
    receipt_path, receipt = _require_remote_provenance(root, config, models, recovery, iteration)
    require(done['evaluation_completed'] is True, 'final is incomplete')
    require(accepted['accepted'] is True, 'development was not accepted')
    require(done['selection'] == selection == accepted['selection'], 'checkpoint selection differs across stages')
    train_done = read(root / 'train/DONE.json')
    _require_training_checkpoints(train_done, config)
    _require_paired_training_context(root, config)
    _require_selection(selection, train_done)
    _require_selection_raw_rows(root, selection, train_done)
    checkpoint_sha = selection['checkpoint_sha256']
    if recovery is not None:
        require(checkpoint_sha == recovery['parent_selected_checkpoint_sha256'],
                'recovery selected checkpoint differs from parent selection')
    require(done['checkpoint_sha256'] == checkpoint_sha, 'quality and timing checkpoint differ')
    require(checkpoint_sha in train_done['checkpoint_sha256'].values(),
            'selected checkpoint not bound to completed training')
    require(prepared['config_sha256'] == sha(root / 'config.json'), 'frozen config hash mismatch')
    require(prepared['data_hash_manifest_sha256'] == sha(root / 'data/hashes.json'),
            'frozen data manifest changed')
    for name, expected in read(root / 'data/hashes.json').items():
        require(sha(root / 'data' / name) == expected, 'frozen data changed: ' + name)
    expected_rank = 128 if iteration and iteration['schema_version'] == 'scale72-rank128/v1' else 64
    require(config['target_layer_chunk_size'] == 8 and config['rank'] == expected_rank,
            'mapper architecture/runtime changed')
    if expected_rank == 128:
        _require_rank_step0_proof(root)
    if iteration and iteration['schema_version'] == 'scale72-residual-only/v1':
        _require_residual_only_checkpoint_proof(root)
    expected_budget = 1024 if iteration and iteration['schema_version'] == TWO_PASS_SCHEMA else 512
    require(config['steps'] == expected_budget, 'unexpected training budget')
    if expected_budget == 1024:
        _require_residual_two_pass_checkpoint_proof(root)
    require(config['final_lengths'] == list(contract.LENGTHS), 'wrong evaluation lengths')
    expected_layers = [1] * 27 + [2] * 27 + [3] * 26
    mapping = config['target_device_map']
    require([mapping[f'model.layers.{i}'] for i in range(80)] == expected_layers,
            'wrong receiver placement')
    require(mapping['model.embed_tokens'] == 1 and mapping['model.norm'] == mapping['lm_head'] == 3,
            'wrong receiver boundary placement')
    require(models['source_frozen'] and models['target_frozen'], 'language models were not frozen')
    require(models['target_device_map'] == mapping, 'observed model device map differs')
    placement = read(root / 'smoke/placement.json')
    require(placement['target_layer_devices'] == ['cuda:' + str(i) for i in expected_layers],
            'actual layer devices differ from frozen placement')
    require(placement['source_input_device'] == 'cuda:0' and placement['mapper_devices'] == ['cuda:0'],
            'source/mapper placement mismatch')
    excluded = set(read(HERE / 'historical-excluded-identities.json'))
    require(len(excluded) == 1004 and sha(HERE / 'historical-excluded-identities.json')
            == prepared['excluded_identities_sha256'], 'historical exclusion binding differs')
    owners = {}
    for split in ('train', 'dev', 'test', 'warmup'):
        for case in read(root / 'data' / (split + '.json')):
            for field in ('prefix', 'wrong_prefix'):
                identity = identity_hash(case[field])
                require(identity not in excluded, 'historical identity reused')
                require(identity not in owners or owners[identity] == split, 'cross-split identity leak')
                owners[identity] = split

    development_cases = read(root / 'development/paired-cases.json')
    require(len(development_cases) == 256 and Counter(case['bucket'] for case in development_cases)
            == Counter({length: 64 for length in contract.LENGTHS}),
            'development case cardinality differs')
    _require_shared_bases(development_cases, expected_bases=8,
                          cases_per_base_per_bucket=8, label='development')
    for case in development_cases:
        for field in ('prefix', 'wrong_prefix'):
            require(owners.get(identity_hash(case[field])) == 'dev',
                    'development identity outside frozen dev split')

    cases = read(root / 'data/final.json')
    require(len(cases) == 256, 'final case count differs')
    _require_shared_bases(cases, expected_bases=64,
                          cases_per_base_per_bucket=1, label='final')
    for case in cases:
        for field in ('prefix', 'wrong_prefix'):
            require(owners.get(identity_hash(case[field])) == 'test',
                    'final identity outside frozen test split')
    for length in contract.LENGTHS:
        bucket = [case for case in cases if case['bucket'] == length]
        require(len(bucket) == 64 and len({identity_hash(case['prefix']) for case in bucket}) == 64,
                'wrong per-length final fact count')

    setattr(contract, 'CHECKPOINT', checkpoint_sha)
    development_rows = contract.jsonl(root / 'development/paired-rows.jsonl')
    development_indexed = contract.check_rows(
        development_rows, development_cases, stage='development', controls=True
    )
    development_metrics = _metrics(
        development_rows, development_cases, development_indexed, bootstrap=False
    )
    development_summary = read(root / 'development/paired-summary.json')
    _require_summary(development_summary, development_metrics, development_rows,
                     development_cases, development_indexed, label='development')
    development_gates = _acceptance_gates(
        development_metrics, development_rows, development_cases, development_indexed,
        development_policy=bool(config.get('development_control_policy')),
    )
    require(accepted.get('paired_gates') == development_summary['gates'],
            'development acceptance paired gates differ from raw summary')
    require(accepted.get('acceptance_gates') == development_gates,
            'development acceptance gates differ from independently checked rows')
    require(accepted.get('failed_gates') == sorted(name for name, passed in development_gates.items()
                                                    if not passed),
            'development failed-gate list differs')
    require(accepted.get('accepted') == all(development_gates.values()),
            'development accepted flag differs from recomputed gates')
    require(accepted.get('final_has_not_run') is True,
            'development acceptance was not recorded before final evaluation')

    rows = contract.jsonl(root / 'final/rows.jsonl')
    for name, path in [('rows', root / 'final/rows.jsonl'), ('summary', root / 'final/summary.json'),
                       ('cases', root / 'data/final.json')]:
        require(done['artifact_sha256'][name] == sha(path),
                'final artifact hash mismatch: ' + name)
    indexed = contract.check_rows(rows, cases, stage='fresh_final', controls=True)
    metrics = _metrics(rows, cases, indexed, bootstrap=True)
    final_summary = read(root / 'final/summary.json')
    _require_summary(final_summary, metrics, rows, cases, indexed, label='final')
    final_gates = _acceptance_gates(metrics, rows, cases, indexed, development_policy=False)
    quality_passed = all(final_gates.values())
    speed_passed = final_gates['sparse_8k_paired_savings_positive']
    require(done['runtime_gates'] == final_summary['gates'], 'final runtime gates differ from raw summary')
    require(done['quality_gates'] == final_gates, 'final quality gates differ from independently checked rows')
    require(done['failed_quality_gates'] == sorted(name for name, passed in final_gates.items()
                                                   if not passed),
            'final failed-gate list differs')
    require(done['quality_passed'] == quality_passed and done['quality_failed'] == (not quality_passed),
            'reported acceptance differs from independent result')
    return {'validation_passed': True, 'quality_acceptance_passed': quality_passed,
            'speed_acceptance_passed': speed_passed, 'success': quality_passed,
            'checkpoint_sha256': checkpoint_sha, 'raw_rows': len(rows), 'metrics': metrics,
            'raw_rows_sha256': sha(root / 'final/rows.jsonl'),
            'reviewed_contract_sha256': sha(CONTRACT_PATH),
            'supervisor_receipt': str(receipt_path),
            'supervisor_receipt_sha256': sha(receipt_path),
            'source_manifest_sha256': receipt['source_manifest_sha256'],
            'scope': 'synthetic recall; 2K-8K extrapolate beyond 1K training'}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('campaign', type=Path)
    parser.add_argument('--output', type=Path, default=HERE / 'independent-final-validation.json')
    args = parser.parse_args()
    result = audit(args.campaign)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({key: result[key] for key in (
        'validation_passed', 'quality_acceptance_passed', 'speed_acceptance_passed', 'raw_rows'
    )}))


if __name__ == '__main__':
    main()
