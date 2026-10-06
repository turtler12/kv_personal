from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import random
import sys
from types import SimpleNamespace
from typing import Any

import pytest

B = Path(__file__).parent


def load(name: str) -> Any:
    path = B / name
    spec = importlib.util.spec_from_file_location('test_' + path.stem, path)
    assert spec and spec.loader
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


def module() -> Any:
    return load('audit_expanded_facts_preparation_v1.py')


def digest(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def registry_fixture() -> tuple[dict[str, list[dict[str, Any]]], list[str]]:
    splits = {}
    for split, count in {'train': 128, 'dev': 16, 'test': 64, 'warmup': 4}.items():
        splits[split] = [{'base_id': f'{split}-{i}', 'id': f'{split}-{i}-{bucket}', 'bucket': bucket,
                          'original_identity': digest(f'{split}-{i}-original'),
                          'wrong_identity': digest(f'{split}-{i}-wrong'), 'prefix': 'DO NOT INSPECT',
                          'answer': 'DO NOT INSPECT'} for i in range(count) for bucket in (128, 256, 512, 1024)]
    return splits, [digest('historical' + str(i)) for i in range(1004)]


def additions() -> list[dict[str, Any]]:
    value = module()
    rows = []
    for i in range(384):
        prefix = '\n'.join(f'The n{i}_{j} box is c{j}.' for j in range(8)) + '\n'
        wrong = prefix.replace('box is c0.', 'box is temp.').replace('box is c1.', 'box is c0.').replace('box is temp.', 'box is c1.')
        rows.append({'base_id': f'new-{i:03d}', 'id': f'new-{i:03d}', 'prefix': prefix, 'wrong_prefix': wrong,
            'original_identity': hashlib.sha256(json.dumps(sorted(value.FACT.findall(prefix))).encode()).hexdigest(),
            'wrong_identity': hashlib.sha256(json.dumps(sorted(value.FACT.findall(wrong))).encode()).hexdigest()})
    return rows


def test_contract_matches_producer_without_delegating_scientific_checks():
    value, producer = module(), load('prepare_expanded_facts_v1.py')
    for name in ('INPUT_SHA256', 'ARTIFACTS', 'COUNTS', 'SOURCE_FILES', 'GENERATION', 'PLAN_SHA256'):
        assert getattr(value, name) == getattr(producer, name)
    assert value.sha(B / 'dev-next-iteration-analysis-v15.md') == value.PLAN_SHA256
    assert value.sha(B / 'build_training_identity_registry_v1.py') == value.REGISTRY_HELPER_SHA256
    assert value.sha(B / 'audit_hardest_record_color_preparation_v1.py') == value.LEGACY_AUDITOR_SHA256
    source = (B / 'audit_expanded_facts_preparation_v1.py').read_text()
    assert 'producer.reconstruct' not in source and 'load_legacy(' not in source


def test_registry_projection_matches_bound_helper_and_ignores_text():
    value, helper = module(), load('build_training_identity_registry_v1.py')
    splits, historical = registry_fixture()
    expected, _ = helper.project_identities(splits, historical)
    assert value.project_stored_identities(splits, historical) == expected
    assert len(expected) == 1428
    for rows in splits.values():
        for row in rows:
            row['prefix'] = {'unserializable': object()}
            row['answer'] = object()
    assert value.project_stored_identities(splits, historical) == expected


@pytest.mark.parametrize('mutation', ['missing_split', 'row_count', 'duplicate_id', 'bucket', 'bucket_bool',
    'identity_across_buckets', 'identity_across_bases', 'identity_invalid', 'same_pair', 'historical_overlap', 'historical_duplicate'])
def test_registry_projection_refuses_malformed_or_overlapping_inputs(mutation):
    value = module()
    splits, historical = registry_fixture()
    if mutation == 'missing_split':
        del splits['test']
    elif mutation == 'row_count':
        splits['train'].pop()
    elif mutation == 'duplicate_id':
        splits['train'][1]['id'] = splits['train'][0]['id']
    elif mutation == 'bucket':
        splits['train'][1]['bucket'] = 128
    elif mutation == 'bucket_bool':
        splits['train'][0]['bucket'] = True
    elif mutation == 'identity_across_buckets':
        splits['train'][0]['original_identity'] = digest('different')
    elif mutation == 'identity_across_bases':
        for row in splits['train'][4:8]:
            row['original_identity'] = splits['train'][0]['original_identity']
    elif mutation == 'identity_invalid':
        for row in splits['train'][:4]:
            row['original_identity'] = 'invalid'
    elif mutation == 'same_pair':
        for row in splits['train'][:4]:
            row['original_identity'] = row['wrong_identity']
    elif mutation == 'historical_overlap':
        historical[0] = splits['test'][0]['original_identity']
    else:
        historical[1] = historical[0]
    with pytest.raises(ValueError):
        value.project_stored_identities(splits, historical)


def test_assignment_is_exact_preserves_global_rng_and_does_not_mutate():
    value = module()
    rows = additions()
    before, rng = copy.deepcopy(rows), random.getstate()
    assigned = value.assignment(rows)
    assert rows == before and random.getstate() == rng
    assert assigned == value.assignment(list(reversed(rows)))
    producer = load('prepare_expanded_facts_v1.py')
    retained = [{'base_id': f'old-{i:03d}', 'assigned_length': value.LENGTHS[i // 32], 'update': i + 1}
                for i in range(128)]
    schedule = producer.build_schedule(retained, rows, object(), lambda bases, *_, **__: bases)
    assert [(row['base_id'], row['assigned_length']) for row in schedule[128:]] == [(row['base_id'], n) for row, n in assigned]
    assert {n: sum(length == n for _, length in assigned) for n in value.LENGTHS} == {n: 96 for n in value.LENGTHS}


@pytest.mark.parametrize('mutation', ['duplicate_base', 'missing_base', 'original_excluded', 'wrong_excluded', 'identity', 'same_pair', 'facts'])
def test_additions_refuse_identity_or_shape_changes(mutation):
    value = module()
    rows, registry = additions(), []
    if mutation == 'duplicate_base':
        rows[1]['base_id'] = rows[0]['base_id']
    elif mutation == 'missing_base':
        rows.pop()
    elif mutation == 'original_excluded':
        registry = [rows[0]['original_identity']]
    elif mutation == 'wrong_excluded':
        registry = [rows[0]['wrong_identity']]
    elif mutation == 'identity':
        rows[0]['original_identity'] = digest('incorrect')
    elif mutation == 'same_pair':
        rows[0]['wrong_prefix'] = rows[0]['prefix']
        rows[0]['wrong_identity'] = rows[0]['original_identity']
    else:
        rows[0]['prefix'] += rows[0]['prefix']
    with pytest.raises(ValueError):
        value.assignment(rows)
        value.check_additions(rows, registry)


def config_fixture(tmp_path):
    value, producer = module(), load('prepare_expanded_facts_v1.py')
    predecessor = value.read(B / 'remote-evidence/hardest-record-color-v1/config.json')
    policy = tmp_path / 'policy.json'
    policy.write_text('{}\n')
    schedule = [{'base_id': f'base-{i}', 'assigned_length': value.LENGTHS[i // 128]} for i in range(512)]
    artifacts = {key: digest(key) for key in value.ARTIFACTS}
    registry = {key: digest(key) for key in ('registry_sha256', 'registry_done_sha256')}
    current = producer.config_for(predecessor, policy, schedule, artifacts, registry)
    expected = value.expected_config(predecessor, policy, schedule, artifacts, registry)
    return value, current, expected


def test_actual_predecessor_config_complete_delta_matches_actual_producer(tmp_path):
    value, current, expected = config_fixture(tmp_path)
    value.exact(current, expected, 'config differs')
    assert expected['rank'] == 64 and expected['mapper_training_policy']['mode'] == 'residual-only'
    assert expected['checkpoint_steps'] == [0, 128, 256, 384, 512]
    assert expected['parent_checkpoint_sha256'] == '3129108a3321e101227efcaa7806a0ce9b7090ba60d7c34edb483ecb51a73fa5'


@pytest.mark.parametrize('field', ['rank', 'ridge', 'lr', 'source', 'target', 'mapper_training_policy',
    'optimizer_policy', 'objective_policy', 'augmentation', 'unknown_extra', 'policy_sha256', 'schedule_sha256',
    'registry_sha256', 'predecessor_config_sha256', 'retained_schedule_sha256', 'checkpoint_steps', 'updates'])
def test_complete_config_rejects_unrelated_or_bound_value_changes(tmp_path, field):
    value, current, expected = config_fixture(tmp_path)
    current[field] = 'unexpected'
    with pytest.raises(ValueError, match='config'):
        value.exact(current, expected, 'config differs')


def test_config_comparison_is_json_type_sensitive(tmp_path):
    value, current, expected = config_fixture(tmp_path)
    current['adaptive_candidate'] = 1
    with pytest.raises(ValueError):
        value.exact(current, expected, 'config differs')


def reconstruction_fixture():
    value = module()
    new = additions()
    retained = []
    for i in range(128):
        length = value.LENGTHS[i // 32]
        case = {'id': f'old-{i}', 'original_identity': digest(f'old-original-{i}'),
                'wrong_identity': digest(f'old-wrong-{i}'), 'target_prefix_tokens': length, 'source_tokens': length}
        retained.append({'update': i + 1, 'base_id': f'old-{i}', 'assigned_length': length, 'case': case,
            'counterfactual': {**case, 'id': f'old-{i}-cf'}, 'actual_target_tokens': length,
            'counterfactual_target_tokens': length})
    calls = {'context': 0, 'candidates': 0, 'generation': 0}
    def generate(source, target, **kwargs):
        assert kwargs == {'seed': 202610061, 'train_count': 384, 'dev_count': 0, 'test_count': 0,
                          'warmup_count': 0, 'buckets': (128,), 'excluded_identities': []}
        calls['generation'] += 1
        return {'train': copy.deepcopy(new), 'dev': [], 'test': [], 'warmup': []}
    def derive(bases, _, *, lengths, count_per_length):
        assert count_per_length == 1
        return [{**bases[0], 'target_prefix_tokens': lengths[0], 'source_tokens': lengths[0]}]
    def contexts(row, *_):
        return [row['case'], row['counterfactual'], copy.deepcopy(row['case']), copy.deepcopy(row['counterfactual'])]
    def check(context, *_):
        calls['context'] += 1
        return context['source_tokens'], context['target_prefix_tokens'], [[10, 99]] * 8
    def negative(**kwargs):
        calls['candidates'] += 1
        return {'update': kwargs['update'], 'context': kwargs['context_name'], 'eligible_count': 8,
                'total_negatives': 16, 'min_negatives': 2, 'max_negatives': 2}, 0
    helper = SimpleNamespace(_permutation_record=lambda _: (tuple(range(8)), 1), _rebuild_contexts=contexts,
        _check_context=check, _hardest_context_record=negative,
        _augmentation_record=lambda row, *_: {'update': row['update'], 'permutation_draws': 1})
    scale72 = SimpleNamespace(_refresh_length_case_metadata=lambda *args: None,
        _counterfactual_training_case=lambda case, *_: {**case, 'id': case['id'] + '-cf'})
    args = [retained, new, [], object(), SimpleNamespace(eos_token_id=99), helper, scale72, object(),
            SimpleNamespace(generate_splits=generate), SimpleNamespace(build_length_diagnostics=derive)]
    return value, args, calls


def test_independent_reconstruction_visits_all_2048_contexts_and_retains_prefix():
    value, args, calls = reconstruction_fixture()
    retained = copy.deepcopy(args[0])
    schedule, augmentation, negative = value.reconstruct(*args)
    assert len(schedule) == len(augmentation) == 512 and len(negative) == 2048
    assert calls == {'context': 2048, 'candidates': 2048, 'generation': 1}
    assert schedule[:128] == retained == args[0]
    assert [x['update'] for x in schedule] == list(range(1, 513))


@pytest.mark.parametrize('mutation', ['generator_order', 'generator_extra_split', 'counterfactual_geometry', 'bad_eos',
    'labels', 'candidate_collision', 'candidate_count', 'postassignment_geometry', 'update_order'])
def test_reconstruction_refuses_failures_without_replacement(mutation):
    value, args, calls = reconstruction_fixture()
    if mutation == 'generator_order':
        original = args[8].generate_splits
        def reordered(*a, **k):
            result = original(*a, **k)
            result['train'].reverse()
            return result
        args[8].generate_splits = reordered
    elif mutation == 'generator_extra_split':
        original = args[8].generate_splits
        def extra(*a, **k):
            result = original(*a, **k)
            result['final'] = []
            return result
        args[8].generate_splits = extra
    elif mutation == 'counterfactual_geometry':
        args[0][0]['counterfactual']['source_tokens'] += 1
    elif mutation == 'bad_eos':
        args[4].eos_token_id = True
    elif mutation == 'labels':
        args[5]._check_context = lambda *_: (1024, 1024, [[10, 98]] * 8)
    elif mutation == 'candidate_collision':
        args[5]._hardest_context_record = lambda **_: ({'eligible_count': 8}, 1)
    elif mutation == 'candidate_count':
        args[5]._hardest_context_record = lambda **_: ({'eligible_count': 7}, 0)
    elif mutation == 'postassignment_geometry':
        args[5]._check_context = lambda *_: (1000, 1000, [[10, 99]] * 8)
    else:
        args[0][0]['update'] = True
    with pytest.raises(ValueError):
        value.reconstruct(*args)
    assert calls['generation'] == 1


def test_pinned_independent_helpers_exercise_actual_production_packer_all_four_contexts():
    old_tests = load('test_audit_hardest_record_color_preparation_v1.py')
    old, row, tokenizer, data, scale72, packer = old_tests.record_order_fixture()
    permutation, draws = old._permutation_record(row['case']['original_identity'])
    contexts = old._rebuild_contexts(row, permutation, tokenizer, tokenizer, scale72, data)
    checked = [old._check_context(context, tokenizer, tokenizer, data, packer, 99) for context in contexts]
    assert sum(len(labels) * 2 for _, _, labels in checked) == 64
    records = [old._hardest_context_record(update=1, base_id='base-0', context_name=name,
        context=context, tokenizer=tokenizer, eos=99, data=data, scale=packer)[0]
        for name, context in zip(module().CONTEXT_ORDER, contexts, strict=True)]
    assert sum(row['eligible_count'] for row in records) == 32
    assert all(row['min_negatives'] == row['max_negatives'] == 7 for row in records)
    assert old._augmentation_record(row, contexts, permutation, draws)['questions_per_context'] == 8


@pytest.mark.parametrize('field', ['input_ids', 'attention_mask', 'labels'])
def test_bound_packer_rejects_corrupted_candidate_supervision(field):
    old_tests = load('test_audit_hardest_record_color_preparation_v1.py')
    old, row, tokenizer, data, _, packer = old_tests.record_order_fixture()
    def corrupt(*args):
        result = packer.pack_teacher_forcing(*args)
        result[field][0, -1] = 9
        return result
    with pytest.raises(ValueError, match='packing'):
        old._hardest_context_record(update=1, base_id='base-0', context_name='original', context=row['case'],
            tokenizer=tokenizer, eos=99, data=data, scale=SimpleNamespace(pack_teacher_forcing=corrupt))


def test_no_bytecode_scope_covers_bound_import_and_restores_on_error(tmp_path):
    value = module()
    source = tmp_path / 'helper.py'
    source.write_text('import sys\nassert sys.dont_write_bytecode is True\n')
    old_flag, old_path = sys.dont_write_bytecode, list(sys.path)
    with pytest.raises(ValueError, match='failure'):
        with value.import_scope():
            value.load_bound(source, value.sha(source), '_test_expanded_audit_helper')
            sys.path.append('temporary')
            raise ValueError('failure')
    assert sys.dont_write_bytecode == old_flag and sys.path == old_path
    assert not (tmp_path / '__pycache__').exists()


def test_cached_helper_wrong_origin_is_refused(tmp_path, monkeypatch):
    value = module()
    source = tmp_path / 'helper.py'
    source.write_text('x=1\n')
    monkeypatch.setitem(sys.modules, '_test_wrong_origin', SimpleNamespace(__file__='/wrong.py'))
    with pytest.raises(ValueError, match='cached helper'):
        value.load_bound(source, value.sha(source), '_test_wrong_origin')


@pytest.mark.parametrize('name', ['expanded-facts-v1/final', 'expanded-facts-evaluation-v1-final-exit.json',
    'hardest-record-color-evaluation-v1/final', 'campaign-v13-final-RESERVED.json'])
def test_final_firewall_refuses_artifacts_without_reading_them(tmp_path, name):
    path = tmp_path / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('private\n')
    with pytest.raises(ValueError, match='final'):
        module().final_firewall(tmp_path)


def test_exclusive_write_never_replaces_existing_proof(tmp_path):
    value = module()
    path = tmp_path / 'proof.json'
    value.write_new(path, {'original': True})
    before = path.read_bytes()
    with pytest.raises(FileExistsError):
        value.write_new(path, {'replacement': True})
    assert path.read_bytes() == before


@pytest.mark.parametrize('name', ['audit-RESERVED.json', 'audit-FAILED.json', 'independent-audit.json', 'FAILED.json'])
def test_audit_never_retries_any_reserved_or_failed_attempt(tmp_path, monkeypatch, name):
    value = module()
    output = tmp_path / value.CAMPAIGN
    folder = output / 'prepare'
    folder.mkdir(parents=True)
    (folder / name).write_text('{}\n')
    monkeypatch.setattr(value, 'host_lock', lambda _: 1)
    with pytest.raises(ValueError, match='already attempted|failed'):
        value.audit(tmp_path, output, tmp_path / value.SOURCE / 'policy.json')
    assert list(folder.iterdir()) == [folder / name]


@pytest.mark.parametrize('stage', ['smoke', 'train'])
def test_audit_is_required_before_gpu_stages(tmp_path, monkeypatch, stage):
    value = module()
    output = tmp_path / value.CAMPAIGN
    (output / stage).mkdir(parents=True)
    monkeypatch.setattr(value, 'host_lock', lambda _: 1)
    with pytest.raises(ValueError, match='precede'):
        value.audit(tmp_path, output, tmp_path / value.SOURCE / 'policy.json')


def lifecycle_fixture(tmp_path, monkeypatch):
    value, producer = module(), load('prepare_expanded_facts_v1.py')
    root, output = tmp_path, tmp_path / value.CAMPAIGN
    folder = output / 'prepare'
    source_dir = root / value.SOURCE
    prior = root / value.LEGACY / 'prepare'
    registry_dir = root / 'training-identity-registry-v1'
    for directory in (folder, source_dir, prior, registry_dir):
        directory.mkdir(parents=True)
    def write(path, data):
        path.write_bytes(value.canonical(data))
    policy_path = source_dir / 'policy.json'
    policy = {'source_files_sha256': {'prepare_expanded_facts_v1.py': digest('preparer'),
              'audit_expanded_facts_preparation_v1.py': value.sha(B / 'audit_expanded_facts_preparation_v1.py')}}
    write(policy_path, policy)
    write(source_dir / 'deployment-manifest.json', {'fixture': True})
    source_hash = value.sha(source_dir / 'deployment-manifest.json')
    predecessor = value.read(B / 'remote-evidence/hardest-record-color-v1/config.json')
    schedule = [{'update': i + 1, 'base_id': f'private-base-{i}', 'assigned_length': value.LENGTHS[i // 128],
                 'actual_target_tokens': value.LENGTHS[i // 128]} for i in range(512)]
    augmentations = [{'update': i + 1, 'permutation_draws': 1} for i in range(512)]
    negatives = [{'update': i + 1, 'context': context, 'eligible_count': 8, 'total_negatives': 16,
                  'min_negatives': 2, 'max_negatives': 2} for i in range(512) for context in value.CONTEXT_ORDER]
    old = load('audit_hardest_record_color_preparation_v1.py')
    old._tokenizer_hashes = lambda _: {}
    write(folder / 'schedule.json', schedule)
    write(folder / 'additions.json', [{'private': True}])
    write(folder / 'record-order-augmentations.json', augmentations)
    write(folder / 'hardest-color-negatives.json', negatives)
    write(folder / 'record-order-augmentation-audit.json', value.augmentation_audit(augmentations,
          value.sha(folder / 'record-order-augmentations.json')))
    write(folder / 'hardest-color-negative-audit.json', old._negative_audit(negatives,
          value.sha(folder / 'hardest-color-negatives.json')))
    write(prior / 'schedule.json', schedule[:128])
    write(prior / 'record-order-augmentations.json', augmentations[:128])
    write(prior / 'hardest-color-negatives.json', negatives[:512])
    write(prior / 'independent-audit.json', {'tokenizer_files_sha256': {'source': {}, 'target': {}}})
    write(registry_dir / 'registry.json', [digest(str(i)) for i in range(1428)])
    write(registry_dir / 'RESERVED.json', {'status': 'reserved'})
    write(registry_dir / 'DONE.json', {'status': 'complete'})
    registry_hashes = {'registry_sha256': value.sha(registry_dir / 'registry.json'),
                       'registry_done_sha256': value.sha(registry_dir / 'DONE.json')}
    artifacts = {key: value.sha(folder / name) for key, name in value.ARTIFACTS.items()}
    config = value.expected_config(predecessor, policy_path, schedule, artifacts, registry_hashes)
    write(output / 'config.json', config)
    reserved = {'schema_version': value.PREP_SCHEMA, 'phase': 'prepare', 'status': 'reserved',
        'policy_sha256': value.sha(policy_path), 'source_manifest_sha256': source_hash,
        'preparer_sha256': policy['source_files_sha256']['prepare_expanded_facts_v1.py'],
        **registry_hashes, 'cpu_only': True}
    write(folder / 'RESERVED.json', reserved)
    done = {'schema_version': value.PREP_SCHEMA, 'phase': 'prepare', 'status': 'complete',
        'validation_passed': True, 'cpu_only': True, 'cuda_initialized': False, **value.COUNTS,
        **artifacts, **registry_hashes, **value.schedule_bindings(schedule),
        'config_sha256': value.sha(output / 'config.json'), 'policy_sha256': value.sha(policy_path),
        'source_manifest_sha256': source_hash, 'preparer_sha256': reserved['preparer_sha256'],
        'reservation_sha256': value.sha(folder / 'RESERVED.json'), 'generation': value.GENERATION,
        'retained_prefix_unchanged': True, 'final_data_bytes_read': False,
        'held_out_example_files_read_by_preparer': False, 'captures_persisted': False,
        'private_payloads_exported': False, 'model_parameters_loaded': False,
        'actual_target_token_ranges': {str(n): [n, n] for n in value.LENGTHS}}
    write(folder / 'DONE.json', done)
    ledger = {}
    for split in ('dev', 'test'):
        relative = f'campaign-v10/data/{split}.json'
        (root / relative).parent.mkdir(parents=True, exist_ok=True)
        (root / relative).write_bytes(b'[]\n')
        ledger[relative] = {'sha256': value.sha(root / relative), 'file_bytes': 3, 'read_passes': 1, 'bytes_read': 3}
    monkeypatch.setattr(value, 'host_lock', lambda _: 1)
    monkeypatch.setattr(value, 'verify_source', lambda *_: (policy, predecessor))
    monkeypatch.setattr(value, 'verify_registry', lambda _: (list(range(1428)), registry_hashes, ledger))
    monkeypatch.setattr(value, 'load_bound', lambda *_: old)
    monkeypatch.setattr(value, 'production', lambda *_: (None, None, None, None))
    monkeypatch.setattr(value, 'reconstruct', lambda *_: (schedule, augmentations, negatives))
    monkeypatch.setitem(sys.modules, 'transformers', SimpleNamespace(AutoTokenizer=SimpleNamespace(
        from_pretrained=lambda *_, **kwargs: None if kwargs == {'local_files_only': True, 'use_fast': True} else 1)))
    return value, producer, root, output, policy_path, config, done


def test_successful_audit_lifecycle_matches_actual_load_prepared_contract(tmp_path, monkeypatch):
    value, producer, root, output, policy, config, done = lifecycle_fixture(tmp_path, monkeypatch)
    result = value.audit(root, output, policy)
    assert result['total_questions'] == result['eligible_questions'] == 16384
    assert result['total_supervised_tokens'] == 32768 and result['total_contexts'] == 2048
    assert result['held_out_development_file_bytes_read_for_exclusion'] == 6
    assert result['held_out_test_file_bytes_read_for_exclusion'] == 6
    assert result['final_file_bytes_read'] == 0 and result['model_parameters_loaded'] is False
    payload = (output / 'prepare/independent-audit.json').read_text()
    assert 'private-base-' not in payload and '"prefix"' not in payload and '"generated_ids"' not in payload
    assert not (output / 'prepare/audit-FAILED.json').exists()
    monkeypatch.setattr(producer, 'require_host_lock', lambda *_, **__: None)
    monkeypatch.setattr(producer, 'verify_prepared', lambda *_: (config, done))
    assert producer.load_prepared(root, output, policy) == (config, result)
    with pytest.raises(ValueError, match='already attempted'):
        value.audit(root, output, policy)


def test_failure_receipt_never_exports_private_error_or_retries(tmp_path, monkeypatch):
    value, _, root, output, policy, *_ = lifecycle_fixture(tmp_path, monkeypatch)
    def fail(*_):
        raise ValueError('SECRET private prefix and answer')
    monkeypatch.setattr(value, 'reconstruct', fail)
    with pytest.raises(ValueError, match='SECRET'):
        value.audit(root, output, policy)
    failed = value.read(output / 'prepare/audit-FAILED.json')
    assert failed['error_type'] == 'ValueError' and failed['error_sha256'] == digest('SECRET private prefix and answer')
    assert 'SECRET' not in (output / 'prepare/audit-FAILED.json').read_text()
    assert not (output / 'prepare/independent-audit.json').exists()
    with pytest.raises(ValueError, match='already attempted'):
        value.audit(root, output, policy)


@pytest.mark.parametrize('field', ['cpu_only', 'total_contexts', 'registry_sha256', 'source_manifest_sha256'])
def test_lifecycle_refuses_changed_preparation_claim(tmp_path, monkeypatch, field):
    value, _, root, output, policy, *_ = lifecycle_fixture(tmp_path, monkeypatch)
    done = value.read(output / 'prepare/DONE.json')
    done[field] = 'corrupted'
    (output / 'prepare/DONE.json').write_bytes(value.canonical(done))
    with pytest.raises(ValueError, match='preparation DONE'):
        value.audit(root, output, policy)
    assert (output / 'prepare/audit-FAILED.json').exists()
    assert not (output / 'prepare/independent-audit.json').exists()
