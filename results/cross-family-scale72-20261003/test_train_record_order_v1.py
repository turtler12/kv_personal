from __future__ import annotations

import copy
import importlib
import json
import sys
import types
from collections import Counter
from pathlib import Path

import pytest
import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import train_record_order_v1 as trainer  # noqa: E402
from test_record_order_objective_v1 import (  # noqa: E402
    Tokenizer, case, cpu_modules as shared_cpu_modules, real_cpu_helpers,
)


cpu_modules = shared_cpu_modules


def field_policy():
    policy = json.loads((HERE / 'attention-response-policy-v1.json').read_text())
    policy.update(schema_version=trainer.POLICY_SCHEMA, candidate='record-order-v1', source_version='record-order-src-v1',
                  scientific_change=trainer.SCIENTIFIC_CHANGE, augmentation=copy.deepcopy(trainer.AUGMENTATION_POLICY),
                  training_data_policy=copy.deepcopy(trainer.TRAINING_DATA_POLICY),
                  candidate_script_sha256=trainer.sha(Path(trainer.__file__)), objective=copy.deepcopy(trainer.OBJECTIVE_POLICY))
    policy.update({field: '0' * 64 for field in trainer.ATTENTION_EVIDENCE_POLICY_PATHS})
    return policy


def valid_metrics():
    return dict(contexts=4, questions=32, supervised_tokens=64, eligible_pairs=20, active_pairs=4,
                ce=2.0, mse=4.0, hinge=3.0, loss=2.5, mean_margin=.3, minimum_margin=-.5, gradient_norm=1.2,
                neighbor_margin=1.0, neighbor_margin_weight=.1, mse_weight=.05, equal_context_weight=.25)


def test_fixed_policy_preserves_parent_optimizer_and_only_changes_context_augmentation():
    policy = field_policy()
    trainer._validate_policy_fields(policy)
    assert policy['seed'] == 202610041
    assert policy['augmentation']['seed'] == 202610052
    assert policy['selected_step'] == 1024
    assert policy['selected_checkpoint_sha256'] == trainer.PARENT_CHECKPOINT_SHA256
    assert policy['optimizer'] == {'name': 'AdamW', 'lr': 3.75e-6, 'eps': 1e-6, 'weight_decay': .001, 'foreach': False}
    assert set(trainer.EVIDENCE_POLICY_PATHS) == set(trainer.ATTENTION_EVIDENCE_POLICY_PATHS) | set(
        importlib.import_module('train_attention_response_v1').EVIDENCE_POLICY_PATHS)
    assert trainer.OBJECTIVE_POLICY['ce_questions_per_update'] == 32
    assert 'attention_response_weight' not in trainer.OBJECTIVE_POLICY


@pytest.mark.parametrize('area,key,value', [
    ('augmentation', 'seed', 202610041), ('augmentation', 'maximum_draws', 200000),
    ('augmentation', 'token_or_outcome_based_retries', True), ('augmentation', 'permutations_per_base', 2),
    ('augmentation', 'equal_context_weight', .5), ('objective', 'mse_weight', .1),
    ('objective', 'neighbor_margin_weight', .2), ('objective', 'neighbor_margin', 2),
    ('objective', 'optimizer_steps_per_update', 4), ('objective', 'ce_questions_per_update', 16),
])
def test_policy_refuses_scientific_sweeps(area, key, value):
    policy = field_policy()
    policy[area][key] = value
    with pytest.raises(ValueError, match='policy differs'):
        trainer._validate_policy_fields(policy)


@pytest.mark.parametrize('key,value', [('contexts', 2), ('questions', 16), ('supervised_tokens', 32), ('equal_context_weight', .5),
                                     ('loss', 2.7), ('eligible_pairs', 3), ('eligible_pairs', 29), ('active_pairs', 25),
                                     ('gradient_norm', 0), ('ce', float('nan')), ('neighbor_margin', True)])
def test_metrics_refuse_wrong_count_weights_loss_or_nonfinite(key, value):
    trainer._finite_metrics(valid_metrics())
    with pytest.raises(ValueError, match='metrics differ'):
        trainer._finite_metrics({**valid_metrics(), key: value})


def prepared_item():
    scale72, _ = real_cpu_helpers()
    original = case()
    tokenizer = Tokenizer()
    scale72._refresh_length_case_metadata([original], tokenizer, tokenizer)
    return {'update': 1, 'base_id': original['base_id'], 'assigned_length': 1024, 'case': original,
            'counterfactual': scale72._counterfactual_training_case(original, tokenizer, tokenizer)}


def test_build_four_contexts_has_exact_qa_metadata_and_no_schedule_mutation(cpu_modules):
    scale72, packer = cpu_modules
    item = prepared_item()
    before = copy.deepcopy(item)
    contexts = trainer.build_contexts(item, Tokenizer(), Tokenizer(), scale72)
    assert item == before
    assert len(contexts) == 4 and contexts[0] == item['case'] and contexts[1] == item['counterfactual']
    assert len({context['target_prefix_tokens'] for context in contexts}) == 1
    assert len({context['source_tokens'] for context in contexts}) == 1
    assert sum(trainer.validate_context_supervision(c, Tokenizer(), 2, scale72, packer) for c in contexts) == 64
    permutation, draws = trainer.objective_module().deterministic_permutation_record(item['case']['original_identity'])
    record = trainer.prepare_augmentation_record(item, contexts, permutation, draws)
    assert record['permutation_sha256'] == trainer.hash_json(list(permutation))
    assert set(record) == {'update', 'base_id_sha256', 'original_identity', 'wrong_identity', 'assigned_length',
                           'permutation', 'permutation_draws', 'permutation_sha256', 'context_order', 'source_tokens',
                           'target_tokens', 'context_prefix_sha256', 'context_wrong_prefix_sha256',
                           'questions_per_context', 'supervised_tokens_per_context'}
    assert not any(context['prefix'] in json.dumps(record) for context in contexts)
    runtime = types.SimpleNamespace(source_tokenizer=Tokenizer(), target_tokenizer=Tokenizer())
    assert trainer._runtime_contexts(runtime, item, scale72, record) == contexts
    with pytest.raises(ValueError, match='live training contexts'):
        trainer._runtime_contexts(runtime, item, scale72, {**record, 'context_prefix_sha256': ['0' * 64] * 4})


def test_permutation_fixed_across_length_and_random_state(cpu_modules):
    scale72, _ = cpu_modules
    item = prepared_item()
    long_item = copy.deepcopy(item)
    for key in ('prefix', 'wrong_prefix'):
        long_item['case'][key] = 'padding ' * 100 + long_item['case'][key]
    long_item.pop('counterfactual')
    scale72._refresh_length_case_metadata([long_item['case']], Tokenizer(), Tokenizer())
    long_item['assigned_length'] = 8192
    objective = trainer.objective_module()
    for value in (item, long_item):
        contexts = trainer.build_contexts(value, Tokenizer(), Tokenizer(), scale72)
        assert objective.FACT.findall(contexts[2]['prefix']) == [objective.FACT.findall(value['case']['prefix'])[i]
            for i in objective.deterministic_permutation(item['case']['original_identity'])]


def test_geometry_failure_refuses_without_another_draw(cpu_modules, monkeypatch):
    scale72, _ = cpu_modules
    item = prepared_item()
    objective = trainer.objective_module()
    original_permutation = objective.deterministic_permutation
    calls = []
    def permutation(identity):
        calls.append(identity)
        return original_permutation(identity)
    monkeypatch.setattr(objective, 'deterministic_permutation', permutation)
    original_refresh = scale72._refresh_length_case_metadata
    def broken_refresh(contexts, *args):
        original_refresh(contexts, *args)
        if contexts[0]['id'].endswith('-record-order'):
            contexts[0]['source_tokens'] += 1
    monkeypatch.setattr(scale72, '_refresh_length_case_metadata', broken_refresh)
    with pytest.raises(ValueError, match='token geometry differs; no resampling'):
        trainer.build_contexts(item, Tokenizer(), Tokenizer(), scale72)
    assert len(calls) == 1


@pytest.mark.parametrize('field', ['input_ids', 'attention_mask', 'labels'])
def test_actual_production_packer_positions_and_masks_are_required(cpu_modules, field):
    scale72, packer = cpu_modules
    def bad_pack(*args):
        batch = packer.pack_teacher_forcing(*args)
        batch[field] = batch[field].clone()
        batch[field][0, -1] += 1
        return batch
    with pytest.raises(ValueError, match='production packer answer/EOS'):
        trainer.validate_context_supervision(case(), Tokenizer(), 2, scale72, types.SimpleNamespace(pack_teacher_forcing=bad_pack))


def test_wrong_answer_boundary_is_checked_even_if_correct_answer_is_safe(cpu_modules):
    scale72, packer = cpu_modules
    original = case()
    class BrokenTokenizer(Tokenizer):
        def encode(self, text, *, add_special_tokens):
            result = super().encode(text, add_special_tokens=add_special_tokens)
            if text == original['suffix'] + original['wrong_answer']:
                result[-1] = 999
            return result
    with pytest.raises(ValueError, match='answer boundary'):
        trainer.validate_context_supervision(original, BrokenTokenizer(), 2, scale72, packer)


def test_cpu_and_cli_firewall(tmp_path, monkeypatch):
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '0')
    with pytest.raises(ValueError, match='CUDA_VISIBLE_DEVICES empty'):
        trainer.prepare(tmp_path, tmp_path / 'new', tmp_path / 'policy.json')
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '')
    with pytest.raises(FileExistsError):
        trainer.prepare(tmp_path, tmp_path, tmp_path / 'policy.json')
    with pytest.raises(ValueError, match='unexpected record-order'):
        trainer.main(['--root', str(tmp_path), '--output', str(tmp_path / 'bad'), '--policy', str(tmp_path / 'bad.json'), '--stage', 'train'])
    with pytest.raises(SystemExit):
        trainer.parser().parse_args(['--root', str(tmp_path), '--output', str(tmp_path), '--policy', str(tmp_path), '--stage', 'final'])


def predecessor_fixture(monkeypatch):
    root = HERE / 'remote-evidence'
    schedule_path = root / trainer.EVIDENCE_POLICY_PATHS['neighbor_margin_schedule_sha256']
    schedule_sha = trainer.read(root / 'neighbor-margin-v1/prepare/DONE.json')['schedule_sha256']
    original_sha = trainer.sha
    # Private schedule bytes stay on the original host; use the pinned preparation receipt only for this local lineage test.
    monkeypatch.setattr(trainer, 'sha', lambda path: schedule_sha if path == schedule_path else original_sha(path))
    policy = {field: trainer.sha(root / relative) for field, relative in trainer.EVIDENCE_POLICY_PATHS.items()}
    policy.update(lower_lr_schedule_sha256=schedule_sha, parent_length_adaptation_schedule_sha256=schedule_sha)
    return root, policy


def test_all_45_completed_predecessor_metadata_bindings_pass(monkeypatch):
    root, policy = predecessor_fixture(monkeypatch)
    assert trainer.validate_predecessor_evidence(root, policy) == {key: policy[key] for key in trainer.EVIDENCE_POLICY_PATHS}


@pytest.mark.parametrize('field', list(trainer.ATTENTION_EVIDENCE_POLICY_PATHS))
def test_each_new_attention_evidence_hash_is_required(monkeypatch, field):
    root, policy = predecessor_fixture(monkeypatch)
    policy[field] = '0' * 64
    with pytest.raises(ValueError, match='evidence binding differs'):
        trainer.validate_predecessor_evidence(root, policy)


@pytest.mark.parametrize('field,key,replacement', [
    ('attention_audit_sha256', 'scientific_acceptance_passed', True),
    ('attention_audit_sha256', 'protocol_valid', False),
    ('attention_audit_sha256', 'acceptance_gates', {'incomplete': True}),
    ('attention_supervisor_sha256', 'status', 'runtime_failure'),
    ('attention_development_done_sha256', 'accepted', True),
    ('attention_training_exit_sha256', 'exit_code', 1),
    ('attention_completed_audits_sha256', 'final_data_bytes_read', True),
    ('attention_decode_audit_sha256', 'validation_passed', False),
    ('attention_cpu_wrapper_done_sha256', 'exit_code', 1),
])
def test_completed_attention_semantic_failures_refused(monkeypatch, field, key, replacement):
    root, policy = predecessor_fixture(monkeypatch)
    original_read = trainer.read
    def read(path):
        row = original_read(path)
        return {**row, key: replacement} if path == root / trainer.EVIDENCE_POLICY_PATHS[field] else row
    monkeypatch.setattr(trainer, 'read', read)
    with pytest.raises(ValueError, match='attention-response'):
        trainer.validate_predecessor_evidence(root, policy)


def length_builder(cases, tokenizer, *, lengths, count_per_length):
    assert len(cases) == count_per_length == len(lengths) == 1
    original, length = cases[0], lengths[0]
    pad = 'z' * (length - len(tokenizer.encode(original['prefix'], add_special_tokens=False)))
    return [{**original, 'id': f"{original['id']}-t{length}", 'bucket': length,
             'prefix': pad + original['prefix'], 'wrong_prefix': pad + original['wrong_prefix'],
             'target_prefix_tokens': length, 'nominal_length': length}]


def test_complete_cpu_prepare_preserves_schedule_bytes_and_binds_four_contexts(tmp_path, monkeypatch, cpu_modules):
    scale72, packer = cpu_modules
    tokenizer = Tokenizer()
    cases = [case(i) for i in range(128)]
    scale72._validate_frozen_train_cases = lambda values, count: len(values) == count
    monkeypatch.setattr(trainer, 'production', lambda root: (scale72, packer, types.SimpleNamespace(build_length_diagnostics=length_builder)))
    monkeypatch.setitem(sys.modules, 'transformers', types.SimpleNamespace(AutoTokenizer=types.SimpleNamespace(from_pretrained=lambda *a, **k: tokenizer)))
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '')
    frozen = trainer._paths(tmp_path)['train']
    trainer.write_exclusive(frozen, cases)
    schedule = trainer.build_schedule(cases, tokenizer, trainer.SEED, length_builder)
    negatives = []
    for item in schedule:
        scale72._refresh_length_case_metadata([item['case']], tokenizer, tokenizer)
        item['counterfactual'] = scale72._counterfactual_training_case(item['case'], tokenizer, tokenizer)
        item['actual_target_tokens'] = item['case']['target_prefix_tokens']
        item['counterfactual_target_tokens'] = item['counterfactual']['target_prefix_tokens']
        for name, context in zip(trainer.CONTEXT_ORDER[:2], [item['case'], item['counterfactual']], strict=True):
            negatives.append(trainer._negative_context_record(update=item['update'], base_id=item['base_id'], context_name=name,
                context=context, tokenizer=tokenizer, eos=2, objective=trainer.objective_module(), expand_questions=scale72.expand_questions))
    schedule_bytes = (json.dumps(schedule, ensure_ascii=False, indent=1) + '\n\n').encode()
    paths = [trainer._paths(tmp_path)[name] for name in ('adaptation_schedule', 'lower_lr_schedule')]
    paths.append(tmp_path / trainer.EVIDENCE_POLICY_PATHS['neighbor_margin_schedule_sha256'])
    for path in paths:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(schedule_bytes)
    trainer.write_exclusive(tmp_path / trainer.EVIDENCE_POLICY_PATHS['neighbor_margin_negatives_sha256'], negatives)
    digest = trainer.sha(paths[0])
    policy = dict(seed=trainer.SEED, candidate='record-order-v1', parent_length_adaptation_schedule_sha256=digest,
                  lower_lr_schedule_sha256=digest, neighbor_margin_schedule_sha256=digest)
    parent = dict(source='source', target='target', rank=64, ridge=.01)
    policy_path = tmp_path / 'record-order-src-v1/policy.json'
    trainer.write_exclusive(policy_path, policy)
    monkeypatch.setattr(trainer, 'validate_policy', lambda *args: (policy, parent))
    output = tmp_path / 'record-order-v1'
    trainer.prepare(tmp_path, output, policy_path)
    assert (output / 'prepare/schedule.json').read_bytes() == schedule_bytes
    done = trainer.read(output / 'prepare/DONE.json')
    records = trainer.read(output / 'prepare/record-order-augmentations.json')
    assert done['total_supervised_tokens'] == 8192 and done['total_contexts'] == 512
    assert done['total_questions'] == 4096 and done['unique_factual_identities'] == 256
    assert len(records) == 128 and all(record['context_order'] == list(trainer.CONTEXT_ORDER) for record in records)
    all_negatives = trainer.read(output / 'prepare/neighbor-negatives.json')
    assert Counter(row['context'] for row in all_negatives) == Counter(dict.fromkeys(trainer.CONTEXT_ORDER, 128))
    assert [row for row in all_negatives if row['context'] in trainer.CONTEXT_ORDER[:2]] == negatives
    trainer._load_bound(tmp_path, output, policy_path)
    records[0]['permutation'][0] = records[0]['permutation'][1]
    (output / 'prepare/record-order-augmentations.json').write_text(json.dumps(records))
    with pytest.raises(ValueError, match='config differs'):
        trainer._load_bound(tmp_path, output, policy_path)
    assert not torch.cuda.is_initialized()
