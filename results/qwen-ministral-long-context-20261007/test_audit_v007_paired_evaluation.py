"""Integrity regressions use synthetic completed DEV panels, never final outcomes."""
import copy
import json
from pathlib import Path

import pytest

import audit_v007_paired_evaluation as subject

HERE = Path(__file__).resolve().parent


def read(name):
    return json.loads((HERE / name).read_text())


def seal(snapshot):
    """Model collection of exact bytes after deliberate fixture mutations."""
    raw = snapshot.setdefault('raw_files', {})
    for name in ('manifest.json', 'launch-receipt.json', 'step-00128.json'):
        if snapshot['files'].get(name) is not None:
            raw[name] = json.dumps(snapshot['files'][name], indent=2)
    for name, key in [('training.jsonl', 'training_rows'), ('dev-rows.jsonl', 'diagnostic_rows')]:
        raw[name] = ''.join(json.dumps(row) + '\n' for row in snapshot.get(key, []))


@pytest.fixture
def evidence():
    training = [read('transfer-lily-snapshot-20261014T052318564404Z.json'),
                read('transfer-lily-snapshot-20261014T052319093244Z.json')]
    partial = read('transfer-lily-snapshot-20261014T052319159073Z.json')
    evaluations = []
    for arm, train in zip(subject.ARMS, training):
        snapshot = copy.deepcopy(partial)
        snapshot['attempt'] = f'evaluate-v007-lily-{arm}-synthetic-test'
        snapshot['files']['status.json'] = {'stage': 'complete'}
        snapshot['files']['launch-receipt.json']['attempt'] = snapshot['attempt']
        snapshot['supervisor'].update(stage='completed', returncode=0)
        snapshot['processes'] = {str(snapshot['supervisor'][key]): None for key in ('supervisor_pid', 'child_pid')}
        manifest = snapshot['files']['manifest.json']
        manifest['args']['output'] = f"{subject.ROOT}/runs/{snapshot['attempt']}/result"
        manifest['args']['checkpoint'] = f"{subject.ROOT}/runs/{train['attempt']}/result/step-00128.pt"
        manifest['loaded_checkpoint']['sha256'] = train['files']['step-00128.json']['sha256']
        snapshot['diagnostic_rows'], snapshot['diagnostic_cases'] = [], []
        for budget in subject.BUDGETS:
            for index in range(12, 36):
                case = dict(id=subject._bound.expected_case_id('dev', budget, index), split='dev',
                            task=subject.TASKS[index % 3], budget=budget, answer='right', wrong_answer='counterfactual',
                            prefix='Synthetic unit-test context.', suffix='Synthetic unit-test question.')
                row = dict(id=case['id'], split='dev', task=case['task'], budget=budget,
                           case_hash=subject._bound.digest(case), target_positions=budget - 200,
                           target_suffix_tokens=10, tokenization_ms=1., translation_ms=2., source_prefill_ms=10.,
                           peak_memory_allocated=[1000, 2000], peak_memory_reserved=[2000, 3000], arms={})
                for control in subject.CONTROLS:
                    exact = control in {'native', 'split-native', 'source'} or (arm == 'fact-mixed' and control == 'mapped' and index in (12, 13))
                    output = dict(answer='right' if exact else 'incorrect', expected=case['wrong_answer'] if control == 'wrong-source' else case['answer'],
                                  answer_ids=[50, 151645 if control == 'source' else 2], ended=True,
                                  exact=exact, full_answer_ms=3., forward_lengths=[
                                      budget - 190 if control == 'native' else 12 if control == 'no-context' else 10, 1])
                    if control == 'mapped':
                        output.update(receiver_context_prefill=False, warm_full_answer_ms=6., fresh_source_full_answer_ms=16.)
                    if control == 'split-native':
                        output.update(native_first_cosine=.9999, native_first_max_abs=.125)
                    row['arms'][control] = output
                if index < 20:
                    row['latency'] = dict(warm_handoff_ms=[10., 11., 12.], native_receiver_ms=[15., 16., 17.],
                                          fresh_source_plus_warm_ms=[20., 21., 22.], warm_includes_tokenization=True,
                                          cache_cleanup_included=True)
                snapshot['diagnostic_rows'].append(row)
                snapshot['diagnostic_cases'].append(case)
        seal(snapshot)
        evaluations.append(snapshot)
    return [*training, *evaluations, read('transfer-v007-lily-cpu-preflight.json')]


def run(evidence, *, reseal=True):
    if reseal:
        for snapshot in evidence[:4]:
            seal(snapshot)
    return subject.audit(*evidence)


def test_complete_integrity_receipt_is_compatible_and_not_scientific_success(evidence):
    result = run(evidence)
    assert result['passed'], result['failures']
    assert result['treatment_advance'] == dict(preregistered_counts_passed=True, interpretable=True, advance=True)
    assert result['development_only'] and not result['final_outcomes_seen'] and not result['scientific_success']
    assert result['source_files'] == subject.SOURCE_FILES
    for arm in subject.ARMS:
        binding = result['arms'][arm]
        for name in ('training_manifest_sha256', 'training_rows_sha256', 'evaluation_manifest_sha256',
                     'evaluation_rows_sha256', 'fixed_endpoint_sha256'):
            assert subject.is_sha(binding[name])
        assert binding['reconstruction']['passed']
        assert all(binding['latency'][str(b)]['count'] == 8 for b in subject.BUDGETS)
        assert result['paired_quality']['16384']['gain_by_task'] == dict(lookup=1, composition=1, prose=0)


def test_actual_partial_27_of_48_cannot_pass_completion(evidence):
    evidence[2] = read('transfer-lily-snapshot-20261014T052033893957Z.json')
    result = run(evidence, reseal=False)
    assert not result['passed']
    assert not result['treatment_advance']['advance']
    assert any('exactly 48' in failure for failure in result['failures'])
    assert any('has not completed' in failure for failure in result['failures'])


@pytest.mark.parametrize('mutation,needle', [
    (lambda s: s['diagnostic_rows'].pop(), 'exactly 48'),
    (lambda s: s['diagnostic_rows'].__setitem__(1, copy.deepcopy(s['diagnostic_rows'][0])), 'exactly 48'),
    (lambda s: s['diagnostic_rows'][0].update(split='final'), 'identity'),
    (lambda s: s['diagnostic_rows'][0]['arms'].pop('zero'), 'seven controls'),
    (lambda s: s['diagnostic_rows'][0]['arms']['mapped'].update(receiver_context_prefill=True), 'suffix-only'),
    (lambda s: s['diagnostic_rows'][0]['arms']['mapped']['forward_lengths'].__setitem__(0, 16000), 'suffix-only'),
    (lambda s: s['diagnostic_rows'][0]['arms']['mapped']['forward_lengths'].append(1), 'forward trace'),
    (lambda s: s['diagnostic_rows'][0]['arms']['mapped'].update(exact=True), 'recorded score'),
    (lambda s: s['diagnostic_rows'][0]['arms']['mapped'].update(ended=False), 'EOS'),
    (lambda s: s['diagnostic_rows'][0].update(case_hash='0' * 64), 'case content/hash'),
    (lambda s: s['diagnostic_rows'][0]['latency']['warm_handoff_ms'].__setitem__(0, float('nan')), 'latency'),
    (lambda s: s['diagnostic_rows'][0].pop('latency'), 'exactly 16'),
    (lambda s: s['diagnostic_rows'][8].update(latency=copy.deepcopy(s['diagnostic_rows'][0]['latency'])), 'exactly 16'),
    (lambda s: s['files']['manifest.json']['args'].update(evaluation_start_index=0), 'plan mismatch'),
    (lambda s: s['files']['manifest.json']['args'].update(checkpoint='/tmp/best.pt'), 'never best.pt'),
    (lambda s: s['files']['manifest.json']['loaded_checkpoint'].update(sha256='0' * 64), 'step128'),
    (lambda s: s['files']['launch-receipt.json']['files'].update(**{'experiment.py': '0' * 64}), 'source launch'),
    (lambda s: s['files']['failure.json'] is None and s['files'].update(**{'failure.json': {'error': 'failed'}}), 'worker failure'),
])
def test_invalid_evaluation_evidence_fails_closed(evidence, mutation, needle):
    mutation(evidence[2])
    result = run(evidence)
    assert not result['passed']
    assert any(needle in failure for failure in result['failures']), result['failures']
    assert not result['treatment_advance']['advance']


@pytest.mark.parametrize('field,value', [('native_first_cosine', .998), ('native_first_max_abs', .501),
                                         ('answer_ids', [51, 2])])
def test_original_reconstruction_failure_does_not_erase_completed_experiment(evidence, field, value):
    evidence[2]['diagnostic_rows'][0]['arms']['split-native'][field] = value
    result = run(evidence)
    assert result['passed'], result['failures']
    assert not result['original_reconstruction_passed']
    assert result['treatment_advance']['preregistered_counts_passed']
    assert not result['treatment_advance']['interpretable']
    assert not result['treatment_advance']['advance']


def set_quality(row, correct):
    row['arms']['mapped'].update(answer='right' if correct else 'incorrect', exact=correct)


@pytest.mark.parametrize('scenario', ['only_one_budget', 'no_composition_gain', 'lookup_regression', 'prose_regression', 'no_gain'])
def test_preregistered_thresholds_are_each_budget_and_task_specific(evidence, scenario):
    uniform, treatment = evidence[2:4]
    if scenario == 'only_one_budget':
        for row in treatment['diagnostic_rows'][24:]:
            set_quality(row, False)
    elif scenario == 'no_composition_gain':
        set_quality(treatment['diagnostic_rows'][1], False)
        set_quality(treatment['diagnostic_rows'][3], True)
    elif scenario in ('lookup_regression', 'prose_regression'):
        index = 3 if scenario == 'lookup_regression' else 2
        set_quality(uniform['diagnostic_rows'][index], True)
        if scenario == 'lookup_regression':
            set_quality(uniform['diagnostic_rows'][0], True)
        for index in (4, 7, 10):
            set_quality(treatment['diagnostic_rows'][index], True)
    else:
        for row in treatment['diagnostic_rows']:
            set_quality(row, False)
    result = run(evidence)
    assert result['passed'], result['failures']
    assert not result['treatment_advance']['advance']
    assert not result['treatment_advance']['preregistered_counts_passed']


def test_native_quality_prerequisite_is_separate_from_completion(evidence):
    for row in evidence[2]['diagnostic_rows'][:2]:
        for control in ('native', 'split-native'):
            row['arms'][control].update(answer='incorrect', exact=False)
    result = run(evidence)
    assert result['passed']
    assert not result['native_prerequisites_passed']
    assert not result['treatment_advance']['advance']


def test_training_preflight_sampling_and_common_initial_are_required(evidence):
    evidence[0]['training_rows'][0]['cache_supervision']['positions'][20] += 1
    evidence[1]['files']['manifest.json']['loaded_checkpoint']['sha256'] = '0' * 64
    result = run(evidence)
    assert not result['passed']
    assert any('update 1 sampling' in failure for failure in result['failures'])
    assert any('common' in failure or 'initial checkpoint' in failure for failure in result['failures'])


def test_frozen_models_and_exact_raw_binding_are_required(evidence):
    frozen = [json.loads(line) for line in evidence[2]['frozen_model_audit_raw'].splitlines()]
    frozen[1]['trainable_parameters'] = 1
    evidence[2]['frozen_model_audit_raw'] = '\n'.join(json.dumps(row) for row in frozen)
    evidence[2]['raw_files']['dev-rows.jsonl'] = ''
    result = run(evidence, reseal=False)
    assert not result['passed']
    assert any('both LMs' in failure for failure in result['failures'])
    assert any('raw/parsed artifact mismatch' in failure for failure in result['failures'])


def test_missing_fixed_endpoint_receipt_is_not_inferred_from_evaluation(evidence):
    del evidence[0]['files']['step-00128.json']
    result = run(evidence)
    assert not result['passed']
    assert any('checkpoint receipt' in failure for failure in result['failures'])


def test_malformed_snapshot_returns_failure_instead_of_passing(evidence):
    evidence[2]['diagnostic_rows'][0]['arms']['mapped']['forward_lengths'] = []
    result = run(evidence)
    assert not result['passed']
    assert not result['treatment_advance']['advance']


@pytest.mark.parametrize('value', [float('nan'), float('inf'), float('-inf')])
def test_nonfinite_raw_reconstruction_evidence_cannot_pass_integrity(evidence, value):
    evidence[2]['diagnostic_rows'][0]['arms']['split-native']['native_first_max_abs'] = value
    result = run(evidence)
    assert not result['passed']
    assert not result['treatment_advance']['advance']


def test_consistent_unterminated_native_output_fails_reconstruction_only(evidence):
    for control in ('native', 'split-native'):
        output = evidence[2]['diagnostic_rows'][0]['arms'][control]
        output.update(answer_ids=[50, 51], ended=False, forward_lengths=[output['forward_lengths'][0], 1, 1])
    result = run(evidence)
    assert result['passed'], result['failures']
    assert not result['original_reconstruction_passed']
    assert not result['treatment_advance']['advance']


@pytest.mark.parametrize('control', ['native', 'split-native', 'zero', 'wrong-source', 'no-context'])
def test_all_receiver_first_forward_lengths_are_verified(evidence, control):
    evidence[2]['diagnostic_rows'][0]['arms'][control]['forward_lengths'][0] += 1
    result = run(evidence)
    assert not result['passed']
    assert any(control + ' first forward length' in failure for failure in result['failures'])


@pytest.mark.parametrize('kind', ['first-token', 'full-answer'])
def test_derived_source_inclusive_arithmetic_is_verified(evidence, kind):
    row = evidence[2]['diagnostic_rows'][0]
    if kind == 'first-token':
        row['latency']['fresh_source_plus_warm_ms'][0] += 1
    else:
        row['arms']['mapped']['fresh_source_full_answer_ms'] += 1
    result = run(evidence)
    assert not result['passed']
    assert any('timing arithmetic mismatch' in failure for failure in result['failures'])
