import copy
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from audit_results import audit


def outcome(answer='NONCE-ABC', expected='NONCE-ABC'):
    return dict(answer=answer, expected=expected, exact=answer == expected,
                ended=True, answer_ids=[100, 2], forward_lengths=[30, 1],
                receiver_context_prefill=False)


def synthetic():
    rows = []
    for budget in (16384, 32768):
        for i in range(64):
            row = dict(id=f'{budget}-{i}', split='final', budget=budget,
                target_positions=budget - 160, target_suffix_tokens=30,
                arms={arm: outcome() for arm in ('native', 'mapped', 'split-native', 'source', 'wrong-source')})
            row['arms']['zero'] = outcome('UNKNOWN')
            row['arms']['no-context'] = outcome('UNKNOWN')
            row['arms']['wrong-source'] = outcome('NONCE-CHANGED', 'NONCE-CHANGED')
            row['arms']['split-native'].update(native_first_cosine=1., native_first_max_abs=0.)
            if i < 8:
                row['latency'] = dict(warm_handoff_ms=[100., 101., 99.],
                    native_receiver_ms=[1000., 1001., 999.], fresh_source_plus_warm_ms=[1100., 1101., 1099.])
            rows.append(row)
    return rows


def test_valid_component_preserves_cold_slowdown_and_never_marks_whole_campaign_done():
    report = audit(synthetic())
    assert report['passed']
    assert report['overall_campaign_complete'] is False
    assert report['budgets']['16384']['latency']['cold_faster_than_native'] is False


def test_final_cannot_be_empty_development_duplicate_or_missing_controls():
    assert not audit([])['passed']
    for change in ('dev', 'duplicate', 'control'):
        rows = synthetic()
        if change == 'dev':
            rows[0]['split'] = 'dev'
        elif change == 'duplicate':
            rows[0]['id'] = rows[1]['id']
        else:
            del rows[0]['arms']['wrong-source']
        assert not audit(rows)['passed']


def test_receiver_prefill_and_fabricated_accuracy_are_rejected():
    rows = synthetic()
    rows[0]['arms']['mapped']['forward_lengths'] = [16000, 30, 1]
    assert not audit(rows)['passed']
    rows = synthetic()
    rows[0]['arms']['mapped']['answer'] = 'WRONG'
    assert any('disagrees' in x for x in audit(rows)['failures'])


def test_accuracy_counterfactual_and_latency_gates_are_separate():
    for failure in ('quality', 'wrong-source', 'latency'):
        rows = synthetic()
        if failure == 'quality':
            for row in rows[:4]:
                row['arms']['mapped'] = outcome('WRONG')
        elif failure == 'wrong-source':
            for row in rows[:7]:
                row['arms']['wrong-source'] = outcome('WRONG')
        else:
            for row in rows[:8]:
                row['latency']['warm_handoff_ms'] = [2000.] * 3
        assert not audit(rows)['passed']


def test_unchanged_counterfactual_and_mismatched_answer_targets_are_rejected():
    rows = synthetic()
    rows[0]['arms']['wrong-source'] = outcome()
    assert not audit(rows)['passed']
    rows = synthetic()
    rows[0]['arms']['mapped'] = outcome('ANOTHER', 'ANOTHER')
    assert not audit(rows)['passed']


def test_natural_needs_disjoint_docs_and_native_context_headroom():
    rows = synthetic()
    for row in rows:
        row['document_sha256'] = row['id']
        row['arms']['wrong-source'].update(
            wrong_source=dict(document_sha256='donor-' + row['id'],
                              split=row['split'], budget=row['budget']),
            control_type='unrelated_document_original_question')
        for arm, output in row['arms'].items():
            output.update(answer='The correct answer is (B)' if arm not in ('zero', 'no-context') else 'The correct answer is (A)',
                          expected='B')
            output['exact'] = arm not in ('zero', 'no-context')
    assert audit(rows, natural=True)['passed']
    duplicate = copy.deepcopy(rows)
    duplicate[0]['document_sha256'] = duplicate[1]['document_sha256']
    assert not audit(duplicate, natural=True)['passed']
    for fault in ('same-document', 'missing', 'different-question-answer'):
        invalid = copy.deepcopy(rows)
        if fault == 'same-document':
            invalid[0]['arms']['wrong-source']['wrong_source']['document_sha256'] = invalid[0]['document_sha256']
        elif fault == 'missing':
            del invalid[0]['arms']['wrong-source']
        else:
            invalid[0]['arms']['wrong-source']['expected'] = 'C'
        assert not audit(invalid, natural=True)['passed']
    for row in rows:
        row['arms']['no-context'] = copy.deepcopy(row['arms']['native'])
    assert not audit(rows, natural=True)['passed']


@pytest.mark.parametrize('field,value', [
    ('native_first_cosine', float('nan')),
    ('native_first_cosine', float('inf')),
    ('native_first_max_abs', float('nan')),
    ('native_first_max_abs', -1.),
    ('native_first_cosine', True),
])
def test_nonfinite_or_invalid_reconstruction_metrics_cannot_pass(field, value):
    rows = synthetic()
    rows[0]['arms']['split-native'][field] = value
    result = audit(rows)
    assert not result['passed']
    assert any('reconstruction' in failure for failure in result['failures'])


@pytest.mark.parametrize('cold', [
    [], [1100.], [1100., 1101., 1099., 1100.],
    [0., 1101., 1099.], [-1., 1101., 1099.],
    [float('nan'), 1101., 1099.], [float('inf'), 1101., 1099.],
    [True, 1101., 1099.], ['1100', 1101., 1099.],
    [99., 1101., 1099.],
])
def test_each_cold_timing_must_be_finite_paired_and_include_warm_time(cold):
    rows = synthetic()
    rows[0]['latency']['fresh_source_plus_warm_ms'] = cold
    result = audit(rows)
    assert not result['passed']
    assert any('latency' in failure for failure in result['failures'])


@pytest.mark.parametrize('suffix', [0, -1, True])
def test_receiver_suffix_must_be_a_positive_integer(suffix):
    rows = synthetic()
    rows[0]['target_suffix_tokens'] = suffix
    rows[0]['arms']['mapped']['forward_lengths'][0] = suffix
    assert not audit(rows)['passed']


@pytest.mark.parametrize('ids', [None, [], [-1], [True], [1.5], 'tokens'])
def test_native_reconstruction_requires_matching_real_token_ids(ids):
    rows = synthetic()
    rows[0]['arms']['native']['answer_ids'] = ids
    rows[0]['arms']['split-native']['answer_ids'] = ids
    assert not audit(rows)['passed']
