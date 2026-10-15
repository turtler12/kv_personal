import copy
import hashlib
import json

import pytest

from audit_native_prerequisite import audit_native


def fixture():
    cases, rows = [], []
    for budget in (2048, 16384, 32768):
        for index in range(12):
            case = dict(id=f'{budget}-{index}', budget=budget, split='dev', answer='Answer')
            cases.append(case)
            arms = {}
            for arm, first in [('native', budget - 80), ('split-native', 20), ('no-context', 22)]:
                arms[arm] = dict(answer='Answer', expected='Answer', exact=True, ended=True,
                                 answer_ids=[17, 2], forward_lengths=[first, 1])
            arms['split-native'].update(native_first_cosine=.9999, native_first_max_abs=.25)
            rows.append(dict(id=case['id'], budget=budget, split='dev',
                             case_hash=hashlib.sha256(json.dumps(case, sort_keys=True).encode()).hexdigest(),
                             target_positions=budget - 100, target_suffix_tokens=20, arms=arms))
    return rows, cases, dict(target_front=[1, 3])


def test_native_pass_is_explicitly_not_transfer_success():
    result = audit_native(*fixture())
    assert result['passed'] and result['development_only']
    assert not result['transfer_validated']


@pytest.mark.parametrize('field,value', [('native_first_cosine', .9989),
                                       ('native_first_cosine', float('nan')),
                                       ('native_first_max_abs', .5001),
                                       ('native_first_max_abs', float('inf')),
                                       ('answer_ids', [18, 2])])
def test_reconstruction_failures_are_not_hidden_by_correct_answers(field, value):
    rows, cases, manifest = fixture()
    rows[12]['arms']['split-native'][field] = value
    assert not audit_native(rows, cases, manifest)['passed']


def test_one_wrong_native_answer_fails_twelve_case_gate():
    rows, cases, manifest = fixture()
    rows[12]['arms']['native'].update(answer='Wrong', exact=False)
    assert any('95%' in failure for failure in audit_native(rows, cases, manifest)['failures'])


@pytest.mark.parametrize('mutation', ['missing', 'duplicate', 'hash', 'prefill'])
def test_incomplete_or_mismatched_evidence_fails(mutation):
    rows, cases, manifest = fixture()
    if mutation == 'missing':
        rows.pop()
    elif mutation == 'duplicate':
        rows[-1] = copy.deepcopy(rows[-2])
    elif mutation == 'hash':
        rows[0]['case_hash'] = 'wrong'
    else:
        rows[12]['arms']['split-native']['forward_lengths'][0] = 16000
    assert not audit_native(rows, cases, manifest)['passed']
