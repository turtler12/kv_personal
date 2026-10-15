import copy
import json
from pathlib import Path

import audit_v007_snapshot as subject
import pytest

HERE = Path(__file__).resolve().parent


def evidence():
    return (
        json.loads((HERE / 'transfer-lily-snapshot-20261014T040439029412Z.json').read_text()),
        json.loads((HERE / 'transfer-v007-lily-cpu-preflight.json').read_text()),
    )


def test_observed_progress_is_not_completion():
    snapshot, preflight = evidence()
    assert subject.audit(snapshot, preflight, 'uniform')['passed_integrity_checks']
    result = subject.audit(snapshot, preflight, 'uniform', require_complete=True)
    assert not result['passed_integrity_checks']
    assert 'training has not completed 128 updates' in result['failures']


def test_rejects_valid_looking_but_changed_training_samples():
    snapshot, preflight = evidence()
    snapshot['training_rows'][0]['cache_supervision']['positions'][20] += 1
    assert 'update 1 sampling' in subject.audit(snapshot, preflight, 'uniform')['failures']


def test_rejects_hidden_context_prefill_and_frozen_weight_violation():
    snapshot, preflight = evidence()
    mapped = snapshot['development_rows']['dev-step-00000-rows.jsonl'][0]['arms']['mapped']
    mapped['forward_lengths'][0] += 1600
    mapped['receiver_context_prefill'] = True
    frozen = [json.loads(row) for row in snapshot['frozen_model_audit_raw'].splitlines()]
    frozen[0]['trainable_parameters'] = 1
    snapshot['frozen_model_audit_raw'] = '\n'.join(json.dumps(row) for row in frozen)
    result = subject.audit(snapshot, preflight, 'uniform')
    assert not result['passed_integrity_checks']
    assert any('receiver prefill' in value for value in result['failures'])
    assert any('forward trace' in value for value in result['failures'])
    assert 'both LMs must remain frozen' in result['failures']


def test_rejects_reused_training_document_even_if_internal_hashes_match():
    snapshot, preflight = evidence()
    snapshot['training_rows'][1] = copy.deepcopy(snapshot['training_rows'][0])
    result = subject.audit(snapshot, preflight, 'uniform')
    assert 'duplicate TRAIN case' in result['failures']
    assert 'update 2 data' in result['failures']


@pytest.mark.parametrize('field,value', [('mode', 'affine'), ('phase', 'evaluate'), ('training_index_policy', 'global')])
def test_rejects_changed_experiment_provenance(field, value):
    snapshot, preflight = evidence()
    snapshot['files']['manifest.json']['args'][field] = value
    assert not subject.audit(snapshot, preflight, 'uniform')['passed_integrity_checks']


def test_duplicate_monitoring_case_is_not_a_complete_panel():
    snapshot, preflight = evidence()
    rows = snapshot['development_rows']['dev-step-00000-rows.jsonl']
    rows[1] = copy.deepcopy(rows[0])
    assert any('duplicate monitoring case' in x for x in subject.audit(snapshot, preflight, 'uniform')['failures'])


def test_completed_fact_arm_uses_treatment_preflight_key_and_exact_samples():
    snapshot = json.loads((HERE / 'transfer-lily-snapshot-20261014T045036228150Z.json').read_text())
    _, preflight = evidence()
    result = subject.audit(snapshot, preflight, 'fact-mixed', require_complete=True)
    assert result['passed_integrity_checks'], result['failures']
    assert result['training_updates_verified'] == 128
    snapshot['training_rows'][0]['cache_supervision']['positions'][70] += 1
    assert 'update 1 sampling' in subject.audit(snapshot, preflight, 'fact-mixed')['failures']
