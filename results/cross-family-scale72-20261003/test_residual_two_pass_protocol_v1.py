import copy
import json
import os
from pathlib import Path

import pytest

import residual_two_pass_protocol_v1 as protocol
import prepare_residual_two_pass_v1 as prepare


HERE = Path(__file__).resolve().parent


def candidate(tmp_path):
    old = protocol.read(HERE / 'remote-evidence/campaign-v10/config.json')
    new = copy.deepcopy(old)
    new['steps'] = 1024
    new['excluded_identities']['path'] = str(tmp_path / 'historical-excluded-identities.json')
    new['source_code_sha256']['cross_family_scale72.py'] = 'f' * 64
    files = {
        f'research/router/research/real_kv_transfer/{name}': value
        for name, value in new['source_code_sha256'].items()
    }
    (tmp_path / 'deployment-manifest.json').write_text(json.dumps({'version': 'src-v10', 'files': files}))
    return old, new


def test_parent_evidence_is_current(monkeypatch):
    root = HERE / 'remote-evidence'
    monkeypatch.setattr(protocol, 'ROOT', root)
    monkeypatch.setattr(protocol, 'PARENT', root / 'campaign-v10')
    result = protocol.verify_parent()
    assert result['parent_v10_independent_audit_sha256'] == protocol.PARENT_AUDIT_SHA256
    assert result['parent_v10_selected_checkpoint_sha256'] == (
        protocol.read(root / 'campaign-v10/train/DONE.json')['checkpoint_sha256']['step-00512.pt'])


def test_steps_only_config_change(tmp_path):
    old, new = candidate(tmp_path)
    result = protocol.verify_config(old, new, tmp_path)
    assert result['old_steps'] == 512 and result['new_steps'] == 1024
    assert result['training_case_visits'] == 2
    assert result['checkpoint_steps'] == list(range(0, 1025, 128))


@pytest.mark.parametrize(('field', 'value'), [
    ('lr', 1e-4), ('rank', 128), ('mse_weight', 0.1),
])
def test_rejects_additional_scientific_change(tmp_path, field, value):
    old, new = candidate(tmp_path)
    new[field] = value
    with pytest.raises(AssertionError):
        protocol.verify_config(old, new, tmp_path)


def test_rejects_policy_or_non_driver_source_change(tmp_path):
    old, new = candidate(tmp_path)
    changed = copy.deepcopy(new)
    changed['mapper_training_policy']['frozen_parameters'] = []
    with pytest.raises(AssertionError):
        protocol.verify_config(old, changed, tmp_path)
    changed = copy.deepcopy(new)
    changed['source_code_sha256']['cross_family_scale_data.py'] = 'e' * 64
    with pytest.raises(AssertionError):
        protocol.verify_config(old, changed, tmp_path)


def test_checkpoint_schedule_preserves_legacy_512():
    from router.research.real_kv_transfer.cross_family_scale72 import checkpoint_steps

    assert checkpoint_steps(512) == (0, 128, 256, 384, 512)
    assert checkpoint_steps(1024) == tuple(range(0, 1025, 128))


def test_prepare_lock_direct_and_inherited(monkeypatch, tmp_path):
    monkeypatch.setattr(protocol, 'ROOT', tmp_path)
    lock_path = tmp_path / 'h100-campaign.lock'
    lock_path.touch()
    monkeypatch.delenv('SCALE72_CAMPAIGN_LOCK_FD', raising=False)
    stream = prepare.campaign_lock()
    assert not isinstance(stream, int)
    stream.close()
    descriptor = os.open(lock_path, os.O_RDWR)
    try:
        monkeypatch.setenv('SCALE72_CAMPAIGN_LOCK_FD', str(descriptor))
        assert prepare.campaign_lock() == descriptor
    finally:
        os.close(descriptor)
