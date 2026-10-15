import hashlib
import json
from pathlib import Path
from unittest.mock import Mock

import pytest

import launch_transfer_stage_lily as stage


def config(phase='calibrate'):
    return dict(phase=phase, native_attempt='native-v004-lily-test', checkpoint=None,
                checkpoint_sha256=None)


def write_audit(root, **updates):
    value = dict(passed=True, development_only=True, transfer_validated=False,
                 source_version='src-v004', files=stage.FILES, seed=20261016,
                 native_attempt='native-v004-lily-test')
    value.update(updates)
    (root / 'native-v004-lily-prerequisite-audit.json').write_text(json.dumps(value))


def checkpoint_config(root):
    path = root / 'ridge.pt'
    path.write_bytes(b'checkpoint')
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    path.with_suffix('.json').write_text(json.dumps(dict(name=path.name, sha256=digest)))
    return dict(config('train'), checkpoint=str(path), checkpoint_sha256=digest)


def test_missing_audit_refuses(tmp_path):
    with pytest.raises(FileNotFoundError):
        stage.verify_stage(tmp_path, config())


@pytest.mark.parametrize('updates', [dict(passed=False), dict(passed=1),
    dict(source_version='src-v003'), dict(files={}), dict(seed=20261007),
    dict(native_attempt='different'), dict(development_only=False), dict(transfer_validated=True)])
def test_invalid_native_audit_refuses(tmp_path, updates):
    write_audit(tmp_path, **updates)
    with pytest.raises(RuntimeError, match='native prerequisite'):
        stage.verify_stage(tmp_path, config())


def test_calibration_and_training_commands(tmp_path):
    write_audit(tmp_path)
    assert stage.verify_stage(tmp_path, config())['passed']
    calibration = stage.stage_worker_command(tmp_path, tmp_path / 'attempt', config())
    assert calibration[4] == 'calibrate'
    assert calibration[-8:] == ['--mode', 'affine', '--calibration-cases', '60', '--sample-tokens', '512', '--ridge', '0.01']
    training_config = checkpoint_config(tmp_path)
    stage.verify_stage(tmp_path, training_config)
    training = stage.stage_worker_command(tmp_path, tmp_path / 'attempt', training_config)
    assert training[4] == 'train'
    assert training[-5:] == ['--training-budgets', '16384', '32768', '--training-index-policy', 'per-budget']
    for flag, value in [('--seed', '20261016'), ('--chunk-size', '512'), ('--mode', 'joint'),
                        ('--steps', '128'), ('--learning-rate', '3e-6'), ('--dev-cases', '12'),
                        ('--evaluate-every', '32')]:
        assert training[training.index(flag) + 1] == value


def test_checkpoint_outside_root_refused(tmp_path):
    root = tmp_path / 'campaign'
    root.mkdir()
    write_audit(root)
    outside = checkpoint_config(tmp_path)
    with pytest.raises(RuntimeError, match='inside campaign root'):
        stage.verify_stage(root, outside)


def test_checkpoint_hash_and_receipt_must_both_match(tmp_path):
    write_audit(tmp_path)
    candidate = checkpoint_config(tmp_path)
    candidate['checkpoint_sha256'] = '0' * 64
    with pytest.raises(RuntimeError, match='SHA256 mismatch'):
        stage.verify_stage(tmp_path, candidate)
    candidate = checkpoint_config(tmp_path)
    Path(candidate['checkpoint']).with_suffix('.json').write_text('{}')
    with pytest.raises(RuntimeError, match='SHA256 mismatch'):
        stage.verify_stage(tmp_path, candidate)


def test_remote_composition_preserves_locks_and_calls_stage_gates():
    source, supervisor = stage.stage_sources(config())
    compile(source, '<admission>', 'exec')
    compile(supervisor, '<supervisor>', 'exec')
    assert "attempt.startswith(STAGE_CONFIG['phase']+'-v004-lily-')" in source
    assert 'pass_fds=tuple(descriptors)' in source
    assert 'pass_fds=tuple(descriptors)' in supervisor
    namespace = {'__name__': 'test'}
    exec(source[:source.rfind('\nprint(json.dumps(admit(')], namespace)
    verifier = Mock()
    native_gate = Mock()
    namespace['original_verify_deployment'] = verifier
    namespace['verify_stage'] = native_gate
    root = Path('/campaign')
    namespace['verify_deployment'](root)
    verifier.assert_called_once_with(root)
    native_gate.assert_called_once_with(root, config())


def test_phase_intent_prevents_duplicate_remote_call(tmp_path, monkeypatch):
    monkeypatch.setattr(stage, '__file__', str(tmp_path / 'operator.py'))
    (tmp_path / 'launch-transfer-calibrate-lily-intent.json').write_text('{}')
    remote = Mock()
    monkeypatch.setattr(stage.subprocess, 'run', remote)
    with pytest.raises(FileExistsError):
        stage.main(['calibrate', '--native-attempt', 'native-v004-lily-test'])
    remote.assert_not_called()
