import json
from unittest.mock import Mock

import pytest

import launch_transfer_dev_lily as dev


def fixture_run(root):
    attempt = 'train-v004-lily-test'
    native = 'native-v004-lily-test'
    directory = root / 'runs' / attempt
    result = directory / 'result'
    result.mkdir(parents=True)
    for path, value in [
        (directory / 'supervisor-status.json', dict(stage='completed', returncode=0)),
        (result / 'status.json', dict(stage='complete')),
        (directory / 'stage-config.json', dict(phase='train', native_attempt=native)),
        (result / 'manifest.json', dict(args=dict(phase='train', mode='joint', seed=20261016)))]:
        path.write_text(json.dumps(value))
    return dict(diagnostic_id='joint128-controls', training_attempt=attempt,
                native_attempt=native, checkpoint=str(result / 'best.pt'), checkpoint_sha256='a' * 64)


def test_completed_training_and_command(tmp_path):
    config = fixture_run(tmp_path)
    assert dev.verify_training_complete(tmp_path, config)['development_only']
    command = dev.dev_worker_command(tmp_path, tmp_path / 'diagnostic', config)
    assert command[4] == 'evaluate'
    assert command[-11:] == ['--checkpoint', config['checkpoint'], '--mode', 'joint',
                            '--split', 'dev', '--cases', '12', '--budgets', '16384', '32768']
    assert '--eval-cases' not in command
    assert '--training-budgets' not in command
    assert command[command.index('--seed') + 1] == '20261016'


@pytest.mark.parametrize('status', [dict(stage='running'), dict(stage='failed', returncode=1),
                                   dict(stage='completed', returncode=1)])
def test_training_not_complete_refuses_before_checkpoint_checks(tmp_path, status):
    config = fixture_run(tmp_path)
    (tmp_path / 'runs' / config['training_attempt'] / 'supervisor-status.json').write_text(json.dumps(status))
    source, _ = dev.dev_sources(config)
    namespace = {'__name__': 'test'}
    exec(source[:source.rfind('\nprint(json.dumps(admit(')], namespace)
    checkpoint_verifier = Mock()
    namespace['original_verify_stage'] = checkpoint_verifier
    with pytest.raises(RuntimeError, match='completed successfully'):
        namespace['verify_stage'](tmp_path, dict(config, phase='train'))
    checkpoint_verifier.assert_not_called()


def test_wrong_checkpoint_training_or_seed_refuses(tmp_path):
    config = fixture_run(tmp_path)
    with pytest.raises(RuntimeError, match='belong'):
        dev.verify_training_complete(tmp_path, dict(config, checkpoint=str(tmp_path / 'other.pt')))
    manifest = tmp_path / 'runs' / config['training_attempt'] / 'result/manifest.json'
    manifest.write_text(json.dumps(dict(args=dict(phase='train', mode='affine', seed=20261016))))
    with pytest.raises(RuntimeError, match='mode/seed'):
        dev.verify_training_complete(tmp_path, config)


def test_remote_composition_retains_gates_locks_and_evaluation(tmp_path):
    config = fixture_run(tmp_path)
    source, supervisor = dev.dev_sources(config)
    compile(source, '<admission>', 'exec')
    compile(supervisor, '<supervisor>', 'exec')
    namespace = {'__name__': 'test'}
    exec(source[:source.rfind('\nprint(json.dumps(admit(')], namespace)
    namespace['original_verify_stage'] = Mock(return_value={'passed': True})
    assert namespace['verify_stage'](tmp_path, dict(config, phase='train')) == {'passed': True}
    assert namespace['STAGE_CONFIG']['phase'] == 'evaluate'
    assert 'pass_fds=tuple(descriptors)' in source
    assert 'pass_fds=tuple(descriptors)' in supervisor
    assert "attempt.startswith('dev-v004-lily-'" in source
    directory = tmp_path / 'diagnostic'
    directory.mkdir()
    command = namespace['stage_worker_command'](tmp_path, directory, dict(config, phase='train'))
    assert command[4] == 'evaluate'
    second = tmp_path / 'duplicate'
    second.mkdir()
    with pytest.raises(FileExistsError):
        namespace['stage_worker_command'](tmp_path, second, dict(config, phase='train'))
    assert json.loads((directory / 'training-completion.json').read_text())['training_attempt'] == config['training_attempt']


def test_intent_is_unique_per_identifier_and_blocks_duplicate(tmp_path, monkeypatch):
    config = fixture_run(tmp_path)
    monkeypatch.setattr(dev, '__file__', str(tmp_path / 'operator.py'))
    intent = tmp_path / 'launch-transfer-dev-joint128-controls-lily-intent.json'
    intent.write_text('{}')
    remote = Mock()
    monkeypatch.setattr(dev.subprocess, 'run', remote)
    argv = [part for key, value in config.items() for part in ('--' + key.replace('_', '-'), value)]
    with pytest.raises(FileExistsError):
        dev.main(argv)
    remote.assert_not_called()


@pytest.mark.parametrize('identifier', ['../escape', 'two words', '', 'A', 'a' * 49])
def test_invalid_identifier_refused(tmp_path, identifier):
    config = fixture_run(tmp_path)
    with pytest.raises(ValueError, match='identifier'):
        dev.verify_training_complete(tmp_path, dict(config, diagnostic_id=identifier))
