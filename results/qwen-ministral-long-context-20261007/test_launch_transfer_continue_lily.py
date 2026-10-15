import hashlib
import json
from unittest.mock import Mock

import pytest

import launch_transfer_continue_lily as follow
from test_launch_transfer_dev_lily import fixture_run


def previous(root, start=60, steps=128):
    config = fixture_run(root)
    config['segment_id'] = config.pop('diagnostic_id')
    config['prior_attempt'] = config.pop('training_attempt')
    result = root / 'runs' / config['prior_attempt'] / 'result'
    manifest = json.loads((result / 'manifest.json').read_text())
    manifest['args'].update(training_budgets=[16384, 32768], training_index_policy='per-budget',
                            natural_bundle=None, steps=steps, calibration_cases=start)
    (result / 'manifest.json').write_text(json.dumps(manifest))
    rows = [dict(step=i + 1, budget=[16384, 32768][i % 2],
                 case_id=follow.expected_case_id(20261016, [16384, 32768][i % 2], start + i // 2),
                 case_hash=hashlib.sha256(str(i).encode()).hexdigest()) for i in range(steps)]
    (result / 'training.jsonl').write_text('\n'.join(json.dumps(row) for row in rows) + '\n')
    return config, result, rows


def test_derive124_and_explicit_optimizer_reset(tmp_path):
    config, _, _ = previous(tmp_path)
    plan = follow.continuation_plan(tmp_path, config)
    assert plan['next_calibration_cases'] == 124
    assert plan['completed_per_budget'] == {16384: 64, 32768: 64}
    assert plan['optimizer_reset'] is True
    assert plan['optimizer_state_restored'] is False
    command = follow.continue_worker_command(tmp_path, tmp_path / 'new', config, plan)
    assert command[-2:] == ['--calibration-cases', '124']
    for flag, value in [('--steps', '128'), ('--mode', 'joint'), ('--learning-rate', '3e-6'),
                        ('--seed', '20261016'), ('--dev-cases', '12'), ('--evaluate-every', '32'),
                        ('--training-index-policy', 'per-budget')]:
        assert command[command.index(flag) + 1] == value
    assert follow.expected_case_id(20261016, 16384, 102) == 'train-b16384-lookup-00102-F7816683C7'


@pytest.mark.parametrize('update', [dict(training_budgets=[32768, 16384]),
    dict(training_budgets=[16384, 32768, 16384]), dict(training_index_policy='sequential'),
    dict(natural_bundle='/data'), dict(steps=127), dict(calibration_cases=-1)])
def test_unsupported_schedule_refused(tmp_path, update):
    config, result, _ = previous(tmp_path)
    manifest = json.loads((result / 'manifest.json').read_text())
    manifest['args'].update(update)
    (result / 'manifest.json').write_text(json.dumps(manifest))
    with pytest.raises(RuntimeError, match='unsupported or nonuniform'):
        follow.continuation_plan(tmp_path, config)


@pytest.mark.parametrize('mutation', ['gap', 'budget', 'duplicate', 'index', 'truncated'])
def test_noncontiguous_or_reused_rows_refused(tmp_path, mutation):
    config, result, rows = previous(tmp_path)
    if mutation == 'gap':
        rows[5]['step'] = 7
    elif mutation == 'budget':
        rows[5]['budget'] = 16384
    elif mutation == 'duplicate':
        rows[5]['case_hash'] = rows[4]['case_hash']
    elif mutation == 'index':
        rows[5]['case_id'] = follow.expected_case_id(20261016, 32768, 999)
    else:
        rows.pop()
    (result / 'training.jsonl').write_text('\n'.join(json.dumps(row) for row in rows))
    with pytest.raises(RuntimeError, match='prior training'):
        follow.continuation_plan(tmp_path, config)


def test_running_previous_refused_before_checkpoint_access(tmp_path):
    config, result, _ = previous(tmp_path)
    (result.parent / 'supervisor-status.json').write_text(json.dumps(dict(stage='running')))
    with pytest.raises(RuntimeError, match='completed successfully'):
        follow.continuation_plan(tmp_path, config)


def test_composition_retains_native_checkpoint_gate_and_four_locks(tmp_path):
    config, _, _ = previous(tmp_path)
    source, supervisor = follow.continue_sources(config)
    compile(source, '<admission>', 'exec')
    compile(supervisor, '<supervisor>', 'exec')
    namespace = {'__name__': 'test'}
    exec(source[:source.rfind('\nprint(json.dumps(admit(')], namespace)
    verifier = Mock(return_value={'passed': True})
    namespace['original_verify_stage'] = verifier
    assert namespace['verify_stage'](tmp_path, dict(config, phase='train')) == {'passed': True}
    verifier.assert_called_once()
    assert 'pass_fds=tuple(descriptors)' in source
    assert 'pass_fds=tuple(descriptors)' in supervisor
    directory = tmp_path / 'next'
    directory.mkdir()
    command = namespace['stage_worker_command'](tmp_path, directory, dict(config, phase='train'))
    assert command[-2:] == ['--calibration-cases', '124']
    assert json.loads((directory / 'continuation-plan.json').read_text())['optimizer_reset'] is True
    second = tmp_path / 'second'
    second.mkdir()
    with pytest.raises(FileExistsError):
        namespace['stage_worker_command'](tmp_path, second, dict(config, phase='train'))


def test_local_segment_intent_blocks_ssh(tmp_path, monkeypatch):
    config, _, _ = previous(tmp_path)
    monkeypatch.setattr(follow, '__file__', str(tmp_path / 'operator.py'))
    (tmp_path / ('launch-transfer-continue-' + config['segment_id'] + '-lily-intent.json')).write_text('{}')
    remote = Mock()
    monkeypatch.setattr(follow.subprocess, 'run', remote)
    argv = [part for key, value in config.items() for part in ('--' + key.replace('_', '-'), value)]
    with pytest.raises(FileExistsError):
        follow.main(argv)
    remote.assert_not_called()
