import hashlib
import json
from unittest.mock import Mock

import pytest

import launch_transfer_natural_lily as natural


def config():
    return dict(diagnostic_id='native-headroom', native_attempt='native-v004-lily-test')


def fixture_bundle(root, monkeypatch):
    bundle = root / 'natural-data-v001'
    bundle.mkdir()
    files = {}
    manifest = dict(dataset='THUDM/LongBench-v2', revision='2b48e494f2c7a2f0af81aae178e05c7e1dde0fe9',
                    document_splits_disjoint=True, final_outcomes_seen=False, files={})
    for split, count in [('train', 128), ('dev', 48), ('final', 128)]:
        raw = json.dumps([{'fixture': split}] * count).encode()
        (bundle / (split + '.json')).write_bytes(raw)
        files[split + '.json'] = hashlib.sha256(raw).hexdigest()
        manifest['files'][split + '.json'] = dict(sha256=files[split + '.json'], cases=count)
    raw = json.dumps(manifest).encode()
    (bundle / 'manifest.json').write_bytes(raw)
    files['manifest.json'] = hashlib.sha256(raw).hexdigest()
    monkeypatch.setattr(natural, 'FROZEN_FILES', files)
    audit = dict(passed=True, outcomes_loaded_or_seen=False, bundle=str(bundle),
                 bundle_manifest_sha256=files['manifest.json'], frozen_file_sha256=files,
                 verifier_source_sha256=natural.VERIFIER_FILES, document_splits_disjoint=True,
                 expected_counts_per_budget=dict(train=64, dev=24, final=64), cases=[{}] * 304,
                 source=dict(path=natural.SOURCE, revision=natural.SOURCE.rsplit('/', 1)[1]),
                 target=dict(path=natural.TARGET, revision=natural.TARGET.rsplit('/', 1)[1]))
    directory = root / 'natural-audit-v001'
    directory.mkdir()
    path = directory / 'verification.json'
    path.write_text(json.dumps(audit))
    return bundle, path, audit


def test_frozen_bundle_and_cpu_audit_binding(tmp_path, monkeypatch):
    _, _, _ = fixture_bundle(tmp_path, monkeypatch)
    result = natural.verify_natural(tmp_path, config())
    assert result['cpu_verified_cases'] == 304
    assert result['cases_per_budget'] == 24
    assert result['split'] == 'dev'
    assert result['transfer_validated'] is False


@pytest.mark.parametrize('filename', ['manifest.json', 'train.json', 'dev.json', 'final.json'])
def test_changed_frozen_file_refuses(tmp_path, monkeypatch, filename):
    bundle, _, _ = fixture_bundle(tmp_path, monkeypatch)
    with (bundle / filename).open('a') as stream:
        stream.write(' ')
    with pytest.raises(RuntimeError, match='frozen natural file changed'):
        natural.verify_natural(tmp_path, config())


@pytest.mark.parametrize('field,value', [('passed', False), ('passed', 1),
    ('outcomes_loaded_or_seen', True), ('frozen_file_sha256', {}),
    ('bundle_manifest_sha256', 'bad'), ('verifier_source_sha256', {}), ('cases', []),
    ('source', dict(path='/wrong', revision='wrong'))])
def test_unbound_or_failed_cpu_audit_refuses(tmp_path, monkeypatch, field, value):
    _, path, audit = fixture_bundle(tmp_path, monkeypatch)
    audit[field] = value
    path.write_text(json.dumps(audit))
    with pytest.raises(RuntimeError, match='audit'):
        natural.verify_natural(tmp_path, config())


def test_worker_selects_only_natural_dev_native_phase(tmp_path):
    command = natural.natural_worker_command(tmp_path, tmp_path / 'attempt', config())
    assert command[4] == 'natural-native'
    assert command[-9:] == ['--natural-bundle', str(tmp_path / 'natural-data-v001'),
                            '--split', 'dev', '--cases', '24', '--budgets', '16384', '32768']
    assert '--checkpoint' not in command
    assert command[command.index('--seed') + 1] == '20261016'


def test_remote_composition_original_native_gate_and_duplicate_guard(tmp_path, monkeypatch):
    fixture_bundle(tmp_path, monkeypatch)
    source, supervisor = natural.natural_sources(config())
    compile(source, '<admission>', 'exec')
    compile(supervisor, '<supervisor>', 'exec')
    namespace = {'__name__': 'test'}
    exec(source[:source.rfind('\nprint(json.dumps(admit(')], namespace)
    native_gate = Mock(return_value={'passed': True})
    namespace['original_verify_stage'] = native_gate
    assert namespace['verify_stage'](tmp_path, config()) == {'passed': True}
    native_gate.assert_called_once_with(tmp_path, dict(config(), phase='calibrate'))
    assert namespace['STAGE_CONFIG']['phase'] == 'natural-native'
    assert 'pass_fds=tuple(descriptors)' in source
    assert 'pass_fds=tuple(descriptors)' in supervisor
    directory = tmp_path / 'attempt'
    directory.mkdir()
    command = namespace['stage_worker_command'](tmp_path, directory, config())
    assert command[4] == 'natural-native'
    assert (directory / 'natural-admission-audit.json').exists()
    second = tmp_path / 'second'
    second.mkdir()
    with pytest.raises(FileExistsError):
        namespace['stage_worker_command'](tmp_path, second, config())


def test_local_intent_blocks_duplicate_ssh(tmp_path, monkeypatch):
    monkeypatch.setattr(natural, '__file__', str(tmp_path / 'operator.py'))
    (tmp_path / 'launch-transfer-natural-native-headroom-lily-intent.json').write_text('{}')
    remote = Mock()
    monkeypatch.setattr(natural.subprocess, 'run', remote)
    with pytest.raises(FileExistsError):
        natural.main(['--diagnostic-id', 'native-headroom', '--native-attempt', 'native-v004-lily-test'])
    remote.assert_not_called()
