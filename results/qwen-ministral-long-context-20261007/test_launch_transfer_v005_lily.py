import hashlib
import json
from pathlib import Path
from unittest.mock import Mock
from types import SimpleNamespace

import pytest

import launch_transfer_v005_lily as launch


def prepared():
    return dict(version='src-v005', destination_host=launch.base.HOST,
                destination_directory=launch.base.ROOT + '/src-v005', archive_sha256='1' * 64,
                files=dict(launch.base.FILES, **{'tokenization.py': '2' * 64}))


def config(phase='native'):
    return dict(phase=phase, diagnostic_id='nfc-prerequisite',
                native_attempt='native-v005-lily-prereq' if phase == 'natural-native' else None)


def audit_fixture(root, monkeypatch):
    bundle = root / 'natural-data-v001'
    bundle.mkdir()
    files = {}
    for name in launch.natural.FROZEN_FILES:
        raw = name.encode()
        (bundle / name).write_bytes(raw)
        files[name] = hashlib.sha256(raw).hexdigest()
    monkeypatch.setattr(launch.natural, 'FROZEN_FILES', files)
    deployed = root / 'src-v005'
    deployed.mkdir()
    manifest = deployed / 'deployment.json'
    manifest.write_text(json.dumps(prepared()))
    old = root / 'natural-audit-v001'
    old.mkdir()
    prior = old / 'verification.json'
    prior.write_text(json.dumps(dict(passed=True, frozen_file_sha256=files,
                                    source=dict(path=launch.base.SOURCE), target=dict(path=launch.base.TARGET))))
    audit = dict(passed=True, source_version='src-v005', case_counts_per_budget=dict(train=64, dev=24, final=64),
                 deployment_source_sha256=prepared()['files'], frozen_file_sha256=files,
                 source_revision=launch.base.SOURCE.rsplit('/', 1)[1], target_revision=launch.base.TARGET.rsplit('/', 1)[1],
                 case_count=304, prefix_checks=608, tokenizer_offset_checks=1216,
                 outcomes_loaded_or_seen=False, model_weights_loaded=False, gpu_work_performed=False,
                 cuda_visible_devices='', verifier_source_sha256='verifier-sha', cases=[{}] * 304,
                 deployment_manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
                 prior_length_audit_sha256=hashlib.sha256(prior.read_bytes()).hexdigest(),
                 synthetic_regression=dict(passed=True, cases=36, prefix_checks=72, seed=20261016, split='dev',
                                           baseline_tokenization_sha256=launch.base.FILES['tokenization.py']))
    output = root / 'natural-alignment-v002'
    output.mkdir()
    path = output / 'verification.json'
    path.write_text(json.dumps(audit))
    return path, audit


def test_load_prepared_requires_exact_archive_and_only_tokenizer_change(tmp_path):
    value = prepared()
    directory = tmp_path / 'deployment-bundles'
    directory.mkdir()
    (directory / 'src-v005-lily.tar.gz').write_bytes(b'archive')
    value['archive_sha256'] = hashlib.sha256(b'archive').hexdigest()
    path = tmp_path / 'src-v005-lily-prepared.json'
    path.write_text(json.dumps(value))
    assert launch.load_prepared(path) == value
    value['files']['experiment.py'] = '3' * 64
    path.write_text(json.dumps(value))
    with pytest.raises(RuntimeError, match='only tokenization'):
        launch.load_prepared(path)
    value['files']['experiment.py'] = launch.base.FILES['experiment.py']
    value['archive_sha256'] = '4' * 64
    path.write_text(json.dumps(value))
    with pytest.raises(RuntimeError, match='archive hash'):
        launch.load_prepared(path)


@pytest.mark.parametrize('phase', ['native', 'natural-native'])
def test_checked_version_composition_preserves_admission_locks_and_cwd(phase):
    source, supervisor = launch.version_sources(config(phase), prepared(), 'verifier-sha')
    compile(source, '<admission>', 'exec')
    compile(supervisor, '<supervisor>', 'exec')
    namespace = {'__name__': 'test'}
    exec(source[:source.rfind('\nprint(json.dumps(admit(')], namespace)
    assert namespace['FILES'] == prepared()['files']
    assert namespace['ARCHIVE_SHA'] == prepared()['archive_sha256']
    assert "cwd=root / 'src-v005'" in supervisor
    assert 'pass_fds=tuple(descriptors)' in source
    assert 'pass_fds=tuple(descriptors)' in supervisor
    assert 'src-v004' not in source
    assert 'native-v004-lily-prerequisite-audit' not in source
    if phase == 'natural-native':
        assert 'native-v005-lily-prerequisite-audit.json' in source
    prior_gate, alignment_gate = Mock(), Mock()
    namespace['version_previous_verify'] = prior_gate
    namespace['verify_alignment_audit'] = alignment_gate
    namespace['verify_deployment'](Path('/campaign'))
    prior_gate.assert_called_once()
    alignment_gate.assert_called_once_with(Path('/campaign'), prepared()['files'], 'verifier-sha')


def test_v004_manifest_refused_by_v005_admission(tmp_path):
    (tmp_path / 'src-v005').mkdir()
    (tmp_path / 'src-v005/deployment.json').write_text(json.dumps(dict(prepared(), version='src-v004')))
    (tmp_path / 'src-v005-lily-deployment-receipt.json').write_text('{}')
    source, _ = launch.version_sources(config(), prepared(), 'verifier-sha')
    namespace = {'__name__': 'test'}
    exec(source[:source.rfind('\nprint(json.dumps(admit(')], namespace)
    with pytest.raises(RuntimeError, match='deployment manifest'):
        namespace['verify_deployment'](tmp_path)


def test_complete_alignment_audit_binds_all_provenance(tmp_path, monkeypatch):
    audit_fixture(tmp_path, monkeypatch)
    assert launch.verify_alignment_audit(tmp_path, prepared()['files'], 'verifier-sha')['passed']


@pytest.mark.parametrize('field,value', [('passed', False), ('source_version', 'src-v004'),
    ('deployment_source_sha256', {}), ('frozen_file_sha256', {}), ('prefix_checks', 607),
    ('source_revision', 'other'), ('gpu_work_performed', True), ('synthetic_regression', {}),
    ('verifier_source_sha256', 'wrong'), ('prior_length_audit_sha256', 'wrong')])
def test_bad_supplemental_audit_refuses(tmp_path, monkeypatch, field, value):
    path, audit = audit_fixture(tmp_path, monkeypatch)
    audit[field] = value
    path.write_text(json.dumps(audit))
    with pytest.raises(RuntimeError):
        launch.verify_alignment_audit(tmp_path, prepared()['files'], 'verifier-sha')


def test_frozen_file_change_after_alignment_audit_refused(tmp_path, monkeypatch):
    audit_fixture(tmp_path, monkeypatch)
    (tmp_path / 'natural-data-v001/dev.json').write_text('changed')
    with pytest.raises(RuntimeError, match='frozen bundle differs'):
        launch.verify_alignment_audit(tmp_path, prepared()['files'], 'verifier-sha')


def test_native_remote_identifier_blocks_duplicate(tmp_path):
    source, _ = launch.version_sources(config(), prepared(), 'verifier-sha')
    namespace = {'__name__': 'test'}
    exec(source[:source.rfind('\nprint(json.dumps(admit(')], namespace)
    namespace['verify_alignment_audit'] = Mock(return_value=dict(passed=True))
    namespace['version_previous_worker'] = Mock(return_value=['worker'])
    first, second = tmp_path / 'first', tmp_path / 'second'
    first.mkdir()
    second.mkdir()
    assert namespace['worker_command'](tmp_path, first) == ['worker']
    with pytest.raises(FileExistsError):
        namespace['worker_command'](tmp_path, second)


def test_local_identifier_blocks_duplicate_without_ssh(tmp_path, monkeypatch):
    monkeypatch.setattr(launch, '__file__', str(tmp_path / 'operator.py'))
    monkeypatch.setattr(launch, 'load_prepared', Mock(return_value=prepared()))
    # This historical operator intentionally pins its original verifier hash.
    # Exercise duplicate-intent refusal independently of later live helper edits.
    historical_fixture = b'# historical v005 verifier fixture; never executed\n'
    (tmp_path / 'verify_natural_alignment.py').write_bytes(historical_fixture)
    historical_digest = Mock()
    historical_digest.hexdigest.return_value = '4ef143aaf527abea5f08643021190c99fb86b7dd3ccd008fa039707f8546a8a5'
    verifier_hash = Mock(return_value=historical_digest)
    monkeypatch.setattr(launch, 'hashlib', SimpleNamespace(sha256=verifier_hash))
    (tmp_path / 'launch-transfer-v005-native-nfc-prerequisite-lily-intent.json').write_text('{}')
    remote = Mock()
    monkeypatch.setattr(launch.subprocess, 'run', remote)
    with pytest.raises(FileExistsError):
        launch.main(['native', '--diagnostic-id', 'nfc-prerequisite'])
    verifier_hash.assert_called_once_with(historical_fixture)
    remote.assert_not_called()


def test_natural_rejects_v004_native_provenance_before_ssh(monkeypatch):
    remote = Mock()
    monkeypatch.setattr(launch.subprocess, 'run', remote)
    with pytest.raises(SystemExit):
        launch.main(['natural-native', '--diagnostic-id', 'nfc', '--native-attempt', 'native-v004-lily-old'])
    remote.assert_not_called()
