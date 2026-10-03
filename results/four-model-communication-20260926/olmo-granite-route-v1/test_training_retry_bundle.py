"""Admission recovery changes deployment paths, never the frozen experiment."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import tarfile

import pytest

STUDY = Path(__file__).resolve().parent


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


original = load('original_training_builder_recovery_test', STUDY / 'build_training_bundle.py')
retry = load('retry_training_builder_test', STUDY / 'build_training_admission_retry_bundle.py')


def prepared(tmp_path, monkeypatch):
    monkeypatch.setattr(retry, 'ROOT', tmp_path)
    (tmp_path / 'initialized-adapter-manifest.json').write_bytes(
        (STUDY / 'training-v1/initialized-adapter-manifest.json').read_bytes())
    return original.inputs()


def test_actual_protocol_changes_only_deployment_bindings(tmp_path, monkeypatch):
    resolved = prepared(tmp_path, monkeypatch)
    candidate = retry.protocol(resolved)
    baseline = json.loads((STUDY / 'training-v1/protocol-h100-v1.json').read_text())
    allowed = {'capture_acceptance', 'capture_physical_closure',
               'initialized_adapter_manifest', 'code', 'output_root'}
    assert {k for k in candidate if candidate[k] != baseline[k]} == allowed
    for key in allowed - {'code', 'output_root'}:
        assert candidate[key]['bytes'] == baseline[key]['bytes']
        assert candidate[key]['sha256'] == baseline[key]['sha256']
        assert candidate[key]['path'] == baseline[key]['path'].replace(
            '/training-v1/', '/training-admission-retry-v1/')
    assert candidate['output_root'] == baseline['output_root'].replace(
        '/training-v1/', '/training-admission-retry-v1/')
    assert candidate['code']['driver']['path'].endswith('/code-v1/train_phase.py')
    assert candidate['code']['launcher']['path'].endswith('/code-v1/launch_training.py')


def test_retry_stages_original_remote_filenames_once(tmp_path, monkeypatch):
    resolved = prepared(tmp_path, monkeypatch)
    monkeypatch.setattr(retry, 'inputs', lambda: resolved)
    retry.build()
    manifest = json.loads((tmp_path / 'upload-manifest-v1.json').read_text())
    assert len(manifest['files']) == 7
    assert 'train_phase.py' in manifest['files']
    assert 'launch_training.py' in manifest['files']
    assert not any('_admission_retry' in name for name in manifest['files'])
    assert (tmp_path / 'upload-v1/train_phase.py').read_bytes() == (
        STUDY / 'train_phase_admission_retry.py').read_bytes()
    assert (tmp_path / 'upload-v1/launch_training.py').read_bytes() == (
        STUDY / 'launch_training_admission_retry.py').read_bytes()
    with tarfile.open(tmp_path / 'code-config-data-v1.tar.gz') as archive:
        assert set(archive.getnames()) == set(manifest['files'])
    with pytest.raises(FileExistsError, match='already exists'):
        retry.build()


def test_retry_requires_its_own_code_review():
    assert retry.ROOT != original.ROOT
    assert retry.REMOTE_ROOT != original.REMOTE_ROOT
    if not (retry.ROOT / 'training-code-review-v2.json').exists():
        with pytest.raises(FileNotFoundError, match='training-code-review-v2.json'):
            retry.inputs()


def test_evaluation_uses_only_accepted_retry_training(tmp_path, monkeypatch):
    entry = load('evaluation_retry_entry_test', STUDY / 'build_evaluation_after_training_retry.py')
    evaluation = entry.builder()
    assert evaluation.TRAIN == STUDY / 'training-admission-retry-v1'
    assert evaluation.ROOT == STUDY / 'evaluation-v1'
    training = tmp_path / 'missing-retry-acceptance'
    output = tmp_path / 'evaluation'
    training.mkdir()
    output.mkdir()
    monkeypatch.setattr(evaluation, 'TRAIN', training)
    monkeypatch.setattr(evaluation, 'ROOT', output)
    with pytest.raises(FileNotFoundError, match='training-independent-acceptance-v1.json'):
        evaluation.build()
    assert list(output.iterdir()) == []
