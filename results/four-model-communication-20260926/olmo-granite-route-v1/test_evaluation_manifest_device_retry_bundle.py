"""The CPU-validator repair changes only digest semantics and isolated output paths."""
from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path
import tarfile

STUDY = Path(__file__).resolve().parent


def load(name, filename):
    spec = importlib.util.spec_from_file_location(name, STUDY / filename)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


subject = load('readiness_retry_builder_test', 'build_evaluation_manifest_device_retry_bundle.py')
previous = load('readiness_retry_previous_builder_test', 'build_evaluation_bundle.py')


def accepted_inputs(monkeypatch):
    monkeypatch.setattr(previous, 'TRAIN', STUDY / 'training-admission-retry-v1')
    return previous.inputs()


def test_retry_protocol_preserves_every_scientific_and_prerequisite_binding(monkeypatch):
    resolved = accepted_inputs(monkeypatch)
    old = previous.protocol(resolved)
    new = subject.protocol(resolved)
    normalized = copy.deepcopy(new)
    for key in ('training_acceptance', 'training_physical_closure'):
        normalized[key]['path'] = old[key]['path']
    normalized['code'] = old['code']
    normalized['output_root'] = old['output_root']
    assert normalized == old
    assert subject.TRAIN == STUDY / 'training-admission-retry-v1'
    assert subject.ROOT == STUDY / 'evaluation-manifest-device-retry-v1'
    assert new['code']['driver']['sha256'] == subject.digest(STUDY / 'eval_phase_manifest_device_retry.py')
    assert new['code']['launcher']['sha256'] == subject.digest(STUDY / 'launch_evaluation_manifest_device_retry.py')
    assert new['training_result'] == old['training_result']


def test_retry_archive_stages_corrected_code_under_canonical_remote_names(tmp_path, monkeypatch):
    resolved = accepted_inputs(monkeypatch)
    review = tmp_path / 'evaluation-code-review-v6.json'
    review.write_text('{}\n')
    resolved['review_path'] = review
    root = tmp_path / 'bundle'
    root.mkdir()
    monkeypatch.setattr(subject, 'ROOT', root)
    monkeypatch.setattr(subject, 'inputs', lambda: resolved)
    result = subject.build()
    with tarfile.open(root / 'code-config-data-v1.tar.gz') as archive:
        assert set(archive.getnames()) == {
            'eval_phase.py', 'launch_evaluation.py', 'protocol-h100-v1.json',
            'training-independent-acceptance-v1.json', 'training-physical-closure-v1.json',
            'evaluation-code-review-v6.json',
        }
        for remote, local in [('eval_phase.py', 'eval_phase_manifest_device_retry.py'),
                              ('launch_evaluation.py', 'launch_evaluation_manifest_device_retry.py')]:
            stream = archive.extractfile(remote)
            assert stream is not None and stream.read() == (STUDY / local).read_bytes()
    config = json.loads((root / 'protocol-h100-v1.json').read_text())
    assert result['config']['sha256'] == subject.digest(root / 'protocol-h100-v1.json')
    assert config['output_root'].endswith('/evaluation-manifest-device-retry-v1/attempt-v1')


def test_postprocessor_changes_only_evaluation_root():
    original = (STUDY / 'evaluate_route.py').read_text()
    new = (STUDY / 'evaluate_route_manifest_device_retry.py').read_text()
    assert new == original.replace("ROOT = STUDY / 'evaluation-v1'", "ROOT = STUDY / 'evaluation-manifest-device-retry-v1'")
