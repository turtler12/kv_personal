from __future__ import annotations
import importlib.util
import json
from pathlib import Path
import pytest

HERE = Path(__file__).resolve().parent

def load(name):
    spec = importlib.util.spec_from_file_location('qwen_training_bundle_test_' + name, HERE / (name + '.py'))
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_review_rejects_changed_code(tmp_path, monkeypatch):
    builder = load('build_training_bundle')
    monkeypatch.setattr(builder, 'ROOT', tmp_path)
    monkeypatch.setattr(builder, 'REVIEWED_FILES', ('producer.py',))
    code = tmp_path / 'producer.py'
    code.write_text('x = 1\n')
    receipt = {'schema': 'qwen-granite-coverage-extension-training-code-review/v1',
               'verdict': 'APPROVE_COVERAGE_EXTENSION_TRAINING_IMPLEMENTATION', 'approved': True,
               'files': {'producer.py': builder.binding(code)}, **builder.FLAGS}
    (tmp_path / 'training-code-review-v1.json').write_text(json.dumps(receipt))
    builder.validate_review()
    code.write_text('x = 2\n')
    with pytest.raises(ValueError, match='input changed after review'):
        builder.validate_review()


def test_metadata_reader_rejects_tensor_and_symlink(tmp_path):
    builder = load('build_training_bundle')
    tensor = tmp_path / 'adapter.pt'
    tensor.write_bytes(b'not read')
    with pytest.raises(ValueError, match='only regular code/metadata'):
        builder.digest(tensor)
    regular = tmp_path / 'regular.json'
    regular.write_text('{}')
    link = tmp_path / 'linked.json'
    link.symlink_to(regular)
    with pytest.raises(ValueError, match='only regular code/metadata'):
        builder.binding(link)


def test_existing_build_output_prevents_any_input_read(tmp_path, monkeypatch):
    builder = load('build_training_bundle')
    monkeypatch.setattr(builder, 'ROOT', tmp_path)
    (tmp_path / 'upload-v1').mkdir()
    monkeypatch.setattr(builder, 'inputs', lambda: pytest.fail('attempted a second build'))
    with pytest.raises(FileExistsError, match='immutable build output'):
        builder.build()


def test_protocol_matches_producer_using_real_accepted_models(tmp_path, monkeypatch):
    builder = load('build_training_bundle')
    producer = load('training_phase')
    fit = builder.read(builder.FIT / 'protocol-gh200-v1.json')
    capture = builder.read(builder.CAPTURE / 'protocol-gh200-v1.json')
    start = builder.read(builder.FIT / 'retrieved-v1/run-v1/training/adapter-fit-endpoint.json')
    seeded = builder.read(builder.FIT / 'retrieved-v1/run-v1/training/adapter-seeded-untrained.json')
    paths = {key: (tmp_path / (key + '.json'), key + '.json') for key in builder.sources()}
    for path, _name in paths.values():
        path.write_text('{}')
    result = builder.protocol({'fit': fit, 'capture': capture, 'paths': paths,
                               'values': {'starting_checkpoint_metadata': start, 'seeded_control_metadata': seeded}})
    assert set(result) == producer.TOP_KEYS
    assert set(result['helpers']) == producer.HELPERS
    assert result['dimensions'] == producer.DIMENSIONS
    assert result['training']['updates'] == producer.UPDATES == 512
    assert result['timeout_seconds'] == producer.TIMEOUT == 3600
    assert result['inner_timeout_seconds'] == producer.INNER_TIMEOUT == 3480
    assert result['starting_checkpoint'] == start['checkpoint']
    assert result['seeded_control_checkpoint'] == seeded['checkpoint']
    assert result['models'] == fit['models']
    assert result['models']['target']['load_dtype'] == 'bfloat16'
    assert set(result['code']) == {'driver', 'launcher', 'collector'}
