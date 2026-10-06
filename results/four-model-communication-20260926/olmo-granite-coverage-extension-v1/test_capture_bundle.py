"""Exercise actual frozen new data across producer, packaging and transport."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path, PurePosixPath
import shutil

import pytest

ROOT = Path(__file__).resolve().parent


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


builder = load('coverage_capture_builder_test', ROOT/'build_capture_bundle.py')
producer = load('coverage_capture_producer_test', ROOT/'capture_phase.py')
operator = load('coverage_capture_operator_test', ROOT/'operate_capture.py')


@pytest.fixture
def isolated_review(tmp_path, monkeypatch):
    for name in builder.REVIEWED_FILES:
        target = tmp_path/name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT/name, target)
    review = {'schema': 'olmo-granite-coverage-extension-capture-code-review/v1',
              'verdict': 'APPROVE_SOURCE_CAPTURE_IMPLEMENTATION', 'approved': True,
              'files': {name: builder.binding(tmp_path/name, tmp_path/name)
                        for name in builder.REVIEWED_FILES}, **builder.FLAGS}
    builder.write(tmp_path/'capture-code-review-v1.json', review)
    monkeypatch.setattr(builder, 'STUDY', tmp_path)
    monkeypatch.setattr(builder, 'ROOT', tmp_path/'capture-v1')
    return tmp_path


def test_actual_new_data_and_approved_source_runtime(monkeypatch, isolated_review):
    config = builder.protocol()
    paths = {str(builder.REMOTE/Path(name).name): isolated_review/name for name in builder.SOURCES}
    paths[config['manifest']['path']] = builder.HELPERS/'roster-manifest-v1.json'
    check = producer.check
    monkeypatch.setattr(producer, 'check', lambda record: check({**record, 'path': str(paths[record['path']])}))
    producer.validate_config(config)
    actual = producer.load_inputs(config)
    assert len(actual['ordered_ids']) == 2112
    assert all(actual['by_id'][key]['study_split']=='training' for key in actual['ordered_ids'][:2048])
    assert all(actual['by_id'][key]['study_split']=='candidate_validation' for key in actual['ordered_ids'][2048:])
    assert config['capture']['reused_cases'] == 0
    assert config['capture']['total_raw_bytes'] == 870674595840
    assert config['lock']['path'].endswith('/.counterfactual-cuda-fp32.lock')


def test_review_rejects_changed_producer(isolated_review):
    with (isolated_review/'capture_phase.py').open('a') as f:
        f.write('\n# changed\n')
    with pytest.raises(ValueError, match='reviewed input changed'):
        builder.protocol()


def test_exact_archive_transport_and_no_overwrite(isolated_review):
    receipt = builder.build()
    base = operator.transport()
    base.ROOT = builder.ROOT
    base.REMOTE_ROOT = PurePosixPath(str(builder.REMOTE_ROOT))
    base.REMOTE_CODE = PurePosixPath(str(builder.REMOTE))
    manifest, manifest_sha, archive_sha, config_sha = base._local_bundle('h100')
    assert len(manifest['files']) == 11
    assert manifest['contains_tensors'] is False
    assert manifest_sha == receipt['manifest']['sha256']
    assert archive_sha == receipt['archive']['sha256']
    assert config_sha == receipt['config']['sha256']
    with pytest.raises(FileExistsError):
        builder.build()
    config = json.loads((builder.ROOT/'protocol-h100-v1.json').read_text())
    assert config['cuda']['minimum_free_bytes'] == 50<<30
    assert config['capture']['dev_continuation_or_target_forward_allowed'] is False
