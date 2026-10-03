"""Exercise actual accepted receipt shapes and the flat transport contract."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path, PurePosixPath
import shutil

import pytest


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ROOT = Path(__file__).resolve().parent
builder = load('route_builder_test', ROOT / 'build_bundle.py')
producer = load('route_producer_integration_test', ROOT / 'capture_phase.py')
operator = load('route_operator_integration_test', ROOT / 'operate.py')


def test_actual_frozen_metadata_crosslinks_and_config(monkeypatch) -> None:
    config = builder.protocol()
    paths = {str(builder.REMOTE / Path(name).name): ROOT / name for name in builder.PINS}
    paths.update({
        str(builder.FIT_REMOTE / 'code-v1/protocol-h100-v1.json'): builder.FIT / 'protocol-h100-v1.json',
        str(builder.FIT_REMOTE / 'code-v1/selection-v1.json'): builder.FIT / 'selection-v1.json',
        str(builder.FIT_REMOTE / 'attempt-v1/run-v1/result.json'): builder.FIT / 'retrieved-v4/run-v1/result.json',
        str(builder.FIT_REMOTE / 'attempt-v1/run-v1/source/captures.json'): builder.FIT / 'retrieved-v4/run-v1/source/captures.json',
        config['manifest']['path']: builder.HELPERS / 'roster-manifest-v1.json',
    })
    original_check = producer.check

    def local_check(record):
        # Only relocate the immutable file; retain its original bytes/SHA checks.
        return original_check({**record, 'path': str(paths[record['path']])})

    monkeypatch.setattr(producer, 'check', local_check)
    producer.validate_config(config)
    loaded = producer.load_inputs(config)
    assert len(loaded['ordered_ids']) == 2112
    assert len(loaded['reuse_ids']) == 20
    assert loaded['fit_acceptance']['classification'] == 'FIT_IMPROVED'
    assert loaded['data']['initialization_ids'] != loaded['ordered_ids'][:16]


def test_exact_archive_consumed_by_existing_transport(tmp_path, monkeypatch) -> None:
    for name in builder.PINS:
        target = tmp_path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, target)
    monkeypatch.setattr(builder, 'ROOT', tmp_path)
    receipt = builder.build()
    transport = operator.transport()
    transport.ROOT = tmp_path
    transport.REMOTE_ROOT = PurePosixPath(str(builder.REMOTE_ROOT))
    transport.REMOTE_CODE = PurePosixPath(str(builder.REMOTE))
    manifest, manifest_sha, archive_sha, config_sha = transport._local_bundle('h100')
    assert len(manifest['files']) == 13
    assert manifest_sha == receipt['manifest']['sha256']
    assert archive_sha == receipt['archive']['sha256']
    assert config_sha == receipt['config']['sha256']
    assert manifest['contains_tensors'] is False
    with pytest.raises(FileExistsError):
        builder.build()
    config = json.loads((tmp_path / 'protocol-h100-v1.json').read_text())
    assert config['cuda']['minimum_free_bytes'] == 50 << 30
    assert config['cuda']['minimum_host_available_bytes'] == 64 << 30
