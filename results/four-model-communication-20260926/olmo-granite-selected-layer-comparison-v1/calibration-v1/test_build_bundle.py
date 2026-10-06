"""Exercise accepted metadata inputs and immutable calibration bundle gates."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import tarfile

import pytest

ROOT = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('calibration_builder_tested', ROOT / 'build_bundle.py')
assert spec and spec.loader
builder = importlib.util.module_from_spec(spec)
spec.loader.exec_module(builder)


def reviewed_test_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    # Synthetic code only exercises the packaging review/hash gates. Scientific
    # input metadata below comes from the actual accepted study artifacts.
    for name in builder.FILES:
        (tmp_path / name).write_text('# synthetic packaging fixture\n')
    review = {'schema': 'olmo-granite-selected-layer-calibration-code-review/v1',
              'verdict': 'APPROVE_TRAIN_ONLY_LAYER_CALIBRATION_CODE', 'approved': True,
              'files': {name: builder.bind(tmp_path / name) for name in builder.FILES}, **builder.FLAGS}
    (tmp_path / 'code-review-v1.json').write_text(json.dumps(review))
    monkeypatch.setattr(builder, 'ROOT', tmp_path)
    return tmp_path


def test_real_accepted_metadata_build_is_flat_and_has_no_tensors(tmp_path, monkeypatch):
    root = reviewed_test_root(tmp_path, monkeypatch)
    built = builder.build()
    config = json.loads((root / 'protocol-h100-v1.json').read_text())
    assert config['algorithm']['fit_documents'] == 32
    assert config['algorithm']['selection_documents'] == 32
    assert config['algorithm']['outer_documents'] == 64
    assert config['source_manifest']['sha256'] == 'bb1b92f94e9eade597dae715ae1cefd4ed3bcf9d13e31008e24647e7e62c01df'
    assert config['cases']['sha256'] == '97720edec35e67686046342f0264d2e29244472987a051b7edceec32c9d10266'
    assert config['cuda']['protected_pid'] == 68068
    assert config['tensor_budget']['tensor_files_created'] == 0
    manifest = json.loads((root / 'upload-manifest-v1.json').read_text())
    with tarfile.open(root / 'code-config-data-v1.tar.gz') as archive:
        members = archive.getmembers()
        assert len(members) == built['files']
        assert {m.name for m in members} == set(manifest['files'])
        assert all(m.isfile() and Path(m.name).name == m.name and not m.name.endswith('.pt') for m in members)
    with pytest.raises(FileExistsError):
        builder.build()


def test_modified_reviewed_driver_rejected(tmp_path, monkeypatch):
    root = reviewed_test_root(tmp_path, monkeypatch)
    (root / 'calibrate_layers.py').write_text('# changed after review\n')
    with pytest.raises(ValueError, match='code changed after review'):
        builder.inputs()
    assert not (root / 'protocol-h100-v1.json').exists()


def test_symlinked_payload_rejected(tmp_path):
    target = tmp_path / 'real.json'
    target.write_text('{}')
    linked = tmp_path / 'link.json'
    linked.symlink_to(target)
    with pytest.raises(ValueError, match='regular metadata'):
        builder.bind(linked)


def test_tensor_payload_rejected(tmp_path):
    path = tmp_path / 'weights.pt'
    path.write_bytes(b'not loaded')
    with pytest.raises(ValueError, match='regular metadata'):
        builder.bind(path)
