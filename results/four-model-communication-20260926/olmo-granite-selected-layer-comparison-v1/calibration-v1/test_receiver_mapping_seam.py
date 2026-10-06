"""Replay the accepted receiver's layer intervention with small feature widths."""
from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path
import sys

import torch


def load(name, path, expected, monkeypatch):
    assert hashlib.sha256(path.read_bytes()).hexdigest() == expected
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    spec.loader.exec_module(module)
    return module


def test_only_selected_buffer_changes_and_anchor_is_preserved(monkeypatch):
    results = Path(__file__).resolve().parents[2]
    accepted = results / 'phi-granite-selected-layer-comparison-v1/admission-retry-v1/upload-v1'
    load('mesh_rendering', accepted / 'mesh_rendering.py',
         '267cdde5f3754e62c9f2f409ea8293b53c838ae9d8011cf1e89cf5d7a3e5fded', monkeypatch)
    module = load('mapping_seam_adapter', accepted / 'mesh_adapter.py',
                  '9ecff4481e3e849f7f1992339661f79386681f6d22b87dddf78e727b96182840', monkeypatch)
    # The actual layer counts are retained. Reducing only feature widths avoids
    # allocating a production-size adapter for this pure gather/buffer test.
    baseline = module.PositionAwareAdapter(32, 8, 40, 12, rank=4, residual_rank=2)
    candidate = module.PositionAwareAdapter(32, 8, 40, 12, rank=4, residual_rank=2)
    candidate.load_state_dict(baseline.state_dict())
    selected = torch.tensor([i * 31 // 39 for i in range(40)])
    candidate.selected.copy_(selected)
    changed = {name for name, value in baseline.state_dict().items()
               if not torch.equal(value, candidate.state_dict()[name])}
    assert changed == {'selected'}
    source = torch.arange(32 * 3 * 8, dtype=torch.float32).reshape(32, 3, 8)
    features = candidate.features(source)
    assert features.shape == (40, 3, 16)
    for target_layer, source_layer in enumerate(selected.tolist()):
        assert torch.equal(features[target_layer, :, :8], source[source_layer])
        assert torch.equal(features[target_layer, :, 8:], source[0])
    assert candidate.dimensions == baseline.dimensions
    assert candidate.position_feature_schema == baseline.position_feature_schema
    assert not torch.equal(features, baseline.features(source))
