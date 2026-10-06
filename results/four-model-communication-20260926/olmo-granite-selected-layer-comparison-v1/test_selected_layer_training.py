"""Keep the OLMo receiver intervention limited to its accepted layer map."""
from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import pytest
import torch


ROOT = Path(__file__).resolve().parent
PARENT_SHA = "25d0f2922e3f987dfebd0da4f1c73602bc782d7d6dcf26b42ccb6f72d6dee866"


def load(name, path, monkeypatch, expected=None):
    if expected:
        assert hashlib.sha256(path.read_bytes()).hexdigest() == expected
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    spec.loader.exec_module(module)
    return module


def modules(monkeypatch):
    accepted = ROOT.parent / "phi-granite-selected-layer-comparison-v1/admission-retry-v1/upload-v1"
    load("mesh_rendering", accepted / "mesh_rendering.py", monkeypatch,
         "267cdde5f3754e62c9f2f409ea8293b53c838ae9d8011cf1e89cf5d7a3e5fded")
    adapter = load("olmo_receiver_adapter", accepted / "mesh_adapter.py", monkeypatch,
                   "9ecff4481e3e849f7f1992339661f79386681f6d22b87dddf78e727b96182840")
    helper = load("olmo_selected_training", ROOT / "selected_layer_training.py", monkeypatch)
    return adapter.PositionAwareAdapter, helper


def test_only_route_constants_differ_from_reviewed_solver():
    parent = ROOT.parent / "phi-granite-selected-layer-comparison-v1/selected_layer_training.py"
    raw = parent.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == PARENT_SHA
    old, new = ast.parse(raw), ast.parse((ROOT / "selected_layer_training.py").read_bytes())
    assert len(old.body) == len(new.body)
    changed = []
    for a, b in zip(old.body, new.body):
        if ast.dump(a) != ast.dump(b):
            assert isinstance(a, ast.Assign) and isinstance(b, ast.Assign)
            assert isinstance(a.targets[0], ast.Name)
            assert ast.dump(a.targets[0]) == ast.dump(b.targets[0])
            changed.append(a.targets[0].id)
    assert changed == ["DIMENSIONS", "PRIMARY_MONOTONE"]


def test_mapping_matches_real_accepted_calibration(monkeypatch):
    _, helper = modules(monkeypatch)
    calibration = ROOT / "calibration-v1"
    receipt_bytes = (calibration / "calibration-independent-acceptance-v1.json").read_bytes()
    assert hashlib.sha256(receipt_bytes).hexdigest() == "809c708cf54df0b94f9047b4ea8ec8f9bd79a93a4086f26100e9c9d2fcc011f1"
    receipt = json.loads(receipt_bytes)
    raw = Path(receipt["result"]["path"]).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == receipt["result"]["sha256"]
    result = json.loads(raw)
    assert list(helper.PRIMARY_MONOTONE) == result["mapping"]["source_by_target"]
    assert list(helper.NORMALIZED_DEPTH) == result["normalized_depth"]["source_by_target"]
    assert helper.DIMENSIONS == {"source_layers": 32, "source_width": 8192,
                                 "target_layers": 40, "target_width": 2048,
                                 "rank": 256, "residual_rank": 64}


def test_same_seed_parameters_and_mapping_matched_independent_control(monkeypatch):
    base, helper = modules(monkeypatch)
    # Retain real layer counts while shrinking feature widths for a CPU seam test.
    kwargs = dict(rank=4, residual_rank=2)
    torch.manual_seed(2026100222)
    depth = helper.mapped_adapter_class(base, "normalized_depth", torch)(32, 8, 40, 12, **kwargs)
    torch.manual_seed(2026100222)
    selected_class = helper.mapped_adapter_class(base, "primary_monotone", torch)
    candidate = selected_class(32, 8, 40, 12, **kwargs)
    changed = {name for name, value in depth.state_dict().items()
               if not torch.equal(value, candidate.state_dict()[name])}
    assert changed == {"selected"}
    control = selected_class(32, 8, 40, 12, **kwargs)
    control.load_state_dict(candidate.state_dict())
    for name, parameter in candidate.named_parameters():
        other = dict(control.named_parameters())[name]
        assert torch.equal(parameter, other) and parameter.data_ptr() != other.data_ptr()
    assert control._selected_layer_sha256 == candidate._selected_layer_sha256
    source = torch.arange(32 * 3 * 8, dtype=torch.float32).reshape(32, 3, 8)
    features = candidate.features(source)
    for target, selected in enumerate(helper.PRIMARY_MONOTONE):
        assert torch.equal(features[target, :, :8], source[selected])
        assert torch.equal(features[target, :, 8:], source[0])
    assert candidate.dimensions == depth.dimensions
    assert candidate.position_feature_schema == depth.position_feature_schema


def test_initializer_rejects_wrong_map_before_cuda(monkeypatch):
    base, helper = modules(monkeypatch)
    adapter = base(32, 8, 40, 12, rank=4, residual_rank=2)
    with pytest.raises(helper.SelectedLayerTrainingError, match="not installed"):
        helper.initialize_mapped_cuda_fp64(adapter, [], label="primary_monotone", torch=torch)
