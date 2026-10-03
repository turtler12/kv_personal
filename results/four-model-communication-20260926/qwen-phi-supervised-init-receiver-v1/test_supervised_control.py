from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import pytest
import torch


ROOT = Path(__file__).resolve().parent
ACCEPTED = (
    ROOT.parent
    / "qwen-phi-multisource-receiver-v1/initialization-retry-v1/upload-v1"
)


def load(name: str, *, accepted: bool = False):
    source = ACCEPTED if accepted else ROOT
    spec = importlib.util.spec_from_file_location(name, source / f"{name}.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


load("mesh_rendering", accepted=True)
load("mesh_adapter", accepted=True)
multi = load("multisource_adapter")
control = load("supervised_control")


def parent():
    # Other production-boundary tests intentionally load the same module name
    # from their frozen bundle. Resolve the class at call time so this test
    # exercises the exact class identity that the control factory imports.
    adapter_module = sys.modules["multisource_adapter"]
    return adapter_module.MultisourcePositionAwareAdapter(
        source_layers=36,
        source_width=2048,
        target_layers=32,
        target_width=6144,
        rank=256,
        residual_rank=64,
    )


def test_exact_class_control_copies_only_buffers():
    endpoint = parent()
    child, metadata = control.build_supervised_untrained_control(endpoint)
    assert type(child) is type(endpoint)
    assert metadata["study_role"].startswith("supervised_initializer")
    assert metadata["supervised_endpoint_parameters_copied"] is False
    for name, value in endpoint.named_buffers():
        other = dict(child.named_buffers())[name]
        assert torch.equal(value, other)
        assert value.data_ptr() != other.data_ptr()
    child_parameters = dict(child.named_parameters())
    assert all(
        value.data_ptr() != child_parameters[name].data_ptr()
        for name, value in endpoint.named_parameters()
    )
    assert not torch.equal(endpoint.encoder, child.encoder)
    assert not torch.equal(endpoint.companion_encoder, child.companion_encoder)


def test_rejects_base_class_parent():
    mesh = sys.modules["mesh_adapter"]
    base = mesh.PositionAwareAdapter(36, 2048, 32, 6144, 256, 64)
    with pytest.raises(TypeError, match="exact multisource"):
        control.build_supervised_untrained_control(base)
