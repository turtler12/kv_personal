from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import pytest
import torch


HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location(
    "diagnose_first_target", HERE / "diagnose_first_target.py"
)
assert SPEC is not None and SPEC.loader is not None
diagnostic = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(diagnostic)


def test_normalized_manifest_ignores_only_device_and_remains_hash_bound():
    base = {
        "tensor_count": 1,
        "finite": True,
        "tensors": [{"name": "weight", "shape": [2], "count": 2, "dtype": "torch.float32",
                     "device": "cuda", "native_sha256": "a" * 64, "finite": True}],
        "manifest_sha256": "untrusted-input-summary",
    }
    cpu = {**base, "tensors": [{**base["tensors"][0], "device": "cpu"}]}
    assert diagnostic.normalized_manifest(base) == diagnostic.normalized_manifest(cpu)
    changed = {**cpu, "tensors": [{**cpu["tensors"][0], "native_sha256": "b" * 64}]}
    assert diagnostic.normalized_manifest(base) != diagnostic.normalized_manifest(changed)


def test_normalized_manifest_rejects_nonfinite_or_bad_count():
    with pytest.raises(ValueError, match="nonfinite"):
        diagnostic.normalized_manifest({"tensor_count": 0, "finite": False, "tensors": []})
    with pytest.raises(ValueError, match="malformed"):
        diagnostic.normalized_manifest({"tensor_count": 2, "finite": True, "tensors": []})


class _Architectures:
    @staticmethod
    def cache_pairs(cache):
        return tuple(cache)


def test_roundtrip_errors_are_layerwise_and_exact_for_values():
    key = torch.arange(24, dtype=torch.float32).reshape(1, 2, 3, 4)
    value = key + 1
    rebuilt_key = key.clone()
    rebuilt_key[..., 0, 0] += 0.25
    result = diagnostic.roundtrip_errors(
        ((key, value),), ((rebuilt_key, value.clone()),), _Architectures, torch
    )
    assert result["finite"] is True
    assert result["key_max_absolute_error"] == pytest.approx(0.25)
    assert result["value_max_absolute_error"] == 0
    assert result["key_max_absolute_error_by_layer"] == pytest.approx([0.25])


def test_actual_frozen_dependency_graph_imports_in_clean_subprocess():
    v1 = HERE.parent / "layer-correspondence-audit-v1"
    completed = subprocess.run(
        [sys.executable, str(HERE / "diagnose_first_target.py"),
         "--v1-code", str(v1), "--validate-only"],
        check=True, capture_output=True, text=True, timeout=30,
    )
    result = json.loads(completed.stdout)
    assert result == {
        "cuda_initialized": False,
        "modules": ["architectures", "metrics", "rendering", "roster", "scoring", "transfer"],
        "validated": True,
    }
