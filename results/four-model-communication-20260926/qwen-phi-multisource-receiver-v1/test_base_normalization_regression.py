from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path
import sys

import pytest


ROOT = Path(__file__).resolve().parent
SUPPORT = ROOT.parent / "qwen-phi-selected-layer-comparison-v1/candidate-v5/upload-v1"
sys.path.insert(0, str(SUPPORT))
SPEC = importlib.util.spec_from_file_location(
    "multisource_normalization_regression", ROOT / "pilot_driver.py"
)
assert SPEC is not None and SPEC.loader is not None
driver = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(driver)


BASELINE_REPORT = (
    ROOT.parent
    / "qwen-phi-selected-layer-comparison-v1/candidate-v5/retrieved-v1/gh200/run-v1"
    / "recipient/training/primary_monotone/initialization-report.json"
)


def baseline_protocol() -> dict:
    return {
        "baseline_reference": {
            "initialization_report": {
                "path": str(BASELINE_REPORT.resolve()),
                "bytes": BASELINE_REPORT.stat().st_size,
                "sha256": driver.sha(BASELINE_REPORT),
            }
        }
    }


def test_real_baseline_manifest_omits_selected_but_proves_normalization() -> None:
    manifest = json.loads(BASELINE_REPORT.read_text())["adapter_manifest"]
    names = {row["name"] for row in manifest["tensors"]}
    assert "selected" not in names
    assert {"x_mean", "x_scale", "y_mean", "y_scale"}.issubset(names)
    driver.validate_base_normalization(baseline_protocol(), manifest)


def test_real_baseline_shape_rejects_changed_normalization() -> None:
    manifest = json.loads(BASELINE_REPORT.read_text())["adapter_manifest"]
    mutated = copy.deepcopy(manifest)
    x_mean = next(row for row in mutated["tensors"] if row["name"] == "x_mean")
    x_mean["native_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="base normalization changed: x_mean"):
        driver.validate_base_normalization(baseline_protocol(), mutated)
