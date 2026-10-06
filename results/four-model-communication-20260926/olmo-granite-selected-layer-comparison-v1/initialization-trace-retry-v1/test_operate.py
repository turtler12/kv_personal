from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import pytest


ROOT = Path(__file__).resolve().parent
FLAGS = {
    key: False
    for key in (
        "quality_certified",
        "qualification_allowed",
        "route_qualified",
        "promotion_allowed",
        "winner_selected",
    )
}


def load_operator():
    path = ROOT / "operate.py"
    spec = importlib.util.spec_from_file_location("extension_replay_operator_tested", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_readiness_is_exact_and_unqualified() -> None:
    operator = load_operator()
    files = {
        "initialize_adapter.py": {"sha256": "d" * 64},
        "launch_initialization.py": {"sha256": "l" * 64},
    }
    review = {
        "schema": "olmo-granite-selected-layer-initialization-independent-readiness/v1",
        "verdict": "APPROVE_FROZEN_MAP_SPECIFIC_INITIALIZATION",
        "approved": True,
        "config_sha256": "c" * 64,
        "manifest_sha256": "m" * 64,
        "archive_sha256": "a" * 64,
        "driver_sha256": "d" * 64,
        "launcher_sha256": "l" * 64,
        **FLAGS,
    }
    operator.validate_review(review, "c" * 64, "m" * 64, "a" * 64, files)
    changed = dict(review, route_qualified=True)
    with pytest.raises(ValueError, match="readiness"):
        operator.validate_review(changed, "c" * 64, "m" * 64, "a" * 64, files)
