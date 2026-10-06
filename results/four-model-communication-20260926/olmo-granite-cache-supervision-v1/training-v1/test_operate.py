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
    spec = importlib.util.spec_from_file_location("selected_layer_training_operator_tested", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_readiness_is_exact_and_unqualified() -> None:
    operator = load_operator()
    files = {
        "training_phase.py": {"sha256": "d" * 64},
        "launch_training.py": {"sha256": "l" * 64},
    }
    review = {
        "schema": "olmo-granite-cache-supervision-training-independent-readiness/v1",
        "verdict": "APPROVE_FROZEN_CACHE_SUPERVISION_TRAINING",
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
    with pytest.raises(ValueError, match="readiness"):
        operator.validate_review(dict(review, extra=True), "c" * 64, "m" * 64, "a" * 64, files)


def test_transport_executes_exact_verified_bytes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    operator = load_operator()
    original = ROOT.parent.parent / "qwen-phi-pre-keynorm-cuda-reference-v1/operate.py"
    original_raw = original.read_bytes()
    fake_root = tmp_path / "new-study/training-v1"
    fake_root.mkdir(parents=True)
    source = tmp_path / "qwen-phi-pre-keynorm-cuda-reference-v1/operate.py"
    source.parent.mkdir()
    source.write_bytes(original_raw)
    monkeypatch.setattr(operator, "ROOT", fake_root)
    read_bytes = Path.read_bytes
    calls = 0
    def replace_after_read(path):
        nonlocal calls
        raw = read_bytes(path)
        if path == source:
            calls += 1
            replacement = source.with_suffix(".new")
            replacement.write_bytes(b"raise RuntimeError('unverified replacement')\n".ljust(len(raw), b" "))
            replacement.replace(source)
        return raw
    monkeypatch.setattr(Path, "read_bytes", replace_after_read)
    loaded = operator.transport()
    assert calls == 1
    assert loaded.ROOT == fake_root
    assert callable(loaded._local_bundle)
