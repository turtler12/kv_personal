from __future__ import annotations

import importlib.util
import hashlib
import sys
from pathlib import Path

import pytest


HERE = Path(__file__).resolve().parent


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


AUDIT = load("test_diversity_alignment_audit", HERE / "audit.py")
ALIGNMENT = load("test_diversity_frozen_alignment", AUDIT.DEFAULT_ALIGNMENT)


def test_handcomputed_overlap_pooling_and_right_edge_deltas() -> None:
    source = [(0, 2), (2, 4), (4, 6)]
    target = [(0, 3), (3, 6)]
    weights = ALIGNMENT.token_overlap_weights(source, target, text_length=6)
    result = AUDIT.analyze_offsets(source, target, [(1, 5)], weights)
    assert result["target_fact_tokens"] == 2
    assert result["multi_positive_source_tokens"] == 2
    assert result["positive_source_links"] == 4
    assert result["right_edge_lookahead_tokens"] == 1
    assert result["right_edge_lookahead_chars"] == 1
    assert result["right_edge_lag_tokens"] == 0
    assert result["weighted_pooling_mass_outside_fact"] == pytest.approx(4 / 3)


def test_fact_spans_require_exact_unique_lines() -> None:
    facts = [{"name": f"n{i}", "color": "red"} for i in range(8)]
    prefix = "\n".join(f"The n{i} box is red." for i in range(8))
    spans = AUDIT.fact_spans(prefix, facts)
    assert len(spans) == 8 and spans == sorted(spans)
    with pytest.raises(ValueError, match="exactly once"):
        AUDIT.fact_spans(prefix + "\nThe n0 box is red.", facts)


def test_zero_width_target_offsets_are_excluded_from_fact_metrics() -> None:
    source = [(0, 0), (0, 2)]
    target = [(0, 0), (0, 2)]
    weights = ALIGNMENT.token_overlap_weights(source, target, text_length=2)
    result = AUDIT.analyze_offsets(source, target, [(0, 2)], weights)
    assert result["target_fact_tokens"] == 1
    assert result["positive_source_links"] == 1


def test_audit_deduplicates_identical_development_prefixes() -> None:
    prefix = "\n".join(f"The n{i} box is red." for i in range(8))
    facts = [{"name": f"n{i}", "color": "red"} for i in range(8)]
    case = {"prefix": prefix, "facts": facts, "bucket": 90, "placement": "before"}

    class Tokenizer:
        def __call__(self, text, **_kwargs):
            return {"offset_mapping": [(index, index + 1) for index in range(len(text))]}

    result = AUDIT.audit_cases({"dev": [case, dict(case)]}, Tokenizer(), Tokenizer(), ALIGNMENT)
    assert result["input_cases"] == {"dev": 2}
    assert result["unique_prefixes"] == {"dev": 1}
    assert result["strata"]["dev"]["90"]["before"]["unique_prefixes"] == 1


def test_tokenizer_artifact_inventory_fails_closed_on_stale_bytes(tmp_path: Path) -> None:
    artifact = tmp_path / "tokenizer.json"
    artifact.write_bytes(b"frozen")
    value = {"path": str(tmp_path), "artifacts": {
        artifact.name: hashlib.sha256(artifact.read_bytes()).hexdigest(),
    }}
    root, bindings = AUDIT.verify_tokenizer_artifacts(value, "fixture")
    assert root == tmp_path and bindings[artifact.name]["bytes"] == 6
    artifact.write_bytes(b"changed")
    with pytest.raises(ValueError, match="artifact changed"):
        AUDIT.verify_tokenizer_artifacts(value, "fixture")
