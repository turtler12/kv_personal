from __future__ import annotations

import ast
import hashlib
import importlib.util
from pathlib import Path
import subprocess
import sys

import pytest


HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1] / "qwen-granite-cache-supervision-v1/capture-v1"
SPEC = importlib.util.spec_from_file_location(
    "collector_builder", HERE / "build_capture_collector.py"
)
assert SPEC and SPEC.loader
subject = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(subject)


def derive(**overrides):
    values = dict(
        source_tokens=25735,
        source_raw_bytes=7589560320,
        serialized_maximum=8482734081,
        order_sha256=subject.OLD_ORDER,
    )
    values.update(overrides)
    return subject.derive_collector(
        (BASE / "collect_capture.py").read_bytes(), **values
    )


@pytest.mark.parametrize(
    "changes",
    [
        {"source_tokens": True},
        {"source_tokens": -1},
        {"source_raw_bytes": 1},
        {"serialized_maximum": 1},
        {"serialized_maximum": 65 << 30},
        {"order_sha256": "x" * 64},
    ],
)
def test_rejects_invalid_cohort_parameters(changes):
    with pytest.raises(ValueError):
        derive(**changes)


def test_rejects_changed_base_and_occurrences():
    with pytest.raises(ValueError, match="bytes changed"):
        subject.derive_collector(
            b"changed",
            source_tokens=1,
            source_raw_bytes=1,
            serialized_maximum=2,
            order_sha256="a" * 64,
        )
    with pytest.raises(ValueError, match="occurrence"):
        subject.replace_exact("missing", "old", "new", 1)


def test_substantive_gate_ast_unchanged():
    def functions(raw):
        return {
            node.name: ast.dump(node)
            for node in ast.parse(raw).body
            if isinstance(node, ast.FunctionDef)
        }

    before, after = (
        functions((BASE / "collect_capture.py").read_bytes()),
        functions(derive()),
    )
    # Only namespace, provenance and specialized cohort checks differ.
    for name in before.keys() - {
        "validate_combined_manifest",
        "validate_claim",
        "validate_staged_config",
        "decode_response",
        "write_error",
        "collect",
    }:
        assert before[name] == after[name], name
    text = derive().decode()
    assert 'for group in ("helpers", "code"):' in text
    assert "fresh.get('validation_case_count')" in text
    assert "fresh.get('unique_cases')" not in text
    assert "qwen-granite-cache-supervision-feasibility" in text


def test_full_retained_collector_regressions(tmp_path):
    """Replay original lifecycle/hostile tests plus real embedded remote checker."""
    raw = (BASE / "test_collect_capture.py").read_bytes()
    assert (
        hashlib.sha256(raw).hexdigest()
        == "773296da989b7757b6da8b8b7e5d7b6d45a86cae908f04df233b3a6c26fd5061"
    )
    source = raw.decode()
    for old, new in (
        (
            "PASS_CACHE_SUPERVISION_SOURCE_CAPTURE_PHYSICAL_CLOSURE",
            "PASS_DIRECT_MAP_QUALITY_SOURCE_CAPTURE_PHYSICAL_CLOSURE",
        ),
        (
            "qwen-granite-cache-supervision-source",
            "qwen-granite-direct-map-quality-source",
        ),
        (
            "cache_supervision_fresh_dev_source_capture",
            "direct_map_quality_fresh_dev_source_capture",
        ),
        (
            "qwen-granite-cache-supervision-cases/v1",
            "qwen-granite-direct-map-quality-cases/v1",
        ),
        (
            "qwen-granite-cache-supervision-cohort-independent-acceptance/v1",
            "qwen-granite-direct-map-quality-cohort-independent-acceptance/v1",
        ),
        (
            "ACCEPT_FROZEN_CACHE_SUPERVISION_COHORT",
            "ACCEPT_FROZEN_DIRECT_MAP_QUALITY_COHORT",
        ),
        (
            '"schema": "qwen-granite-cache-supervision-proposal-independent-review/v1",',
            '"schema_version": 1, "gpu_authorized_by_this_receipt": False,',
        ),
        (
            "APPROVE_PROSPECTIVE_CACHE_SUPERVISION_PROPOSAL_ONLY",
            "APPROVE_PROSPECTIVE_CPU_PREFLIGHT",
        ),
        (
            'assert "qwen-granite-cache-supervision-proposal-independent-review/v1" in source',
            "assert \"approval.get('schema_version')!=1\" in source",
        ),
        ('"unique_cases": 64', '"validation_case_count": 64'),
        ('"unique_articles": 64', '"validation_article_count": 64'),
        (
            '"source_raw_bytes": raw_total',
            '"projected_source_capture_raw_bytes": raw_total',
        ),
        (
            '"source_serialized_maximum": serialized_maximum',
            '"source_serialized_bytes_maximum": serialized_maximum',
        ),
        (
            'root = HERE.parent / "feasibility-objective-contract-v2"',
            f"root = Path({str(BASE.parent / 'feasibility-objective-contract-v2')!r})",
        ),
        (
            '(HERE / "capture_phase.py").read_bytes()',
            f"Path({str(BASE / 'capture_phase.py')!r}).read_bytes()",
        ),
    ):
        source = source.replace(old, new)
    (tmp_path / "collect_capture.py").write_bytes(derive())
    (tmp_path / "test_retained.py").write_text(source)
    completed = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", str(tmp_path / "test_retained.py")],
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
