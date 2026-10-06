from __future__ import annotations

import ast
import hashlib
import importlib.util
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
DRIVER = HERE / "build_capture_runtime.py"


def load():
    spec = importlib.util.spec_from_file_location(
        "direct_map_capture_builder_test", DRIVER
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def runtime():
    subject = load()
    return subject, subject.build_capture_runtime(
        data_sha256="a" * 64, acceptance_sha256="b" * 64
    )


def test_exact_sources_and_deterministic_derived_runtime() -> None:
    subject, first = runtime()
    second = subject.build_capture_runtime(
        data_sha256="a" * 64, acceptance_sha256="b" * 64
    )
    assert first == second
    assert (
        hashlib.sha256(subject.CAPTURE_SOURCE.read_bytes()).hexdigest()
        == subject.CAPTURE_SHA256
    )
    assert (
        hashlib.sha256(subject.LAUNCH_SOURCE.read_bytes()).hexdigest()
        == subject.LAUNCH_SHA256
    )
    assert set(first) == {"capture_phase.py", "launch_capture.py"}
    assert subject.bindings(first) == {
        name: {"bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
        for name, raw in sorted(first.items())
    }


def test_all_changes_are_exactly_the_declared_replacements() -> None:
    subject, derived = runtime()
    pairs = {
        "capture_phase.py": subject._capture_replacements("a" * 64, "b" * 64),
        "launch_capture.py": subject._launcher_replacements(),
    }
    sources = {
        "capture_phase.py": subject.CAPTURE_SOURCE.read_bytes(),
        "launch_capture.py": subject.LAUNCH_SOURCE.read_bytes(),
    }
    for name, replacements in pairs.items():
        restored = derived[name]
        for old, new, count in reversed(replacements):
            restored = subject._replace(restored, new, old, count)
        assert restored == sources[name]
        assert ast.dump(ast.parse(restored)) == ast.dump(ast.parse(sources[name]))


def test_namespaces_proposal_and_cohort_contract_are_exact() -> None:
    _subject, derived = runtime()
    capture = derived["capture_phase.py"].decode()
    launcher = derived["launch_capture.py"].decode()
    assert "qwen-granite-cache-supervision-source" not in capture
    assert "qwen-granite-cache-supervision-source" not in launcher
    assert capture.count("qwen-granite-direct-map-quality-source") == 16
    assert launcher.count("qwen-granite-direct-map-quality-source") == 3
    assert 'DATA_SCHEMA = "qwen-granite-direct-map-quality-cases/v1"' in capture
    assert "qwen-granite-direct-map-quality-cohort-independent-acceptance/v1" in capture
    assert "ACCEPT_FROZEN_DIRECT_MAP_QUALITY_COHORT" in capture
    assert 'approval.get("schema_version") != 1' in capture
    assert 'approval.get("verdict") != "APPROVE_PROSPECTIVE_CPU_PREFLIGHT"' in capture
    assert 'approval.get("gpu_authorized_by_this_receipt") is not False' in capture
    assert 'approval.get("approved") is not True' not in capture
    assert '"fresh_dev_cases": "' + "a" * 64 + '"' in capture
    assert '"fresh_dev_acceptance": "' + "b" * 64 + '"' in capture


def test_feasibility_and_runtime_limits_are_unchanged() -> None:
    subject, derived = runtime()
    original_capture = subject.CAPTURE_SOURCE.read_text()
    capture = derived["capture_phase.py"].decode()
    for value in (
        "qwen-granite-cache-supervision-feasibility-result/v1",
        "qwen-granite-cache-supervision-feasibility-objective-contract-v2-physical-closure/v1",
        "qwen-granite-cache-supervision-feasibility-independent-acceptance/v1",
        "ACCEPT_VALID_CACHE_SUPERVISION_FEASIBILITY",
        "PASS_CACHE_SUPERVISION_FEASIBILITY_OBJECTIVE_CONTRACT_V2_PHYSICAL_CLOSURE",
    ):
        assert original_capture.count(value) == capture.count(value) > 0
    launcher = derived["launch_capture.py"].decode()
    for value in (
        'GPU_UUID = "GPU-6921986c-762e-7cca-b03f-abc354e13109"',
        "LOCK_DEVICE = 64769",
        "LOCK_INODE = 19190451",
        "TIMEOUT_SECONDS = 900",
        'PYTHON = "/home/ubuntu/model-mesh-20260926/runtime/bin/python"',
    ):
        assert value in launcher


def test_source_only_and_cleanup_functions_are_byte_equivalent_after_reverse() -> None:
    subject, derived = runtime()
    restored = derived["capture_phase.py"]
    for old, new, count in reversed(subject._capture_replacements("a" * 64, "b" * 64)):
        restored = subject._replace(restored, new, old, count)
    original_tree = ast.parse(subject.CAPTURE_SOURCE.read_bytes())
    restored_tree = ast.parse(restored)
    names = {"execute", "strict_cleanup", "capture_source", "disk_guard"}
    original = {
        node.name: ast.dump(node)
        for node in original_tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name in names
    }
    rebuilt = {
        node.name: ast.dump(node)
        for node in restored_tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name in names
    }
    assert rebuilt == original


@pytest.mark.parametrize("value", ["", "g" * 64, "a" * 63, "A" * 64])
def test_invalid_cohort_digests_fail_before_source_derivation(value: str) -> None:
    subject = load()
    with pytest.raises(subject.BuildError, match="invalid cohort digest"):
        subject.build_capture_runtime(data_sha256=value, acceptance_sha256="b" * 64)


def test_source_binding_drift_fails_closed(tmp_path: Path) -> None:
    subject = load()
    replacement = tmp_path / "capture.py"
    replacement.write_bytes(subject.CAPTURE_SOURCE.read_bytes() + b"\n")
    setattr(subject, "CAPTURE_SOURCE", replacement)
    with pytest.raises(subject.BuildError, match="source changed"):
        subject.build_capture_runtime(data_sha256="a" * 64, acceptance_sha256="b" * 64)
