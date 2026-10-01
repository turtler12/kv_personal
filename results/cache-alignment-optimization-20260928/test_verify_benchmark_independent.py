from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest
import torch

import verify_benchmark_independent as verifier


BENCHMARK_PATH = Path(__file__).with_name("benchmark_gpu.py")
SPEC = importlib.util.spec_from_file_location("frozen_benchmark_for_verifier_test", BENCHMARK_PATH)
assert SPEC is not None and SPEC.loader is not None
frozen = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(frozen)


def test_1d_fp32_comparison_matches_frozen_scorer() -> None:
    torch.set_num_threads(verifier.TORCH_NUM_THREADS)
    generator = torch.Generator().manual_seed(20260928)
    pairs = [
        (torch.tensor([0.0, 1.0]), torch.tensor([0.0, 1.0])),
        (torch.tensor([0.0, 1.0]), torch.tensor([0.05, 1.0])),
        (torch.randn(257, generator=generator), torch.randn(257, generator=generator)),
    ]
    for reference, actual in pairs:
        maximum, kl = verifier.compare_logits_1d(reference, actual)
        frozen_maximum, _ = frozen._errors(reference.tolist(), actual.tolist())
        frozen_kl = frozen._kl(reference.tolist(), actual.tolist())
        assert maximum == pytest.approx(frozen_maximum, rel=1e-6, abs=1e-7)
        assert kl == pytest.approx(frozen_kl, rel=0, abs=0)


def test_failed_terminal_accepts_frozen_gate_failure_without_rows_field() -> None:
    audit_errors: list[str] = []
    verifier.validate_terminal_result(
        "FAILED.json",
        {
            "passed": False,
            "error_type": "RuntimeError",
            "error": "benchmark preservation or speed gates failed",
        },
        {"passed": False},
        verifier.EXPECTED_ROWS,
        audit_errors,
    )
    assert audit_errors == []
    verifier.validate_terminal_result(
        "FAILED.json",
        {"passed": False, "rows": verifier.EXPECTED_ROWS},
        {"passed": False},
        verifier.EXPECTED_ROWS,
        audit_errors,
    )
    assert audit_errors == ["FAILED marker is not the frozen gate-failure terminal"]


def test_release_is_withheld_when_audit_has_errors(tmp_path: Path) -> None:
    review_path = tmp_path / "review.json"
    release_path = tmp_path / "release.json"
    review = {"audit_errors": ["snapshot differs"]}
    release = {"schema": "cache-alignment-experiment-release/v1"}
    assert (
        verifier.publish_review_and_release(
            review, release, review_path, release_path
        )
        is None
    )
    assert json.loads(review_path.read_text()) == review
    assert not release_path.exists()


def test_clean_audit_binds_review_and_writes_release(tmp_path: Path) -> None:
    review_path = tmp_path / "review.json"
    release_path = tmp_path / "release.json"
    review = {"audit_errors": []}
    release = {"schema": "cache-alignment-experiment-release/v1"}
    written = verifier.publish_review_and_release(
        review, release, review_path, release_path
    )
    assert written is not None
    assert written["review"]["sha256"] == verifier.file_sha256(review_path)
    assert json.loads(release_path.read_text()) == written
