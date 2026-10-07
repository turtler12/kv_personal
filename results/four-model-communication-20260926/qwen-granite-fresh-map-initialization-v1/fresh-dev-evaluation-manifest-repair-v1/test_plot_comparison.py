from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest


HERE = Path(__file__).resolve().parent


def load() -> Any:
    path = HERE / "plot_comparison.py"
    spec = importlib.util.spec_from_file_location("fresh_map_plot", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def dump(value: Any) -> bytes:
    return (json.dumps(value, indent=2, sort_keys=True) + "\n").encode()


def binding(raw: bytes, path: Path) -> dict[str, Any]:
    return {
        "path": str(path.resolve()),
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def fixture(subject: Any, tmp_path: Path) -> tuple[Path, Path, Path]:
    candidates = {}
    for candidate, kl, nll in (
        (subject.CONTROL, 0.04, -0.006),
        (subject.DIRECT, 0.03, 0.004),
    ):
        candidates[candidate] = {
            "cases": 32,
            "mean_mapped_native_kl": kl,
            "mean_mapped_nll_delta": nll,
            "native_parity_passes": 32,
            "cases_beating_all_controls": 20,
        }
    comparison = {
        "schema": "qwen-granite-fresh-map-initialization-fresh-dev-comparison/v1",
        "classification": "FRESH_INITIALIZATION_DIRECT_MAP_RELATIVE_EVIDENCE_SUPPORTED",
        "baseline": subject.CONTROL,
        "candidate": subject.DIRECT,
        "evaluation_rows": 128,
        "baseline_cumulative_updates": 960,
        "candidate_cumulative_updates": 960,
        "new_training_arms": 2,
        "buckets": {
            bucket: {"paired_cases": 32, "candidates": candidates}
            for bucket in subject.BUCKETS
        },
        **subject.FLAGS,
    }
    comparison_path = tmp_path / "comparison-v1.json"
    comparison_path.write_bytes(dump(comparison))
    acceptance = {
        "schema": "qwen-granite-fresh-map-initialization-fresh-dev-evaluation-independent-acceptance/v1",
        "verdict": "ACCEPT_VALID_FRESH_DEV_EVALUATION_PHASE",
        "approved": True,
        "reviewed_by": "/root/local_probe_review",
        "counts": dict(subject.ACCEPTANCE_COUNTS),
        **{
            name: {
                "path": str((tmp_path / name).resolve()),
                "bytes": 1,
                "sha256": "a" * 64,
            }
            for name in (
                "config",
                "collector",
                "raw_response",
                "physical_closure",
                "result",
            )
        },
        **subject.FLAGS,
    }
    acceptance_path = tmp_path / "evaluation-independent-acceptance-v1.json"
    acceptance_path.write_bytes(dump(acceptance))
    review = {
        "schema": "qwen-granite-fresh-map-initialization-fresh-dev-comparison-independent-review/v1",
        "verdict": "APPROVE_FIXED_FRESH_MAP_INITIALIZATION_COMPARISON",
        "approved": True,
        "reviewed_by": "/root/local_probe_review",
        "comparison": binding(comparison_path.read_bytes(), comparison_path),
        "evaluation_acceptance": binding(acceptance_path.read_bytes(), acceptance_path),
        "classification": comparison["classification"],
        "evaluation_rows": 128,
        "exact_recomputation_matched": True,
        **subject.FLAGS,
    }
    review_path = tmp_path / "comparison-independent-review-v1.json"
    review_path.write_bytes(dump(review))
    return comparison_path, review_path, acceptance_path


def test_negative_nll_is_accepted_and_visible_below_zero(tmp_path: Path) -> None:
    subject = load()
    paths = fixture(subject, tmp_path)
    comparison = subject.accepted_comparison(*paths)
    figure = subject.make_figure(comparison)
    try:
        nll_axis = figure.axes[1]
        assert nll_axis.get_ylim()[0] < -0.006
        horizontal = [list(line.get_ydata()) for line in nll_axis.lines]
        assert [0, 0] in horizontal
        assert [0.02, 0.02] in horizontal
        footer = " ".join(text.get_text() for text in figure.texts)
        assert "qualification_allowed=false" in footer
        assert comparison["classification"] in footer
    finally:
        subject.plt.close(figure)


@pytest.mark.parametrize(
    ("target", "field", "value", "message"),
    (
        ("review", "verdict", "WRONG", "independently accepted comparison"),
        ("review", "comparison", {}, "independently accepted comparison"),
        ("review", "route_qualified", True, "independently accepted comparison"),
        ("acceptance", "winner_selected", True, "evaluation acceptance"),
    ),
)
def test_wrong_review_binding_or_flags_are_rejected(
    target: str, field: str, value: Any, message: str, tmp_path: Path
) -> None:
    subject = load()
    comparison_path, review_path, acceptance_path = fixture(subject, tmp_path)
    path = review_path if target == "review" else acceptance_path
    record = json.loads(path.read_bytes())
    record[field] = value
    path.write_bytes(dump(record))
    if target == "acceptance":
        review = json.loads(review_path.read_bytes())
        review["evaluation_acceptance"] = binding(path.read_bytes(), path)
        review_path.write_bytes(dump(review))
    with pytest.raises(ValueError, match=message):
        subject.accepted_comparison(comparison_path, review_path, acceptance_path)


def test_negative_kl_is_rejected(tmp_path: Path) -> None:
    subject = load()
    comparison_path, review_path, acceptance_path = fixture(subject, tmp_path)
    comparison = json.loads(comparison_path.read_bytes())
    comparison["buckets"][subject.BUCKETS[0]]["candidates"][subject.DIRECT][
        "mean_mapped_native_kl"
    ] = -0.001
    comparison_path.write_bytes(dump(comparison))
    review = json.loads(review_path.read_bytes())
    review["comparison"] = binding(comparison_path.read_bytes(), comparison_path)
    review_path.write_bytes(dump(review))
    with pytest.raises(ValueError, match="metric contract"):
        subject.accepted_comparison(comparison_path, review_path, acceptance_path)
