# pyright: reportMissingImports=false
"""Protocol tests for the dense-versus-sparse long-context runner."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

import router.research.real_kv_transfer.cross_family_sparse_experiment as sparse


def _prefix(colors: tuple[str, ...]) -> str:
    names = ("cedar", "maple", "pine", "oak", "elm", "birch", "ash", "willow")
    return "\n".join(
        f"The {name} box is {color}."
        for name, color in zip(names, colors, strict=True)
    )


def _case(case_id: str, bucket: int = 1024) -> dict[str, Any]:
    colors = ("red", "blue", "green", "black", "white", "orange", "purple", "yellow")
    wrong = list(colors)
    wrong[0], wrong[1] = wrong[1], wrong[0]
    return {
        "id": case_id,
        "bucket": bucket,
        "prefix": _prefix(colors),
        "wrong_prefix": _prefix(tuple(wrong)),
        "suffix": "question",
        "empty": "question",
        "answer": "red",
        "wrong_answer": "blue",
    }


class _Runtime:
    def __init__(self, name: str) -> None:
        self.name = name


def _fake_row(
    runtime: _Runtime,
    case: dict[str, Any],
    arm: str,
    *,
    instrument: bool = False,
) -> dict[str, Any]:
    elapsed = 10.0 if arm == "native" else {"dense": 7.0, "sparse": 6.0}[runtime.name]
    return {
        "case": case["id"],
        "bucket": case["bucket"],
        "arm": arm,
        "gold": case["answer"],
        "counterfactual_gold": case["wrong_answer"],
        "generated_tokens": [5],
        "terminated": True,
        "correct": True,
        "counterfactual_correct": arm in {"wrong_source", "wrong_native"},
        "finite_logits": True,
        "total_first_logit_ms": elapsed,
        "stage_ms": {"source": elapsed} if instrument else None,
        "timing_mode": "instrumented_breakdown"
        if instrument
        else "end_to_end_noninstrumented",
    }


def test_rotated_order_balances_three_arms() -> None:
    assert sparse._rotated_order(0, 0) == ("native", "dense", "sparse")
    assert sparse._rotated_order(1, 0) == ("dense", "sparse", "native")
    assert sparse._rotated_order(2, 0) == ("sparse", "native", "dense")
    assert sparse._rotated_order(0, 1) == ("dense", "sparse", "native")


def test_expanded_questions_keep_all_six_controls_with_unchanged_opt_in(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = []

    def evaluator(runtime, case, arm, *, max_new_tokens, instrument,
                  allow_unchanged_counterfactual=False):
        if arm in {"wrong_source", "wrong_native"} and case["answer"] == case["wrong_answer"]:
            assert allow_unchanged_counterfactual
        calls.append((arm, instrument, allow_unchanged_counterfactual))
        return _fake_row(runtime, case, arm, instrument=instrument)

    monkeypatch.setattr(sparse, "evaluate_one", evaluator)
    cases = [_case(f"q{index}") for index in range(8)]
    for case in cases[2:]:
        case["wrong_answer"] = case["answer"]
    sparse.run_paired_rows(
        _Runtime("dense"), _Runtime("sparse"), cases, tmp_path / "rows.jsonl",
        stage="development", checkpoint_sha256="fixed", repeats=3,
        include_controls=True, allow_unchanged_counterfactual=True,
    )
    assert len(calls) == 8 * (9 + 6)
    assert sum(instrument for _, instrument, _ in calls) == 8 * 6
    assert all(opt_in == instrument for _, instrument, opt_in in calls)


def test_variant_configs_differ_only_by_alignment_mode() -> None:
    configs = sparse._variant_configs()
    assert configs["dense"]["alignment_mode"] == "dense"
    assert configs["sparse"]["alignment_mode"] == "sparse"
    assert {
        key
        for key in configs["dense"]
        if configs["dense"][key] != configs["sparse"][key]
    } == {"alignment_mode"}

    chunked = sparse._variant_configs(8)
    assert chunked["dense"]["layer_chunk_size"] == 8
    assert chunked["sparse"]["layer_chunk_size"] == 8
    assert {
        key
        for key in chunked["dense"]
        if chunked["dense"][key] != chunked["sparse"][key]
    } == {"alignment_mode"}
    assert sparse._variant_names(8) == (
        "optimized_bf16_chunk8",
        "optimized_sparse_bf16_chunk8",
    )
    with pytest.raises(ValueError, match="layer-chunk-size 0 or 8"):
        sparse._variant_configs(4)


def test_prior_final_identities_are_additionally_excluded() -> None:
    prior = [_case("prior")]
    fresh = [_case("fresh")]
    with pytest.raises(ValueError, match="prior optimization final"):
        sparse.validate_additional_final_exclusion(fresh, prior)

    alternate = _case("alternate")
    alternate["prefix"] = _prefix(
        ("cyan", "navy", "lime", "gray", "ivory", "amber", "pink", "teal")
    )
    alternate["wrong_prefix"] = _prefix(
        ("navy", "cyan", "lime", "gray", "ivory", "amber", "pink", "teal")
    )
    sparse.validate_additional_final_exclusion([alternate], prior)


def test_paired_rows_stream_balanced_timings_and_one_sparse_control_set(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dense, sparse_runtime = _Runtime("dense"), _Runtime("sparse")
    calls: list[tuple[str, str, str, bool]] = []

    def evaluate_one(
        runtime: _Runtime,
        case: dict[str, Any],
        arm: str,
        *,
        max_new_tokens: int,
        instrument: bool,
    ) -> dict[str, Any]:
        assert max_new_tokens == 8
        calls.append((runtime.name, case["id"], arm, instrument))
        return _fake_row(runtime, case, arm, instrument=instrument)

    monkeypatch.setattr(sparse, "evaluate_one", evaluate_one)
    cases = [_case("a"), _case("b")]
    progress = []
    summary = sparse.run_paired_rows(
        dense,
        sparse_runtime,
        cases,
        tmp_path / "rows.jsonl",
        stage="fresh_final",
        checkpoint_sha256="abc",
        repeats=3,
        include_controls=True,
        progress=lambda completed, total: progress.append((completed, total)),
    )
    rows = [json.loads(line) for line in (tmp_path / "rows.jsonl").read_text().splitlines()]
    assert len(rows) == 30
    assert [row["arm"] for row in rows[:9]] == [
        "native", "dense", "sparse",
        "dense", "sparse", "native",
        "sparse", "native", "dense",
    ]
    assert [row["arm"] for row in rows[9:15]] == list(sparse.SPARSE_CONTROLS)
    assert all(row["checkpoint_sha256"] == "abc" for row in rows)
    assert all(not call[3] for call in calls if call[2] in {"native", "mapped"})
    assert all(call[3] for call in calls if call[2] in sparse.SPARSE_CONTROLS)
    assert summary["selection"] is None
    assert summary["gates"] == {
        "dense_sparse_generated_token_eos_exact": True,
        "all_timing_logits_finite": True,
    }
    assert summary["arms"]["sparse"]["unique_case_count"] == 2
    assert summary["arms"]["sparse"]["timing_observation_count"] == 6
    assert summary["paired"]["sparse_vs_dense"]["median_delta_ms"] == -1.0
    assert progress == [(1, 2), (2, 2)]


def test_development_summary_omits_controls_and_rejects_sparse_drift(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dense, sparse_runtime = _Runtime("dense"), _Runtime("sparse")

    def evaluate_one(
        runtime: _Runtime,
        case: dict[str, Any],
        arm: str,
        *,
        max_new_tokens: int,
        instrument: bool,
    ) -> dict[str, Any]:
        del max_new_tokens
        row = _fake_row(runtime, case, arm, instrument=instrument)
        if runtime.name == "sparse":
            row["generated_tokens"] = [9]
        return row

    monkeypatch.setattr(sparse, "evaluate_one", evaluate_one)
    summary = sparse.run_paired_rows(
        dense,
        sparse_runtime,
        [_case("dev")],
        tmp_path / "rows.jsonl",
        stage="development",
        checkpoint_sha256="abc",
        repeats=3,
        include_controls=False,
    )
    assert set(summary["arms"]) == set(sparse.TIMING_ARMS)
    assert summary["gates"]["dense_sparse_generated_token_eos_exact"] is False


def test_summary_rejects_missing_control_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dense, sparse_runtime = _Runtime("dense"), _Runtime("sparse")

    def evaluate_one(
        runtime: _Runtime,
        case: dict[str, Any],
        arm: str,
        *,
        max_new_tokens: int,
        instrument: bool,
    ) -> dict[str, Any]:
        del max_new_tokens
        return _fake_row(runtime, case, arm, instrument=instrument)

    monkeypatch.setattr(sparse, "evaluate_one", evaluate_one)
    cases = [_case("strict")]
    path = tmp_path / "rows.jsonl"
    sparse.run_paired_rows(
        dense,
        sparse_runtime,
        cases,
        path,
        stage="fresh_final",
        checkpoint_sha256="abc",
        repeats=3,
        include_controls=True,
    )
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    with pytest.raises(ValueError, match="exact frozen case/repeat/arm product"):
        sparse._summarize_rows(
            rows[:-1], cases, repeats=3, include_controls=True
        )


def test_stage_diagnostics_are_separate_from_benchmark_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dense, sparse_runtime = _Runtime("dense"), _Runtime("sparse")

    def evaluate_one(
        runtime: _Runtime,
        case: dict[str, Any],
        arm: str,
        *,
        max_new_tokens: int,
        instrument: bool,
    ) -> dict[str, Any]:
        assert arm == "mapped" and max_new_tokens == 8 and instrument is True
        return _fake_row(runtime, case, arm, instrument=instrument)

    monkeypatch.setattr(sparse, "evaluate_one", evaluate_one)
    summary = sparse.run_stage_diagnostics(
        dense,
        sparse_runtime,
        [_case("a", 1024), _case("b", 1024), _case("c", 2048)],
        tmp_path / "diagnostics.jsonl",
        checkpoint_sha256="abc",
    )
    assert summary["case_count"] == 2
    assert summary["row_count"] == 4
    assert "excluded" in summary["timing_warning"]
    assert summary["median_stage_ms"]["dense"]["source"] == 7.0
    assert summary["median_stage_ms"]["sparse"]["source"] == 6.0


def test_tensor_difference_reports_finite_magnitude() -> None:
    result = sparse._difference(
        (torch.tensor([1.0, 3.0]),),
        (torch.tensor([1.5, 2.0]),),
    )
    assert result == {
        "tensor_count": 1,
        "element_count": 2,
        "max_abs_diff": 1.0,
        "mean_abs_diff": 0.75,
        "all_finite": True,
    }


def test_preflight_compares_dense_and_sparse_numerics_without_cuda(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Base:
        def participating_cuda_devices(self) -> tuple[()]:
            return ()

        def sync(self) -> None:
            return None

        def target_ids(self, text: str) -> torch.Tensor:
            del text
            return torch.tensor([[1, 2]])

        def target(self, **kwargs: Any) -> Any:
            cache = kwargs["past_key_values"]
            value = sum(float(key.sum() + val.sum()) for key, val in cache)
            return SimpleNamespace(
                logits=torch.tensor([[[value, value + 1.0]]]),
                past_key_values=cache,
            )

    class NumericRuntime:
        def __init__(self, offset: float) -> None:
            self.offset = offset

        def capture_source(self, prefix: str, *, instrument: bool) -> Any:
            del prefix
            assert instrument is True
            return SimpleNamespace(
                features=torch.arange(24, dtype=torch.float32).reshape(2, 3, 4)
                + self.offset,
                stage_ms={"alignment": 1.0},
            )

        def predict_content(self, features: torch.Tensor) -> torch.Tensor:
            return features * 2

        def build_cache_from_prediction(self, prediction: torch.Tensor) -> Any:
            return tuple(
                (layer[:, :2][None, None], layer[:, 2:][None, None])
                for layer in prediction
            )

    def evaluate_one(
        runtime: object,
        case: dict[str, Any],
        arm: str,
        *,
        max_new_tokens: int,
        instrument: bool,
    ) -> dict[str, Any]:
        del runtime, case, arm, max_new_tokens, instrument
        return {
            "generated_tokens": [7],
            "terminated": True,
            "correct": True,
            "finite_logits": True,
            "total_first_logit_ms": 1.0,
        }

    monkeypatch.setattr(sparse, "evaluate_one", evaluate_one)
    result = sparse.run_preflight(
        Base(),
        NumericRuntime(0.0),  # type: ignore[arg-type]
        NumericRuntime(0.0),  # type: ignore[arg-type]
        object(),
        object(),
        _case("preflight", 8192),
    )
    assert result["gates"] == {
        "all_finite": True,
        "dense_sparse_generated_token_eos_exact": True,
    }
    assert all(
        section["max_abs_diff"] == 0.0
        for section in result["numerical"].values()
    )
    assert result["diagnostic_stage_ms"]["sparse"] == {"alignment": 1.0}


def test_parser_requires_both_frozen_final_inputs() -> None:
    with pytest.raises(SystemExit):
        sparse._parser().parse_args([])
    args = sparse._parser().parse_args(
        [
            "--source", "source",
            "--target", "target",
            "--checkpoint", "best.pt",
            "--original-manifest", "original",
            "--prior-final-cases", "prior.json",
            "--final-cases", "fresh.json",
            "--output", "output",
        ]
    )
    assert (args.dev_count, args.final_count, args.timing_repeats) == (2, 64, 3)
    assert (args.attention, args.target_dtype) == ("sdpa", "bfloat16")
    assert args.target_first_gpu_layers == 0
    assert args.layer_chunk_size == 0

    split_args = sparse._parser().parse_args(
        [
            "--source", "source",
            "--target", "target",
            "--checkpoint", "best.pt",
            "--original-manifest", "original",
            "--prior-final-cases", "prior.json",
            "--final-cases", "fresh.json",
            "--output", "output",
            "--expected-step", "512",
            "--target-first-gpu-layers", "6",
            "--layer-chunk-size", "8",
        ]
    )
    assert (
        split_args.expected_step,
        split_args.target_first_gpu_layers,
        split_args.layer_chunk_size,
    ) == (512, 6, 8)
