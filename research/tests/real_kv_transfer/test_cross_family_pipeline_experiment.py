"""Focused tests for the standalone grouped-layer experiment runner."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import pytest
import torch

import router.research.real_kv_transfer.cross_family_pipeline_experiment as experiment


class _Tokenizer:
    def encode(self, text: str, *, add_special_tokens: bool) -> list[int]:
        assert not add_special_tokens
        return [3] * max(1, len(text.split()))

    def decode(self, ids: list[int], *, skip_special_tokens: bool) -> str:
        assert skip_special_tokens
        return "" if not ids else "red"


class _Target:
    def __init__(self) -> None:
        self.config = SimpleNamespace(eos_token_id=2)
        self.generation_config = SimpleNamespace(eos_token_id=2)

    def __call__(self, **kwargs: Any) -> Any:
        del kwargs
        logits = torch.zeros(1, 1, 8)
        logits[..., 2] = 1
        return SimpleNamespace(logits=logits, past_key_values=())


class _Runtime:
    def __init__(self) -> None:
        self.target = _Target()
        self.source_tokenizer = _Tokenizer()
        self.target_tokenizer = _Tokenizer()
        self.source_device = torch.device("cpu")
        self.target_input_device = torch.device("cpu")
        self.serial_precisions: list[str] = []

    def target_ids(self, text: str) -> torch.Tensor:
        return torch.tensor([[3] * max(1, len(text.split()))])

    def sync(self) -> None:
        return None


class _Pipeline:
    def __init__(
        self, runtime: Any, *, group_size: int, mapper_precision: str = "fp32"
    ) -> None:
        self.runtime = runtime
        self.group_size = group_size
        self.mapper_precision = mapper_precision
        self.execution_mode = "cuda_async"
        self.release_calls = 0

    def _output(self) -> Any:
        return self.runtime.target()

    def first_forward_hf(
        self,
        prefix: str,
        suffix: str,
        *,
        source_zero: bool,
        mapper_precision: str = "fp32",
    ) -> Any:
        del prefix, suffix, source_zero
        self.runtime.serial_precisions.append(mapper_precision)
        return self._output()

    def first_forward_sync(
        self, prefix: str, suffix: str, *, source_zero: bool
    ) -> Any:
        del prefix, suffix, source_zero
        return self._output()

    def first_forward(
        self, prefix: str, suffix: str, *, source_zero: bool = False
    ) -> Any:
        del prefix, suffix, source_zero
        return self._output()

    def release_completed(self) -> int:
        self.release_calls += 1
        return 0


class _NonfinitePipeline(_Pipeline):
    def first_forward(
        self, prefix: str, suffix: str, *, source_zero: bool = False
    ) -> Any:
        output = super().first_forward(prefix, suffix, source_zero=source_zero)
        if self.group_size == 2 and self.mapper_precision == "tf32":
            output.logits[..., 5] = -torch.inf
        return output


def _case() -> dict[str, Any]:
    return {
        "id": "case-1",
        "bucket": 128,
        "prefix": "prefix words",
        "wrong_prefix": "wrong words",
        "suffix": "question",
        "answer": "",
        "wrong_answer": "",
    }


def test_development_records_all_methods_and_selects_exact_pipeline(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(experiment, "CrossFamilyLayerPipeline", _Pipeline)
    summary, selected = experiment.run_development(
        _Runtime(),
        [_case()],
        tmp_path / "rows.jsonl",
        checkpoint_sha256="abc",
        repeats=1,
        warmups=0,
        max_new_tokens=2,
    )
    assert selected in set(experiment.PIPELINE_CANDIDATES)
    assert set(summary["methods"]) == set(experiment.DEV_METHODS)
    assert summary["methods"]["group2_tf32"]["serial_behavior_exact"] is True
    rows = [json.loads(line) for line in (tmp_path / "rows.jsonl").read_text().splitlines()]
    assert len(rows) == 8
    assert all(row["checkpoint_sha256"] == "abc" for row in rows)
    assert {row["execution_mode"] for row in rows if row["method"].startswith("group")} == {
        "cuda_async"
    }
    assert summary["methods"]["serial_tf32"]["matched_serial_behavior_exact"] is True
    assert set(experiment.PIPELINE_CANDIDATES) == {
        "group2_fp32", "group8_fp32", "group2_tf32", "group8_tf32"
    }


def test_serial_references_scope_the_requested_mapper_precision() -> None:
    runtime = _Runtime()
    pipeline = _Pipeline(runtime, group_size=2)
    calls = experiment.method_calls(runtime, {"group2_fp32": pipeline})
    calls["original_serial"]("prefix", "question", False)
    calls["serial_tf32"]("prefix", "question", False)
    assert runtime.serial_precisions == ["fp32", "tf32"]


def test_measure_releases_completed_buffers_outside_first_forward_timing() -> None:
    runtime = _Runtime()
    pipeline = _Pipeline(runtime, group_size=2)
    order: list[str] = []

    def call(prefix: str, suffix: str, source_zero: bool) -> Any:
        del prefix, suffix, source_zero
        order.append("call")
        return pipeline._output()

    def release() -> None:
        order.append("release")
        pipeline.release_completed()

    experiment._measure(
        runtime,
        call,
        "prefix",
        "question",
        source_zero=False,
        max_new_tokens=2,
        release_completed=release,
    )
    assert order == ["release", "call", "release"]
    assert pipeline.release_calls == 2


def test_pipeline_release_deduplicates_aliases() -> None:
    pipeline = _Pipeline(_Runtime(), group_size=2)
    experiment._release_completed_pipelines((pipeline, pipeline))
    assert pipeline.release_calls == 1


def test_development_rejects_nonfinite_candidate(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(experiment, "CrossFamilyLayerPipeline", _NonfinitePipeline)
    summary, selected = experiment.run_development(
        _Runtime(),
        [_case()],
        tmp_path / "rows.jsonl",
        checkpoint_sha256="abc",
        repeats=1,
        warmups=0,
        max_new_tokens=2,
    )
    assert summary["methods"]["group2_tf32"]["serial_behavior_exact"] is True
    assert summary["methods"]["group2_tf32"]["all_finite_logits"] is False
    assert selected != "group2_tf32"


def test_final_uses_only_selected_pipeline_and_declared_controls(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(experiment, "CrossFamilyLayerPipeline", _Pipeline)
    summary = experiment.run_final(
        _Runtime(),
        [_case()],
        tmp_path / "rows.jsonl",
        selected="group8_tf32",
        checkpoint_sha256="abc",
        max_new_tokens=2,
    )
    assert summary["selected_pipeline"] == "group8_tf32"
    assert set(summary["arms"]) == set(experiment.FINAL_ARMS)
    rows = [json.loads(line) for line in (tmp_path / "rows.jsonl").read_text().splitlines()]
    assert {row["arm"] for row in rows} == set(experiment.FINAL_ARMS)
    assert all(row["selected_pipeline"] == "group8_tf32" for row in rows)
    assert len(rows) == 14
    core_orders = [
        row["arm"]
        for repeat in range(3)
        for row in sorted(
            (row for row in rows if row["repeat"] == repeat and row["arm"] in {
                "native", "original_serial", "serial_tf32", "mapped"
            }),
            key=lambda row: row["order_index"],
        )
    ]
    assert core_orders == [
        "native", "original_serial", "serial_tf32", "mapped",
        "original_serial", "serial_tf32", "mapped", "native",
        "serial_tf32", "mapped", "native", "original_serial",
    ]
    assert summary["arms"]["mapped"]["unique_case_count"] == 1
    assert summary["arms"]["mapped"]["timing_observation_count"] == 3
    assert summary["per_bucket"]["128"]["quality_gates"][
        "mapped_serial_behavior_exact"
    ] is True
    assert summary["per_bucket"]["128"]["quality_gates"][
        "mapped_matched_serial_behavior_exact"
    ] is True
    assert summary["paired_mapped_vs_matched_serial"] == summary[
        "paired_mapped_vs_serial_tf32"
    ]


def test_decode_uses_generation_config_eos() -> None:
    runtime = _Runtime()
    runtime.target.config.eos_token_id = 2
    runtime.target.generation_config.eos_token_id = [3, 7]
    logits = torch.zeros(1, 1, 8)
    logits[..., 3] = 1
    decoded = experiment._decode_output(
        runtime,
        SimpleNamespace(logits=logits, past_key_values=()),
        max_new_tokens=2,
    )
    assert decoded["terminated"] is True
    assert decoded["generated_tokens"] == []


def test_interval_overlap_is_union_based() -> None:
    assert experiment._merged([(0, 4), (2, 5), (8, 9)]) == [(0, 5), (8, 9)]
    assert experiment._intersection_us([(0, 5), (8, 9)], [(3, 6), (8.5, 10)]) == 2.5


def test_profile_case_uses_highest_token_length() -> None:
    cases = [
        {"id": "short", "prefix": "one"},
        {"id": "long", "prefix": "one two three"},
        {"id": "medium", "prefix": "one two"},
    ]
    assert experiment._longest_prefix_case(cases, _Tokenizer())["id"] == "long"


def test_profile_metadata_identifies_case_and_execution_variant() -> None:
    metadata = experiment._profile_case_metadata(
        _Runtime(),
        _Pipeline(_Runtime(), group_size=8, mapper_precision="tf32"),
        _case(),
    )
    assert metadata == {
        "case_id": "case-1",
        "bucket": 128,
        "source_prefix_tokens": 2,
        "target_prefix_tokens": 2,
        "question_tokens": 1,
        "group_size": 8,
        "mapper_precision": "tf32",
    }


def test_profile_disables_shape_recording_and_writes_case_metadata(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured: dict[str, Any] = {}

    class _Profile:
        def __enter__(self) -> "_Profile":
            return self

        def __exit__(self, *args: Any) -> None:
            del args

        def events(self) -> list[Any]:
            return []

        def export_chrome_trace(self, path: str) -> None:
            with open(path, "w") as stream:
                stream.write("{}")

    def profile(**kwargs: Any) -> _Profile:
        captured.update(kwargs)
        return _Profile()

    monkeypatch.setattr(experiment.torch.profiler, "profile", profile)
    runtime = _Runtime()
    result = experiment.profile_overlap(
        runtime,
        _Pipeline(runtime, group_size=8, mapper_precision="tf32"),
        _case(),
        tmp_path / "profile",
    )
    assert captured["record_shapes"] is False
    assert result["case_id"] == "case-1"
    assert result["group_size"] == 8
    assert result["mapper_precision"] == "tf32"


def test_parser_requires_frozen_protocol_inputs() -> None:
    with pytest.raises(SystemExit):
        experiment._parser().parse_args([])
    args = experiment._parser().parse_args(
        [
            "--source", "source",
            "--target", "target",
            "--checkpoint", "best.pt",
            "--original-manifest", "original",
            "--final-cases", "final.json",
            "--output", "output",
        ]
    )
    assert args.dev_count == 2
    assert args.final_count == 64
    assert args.timing_repeats == 3
