"""Protocol and dispatch tests for the bounded speed experiment harness."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import pytest
import torch

import router.research.real_kv_transfer.cross_family_speed_experiments as speed
from router.research.real_kv_transfer.cross_family_speed_experiments import (
    _EvaluationAdapter,
    build_length_diagnostics,
    choose_variant,
    load_original_protocol,
    paired_timing,
    select_cases_per_bucket,
    validate_mapper_state_dimensions,
    validate_checkpoint,
    validate_disjoint_final_cases,
    validate_requested_runtime,
)


def _prefix(colors: tuple[str, ...]) -> str:
    names = ("cedar", "maple", "pine", "oak", "elm", "birch", "ash", "willow")
    records = "\n".join(
        f"The {name} box is {color}." for name, color in zip(names, colors, strict=True)
    )
    return f"system\nuser\nBox records:\n{records}\nassistant\nready\n"


def _case(case_id: str, bucket: int, colors: tuple[str, ...]) -> dict[str, Any]:
    wrong = list(colors)
    wrong[0], wrong[1] = wrong[1], wrong[0]
    return {
        "id": case_id,
        "base_id": case_id.rsplit("-t", 1)[0],
        "bucket": bucket,
        "prefix": _prefix(colors),
        "wrong_prefix": _prefix(tuple(wrong)),
        "suffix": "user\nWhat color is the cedar box?\nassistant\n",
        "empty": "user\nWhat color is the cedar box?\nassistant\n",
        "answer": colors[0],
        "wrong_answer": wrong[0],
    }


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value) + "\n")


def _protocol(tmp_path: Path, checkpoint_path: Path) -> Path:
    root = tmp_path / "original"
    root.mkdir()
    colors = ("red", "blue", "green", "black", "white", "orange", "purple", "yellow")
    splits = {
        "train": [_case("train-0-t128", 128, colors)],
        "dev": [_case("dev-0-t128", 128, tuple(reversed(colors)))],
        "test": [_case("test-0-t128", 128, colors[1:] + colors[:1])],
        "warmup": [_case("warm-0-t128", 128, colors[2:] + colors[:2])],
    }
    config = {"source": "/models/source", "target": "/models/target"}
    selection = {"step": 256, "accuracy": 1.0}
    frozen = {
        "checkpoint_sha256": hashlib.sha256(checkpoint_path.read_bytes()).hexdigest(),
        "selection": selection,
    }
    _write_json(root / "config.json", config)
    _write_json(root / "selection.json", selection)
    _write_json(root / "frozen-heldout.json", frozen)
    for name, cases in splits.items():
        _write_json(root / f"{name}-cases.json", cases)
    return root


def test_protocol_and_checkpoint_identity_are_cross_checked(tmp_path: Path) -> None:
    checkpoint_path = tmp_path / "best.pt"
    torch.save(
        {
            "state_dict": {"weight": torch.ones(1)},
            "step": 256,
            "source": "/models/source",
            "target": "/models/target",
            "rank": 64,
        },
        checkpoint_path,
    )
    root = _protocol(tmp_path, checkpoint_path)
    protocol = load_original_protocol(root)
    checkpoint, digest = validate_checkpoint(checkpoint_path, protocol)
    assert checkpoint["step"] == 256
    assert digest == protocol["frozen"]["checkpoint_sha256"]

    protocol["selection"]["step"] = 128
    with pytest.raises(ValueError, match="expected frozen step"):
        validate_checkpoint(checkpoint_path, protocol)


def test_requested_pair_and_split_placement_match_frozen_protocol(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source"
    target = tmp_path / "target"
    source.mkdir()
    target.mkdir()
    protocol = {
        "config": {
            "source": str(source),
            "target": str(target),
            "target_first_gpu_layers": 6,
        }
    }
    checkpoint = {"source": str(source), "target": str(target)}
    args = argparse.Namespace(
        source=source,
        target=target,
        source_device="cuda:0",
        mapper_device="cuda:0",
        target_device="cuda:1",
        target_first_gpu_layers=6,
    )
    validate_requested_runtime(args, protocol, checkpoint)

    args.target = tmp_path / "other-target"
    with pytest.raises(ValueError, match="requested target"):
        validate_requested_runtime(args, protocol, checkpoint)
    args.target = target
    args.target_first_gpu_layers = 5
    with pytest.raises(ValueError, match="original run config"):
        validate_requested_runtime(args, protocol, checkpoint)
    args.target_first_gpu_layers = 6
    args.mapper_device = "cuda:1"
    with pytest.raises(ValueError, match="split receiver placement"):
        validate_requested_runtime(args, protocol, checkpoint)


def test_target_device_map_preserves_single_gpu_default_and_supports_six_layers() -> None:
    args = argparse.Namespace(mapper_device="cuda:0", target_device="cuda:1")
    assert speed._target_device_map(args, target_layers=64) == {"": "cuda:1"}
    args.target_first_gpu_layers = 6
    device_map = speed._target_device_map(args, target_layers=64)
    assert device_map["model.embed_tokens"] == "cuda:0"
    assert device_map["model.rotary_emb"] == "cuda:0"
    assert device_map["model.layers.5"] == "cuda:0"
    assert device_map["model.layers.6"] == "cuda:1"
    assert device_map["model.layers.63"] == "cuda:1"
    assert device_map["model.norm"] == "cuda:1"
    assert device_map["lm_head"] == "cuda:1"


def test_mapper_dimensions_are_checked_before_state_load() -> None:
    mapper = torch.nn.Linear(3, 2)
    validate_mapper_state_dimensions(mapper, mapper.state_dict())
    wrong = dict(mapper.state_dict())
    wrong["weight"] = torch.zeros(2, 4)
    with pytest.raises(ValueError, match="mapper dimensions"):
        validate_mapper_state_dimensions(mapper, wrong)


def test_runtime_loader_dispatches_six_target_layers_and_checks_before_load(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "target"
    target.mkdir()
    _write_json(target / "config.json", {"num_hidden_layers": 64})
    calls: dict[str, Any] = {}

    class TrackedLinear(torch.nn.Linear):
        load_calls = 0

        def load_state_dict(self, *args: Any, **kwargs: Any) -> Any:
            self.load_calls += 1
            return super().load_state_dict(*args, **kwargs)

    mapper = TrackedLinear(3, 2)

    class Loader:
        @staticmethod
        def from_pretrained(*args: Any, **kwargs: Any) -> Any:
            calls["args"] = args
            calls["kwargs"] = kwargs
            return argparse.Namespace(mapper=mapper)

    monkeypatch.setattr(speed, "CrossFamilyMultiGpuRuntime", Loader)
    args = argparse.Namespace(
        source=tmp_path / "source",
        target=target,
        source_device="cuda:0",
        mapper_device="cuda:0",
        target_device="cuda:1",
        target_first_gpu_layers=6,
        attention="sdpa",
        target_dtype="bfloat16",
    )
    checkpoint = {"rank": 64, "state_dict": mapper.state_dict()}
    assert speed._load_runtime(args, checkpoint).mapper is mapper
    device_map = calls["kwargs"]["target_device_map"]
    assert device_map["model.layers.5"] == "cuda:0"
    assert device_map["model.layers.6"] == "cuda:1"
    assert mapper.load_calls == 1

    mapper.load_calls = 0
    invalid = {"rank": 64, "state_dict": {**mapper.state_dict(), "weight": torch.zeros(2, 4)}}
    with pytest.raises(ValueError, match="mapper dimensions"):
        speed._load_runtime(args, invalid)
    assert mapper.load_calls == 0


def test_runtime_loader_accepts_legacy_namespace_without_split_field(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "target"
    target.mkdir()
    _write_json(target / "config.json", {"num_hidden_layers": 40})
    mapper = torch.nn.Linear(3, 2)
    captured: dict[str, Any] = {}

    class Loader:
        @staticmethod
        def from_pretrained(*args: Any, **kwargs: Any) -> Any:
            del args
            captured.update(kwargs)
            return argparse.Namespace(mapper=mapper)

    monkeypatch.setattr(speed, "CrossFamilyMultiGpuRuntime", Loader)
    legacy_args = argparse.Namespace(
        source=tmp_path / "source",
        target=target,
        source_device="cuda:0",
        mapper_device="cuda:0",
        target_device="cuda:1",
        attention="sdpa",
        target_dtype="bfloat16",
    )
    speed._load_runtime(
        legacy_args, {"rank": 64, "state_dict": mapper.state_dict()}
    )
    assert captured["target_device_map"] == {"": "cuda:1"}


def test_case_selection_and_fresh_final_identity_exclusion(tmp_path: Path) -> None:
    colors = ("red", "blue", "green", "black", "white", "orange", "purple", "yellow")
    cases = [
        _case(f"base-{index}-t{bucket}", bucket, colors[index:] + colors[:index])
        for bucket in (128, 256)
        for index in range(3)
    ]
    selected = select_cases_per_bucket(cases, 2)
    assert len(selected) == 4
    assert {case["bucket"] for case in selected} == {128, 256}

    checkpoint_path = tmp_path / "best.pt"
    torch.save(
        {
            "state_dict": {},
            "step": 256,
            "source": "/models/source",
            "target": "/models/target",
        },
        checkpoint_path,
    )
    protocol = load_original_protocol(_protocol(tmp_path, checkpoint_path))
    fresh_colors = ("cyan", "navy", "lime", "gray", "ivory", "amber", "pink", "teal")
    validate_disjoint_final_cases([_case("fresh", 128, fresh_colors)], protocol)
    with pytest.raises(ValueError, match="overlap"):
        validate_disjoint_final_cases(protocol["splits"]["dev"], protocol)


def test_final_identity_pair_may_repeat_only_across_length_buckets(
    tmp_path: Path,
) -> None:
    checkpoint_path = tmp_path / "best.pt"
    torch.save(
        {"state_dict": {}, "step": 256, "source": "/models/source", "target": "/models/target"},
        checkpoint_path,
    )
    protocol = load_original_protocol(_protocol(tmp_path, checkpoint_path))
    colors = ("cyan", "navy", "lime", "gray", "ivory", "amber", "pink", "teal")
    short = _case("fresh-t128", 128, colors)
    long = _case("fresh-t2048", 2048, colors)
    validate_disjoint_final_cases([short, long], protocol)

    same_bucket = {**long, "id": "fresh-duplicate", "bucket": 128}
    with pytest.raises(ValueError, match="within a bucket"):
        validate_disjoint_final_cases([short, same_bucket], protocol)


def test_final_identity_rejects_inconsistent_cross_bucket_swap(
    tmp_path: Path,
) -> None:
    checkpoint_path = tmp_path / "best.pt"
    torch.save(
        {"state_dict": {}, "step": 256, "source": "/models/source", "target": "/models/target"},
        checkpoint_path,
    )
    protocol = load_original_protocol(_protocol(tmp_path, checkpoint_path))
    colors = ("cyan", "navy", "lime", "gray", "ivory", "amber", "pink", "teal")
    first = _case("fresh-t128", 128, colors)
    inconsistent = _case("fresh-t256", 256, colors)
    alternate = list(colors)
    alternate[0], alternate[2] = alternate[2], alternate[0]
    inconsistent["wrong_prefix"] = _prefix(tuple(alternate))
    with pytest.raises(ValueError, match="inconsistent original/swapped"):
        validate_disjoint_final_cases([first, inconsistent], protocol)


class _WordTokenizer:
    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        assert not add_special_tokens
        return list(range(len(text.split())))


def test_length_diagnostics_are_explicit_extrapolations() -> None:
    colors = ("red", "blue", "green", "black", "white", "orange", "purple", "yellow")
    cases = [_case("dev-0-t128", 128, colors)]
    rows = build_length_diagnostics(
        cases, _WordTokenizer(), lengths=(256, 512), count_per_length=1
    )
    assert [row["bucket"] for row in rows] == [256, 512]
    assert all(row["extrapolation"] is True for row in rows)
    assert all(row["target_prefix_tokens"] >= row["nominal_length"] for row in rows)


def test_adapter_dispatches_optimized_builder_and_clears_metadata() -> None:
    class Preprocessor:
        clears = 0

        def clear(self) -> None:
            self.clears += 1

    class Runtime:
        def __init__(self) -> None:
            self.preprocessor = Preprocessor()
            self.builder_calls = 0
            self.capture_calls = 0

        def build_cache_from_prediction(
            self, prediction: torch.Tensor, *, source_zero: bool, batch_size: int
        ) -> str:
            assert source_zero is False and batch_size == 1
            self.builder_calls += 1
            return "optimized-cache"

        def capture_source(self, prefix: str, *, instrument: bool) -> str:
            assert prefix == "prefix" and instrument is False
            self.capture_calls += 1
            return "capture"

    runtime = Runtime()
    adapter = _EvaluationAdapter(runtime)
    assert adapter.build_cache_from_content(torch.ones(1)) == "optimized-cache"
    assert runtime.builder_calls == 1
    assert adapter.capture_source("prefix") == "capture"
    assert adapter.capture_source("prefix") == "capture"
    assert runtime.preprocessor.clears == 2


def _timing_row(case: dict[str, Any], arm: str, call: int) -> dict[str, Any]:
    elapsed = 10.0 if arm == "native" else 6.0
    return {
        "case": case["id"],
        "bucket": case["bucket"],
        "arm": arm,
        "generated_tokens": [call],
        "terminated": True,
        "correct": True,
        "total_first_logit_ms": elapsed,
    }


def test_paired_timing_alternates_order_and_keeps_quality_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[str, str]] = []

    def fake_evaluate_one(
        runtime: Any,
        case: dict[str, Any],
        arm: str,
        max_new_tokens: int,
        instrument: bool,
    ) -> dict[str, Any]:
        del runtime
        assert max_new_tokens == 8 and instrument is False
        calls.append((case["id"], arm))
        return _timing_row(case, arm, len(calls))

    monkeypatch.setattr(speed, "evaluate_one", fake_evaluate_one)
    colors = ("red", "blue", "green", "black", "white", "orange", "purple", "yellow")
    cases = [_case("a", 128, colors), _case("b", 128, tuple(reversed(colors)))]
    summary = paired_timing(
        object(),
        cases,
        tmp_path / "rows.jsonl",
        variant="optimized",
        checkpoint_sha256="abc",
        repeats=2,
        warmup_pairs=0,
    )
    assert calls == [
        ("a", "native"),
        ("a", "mapped"),
        ("b", "mapped"),
        ("b", "native"),
        ("a", "mapped"),
        ("a", "native"),
        ("b", "native"),
        ("b", "mapped"),
    ]
    assert summary["median_mapped_ms"] == 6.0
    rows = [
        json.loads(line) for line in (tmp_path / "rows.jsonl").read_text().splitlines()
    ]
    assert all(row["checkpoint_sha256"] == "abc" for row in rows)
    assert all("generated_tokens" in row and "terminated" in row for row in rows)


def test_selection_requires_exact_development_behavior() -> None:
    quality = {
        name: {"arms": {"mapped": {"accuracy": accuracy}}}
        for name, accuracy in (("original", 1.0), ("fast", 1.0), ("drift", 1.0))
    }
    timing = {
        "original": {"median_mapped_ms": 10.0},
        "fast": {"median_mapped_ms": 7.0},
        "drift": {"median_mapped_ms": 1.0},
    }
    reference = {"case": ((1, 2), True)}
    signatures = {
        "original": reference,
        "fast": dict(reference),
        "drift": {"case": ((3,), True)},
    }
    selection = choose_variant(quality, timing, signatures)
    assert selection["selected"] == "fast"
    drift = next(row for row in selection["candidates"] if row["variant"] == "drift")
    assert drift["eligible"] is False
