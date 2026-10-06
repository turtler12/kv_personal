from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch


HERE = Path(__file__).resolve().parent
NATURAL = HERE.parent / "natural-scale-pilot-v1"
OUTPUT_ROOT = (
    "/home/ubuntu/model-mesh-20260926/olmo-granite-route-v1/"
    "evaluation-native-shape-retry-v1/attempt-v1"
)
VOCAB = 49159


def _load(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


subject = _load("route_eval_native_shape_retry", HERE / "eval_phase_native_shape_retry.py")
scoring = _load("route_native_shape_scoring", NATURAL / "continuation_scoring.py")
readiness_tests = _load(
    "route_native_shape_readiness_tests",
    HERE / "test_eval_phase_readiness_retry_v2.py",
)


class FakeModel:
    def __init__(self, runtime: Any, logits: torch.Tensor, vocab_size: int = VOCAB) -> None:
        self.runtime = runtime
        self.logits = logits
        self.config = SimpleNamespace(vocab_size=vocab_size)

    def __call__(self, *, input_ids: torch.Tensor, past_key_values: Any = None, **_kwargs: Any) -> Any:
        values = input_ids.detach().cpu().tolist()
        self.runtime.trace.append(
            {
                "model_id": "granite",
                "process_id": os.getpid(),
                "model_artifacts_sha256": "a" * 64,
                "input_tokens": int(input_ids.shape[-1]),
                "input_ids_sha256": subject.canonical(values),
                "cache_present": past_key_values is not None,
                "cache_seq_length": 0,
                "prefix_tokens_forwarded": self.runtime._native_prefix_length,
                "used_native_prefix": bool(self.runtime._native_prefix_length),
                "generated_native_prefix": bool(self.runtime._native_prefix_length),
                "purpose": self.runtime._forward_purpose,
            }
        )
        return SimpleNamespace(logits=self.logits)


def _runtime(logits: torch.Tensor, vocab_size: int = VOCAB) -> Any:
    runtime = SimpleNamespace(
        torch=torch,
        device=torch.device("cpu"),
        trace=[],
        _native_prefix_length=0,
        _forward_purpose=None,
    )
    runtime.model = FakeModel(runtime, logits, vocab_size)
    return runtime


def _rendered() -> dict[str, Any]:
    continuation = list(range(100, 165))
    return {
        "prefix_ids": [11, 12, 13],
        "continuation_ids": continuation,
        "target_ids": continuation[1:],
        "decoder_seed_id": continuation[0],
    }


def _actual_transfer_runtime() -> Any:
    # The frozen module imports mesh_rendering by basename, as it does remotely.
    import sys

    sys.path.insert(0, str(NATURAL))
    try:
        return _load("route_native_shape_transfer", NATURAL / "transfer_runtime.py")
    finally:
        sys.path.remove(str(NATURAL))


def test_retry_has_only_rank3_guard_and_output_root_deltas() -> None:
    original = (HERE / "eval_phase_readiness_retry_v2.py").read_text()
    retry = (HERE / "eval_phase_native_shape_retry.py").read_text()
    old_guard = """                list(cpu.shape[:1]) != [64]
                or cpu.ndim != 2
                or not bool(torch.isfinite(cpu).all())"""
    new_guard = """                cpu.ndim != 3
                or list(cpu.shape[:2]) != [1, 64]
                or int(cpu.shape[2]) != 49159
                or int(runtime.model.config.vocab_size) != 49159
                or not bool(torch.isfinite(cpu).all())"""
    old_root = (
        "/home/ubuntu/model-mesh-20260926/olmo-granite-route-v1/"
        "evaluation-readiness-retry-v2/attempt-v1"
    )
    assert original.count(old_guard) == 1
    assert original.count(old_root) == 1
    assert retry == original.replace(old_guard, new_guard).replace(
        old_root, OUTPUT_ROOT
    )


def test_actual_frozen_metadata_validates_with_native_shape_retry_bindings(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    config, config_path = readiness_tests._actual_config(tmp_path)
    driver = HERE / "eval_phase_native_shape_retry.py"
    config["output_root"] = OUTPUT_ROOT
    config["code"]["driver"] = readiness_tests._binding(
        driver,
        OUTPUT_ROOT.rsplit("/attempt-v1", 1)[0] + "/code-v1/eval_phase.py",
    )
    config_path.write_text(json.dumps(config, indent=2, sort_keys=True) + "\n")
    resolver = readiness_tests.ActualMetadataResolver(config)
    resolver.cache[
        (
            int(config["code"]["driver"]["bytes"]),
            str(config["code"]["driver"]["sha256"]),
        )
    ] = driver
    monkeypatch.setattr(subject, "check", resolver.check)
    monkeypatch.setattr(subject, "stat_check", resolver.stat_check)

    validated = subject.validate_config(
        config, config_path, readiness_tests._sha(config_path)
    )

    assert len(validated["dev"]) == 64
    assert {
        validated["source_by_id"][case["id"]]["study_split"]
        for case in validated["dev"]
    } == {"candidate_validation"}


def test_frozen_transfer_runtime_returns_rank3_native_logits() -> None:
    transfer = _actual_transfer_runtime()
    logits = torch.zeros((1, 64, VOCAB), dtype=torch.float32)
    runtime = _runtime(logits)
    rendered = _rendered()
    observed = transfer.continuation_logits(
        runtime, rendered, purpose="frozen_native_full"
    )
    proof = scoring.validate_execution(
        runtime.trace,
        len(rendered["prefix_ids"]),
        rendered["continuation_ids"],
        execution_kind="native_full",
        prefix_ids=rendered["prefix_ids"],
        model_id="granite",
        purpose="frozen_native_full",
    )
    assert list(observed.shape) == [1, 64, VOCAB]
    assert observed.dtype == torch.float32
    assert proof["scored_tokens"] == 64


def test_accepted_fit_native_manifest_proves_exact_granite_shape() -> None:
    path = (
        HERE.parent
        / "olmo-granite-adapter-fit-v1/retrieved-v4/run-v1/initialization/native-logits.json"
    )
    manifest = json.loads(path.read_text())
    assert len(manifest) == 4
    assert {tuple(row["shape"]) for row in manifest.values()} == {(1, 64, VOCAB)}
    assert {row["dtype"] for row in manifest.values()} == {"torch.float32"}


def _native_modules(rendered: dict[str, Any], transfer: Any) -> dict[str, Any]:
    return {
        "fit_probe": SimpleNamespace(
            _render=lambda _runtime, _case, _rendering: rendered,
            resource_row=lambda _config, _guard, _torch, stage: {"stage": stage},
        ),
        "mesh_rendering": object(),
        "transfer_runtime": transfer,
        "continuation_scoring": scoring,
        "resource_guard": object(),
    }


def test_native_reference_freeze_preserves_64_rank3_records_within_budget(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    transfer = _actual_transfer_runtime()
    rendered = _rendered()
    logits = torch.zeros((1, 64, VOCAB), dtype=torch.float32)
    runtime = _runtime(logits)
    native = tmp_path / "native"
    native.mkdir()
    resources = tmp_path / "resources.jsonl"
    raw_bytes = logits.numel() * logits.element_size()
    original_binding = subject.binding

    def fake_save(_value: Any, stream: Any) -> None:
        stream.write(b"native-reference-placeholder")

    def accounted_binding(path: Path) -> dict[str, Any]:
        if path.suffix == ".pt":
            return {
                "path": str(path),
                "bytes": raw_bytes,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
        return original_binding(path)

    monkeypatch.setattr(torch, "save", fake_save)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(subject, "binding", accounted_binding)
    inputs = {
        "dev": [
            {"id": f"case-{index:02d}", "article_sha256": f"{index:064x}"}
            for index in range(64)
        ]
    }
    result = subject.native_references(
        {
            "tensor_budget": {
                "native_reference_bytes_maximum": 1 << 30,
                "disk_reserve_bytes": 0,
            }
        },
        inputs,
        runtime,
        native,
        _native_modules(rendered, transfer),
        torch,
        resources,
    )
    manifest = json.loads((native / "references.json").read_text())
    freeze = json.loads((native / "NATIVE-REFERENCES-FROZEN.json").read_text())
    assert manifest["files"] == 64
    assert len(manifest["records"]) == 64
    assert {tuple(row["shape"]) for row in manifest["records"]} == {
        (1, 64, VOCAB)
    }
    assert manifest["bytes"] == 64 * raw_bytes == 805421056
    assert manifest["bytes"] < 1 << 30
    assert freeze["cases"] == 64
    assert freeze["candidate_evaluation_observed"] is False
    assert len(result["rows"]) == 64


@pytest.mark.parametrize(
    ("shape", "model_vocab"),
    [
        ((64, VOCAB), VOCAB),
        ((1, 63, VOCAB), VOCAB),
        ((1, 64, VOCAB - 1), VOCAB),
        ((2, 64, VOCAB), VOCAB),
        ((1, 64, VOCAB), VOCAB - 1),
    ],
)
def test_native_reference_rejects_rank_token_vocab_and_batch_drift(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    shape: tuple[int, ...],
    model_vocab: int,
) -> None:
    rendered = _rendered()
    runtime = _runtime(torch.zeros(shape, dtype=torch.float32), model_vocab)
    transfer = SimpleNamespace(
        continuation_logits=lambda *_args, **_kwargs: runtime.model.logits
    )
    proof = scoring.validate_target_ids(
        rendered["continuation_ids"], rendered["target_ids"]
    )
    validation = SimpleNamespace(validate_execution=lambda *_args, **_kwargs: proof)
    modules = _native_modules(rendered, transfer)
    modules["continuation_scoring"] = validation
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    with pytest.raises(subject.EvaluationPhaseError, match="native reference logits"):
        subject.native_references(
            {
                "tensor_budget": {
                    "native_reference_bytes_maximum": 1 << 30,
                    "disk_reserve_bytes": 0,
                }
            },
            {"dev": [{"id": "case", "article_sha256": "a" * 64}]},
            runtime,
            tmp_path,
            modules,
            torch,
            tmp_path / "resources.jsonl",
        )


def test_downstream_scoring_requires_and_accepts_rank3_logits() -> None:
    target_ids = [index % 3 for index in range(64)]
    native = torch.zeros((1, 64, 3), dtype=torch.float32)
    arm = native.clone()
    result = scoring.score_logits(native, arm, target_ids, torch)
    assert result["vocab_size"] == 3
    assert result["scored_tokens"] == 64
    with pytest.raises(scoring.ContinuationScoringError, match=r"\[1,64,vocab\]"):
        scoring.score_logits(native[0], arm[0], target_ids, torch)
