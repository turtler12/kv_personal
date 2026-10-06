from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys


ROOT = Path(__file__).parent


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def test_actual_frozen_metadata_shapes_match_producer_contract() -> None:
    """No future receipt is created; this validates already-frozen prerequisites only."""
    producer = load("coverage_eval_integration_producer", ROOT / "eval_phase.py")
    builder = load("coverage_eval_integration_builder", ROOT / "build_evaluation_bundle.py")
    train = builder.read(builder.TRAIN / "protocol-gh200-v1.json")
    data = builder.read(builder.STUDY / "data-v1/cases-v1.json")
    source = builder.read(
        builder.STUDY / "capture-v1/retrieved-capture-v1/run-v1/source/combined-manifest.json"
    )
    fit = builder.read(builder.BASE / "upload-v1/fit-result.json")
    fit_physical = builder.read(builder.BASE / "upload-v1/fit-physical-closure-v1.json")
    assert data["schema"] == "qwen-granite-coverage-extension-cases/v1"
    assert len(data["training_ids"]) == 512 and len(data["validation_ids"]) == 64
    assert source["schema"] == "qwen-granite-coverage-extension-source-combined-manifest/v1"
    assert len(source["records"]) == 576
    assert [r["case_id"] for r in source["records"][512:]] == data["validation_ids"]
    assert all(r["study_split"] == "candidate_validation" for r in source["records"][512:])
    assert fit["fit_gate"]["classification"] == "FIT_IMPROVED"
    assert fit_physical["new_tensor_files_rehashed"] == 43
    assert train["dimensions"] == producer.DIMENSIONS
    assert train["models"]["source"]["identity"] == producer.SOURCE_IDENTITY
    assert train["models"]["target"]["identity"] == producer.TARGET_IDENTITY


def test_builder_config_replays_full_producer_validation_with_synthetic_future_training(
    monkeypatch, tmp_path: Path
) -> None:
    """Future receipts stay temporary; every available prerequisite is real metadata."""
    producer = load("coverage_eval_full_validation_producer", ROOT / "eval_phase.py")
    builder = load("coverage_eval_full_validation_builder", ROOT / "build_evaluation_bundle.py")
    fixtures = load("coverage_eval_full_validation_fixtures", ROOT / "test_build_evaluation_bundle.py")
    resolved = fixtures.synthetic_training(builder, tmp_path)
    config, sources, derived = builder.protocol(resolved)
    anchor_path = tmp_path / "checkpoint-stat-identities-v1.json"
    builder.write(anchor_path, derived["checkpoint-stat-identities-v1.json"])
    config_path = tmp_path / "protocol-gh200-v1.json"
    config_path.write_text(json.dumps(config, sort_keys=True))

    candidates = [p for p in sources.values() if p.is_file()] + [anchor_path, config_path]
    for base in (
        builder.STUDY / "data-v1",
        builder.STUDY / "capture-v1",
        builder.TRAIN / "upload-v1",
        builder.BASE / "upload-v1",
        ROOT,
        tmp_path,
    ):
        candidates.extend(
            p for p in base.rglob("*")
            if p.is_file() and not p.is_symlink() and p.suffix in {".json", ".jsonl", ".py", ".md"}
        )
    by_sha = {}
    for path in dict.fromkeys(candidates):
        digest = producer.sha256(path)
        by_sha.setdefault(digest, path)

    def resolve(record):
        path = by_sha.get(record["sha256"])
        if path is None or path.stat().st_size != record["bytes"]:
            raise producer.EvaluationPhaseError(
                "test resolver lacks bound metadata: " + str(record.get("path"))
            )
        return path

    stats = {
        row["path"]: row
        for row in derived["checkpoint-stat-identities-v1.json"]["files"]
    }
    monkeypatch.setattr(producer, "check", resolve)
    monkeypatch.setattr(producer, "stat_check", lambda record: Path(record["path"]))
    monkeypatch.setattr(producer, "stat_identity", lambda path: stats[str(path)])
    validated = producer.validate_config(config, config_path, producer.sha256(config_path))
    assert len(validated["dev"]) == 64
    assert list(validated["source_by_id"]) == config_data_ids(resolve(config["data"]))


def config_data_ids(path: Path) -> list[str]:
    return json.loads(path.read_text())["validation_ids"]


def test_actual_completed_training_replays_builder_and_producer(
    monkeypatch, tmp_path: Path
) -> None:
    required = (
        ROOT / "evaluation-code-review-v1.json",
        ROOT.parent / "training-v1/training-independent-acceptance-v1.json",
        ROOT.parent / "training-v1/training-physical-closure-v1.json",
        ROOT.parent / "training-v1/retrieved-training-v1/run-v1/result.json",
    )
    missing = [path for path in required if not path.is_file()]
    if missing:
        import pytest

        pytest.skip("canonical training/review receipts pending")
    producer = load("coverage_eval_actual_producer", ROOT / "eval_phase.py")
    builder = load("coverage_eval_actual_builder", ROOT / "build_evaluation_bundle.py")
    resolved = builder.inputs()
    config, sources, derived = builder.protocol(resolved)
    anchor_path = tmp_path / "checkpoint-stat-identities-v1.json"
    builder.write(anchor_path, derived["checkpoint-stat-identities-v1.json"])
    config_path = tmp_path / "protocol-gh200-v1.json"
    builder.write(config_path, config)

    candidates = [p for p in sources.values() if p.is_file()] + [anchor_path]
    for base in (
        builder.STUDY / "data-v1",
        builder.STUDY / "capture-v1",
        builder.TRAIN,
        builder.BASE / "upload-v1",
        ROOT,
    ):
        candidates.extend(
            path
            for path in base.rglob("*")
            if path.is_file()
            and not path.is_symlink()
            and path.suffix in {".json", ".jsonl", ".py", ".md"}
        )
    by_sha = {}
    for path in dict.fromkeys(candidates):
        by_sha.setdefault(producer.sha256(path), path)

    def resolve(record):
        path = by_sha.get(record["sha256"])
        if path is None or path.stat().st_size != record["bytes"]:
            raise producer.EvaluationPhaseError(
                "actual metadata resolver lacks binding: " + str(record.get("path"))
            )
        return path

    stats = {
        row["path"]: row
        for row in derived["checkpoint-stat-identities-v1.json"]["files"]
    }
    monkeypatch.setattr(producer, "check", resolve)
    monkeypatch.setattr(producer, "stat_check", lambda record: Path(record["path"]))
    monkeypatch.setattr(producer, "stat_identity", lambda path: stats[str(path)])
    validated = producer.validate_config(config, config_path, producer.sha256(config_path))
    assert len(validated["dev"]) == 64
    assert validated["checkpoint_stats"] == dict(
        zip(
            (
                "current_endpoint_checkpoint",
                "extended_endpoint_checkpoint",
                "seeded_untrained_checkpoint",
            ),
            derived["checkpoint-stat-identities-v1.json"]["files"],
            strict=True,
        )
    )
