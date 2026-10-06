from __future__ import annotations

import importlib.util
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
                "current_endpoint_00576_checkpoint",
                "extended_endpoint_01536_checkpoint",
                "seeded_untrained_checkpoint",
            ),
            derived["checkpoint-stat-identities-v1.json"]["files"],
            strict=True,
        )
    )
