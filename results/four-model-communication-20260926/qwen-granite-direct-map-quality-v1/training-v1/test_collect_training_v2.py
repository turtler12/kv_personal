from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from typing import Any

import pytest


HERE = Path(__file__).resolve().parent
ORIGINAL_SHA256 = "68c2dd9b6a3933c94566c93ba8c0541701a06992aaa570b5c7c04a6c73980d3a"


def load() -> Any:
    path = HERE / "collect_training_v2.py"
    spec = importlib.util.spec_from_file_location("direct_map_collector_v2_test", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_v2_delta_is_only_lifecycle_compatibility_and_claim_path() -> None:
    original = (HERE / "collect_training.py").read_text()
    assert hashlib.sha256(original.encode()).hexdigest() == ORIGINAL_SHA256
    repaired = (HERE / "collect_training_v2.py").read_text()

    def functions(source: str) -> dict[str, str]:
        return {
            node.name: ast.get_source_segment(source, node) or ""
            for node in ast.parse(source).body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        }

    before, after = functions(original), functions(repaired)
    changed = {"validate_decoded_metadata", "remote_collect"}
    assert all(
        after[name] == body for name, body in before.items() if name not in changed
    )
    assert set(after) - set(before) == {
        "validate_flag_free_keys",
        "validate_lifecycle_flags",
        "compatibility_claim_payload",
    }
    assert "collector-compatible-v2.claim" in after["remote_collect"]
    assert "collector-once.claim" not in after["remote_collect"]
    assert "collector_raw=collector_raw" in after["remote_collect"]


def test_exact_flag_free_run_and_flagged_other_lifecycle_rows() -> None:
    subject = load()
    run = {
        "schema": "qwen-granite-direct-map-quality-training-run/v1",
        "pid": 1,
        "started_unix": 1.0,
        "config_sha256": "a" * 64,
        "worker_id": "gh200",
        "arm": subject.ARM,
    }
    flagged = dict(subject.FLAGS)
    subject.validate_lifecycle_flags(run, flagged, flagged, flagged, flagged, flagged)
    for value in (False, True):
        hostile = {**run, "quality_certified": value}
        with pytest.raises(
            subject.TrainingCollectionError, match="run lifecycle fields"
        ):
            subject.validate_lifecycle_flags(hostile, flagged)
    with pytest.raises(subject.TrainingCollectionError, match="lifecycle flags"):
        subject.validate_lifecycle_flags(run, {})
    admission_keys = {
        "schema",
        "gpu",
        "host_memory",
        "processes",
        "own_bytes",
        "free_disk_bytes",
        "unix",
    }
    subject.validate_flag_free_keys(
        dict.fromkeys(admission_keys), admission_keys, "admission"
    )
    for value in (False, True):
        hostile = {**dict.fromkeys(admission_keys), "quality_certified": value}
        with pytest.raises(subject.TrainingCollectionError, match="admission fields"):
            subject.validate_flag_free_keys(hostile, admission_keys, "admission")


def test_actual_24_file_metadata_replays_against_original_protocol() -> None:
    subject = load()
    observation = HERE / "unaccepted-metadata-v2"
    metadata = observation / "metadata"
    decoded = {
        str(path.relative_to(metadata)): path.read_bytes()
        for path in metadata.rglob("*")
        if path.is_file()
    }
    assert set(decoded) == subject.expected_metadata_inventory()
    config_raw = (HERE / "protocol-gh200-v1.json").read_bytes()
    config = json.loads(config_raw)
    historical = (
        HERE.parents[1] / "qwen-granite-cache-supervision-v1/training-v1/upload-v1"
    )
    external = {
        key: (historical / Path(config[key]["path"]).name).read_bytes()
        for key in subject.EXTERNAL_METADATA_KEYS
    }
    staged = subject.staged_metadata(config, staged_payloads=external)
    subject.validate_decoded_metadata(decoded, config, config_raw, staged)


def test_compatibility_claim_binds_repaired_bytes_review_config_and_installed() -> None:
    subject = load()
    collector_raw = (HERE / "collect_training_v2.py").read_bytes()
    config_raw = b'{"fixed":true}\n'
    installed = {"protocol-gh200-v1.json": "a" * 64}
    review = {
        "path": str(HERE / subject.COMPATIBILITY_REVIEW_FILENAME),
        "bytes": 10,
        "sha256": "b" * 64,
    }
    raw = subject.compatibility_claim_payload(
        collector_raw=collector_raw,
        config_raw=config_raw,
        installed=installed,
        repair_review=review,
    )
    assert json.loads(raw) == {
        "schema": "qwen-granite-direct-map-quality-training-collector-compatible-claim/v2",
        "collector": {
            "bytes": len(collector_raw),
            "sha256": hashlib.sha256(collector_raw).hexdigest(),
        },
        "config_sha256": hashlib.sha256(config_raw).hexdigest(),
        "installed": installed,
        "repair_review": review,
    }
    assert subject.COMPATIBILITY_REVIEW_SCHEMA.endswith("compatibility-review/v2")
    with pytest.raises(subject.TrainingCollectionError, match="review binding"):
        subject.compatibility_claim_payload(
            collector_raw=collector_raw,
            config_raw=config_raw,
            installed=installed,
            repair_review={**review, "sha256": "short"},
        )
