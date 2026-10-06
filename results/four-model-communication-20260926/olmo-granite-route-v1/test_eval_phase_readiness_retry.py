from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest


HERE = Path(__file__).resolve().parent
RETRY_ROOT = (
    "/home/ubuntu/model-mesh-20260926/olmo-granite-route-v1/"
    "evaluation-readiness-retry-v1/attempt-v1"
)


def _load(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


subject = _load("route_eval_readiness_retry", HERE / "eval_phase_readiness_retry.py")
fixtures = _load("route_eval_original_tests", HERE / "test_eval_phase.py")


def _production_config(tmp_path: Path) -> tuple[dict[str, Any], Path]:
    fixtures.subject = subject
    config, path = fixtures.production_config(tmp_path)
    data_path = Path(config["data"]["path"])
    data = json.loads(data_path.read_text())
    readiness = json.loads(Path(config["data_readiness"]["path"]).read_text())
    readiness["cases_sha256"] = subject.canonical(data)
    config["data_readiness"] = fixtures._write_bound(
        tmp_path / "readiness-canonical.json", readiness
    )
    driver = HERE / "eval_phase_readiness_retry.py"
    config["code"]["driver"] = subject.binding(driver)
    config["output_root"] = RETRY_ROOT
    path.write_text(json.dumps(config, sort_keys=True))
    return config, path


def test_retry_source_has_only_canonical_digest_and_output_root_changes() -> None:
    original = (HERE / "eval_phase.py").read_text()
    retry = (HERE / "eval_phase_readiness_retry.py").read_text()
    old_digest = 'readiness.get("cases_sha256") != config["data"]["sha256"]'
    new_digest = 'readiness.get("cases_sha256") != canonical(data)'
    old_root = (
        "/home/ubuntu/model-mesh-20260926/olmo-granite-route-v1/"
        "evaluation-v1/attempt-v1"
    )
    assert original.count(old_digest) == 1
    assert original.count(old_root) == 1
    assert retry == original.replace(old_digest, new_digest).replace(
        old_root, RETRY_ROOT
    )


def test_real_frozen_readiness_uses_canonical_data_not_file_sha() -> None:
    data_path = HERE / "data-v1/cases-v1.json"
    readiness_path = HERE / "data-v1/data-readiness-v1.json"
    data = json.loads(data_path.read_text())
    readiness = json.loads(readiness_path.read_text())
    file_sha = hashlib.sha256(data_path.read_bytes()).hexdigest()
    assert readiness["schema"] == "olmo-granite-route-data-readiness/v1"
    assert readiness["verdict"] == "PASS_POSITIVE_FIT_GATED_DATA_FREEZE"
    assert readiness["positive_fit_classification"] == "FIT_IMPROVED"
    assert readiness["cases_sha256"] == subject.canonical(data)
    assert readiness["cases_sha256"] != file_sha
    assert readiness["cases_sha256"] == (
        "966456dfc05d9e723e8713a9e161a1bf7d4cdcbe9fb75c397d7e2d07da81b97f"
    )
    assert file_sha == (
        "97720edec35e67686046342f0264d2e29244472987a051b7edceec32c9d10266"
    )


def test_retry_validate_config_accepts_canonical_readiness(tmp_path: Path) -> None:
    config, path = _production_config(tmp_path)
    validated = subject.validate_config(config, path, subject.sha256(path))
    assert len(validated["dev"]) == 64


def test_retry_rejects_file_sha_rebound_as_readiness_digest(
    tmp_path: Path,
) -> None:
    config, path = _production_config(tmp_path)
    readiness = json.loads(Path(config["data_readiness"]["path"]).read_text())
    readiness["cases_sha256"] = config["data"]["sha256"]
    config["data_readiness"] = fixtures._write_bound(
        tmp_path / "readiness-file-sha.json", readiness
    )
    path.write_text(json.dumps(config, sort_keys=True))
    with pytest.raises(subject.EvaluationPhaseError, match="data/plan readiness"):
        subject.validate_config(config, path, subject.sha256(path))


def test_retry_rejects_arbitrary_readiness_digest(tmp_path: Path) -> None:
    config, path = _production_config(tmp_path)
    readiness = json.loads(Path(config["data_readiness"]["path"]).read_text())
    readiness["cases_sha256"] = "0" * 64
    config["data_readiness"] = fixtures._write_bound(
        tmp_path / "readiness-tampered.json", readiness
    )
    path.write_text(json.dumps(config, sort_keys=True))
    with pytest.raises(subject.EvaluationPhaseError, match="data/plan readiness"):
        subject.validate_config(config, path, subject.sha256(path))
